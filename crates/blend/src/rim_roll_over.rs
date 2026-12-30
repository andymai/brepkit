//! A round of a plane cap's circular rim on a cylinder wall that ends, near
//! each end of the rim, on a concave edge nearer the cap than the radius.
//!
//! Where the wall is high enough, the round is a torus. Where it is not, the
//! ball that touches the cap cannot touch the wall: it touches the cap and
//! rolls over the concave edge where the wall meets the face beyond it. That
//! part of the round is a band through those balls, and the edge is its far
//! side. The band stops at the section of the ball whose centre is over the
//! rim's end. That section is a plane face from the cap to the wall, and the
//! rim past it stays sharp.

use std::collections::{HashMap, HashSet};
use std::f64::consts::{PI, TAU};

use brepkit_math::curves::Circle3D;
use brepkit_math::madd::Madd;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::knot_ops::curve_split;
use brepkit_math::surfaces::ToroidalSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::face::{Face, FaceId, FaceSurface};
use brepkit_topology::pcurve::PCurve;
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::vertex::{Vertex, VertexId};
use brepkit_topology::wire::{OrientedEdge, Wire, WireId};

use crate::kinked_rim::ON;
use crate::radius_law::RadiusLaw;
use crate::section::CircSection;
use crate::walker::interpolate_blend_surface;
use crate::{BlendError, BlendResult};

/// Sections through which each band is fitted.
const SECTIONS: u32 = 48;

/// Points taken along each edge of a face to draw its wires.
const ALONG_EDGE: u32 = 256;

/// Points taken round the rim to find where the wall is too low.
const ROUND_RIM: u32 = 4096;

/// How far an edge of a band may lie off the band: as far as the builder
/// lets a walked round's sections lie off the faces it joins.
const OFF_FACE: f64 = 1e-5;

/// The frame of the rim: its circle's centre on the cap, the cap's outward
/// normal, and the angle round the wall's axis.
#[derive(Clone, Copy)]
struct Frame {
    centre: Point3,
    up: Vec3,
    /// Points away from the middle of the rim, into the gap between its
    /// ends.
    x: Vec3,
    /// Gives the rim's start an angle below a half turn.
    y: Vec3,
    wall: f64,
    radius: f64,
}

impl Frame {
    /// The angle of `p` round the axis, in `[0, 2π)`.
    fn angle(&self, p: Point3) -> f64 {
        let d = p - self.centre;
        d.dot(self.y).atan2(d.dot(self.x)).rem_euclid(TAU)
    }

    /// How far `p` is below the cap.
    fn depth(&self, p: Point3) -> f64 {
        -(p - self.centre).dot(self.up)
    }

    /// The direction out from the axis at `angle`.
    fn out(&self, angle: f64) -> Vec3 {
        self.x * angle.cos() + self.y * angle.sin()
    }

    /// The direction round the axis at `angle`, the way the angle grows.
    fn round(&self, angle: f64) -> Vec3 {
        self.y * angle.cos() - self.x * angle.sin()
    }

    /// The centre of the ball at `angle`, `rho` out from the axis.
    fn ball(&self, angle: f64, rho: f64) -> Point3 {
        self.centre - self.up * self.radius + self.out(angle) * rho
    }

    /// `p` in the cap's plane.
    fn on_cap(&self, p: Point3) -> (f64, f64) {
        let d = p - self.centre;
        (d.dot(self.x), d.dot(self.y))
    }

    /// `p` on the wall: its angle, and the arc length and depth.
    fn on_wall(&self, p: Point3) -> (f64, f64) {
        (self.angle(p) * self.wall, self.depth(p))
    }
}

/// A region of a plane bounded by loops, read by the even-odd rule.
struct Region {
    loops: Vec<Vec<(f64, f64)>>,
}

impl Region {
    fn contains(&self, (px, py): (f64, f64)) -> bool {
        let mut inside = false;
        for points in &self.loops {
            let n = points.len();
            for k in 0..n {
                let (ax, ay) = points[k];
                let (bx, by) = points[(k + 1) % n];
                if (ay > py) != (by > py) {
                    let x = (bx - ax).madd((py - ay) / (by - ay), ax);
                    if px < x {
                        inside = !inside;
                    }
                }
            }
        }
        inside
    }

    /// Whether the points strictly between `a` and `b` lie in the region.
    fn holds_segment(&self, a: (f64, f64), b: (f64, f64)) -> bool {
        (1..64).all(|k| {
            let s = f64::from(k) / 64.0;
            self.contains(((b.0 - a.0).madd(s, a.0), (b.1 - a.1).madd(s, a.1)))
        })
    }
}

/// One end of the rim: the edge the ball rolls over and the band along it.
struct Side {
    /// The concave edge where the wall ends.
    edge: EdgeId,
    /// The face beyond the wall along `edge`.
    beyond: FaceId,
    /// Where the wall contact of the torus meets `edge`, on the wall.
    meet: Point3,
    /// The fraction along `edge` where the wall contact crosses it.
    meet_t: f64,
    /// How far `edge` lies off the wall where the torus meets it.
    meet_gap: f64,
    /// The band's sections, from the torus to the end.
    sections: Vec<CircSection>,
    /// Where the last ball touches `edge`.
    last_t: f64,
    /// The rim point at the angle of the last ball's contact with `edge`.
    rim_cut: Point3,
}

/// What the round needs, read before anything is made.
struct Plan {
    rim: EdgeId,
    rim_circle: Circle3D,
    cap: FaceId,
    wall: FaceId,
    frame: Frame,
    /// The torus spans from `sides[0]`'s angle up to `sides[1]`'s.
    sides: [Side; 2],
}

fn failure(why: &str) -> BlendError {
    BlendError::PlanningFailure {
        reason: format!("rounding a rim over a low wall: {why}"),
    }
}

/// The round of `edge_sets` where it is one circular rim of a plane cap on a
/// cylinder wall that is lower than the radius near each end of the rim. The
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
    let plan = match plan(topo, solid, *rim, *radius) {
        Ok(Some(plan)) => plan,
        Ok(None) => return Ok(None),
        Err(error) if declined(&error) => {
            log::debug!("{error}");
            return Ok(None);
        }
        Err(error) => return Err(error),
    };
    match topo.transaction(|topo| make(topo, solid, &plan)) {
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

/// Whether `error` means that the round does not fit, so that the builder
/// goes on to its other paths. A topology lookup error is not one.
pub const fn declined(error: &BlendError) -> bool {
    matches!(
        error,
        BlendError::PlanningFailure { .. } | BlendError::Math(_)
    )
}

/// The faces of `solid`'s outer shell that use `edge`.
pub fn faces_using(
    topo: &Topology,
    solid: SolidId,
    edge: EdgeId,
) -> Result<Vec<FaceId>, BlendError> {
    let mut found = Vec::new();
    for &face in topo.shell(topo.solid(solid)?.outer_shell())?.faces() {
        let data = topo.face(face)?;
        for wire in std::iter::once(data.outer_wire()).chain(data.inner_wires().iter().copied()) {
            if topo.wire(wire)?.edges().iter().any(|oe| oe.edge() == edge) {
                found.push(face);
            }
        }
    }
    Ok(found)
}

/// The normal of `surface` at `p`, a point on it.
fn normal_at(surface: &FaceSurface, p: Point3) -> Result<Vec3, BlendError> {
    if let FaceSurface::Plane { normal, .. } = surface {
        return Ok(*normal);
    }
    let (u, v) = surface
        .project_point(p)
        .ok_or_else(|| failure("a point off a face"))?;
    Ok(surface.normal(u, v))
}

/// The outward normal of `face` at `p`, a point on it.
pub fn outward(topo: &Topology, face: FaceId, p: Point3) -> Result<Vec3, BlendError> {
    let data = topo.face(face)?;
    let n = normal_at(data.surface(), p)?;
    Ok(if data.is_reversed() { -n } else { n })
}

/// An edge's points from start to end, the way `forward` runs.
pub fn edge_points(
    topo: &Topology,
    edge: EdgeId,
    forward: bool,
    count: u32,
) -> Result<Vec<Point3>, BlendError> {
    let data = topo.edge(edge)?;
    let (a, b) = (
        topo.vertex(data.start())?.point(),
        topo.vertex(data.end())?.point(),
    );
    let (t0, t1) = data.curve().domain_with_endpoints(a, b);
    let mut points: Vec<Point3> = (0..=count)
        .map(|k| {
            let t = (t1 - t0).madd(f64::from(k) / f64::from(count), t0);
            data.curve().evaluate_with_endpoints(t, a, b)
        })
        .collect();
    if !forward {
        points.reverse();
    }
    Ok(points)
}

/// The wires of `face` drawn by `map`.
fn region(
    topo: &Topology,
    face: FaceId,
    map: impl Fn(Point3) -> (f64, f64),
) -> Result<Region, BlendError> {
    let data = topo.face(face)?;
    let mut loops = Vec::new();
    for wire in std::iter::once(data.outer_wire()).chain(data.inner_wires().iter().copied()) {
        let mut points = Vec::new();
        for oe in topo.wire(wire)?.edges() {
            let mut along = edge_points(topo, oe.edge(), oe.is_forward(), ALONG_EDGE)?;
            along.pop();
            points.extend(along.into_iter().map(&map));
        }
        loops.push(points);
    }
    Ok(Region { loops })
}

/// An edge's curve, its two ends and its parameter range from start to end.
pub struct Curve {
    geometry: EdgeCurve,
    start: Point3,
    end: Point3,
    t0: f64,
    t1: f64,
    /// The curve at `SAMPLES + 1` even fractions from start to end, where a
    /// nearest point is first looked for.
    samples: Vec<Point3>,
}

/// How many spans the nearest-point search first tries the curve in.
const SAMPLES: u32 = 512;

impl Curve {
    pub fn read(topo: &Topology, edge: EdgeId) -> Result<Self, BlendError> {
        let data = topo.edge(edge)?;
        let (start, end) = (
            topo.vertex(data.start())?.point(),
            topo.vertex(data.end())?.point(),
        );
        let (t0, t1) = data.curve().domain_with_endpoints(start, end);
        let mut curve = Self {
            geometry: data.curve().clone(),
            start,
            end,
            t0,
            t1,
            samples: Vec::new(),
        };
        curve.samples = (0..=SAMPLES)
            .map(|k| curve.at(curve.param(f64::from(k) / f64::from(SAMPLES))))
            .collect();
        Ok(curve)
    }

    pub fn at(&self, t: f64) -> Point3 {
        self.geometry
            .evaluate_with_endpoints(t, self.start, self.end)
    }

    /// The parameter a fraction `s` of the way from start to end.
    pub fn param(&self, s: f64) -> f64 {
        (self.t1 - self.t0).madd(s, self.t0)
    }

    /// The nearest point of the curve to `p`, as a fraction and a distance.
    fn nearest(&self, p: Point3) -> (f64, f64) {
        let best = self
            .samples
            .iter()
            .map(|&q| (q - p).length())
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map_or(0, |(k, _)| k);
        golden(|s| (self.at(self.param(s)) - p).length(), best, 0.0)
    }

    /// The curve between fractions `a` and `b`, start to end.
    pub fn piece(&self, a: f64, b: f64) -> Result<EdgeCurve, BlendError> {
        let EdgeCurve::NurbsCurve(nurbs) = &self.geometry else {
            return Ok(self.geometry.clone());
        };
        let (lo, hi) = {
            let (x, y) = (self.param(a), self.param(b));
            (x.min(y), x.max(y))
        };
        let (d0, d1) = nurbs.domain();
        let span = (d1 - d0).abs();
        let tail = if lo - d0 <= 1e-12 * span {
            nurbs.clone()
        } else {
            curve_split(nurbs, lo)?.1
        };
        let piece = if d1 - hi <= 1e-12 * span {
            tail
        } else {
            curve_split(&tail, hi)?.0
        };
        let piece = EdgeCurve::NurbsCurve(piece);
        // An edge that runs against its curve gives pieces that do too.
        if self.t1 < self.t0 {
            Ok(piece.reversed()?)
        } else {
            Ok(piece)
        }
    }
}

/// The minimum of `dist` over `[floor, 1]` near the `best` of `SAMPLES` even
/// spans of `[0, 1]`, as a fraction and a value.
fn golden(dist: impl Fn(f64) -> f64, best: usize, floor: f64) -> (f64, f64) {
    let (best, step) = (
        f64::from(u32::try_from(best).unwrap_or(0)) / f64::from(SAMPLES),
        1.0 / f64::from(SAMPLES),
    );
    let (mut lo, mut hi) = ((best - step).max(floor), (best + step).min(1.0));
    // Golden-section search: the distance has one minimum this close.
    // Each step keeps one of its two points for the next.
    let ratio = 0.5 * (5f64.sqrt() - 1.0);
    let (mut a, mut b) = ((hi - lo).madd(-ratio, hi), (hi - lo).madd(ratio, lo));
    let (mut da, mut db) = (dist(a), dist(b));
    while a < b && lo < a && b < hi {
        if da < db {
            hi = b;
            (b, db) = (a, da);
            a = (hi - lo).madd(-ratio, hi);
            da = dist(a);
        } else {
            lo = a;
            (a, da) = (b, db);
            b = (hi - lo).madd(ratio, lo);
            db = dist(b);
        }
    }
    let s = 0.5 * (lo + hi);
    (s, dist(s))
}

/// The plan of the round, or `None` where the pick is not this case.
#[allow(clippy::too_many_lines)]
fn plan(
    topo: &Topology,
    solid: SolidId,
    rim: EdgeId,
    radius: f64,
) -> Result<Option<Plan>, BlendError> {
    let rim_data = topo.edge(rim)?;
    let EdgeCurve::Circle(rim_circle) = rim_data.curve().clone() else {
        return Ok(None);
    };
    if rim_data.start() == rim_data.end() || !radius.is_finite() || radius <= 0.0 {
        return Ok(None);
    }
    let faces = faces_using(topo, solid, rim)?;
    let [f0, f1] = faces.as_slice() else {
        return Ok(None);
    };
    let (cap, wall) = match (topo.face(*f0)?.surface(), topo.face(*f1)?.surface()) {
        (FaceSurface::Plane { .. }, FaceSurface::Cylinder(_)) => (*f0, *f1),
        (FaceSurface::Cylinder(_), FaceSurface::Plane { .. }) => (*f1, *f0),
        _ => return Ok(None),
    };
    let FaceSurface::Cylinder(cylinder) = topo.face(wall)?.surface().clone() else {
        return Ok(None);
    };
    if !topo.face(wall)?.inner_wires().is_empty() {
        return Ok(None);
    }
    let centre = rim_circle.center();
    let wall_radius = cylinder.radius();
    let tol = 10.0 * ON * (1.0 + wall_radius);
    let off_axis = {
        let d = centre - cylinder.origin();
        (d - cylinder.axis() * d.dot(cylinder.axis())).length()
    };
    if (rim_circle.radius() - wall_radius).abs() > tol
        || off_axis > tol
        || rim_circle.normal().cross(cylinder.axis()).length() > 1e-9
        || radius >= wall_radius
    {
        return Ok(None);
    }
    let a_point = topo.vertex(rim_data.start())?.point();
    let b_point = topo.vertex(rim_data.end())?.point();
    let up = outward(topo, cap, a_point)?;
    if up.cross(cylinder.axis()).length() > 1e-9 {
        return Ok(None);
    }
    let rim_curve = Curve::read(topo, rim)?;
    let mid = rim_curve.at(rim_curve.param(0.5));
    let x = -(mid - centre).normalize()?;
    let y0 = up.cross(x);
    let y = if (a_point - centre).dot(y0) >= 0.0 {
        y0
    } else {
        -y0
    };
    let frame = Frame {
        centre,
        up,
        x,
        y,
        wall: wall_radius,
        radius,
    };
    let (angle_a, angle_b) = (frame.angle(a_point), frame.angle(b_point));
    if !(angle_a < PI && angle_b > PI) {
        return Ok(None);
    }
    // A convex rim: the wall's outward side looks away from the axis, and
    // the wall and the cap lie on the material's side of each other.
    if outward(topo, wall, mid)?.dot(frame.out(PI)) <= 0.0 {
        return Ok(None);
    }
    let wall_region = region(topo, wall, |p| frame.on_wall(p))?;
    let cap_region = region(topo, cap, |p| frame.on_cap(p))?;
    for points in &wall_region.loops {
        let n = points.len();
        for k in 0..n {
            // The wall must not run across the angle's cut, in the gap.
            if (points[(k + 1) % n].0 - points[k].0).abs() > PI * wall_radius {
                return Ok(None);
            }
            if points[k].1 < -tol {
                return Ok(None);
            }
        }
    }

    // Where the wall contact of a torus would lie on the wall.
    let inside: Vec<bool> = (0..=ROUND_RIM)
        .map(|k| {
            let s = f64::from(k) / f64::from(ROUND_RIM);
            let angle = (angle_b - angle_a).madd(s, angle_a);
            wall_region.contains((angle * wall_radius, radius))
        })
        .collect();
    let runs = inside.windows(2).filter(|w| w[0] != w[1]).count();
    if runs != 2 || inside[0] || inside[inside.len() - 1] {
        return Ok(None);
    }

    // The wall's edges that the wall contact crosses.
    let wall_wire = topo.wire(topo.face(wall)?.outer_wire())?.edges().to_vec();
    let mut crossings = Vec::new();
    for oe in &wall_wire {
        if oe.edge() == rim {
            continue;
        }
        let curve = Curve::read(topo, oe.edge())?;
        let count = 1024_u32;
        let level = |s: f64| frame.depth(curve.at(curve.param(s))) - radius;
        for k in 0..count {
            let (mut lo, mut hi) = (
                f64::from(k) / f64::from(count),
                f64::from(k + 1) / f64::from(count),
            );
            if (level(lo) > 0.0) == (level(hi) > 0.0) {
                continue;
            }
            let rising = level(hi) > 0.0;
            for _ in 0..200 {
                let m = 0.5 * (lo + hi);
                if (level(m) > 0.0) == rising {
                    hi = m;
                } else {
                    lo = m;
                }
            }
            let s = 0.5 * (lo + hi);
            crossings.push((oe.edge(), s, curve.at(curve.param(s))));
        }
    }
    let [first, second] = crossings.as_slice() else {
        return Ok(None);
    };
    if first.0 == second.0 {
        return Ok(None);
    }
    let (start_side, end_side) = if frame.angle(first.2) < frame.angle(second.2) {
        (first, second)
    } else {
        (second, first)
    };
    let mut sides = Vec::new();
    for (&(edge, meet_s, meet), rim_end, rim_angle) in
        [(start_side, a_point, angle_a), (end_side, b_point, angle_b)]
    {
        let Some(side) = plan_side(
            topo,
            solid,
            &frame,
            (wall, cap),
            (&wall_region, &cap_region),
            (edge, meet_s, meet),
            (rim_end, rim_angle),
        )?
        else {
            return Ok(None);
        };
        sides.push(side);
    }
    let Ok(sides) = <[Side; 2]>::try_from(sides) else {
        return Ok(None);
    };
    let (start_angle, end_angle) = (frame.angle(sides[0].meet), frame.angle(sides[1].meet));
    if !(angle_a < start_angle && start_angle < end_angle && end_angle < angle_b) {
        return Ok(None);
    }
    // The torus's cap contact must lie on the cap.
    for k in 0..=256 {
        let s = f64::from(k) / 256.0;
        let angle = (end_angle - start_angle).madd(s, start_angle);
        let foot = centre + frame.out(angle) * (wall_radius - radius);
        if !cap_region.contains(frame.on_cap(foot)) {
            return Ok(None);
        }
    }
    Ok(Some(Plan {
        rim,
        rim_circle,
        cap,
        wall,
        frame,
        sides,
    }))
}

/// One end of the rim: the band of balls that roll over `meet`'s edge, from
/// the torus at `meet` to the ball whose centre is over `rim_end`.
#[allow(clippy::too_many_lines)]
fn plan_side(
    topo: &Topology,
    solid: SolidId,
    frame: &Frame,
    (wall, cap): (FaceId, FaceId),
    (wall_region, cap_region): (&Region, &Region),
    (edge, meet_s, meet): (EdgeId, f64, Point3),
    (rim_end, rim_angle): (Point3, f64),
) -> Result<Option<Side>, BlendError> {
    let radius = frame.radius;
    let beyond: Vec<FaceId> = faces_using(topo, solid, edge)?
        .into_iter()
        .filter(|&f| f != wall)
        .collect();
    let [beyond] = beyond.as_slice() else {
        return Ok(None);
    };
    if *beyond == cap {
        return Ok(None);
    }
    let curve = Curve::read(topo, edge)?;
    let meet_t = curve.param(meet_s);
    // A concave edge: from the edge, the wall runs to the side the face
    // beyond looks out to.
    let tangent = curve
        .geometry
        .tangent_with_endpoints(meet_t, curve.start, curve.end);
    let n_wall = outward(topo, wall, meet)?;
    let n_beyond = outward(topo, *beyond, meet)?;
    let across = n_wall.cross(tangent).normalize()?;
    let across = if across.dot(frame.up) >= 0.0 {
        across
    } else {
        -across
    };
    if across.dot(n_beyond) <= 1e-6 {
        return Ok(None);
    }
    let meet_angle = frame.angle(meet);
    let wall_radius = frame.wall;
    // The edge need not lie on the wall to the last place: a file's edge
    // lies within the file's tolerance of its faces. The torus meets it on
    // the wall, and the vertex there takes the gap.
    let on_wall = frame.ball(meet_angle, wall_radius);
    let meet_gap = (on_wall - meet).length();
    // The ball at `angle`: it touches the cap and is `radius` from the edge.
    let ball = |angle: f64| -> Option<(f64, Point3, f64)> {
        let gap = |rho: f64| curve.nearest(frame.ball(angle, rho)).1 - radius;
        let (mut lo, mut hi) = (wall_radius - radius, wall_radius);
        let (mut gap_lo, mut gap_hi) = (gap(lo), gap(hi));
        if gap_lo < 0.0 || gap_hi >= 0.0 {
            return None;
        }
        // False position, with the end that stays put twice in a row taken
        // at half its gap (the Illinois rule), so both ends close in. Where
        // that point rounds on to an end, the middle is taken instead.
        let mut kept = 0.0;
        for _ in 0..200 {
            let mut m = (lo * gap_hi - hi * gap_lo) / (gap_hi - gap_lo);
            if !(lo < m && m < hi) {
                m = 0.5 * (lo + hi);
                if !(lo < m && m < hi) {
                    break;
                }
            }
            let g = gap(m);
            if g >= 0.0 {
                (lo, gap_lo) = (m, g);
                if kept > 0.0 {
                    gap_hi *= 0.5;
                }
                kept = 1.0;
            } else {
                (hi, gap_hi) = (m, g);
                if kept < 0.0 {
                    gap_lo *= 0.5;
                }
                kept = -1.0;
            }
        }
        let rho = 0.5 * (lo + hi);
        let (s, _) = curve.nearest(frame.ball(angle, rho));
        Some((rho, frame.ball(angle, rho), s))
    };
    let mut sections = Vec::new();
    let mut last_s = meet_s;
    let mut last_angle = meet_angle;
    for k in 0..=SECTIONS {
        let f = f64::from(k) / f64::from(SECTIONS);
        let angle = (rim_angle - meet_angle).madd(f, meet_angle);
        let (centre, contact, s) = if k == 0 {
            (frame.ball(angle, wall_radius - radius), on_wall, meet_s)
        } else {
            let Some((_, centre, s)) = ball(angle) else {
                return Ok(None);
            };
            (centre, curve.at(curve.param(s)), s)
        };
        // Past the torus's own section, the contact must be inside the edge,
        // where the ball touches it square, and it must move on along the
        // edge toward the rim's end.
        let along = curve
            .geometry
            .tangent_with_endpoints(curve.param(s), curve.start, curve.end)
            .normalize()?;
        if k > 0
            && (s <= 1e-9 || s >= 1.0 - 1e-9 || (centre - contact).dot(along).abs() > 1e-6 * radius)
        {
            return Ok(None);
        }
        let contact_angle = frame.angle(contact);
        if k > 0 {
            let toward = (rim_angle - meet_angle).signum();
            if (contact_angle - last_angle) * toward <= 0.0 {
                return Ok(None);
            }
        }
        // The ball's contact with the cap lies on the cap, and the wall from
        // the rim down to the contact with the edge lies on the wall.
        let foot = centre + frame.up * radius;
        if !cap_region.contains(frame.on_cap(foot)) {
            return Ok(None);
        }
        if k > 0 {
            let arc = contact_angle * wall_radius;
            if !wall_region.holds_segment((arc, 0.0), (arc, frame.depth(contact))) {
                return Ok(None);
            }
        }
        last_s = s;
        last_angle = contact_angle;
        sections.push(CircSection {
            p1: foot,
            p2: contact,
            center: centre,
            radius,
            uv1: (0.0, 0.0),
            uv2: (0.0, 0.0),
            t: angle,
        });
    }
    // The end section's line on the cap, from the rim to the ball's foot.
    let last = sections
        .last()
        .ok_or_else(|| failure("a band with no sections"))?;
    let rim_cut = last.p2 + frame.up * frame.depth(last.p2);
    if !cap_region.holds_segment(frame.on_cap(rim_cut), frame.on_cap(last.p1)) {
        return Ok(None);
    }
    // The end section lies past the rim's end, toward the torus.
    let toward = (meet_angle - rim_angle).signum();
    if (last_angle - rim_angle) * toward <= 0.0 || (rim_cut - rim_end).length() <= ON {
        return Ok(None);
    }
    Ok(Some(Side {
        edge,
        beyond: *beyond,
        meet: on_wall,
        meet_t: meet_s,
        meet_gap,
        sections,
        last_t: last_s,
        rim_cut,
    }))
}

/// Oriented edges along a path of vertices: `path[k]` onward by `edges[k]`.
pub fn along(
    topo: &Topology,
    edges: &[EdgeId],
    path: &[VertexId],
) -> Result<Vec<OrientedEdge>, BlendError> {
    edges
        .iter()
        .zip(path)
        .map(|(&e, &from)| Ok(OrientedEdge::new(e, topo.edge(e)?.start() == from)))
        .collect()
}

/// `wire` run the other way.
pub fn flip(wire: &[OrientedEdge]) -> Vec<OrientedEdge> {
    wire.iter()
        .rev()
        .map(|oe| OrientedEdge::new(oe.edge(), !oe.is_forward()))
        .collect()
}

/// Whether each edge of `wire` ends where the next starts, round to the
/// first.
fn closes(topo: &Topology, wire: &[OrientedEdge]) -> Result<bool, BlendError> {
    let ends = |oe: &OrientedEdge| -> Result<(VertexId, VertexId), BlendError> {
        let edge = topo.edge(oe.edge())?;
        Ok(if oe.is_forward() {
            (edge.start(), edge.end())
        } else {
            (edge.end(), edge.start())
        })
    };
    for k in 0..wire.len() {
        let (_, to) = ends(&wire[k])?;
        let (from, _) = ends(&wire[(k + 1) % wire.len()])?;
        if to != from {
            return Ok(false);
        }
    }
    Ok(!wire.is_empty())
}

/// The wires of `face`, each run round the face's outward side, and the
/// other way round when `mirror` holds.
pub fn outward_wires(
    topo: &Topology,
    face: FaceId,
    mirror: bool,
) -> Result<Vec<Vec<OrientedEdge>>, BlendError> {
    let data = topo.face(face)?;
    let turn = data.is_reversed() != mirror;
    std::iter::once(data.outer_wire())
        .chain(data.inner_wires().iter().copied())
        .map(|w| {
            let edges = topo.wire(w)?.edges().to_vec();
            Ok(if turn { flip(&edges) } else { edges })
        })
        .collect()
}

/// A face on `surface` with the wires `loops`, given as [`outward_wires`]
/// gives them. `outside` is the face's outward side at `at`, a point on it.
pub fn add_face(
    topo: &mut Topology,
    surface: FaceSurface,
    loops: &[Vec<OrientedEdge>],
    (at, outside): (Point3, Vec3),
    mirror: bool,
) -> Result<FaceId, BlendError> {
    let reversed = normal_at(&surface, at)?.dot(outside) < 0.0;
    let mut wires: Vec<WireId> = Vec::new();
    for edges in loops {
        if !closes(topo, edges)? {
            return Err(failure("a new face's wire does not close"));
        }
        // A reversed face runs its wires round its surface's own side.
        let edges = if reversed == mirror {
            edges.clone()
        } else {
            flip(edges)
        };
        wires.push(topo.add_wire(Wire::new(edges, true)?));
    }
    let (&outer, inner) = wires
        .split_first()
        .ok_or_else(|| failure("a face with no wire"))?;
    let face = if reversed {
        Face::new_reversed(outer, inner.to_vec(), surface)
    } else {
        Face::new(outer, inner.to_vec(), surface)
    };
    Ok(topo.add_face(face))
}

/// A copy of `face` with its own wires, its pcurves carried over.
pub fn copy_face(topo: &mut Topology, face: FaceId) -> Result<FaceId, BlendError> {
    let data = topo.face(face)?.clone();
    let mut wires = Vec::new();
    for w in std::iter::once(data.outer_wire()).chain(data.inner_wires().iter().copied()) {
        let wire = topo.wire(w)?.clone();
        wires.push(topo.add_wire(wire));
    }
    let (&outer, inner) = wires
        .split_first()
        .ok_or_else(|| failure("a face with no wire"))?;
    let mut copy = Face::new(outer, inner.to_vec(), data.surface().clone());
    copy.set_reversed(data.is_reversed());
    let copy = topo.add_face(copy);
    carry_pcurves(topo, face, copy)?;
    Ok(copy)
}

/// The pcurves of `from`'s edges, set on `to` for the edges it keeps.
pub fn carry_pcurves(topo: &mut Topology, from: FaceId, to: FaceId) -> Result<(), BlendError> {
    let data = topo.face(to)?;
    let mut kept = HashSet::new();
    for w in std::iter::once(data.outer_wire()).chain(data.inner_wires().iter().copied()) {
        kept.extend(topo.wire(w)?.edges().iter().map(OrientedEdge::edge));
    }
    let pcurves: Vec<_> = topo
        .pcurves()
        .pcurves_for_face(from)
        .into_iter()
        .filter(|(e, _)| kept.contains(e))
        .map(|(e, p)| (e, p.clone()))
        .collect();
    for (e, p) in pcurves {
        topo.pcurves_mut().set(e, to, p);
    }
    Ok(())
}

/// How far a cut of a pcurve may lie off its edge, at least.
const PCURVE_OFF: f64 = 1e-4;

/// `pcurve` on `surface`, of an edge from `start`, cut at the points `cuts`
/// along the edge into three pieces from its start to its end. `None` where a
/// cut lies more than `off` from the pcurve.
fn cut_pcurve(
    surface: &FaceSurface,
    pcurve: &PCurve,
    start: Point3,
    cuts: [Point3; 2],
    off: f64,
) -> Option<[PCurve; 3]> {
    let (t_start, t_end) = (pcurve.t_start(), pcurve.t_end());
    let at = |t0: f64, t1: f64, s: f64| {
        let uv = pcurve.evaluate((t1 - t0).madd(s, t0));
        surface.evaluate(uv.x(), uv.y())
    };
    let gap = |t0, t1, s, p: Point3| at(t0, t1, s).map_or(f64::INFINITY, |q| (q - p).length());
    // The pcurve runs from the edge's start, or from its end.
    let (t0, t1) = if gap(t_start, t_end, 0.0, start) <= gap(t_start, t_end, 1.0, start) {
        (t_start, t_end)
    } else {
        (t_end, t_start)
    };
    // The second cut is looked for past the first, so that the pieces keep
    // the edge's order where the pcurve passes near a cut twice.
    let mut at_cut = [0.0; 2];
    let mut floor = 0.0;
    for (t, p) in at_cut.iter_mut().zip(cuts) {
        let dist = |s: f64| gap(t0, t1, s, p);
        let best = (0..=SAMPLES)
            .map(|k| f64::from(k) / f64::from(SAMPLES))
            .map(|s| if s < floor { f64::INFINITY } else { dist(s) })
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map_or(0, |(k, _)| k);
        let (s, d) = golden(dist, best, floor);
        if d.is_nan() || d > off {
            return None;
        }
        floor = s;
        *t = (t1 - t0).madd(s, t0);
    }
    let [ta, tb] = at_cut;
    let curve = pcurve.curve();
    Some([
        PCurve::new(curve.clone(), t0, ta),
        PCurve::new(curve.clone(), ta, tb),
        PCurve::new(curve.clone(), tb, t1),
    ])
}

/// How far `p` lies off `surface`.
fn off_surface(surface: &FaceSurface, p: Point3) -> Result<f64, BlendError> {
    let (u, v) = surface
        .project_point(p)
        .ok_or_else(|| failure("a point off a face"))?;
    let on = surface
        .evaluate(u, v)
        .ok_or_else(|| failure("a point off a face"))?;
    Ok((on - p).length())
}

/// The circular arc about `centre` from `from` to `to`, under a half turn.
pub fn arc(centre: Point3, from: Point3, to: Point3) -> Result<EdgeCurve, BlendError> {
    let normal = (from - centre).cross(to - centre).normalize()?;
    Ok(EdgeCurve::Circle(Circle3D::new_with_ref(
        centre,
        normal,
        (from - centre).length(),
        from - centre,
    )?))
}

/// Whether each edge of `solid`'s shells bounds two of its faces, once each
/// way round their outward sides.
pub fn edges_paired(topo: &Topology, solid: SolidId) -> Result<bool, BlendError> {
    let mut uses: HashMap<EdgeId, [usize; 2]> = HashMap::new();
    let data = topo.solid(solid)?;
    for shell in std::iter::once(data.outer_shell()).chain(data.inner_shells().iter().copied()) {
        for &face in topo.shell(shell)?.faces() {
            for edges in outward_wires(topo, face, false)? {
                for oe in edges {
                    uses.entry(oe.edge()).or_default()[usize::from(oe.is_forward())] += 1;
                }
            }
        }
    }
    Ok(uses.values().all(|&count| count == [1, 1]))
}

/// The farthest a point along an edge of `face`'s outer wire lies off the
/// face's surface.
fn farthest_off(topo: &Topology, face: FaceId) -> Result<f64, BlendError> {
    let data = topo.face(face)?;
    let surface = data.surface();
    let mut farthest: f64 = 0.0;
    for oe in topo.wire(data.outer_wire())?.edges() {
        for p in edge_points(topo, oe.edge(), true, 4 * SECTIONS)? {
            let on = surface
                .project_point(p)
                .and_then(|(u, v)| surface.evaluate(u, v))
                .ok_or_else(|| failure("a point of a band"))?;
            farthest = farthest.max((on - p).length());
        }
    }
    Ok(farthest)
}

/// The edges of `wire` after position `from`, round to before `to`.
fn run(wire: &[OrientedEdge], from: usize, to: usize) -> Vec<OrientedEdge> {
    let n = wire.len();
    let mut out = Vec::new();
    let mut k = (from + 1) % n;
    while k != to {
        out.push(wire[k]);
        k = (k + 1) % n;
    }
    out
}

/// The new vertices, edges and faces at one end of the rim.
struct Made {
    /// Where the torus's wall contact meets the concave edge.
    meet: VertexId,
    /// Where the last ball touches the concave edge.
    last: VertexId,
    /// The rim point at the last contact's angle.
    rim_cut: VertexId,
    /// The last ball's foot on the cap.
    foot: VertexId,
    /// The first ball's foot on the cap.
    first_foot: VertexId,
    /// The rim from its end to `rim_cut`, left sharp.
    rim_piece: EdgeId,
    /// The wall's ruling from `rim_cut` to `last`.
    ruling: EdgeId,
    /// The line on the cap from `rim_cut` to `foot`.
    cap_line: EdgeId,
    /// The band's side on the cap, from `first_foot` to `foot`.
    cap_curve: EdgeId,
    /// The first section, from `first_foot` to `meet`.
    meridian: EdgeId,
    /// The concave edge in three, from its start to its end.
    pieces: [EdgeId; 3],
    /// Where the pieces meet on the concave edge, from its start to its end.
    cuts: [Point3; 2],
    band: FaceId,
    end_face: FaceId,
}

/// The round of `plan` on `solid`, as a new solid.
#[allow(clippy::too_many_lines)]
fn make(topo: &mut Topology, solid: SolidId, plan: &Plan) -> Result<SolidId, BlendError> {
    let frame = plan.frame;
    let wall_surface = topo.face(plan.wall)?.surface().clone();
    let radius = frame.radius;
    let rim = topo.edge(plan.rim)?.clone();
    let (rim_start, rim_end) = (rim.start(), rim.end());
    // The loops below run the cap's rim from its start to its end. Where the
    // cap runs it the other way, every wire is read and made the other way.
    let mirror = !outward_wires(topo, plan.cap, false)?
        .iter()
        .flatten()
        .find(|oe| oe.edge() == plan.rim)
        .ok_or_else(|| failure("a cap without its rim"))?
        .is_forward();
    let mut made = Vec::new();
    for (index, side) in plan.sides.iter().enumerate() {
        let start_side = index == 0;
        let first = &side.sections[0];
        let last = side
            .sections
            .last()
            .ok_or_else(|| failure("a band with no sections"))?;
        let meet = topo.add_vertex(Vertex::new(side.meet, ON.max(2.0 * side.meet_gap)));
        // The end section's contact lies on `E`, off the wall by `E`'s gap,
        // and `rim_cut` lies the same way off the wall and the rim, so the
        // ruling between them lies off the wall by that gap.
        let off = off_surface(&wall_surface, last.p2)?
            .max(off_surface(&wall_surface, side.rim_cut)?)
            .max(
                (plan
                    .rim_circle
                    .evaluate(plan.rim_circle.project(side.rim_cut))
                    - side.rim_cut)
                    .length(),
            );
        let last_v = topo.add_vertex(Vertex::new(last.p2, ON.max(2.0 * off)));
        let rim_cut = topo.add_vertex(Vertex::new(side.rim_cut, ON.max(2.0 * off)));
        let foot = topo.add_vertex(Vertex::new(last.p1, ON));
        let first_foot = topo.add_vertex(Vertex::new(first.p1, ON));
        let circle = EdgeCurve::Circle(plan.rim_circle.clone());
        let rim_piece = if start_side {
            topo.add_edge(Edge::with_tolerance(
                rim_start,
                rim_cut,
                circle,
                rim.tolerance(),
            ))
        } else {
            topo.add_edge(Edge::with_tolerance(
                rim_cut,
                rim_end,
                circle,
                rim.tolerance(),
            ))
        };
        let ruling = topo.add_edge(Edge::new(rim_cut, last_v, EdgeCurve::Line));
        let cap_line = topo.add_edge(Edge::new(rim_cut, foot, EdgeCurve::Line));
        let end_arc = topo.add_edge(Edge::new(foot, last_v, arc(last.center, last.p1, last.p2)?));
        let surface = interpolate_blend_surface(&side.sections)?;
        let cap_side = NurbsCurve::new(
            surface.degree_v(),
            surface.knots_v().to_vec(),
            surface.control_points()[0].clone(),
            surface.weights()[0].clone(),
        )?;
        let cap_curve = topo.add_edge(Edge::new(first_foot, foot, EdgeCurve::NurbsCurve(cap_side)));
        let meridian = topo.add_edge(Edge::new(
            first_foot,
            meet,
            arc(first.center, first.p1, first.p2)?,
        ));
        // The concave edge in three pieces, start to end.
        let curve = Curve::read(topo, side.edge)?;
        let edge = topo.edge(side.edge)?.clone();
        let (a, b, va, vb) = if side.meet_t < side.last_t {
            (side.meet_t, side.last_t, meet, last_v)
        } else {
            (side.last_t, side.meet_t, last_v, meet)
        };
        let cuts = [curve.at(curve.param(a)), curve.at(curve.param(b))];
        let tolerance = edge.tolerance();
        let p0 = topo.add_edge(Edge::with_tolerance(
            edge.start(),
            va,
            curve.piece(0.0, a)?,
            tolerance,
        ));
        let p1 = topo.add_edge(Edge::with_tolerance(va, vb, curve.piece(a, b)?, tolerance));
        let p2 = topo.add_edge(Edge::with_tolerance(
            vb,
            edge.end(),
            curve.piece(b, 1.0)?,
            tolerance,
        ));
        // The band, from the torus to the end.
        let middle = &side.sections[side.sections.len() / 2];
        let band_mid = middle.center
            + ((middle.p1 - middle.center) + (middle.p2 - middle.center)).normalize()? * radius;
        let band_loop = if start_side {
            along(
                topo,
                &[p1, meridian, cap_curve, end_arc],
                &[last_v, meet, first_foot, foot],
            )?
        } else {
            along(
                topo,
                &[meridian, p1, end_arc, cap_curve],
                &[first_foot, meet, last_v, foot],
            )?
        };
        let band = add_face(
            topo,
            FaceSurface::Nurbs(surface),
            &[band_loop],
            (band_mid, band_mid - middle.center),
            mirror,
        )?;
        // The band lies on the wall where it meets the torus, so it lies off
        // the concave edge there by as much as the edge lies off the wall.
        let limit = OFF_FACE.max(2.0 * side.meet_gap);
        let off = farthest_off(topo, band)?;
        if off > limit {
            return Err(failure(&format!(
                "a band lies {off:.1e} off its edges, past {limit:.1e}"
            )));
        }
        // The end: the plane of the last section. Its outward side looks
        // along the rim into the band, where the material is gone.
        let into_band = if start_side { 1.0 } else { -1.0 };
        let normal = frame.up.cross(last.p2 - last.center).normalize()?;
        let normal = if normal.dot(frame.round(last.t)) * into_band >= 0.0 {
            normal
        } else {
            -normal
        };
        let end_loop = if start_side {
            along(topo, &[end_arc, cap_line, ruling], &[last_v, foot, rim_cut])?
        } else {
            along(topo, &[end_arc, ruling, cap_line], &[foot, last_v, rim_cut])?
        };
        let end_face = add_face(
            topo,
            FaceSurface::Plane {
                normal,
                d: normal.dot(last.center - Point3::new(0.0, 0.0, 0.0)),
            },
            &[end_loop],
            (last.center, normal),
            mirror,
        )?;
        made.push(Made {
            meet,
            last: last_v,
            rim_cut,
            foot,
            first_foot,
            rim_piece,
            ruling,
            cap_line,
            cap_curve,
            meridian,
            pieces: [p0, p1, p2],
            cuts,
            band,
            end_face,
        });
    }
    let [s, e] = made.as_slice() else {
        return Err(failure("a rim without two ends"));
    };

    // The torus between the two bands.
    let tube = frame.centre - frame.up * radius;
    let turn = frame.x.cross(frame.y);
    let cap_arc = topo.add_edge(Edge::new(
        s.first_foot,
        e.first_foot,
        EdgeCurve::Circle(Circle3D::new(frame.centre, turn, frame.wall - radius)?),
    ));
    let wall_arc = topo.add_edge(Edge::new(
        s.meet,
        e.meet,
        EdgeCurve::Circle(Circle3D::new(tube, turn, frame.wall)?),
    ));
    let torus = ToroidalSurface::with_axis_and_ref_dir(
        tube,
        frame.wall - radius,
        radius,
        frame.up,
        frame.x,
    )?;
    let tube_mid = tube + frame.out(PI) * (frame.wall - radius);
    let torus_out = (frame.out(PI) + frame.up).normalize()?;
    let torus_loop = along(
        topo,
        &[s.meridian, wall_arc, e.meridian, cap_arc],
        &[s.first_foot, s.meet, e.meet, e.first_foot],
    )?;
    let torus_face = add_face(
        topo,
        FaceSurface::Torus(torus),
        &[torus_loop],
        (tube_mid + torus_out * radius, torus_out),
        mirror,
    )?;

    // The cap: the rim gives way to the sharp ends, the end lines, the
    // bands' sides and the torus's.
    let mut cap_loops = Vec::new();
    for wire in outward_wires(topo, plan.cap, mirror)? {
        let Some(at) = wire.iter().position(|oe| oe.edge() == plan.rim) else {
            cap_loops.push(wire);
            continue;
        };
        let mut out = along(
            topo,
            &[
                s.rim_piece,
                s.cap_line,
                s.cap_curve,
                cap_arc,
                e.cap_curve,
                e.cap_line,
                e.rim_piece,
            ],
            &[
                rim_start,
                s.rim_cut,
                s.foot,
                s.first_foot,
                e.first_foot,
                e.foot,
                e.rim_cut,
            ],
        )?;
        out.extend(run(&wire, at, at));
        cap_loops.push(out);
    }
    let cap_data = topo.face(plan.cap)?.clone();
    let cap_face = add_face(
        topo,
        cap_data.surface().clone(),
        &cap_loops,
        (frame.centre, frame.up),
        mirror,
    )?;
    carry_pcurves(topo, plan.cap, cap_face)?;

    // The wall in three: the sharp part at each end and the rest. It runs
    // the rim from its end back to its start, then on from the rim's start
    // to the start side's concave edge.
    let wall_wire = outward_wires(topo, plan.wall, mirror)?
        .into_iter()
        .next()
        .ok_or_else(|| failure("a wall with no wire"))?;
    let find = |edge: EdgeId| {
        wall_wire
            .iter()
            .position(|oe| oe.edge() == edge)
            .ok_or_else(|| failure("a wall without its edge"))
    };
    let (at_rim, at_s, at_e) = (
        find(plan.rim)?,
        find(plan.sides[0].edge)?,
        find(plan.sides[1].edge)?,
    );
    // A concave edge's pieces in the order the wall runs them.
    let in_wall_order = |pieces: [EdgeId; 3], forward: bool| -> Vec<OrientedEdge> {
        let ordered: Vec<OrientedEdge> =
            pieces.iter().map(|&p| OrientedEdge::new(p, true)).collect();
        if forward { ordered } else { flip(&ordered) }
    };
    let s_pieces = in_wall_order(s.pieces, wall_wire[at_s].is_forward());
    let e_pieces = in_wall_order(e.pieces, wall_wire[at_e].is_forward());
    let back = |edge: EdgeId, from: VertexId| -> Result<OrientedEdge, BlendError> {
        Ok(OrientedEdge::new(edge, topo.edge(edge)?.start() == from))
    };
    let mut start_end = run(&wall_wire, at_rim, at_s);
    start_end.push(s_pieces[0]);
    start_end.push(back(s.ruling, s.last)?);
    start_end.push(back(s.rim_piece, s.rim_cut)?);
    let mut middle = vec![s_pieces[2]];
    middle.extend(run(&wall_wire, at_s, at_e));
    middle.push(e_pieces[0]);
    middle.push(back(wall_arc, e.meet)?);
    let mut end_end = vec![e_pieces[2]];
    end_end.extend(run(&wall_wire, at_e, at_rim));
    end_end.push(back(e.rim_piece, rim_end)?);
    end_end.push(back(e.ruling, e.rim_cut)?);
    let wall_data = topo.face(plan.wall)?.clone();
    let mut wall_faces = Vec::new();
    for wire in [start_end, middle, end_end] {
        let at = topo.vertex(topo.edge(wire[0].edge())?.start())?.point();
        let out = outward(topo, plan.wall, at)?;
        let face = add_face(
            topo,
            wall_data.surface().clone(),
            &[wire],
            (at, out),
            mirror,
        )?;
        carry_pcurves(topo, plan.wall, face)?;
        wall_faces.push(face);
    }

    // The faces beyond the concave edges take their pieces (one face may
    // lie beyond both).
    let mut beyond: Vec<FaceId> = plan.sides.iter().map(|side| side.beyond).collect();
    beyond.dedup();
    let mut beyond_faces = Vec::new();
    for &face in &beyond {
        let surface = topo.face(face)?.surface().clone();
        let mut loops = Vec::new();
        for wire in outward_wires(topo, face, mirror)? {
            let mut out = Vec::new();
            for oe in wire {
                match plan
                    .sides
                    .iter()
                    .zip([s, e])
                    .find(|(side, _)| side.edge == oe.edge())
                {
                    Some((_, m)) => out.extend(in_wall_order(m.pieces, oe.is_forward())),
                    None => out.push(oe),
                }
            }
            loops.push(out);
        }
        let at = plan
            .sides
            .iter()
            .find(|side| side.beyond == face)
            .map_or(frame.centre, |side| side.meet);
        let out = outward(topo, face, at)?;
        let new = add_face(topo, surface.clone(), &loops, (at, out), mirror)?;
        // A face's pcurves read as its whole trim where each of its edges has
        // one, so the face keeps them only where it gets one for each piece.
        let mut cut = Vec::new();
        let mut whole = true;
        for (side, m) in plan.sides.iter().zip([s, e]) {
            if side.beyond != face {
                continue;
            }
            let Some(pcurve) = topo.pcurves().get(side.edge, face) else {
                continue;
            };
            let edge = topo.edge(side.edge)?;
            let start = topo.vertex(edge.start())?.point();
            let off = edge.tolerance().unwrap_or(0.0).max(PCURVE_OFF);
            match cut_pcurve(&surface, pcurve, start, m.cuts, off) {
                Some(pieces) => cut.extend(m.pieces.into_iter().zip(pieces)),
                None => whole = false,
            }
        }
        if whole {
            carry_pcurves(topo, face, new)?;
            for (piece, pcurve) in cut {
                topo.pcurves_mut().set(piece, new, pcurve);
            }
        }
        beyond_faces.push(new);
    }

    // The new shell: copies of the faces the round left as they were, and
    // the faces it made.
    let changed: Vec<FaceId> = [plan.cap, plan.wall]
        .into_iter()
        .chain(beyond.iter().copied())
        .collect();
    let input = topo.solid(solid)?.clone();
    let mut faces = Vec::new();
    for face in topo.shell(input.outer_shell())?.faces().to_vec() {
        if !changed.contains(&face) {
            faces.push(copy_face(topo, face)?);
        }
    }
    faces.extend([cap_face, torus_face]);
    faces.extend(wall_faces);
    faces.extend(beyond_faces);
    faces.extend([s.band, s.end_face, e.band, e.end_face]);
    let outer = topo.add_shell(Shell::new(faces)?);
    let inner = crate::builder_utils::copy_shells(topo, input.inner_shells())?;
    let result = topo.add_solid(Solid::new(outer, inner));
    if !edges_paired(topo, result)? {
        return Err(failure("the shell does not close round the round"));
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use brepkit_math::curves2d::{Curve2D, Line2D};
    use brepkit_math::surfaces::CylindricalSurface;
    use brepkit_math::vec::{Point2, Vec2};

    use super::*;

    /// An edge stored against its curve gives pieces that run from the
    /// edge's start to its end, each on from the end of the one before.
    #[test]
    fn the_pieces_of_an_edge_against_its_curve_run_with_the_edge() {
        let mut topo = Topology::new();
        let curve = NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.0, 1.0, 0.0),
                Point3::new(2.0, -1.0, 0.0),
                Point3::new(3.0, 0.0, 0.5),
            ],
            vec![1.0; 4],
        )
        .unwrap();
        let start = topo.add_vertex(Vertex::new(curve.evaluate(1.0), ON));
        let end = topo.add_vertex(Vertex::new(curve.evaluate(0.0), ON));
        let edge = topo.add_edge(Edge::new(start, end, EdgeCurve::NurbsCurve(curve)));
        let read = Curve::read(&topo, edge).unwrap();
        assert!(read.t1 < read.t0, "the edge runs against its curve");
        for pair in [0.0, 0.3, 0.7, 1.0].windows(2) {
            let piece = match read.piece(pair[0], pair[1]).unwrap() {
                EdgeCurve::NurbsCurve(piece) => Some(piece),
                _ => None,
            }
            .expect("a piece of a NURBS edge is a NURBS curve");
            let (d0, d1) = piece.domain();
            for (d, s) in [(d0, pair[0]), (d1, pair[1])] {
                let gap = (piece.evaluate(d) - read.at(read.param(s))).length();
                assert!(
                    gap < 1e-9,
                    "the piece {pair:?} misses its end at {s} by {gap:e}"
                );
            }
        }
    }

    /// A pcurve is cut where its edge is cut, whichever of its ends lies at
    /// the edge's start, and a cut off the pcurve gives no pieces.
    #[test]
    fn a_pcurve_is_cut_where_its_edge_is_cut() {
        let surface = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 2.0)
                .unwrap(),
        );
        let line = Line2D::new(Point2::new(0.1, 0.0), Vec2::new(1.0, 0.5)).unwrap();
        let length = 2.0;
        let on = |t: f64| {
            let uv = line.evaluate(t);
            surface.evaluate(uv.x(), uv.y()).unwrap()
        };
        let cuts = [on(0.6), on(1.4)];
        let ends = [on(0.0), cuts[0], cuts[1], on(length)];
        for (t_start, t_end) in [(0.0, length), (length, 0.0)] {
            let pcurve = PCurve::new(Curve2D::Line(line.clone()), t_start, t_end);
            let pieces = cut_pcurve(&surface, &pcurve, on(0.0), cuts, PCURVE_OFF).unwrap();
            for (k, piece) in pieces.iter().enumerate() {
                for (t, want) in [(piece.t_start(), ends[k]), (piece.t_end(), ends[k + 1])] {
                    let uv = piece.evaluate(t);
                    let gap = (surface.evaluate(uv.x(), uv.y()).unwrap() - want).length();
                    assert!(
                        gap < 1e-9,
                        "piece {k} of ({t_start}, {t_end}) misses by {gap:e}"
                    );
                }
            }
        }
        let out = Vec3::new(cuts[0].x(), cuts[0].y(), 0.0)
            .normalize()
            .unwrap();
        let pcurve = PCurve::new(Curve2D::Line(line.clone()), 0.0, length);
        let off = [cuts[0] + out * 1e-3, cuts[1]];
        assert!(cut_pcurve(&surface, &pcurve, on(0.0), off, PCURVE_OFF).is_none());
    }

    /// A pcurve that wraps round the cylinder past a full turn passes the
    /// second cut twice, once before the first cut and once after it. The
    /// second cut is taken after the first, where the edge has it.
    #[test]
    fn a_pcurve_is_cut_in_the_order_of_its_edge() {
        let surface = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 2.0)
                .unwrap(),
        );
        let line = Line2D::new(Point2::new(0.0, 0.0), Vec2::new(1.0, 0.0)).unwrap();
        let length = TAU + 0.6;
        let on = |t: f64| {
            let uv = line.evaluate(t);
            surface.evaluate(uv.x(), uv.y()).unwrap()
        };
        // The second cut's first pass lies on a sample of the search, so a
        // search over the whole pcurve takes it there.
        let early = 20.0 * length / f64::from(SAMPLES);
        let cuts = [on(1.0), on(early + TAU)];
        let pcurve = PCurve::new(Curve2D::Line(line.clone()), 0.0, length);
        let [first, middle, last] =
            cut_pcurve(&surface, &pcurve, on(0.0), cuts, PCURVE_OFF).unwrap();
        assert!((first.t_end() - 1.0).abs() < 1e-9, "{}", first.t_end());
        assert!(
            (middle.t_end() - (early + TAU)).abs() < 1e-9,
            "the second cut at {}, not {}",
            middle.t_end(),
            early + TAU
        );
        assert!((last.t_start() - middle.t_end()).abs() < 1e-12);
    }
}
