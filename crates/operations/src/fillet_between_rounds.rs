//! Rounds of a rim that ends on two tighter rounds.
//!
//! A plane cap `P` meets a wall `C` (a cylinder or cone about the cap's
//! normal) in an arc, the rim. At each end of the rim the wall runs on into a
//! round `W`, which carries it round to a plane flat `F`, and the edge
//! between `P` and `F` was rounded before by a cylinder `R`. The rim is now
//! rounded at `r`, and with it the two edges at each of its ends, between `P`
//! and `W` and between `R` and `W`. Where `W` and `R` are tighter than `r` no
//! ball of radius `r` rolls along those edges.
//!
//! The rim's round is a torus. On `P` its contact runs until it meets the
//! edge `R` starts on, at `A`, and on `C` until it meets the edge `W` starts
//! on, at `D`. `R` and `W` are cut square across there, and one patch joins
//! the four faces the corner is left with: `R` along its section from `A` to
//! `B`, `W` along its section from `D` to `E`, the torus from `A` to `D`, and
//! `F` from `B` to `E`.
//!
//! The patch is tangent to all four. It is a strip of cubics from `R`'s
//! section to `W`'s, each leaving its section in the plane that touches the
//! round there, moved on to the torus along the side next to it. Two faces
//! that meet at a point with one normal bend alike along a pair of ways only
//! where the ways are chosen for it, so the side on the torus leaves `A`, and
//! arrives at `D`, turned out of the square way across the section by what
//! that takes.

use std::collections::HashSet;
use std::f64::consts::PI;

use brepkit_check::validate::face_wires::check_face_wire_crossings;
use brepkit_math::curves::Circle3D;
use brepkit_math::madd::Madd;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::knot_ops::curve_split;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::nurbs::surface_fitting::interpolate_surface;
use brepkit_math::surfaces::ToroidalSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::VertexId;
use brepkit_topology::wire::OrientedEdge;

use crate::OperationsError;
use crate::fillet_mitred_rim::{Around, Builder, is_straight, shorten, way_from};

/// How far a point may stand off where the corner's shape puts it.
const NEAR: f64 = 1e-6;
/// How far two directions may stand off square, parallel or tangent: a file's
/// digits on a short edge.
const ANGLE: f64 = 1e-5;
/// The points a corner's patch is fitted through: rows from the torus to the
/// flat, which follow the two rounds' sections, and columns between them.
const ROWS: usize = 65;
const COLUMNS: usize = 33;

/// One end of a rim.
#[derive(Clone, Copy)]
struct End {
    /// The rim's end, where `C`, `W` and `P` meet.
    corner: VertexId,
    /// Where `P`, `R` and `W` meet.
    top: VertexId,
    /// Where `R`, `F` and `W` meet.
    low: VertexId,
    /// The edge between `P` and `W`.
    on_cap: EdgeId,
    /// The edge between `R` and `W`.
    across: EdgeId,
    /// The edges between `P` and `R`, `R` and `F`, `C` and `W`, `W` and `F`.
    cap_round: EdgeId,
    round_flat: EdgeId,
    wall_side: EdgeId,
    side_flat: EdgeId,
    round: FaceId,
    side: FaceId,
    flat: FaceId,
}

/// A rim to round, and what it ends on.
struct Rim {
    edge: EdgeId,
    circle: Circle3D,
    cap: FaceId,
    wall: FaceId,
    /// The cap's way out of the material.
    up: Vec3,
    /// How far the wall's normal turns from `up`.
    turn: f64,
    length: f64,
    ends: [End; 2],
}

/// The rim's round: a torus of ring `ring` whose tube's circle lies `r` under
/// the cap. On the wall it touches a circle of radius `foot`, `depth` under
/// the cap.
struct Round {
    centre: Point3,
    up: Vec3,
    ring: f64,
    r: f64,
    foot: f64,
    depth: f64,
}

impl Round {
    /// The middle of the tube nearest `p`.
    fn middle(&self, p: Point3) -> Result<Point3, OperationsError> {
        let off = p - self.centre;
        let out = (off - self.up * off.dot(self.up)).normalize()?;
        Ok(self.centre + out * self.ring)
    }

    fn normal(&self, p: Point3) -> Result<Vec3, OperationsError> {
        Ok((p - self.middle(p)?).normalize()?)
    }

    fn nearest(&self, p: Point3) -> Result<Point3, OperationsError> {
        Ok(self.middle(p)? + self.normal(p)? * self.r)
    }
}

/// The normal of `face` out of the material at `p`, on its surface.
fn outward(topo: &Topology, face: FaceId, p: Point3) -> Result<Vec3, OperationsError> {
    let face = topo.face(face)?;
    let normal = match face.surface().project_point(p) {
        Some((u, v)) => face.surface().normal(u, v),
        None => face.surface().normal(0.0, 0.0),
    };
    Ok(if face.is_reversed() { -normal } else { normal })
}

/// How fast `normal` turns towards `b` along `a` at `p`.
fn bend(
    normal: &dyn Fn(Point3) -> Result<Vec3, OperationsError>,
    p: Point3,
    a: Vec3,
    b: Vec3,
    step: f64,
) -> Result<f64, OperationsError> {
    Ok((normal(p + a * step)? - normal(p - a * step)?).dot(b) / (2.0 * step))
}

/// How much of `along` a side leaving `p` the way `square` takes, for the
/// surfaces of the normals `one` and `two`, tangent there, to bend alike
/// along `along` and that side.
fn lean(
    one: &dyn Fn(Point3) -> Result<Vec3, OperationsError>,
    two: &dyn Fn(Point3) -> Result<Vec3, OperationsError>,
    p: Point3,
    along: Vec3,
    square: Vec3,
    r: f64,
) -> Result<Option<f64>, OperationsError> {
    let step = 1e-4 * r;
    let differ = |way: Vec3| -> Result<f64, OperationsError> {
        Ok(bend(one, p, along, way, step)? - bend(two, p, along, way, step)?)
    };
    let by = differ(along)?;
    if by.abs() * r < 0.05 {
        return Ok(None);
    }
    let lean = -differ(square)? / by;
    Ok((lean.abs() < 1.5).then_some(lean))
}

/// The ends of `edge`'s curve and its points between, by a fraction from its
/// end `from`.
struct Run {
    curve: EdgeCurve,
    start: Point3,
    end: Point3,
    span: (f64, f64),
}

impl Run {
    fn read(topo: &Topology, edge: EdgeId, from: VertexId) -> Result<Self, OperationsError> {
        let data = topo.edge(edge)?;
        let (start, end) = (
            topo.vertex(data.start())?.point(),
            topo.vertex(data.end())?.point(),
        );
        let (t0, t1) = data.curve().domain_with_endpoints(start, end);
        let span = if data.start() == from {
            (t0, t1)
        } else {
            (t1, t0)
        };
        Ok(Self {
            curve: data.curve().clone(),
            start,
            end,
            span,
        })
    }

    fn parameter(&self, f: f64) -> f64 {
        f.madd(self.span.1 - self.span.0, self.span.0)
    }

    fn at(&self, f: f64) -> Point3 {
        self.curve
            .evaluate_with_endpoints(self.parameter(f), self.start, self.end)
    }

    /// The fraction where `off`, of one sign at the start and the other at
    /// the end, is nothing.
    fn crossing(
        &self,
        off: &dyn Fn(Point3) -> Result<f64, OperationsError>,
    ) -> Result<Option<f64>, OperationsError> {
        let (mut low, mut high) = (0.0, 1.0);
        let first = off(self.at(low))?;
        if first * off(self.at(high))? >= 0.0 {
            return Ok(None);
        }
        for _ in 0..60 {
            let middle = 0.5 * (low + high);
            if off(self.at(middle))? * first > 0.0 {
                low = middle;
            } else {
                high = middle;
            }
        }
        Ok(Some(0.5 * (low + high)))
    }
}

/// Moves the end of `edge` at `from` to `to`, the fraction `f` along `run`.
fn cut_back(
    topo: &mut Topology,
    edge: EdgeId,
    run: &Run,
    f: f64,
    from: VertexId,
    to: VertexId,
) -> Result<(), OperationsError> {
    let curve = match &run.curve {
        EdgeCurve::NurbsCurve(curve) => {
            let (before, after) = curve_split(curve, run.parameter(f))?;
            let keep = if run.span.1 > run.span.0 {
                after
            } else {
                before
            };
            EdgeCurve::NurbsCurve(keep)
        }
        kept @ (EdgeCurve::Line | EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_)) => kept.clone(),
    };
    let data = topo.edge_mut(edge)?;
    if data.start() == from {
        data.set_start(to);
    } else {
        data.set_end(to);
    }
    data.set_curve(curve);
    Ok(())
}

/// The other end of `edge` from `vertex`.
fn far_end(topo: &Topology, edge: EdgeId, vertex: VertexId) -> Result<VertexId, OperationsError> {
    let edge = topo.edge(edge)?;
    Ok(if edge.start() == vertex {
        edge.end()
    } else {
        edge.start()
    })
}

/// The two edges other than `edge` at `vertex`, where three meet: the one on
/// `face` and the other.
fn other_two(
    around: &Around,
    vertex: VertexId,
    edge: EdgeId,
    face: FaceId,
) -> Option<(EdgeId, EdgeId)> {
    let at = around.at.get(&vertex)?;
    let mut others = at.iter().copied().filter(|&e| e != edge);
    let (a, b) = (others.next()?, others.next()?);
    if at.len() != 3 {
        return None;
    }
    match (
        around.pair(a)?.contains(&face),
        around.pair(b)?.contains(&face),
    ) {
        (true, false) => Some((a, b)),
        (false, true) => Some((b, a)),
        _ => None,
    }
}

/// Reads the end `corner` of the rim `edge` between `cap` and `wall`.
fn read_end(
    topo: &Topology,
    around: &Around,
    edge: EdgeId,
    [cap, wall]: [FaceId; 2],
    corner: VertexId,
) -> Result<Option<End>, OperationsError> {
    let found = || {
        let (on_cap, wall_side) = other_two(around, corner, edge, cap)?;
        let side = around.past(on_cap, cap)?;
        (around.past(wall_side, wall)? == side).then_some((on_cap, wall_side, side))
    };
    let Some((on_cap, wall_side, side)) = found() else {
        return Ok(None);
    };
    let top = far_end(topo, on_cap, corner)?;
    let Some((cap_round, across)) = other_two(around, top, on_cap, cap) else {
        return Ok(None);
    };
    let low = far_end(topo, across, top)?;
    let rest = || {
        let round = around.past(cap_round, cap)?;
        let (round_flat, side_flat) = other_two(around, low, across, round)?;
        let flat = around.past(round_flat, round)?;
        let meet = around.past(across, round)? == side && around.past(side_flat, flat)? == side;
        meet.then_some((round, round_flat, side_flat, flat))
    };
    let Some((round, round_flat, side_flat, flat)) = rest() else {
        return Ok(None);
    };
    let straight = is_straight(topo, topo.edge(cap_round)?)?
        && is_straight(topo, topo.edge(round_flat)?)?
        && topo.face(flat)?.surface().is_planar()
        && matches!(topo.face(round)?.surface(), FaceSurface::Cylinder(_));
    Ok(straight.then_some(End {
        corner,
        top,
        low,
        on_cap,
        across,
        cap_round,
        round_flat,
        wall_side,
        side_flat,
        round,
        side,
        flat,
    }))
}

/// Reads the rim `edge`: a convex arc between a plane cap and a wall that
/// turns about the cap's normal, with a tighter round at each end.
fn read_rim(
    topo: &Topology,
    around: &Around,
    edge: EdgeId,
) -> Result<Option<Rim>, OperationsError> {
    let data = topo.edge(edge)?;
    let EdgeCurve::Circle(circle) = data.curve() else {
        return Ok(None);
    };
    let (Some([a, b]), false) = (around.pair(edge), data.start() == data.end()) else {
        return Ok(None);
    };
    let turns = |face: FaceId| -> Result<bool, OperationsError> {
        let (origin, axis) = match topo.face(face)?.surface() {
            FaceSurface::Cylinder(c) => (c.origin(), c.axis()),
            FaceSurface::Cone(c) => (c.apex(), c.axis()),
            FaceSurface::Plane { .. }
            | FaceSurface::Sphere(_)
            | FaceSurface::Torus(_)
            | FaceSurface::Nurbs(_) => return Ok(false),
        };
        Ok(axis.cross(circle.normal()).length() < ANGLE
            && (origin - circle.center()).cross(axis).length() < NEAR)
    };
    let (cap, wall) = if turns(a)? { (b, a) } else { (a, b) };
    if !topo.face(cap)?.surface().is_planar() || !turns(wall)? {
        return Ok(None);
    }
    let start = topo.vertex(data.start())?.point();
    let up = outward(topo, cap, start)?;
    let side = outward(topo, wall, start)?;
    let turn = up.cross(side).length().atan2(up.dot(side));
    if up.cross(circle.normal()).length() > ANGLE
        || side.dot(start - circle.center()) <= 0.0
        || !(0.05..PI - 0.05).contains(&turn)
    {
        return Ok(None);
    }
    let (Some(one), Some(two)) = (
        read_end(topo, around, edge, [cap, wall], data.start())?,
        read_end(topo, around, edge, [cap, wall], data.end())?,
    ) else {
        return Ok(None);
    };
    let (t0, t1) = data
        .curve()
        .domain_with_endpoints(start, topo.vertex(data.end())?.point());
    Ok(Some(Rim {
        edge,
        circle: circle.clone(),
        cap,
        wall,
        up,
        turn,
        length: (t1 - t0).abs() * circle.radius(),
        ends: [one, two],
    }))
}

/// The torus that rounds `rim` at `r`.
fn rim_round(rim: &Rim, r: f64) -> Option<Round> {
    // In the half plane through the axis: the wall's normal is
    // `(sin turn, cos turn)`, out and up, and the tube's middle lies `r` in
    // from it and `r` under the cap.
    let (sin, cos) = rim.turn.sin_cos();
    let ring = rim.circle.radius() - r * (1.0 - cos) / sin;
    (ring > 1e-3 * r).then(|| Round {
        centre: rim.circle.center() - rim.up * r,
        up: rim.up,
        ring,
        r,
        foot: r.madd(sin, ring),
        depth: r * (1.0 - cos),
    })
}

/// A corner's patch and its sides.
struct Patch {
    surface: NurbsSurface,
    /// From `B` to `E` on the flat, `D` to `E` on `W`, `A` to `D` on the
    /// torus.
    on_flat: NurbsCurve,
    on_side: NurbsCurve,
    on_torus: NurbsCurve,
}

/// Where a corner's patch meets the faces round it.
struct Corner {
    a: Point3,
    b: Point3,
    d: Point3,
    e: Point3,
    /// The middle of `R`'s section.
    middle: Point3,
    /// Where `D` and `E` lie on their edges.
    d_run: (Run, f64),
    e_run: (Run, f64),
    patch: Patch,
}

/// `W`'s section through a point: one parameter held, the other run from the
/// wall's side to the flat's.
struct Section {
    holds_v: bool,
    held: f64,
    from: f64,
    to: f64,
    /// Which way the held parameter goes from the cap.
    down: f64,
}

impl Section {
    fn at(&self, s: f64) -> (f64, f64) {
        let run = s.madd(self.to - self.from, self.from);
        if self.holds_v {
            (run, self.held)
        } else {
            (self.held, run)
        }
    }
}

/// The span of a surface's parameters round a closed way, if it closes.
fn periods(surface: &FaceSurface) -> [Option<f64>; 2] {
    match surface {
        FaceSurface::Cylinder(_) | FaceSurface::Cone(_) => [Some(2.0 * PI), None],
        FaceSurface::Plane { .. }
        | FaceSurface::Sphere(_)
        | FaceSurface::Torus(_)
        | FaceSurface::Nurbs(_) => [None, None],
    }
}

/// `W`'s section through `d`, on the edge it shares with the wall, to the one
/// it shares with the flat, and where it meets that.
fn section_of_side(
    topo: &Topology,
    end: &End,
    d: Point3,
) -> Result<Option<(Section, Run, f64)>, OperationsError> {
    let surface = topo.face(end.side)?.surface();
    let project = |p: Point3| {
        surface
            .project_point(p)
            .ok_or_else(|| OperationsError::InvalidInput {
                reason: "a round beside a rim is flat".into(),
            })
    };
    let periods = periods(surface);
    // From one parameter to the next, the near way round.
    let step = |from: f64, to: f64, period: Option<f64>| {
        let by = to - from;
        period.map_or(by, |period| (by / period).round().madd(-period, by))
    };
    let wall_run = Run::read(topo, end.wall_side, end.corner)?;
    let (here, far) = (project(d)?, project(wall_run.at(1.0))?);
    let moved = [
        step(here.0, far.0, periods[0]),
        step(here.1, far.1, periods[1]),
    ];
    // The parameter that stays along the edge is the one the section runs.
    let size = |k: usize| match surface {
        FaceSurface::Nurbs(n) => {
            let (low, high) = if k == 0 { n.domain_u() } else { n.domain_v() };
            high - low
        }
        _ => 1.0,
    };
    let holds_v = match [0, 1].map(|k| (moved[k] / size(k)).abs() < 1e-4) {
        [true, false] => true,
        [false, true] => false,
        _ => return Ok(None),
    };
    let pick = |(u, v): (f64, f64)| if holds_v { (u, v) } else { (v, u) };
    let (from, held) = pick(here);
    let flat_run = Run::read(topo, end.side_flat, end.low)?;
    let off = |p: Point3| project(p).map(|uv| pick(uv).1 - held);
    let Some(f) = flat_run.crossing(&off)? else {
        return Ok(None);
    };
    let period = periods[usize::from(!holds_v)];
    let to = from + step(from, pick(project(flat_run.at(f))?).0, period);
    let down = if holds_v { moved[1] } else { moved[0] }.signum();
    Ok(Some((
        Section {
            holds_v,
            held,
            from,
            to,
            down,
        },
        flat_run,
        f,
    )))
}

/// Works out the corner at `end`. `None` where its faces are not tangent to
/// each other as the rounds here are, or an edge is too short for it.
fn corner_at(
    topo: &Topology,
    rim: &Rim,
    end: &End,
    round: &Round,
) -> Result<Option<Corner>, OperationsError> {
    // `A`: the torus's contact on the cap, where it meets `R`'s edge.
    let from = topo.vertex(end.top)?.point();
    let Some((way, length)) = way_from(topo, end.cap_round, end.top)? else {
        return Ok(None);
    };
    let off = from - rim.circle.center();
    let (half, rest) = (off.dot(way), off.dot(off) - round.ring * round.ring);
    let square = half * half - rest;
    if square <= 0.0 || rest <= 0.0 {
        return Ok(None);
    }
    let along = -half - square.sqrt();
    if along <= NEAR || along >= length - NEAR {
        return Ok(None);
    }
    let a = from + way * along;
    let FaceSurface::Cylinder(tube) = topo.face(end.round)?.surface() else {
        return Ok(None);
    };
    let tight = tube.radius();
    let middle = tube.origin() + tube.axis() * (a - tube.origin()).dot(tube.axis());
    // `B`: `R`'s section through `A`, on the flat.
    let low = topo.vertex(end.low)?.point();
    let Some((low_way, low_length)) = way_from(topo, end.round_flat, end.low)? else {
        return Ok(None);
    };
    let low_along = (a - low).dot(low_way);
    if low_along <= NEAR || low_along >= low_length - NEAR {
        return Ok(None);
    }
    let b = low + low_way * low_along;
    let (first, last) = ((a - middle).normalize()?, (b - middle).normalize()?);
    let bend_of = first.cross(last).length().atan2(first.dot(last));
    let flat = outward(topo, end.flat, b)?;
    let tangent = low_way.cross(way).length() < ANGLE
        && tube.axis().cross(way).length() < ANGLE
        && ((b - middle).length() - tight).abs() < NEAR
        && ((a - middle).length() - tight).abs() < NEAR
        && (first - rim.up).length() < ANGLE
        && (last - flat).length() < ANGLE
        && bend_of > 0.05;
    if !tangent || tight >= round.r * (1.0 - 1e-6) {
        return Ok(None);
    }
    // `D`: the torus's contact on the wall, where it meets `W`'s edge.
    let wall_run = Run::read(topo, end.wall_side, end.corner)?;
    let depth = |p: Point3| Ok((rim.circle.center() - p).dot(rim.up) - round.depth);
    let Some(d_at) = wall_run.crossing(&depth)? else {
        return Ok(None);
    };
    let d = wall_run.at(d_at);
    let Some((section, flat_run, e_at)) = section_of_side(topo, end, d)? else {
        return Ok(None);
    };
    let e = flat_run.at(e_at);
    let side = topo.face(end.side)?.surface();
    let side_normal = |p: Point3| outward(topo, end.side, p);
    let round_normal = |p: Point3| outward(topo, end.round, p);
    let torus_normal = |p: Point3| round.normal(p);
    if (round.nearest(d)? - d).length() > 10.0 * NEAR
        || (side_normal(d)? - torus_normal(d)?).length() > 1e-3
        || (side_normal(e)? - flat).length() > 1e-3
    {
        return Ok(None);
    }

    let lost = || OperationsError::InvalidInput {
        reason: "a round beside a rim has no parameters".into(),
    };
    let to_flat = (last - first * first.dot(last)).normalize()?;
    // `R`'s section and the way along it, by a fraction from the cap.
    let upper = |s: f64| {
        let (sin, cos) = (s * bend_of).sin_cos();
        (
            middle + (first * cos + to_flat * sin) * tight,
            to_flat * cos - first * sin,
        )
    };
    // `W`'s section, the way along it and the way down from it.
    let lower = |s: f64| -> Result<(Point3, Vec3, Vec3), OperationsError> {
        let (u, v) = section.at(s);
        let point = side.evaluate(u, v).ok_or_else(lost)?;
        let (du, dv) = (
            side.partial_u(u, v).ok_or_else(lost)?,
            side.partial_v(u, v).ok_or_else(lost)?,
        );
        let (runs, falls) = if section.holds_v { (du, dv) } else { (dv, du) };
        let runs = runs * (section.to - section.from).signum();
        Ok((
            point,
            runs.normalize()?,
            (falls * section.down).normalize()?,
        ))
    };
    let (d_on, d_along, d_down) = lower(0.0)?;
    if (d_on - d).length() > NEAR || (lower(1.0)?.0 - e).length() > NEAR {
        return Ok(None);
    }
    let leave = -way;
    let (Some(upper_lean), Some(lower_lean)) = (
        lean(&round_normal, &torus_normal, a, to_flat, leave, round.r)?,
        lean(&side_normal, &torus_normal, d, d_along, d_down, round.r)?,
    ) else {
        return Ok(None);
    };
    let fade = |s: f64| (1.0 - s).powi(2) * 2.0f64.madd(s, 1.0);
    let strip = |s: f64, t: f64| -> Result<Point3, OperationsError> {
        let (p, p_along) = upper(s);
        let (q, q_along, q_down) = lower(s)?;
        let out = leave + p_along * (upper_lean * fade(s));
        let into = q_down + q_along * (lower_lean * fade(s));
        let turn = out.cross(into).length().atan2(out.dot(into));
        let reach = (q - p).length() / (turn / 4.0).cos().powi(2);
        let u = 1.0 - t;
        Ok(p + (q - p) * (t * t * 2.0f64.madd(-t, 3.0))
            + out * (reach * t * u * u)
            + into * (-reach * t * t * u))
    };
    let mut grid: Vec<Vec<Point3>> = (0..ROWS).map(|_| Vec::with_capacity(COLUMNS)).collect();
    #[allow(clippy::cast_precision_loss)]
    // Closer together towards the ends, where the fit is loosest.
    let at = |k: usize, of: usize| {
        let x = k as f64 / (of - 1) as f64;
        x - 0.8 * (2.0 * PI * x).sin() / (2.0 * PI)
    };
    for column in 0..COLUMNS {
        let t = at(column, COLUMNS);
        let edge = strip(0.0, t)?;
        let on = round.nearest(edge)?;
        let normal = round.normal(on)?;
        // How the strip leaves its edge, four steps in.
        let h = 1e-3;
        let ahead = [1.0, 2.0, 3.0, 4.0].map(|k| strip(k * h, t).map(|p| p - edge));
        let [one, two, three, four] = ahead;
        let leaves = (one? * 48.0 - two? * 36.0 + three? * 16.0 - four? * 3.0) * (1.0 / (12.0 * h));
        let lift = normal * -leaves.dot(normal);
        for (row, points) in grid.iter_mut().enumerate() {
            let s = at(row, ROWS);
            points.push(strip(s, t)? + (on - edge) * fade(s) + lift * (s * (1.0 - s) * (1.0 - s)));
        }
    }
    let patch = fit(&grid, first)?;
    // Every side on its face, and nothing outside the part.
    for k in 0..=64 {
        let f = f64::from(k) / 64.0;
        let sides = [&patch.on_torus, &patch.on_side, &patch.on_flat].map(|curve| {
            let (t0, t1) = curve.domain();
            curve.evaluate(f.madd(t1 - t0, t0))
        });
        let [on_torus, on_side, on_flat] = sides;
        let (u, v) = side.project_point(on_side).ok_or_else(lost)?;
        let foot = side.evaluate(u, v).ok_or_else(lost)?;
        if (round.nearest(on_torus)? - on_torus).length() > NEAR
            || (foot - on_side).length() > NEAR
            || (on_flat - b).dot(flat).abs() > NEAR
        {
            return Ok(None);
        }
    }
    let inside = grid
        .iter()
        .flatten()
        .all(|&p| (p - a).dot(rim.up) < NEAR && (p - b).dot(flat) < NEAR);
    Ok(inside.then_some(Corner {
        a,
        b,
        d,
        e,
        middle,
        d_run: (wall_run, d_at),
        e_run: (flat_run, e_at),
        patch,
    }))
}

/// The surface through `grid`, its rows from the torus to the flat and its
/// columns from `R` to `W`, facing `out` at its first point.
fn fit(grid: &[Vec<Point3>], out: Vec3) -> Result<Patch, OperationsError> {
    let faces = (grid[1][0] - grid[0][0])
        .cross(grid[0][1] - grid[0][0])
        .dot(out)
        > 0.0;
    let turned: Vec<Vec<Point3>>;
    let rows = if faces {
        grid
    } else {
        turned = (0..COLUMNS)
            .map(|k| grid.iter().map(|row| row[k]).collect())
            .collect();
        &turned
    };
    let surface = interpolate_surface(rows, 3, 3)?;
    let net = surface.control_points();
    // A side of the net, along the rows or across them.
    let side = |across: bool, last: bool| {
        let k = match (last, across) {
            (false, _) => 0,
            (true, true) => COLUMNS - 1,
            (true, false) => ROWS - 1,
        };
        let (points, knots): (Vec<Point3>, _) = if across == faces {
            (net.iter().map(|row| row[k]).collect(), surface.knots_u())
        } else {
            (net[k].clone(), surface.knots_v())
        };
        let weights = vec![1.0; points.len()];
        NurbsCurve::new(3, knots.to_vec(), points, weights)
    };
    Ok(Patch {
        on_torus: side(false, false)?,
        on_flat: side(false, true)?,
        on_side: side(true, true)?,
        surface,
    })
}

/// Builds the round of `rim`. Returns its new faces, or `None` where its
/// ends are not corners this joins.
fn build(topo: &mut Topology, rim: &Rim, r: f64) -> Result<Option<Vec<FaceId>>, OperationsError> {
    let Some(round) = rim_round(rim, r) else {
        return Ok(None);
    };
    let (Some(one), Some(two)) = (
        corner_at(topo, rim, &rim.ends[0], &round)?,
        corner_at(topo, rim, &rim.ends[1], &round)?,
    ) else {
        return Ok(None);
    };
    let mut b = Builder {
        topo,
        reversed: false,
    };
    let mut faces = Vec::with_capacity(3);
    let mut sides = Vec::with_capacity(2);
    for (end, corner) in rim.ends.iter().zip([one, two]) {
        let [at_a, at_b, at_d, at_e] =
            [corner.a, corner.b, corner.d, corner.e].map(|p| b.vertex(p));
        if !shorten(b.topo, end.cap_round, end.top, at_a)?
            || !shorten(b.topo, end.round_flat, end.low, at_b)?
        {
            return Ok(None);
        }
        let (run, f) = &corner.d_run;
        cut_back(b.topo, end.wall_side, run, *f, end.corner, at_d)?;
        let (run, f) = &corner.e_run;
        cut_back(b.topo, end.side_flat, run, *f, end.low, at_e)?;
        let on_round = b.arc(corner.middle, at_a, at_b)?;
        let mut spline = |from, to, curve| {
            b.topo
                .add_edge(Edge::new(from, to, EdgeCurve::NurbsCurve(curve)))
        };
        let on_flat = spline(at_b, at_e, corner.patch.on_flat);
        let on_side = spline(at_d, at_e, corner.patch.on_side);
        let on_torus = spline(at_a, at_d, corner.patch.on_torus);
        b.splice(end.round, end.round_flat, &[end.across], on_round)?;
        b.splice(end.side, end.side_flat, &[end.across, end.on_cap], on_side)?;
        b.splice(end.flat, end.round_flat, &[], on_flat)?;
        faces.push(b.face(
            FaceSurface::Nurbs(corner.patch.surface),
            vec![
                OrientedEdge::new(on_round, true),
                OrientedEdge::new(on_flat, true),
                OrientedEdge::new(on_side, false),
                OrientedEdge::new(on_torus, false),
            ],
            end.round,
        )?);
        sides.push((at_a, at_d, on_torus));
    }
    let mut arc = |centre: Point3, radius: f64, from, to| -> Result<EdgeId, OperationsError> {
        let circle = &rim.circle;
        let circle = Circle3D::with_axes(
            centre,
            circle.normal(),
            radius,
            circle.u_axis(),
            circle.v_axis(),
        )?;
        Ok(b.topo
            .add_edge(Edge::new(from, to, EdgeCurve::Circle(circle))))
    };
    let centre = rim.circle.center();
    let on_cap = arc(centre, round.ring, sides[0].0, sides[1].0)?;
    let on_wall = arc(
        centre - rim.up * round.depth,
        round.foot,
        sides[0].1,
        sides[1].1,
    )?;
    b.splice(
        rim.cap,
        rim.ends[0].cap_round,
        &[rim.edge, rim.ends[0].on_cap, rim.ends[1].on_cap],
        on_cap,
    )?;
    b.splice(rim.wall, rim.ends[0].wall_side, &[rim.edge], on_wall)?;
    let torus = ToroidalSurface::with_axis(round.centre, round.ring, r, rim.up)?;
    faces.push(b.face(
        FaceSurface::Torus(torus),
        vec![
            OrientedEdge::new(on_cap, true),
            OrientedEdge::new(sides[1].2, true),
            OrientedEdge::new(on_wall, false),
            OrientedEdge::new(sides[0].2, false),
        ],
        rim.cap,
    )?);
    Ok(Some(faces))
}

/// Rounds `edges` of `solid` at `radius` where they are rims that end on
/// tighter rounds (see the module's notes): each rim with the two edges at
/// each of its ends. `None` where an edge is anything else.
///
/// # Errors
/// Returns an error if a lookup fails or the result is not the solid the
/// rounds leave.
pub fn fillet_between_rounds(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
) -> Result<Option<SolidId>, OperationsError> {
    if edges.len() < 5 || !topo.solid(solid)?.inner_shells().is_empty() {
        return Ok(None);
    }
    let around = Around::read(topo, solid)?;
    let mut left: HashSet<EdgeId> = edges.iter().copied().collect();
    let mut rims = Vec::new();
    for &edge in edges {
        if !left.contains(&edge) {
            continue;
        }
        let Some(rim) = read_rim(topo, &around, edge)? else {
            continue;
        };
        let with = [
            edge,
            rim.ends[0].on_cap,
            rim.ends[0].across,
            rim.ends[1].on_cap,
            rim.ends[1].across,
        ];
        if with.iter().all(|e| left.contains(e)) {
            for e in with {
                left.remove(&e);
            }
            rims.push(edge);
        }
    }
    if rims.is_empty() || !left.is_empty() {
        return Ok(None);
    }
    let copy = crate::copy::copy_solid(topo, solid)?;
    let (_, edge_map) = crate::blend_ops::copy_maps(topo, solid, copy)?;
    let deflection = 0.05 * radius;
    let before = crate::measure::solid_volume(topo, copy, deflection)?;
    let mut expected = 0.0;
    for edge in rims {
        let Some(&edge) = edge_map.get(&edge) else {
            return Ok(None);
        };
        // Read again: a rim before it may have shortened its neighbours.
        let around = Around::read(topo, copy)?;
        let Some(rim) = read_rim(topo, &around, edge)? else {
            return Ok(None);
        };
        let touched: HashSet<FaceId> = [rim.cap, rim.wall]
            .into_iter()
            .chain(rim.ends.iter().flat_map(|e| [e.round, e.side, e.flat]))
            .collect();
        // About what the rounds take off: their section times the edges.
        let mut length = rim.length;
        for end in &rim.ends {
            for edge in [end.on_cap, end.across] {
                length += crate::measure::edge_length(topo, edge)?;
            }
        }
        let half = 0.5 * rim.turn;
        expected += radius * radius * (half.tan() - half) * length;
        let Some(new) = build(topo, &rim, radius)? else {
            return Ok(None);
        };
        topo.pcurves_mut().remove_faces(&touched);
        let shell = topo.solid(copy)?.outer_shell();
        let mut faces = topo.shell(shell)?.faces().to_vec();
        faces.extend(new);
        *topo.shell_mut(shell)? = Shell::new(faces)?;
    }
    let report = crate::validate::validate_solid(topo, copy)?;
    if !report.is_valid() {
        return Err(OperationsError::NonManifoldResult);
    }
    // The validation reads the wires of plane faces alone. A notch in the
    // wall that the round comes down over shows in the wall's own outline.
    for face in brepkit_topology::explorer::solid_faces(topo, copy)? {
        if let Some(crossing) = check_face_wire_crossings(topo, face, 1e-6)?.first() {
            return Err(OperationsError::InvalidInput {
                reason: format!("rounding a rim between rounds: {}", crossing.description),
            });
        }
    }
    let taken = before - crate::measure::solid_volume(topo, copy, deflection)?;
    if !(0.6 * expected..1.2 * expected).contains(&taken) {
        return Err(OperationsError::InvalidInput {
            reason: format!("rounding a rim between rounds took off {taken}, not about {expected}"),
        });
    }
    Ok(Some(copy))
}
