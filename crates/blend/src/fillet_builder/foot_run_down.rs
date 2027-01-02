//! A round run under the foot of a boss: the boss's wall meets the band.
//!
//! A boss standing on a plane face beside a rounded edge may reach over the
//! round's contact with that face. The trim leaves the boss's foot, a hole of
//! the face, crossing the face's outline. Between the two crossings the foot
//! hangs over the band: the boss's wall is carried on down to the band, and
//! ends on its intersection with it. The face keeps its outline where the
//! boss does not cover it and the foot where it lies inside the outline
//! (falling into pieces where the foot crosses from side to side), and the
//! band ends on the intersection in place of the covered stretch of its
//! contact, the seam between two bands covered so cut where the wall crosses
//! it. Where a corner of the foot hangs over a band, the edge the boss's two
//! walls meet in runs down to the band there too.
//!
//! A wall runs down along its rulings, or, where it is extruded along the
//! foot (its rulings lie along the face), along its profile. The band round a
//! whole rim has a seam of its own, which the wall over it cuts.

use std::collections::HashSet;

use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::knot_ops::curve_split;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::face::{Face, FaceId, FaceSurface};
use brepkit_topology::vertex::{Vertex, VertexId};
use brepkit_topology::wire::{OrientedEdge, Wire, WireId};

use super::wall_run_up::{
    band_crossing_on_edge, band_meets_wall, edge_curve, edge_piece, nearest_param, one_use,
    path_meets_band, run_on_surface, surface_offset,
};
use super::{EdgeReads, straight_edge};
use crate::BlendError;

/// Points an edge is read at for its crossings and its outline.
const SAMPLES: usize = 512;

/// How near two points are one, over the size of a run (one at least).
const NEAR: f64 = 1e-6;

/// How far a contact fitted along a straight edge may stand off its chord and
/// still be cut as a line.
const STRAIGHT: f64 = 1e-7;

/// A run this short lies within a tenth of a nanometre or so of its chord: the
/// seam band a file's digits leave between two walls carrying on.
const SHORT: f64 = 1e-4;

/// Has the boss standing on each plane face meet the bands its foot reaches
/// over. Returns the faces left, a face in pieces among them.
pub(super) fn run_feet_down(
    topo: &mut Topology,
    mut faces: Vec<FaceId>,
    input_edges: &HashSet<EdgeId>,
) -> Result<Vec<FaceId>, BlendError> {
    let mut k = 0;
    while k < faces.len() {
        let holes = topo.face(faces[k])?.inner_wires().to_vec();
        for hole in holes {
            let Some(plan) = plan(topo, &faces, faces[k], hole, input_edges)? else {
                continue;
            };
            if let Some(pieces) = build(topo, &faces, faces[k], hole, &plan)? {
                log::debug!("face {:?}: a boss's foot runs down to the bands", faces[k]);
                faces.splice(k..=k, pieces);
                // The first piece again: another boss may stand on it.
                k = k.wrapping_sub(1);
                break;
            }
        }
        k = k.wrapping_add(1);
    }
    Ok(faces)
}

/// Where a foot's edge crosses a contact: the parameter on each, and the
/// point. A crossing at a vertex of the foot leaves the foot uncut there.
struct Crossing {
    foot: EdgeId,
    vertex: Option<VertexId>,
    t: f64,
    contact: EdgeId,
    tc: f64,
    at: Point3,
}

/// An end of a stretch of a foot's edge over the bands: where the foot
/// crosses a contact, or a corner of the foot hanging over a band.
#[derive(Clone, Copy)]
enum End {
    Crossing(usize),
    Corner(VertexId),
}

/// Where the boss's walls at a corner of its foot meet the band under it, and
/// the edge of theirs up from there, where one runs down to it.
struct Corner {
    vertex: VertexId,
    at: Point3,
    edge: Option<EdgeCurve>,
}

/// One stretch of a foot's edge over the bands, in the edge's own direction:
/// its wall, run on down, and each band under it with its intersection with
/// the wall.
struct Run {
    foot: EdgeId,
    ends: [End; 2],
    /// Whether the wall runs up an edge of its own at each end.
    rises: [bool; 2],
    wall: (FaceId, WireId),
    surface: FaceSurface,
    /// Each band under the run, in order, and its intersection.
    bands: Vec<((FaceId, WireId), EdgeCurve)>,
    /// Between each two bands: their seam, the contact vertex it starts from,
    /// and where the wall crosses it.
    seams: Vec<(EdgeId, VertexId, f64, Point3)>,
}

struct Plan {
    crossings: Vec<Crossing>,
    corners: Vec<Corner>,
    runs: Vec<Run>,
}

/// An edge's parameters from its start to its end. A whole circle or ellipse
/// need not start at its curve's own zero.
fn span(curve: &EdgeCurve, a: Point3, b: Point3) -> (f64, f64) {
    let start = match curve {
        EdgeCurve::Circle(circle) => circle.project(a),
        EdgeCurve::Ellipse(ellipse) => ellipse.project(a),
        EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => return curve.domain_with_endpoints(a, b),
    };
    if (b - a).length() <= 1e-9 {
        (start, start + std::f64::consts::TAU)
    } else {
        curve.domain_with_endpoints(a, b)
    }
}

/// An edge's points, evenly over its domain.
fn points(topo: &Topology, edge: EdgeId) -> Result<Vec<Point3>, BlendError> {
    let (curve, a, b) = edge_curve(topo, topo.edge(edge)?)?;
    let count = if matches!(curve, EdgeCurve::Line) {
        1
    } else {
        SAMPLES
    };
    let (t0, t1) = span(&curve, a, b);
    Ok((0..=count)
        .map(|k| curve.evaluate_with_endpoints(fraction(k, count, t0, t1), a, b))
        .collect())
}

/// `t0` to `t1`, `k` of `count` parts along.
fn fraction(k: usize, count: usize, t0: f64, t1: f64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let f = k as f64 / count as f64;
    t0 + (t1 - t0) * f
}

/// A wire's outline as points, in its own order.
fn outline(topo: &Topology, wire: WireId) -> Result<Vec<Point3>, BlendError> {
    let mut ring = Vec::new();
    for oe in topo.wire(wire)?.edges() {
        let mut run = points(topo, oe.edge())?;
        if !oe.is_forward() {
            run.reverse();
        }
        run.pop();
        ring.extend(run);
    }
    Ok(ring)
}

/// Whether `p` lies inside the ring, all of them given in two parameters.
fn inside(ring: &[(f64, f64)], p: (f64, f64)) -> bool {
    let mut within = false;
    for (k, &a) in ring.iter().enumerate() {
        let b = ring[(k + 1) % ring.len()];
        if (a.1 > p.1) != (b.1 > p.1) && p.0 < a.0 + (b.0 - a.0) * (p.1 - a.1) / (b.1 - a.1) {
            within = !within;
        }
    }
    within
}

/// A plane's two directions, to read points of it by.
fn frame(normal: Vec3) -> Option<(Vec3, Vec3)> {
    let off = if normal.x().abs() < 0.6 {
        Vec3::new(1.0, 0.0, 0.0)
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };
    let x = normal.cross(off).normalize().ok()?;
    Some((x, normal.cross(x)))
}

/// Whether a surface's parameters each run round a whole turn.
fn turns(surface: &FaceSurface) -> (bool, bool) {
    match surface {
        FaceSurface::Cylinder(_) | FaceSurface::Cone(_) | FaceSurface::Sphere(_) => (true, false),
        FaceSurface::Torus(_) => (true, true),
        FaceSurface::Plane { .. } | FaceSurface::Nurbs(_) => (false, false),
    }
}

/// Points of the band's surface in its own parameters, each a whole turn from
/// `first` at most.
fn on_band(
    band: &FaceSurface,
    at: &[Point3],
    first: Option<(f64, f64)>,
) -> Option<Vec<(f64, f64)>> {
    let turn = std::f64::consts::TAU;
    let (round_u, round_v) = turns(band);
    let mut last = first;
    let mut read = Vec::with_capacity(at.len());
    for &p in at {
        let (mut u, mut v) = band.project_point(p)?;
        if let Some((lu, lv)) = last {
            if round_u {
                u += turn * ((lu - u) / turn).round();
            }
            if round_v {
                v += turn * ((lv - v) / turn).round();
            }
        }
        last = Some((u, v));
        read.push((u, v));
    }
    Some(read)
}

/// Whether the points, read on the band by [`on_band`], all lie in its
/// `region`, the same whole turns away from where they were read.
fn lies_in(band: &FaceSurface, region: &[(f64, f64)], points: &[(f64, f64)]) -> bool {
    let turn = std::f64::consts::TAU;
    let (round_u, round_v) = turns(band);
    let shifts = |round: bool| if round { &[0.0, -1.0, 1.0][..] } else { &[0.0] };
    shifts(round_u).iter().any(|du| {
        shifts(round_v).iter().any(|dv| {
            points
                .iter()
                .all(|p| inside(region, (p.0 + du * turn, p.1 + dv * turn)))
        })
    })
}

/// The seam of the band round the closed contact `contact`, an edge the band
/// runs both ways, and the vertex it starts from there. `None` for an open
/// contact.
fn own_seam(
    topo: &Topology,
    contact: EdgeId,
    contacts: &[(EdgeId, (FaceId, WireId))],
) -> Result<Option<(EdgeId, VertexId)>, BlendError> {
    let edge = topo.edge(contact)?;
    let corner = edge.start();
    let Some(&(_, (_, wire))) = contacts.iter().find(|c| c.0 == contact) else {
        return Ok(None);
    };
    if edge.end() != corner {
        return Ok(None);
    }
    let band = topo.wire(wire)?.edges();
    for oe in band {
        let edge = topo.edge(oe.edge())?;
        if oe.edge() != contact
            && (edge.start() == corner || edge.end() == corner)
            && band.iter().filter(|o| o.edge() == oe.edge()).count() == 2
        {
            return Ok(Some((oe.edge(), corner)));
        }
    }
    Ok(None)
}

/// The centre and radius of the circle the points of a flat curve lie on (an
/// exact round's contact is a circle written as a B-spline), `None` where they
/// lie on none.
fn round(at: &[Point3]) -> Option<(Point3, f64)> {
    let third = at.len() / 3;
    let (a, b, c) = (*at.first()?, *at.get(third)?, *at.get(2 * third)?);
    let (ab, ac) = (b - a, c - a);
    let square = ab.cross(ac);
    let size = 2.0 * square.dot(square);
    if size <= 1e-24 {
        return None;
    }
    let to = (square.cross(ab) * ac.dot(ac) + ac.cross(square) * ab.dot(ab)) * (1.0 / size);
    let (centre, radius) = (a + to, to.length());
    at.iter()
        .all(|&p| ((p - centre).length() - radius).abs() <= 1e-9 * radius.max(1.0))
        .then_some((centre, radius))
}

/// Where the edge `foot` crosses the straight or round edge `contact`, both
/// in the plane with `normal`. `None` for a contact of another kind, or one
/// the foot meets at the contact's end.
fn crossings_with(
    topo: &Topology,
    foot: EdgeId,
    contact: EdgeId,
    normal: Vec3,
    tol: f64,
) -> Result<Option<Vec<Crossing>>, BlendError> {
    let (curve, a, b) = edge_curve(topo, topo.edge(foot)?)?;
    let (line, p, q) = edge_curve(topo, topo.edge(contact)?)?;
    let along = q - p;
    let side: Box<dyn Fn(Point3) -> f64> = match &line {
        EdgeCurve::Line | EdgeCurve::Ellipse(_) | EdgeCurve::NurbsCurve(_)
            if straight_edge(topo, topo.edge(contact)?, STRAIGHT)? =>
        {
            let across = normal.cross(along).normalize()?;
            Box::new(move |x: Point3| (x - p).dot(across))
        }
        EdgeCurve::Circle(circle) => {
            let (centre, radius) = (circle.center(), circle.radius());
            Box::new(move |x: Point3| (x - centre).length() - radius)
        }
        EdgeCurve::Line | EdgeCurve::Ellipse(_) | EdgeCurve::NurbsCurve(_) => {
            let Some((centre, radius)) = round(&points(topo, contact)?) else {
                return Ok(None);
            };
            Box::new(move |x: Point3| (x - centre).length() - radius)
        }
    };
    let (t0, t1) = span(&curve, a, b);
    let (s0, s1) = span(&line, p, q);
    let at = |t: f64| curve.evaluate_with_endpoints(t, a, b);
    let mut found = Vec::new();
    let mut last = side(at(t0));
    for k in 1..=SAMPLES {
        let (mut lo, mut hi) = (
            fraction(k - 1, SAMPLES, t0, t1),
            fraction(k, SAMPLES, t0, t1),
        );
        let next = side(at(hi));
        let crosses = (last <= 0.0) != (next <= 0.0);
        let low = last <= 0.0;
        last = next;
        if !crosses {
            continue;
        }
        for _ in 0..100 {
            let middle = f64::midpoint(lo, hi);
            if (side(at(middle)) <= 0.0) == low {
                lo = middle;
            } else {
                hi = middle;
            }
        }
        let t = f64::midpoint(lo, hi);
        let x = at(t);
        let (tc, gap) = nearest_param((&line, p, q), (s0, s1), x);
        if gap > tol {
            continue;
        }
        let by = |end: Point3| (end - x).length() <= 10.0 * tol;
        if by(p) || by(q) {
            return Ok(None);
        }
        // Read at the foot's vertex instead.
        if by(a) || by(b) {
            continue;
        }
        found.push(Crossing {
            foot,
            vertex: None,
            t,
            contact,
            tc,
            at: x,
        });
    }
    let start = topo.edge(foot)?.start();
    let (tc, gap) = nearest_param((&line, p, q), (s0, s1), a);
    if gap <= 10.0 * tol {
        if (a - p).length() <= 10.0 * tol || (a - q).length() <= 10.0 * tol {
            return Ok(None);
        }
        found.push(Crossing {
            foot,
            vertex: Some(start),
            t: t0,
            contact,
            tc,
            at: a,
        });
    }
    Ok(Some(found))
}

/// The way a wall runs down past its foot from a point of the foot.
enum Descent {
    /// Straight, along this direction.
    Line(Point3, Vec3),
    /// Along the wall's own profile: a wall extruded along the foot.
    Profile {
        curve: NurbsCurve,
        from: f64,
        /// Its parameter's reach from there, signed.
        reach: f64,
    },
}

impl Descent {
    /// The point `s` along: a length down a line, a share of a profile.
    fn at(&self, s: f64) -> Point3 {
        match self {
            Self::Line(p, way) => *p + *way * s,
            Self::Profile { curve, from, reach } => curve.evaluate(from + reach * s),
        }
    }

    /// Where it comes down on the band past its contact `reads`. The band
    /// leaves the face there along the face, so it is no deeper under a point
    /// than the point is far from the contact.
    fn meets(&self, band: &FaceSurface, reads: &EdgeReads<'_>, tol: f64) -> Option<f64> {
        let (off, _) = reads.nearest(self.at(0.0));
        if off <= 1e-9 {
            return Some(0.0);
        }
        let reach = match self {
            Self::Line(..) => 4.0 * off,
            Self::Profile { .. } => 1.0,
        };
        path_meets_band(band, |s| self.at(s), reach, tol)
    }

    /// The edge up it, from the point `s` along to its start.
    fn edge(&self, s: f64) -> Result<EdgeCurve, BlendError> {
        let Self::Profile { curve, from, reach } = self else {
            return Ok(EdgeCurve::Line);
        };
        let (lo, hi) = (from.min(from + reach * s), from.max(from + reach * s));
        let (t0, t1) = curve.domain();
        let near = 1e-12 * (t1 - t0);
        let mut piece = curve.clone();
        if hi < t1 - near {
            piece = curve_split(&piece, hi)?.0;
        }
        if lo > t0 + near {
            piece = curve_split(&piece, lo)?.1;
        }
        if *reach > 0.0 {
            // Down its parameter's way: turned to run up.
            let (t0, t1) = piece.domain();
            piece = NurbsCurve::new(
                piece.degree(),
                piece.knots().iter().rev().map(|k| t0 + t1 - k).collect(),
                piece.control_points().iter().rev().copied().collect(),
                piece.weights().iter().rev().copied().collect(),
            )?;
        }
        Ok(EdgeCurve::NurbsCurve(piece))
    }
}

/// The curve across the rulings of a wall straight in one direction, at the
/// ruling's parameter `at`.
fn profile(nurbs: &NurbsSurface, along_u: bool, at: f64) -> Option<NurbsCurve> {
    let (points, weights) = (nurbs.control_points(), nurbs.weights());
    let ((lo, hi), degree, knots) = if along_u {
        (nurbs.domain_v(), nurbs.degree_u(), nurbs.knots_u())
    } else {
        (nurbs.domain_u(), nurbs.degree_v(), nurbs.knots_v())
    };
    let f = (at - lo) / (hi - lo);
    let count = if along_u {
        points.len()
    } else {
        points[0].len()
    };
    let read = |k: usize, end: usize| {
        if along_u {
            (points[k][end], weights[k][end])
        } else {
            (points[end][k], weights[end][k])
        }
    };
    let (rows, cols) = (points.len(), points[0].len());
    if (if along_u { cols } else { rows }) != 2 {
        return None;
    }
    let mut row = Vec::with_capacity(count);
    let mut row_weights = Vec::with_capacity(count);
    for k in 0..count {
        let ((p, w), (q, _)) = (read(k, 0), read(k, 1));
        row.push(p + (q - p) * f);
        row_weights.push(w);
    }
    NurbsCurve::new(degree, knots.to_vec(), row, row_weights).ok()
}

/// The way a wall runs down past its foot at `p`, a point of the foot's edge
/// whose chord is `along`: along its rulings, square to the edge in a plane,
/// or along its profile where its rulings lie along the face.
fn down(wall: &FaceSurface, p: Point3, along: Vec3, out: Vec3) -> Option<Descent> {
    let way = match wall {
        FaceSurface::Plane { normal, .. } => normal.cross(along),
        FaceSurface::Cylinder(cylinder) => cylinder.axis(),
        FaceSurface::Cone(cone) => cone.apex() - p,
        FaceSurface::Nurbs(nurbs) => {
            let (u, v) = wall.project_point(p)?;
            let ((u0, u1), (v0, v1)) = (nurbs.domain_u(), nurbs.domain_v());
            let along_u = nurbs.degree_v() == 1;
            let ruling = if along_u {
                nurbs.evaluate(u, v1) - nurbs.evaluate(u, v0)
            } else if nurbs.degree_u() == 1 {
                nurbs.evaluate(u1, v) - nurbs.evaluate(u0, v)
            } else {
                return None;
            };
            if ruling.normalize().ok()?.dot(out).abs() > 1e-6 {
                ruling
            } else {
                let (at, from, (t0, t1)) = if along_u {
                    (v, u, (u0, u1))
                } else {
                    (u, v, (v0, v1))
                };
                let curve = profile(nurbs, along_u, at)?;
                let lean = curve.tangent(from).ok()?.dot(out);
                let reach = if lean > 0.0 { t0 - from } else { t1 - from };
                // A wall that all but lies along the face does not stand on
                // it, and one that ends at its foot does not run on.
                return (lean.abs() > 0.1 && reach.abs() > 1e-9 * (t1 - t0))
                    .then_some(Descent::Profile { curve, from, reach });
            }
        }
        FaceSurface::Sphere(_) | FaceSurface::Torus(_) => return None,
    };
    let way = way.normalize().ok()?;
    let lean = way.dot(out);
    // A wall that all but lies along the face does not stand on it.
    (lean.abs() > 0.1).then_some(Descent::Line(p, if lean > 0.0 { -way } else { way }))
}

/// The point of the foot, in the face through `origin`, that the wall runs
/// down from to its point `x`.
fn foot_above(
    wall: &FaceSurface,
    x: Point3,
    along: Vec3,
    out: Vec3,
    origin: Point3,
) -> Option<Point3> {
    const SAMPLES: usize = 200;
    let height = |p: Point3| (p - origin).dot(out);
    match down(wall, x, along, out)? {
        Descent::Line(_, way) => Some(x + way * (-height(x) / way.dot(out))),
        Descent::Profile { curve, from, reach } => {
            let (t0, t1) = curve.domain();
            let up = if reach > 0.0 { t0 } else { t1 };
            let at = |k: usize| fraction(k, SAMPLES, from, up);
            let k = (1..=SAMPLES).find(|&k| height(curve.evaluate(at(k))) >= 0.0)?;
            let (mut lo, mut hi) = (at(k - 1), at(k));
            for _ in 0..100 {
                let middle = f64::midpoint(lo, hi);
                if height(curve.evaluate(middle)) >= 0.0 {
                    hi = middle;
                } else {
                    lo = middle;
                }
            }
            Some(curve.evaluate(f64::midpoint(lo, hi)))
        }
    }
}

/// Plans the foot `hole` of the plane face `face` run down to the bands it
/// reaches over. `None` where it reaches over none, or not so: no boss, a wall that does not run on, a band the
/// wall misses.
#[allow(clippy::too_many_lines)]
fn plan(
    topo: &Topology,
    faces: &[FaceId],
    face: FaceId,
    hole: WireId,
    input_edges: &HashSet<EdgeId>,
) -> Result<Option<Plan>, BlendError> {
    let data = topo.face(face)?;
    let Some(out) = data.effective_plane_normal() else {
        return Ok(None);
    };
    let outer = topo.wire(data.outer_wire())?.edges().to_vec();
    let foot = topo.wire(hole)?.edges().to_vec();
    let mut contacts = Vec::new();
    for oe in &outer {
        if input_edges.contains(&oe.edge()) {
            continue;
        }
        if let Some(band) = one_use(topo, faces, face, oe.edge())?
            && !topo.face(band.0)?.surface().is_planar()
        {
            contacts.push((oe.edge(), band));
        }
    }
    if contacts.is_empty() {
        return Ok(None);
    }
    let Some((x, y)) = frame(out) else {
        return Ok(None);
    };
    let Some(origin) = outline(topo, hole)?.first().copied() else {
        return Ok(None);
    };
    let flat = |p: Point3| ((p - origin).dot(x), (p - origin).dot(y));
    let ring: Vec<_> = outline(topo, data.outer_wire())?
        .into_iter()
        .map(flat)
        .collect();
    let foot_ring: Vec<_> = outline(topo, hole)?.into_iter().map(flat).collect();
    let mut crossings: Vec<Crossing> = Vec::new();
    for oe in &foot {
        for &(contact, _) in &contacts {
            // A contact the boss does not reach over, of any kind.
            if !points(topo, contact)?
                .iter()
                .any(|&p| inside(&foot_ring, flat(p)))
                && !straight_edge(topo, topo.edge(contact)?, STRAIGHT)?
            {
                continue;
            }
            let Some(found) = crossings_with(topo, oe.edge(), contact, out, NEAR)? else {
                return Ok(None);
            };
            crossings.extend(found);
        }
    }
    if crossings.is_empty() {
        return Ok(None);
    }
    let mut corners: Vec<Corner> = Vec::new();
    let mut runs = Vec::new();
    // A band round a closed contact has a seam of its own. Where the foot
    // covers the vertex it starts from, one wall crosses it, once.
    let own_seam = match outer.as_slice() {
        [only] => own_seam(topo, only.edge(), &contacts)?,
        _ => None,
    };
    let mut own_crossings = 0_usize;
    let size = foot_ring.iter().map(|p| p.0.hypot(p.1)).fold(1.0, f64::max);
    let near = NEAR * size;
    for oe in &foot {
        let foot_edge = topo.edge(oe.edge())?;
        let (curve, a, b) = edge_curve(topo, foot_edge)?;
        let (t0, t1) = span(&curve, a, b);
        if t0 > t1 {
            return Ok(None);
        }
        let at = |t: f64| curve.evaluate_with_endpoints(t, a, b);
        // The edge's stops in its own direction, and the stretches between
        // them that hang past the outline.
        let mut stops: Vec<(f64, End)> = crossings
            .iter()
            .enumerate()
            .filter(|(_, c)| c.foot == oe.edge() && c.vertex.is_none())
            .map(|(k, c)| (c.t, End::Crossing(k)))
            .collect();
        stops.sort_by(|p, q| p.0.total_cmp(&q.0));
        let end = |vertex: VertexId| {
            crossings
                .iter()
                .position(|c| c.vertex == Some(vertex))
                .map_or(End::Corner(vertex), End::Crossing)
        };
        stops.insert(0, (t0, end(foot_edge.start())));
        stops.push((t1, end(foot_edge.end())));
        for pair in stops.windows(2) {
            let ((ta, from), (tb, to)) = (pair[0], pair[1]);
            let middle = at(f64::midpoint(ta, tb));
            if inside(&ring, flat(middle)) {
                continue;
            }
            // The foot only touches the contact there, as far as the two are
            // read.
            let long = (at(tb) - middle).length().max((middle - at(ta)).length());
            if long <= near || !clear_of(topo, &contacts, middle, near)? {
                return Ok(None);
            }
            let Some(wall) = one_use(topo, faces, face, oe.edge())? else {
                return Ok(None);
            };
            // A boss: its wall stands up from the face.
            if outline(topo, topo.face(wall.0)?.outer_wire())?
                .iter()
                .any(|&p| (p - origin).dot(out) < -10.0 * near)
            {
                return Ok(None);
            }
            let Some(surface) = run_on_surface(topo.face(wall.0)?.surface(), 2.0) else {
                return Ok(None);
            };
            // Each end: the contact it is by, and where it comes down on its
            // band.
            let mut rises = [false; 2];
            let mut by = [(0, origin); 2];
            for (k, end) in [from, to].into_iter().enumerate() {
                by[k] = match end {
                    End::Crossing(c) => {
                        let c = &crossings[c];
                        let Some(index) = outer.iter().position(|o| o.edge() == c.contact) else {
                            return Ok(None);
                        };
                        (index, c.at)
                    }
                    End::Corner(vertex) => {
                        let p = topo.vertex(vertex)?.point();
                        let beside = neighbour(topo, wall.1, oe.edge(), vertex, k == 1)?;
                        // The wall runs on past the corner along the foot, or
                        // up an edge there.
                        let along_foot = foot.iter().any(|o| Some(o.edge()) == beside)
                            && beside != Some(oe.edge());
                        let way = if along_foot {
                            down(&surface, p, b - a, out)
                        } else {
                            rises[k] = true;
                            match beside {
                                Some(edge) if straight_edge(topo, topo.edge(edge)?, STRAIGHT)? => {
                                    let edge = topo.edge(edge)?;
                                    let up = if edge.start() == vertex {
                                        edge.end()
                                    } else {
                                        edge.start()
                                    };
                                    (p - topo.vertex(up)?.point())
                                        .normalize()
                                        .ok()
                                        .filter(|way| way.dot(out) < -0.1)
                                        .map(|way| Descent::Line(p, way))
                                }
                                // The profile of whichever of its two walls
                                // is extruded along the foot.
                                Some(edge) => {
                                    let own = down(&surface, p, b - a, out);
                                    if matches!(own, Some(Descent::Profile { .. })) {
                                        own
                                    } else {
                                        one_use(topo, faces, wall.0, edge)?
                                            .and_then(|(other, _)| topo.face(other).ok())
                                            .and_then(|other| run_on_surface(other.surface(), 2.0))
                                            .and_then(|other| down(&other, p, b - a, out))
                                            .filter(|way| matches!(way, Descent::Profile { .. }))
                                    }
                                }
                                None => None,
                            }
                        };
                        let Some(way) = way else {
                            return Ok(None);
                        };
                        let Some((index, s)) = comes_down(topo, &outer, &contacts, &way, near)?
                        else {
                            return Ok(None);
                        };
                        let x = way.at(s);
                        // Its edge lies on this wall too.
                        if [0.5, 1.0].iter().any(|f| {
                            surface_offset(&surface, way.at(s * f))
                                .is_none_or(|off| off.abs() > near)
                        }) {
                            return Ok(None);
                        }
                        let edge = if rises[k] { Some(way.edge(s)?) } else { None };
                        match corners.iter_mut().find(|c| c.vertex == vertex) {
                            Some(known) if (known.at - x).length() > near => return Ok(None),
                            Some(known) => known.edge = known.edge.take().or(edge),
                            None => corners.push(Corner {
                                vertex,
                                at: x,
                                edge,
                            }),
                        }
                        (index, x)
                    }
                };
            }
            // The contacts from one end to the other, the way the boss covers
            // them.
            let [(first, start_at), (last, end_at)] = by;
            let n = outer.len();
            let Some(chain) = [1, n - 1].into_iter().find_map(|step| {
                let mut chain = vec![first];
                while chain[chain.len() - 1] != last {
                    chain.push((chain[chain.len() - 1] + step) % n);
                }
                let covered = chain.windows(2).all(|pair| {
                    shared_vertex(topo, outer[pair[0]].edge(), outer[pair[1]].edge())
                        .and_then(|v| topo.vertex(v).ok())
                        .is_some_and(|v| inside(&foot_ring, flat(v.point())))
                });
                covered.then_some(chain)
            }) else {
                return Ok(None);
            };
            // Each band under it, and the seam between each two.
            let mut bands: Vec<(FaceId, WireId)> = Vec::new();
            let mut under = Vec::new();
            let mut seams = Vec::new();
            for (k, &index) in chain.iter().enumerate() {
                let Some(&(_, band)) = contacts.iter().find(|c| c.0 == outer[index].edge()) else {
                    return Ok(None);
                };
                let Some(&before) = bands.last() else {
                    bands.push(band);
                    under.push(outer[index].edge());
                    continue;
                };
                if before == band {
                    continue;
                }
                let Some(corner) =
                    shared_vertex(topo, outer[chain[k - 1]].edge(), outer[index].edge())
                else {
                    return Ok(None);
                };
                let beside = topo.wire(band.1)?.edges();
                let seam = topo.wire(before.1)?.edges().iter().find(|oe| {
                    beside.iter().any(|o| o.edge() == oe.edge())
                        && topo
                            .edge(oe.edge())
                            .is_ok_and(|e| e.start() == corner || e.end() == corner)
                });
                let Some(seam) = seam.map(OrientedEdge::edge) else {
                    return Ok(None);
                };
                let Some((t, x)) = band_crossing_on_edge(topo, &surface, seam, corner, near)?
                else {
                    return Ok(None);
                };
                seams.push((seam, corner, t, x));
                bands.push(band);
                under.push(outer[index].edge());
            }
            if let Some((seam, corner)) = own_seam
                && let Some((t, x)) = band_crossing_on_edge(topo, &surface, seam, corner, near)?
                && let Some(on_face) = foot_above(&surface, x, b - a, out, origin)
            {
                let (_, gap) = nearest_param((&curve, a, b), (ta, tb), on_face);
                if gap <= 10.0 * near {
                    own_crossings += 1;
                    seams.push((seam, corner, t, x));
                    bands.push(bands[0]);
                    under.push(under[0]);
                }
            }
            // The wall's intersection with each, by the foot's parameter.
            let mut stops = vec![(ta, start_at)];
            for &(.., x) in &seams {
                let Some(on_face) = foot_above(&surface, x, b - a, out, origin) else {
                    return Ok(None);
                };
                let (t, gap) = nearest_param((&curve, a, b), (ta, tb), on_face);
                if gap > 10.0 * near {
                    return Ok(None);
                }
                stops.push((t, x));
            }
            stops.push((tb, end_at));
            let mut met = Vec::with_capacity(bands.len());
            for ((band, &contact), pair) in bands.iter().zip(&under).zip(stops.windows(2)) {
                let reads = EdgeReads::new(topo, contact)?;
                let band_surface = topo.face(band.0)?.surface();
                let ((s0, p0), (s1, p1)) = (pair[0], pair[1]);
                let sample = |count: usize| -> Option<Vec<Point3>> {
                    (0..count)
                        .map(|k| {
                            if k == 0 {
                                return Some(p0);
                            } else if k + 1 == count {
                                return Some(p1);
                            }
                            let p = at(fraction(k, count - 1, s0, s1));
                            let way = down(&surface, p, b - a, out)?;
                            Some(way.at(way.meets(band_surface, &reads, near)?))
                        })
                        .collect()
                };
                // All of it on the band as it stands.
                let Some(through) = sample(33) else {
                    return Ok(None);
                };
                let Some(region) = on_band(band_surface, &outline(topo, band.1)?, None) else {
                    return Ok(None);
                };
                let Some(through) = on_band(band_surface, &through[1..32], region.first().copied())
                else {
                    return Ok(None);
                };
                if !lies_in(band_surface, &region, &through) {
                    return Ok(None);
                }
                // A torus is followed by its parallels, each of which the wall
                // must meet once.
                let followed = !matches!(band_surface, FaceSurface::Torus(_))
                    || through.windows(3).all(|run| {
                        let steps = [run[1].1 - run[0].1, run[2].1 - run[1].1];
                        steps[0] * steps[1] > 0.0
                    });
                let curve = if (p1 - p0).length() <= SHORT {
                    Some(EdgeCurve::Line)
                } else if surface.is_planar() && followed {
                    band_meets_wall(band_surface, &surface, p0, p1, near)
                } else {
                    crate::corner::fitted_crease(sample, &surface, band_surface)
                };
                let Some(curve) = curve else {
                    return Ok(None);
                };
                met.push((*band, curve));
            }
            runs.push(Run {
                foot: oe.edge(),
                ends: [from, to],
                rises,
                wall,
                surface,
                bands: met,
                seams,
            });
        }
    }
    if let Some((_, corner)) = own_seam {
        let covered = inside(&foot_ring, flat(topo.vertex(corner)?.point()));
        if own_crossings != usize::from(covered) {
            return Ok(None);
        }
    }
    // A point on a contact is a crossing where the foot hangs over on one
    // side of it alone; the foot only touches the contact at another.
    let passes = |k: usize| {
        let ends = runs.iter().flat_map(|run: &Run| run.ends);
        ends.filter(|end| matches!(end, End::Crossing(at) if *at == k))
            .count()
            == 1
    };
    if !(0..crossings.len()).all(passes) {
        return Ok(None);
    }
    Ok(Some(Plan {
        crossings,
        corners,
        runs,
    }))
}

/// Whether `p` lies farther than `tol` from each of the contacts.
fn clear_of(
    topo: &Topology,
    contacts: &[(EdgeId, (FaceId, WireId))],
    p: Point3,
    tol: f64,
) -> Result<bool, BlendError> {
    for &(contact, _) in contacts {
        let (curve, a, b) = edge_curve(topo, topo.edge(contact)?)?;
        if nearest_param((&curve, a, b), span(&curve, a, b), p).1 <= tol {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The edge next to `edge` in `wire` at its end `vertex` (its stored end where
/// `at_end`, else its start).
fn neighbour(
    topo: &Topology,
    wire: WireId,
    edge: EdgeId,
    vertex: VertexId,
    at_end: bool,
) -> Result<Option<EdgeId>, BlendError> {
    let edges = topo.wire(wire)?.edges();
    let n = edges.len();
    let Some(k) = edges.iter().position(|oe| oe.edge() == edge) else {
        return Ok(None);
    };
    let next = if edges[k].is_forward() == at_end {
        edges[(k + 1) % n]
    } else {
        edges[(k + n - 1) % n]
    };
    let data = topo.edge(next.edge())?;
    Ok((data.start() == vertex || data.end() == vertex).then_some(next.edge()))
}

/// Where the wall's corner comes down along `way` on one of the bands: its
/// contact's place in the face's outline, and how far along.
fn comes_down(
    topo: &Topology,
    outer: &[OrientedEdge],
    contacts: &[(EdgeId, (FaceId, WireId))],
    way: &Descent,
    tol: f64,
) -> Result<Option<(usize, f64)>, BlendError> {
    for (index, oe) in outer.iter().enumerate() {
        let Some(&(contact, band)) = contacts.iter().find(|c| c.0 == oe.edge()) else {
            continue;
        };
        let surface = topo.face(band.0)?.surface();
        let reads = EdgeReads::new(topo, contact)?;
        let Some(s) = way.meets(surface, &reads, tol) else {
            continue;
        };
        let Some(region) = on_band(surface, &outline(topo, band.1)?, None) else {
            continue;
        };
        if on_band(surface, &[way.at(s)], region.first().copied())
            .is_some_and(|read| lies_in(surface, &region, &read))
        {
            return Ok(Some((index, s)));
        }
    }
    Ok(None)
}

/// The one vertex two edges share.
fn shared_vertex(topo: &Topology, a: EdgeId, b: EdgeId) -> Option<VertexId> {
    let (a, b) = (topo.edge(a).ok()?, topo.edge(b).ok()?);
    [a.start(), a.end()]
        .into_iter()
        .find(|&v| v == b.start() || v == b.end())
}

/// An edge cut at the parameters given: its pieces in its own direction.
fn cut(
    topo: &mut Topology,
    edge: EdgeId,
    mut at: Vec<(f64, VertexId)>,
) -> Result<Vec<EdgeId>, BlendError> {
    let (curve, a, b) = edge_curve(topo, topo.edge(edge)?)?;
    let (t0, t1) = span(&curve, a, b);
    at.sort_by(|p, q| (p.0 - t0).abs().total_cmp(&(q.0 - t0).abs()));
    if t0 > t1 {
        return Err(BlendError::PlanningFailure {
            reason: "an edge under a boss's foot runs against its curve".into(),
        });
    }
    let mut pieces = Vec::with_capacity(at.len() + 1);
    let mut rest = edge;
    for (t, vertex) in at {
        // A straight edge's parameter runs from its own start.
        let (_, start, _) = edge_curve(topo, topo.edge(rest)?)?;
        let t = if matches!(curve, EdgeCurve::Line) {
            t - (start - a).length()
        } else {
            t
        };
        pieces.push(edge_piece(topo, rest, t, vertex, false)?);
        rest = edge_piece(topo, rest, t, vertex, true)?;
    }
    pieces.push(rest);
    Ok(pieces)
}

/// Oriented edges chained end to end into closed loops. `None` where they do
/// not close. A seam, run both ways, is run as soon as a loop comes to its end,
/// and not turned back along where another edge leads on.
fn loops(
    topo: &Topology,
    mut edges: Vec<OrientedEdge>,
) -> Result<Option<Vec<Vec<OrientedEdge>>>, BlendError> {
    let ends = |oe: &OrientedEdge| -> Result<(VertexId, VertexId), BlendError> {
        let e = topo.edge(oe.edge())?;
        Ok(if oe.is_forward() {
            (e.start(), e.end())
        } else {
            (e.end(), e.start())
        })
    };
    let seams: HashSet<EdgeId> = edges
        .iter()
        .enumerate()
        .filter(|(k, oe)| edges[..*k].iter().any(|o| o.edge() == oe.edge()))
        .map(|(_, oe)| oe.edge())
        .collect();
    let mut found = Vec::new();
    while !edges.is_empty() {
        // From a vertex one edge alone leaves, where there is one: a seam's
        // end is passed twice, and the loop would close there too soon.
        let starts = edges
            .iter()
            .map(|oe| Ok(ends(oe)?.0))
            .collect::<Result<Vec<_>, BlendError>>()?;
        let first = starts
            .iter()
            .position(|v| starts.iter().filter(|w| *w == v).count() == 1)
            .unwrap_or(0);
        let mut ring = vec![edges.remove(first)];
        let (start, mut end) = ends(&ring[0])?;
        while end != start {
            let mut next = None;
            for (k, oe) in edges.iter().enumerate() {
                if ends(oe)?.0 != end {
                    continue;
                }
                let back = ring.last().is_some_and(|last| last.edge() == oe.edge());
                let rank = (!back, seams.contains(&oe.edge()));
                if next.is_none_or(|(_, known)| rank > known) {
                    next = Some((k, rank));
                }
            }
            let Some((k, _)) = next else {
                return Ok(None);
            };
            let oe = edges.remove(k);
            end = ends(&oe)?.1;
            ring.push(oe);
        }
        found.push(ring);
    }
    Ok(Some(found))
}

/// Builds a planned foot. Returns the face's pieces.
#[allow(clippy::too_many_lines)]
fn build(
    topo: &mut Topology,
    faces: &[FaceId],
    face: FaceId,
    hole: WireId,
    plan: &Plan,
) -> Result<Option<Vec<FaceId>>, BlendError> {
    let data = topo.face(face)?.clone();
    let Some((x, y)) = data.effective_plane_normal().and_then(frame) else {
        return Ok(None);
    };
    let origin = plan.crossings[0].at;
    // Each corner's point on its band, and the edge down to it.
    let mut feet: Vec<(VertexId, VertexId, Option<EdgeId>)> = Vec::new();
    for corner in &plan.corners {
        let low = topo.add_vertex(Vertex::new(corner.at, 1e-7));
        let edge = corner
            .edge
            .clone()
            .map(|curve| topo.add_edge(Edge::new(low, corner.vertex, curve)));
        feet.push((corner.vertex, low, edge));
    }
    let flat = |p: Point3| ((p - origin).dot(x), (p - origin).dot(y));
    let ring: Vec<_> = outline(topo, data.outer_wire())?
        .into_iter()
        .map(flat)
        .collect();
    let foot_ring: Vec<_> = outline(topo, hole)?.into_iter().map(flat).collect();
    let corners: Vec<VertexId> = plan
        .crossings
        .iter()
        .map(|c| {
            c.vertex
                .unwrap_or_else(|| topo.add_vertex(Vertex::new(c.at, 1e-7)))
        })
        .collect();
    // Every cut edge's pieces, and whether each stays on the face.
    let mut cuts: Vec<(EdgeId, Vec<(EdgeId, bool)>)> = Vec::new();
    for (wire, on_foot) in [(data.outer_wire(), false), (hole, true)] {
        for oe in topo.wire(wire)?.edges().to_vec() {
            let at: Vec<(f64, VertexId)> = plan
                .crossings
                .iter()
                .zip(&corners)
                .filter_map(|(c, &v)| {
                    if on_foot {
                        (c.foot == oe.edge() && c.vertex.is_none()).then_some((c.t, v))
                    } else {
                        (c.contact == oe.edge()).then_some((c.tc, v))
                    }
                })
                .collect();
            let pieces = if at.is_empty() {
                vec![oe.edge()]
            } else {
                cut(topo, oe.edge(), at)?
            };
            let mut kept = Vec::with_capacity(pieces.len());
            for piece in pieces {
                let (curve, a, b) = edge_curve(topo, topo.edge(piece)?)?;
                let (t0, t1) = span(&curve, a, b);
                let middle = flat(curve.evaluate_with_endpoints(f64::midpoint(t0, t1), a, b));
                let stays = if on_foot {
                    inside(&ring, middle)
                } else {
                    !inside(&foot_ring, middle)
                };
                kept.push((piece, stays));
            }
            cuts.push((oe.edge(), kept));
        }
    }
    let pieces_of = |edge: EdgeId| cuts.iter().find(|(whole, _)| *whole == edge).map(|c| &c.1);
    // An oriented edge as its pieces that stay on the face.
    let staying = |oe: &OrientedEdge| -> Vec<OrientedEdge> {
        let Some(pieces) = pieces_of(oe.edge()) else {
            return vec![*oe];
        };
        let mut run: Vec<OrientedEdge> = pieces
            .iter()
            .filter(|(_, stays)| *stays)
            .map(|&(piece, _)| OrientedEdge::new(piece, oe.is_forward()))
            .collect();
        if !oe.is_forward() {
            run.reverse();
        }
        run
    };
    let on_face: Vec<OrientedEdge> = topo
        .wire(data.outer_wire())?
        .edges()
        .iter()
        .chain(topo.wire(hole)?.edges())
        .flat_map(staying)
        .collect();
    let Some(outlines) = loops(topo, on_face)? else {
        return Ok(None);
    };
    // Each run's intersections, and the seams cut where the wall crosses them.
    let mut seam_pieces: Vec<(EdgeId, EdgeId)> = Vec::new();
    let mut walls: Vec<(FaceId, WireId, EdgeId, Vec<OrientedEdge>, FaceSurface)> = Vec::new();
    let mut on_bands: Vec<(FaceId, WireId, Vec<OrientedEdge>)> = Vec::new();
    for run in &plan.runs {
        let end = |end: End| match end {
            End::Crossing(k) => Some((corners[k], None)),
            End::Corner(vertex) => feet
                .iter()
                .find(|f| f.0 == vertex)
                .map(|&(_, low, edge)| (low, edge)),
        };
        let (Some((from, up_from)), Some((to, up_to))) = (end(run.ends[0]), end(run.ends[1]))
        else {
            return Ok(None);
        };
        let mut stops = vec![from];
        for &(seam, corner, t, at) in &run.seams {
            let vertex = topo.add_vertex(Vertex::new(at, 1e-7));
            let keep_end = topo.edge(seam)?.start() == corner;
            seam_pieces.push((seam, edge_piece(topo, seam, t, vertex, keep_end)?));
            stops.push(vertex);
        }
        stops.push(to);
        let foot = run.foot;
        let wall_reversed = topo.face(run.wall.0)?.is_reversed();
        let Some(forward) = topo
            .wire(run.wall.1)?
            .edges()
            .iter()
            .find(|oe| oe.edge() == foot)
            .map(OrientedEdge::is_forward)
        else {
            return Ok(None);
        };
        let mut met = Vec::with_capacity(run.bands.len() + 2);
        if run.rises[0] {
            met.extend(up_from.map(|edge| OrientedEdge::new(edge, false)));
        }
        for ((band, curve), pair) in run.bands.iter().zip(stops.windows(2)) {
            let edge = topo.add_edge(Edge::new(pair[0], pair[1], curve.clone()));
            met.push(OrientedEdge::new(edge, true));
            // The band runs it the other way.
            let along = (forward == wall_reversed) != topo.face(band.0)?.is_reversed();
            let oriented = OrientedEdge::new(edge, along);
            match on_bands.iter_mut().find(|b| b.0 == band.0) {
                Some(known) => known.2.push(oriented),
                None => on_bands.push((band.0, band.1, vec![oriented])),
            }
        }
        if run.rises[1] {
            met.extend(up_to.map(|edge| OrientedEdge::new(edge, true)));
        }
        walls.push((run.wall.0, run.wall.1, foot, met, run.surface.clone()));
    }
    // The bands' new outlines, all read before any is laid.
    let mut laid = Vec::with_capacity(on_bands.len());
    for (_, wire, met) in &on_bands {
        let mut edges: Vec<OrientedEdge> =
            topo.wire(*wire)?.edges().iter().flat_map(staying).collect();
        edges.extend(met);
        for oe in &mut edges {
            if let Some(&(_, piece)) = seam_pieces.iter().find(|(whole, _)| *whole == oe.edge()) {
                *oe = OrientedEdge::new(piece, oe.is_forward());
            }
        }
        match loops(topo, edges)?.as_deref() {
            Some([one]) => laid.push((*wire, one.clone())),
            _ => return Ok(None),
        }
    }
    // Each hole left goes with the piece it lies in.
    let mut pieces = Vec::with_capacity(outlines.len());
    for edges in outlines {
        let wire = topo.add_wire(Wire::new(edges, true)?);
        let region: Vec<_> = outline(topo, wire)?.into_iter().map(flat).collect();
        let mut holes = Vec::new();
        for &other in data.inner_wires() {
            if other != hole
                && let Some(&p) = outline(topo, other)?.first()
                && inside(&region, flat(p))
            {
                holes.push(other);
            }
        }
        pieces.push((wire, holes));
    }
    if pieces.iter().map(|p| p.1.len()).sum::<usize>() + 1 != data.inner_wires().len() {
        return Ok(None);
    }
    for (wire, edges) in laid {
        *topo.wire_mut(wire)? = Wire::new(edges, true)?;
    }
    for &face in faces {
        let data = topo.face(face)?;
        let wires: Vec<WireId> = std::iter::once(data.outer_wire())
            .chain(data.inner_wires().iter().copied())
            .collect();
        for wire in wires {
            super::rewrite_wire(topo, wire, |oe| {
                let piece = seam_pieces.iter().find(|(whole, _)| *whole == oe.edge());
                vec![piece.map_or(oe, |&(_, p)| OrientedEdge::new(p, oe.is_forward()))]
            })?;
        }
    }
    // Each wall: its foot over a band replaced by the intersections.
    let mut done: Vec<EdgeId> = Vec::new();
    for (wall, wire, foot, _, surface) in &walls {
        topo.face_mut(*wall)?.set_surface(surface.clone());
        if done.contains(foot) {
            continue;
        }
        done.push(*foot);
        let mut over = walls.iter().filter(|w| w.2 == *foot).map(|w| &w.3);
        let mut path = Vec::new();
        for &(piece, stays) in pieces_of(*foot).into_iter().flatten() {
            if stays {
                path.push(OrientedEdge::new(piece, true));
            } else if let Some(met) = over.next() {
                path.extend(met);
            }
        }
        super::rewrite_wire(topo, *wire, |oe| {
            if oe.edge() != *foot {
                vec![oe]
            } else if oe.is_forward() {
                path.clone()
            } else {
                super::wall_run_up::reversed(&path)
            }
        })?;
    }
    Ok(Some(
        pieces
            .into_iter()
            .map(|(wire, holes)| {
                let mut piece = Face::new(wire, holes, data.surface().clone());
                piece.set_reversed(data.is_reversed());
                topo.add_face(piece)
            })
            .collect(),
    ))
}
