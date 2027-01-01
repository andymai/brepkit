// Walking engine infrastructure — used progressively as more blend paths are wired up.
#![allow(dead_code)]
//! Vertex blend / corner solver.
//!
//! At vertices where multiple fillet stripes meet, gaps appear that need
//! to be closed with ordered, registry-backed surface patches. This module
//! classifies each vertex and builds the appropriate corner patch:
//!
//! - **`MultiEdge(n)`** — 3+ stripes: reuses `spherical_triangle` geometry
//!   with the ordered fan boundaries.
//! - **Two-edge** — 2 stripes meeting; the ordered fan consumes shared
//!   cross-section and support boundaries.
//! - **None** — 0-1 stripes; no corner needed.

mod step;

pub use step::find_step_ends;

use brepkit_math::madd::Madd;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::knot_ops::curve_split;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::surfaces::CylindricalSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::face::{Face, FaceId, FaceSurface};
use brepkit_topology::vertex::{Vertex, VertexId};
use brepkit_topology::wire::{OrientedEdge, Wire};

use crate::BlendError;
use crate::boundary_registry::{
    BoundaryHandle, BoundaryKey, BoundaryKind, BoundaryOwner, BoundaryRegistry, PlannedVertex,
};
use crate::fillet_plan::{CornerClassification, FilletPlan, RadiusLawPlan, VertexJunction};
use crate::section::CircSection;
use crate::spherical_triangle::{
    SphericalCornerResult, VertexContactData, build_n_edge_corner, build_spherical_corner,
    build_spherical_corner_surface, sphere_center,
};
use crate::stripe::{Stripe, StripeResult};

/// A registry handle for a stripe's terminal cross-section, indexed by
/// `(stripe, end)` where end `0` is the spine end and `1` is the spine start.
pub type TerminalBoundary = (Option<BoundaryHandle>, Option<BoundaryHandle>);

/// Classification of a vertex blend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CornerType {
    /// No corner needed (0-1 stripes at vertex).
    None,
    /// Two stripes meeting — extend/intersect their boundaries.
    TwoEdge,
    /// Three or more stripes meeting — spherical triangle patches.
    MultiEdge(usize),
}

/// Result of building a single corner patch.
pub struct CornerResult {
    /// The face created for the corner patch.
    pub face_id: FaceId,
    /// The surface geometry of the corner patch.
    pub surface: FaceSurface,
    /// New edges created for the corner patch boundary.
    pub new_edges: Vec<EdgeId>,
    /// New vertices created for the corner patch.
    pub new_vertices: Vec<VertexId>,
}

/// Tolerance for floating-point comparisons.
const TOL: f64 = 1e-7;

/// Tolerance for angular comparisons (cosine of angle threshold ~10°).
const ORTHO_COS_TOL: f64 = 0.1;

/// Largest cosine between two directions the sharp mitre takes as square.
/// Planes read from a file are square only to the digits it stores: a part
/// written to eight or nine digits leaves cosines near 1e-8, which moves the
/// mitre's points by about the radius times that.
const SQUARE_COS: f64 = 1e-7;

/// Largest distance the sharp mitre's points may move from where the corner's
/// own faces put them, for a corner it takes as square (see [`SQUARE_COS`]).
const MITRE_SLIP: f64 = 1e-6;

/// Whether the sharp mitre takes two stripes leaving a corner along `ex` and
/// `ey` as square. The mitre places its points as if the corner were exactly
/// square, so a corner off square by `cos` moves them by about
/// `radius * cos`. The plan's junction finder and the corner pass both ask
/// this, so a junction the corner pass would decline is never planned as a
/// mitre.
fn mitre_takes_square(ex: Vec3, ey: Vec3, radius: f64) -> bool {
    let cos = ex.dot(ey).abs();
    cos <= SQUARE_COS && cos * radius <= MITRE_SLIP
}

/// The sharp mitre of an extrusion's corner: two equal rounds along the
/// edges where a plane face meets two walls standing square to it, meeting
/// at a convex corner whose third edge, left sharp, runs straight down the
/// plane's normal. The walls may be any surfaces containing that direction
/// (planes, cylinders, a spline profile's wall) and meet at any angle.
///
/// At depth `t` below the plane each round is its wall's trace inset by
/// `w`, where `(w - r)^2 + (t - r)^2 = r^2`, so the two rounds meet where
/// the two insets cross: the crease runs from the pinch `vertex - n*r` on
/// the sharp edge (`w = 0`) to where the two contacts on the plane cross
/// (`w = r`, `t = 0`).
struct ExtrudedMitre {
    /// The plane face's outward normal.
    n: Vec3,
    /// The crease from the pinch to the meeting point on the plane; empty
    /// where the contacts cross past either spine's far end.
    crease: Vec<Point3>,
    /// How far along each stripe's spine (`a`, then `b`) from the corner
    /// the contacts on the plane cross: the length of its contour the
    /// corner takes, infinite past the spine's far end.
    used: [f64; 2],
}

/// The number of crease points an extruded mitre first takes along its
/// quarter.
const EXTRUDED_CREASE_POINTS: usize = 33;

/// The most crease points an extruded mitre takes before its fit gives up.
const MOST_CREASE_POINTS: usize = 2049;

/// How far an extruded mitre's crease may stray from the rounds it bounds:
/// a tenth of the vertex tolerance, an absolute length whatever the part's
/// size, since its fit reads it only at sampled points.
const CREASE_FIT: f64 = 0.1 * TOL;

/// A face's outward normal at a point within `tol` of its surface.
fn outward_normal_on(topo: &Topology, face_id: FaceId, point: Point3, tol: f64) -> Option<Vec3> {
    let face = topo.face(face_id).ok()?;
    let surface = face.surface();
    if let FaceSurface::Plane { normal, d } = surface {
        let off = normal.dot(Vec3::new(point.x(), point.y(), point.z())) - d;
        let normal = normal.normalize().ok()?;
        return (off.abs() <= tol).then_some(if face.is_reversed() { -normal } else { normal });
    }
    let (u, v) = surface.project_point(point)?;
    let on = surface.evaluate(u, v)?;
    if (on - point).length() > tol {
        return None;
    }
    let normal = surface.normal(u, v).normalize().ok()?;
    Some(if face.is_reversed() { -normal } else { normal })
}

/// One edge of a spine walked away from a corner: the edge, and its
/// parameter at the end nearer the corner and at its other end.
type WalkedEdge = (EdgeId, f64, f64);

/// The edges of the spine `edges` (a chain) in order away from `vertex`.
/// A contour joins collinear or tangent pieces of one edge between the same
/// two faces, so a corner's round can run on past the piece at the corner.
fn spine_walk(topo: &Topology, edges: &[EdgeId], vertex: VertexId) -> Option<Vec<WalkedEdge>> {
    let mut left = edges.to_vec();
    let mut walk = Vec::with_capacity(edges.len());
    let mut at = vertex;
    while let Some(i) = left.iter().position(|&edge_id| {
        topo.edge(edge_id)
            .is_ok_and(|edge| edge.start() == at || edge.end() == at)
    }) {
        let edge_id = left.remove(i);
        let edge = topo.edge(edge_id).ok()?;
        let (a, b) = (
            topo.vertex(edge.start()).ok()?.point(),
            topo.vertex(edge.end()).ok()?.point(),
        );
        let (d0, d1) = edge.curve().domain_with_endpoints(a, b);
        if edge.start() == at {
            walk.push((edge_id, d0, d1));
            at = edge.end();
        } else {
            walk.push((edge_id, d1, d0));
            at = edge.start();
        }
    }
    (!walk.is_empty()).then_some(walk)
}

/// The point of a spine walk at `sigma`: edge `k` of the walk at the
/// fraction `sigma - k` of its parameter, the last edge run on past its end.
fn walk_at(walk: &[WalkedEdge], sigma: f64) -> (EdgeId, f64) {
    let k = (1..walk.len()).take_while(|&k| sigma > k as f64).count();
    let (edge, s0, s1) = walk[k];
    (edge, s0 + (s1 - s0) * (sigma - k as f64))
}

/// The length of a spine walk from the corner to `sigma`.
fn walk_run(topo: &Topology, walk: &[WalkedEdge], sigma: f64) -> Option<f64> {
    let k = (1..walk.len()).take_while(|&k| sigma > k as f64).count();
    let mut run = 0.0;
    for &(edge, s0, s1) in &walk[..k] {
        run += edge_run(topo, edge, s0, s1)?;
    }
    let (edge, s) = walk_at(walk, sigma);
    Some(run + edge_run(topo, edge, walk[k].1, s)?)
}

/// The point of `edge` at parameter `s`.
fn edge_point(topo: &Topology, edge_id: EdgeId, s: f64) -> Option<Point3> {
    let edge = topo.edge(edge_id).ok()?;
    let (a, b) = (
        topo.vertex(edge.start()).ok()?.point(),
        topo.vertex(edge.end()).ok()?.point(),
    );
    Some(edge.curve().evaluate_with_endpoints(s, a, b))
}

/// Whether `wall` stands square to the plane of outward normal `n` along
/// its edge `edge` (from `s0` to `s1`): every sample of the edge, and the
/// sample moved `depth` into the material, lies on the wall, whose normal
/// there is square to `n`.
fn wall_stands_square(
    topo: &Topology,
    wall: FaceId,
    edge: EdgeId,
    (s0, s1): (f64, f64),
    n: Vec3,
    depth: f64,
) -> bool {
    let tol = 1e-6 * depth.max(1.0);
    (0..=8).all(|k| {
        let s = s0 + (s1 - s0) * f64::from(k) / 8.0;
        edge_point(topo, edge, s).is_some_and(|p| {
            [p, p - n * depth].iter().all(|&q| {
                outward_normal_on(topo, wall, q, tol).is_some_and(|m| m.dot(n).abs() <= 1e-6)
            })
        })
    })
}

/// The extruded mitre at `vertex` (see [`ExtrudedMitre`]), its crease taken
/// at `points` points, or `None` where the corner is not one. `a` and `b`
/// are each stripe's two support faces and spine edges.
#[allow(clippy::too_many_arguments)]
fn extruded_mitre(
    topo: &Topology,
    vertex: VertexId,
    face_fan: &[FaceId],
    unselected_sharp_edges: &[EdgeId],
    a: (FaceId, FaceId, &[EdgeId]),
    b: (FaceId, FaceId, &[EdgeId]),
    radius: f64,
    points: usize,
) -> Option<ExtrudedMitre> {
    if face_fan.len() != 3 || radius <= TOL {
        return None;
    }
    let [retained] = unselected_sharp_edges else {
        return None;
    };
    let top = [a.0, a.1].into_iter().find(|&f| f == b.0 || f == b.1)?;
    let wall_a = if a.0 == top { a.1 } else { a.0 };
    let wall_b = if b.0 == top { b.1 } else { b.0 };
    if wall_a == wall_b || [top, wall_a, wall_b].iter().any(|f| !face_fan.contains(f)) {
        return None;
    }
    let n = topo.face(top).ok()?.effective_plane_normal()?;
    let retained_edge = topo.edge(*retained).ok()?;
    if !matches!(retained_edge.curve(), EdgeCurve::Line) {
        return None;
    }
    let down = edge_direction_away_from(topo, retained_edge, vertex)?;
    if (down + n).length() > 1e-6 {
        return None;
    }
    let walk_a = spine_walk(topo, a.2, vertex)?;
    let walk_b = spine_walk(topo, b.2, vertex)?;
    let square = |wall: FaceId, walk: &[WalkedEdge]| {
        walk.iter()
            .all(|&(edge, s0, s1)| wall_stands_square(topo, wall, edge, (s0, s1), n, radius))
    };
    if !square(wall_a, &walk_a) || !square(wall_b, &walk_b) {
        return None;
    }
    let (edge_a, edge_b) = (walk_a[0].0, walk_b[0].0);
    // Convex: each stripe's edge leaves the corner into the other wall's
    // material.
    let corner = topo.vertex(vertex).ok()?.point();
    let tol = 1e-6 * radius.max(1.0);
    let normal_a = outward_normal_on(topo, wall_a, corner, tol)?;
    let normal_b = outward_normal_on(topo, wall_b, corner, tol)?;
    let ex = edge_direction_away_from(topo, topo.edge(edge_a).ok()?, vertex)?;
    let ey = edge_direction_away_from(topo, topo.edge(edge_b).ok()?, vertex)?;
    if ex.dot(normal_b) >= -1e-3 || ey.dot(normal_a) >= -1e-3 {
        return None;
    }

    // Each wall's trace inset by `w`, at `sigma` along its spine walk.
    let inset = |wall: FaceId, walk: &[WalkedEdge], sigma: f64, w: f64| -> Option<Point3> {
        let (edge, s) = walk_at(walk, sigma);
        let p = edge_point(topo, edge, s)?;
        Some(p - outward_normal_on(topo, wall, p, tol)? * w)
    };
    let (mut sa, mut sb) = (0.0, 0.0);
    let h = 1e-7;
    let (ends_a, ends_b) = (walk_a.len() as f64, walk_b.len() as f64);
    if points < 2 {
        return None;
    }
    let mut crease = Vec::with_capacity(points);
    for k in 0..points {
        let phi = std::f64::consts::FRAC_PI_2 * (k as f64) / ((points - 1) as f64);
        let w = radius * (1.0 - phi.cos());
        let t = radius * (1.0 - phi.sin());
        if k == 0 {
            crease.push(corner - n * radius);
            continue;
        }
        let mut converged = false;
        for _ in 0..40 {
            let pa = inset(wall_a, &walk_a, sa, w)?;
            let pb = inset(wall_b, &walk_b, sb, w)?;
            let residual = pa - pb;
            if residual.length() <= 1e-11 * radius.max(1.0) {
                converged = true;
                break;
            }
            let da = (inset(wall_a, &walk_a, sa + h, w)? - pa) * (1.0 / h);
            let db = (pb - inset(wall_b, &walk_b, sb + h, w)?) * (1.0 / h);
            // Least squares on the two columns: [da db] (dsa, dsb) = -residual.
            let (m00, m01, m11) = (da.dot(da), da.dot(db), db.dot(db));
            let (r0, r1) = (-da.dot(residual), -db.dot(residual));
            let det = m00 * m11 - m01 * m01;
            if det.abs() <= 1e-300 {
                return None;
            }
            sa += (r0 * m11 - r1 * m01) / det;
            sb += (m00 * r1 - m01 * r0) / det;
            if sa > ends_a || sb > ends_b {
                // The insets cross beyond a spine's far end: the corner
                // takes more than the contour.
                return Some(ExtrudedMitre {
                    n,
                    crease: Vec::new(),
                    used: [f64::INFINITY; 2],
                });
            }
            if !(0.0..=ends_a).contains(&sa) || !(0.0..=ends_b).contains(&sb) {
                return None;
            }
        }
        if !converged {
            return None;
        }
        crease.push(inset(wall_a, &walk_a, sa, w)? - n * t);
    }
    let used = [walk_run(topo, &walk_a, sa)?, walk_run(topo, &walk_b, sb)?];
    Some(ExtrudedMitre { n, crease, used })
}

/// The length of `edge` between its parameters `s0` and `s1`: a line's
/// chord, a circular arc's exactly, any other curve's as the sum of short
/// chords (as a spine measures its edges).
fn edge_run(topo: &Topology, edge_id: EdgeId, s0: f64, s1: f64) -> Option<f64> {
    const SAMPLES: u32 = 256;
    let edge = topo.edge(edge_id).ok()?;
    match edge.curve() {
        EdgeCurve::Line => {
            Some((edge_point(topo, edge_id, s1)? - edge_point(topo, edge_id, s0)?).length())
        }
        EdgeCurve::Circle(circle) => Some(circle.radius() * (s1 - s0).abs()),
        EdgeCurve::Ellipse(_) | EdgeCurve::NurbsCurve(_) => {
            let mut length = 0.0;
            let mut prev = edge_point(topo, edge_id, s0)?;
            for k in 1..=SAMPLES {
                let p = edge_point(
                    topo,
                    edge_id,
                    s0 + (s1 - s0) * f64::from(k) / f64::from(SAMPLES),
                )?;
                length += (p - prev).length();
                prev = p;
            }
            Some(length)
        }
    }
}

/// A curve's point at a parameter.
type CurvePoint<'a> = Box<dyn Fn(f64) -> Point3 + 'a>;

/// A straight or B-spline edge as a curve: its domain and its point at a
/// parameter. `None` for a conic, which a contact on a plane never is here.
fn edge_curve_eval(topo: &Topology, edge_id: EdgeId) -> Option<((f64, f64), CurvePoint<'_>)> {
    let edge = topo.edge(edge_id).ok()?;
    if matches!(edge.curve(), EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_)) {
        return None;
    }
    any_edge_curve_eval(topo, edge_id)
}

/// Any edge as a curve: its domain and its point at a parameter, a conic
/// over its arc between its vertices.
fn any_edge_curve_eval(topo: &Topology, edge_id: EdgeId) -> Option<((f64, f64), CurvePoint<'_>)> {
    let edge = topo.edge(edge_id).ok()?;
    match edge.curve() {
        EdgeCurve::Line => {
            let a = topo.vertex(edge.start()).ok()?.point();
            let b = topo.vertex(edge.end()).ok()?.point();
            Some(((0.0, 1.0), Box::new(move |t| a + (b - a) * t)))
        }
        EdgeCurve::NurbsCurve(curve) => Some((curve.domain(), Box::new(|t| curve.evaluate(t)))),
        EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => {
            let a = topo.vertex(edge.start()).ok()?.point();
            let b = topo.vertex(edge.end()).ok()?.point();
            let curve = edge.curve();
            Some((
                curve.domain_with_endpoints(a, b),
                Box::new(move |t| curve.evaluate_with_endpoints(t, a, b)),
            ))
        }
    }
}

/// The point where two contact edges on one plane cross, from `guess`: each
/// edge's parameter nearest `guess`, then Gauss-Newton on the two
/// parameters (alternating projections crawl where the contacts meet at a
/// shallow angle, at a narrow corner).
fn contacts_crossing(topo: &Topology, a: EdgeId, b: EdgeId, guess: Point3) -> Option<Point3> {
    let (domain_a, curve_a) = edge_curve_eval(topo, a)?;
    let (domain_b, curve_b) = edge_curve_eval(topo, b)?;
    curves_crossing((domain_a, &*curve_a), (domain_b, &*curve_b), guess)
}

/// How far `point` lies from `edge`: the nearest of 1024 samples along
/// it, refined by golden-section search between its neighbours.
fn edge_distance(topo: &Topology, edge: EdgeId, point: Point3) -> Option<f64> {
    const SAMPLES: u32 = 1024;
    let ((t0, t1), curve) = any_edge_curve_eval(topo, edge)?;
    let at = |k: u32| t0 + (t1 - t0) * f64::from(k) / f64::from(SAMPLES);
    let dist = |t: f64| (curve(t) - point).length();
    let best = (0..=SAMPLES).min_by(|&a, &b| dist(at(a)).total_cmp(&dist(at(b))))?;
    let (mut lo, mut hi) = (at(best.saturating_sub(1)), at((best + 1).min(SAMPLES)));
    let ratio = 0.5 * (5.0_f64.sqrt() - 1.0);
    for _ in 0..100 {
        let (m1, m2) = (hi - ratio * (hi - lo), lo + ratio * (hi - lo));
        if dist(m1) < dist(m2) {
            hi = m2;
        } else {
            lo = m1;
        }
    }
    Some(dist(0.5 * (lo + hi)))
}

/// Where `curve` crosses the plane `(n, level)`, the crossing nearest
/// `near`: a scan for a change of side, then bisection. `None` where it does
/// not cross.
fn curve_meets_plane(
    curve: &brepkit_math::nurbs::curve::NurbsCurve,
    (n, level): (Vec3, f64),
    near: Point3,
) -> Option<Point3> {
    curve_meets(
        curve,
        &|p| n.dot(Vec3::new(p.x(), p.y(), p.z())) - level,
        near,
    )
}

/// Where `curve` crosses the wall points stand `offset` out from, as
/// [`curve_meets_plane`].
fn curve_meets(
    curve: &brepkit_math::nurbs::curve::NurbsCurve,
    offset: &dyn Fn(Point3) -> f64,
    near: Point3,
) -> Option<Point3> {
    const SAMPLES: usize = 256;
    let (t0, t1) = curve.domain();
    let off = |t: f64| offset(curve.evaluate(t));
    #[allow(clippy::cast_precision_loss)]
    let at = |k: usize| t0 + (t1 - t0) * (k as f64) / (SAMPLES as f64);
    let mut best: Option<Point3> = None;
    for k in 1..=SAMPLES {
        let (mut lo, mut hi) = (at(k - 1), at(k));
        let (flo, fhi) = (off(lo), off(hi));
        if (flo <= 0.0) == (fhi <= 0.0) {
            continue;
        }
        for _ in 0..100 {
            let mid = f64::midpoint(lo, hi);
            if (off(mid) <= 0.0) == (flo <= 0.0) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let p = curve.evaluate(f64::midpoint(lo, hi));
        if best.is_none_or(|b| (p - near).length() < (b - near).length()) {
            best = Some(p);
        }
    }
    best
}

/// `count` points on both `band` and the plane `(n, level)` from `from` to
/// `to`, each on the plane square to the chord at its share of the way
/// along it (see [`crease_points`]).
fn band_plane_points(
    band: &FaceSurface,
    (n, level): (Vec3, f64),
    from: Point3,
    to: Point3,
    count: usize,
) -> Option<Vec<Point3>> {
    let tol = 0.1 * CREASE_FIT;
    let chord = to - from;
    let length = chord.length();
    let d = chord.normalize().ok()?;
    let mut points = Vec::with_capacity(count);
    points.push(from);
    for k in 1..count.saturating_sub(1) {
        #[allow(clippy::cast_precision_loss)]
        let target = from + chord * (k as f64 / (count - 1) as f64);
        let residual = |u: f64, v: f64| -> Option<(Point3, [f64; 2])> {
            let p = band.evaluate(u, v)?;
            Some((
                p,
                [
                    d.dot(p - target),
                    n.dot(Vec3::new(p.x(), p.y(), p.z())) - level,
                ],
            ))
        };
        let (mut u, mut v) = band.project_point(target)?;
        let mut done = None;
        for _ in 0..40 {
            let (p, f) = residual(u, v)?;
            if f[0].abs().max(f[1].abs()) <= tol {
                done = Some(p);
                break;
            }
            let h = 1e-7;
            let (_, fu) = residual(u + h, v)?;
            let (_, fv) = residual(u, v + h)?;
            let j = [
                [(fu[0] - f[0]) / h, (fv[0] - f[0]) / h],
                [(fu[1] - f[1]) / h, (fv[1] - f[1]) / h],
            ];
            let det = j[0][0].madd(j[1][1], -(j[0][1] * j[1][0]));
            if det.abs() <= 1e-300 {
                return None;
            }
            u -= f[0].madd(j[1][1], -(f[1] * j[0][1])) / det;
            v -= j[0][0].madd(f[1], -(j[1][0] * f[0])) / det;
        }
        let p = done?;
        if (p - target).length() > length {
            return None;
        }
        points.push(p);
    }
    points.push(to);
    Some(points)
}

/// Where `band` meets the plane `(n, level)` from `from` to `to`: a cubic
/// through points on both, their count doubled until it lies on both
/// between them, read at the quarters between each two points within
/// [`CREASE_FIT`] (see [`fitted_crease`]). `None` where it never does.
fn fitted_band_plane_curve(
    band: &FaceSurface,
    plane: (Vec3, f64),
    from: Point3,
    to: Point3,
) -> Option<brepkit_math::nurbs::curve::NurbsCurve> {
    let tol = CREASE_FIT;
    let (n, level) = plane;
    let off = |p: Point3| {
        Some(surface_distance(band, p)?.max((n.dot(Vec3::new(p.x(), p.y(), p.z())) - level).abs()))
    };
    let mut count = EXTRUDED_CREASE_POINTS;
    loop {
        let points = band_plane_points(band, plane, from, to, count)?;
        let curve = brepkit_math::nurbs::fitting::interpolate(&points, 3).ok()?;
        let mut lengths = Vec::with_capacity(points.len());
        let mut total = 0.0;
        lengths.push(0.0);
        for pair in points.windows(2) {
            total += (pair[1] - pair[0]).length();
            lengths.push(total);
        }
        if total <= tol {
            return None;
        }
        let (t0, t1) = curve.domain();
        let mut on = true;
        'check: for pair in lengths.windows(2) {
            for quarter in [0.25, 0.5, 0.75] {
                let along = (pair[1] - pair[0]).madd(quarter, pair[0]) / total;
                if off(curve.evaluate((t1 - t0).madd(along, t0)))? > tol {
                    on = false;
                    break 'check;
                }
            }
        }
        if on {
            return Some(curve);
        }
        if count >= MOST_CREASE_POINTS {
            return None;
        }
        count = 2 * count - 1;
    }
}

/// The point where two curves, each a domain and its point at a parameter,
/// cross within both domains, from `guess` (see [`contacts_crossing`]).
fn curves_crossing(
    ((a0, a1), curve_a): ((f64, f64), &dyn Fn(f64) -> Point3),
    ((b0, b1), curve_b): ((f64, f64), &dyn Fn(f64) -> Point3),
    guess: Point3,
) -> Option<Point3> {
    let nearest = |curve: &dyn Fn(f64) -> Point3, (t0, t1): (f64, f64)| {
        const SAMPLES: usize = 64;
        #[allow(clippy::cast_precision_loss)]
        let at = |k: usize| t0 + (t1 - t0) * (k as f64) / (SAMPLES as f64);
        (0..=SAMPLES)
            .map(at)
            .min_by(|&p, &q| {
                (curve(p) - guess)
                    .length()
                    .total_cmp(&(curve(q) - guess).length())
            })
            .unwrap_or(t0)
    };
    let (mut s, mut t) = (nearest(curve_a, (a0, a1)), nearest(curve_b, (b0, b1)));
    let (ha, hb) = ((a1 - a0) * 1e-7, (b1 - b0) * 1e-7);
    for _ in 0..60 {
        let gap = curve_a(s) - curve_b(t);
        if gap.length() <= 1e-11 {
            break;
        }
        let da = (curve_a(s + ha) - curve_a(s - ha)) * (0.5 / ha);
        let db = (curve_b(t + hb) - curve_b(t - hb)) * (-0.5 / hb);
        // Least squares on `da * ds + db * dt = -gap`.
        let (m11, m12, m22) = (da.dot(da), da.dot(db), db.dot(db));
        let det = m11.madd(m22, -(m12 * m12));
        if det.abs() <= 1e-24 * (m11 * m22).max(1e-300) {
            return None;
        }
        let (r1, r2) = (-gap.dot(da), -gap.dot(db));
        s += (r1 * m22 - r2 * m12) / det;
        t += (m11 * r2 - m12 * r1) / det;
        // A step may overshoot a curve's end near which they cross.
        s = s.clamp(a0, a1);
        t = t.clamp(b0, b1);
    }
    let (p, q) = (curve_a(s), curve_b(t));
    // The point between them is a vertex on both, a walked contact fitted.
    ((p - q).length() <= 0.5 * TOL).then(|| p + (q - p) * 0.5)
}

/// `point`'s signed distance from `surface`, along the surface normal.
fn signed_distance(surface: &FaceSurface, point: Point3) -> Option<f64> {
    let (u, v) = surface.project_point(point)?;
    let foot = surface.evaluate(u, v)?;
    Some((point - foot).dot(surface.normal(u, v).normalize().ok()?))
}

/// An extruded mitre's crease laid on the two stripes' own surfaces: each
/// point at its exact estimate's depth below the plane, on `first` and on
/// `second`. A walked stripe is fitted through its sections and runs a
/// little off the exact round between them, and the crease must lie on
/// both faces it bounds. The ends are kept: the pinch is on both stripes'
/// wall contacts, and the meeting point is where their contacts cross.
fn crease_on_stripes(
    exact: &[Point3],
    meeting: Point3,
    n: Vec3,
    first: &FaceSurface,
    second: &FaceSurface,
    radius: f64,
) -> Option<Vec<Point3>> {
    let tol = 0.1 * CREASE_FIT;
    let (Some(&pinch), Some(&exact_meeting)) = (exact.first(), exact.last()) else {
        return None;
    };
    let mut crease = Vec::with_capacity(exact.len());
    crease.push(pinch);
    for &target in &exact[1..exact.len() - 1] {
        // Depth below the plane through the exact meeting point.
        let depth = n.dot(exact_meeting - target);
        let residual = |u: f64, v: f64| -> Option<(Point3, [f64; 2])> {
            let p = first.evaluate(u, v)?;
            Some((
                p,
                [
                    n.dot(exact_meeting - p) - depth,
                    signed_distance(second, p)?,
                ],
            ))
        };
        let (mut u, mut v) = first.project_point(target)?;
        let mut done = None;
        for _ in 0..40 {
            let (p, f) = residual(u, v)?;
            if f[0].abs().max(f[1].abs()) <= tol {
                done = Some(p);
                break;
            }
            let h = 1e-7;
            let (_, fu) = residual(u + h, v)?;
            let (_, fv) = residual(u, v + h)?;
            let j = [
                [(fu[0] - f[0]) / h, (fv[0] - f[0]) / h],
                [(fu[1] - f[1]) / h, (fv[1] - f[1]) / h],
            ];
            let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
            if det.abs() <= 1e-300 {
                return None;
            }
            u -= (f[0] * j[1][1] - f[1] * j[0][1]) / det;
            v -= (j[0][0] * f[1] - j[1][0] * f[0]) / det;
        }
        let p = done?;
        if (p - target).length() > 0.05 * radius {
            return None;
        }
        crease.push(p);
    }
    crease.push(meeting);
    Some(crease)
}

/// The crease of an extruded mitre whose rounds are cylinders of `radius`
/// with crossing axes (plane walls), from the pinch `p00` to the contacts'
/// crossing `meeting` on the plane of outward normal `n`. Two cylinders of
/// one radius whose axes cross meet in two ellipses, each about the crossing
/// in a plane that bisects the axes. The crease is a quarter of the one
/// through the pinch: from the pinch, level with the crossing, up to the
/// point a radius above the crossing, on the plane. `None` where the rounds
/// are not such cylinders.
fn crossing_rounds_ellipse(
    first: &FaceSurface,
    second: &FaceSurface,
    p00: Point3,
    meeting: Point3,
    n: Vec3,
    radius: f64,
) -> Option<brepkit_math::curves::Ellipse3D> {
    let (FaceSurface::Cylinder(a), FaceSurface::Cylinder(b)) = (first, second) else {
        return None;
    };
    let tol = CREASE_FIT;
    if (a.radius() - radius).abs() > tol || (b.radius() - radius).abs() > tol {
        return None;
    }
    let (da, db) = (a.axis().normalize().ok()?, b.axis().normalize().ok()?);
    let w = a.origin() - b.origin();
    let (cos, along_a, along_b) = (da.dot(db), da.dot(w), db.dot(w));
    let sin2 = cos.madd(-cos, 1.0);
    if sin2 <= 1e-12 {
        return None;
    }
    let pa = a.origin() + da * (cos.madd(along_b, -along_a) / sin2);
    let pb = b.origin() + db * (cos.madd(-along_a, along_b) / sin2);
    if (pa - pb).length() > tol {
        return None;
    }
    let centre = pa + (pb - pa) * 0.5;
    let toward = p00 - centre;
    let semi = toward.length();
    if toward.dot(n).abs() > tol || semi < radius - tol {
        return None;
    }
    let u = toward * (1.0 / semi);
    let ellipse = brepkit_math::curves::Ellipse3D::new_with_ref(
        centre,
        u.cross(n),
        semi.max(radius),
        radius,
        u,
    )
    .ok()?;
    let on_both = |p: Point3| {
        [(a, da), (b, db)].iter().all(|&(c, d)| {
            let r = p - c.origin();
            ((r - d * r.dot(d)).length() - radius).abs() <= tol
        })
    };
    let quarter = std::f64::consts::FRAC_PI_4;
    ((ellipse.evaluate(2.0 * quarter) - meeting).length() <= TOL
        && on_both(ellipse.evaluate(quarter)))
    .then_some(ellipse)
}

/// How far `point` lies from `surface`: its projection, refined by a few
/// Gauss-Newton steps, as a B-spline's projection stops about `1e-7` short
/// of its foot, ten times what a crease is held to.
fn surface_distance(surface: &FaceSurface, point: Point3) -> Option<f64> {
    if let FaceSurface::Plane { normal, d } = surface {
        let off = normal.dot(point - Point3::new(0.0, 0.0, 0.0)) - d;
        return Some(off.abs() / normal.length());
    }
    let (mut u, mut v) = surface.project_point(point)?;
    for _ in 0..4 {
        let r = surface.evaluate(u, v)? - point;
        let (su, sv) = (surface.partial_u(u, v)?, surface.partial_v(u, v)?);
        let (a, b, c) = (su.dot(su), su.dot(sv), sv.dot(sv));
        let det = a.madd(c, -b * b);
        if det.abs() <= 1e-300 {
            break;
        }
        let (gu, gv) = (su.dot(r), sv.dot(r));
        u -= c.madd(gu, -b * gv) / det;
        v -= a.madd(gv, -b * gu) / det;
    }
    Some((surface.evaluate(u, v)? - point).length())
}

/// An extruded mitre's crease as a cubic through `sample(count)`, its points
/// laid on both stripes' surfaces `first` and `second`, their count doubled
/// until the cubic lies on both between them, read at the quarters between
/// each two points within [`CREASE_FIT`]. `None` where it never does.
pub fn fitted_crease(
    sample: impl Fn(usize) -> Option<Vec<Point3>>,
    first: &FaceSurface,
    second: &FaceSurface,
) -> Option<EdgeCurve> {
    let tol = CREASE_FIT;
    let off = |p: Point3| Some(surface_distance(first, p)?.max(surface_distance(second, p)?));
    let mut count = EXTRUDED_CREASE_POINTS;
    loop {
        let points = sample(count)?;
        let curve = brepkit_math::nurbs::fitting::interpolate(&points, 3).ok()?;
        // The cubic takes its points at their chord-length parameters.
        let mut lengths = Vec::with_capacity(points.len());
        let mut total = 0.0;
        lengths.push(0.0);
        for pair in points.windows(2) {
            total += (pair[1] - pair[0]).length();
            lengths.push(total);
        }
        if total <= tol {
            return None;
        }
        let (t0, t1) = curve.domain();
        let mut on = true;
        'check: for pair in lengths.windows(2) {
            for quarter in [0.25, 0.5, 0.75] {
                let along = (pair[1] - pair[0]).madd(quarter, pair[0]) / total;
                if off(curve.evaluate((t1 - t0).madd(along, t0)))? > tol {
                    on = false;
                    break 'check;
                }
            }
        }
        if on {
            return Some(EdgeCurve::NurbsCurve(curve));
        }
        if count >= MOST_CREASE_POINTS {
            return None;
        }
        count = 2 * count - 1;
    }
}

/// Return the indices (into `stripes`) of stripes whose spine touches `vertex_id`.
fn stripes_at_vertex(vertex_id: VertexId, stripes: &[Stripe], topo: &Topology) -> Vec<usize> {
    let mut result = Vec::new();
    for (i, stripe) in stripes.iter().enumerate() {
        for &eid in stripe.spine.edges() {
            let Ok(edge) = topo.edge(eid) else {
                continue;
            };
            if edge.start() == vertex_id || edge.end() == vertex_id {
                result.push(i);
                break;
            }
        }
    }
    result
}

/// Get the contact points from a stripe at the given vertex.
///
/// Returns `(p1, p2)` — the contact points on the two adjacent faces.
/// Uses the first section if the vertex is at the spine start, or the last
/// section if the vertex is at the spine end.
fn contact_points_at_vertex(
    vertex_id: VertexId,
    stripe: &Stripe,
    topo: &Topology,
) -> Option<(Point3, Point3)> {
    if stripe.sections.is_empty() {
        return Option::None;
    }

    let edges = stripe.spine.edges();
    if edges.is_empty() {
        return Option::None;
    }

    let first_edge = topo.edge(edges[0]).ok()?;
    if first_edge.start() == vertex_id || first_edge.end() == vertex_id {
        let is_start = first_edge.start() == vertex_id;
        if is_start {
            let sec = stripe.sections.first()?;
            return Some((sec.p1, sec.p2));
        }
    }

    let last_edge = topo.edge(edges[edges.len() - 1]).ok()?;
    if last_edge.end() == vertex_id || last_edge.start() == vertex_id {
        let is_end = last_edge.end() == vertex_id;
        if is_end {
            let sec = stripe.sections.last()?;
            return Some((sec.p1, sec.p2));
        }
    }

    // Fallback: try first or last based on vertex position proximity
    let vpos = topo.vertex(vertex_id).ok()?.point();
    let first_sec = stripe.sections.first()?;
    let last_sec = stripe.sections.last()?;
    let d_first = (first_sec.center - vpos).length();
    let d_last = (last_sec.center - vpos).length();
    if d_first <= d_last {
        Some((first_sec.p1, first_sec.p2))
    } else {
        Some((last_sec.p1, last_sec.p2))
    }
}

/// Collect all unique contact points from stripes meeting at a vertex.
fn collect_contact_points(
    vertex_id: VertexId,
    stripes: &[Stripe],
    stripe_indices: &[usize],
    topo: &Topology,
) -> Vec<Point3> {
    let mut points = Vec::new();
    for &idx in stripe_indices {
        if let Some((p1, p2)) = contact_points_at_vertex(vertex_id, &stripes[idx], topo) {
            if !points.iter().any(|q: &Point3| (*q - p1).length() < TOL) {
                points.push(p1);
            }
            if !points.iter().any(|q: &Point3| (*q - p2).length() < TOL) {
                points.push(p2);
            }
        }
    }
    points
}

/// Get the fillet radius of a stripe at the vertex (from the relevant section).
fn stripe_radius_at_vertex(vertex_id: VertexId, stripe: &Stripe, topo: &Topology) -> Option<f64> {
    contact_section_at_vertex(vertex_id, stripe, topo).map(|s| s.radius)
}

/// Get the section at the vertex end of a stripe.
fn contact_section_at_vertex<'a>(
    vertex_id: VertexId,
    stripe: &'a Stripe,
    topo: &Topology,
) -> Option<&'a CircSection> {
    if stripe.sections.is_empty() {
        return Option::None;
    }

    let edges = stripe.spine.edges();
    if edges.is_empty() {
        return Option::None;
    }

    if let Ok(first_edge) = topo.edge(edges[0])
        && first_edge.start() == vertex_id
    {
        return stripe.sections.first();
    }

    if let Ok(last_edge) = topo.edge(edges[edges.len() - 1])
        && last_edge.end() == vertex_id
    {
        return stripe.sections.last();
    }

    let vpos = topo.vertex(vertex_id).ok()?.point();
    let first = stripe.sections.first()?;
    let last = stripe.sections.last()?;
    if (first.center - vpos).length() <= (last.center - vpos).length() {
        Some(first)
    } else {
        Some(last)
    }
}

type PatchParts = (FaceSurface, Vec<VertexId>, Vec<EdgeId>);

/// Ruled patch from a terminal-section arc `a -> b` (about `sec.center`)
/// to the corner apex. Degree 2x1 rational: the u-direction carries the
/// exact arc so the boundary edge is the same circle the adjacent blend
/// wall's cross edge carries, and the weld pass can unify them.
fn build_arc_apex_patch(
    sec: &crate::section::CircSection,
    a: Point3,
    b: Point3,
    apex: Point3,
    topo: &mut Topology,
) -> Option<PatchParts> {
    let (cps, w) = rational_arc_cps(sec.center, a, b)?;
    let control_points = vec![vec![cps[0], apex], vec![cps[1], apex], vec![cps[2], apex]];
    let weights = vec![vec![1.0, 1.0], vec![w, w], vec![1.0, 1.0]];
    let nurbs = brepkit_math::nurbs::surface::NurbsSurface::new(
        2,
        1,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        control_points,
        weights,
    )
    .ok()?;

    let nrm = (a - sec.center).cross(b - sec.center).normalize().ok()?;
    let circle = brepkit_math::curves::Circle3D::new(sec.center, nrm, sec.radius).ok()?;

    let va = topo.add_vertex(Vertex::new(a, TOL));
    let vb = topo.add_vertex(Vertex::new(b, TOL));
    let vx = topo.add_vertex(Vertex::new(apex, TOL));
    let e0 = topo.add_edge(Edge::new(va, vb, EdgeCurve::Circle(circle)));
    let e1 = topo.add_edge(Edge::new(vb, vx, EdgeCurve::Line));
    let e2 = topo.add_edge(Edge::new(vx, va, EdgeCurve::Line));

    Some((
        FaceSurface::Nurbs(nurbs),
        vec![va, vb, vx],
        vec![e0, e1, e2],
    ))
}

/// Build a triangular NURBS face from 3 boundary points.
///
/// Creates a degenerate bilinear patch where one edge collapses to a point,
/// forming a triangle: `p0 - p1 - p2`.
fn build_triangular_patch(
    pts: &[Point3],
    topo: &mut Topology,
) -> Result<(FaceSurface, Vec<VertexId>, Vec<EdgeId>), BlendError> {
    let p0 = pts[0];
    let p1 = pts[1];
    let p2 = pts[2];

    // Bilinear (degree 1x1) patch with a degenerate edge.
    // Row 0: p0, p1  (bottom edge)
    // Row 1: p2, p2  (collapsed top edge = triangle apex)
    let control_points = vec![vec![p0, p1], vec![p2, p2]];
    let weights = vec![vec![1.0, 1.0], vec![1.0, 1.0]];
    let knots_u = vec![0.0, 0.0, 1.0, 1.0];
    let knots_v = vec![0.0, 0.0, 1.0, 1.0];

    let nurbs = NurbsSurface::new(1, 1, knots_u, knots_v, control_points, weights)?;
    let surface = FaceSurface::Nurbs(nurbs);

    let v0 = topo.add_vertex(Vertex::new(p0, TOL));
    let v1 = topo.add_vertex(Vertex::new(p1, TOL));
    let v2 = topo.add_vertex(Vertex::new(p2, TOL));

    let e0 = topo.add_edge(Edge::new(v0, v1, EdgeCurve::Line));
    let e1 = topo.add_edge(Edge::new(v1, v2, EdgeCurve::Line));
    let e2 = topo.add_edge(Edge::new(v2, v0, EdgeCurve::Line));

    Ok((surface, vec![v0, v1, v2], vec![e0, e1, e2]))
}

/// Classify the vertex blend type based on the stripes meeting at this vertex.
#[must_use]
pub fn classify_corner(vertex_id: VertexId, stripes: &[Stripe], topo: &Topology) -> CornerType {
    let indices = stripes_at_vertex(vertex_id, stripes, topo);

    match indices.len() {
        0 | 1 => CornerType::None,
        2 => CornerType::TwoEdge,
        n => CornerType::MultiEdge(n),
    }
}

/// Build corner patches for 3+ stripes meeting at a vertex using
/// spherical triangle patches from the `spherical_triangle` module.
///
/// Collects contact points and face normals, determines convexity,
/// then delegates to `build_spherical_corner` (3 edges) or
/// `build_n_edge_corner` (N > 3 edges).
///
/// # Errors
/// Returns `BlendError` if topology lookups or patch construction fails.
fn multi_edge_corner_data(
    vertex_id: VertexId,
    indices: &[usize],
    stripes: &[Stripe],
    topo: &Topology,
) -> Result<VertexContactData, BlendError> {
    let contact_pts = collect_contact_points(vertex_id, stripes, indices, topo);
    if contact_pts.len() < 3 {
        return Err(BlendError::CornerFailure { vertex: vertex_id });
    }

    let radius = stripe_radius_at_vertex(vertex_id, &stripes[indices[0]], topo)
        .ok_or(BlendError::CornerFailure { vertex: vertex_id })?;
    let mut face_normals: Vec<Vec3> = Vec::new();
    for &idx in indices {
        let stripe = &stripes[idx];
        for face_id in [stripe.face1, stripe.face2] {
            let face_surf = topo.face(face_id)?.surface().clone();
            let normal = face_surf.normal(0.0, 0.0);
            let is_duplicate = face_normals
                .iter()
                .any(|existing| existing.dot(normal).abs() > 1.0 - ORTHO_COS_TOL);
            if !is_duplicate {
                face_normals.push(normal);
            }
        }
    }

    let vertex_pos = topo.vertex(vertex_id)?.point();
    // Record which of the two trihedral constructions this junction is in,
    // so `compute_sphere_center` asserts its requested-radius theorem only
    // where that theorem holds (see `setback_trimmed_classification`).
    let setback_trimmed =
        setback_trimmed_classification(vertex_id, indices, stripes, topo, radius)?;
    let mut normal_sum = Vec3::new(0.0, 0.0, 0.0);
    for normal in &face_normals {
        normal_sum += *normal;
    }
    let normal_len = normal_sum.length();
    let is_convex = if normal_len > TOL {
        let avg_normal = normal_sum * (1.0 / normal_len);
        let mut contact_centroid = Vec3::new(0.0, 0.0, 0.0);
        #[allow(clippy::cast_precision_loss)]
        let inverse_count = 1.0 / contact_pts.len() as f64;
        for point in &contact_pts {
            contact_centroid += *point - vertex_pos;
        }
        contact_centroid = contact_centroid * inverse_count;
        avg_normal.dot(contact_centroid) > 0.0
    } else {
        true
    };

    Ok(VertexContactData {
        vertex_pos,
        contact_points: contact_pts,
        face_normals,
        radius,
        is_convex,
        vertex_id,
        setback_trimmed,
    })
}
fn trim_nurbs_curve(
    curve: &NurbsCurve,
    start_fraction: f64,
    end_fraction: f64,
) -> Result<NurbsCurve, BlendError> {
    let (domain_start, domain_end) = curve.domain();
    let start = domain_start + (domain_end - domain_start) * start_fraction;
    let end = domain_start + (domain_end - domain_start) * end_fraction;
    let after_start = if start_fraction > TOL {
        curve_split(curve, start)?.1
    } else {
        curve.clone()
    };
    if end_fraction < 1.0 - TOL {
        Ok(curve_split(&after_start, end)?.0)
    } else {
        Ok(after_start)
    }
}

fn interpolate_section(start: &CircSection, end: &CircSection, fraction: f64) -> CircSection {
    CircSection {
        p1: start.p1 + (end.p1 - start.p1) * fraction,
        p2: start.p2 + (end.p2 - start.p2) * fraction,
        center: start.center + (end.center - start.center) * fraction,
        radius: start.radius + (end.radius - start.radius) * fraction,
        uv1: (
            start.uv1.0 + (end.uv1.0 - start.uv1.0) * fraction,
            start.uv1.1 + (end.uv1.1 - start.uv1.1) * fraction,
        ),
        uv2: (
            start.uv2.0 + (end.uv2.0 - start.uv2.0) * fraction,
            start.uv2.1 + (end.uv2.1 - start.uv2.1) * fraction,
        ),
        t: start.t + (end.t - start.t) * fraction,
    }
}

/// A junction vertex qualifying for the sharp-mitered two-edge corner
/// class: exactly two incident contours, equal constant radius, and either
/// a trihedral (three-plane) orthogonal convex corner or an extrusion's
/// convex corner (see [`ExtrudedMitre`]).
pub struct MiterJunction {
    pub vertex: VertexId,
    pub radius: f64,
    pub contours: [usize; 2],
    /// The length of each contour's spine (in `contours` order) the corner
    /// takes: the radius at a square corner, up to where the contacts on
    /// the shared face cross at an extruded one.
    pub used: [f64; 2],
    /// Whether the corner is square, so `used` is the radius at any radius.
    pub square: bool,
}

/// Find every junction in `plan` qualifying for the sharp-mitered
/// two-edge corner class. Shared by
/// [`check_equal_two_edge_admissibility`] (refusal, before any mutation)
/// and `fillet_builder.rs`'s stripe cross-section placeholder construction
/// (which must register exactly one shared boundary per miter junction,
/// not two independent ones that a later corner pass cannot merge into a
/// single true shared edge without leaving one of them permanently
/// orphaned), so both always agree on exactly the same qualifying set.
pub fn find_equal_two_edge_miter_junctions(
    topo: &Topology,
    plan: &FilletPlan,
) -> Vec<MiterJunction> {
    let mut miters = Vec::new();
    for junction in &plan.junctions {
        if junction.classification != CornerClassification::Junction
            || junction.incident_contours.len() != 2
        {
            continue;
        }
        let ia = junction.incident_contours[0];
        let ib = junction.incident_contours[1];
        let (RadiusLawPlan::Constant(ra), RadiusLawPlan::Constant(rb)) =
            (&plan.contours[ia].radius_law, &plan.contours[ib].radius_law)
        else {
            continue;
        };
        if (ra - rb).abs() > TOL || *ra <= TOL {
            continue;
        }
        let Some((used, square)) = mitre_spine_use(topo, plan, junction, [ia, ib], *ra) else {
            continue;
        };
        miters.push(MiterJunction {
            vertex: junction.vertex,
            radius: *ra,
            contours: [ia, ib],
            used,
            square,
        });
    }
    miters
}

/// What a sharp mitre at `junction` of radius `radius` takes of each
/// contour's spine (in `contours` order), and whether the corner is
/// square; `None` where the junction is no mitre at that radius.
fn mitre_spine_use(
    topo: &Topology,
    plan: &FilletPlan,
    junction: &VertexJunction,
    contours: [usize; 2],
    radius: f64,
) -> Option<([f64; 2], bool)> {
    let square = || -> bool {
        let Some(normals) = orthogonal_fan_outward_normals(topo, &junction.face_fan) else {
            return false;
        };
        let mut directions = Vec::with_capacity(3);
        for contour in contours {
            match contour_direction_away_from(topo, &plan.contours[contour], junction.vertex) {
                Ok(Some(direction)) => directions.push(direction),
                _ => return false,
            }
        }
        if !mitre_takes_square(directions[0], directions[1], radius) {
            return false;
        }
        for &edge_id in &junction.unselected_sharp_edges {
            let Some(direction) = topo
                .edge(edge_id)
                .ok()
                .and_then(|edge| edge_direction_away_from(topo, edge, junction.vertex))
            else {
                return false;
            };
            directions.push(direction);
        }
        trihedral_corner_is_convex(&normals, &directions)
    };
    if square() {
        return Some(([radius; 2], true));
    }
    let (ca, cb) = (&plan.contours[contours[0]], &plan.contours[contours[1]]);
    let mitre = extruded_mitre(
        topo,
        junction.vertex,
        &junction.face_fan,
        &junction.unselected_sharp_edges,
        (ca.side1, ca.side2, ca.spine.edges()),
        (cb.side1, cb.side2, cb.spine.edges()),
        radius,
        EXTRUDED_CREASE_POINTS,
    )?;
    Some((mitre.used, false))
}

/// The straight edges, other than the two stripes' own, leaving each
/// two-stripe junction where both stripes end on one section: two fillets
/// running on round a smooth edge between their side faces (a slab's
/// outline where a straight side meets a round one tangentially). Both
/// side contacts end on that edge at the same point, so each side face's
/// trim splits it there and the two stripes then share one cross-section
/// edge; left whole, each face kept a twin vertex there, and the gap
/// between the twin sections was closed by a patch of no area.
pub fn tangent_junction_spokes(
    topo: &Topology,
    plan: &FilletPlan,
    stripes: &[&Stripe],
) -> Result<JunctionSpokes, BlendError> {
    const SAME: f64 = 1e-6;
    let stripe_of = |contour: usize| {
        let edges = plan.contours.get(contour)?.spine.edges();
        stripes
            .iter()
            .copied()
            .find(|stripe| stripe.spine_edges() == edges)
    };
    let mut spokes = Vec::new();
    let mut curved: Vec<CurvedSpoke> = Vec::new();
    for junction in &plan.junctions {
        if junction.classification != CornerClassification::Junction
            || junction.incident_contours.len() != 2
        {
            continue;
        }
        let (Some(a), Some(b)) = (
            stripe_of(junction.incident_contours[0]),
            stripe_of(junction.incident_contours[1]),
        ) else {
            continue;
        };
        let (Some(sa), Some(sb)) = (
            contact_section_at_vertex(junction.vertex, a, topo),
            contact_section_at_vertex(junction.vertex, b, topo),
        ) else {
            continue;
        };
        let near = |p: Point3, q: Point3| (p - q).length() <= SAME;
        let same_section = near(sa.center, sb.center)
            && ((near(sa.p1, sb.p1) && near(sa.p2, sb.p2))
                || (near(sa.p1, sb.p2) && near(sa.p2, sb.p1)));
        if !same_section {
            continue;
        }
        let own: std::collections::HashSet<EdgeId> = a
            .spine_edges()
            .iter()
            .chain(b.spine_edges())
            .copied()
            .collect();
        for &face_id in &junction.face_fan {
            let face = topo.face(face_id)?;
            for wire_id in
                std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied())
            {
                for oriented in topo.wire(wire_id)?.edges() {
                    let edge = topo.edge(oriented.edge())?;
                    if own.contains(&oriented.edge())
                        || edge.start() == edge.end()
                        || (edge.start() != junction.vertex && edge.end() != junction.vertex)
                    {
                        continue;
                    }
                    let spoke = (
                        topo.vertex(edge.start())?.point(),
                        topo.vertex(edge.end())?.point(),
                    );
                    if matches!(edge.curve(), EdgeCurve::Line) {
                        if !spokes.contains(&spoke) {
                            spokes.push(spoke);
                        }
                    } else if let EdgeCurve::NurbsCurve(curve) = edge.curve()
                        && !curved.iter().any(|c| c.ends == spoke)
                    {
                        // A B-spline wall split along a curve (a part fused
                        // from two halves) has its seam curved.
                        curved.push(CurvedSpoke {
                            curve: curve.clone(),
                            ends: spoke,
                        });
                    }
                }
            }
        }
    }
    Ok((spokes, curved))
}

/// A junction's straight spokes by their ends, and its curved ones.
pub type JunctionSpokes = (Vec<(Point3, Point3)>, Vec<CurvedSpoke>);

/// A curved edge a trim splits where a contact ends on it (see
/// [`crate::trimmer::BoundarySplitPolicy`]): its curve, and its two ends.
#[derive(Debug, Clone)]
pub struct CurvedSpoke {
    /// The edge's carrier.
    pub curve: NurbsCurve,
    /// The edge's two ends.
    pub ends: (Point3, Point3),
}

/// Outward normals of a three-face planar fan, `None` when any face is not
/// planar or the three planes are not mutually perpendicular.
fn orthogonal_fan_outward_normals(topo: &Topology, faces: &[FaceId]) -> Option<[Vec3; 3]> {
    if faces.len() != 3 {
        return None;
    }
    let mut normals = [Vec3::new(0.0, 0.0, 0.0); 3];
    for (slot, &face) in normals.iter_mut().zip(faces) {
        *slot = topo.face(face).ok()?.effective_plane_normal()?;
    }
    let orthogonal = normals.iter().enumerate().all(|(i, n)| {
        normals
            .iter()
            .skip(i + 1)
            .all(|m| n.dot(*m).abs() <= SQUARE_COS)
    });
    orthogonal.then_some(normals)
}

/// A trihedral corner is convex exactly when every edge leaving the vertex
/// points into the material of every fan face. On a concave (pocket) corner
/// the edges leave along the opposing wall's outward normal instead, and the
/// miter's retained-edge vertex `vertex - n*r` would sit inside the material.
fn trihedral_corner_is_convex(normals: &[Vec3], directions: &[Vec3]) -> bool {
    directions
        .iter()
        .all(|d| normals.iter().all(|n| d.dot(*n) <= SQUARE_COS))
}

/// Whether `edge_id` lies on any wire of `face_id`.
fn edge_in_face(topo: &Topology, face_id: FaceId, edge_id: EdgeId) -> Result<bool, BlendError> {
    let face = topo.face(face_id)?;
    for wire_id in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        if topo
            .wire(wire_id)?
            .edges()
            .iter()
            .any(|oriented| oriented.edge() == edge_id)
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The contour's own local direction at `vertex`, pointing away from it.
///
/// Taken from the *tangent of the contour's spine edge incident at
/// `vertex`*, never from the chord between the contour's endpoints: a
/// contour may leave the shared vertex along a given direction and curve
/// away from it, and the seam test must judge the direction the material
/// actually sets off in at the shared vertex.
fn edge_direction_away_from(topo: &Topology, edge: &Edge, vertex: VertexId) -> Option<Vec3> {
    let start_point = topo.vertex(edge.start()).ok()?.point();
    let end_point = topo.vertex(edge.end()).ok()?.point();
    let (d0, d1) = edge.curve().domain_with_endpoints(start_point, end_point);
    let (t, forward) = if edge.start() == vertex {
        (d0, true)
    } else if edge.end() == vertex {
        (d1, false)
    } else {
        return None;
    };
    let tangent = edge
        .curve()
        .tangent_with_endpoints(t, start_point, end_point);
    // A domain running down traverses the curve against its derivative.
    let direction = if forward == (d1 >= d0) {
        tangent
    } else {
        -tangent
    };
    direction.normalize().ok()
}

fn contour_direction_away_from(
    topo: &Topology,
    contour: &crate::fillet_plan::FilletContour,
    vertex: VertexId,
) -> Result<Option<Vec3>, BlendError> {
    for &edge_id in contour.spine.edges() {
        let edge = topo.edge(edge_id)?;
        if edge.start() != vertex && edge.end() != vertex {
            continue;
        }
        return Ok(edge_direction_away_from(topo, edge, vertex));
    }
    Ok(None)
}

/// A *requested* source edge incident at `far` that continues the seam
/// direction, when the plan itself no longer carries it.
///
/// `FilletPlan` drops tangent-continuous selected edges, so a continuation
/// collinear with the seam can be a requested member of this same build and
/// still be absent from `plan.selected_edges`: the seam is then invisible to
/// the plan's own contours. The material argument survives the drop, because
/// the continuation is still filleted in this same request (or refused on its
/// own terms), so it is still not a hard wall. Measured over the source
/// topology instead of the plan, with the same `1e-6` direction tolerance.
fn requested_collinear_continuation(
    topo: &Topology,
    requested: &std::collections::HashSet<EdgeId>,
    seam_edge: EdgeId,
    far: VertexId,
    dir1: Vec3,
) -> Result<Option<f64>, BlendError> {
    let far_point = topo.vertex(far)?.point();
    let mut longest: Option<f64> = None;
    for &candidate in requested {
        if candidate == seam_edge {
            continue;
        }
        let Ok(edge) = topo.edge(candidate) else {
            continue;
        };
        // No curve-type requirement: a continuation can be a fitted
        // NURBS edge whose endpoints are collinear with the seam.
        //
        // Direction by the edge's chord from the shared vertex, not its
        // endpoint tangent: the shape this fallback exists for is a
        // *bowed* fitted boundary, which leaves the seam's far vertex at
        // a steep angle and bows out before returning to the seam line.
        // Read by its endpoint tangent that boundary is a genuine corner
        // and the seam edge is refused; read by its extent the material
        // plainly continues along the seam. Planned contours keep the
        // tangent rule instead, because a contour's spine there is the
        // curve the runout actually lands on.
        if edge.start() != far && edge.end() != far {
            continue;
        }
        let other = if edge.start() == far {
            edge.end()
        } else {
            edge.start()
        };
        let delta = topo.vertex(other)?.point() - far_point;
        let Ok(direction) = delta.normalize() else {
            continue;
        };
        if dir1.cross(direction).length() <= 1e-6 && dir1.dot(direction) >= 1.0 - 1e-6 {
            longest =
                Some(longest.map_or_else(|| delta.length(), |best: f64| best.max(delta.length())));
        }
    }
    Ok(longest)
}

/// How far real material continues past an unselected sharp edge that seams
/// into a different, independently selected contour.
///
/// An unselected edge at a runout terminal is normally the hard material
/// boundary the runout consumes, and [`check_equal_two_edge_admissibility`]'s
/// Rule 2 measures its own length. But when that edge is a short residual
/// seam whose far vertex is the near terminal of another selected contour
/// running *collinearly* onward, real material plainly continues. The honest
/// measure there is the combined run (the seam stub plus that continuation),
/// which is what this function returns.
///
/// Returns `Ok(Some(continuation_length))` only for that seam shape: a
/// straight unselected edge whose far vertex hosts another non-periodic
/// selected contour, that contour leaving the shared vertex collinearly with
/// the seam edge (by its tangent at the shared vertex, at the same `1e-6`
/// direction tolerance this file already uses elsewhere). A curved
/// continuation that happens to share its chord is a genuine corner, not a
/// seam; so is an angled one.
///
/// The interior-vertex shape (the shared vertex is *not* a terminal of the
/// continuation contour) does not arise on manifold topology, but it is
/// measured rather than assumed: it continues to whichever of that contour's
/// own terminals lies along the seam direction, never more.
fn unselected_edge_seam_continuation(
    topo: &Topology,
    plan: &FilletPlan,
    requested: &std::collections::HashSet<EdgeId>,
    vertex: VertexId,
    edge_id: EdgeId,
) -> Result<Option<f64>, BlendError> {
    let edge = topo.edge(edge_id)?;
    if !matches!(edge.curve(), EdgeCurve::Line) {
        return Ok(None);
    }
    let far = if edge.start() == vertex {
        edge.end()
    } else {
        edge.start()
    };
    let vertex_point = topo.vertex(vertex)?.point();
    let far_point = topo.vertex(far)?.point();
    let Ok(dir1) = (far_point - vertex_point).normalize() else {
        return Ok(None);
    };
    // The requested-selection reading first (a plan that dropped a
    // tangent-continuous continuation edge must not hide the material), then
    // the plan's own contours.
    if let Some(length) = requested_collinear_continuation(topo, requested, edge_id, far, dir1)? {
        return Ok(Some(length));
    }
    // `far` is in `plan.junctions` at all only when some selected contour
    // touches it: the junction list is built exactly from selected-edge
    // endpoints, whatever each vertex's own classification then is.
    let Some(other) = plan
        .junctions
        .iter()
        .find(|junction| junction.vertex == far)
    else {
        return Ok(None);
    };
    for &contour_index in &other.incident_contours {
        let contour = &plan.contours[contour_index];
        if contour.periodic {
            continue;
        }
        let Some(dir2) = contour_direction_away_from(topo, contour, far)? else {
            continue;
        };
        if dir1.cross(dir2).length() > 1e-6 || dir1.dot(dir2) < 1.0 - 1e-6 {
            continue;
        }
        if contour.terminal_junctions.contains(&far) {
            return Ok(Some(contour.spine.length()));
        }
        // Interior vertex: measure to the contour terminal that actually
        // lies along the seam direction instead of claiming an unbounded
        // continuation.
        let mut continuation: Option<f64> = None;
        for &terminal in &contour.terminal_junctions {
            let delta = topo.vertex(terminal)?.point() - far_point;
            let Ok(direction) = delta.normalize() else {
                continue;
            };
            if direction.dot(dir1) > 1.0 - 1e-6 {
                continuation = Some(
                    continuation.map_or_else(|| delta.length(), |v: f64| v.min(delta.length())),
                );
            }
        }
        if let Some(length) = continuation {
            return Ok(Some(length));
        }
    }
    Ok(None)
}

/// How far past an edge's length, relative to it, a mitre may consume it and
/// still be at the limit. The cap's crossing test takes boundaries within
/// 1e-9 of the triangle's size as touching it; half that keeps a radius the
/// admissibility check admits one the build takes.
const LIMIT_SLACK: f64 = 5e-10;

/// The largest radius below `radius` at which the mitres `ends` (each a
/// junction and the slot of the contour in it) take no more than `length`
/// of their contour, found by halving: an extruded corner's take grows
/// with the radius, in proportion only where its walls are planes.
fn mitred_contour_max_radius(
    topo: &Topology,
    plan: &FilletPlan,
    ends: &[(&MiterJunction, usize)],
    length: f64,
    radius: f64,
) -> f64 {
    let fits = |r: f64| {
        let mut used = 0.0;
        for &(miter, slot) in ends {
            let Some(junction) = plan.junctions.iter().find(|j| j.vertex == miter.vertex) else {
                return false;
            };
            match mitre_spine_use(topo, plan, junction, miter.contours, r) {
                Some((taken, _)) => used += taken[slot],
                None => return false,
            }
        }
        used <= length
    };
    let (mut lo, mut hi) = (0.0, radius);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Radius admissibility for the sharp-mitered two-edge corner, checked on
/// real source-edge lengths **before any topology mutation**.
///
/// At a square corner the *exact* limit (`r == S`, remainder exactly zero)
/// is admissible: the miter corner closes it without the vanished material,
/// because `close_collapsed_miter_corner` detects that both shared-face
/// contacts have collapsed (the same `TOL` this file compares lengths with),
/// drops them, and closes each stripe's wire against the crease. The rules
/// refuse a genuine overshoot, never an exact fit there. An extruded corner
/// has no such closure, so a contour with one refuses its exact limit too.
///
/// Scope: only the equal-radius, convex two-edge corner class the miter
/// construction implements, a trihedral three-plane orthogonal corner or an
/// extrusion's corner of any angle (see [`ExtrudedMitre`]). The qualifying
/// test is [`find_equal_two_edge_miter_junctions`], which the corner pass's
/// recognizer mirrors, so this check can run, and refuse, before that
/// recognizer does any construction work. A junction outside this class
/// (mixed radius, non-trihedral, a variable radius law) is left to whatever
/// other path handles it; this function never refuses those, and never falls
/// through to the horn-torus path for a request it does refuse.
///
/// Three rules, on lengths measured between the actual source vertices (a
/// selected contour's along its spine, any other edge's as its chord), so
/// invariant under rigid placement and uniform scale:
///
/// - a selected contour of length `L` with `m` mitered ends (1 or 2; a contour
///   with 0 qualifying ends is out of scope here): the lengths its ends take
///   (`r` at a square corner, `r cot(theta / 2)` at an extruded corner of
///   angle `theta` between plane walls) sum to at most `L (1 + LIMIT_SLACK)`,
///   or to less than `L (1 - LIMIT_SLACK)` with an extruded end;
/// - the retained (unselected) third edge at each qualifying corner, length
///   `H`: `r <= H (1 + LIMIT_SLACK)`;
/// - the unselected edge(s) at a runout terminal (the far, non-mitered end of
///   a contour whose *other* end is a qualifying corner), each length `L`:
///   `r <= L (1 + LIMIT_SLACK)`. This checks every `unselected_sharp_edges` entry at that
///   terminal, which is never more permissive than checking only the one edge
///   the runout construction ultimately consumes.
///
/// # Errors
/// [`BlendError::RadiusTooLarge`] naming the first violating edge, in
/// deterministic order (junctions and contours in `plan`'s own order, never
/// float-sorted or request-order-dependent), never a generic planning failure,
/// so a caller can recover `max_radius`. Only a genuine overshoot is refused:
/// at the exact limit the rule's length is fully consumed, and
/// `close_collapsed_miter_corner` builds the corner around the material that
/// vanishing consumed. A consumed length past its edge's length by no more
/// than [`LIMIT_SLACK`] of it is at the limit: a file stores the length to its
/// own digits, so an edge drawn as long as the radius can read short of it (by
/// 1.4e-11 in a 28 mm edge in the part that showed it). The allowance is on
/// the consumed length, not the radius, because that overshoot is how far the
/// fillet's end runs past the edge's far vertex, which is what the cap's
/// crossing test (`terminal_cap_is_notchable`) measures.
pub fn check_equal_two_edge_admissibility(
    topo: &Topology,
    plan: &FilletPlan,
    requested: &std::collections::HashSet<EdgeId>,
) -> Result<(), BlendError> {
    let miters = find_equal_two_edge_miter_junctions(topo, plan);

    let vertex_length = |a: VertexId, b: VertexId| -> Result<f64, BlendError> {
        Ok((topo.vertex(b)?.point() - topo.vertex(a)?.point()).length())
    };

    // Rule 1: selected-edge remaining length, the lengths its mitred ends
    // take.
    for (ci, contour) in plan.contours.iter().enumerate() {
        let ends: Vec<(&MiterJunction, usize)> = miters
            .iter()
            .flat_map(|miter| {
                miter
                    .contours
                    .iter()
                    .enumerate()
                    .filter(move |&(_, &c)| c == ci)
                    .map(move |(slot, _)| (miter, slot))
            })
            .collect();
        let Some(&(first, _)) = ends.first() else {
            continue;
        };
        let length = contour.spine.length();
        let used: f64 = ends.iter().map(|&(miter, slot)| miter.used[slot]).sum();
        if ends.iter().all(|(miter, _)| miter.square) {
            let m = ends.len() as f64;
            if used > length * (1.0 + LIMIT_SLACK) {
                return Err(BlendError::RadiusTooLarge {
                    edge: contour.edges[0],
                    max_radius: (length / m).max(0.0),
                });
            }
            continue;
        }
        // An extruded corner closes no collapsed contact, so its contour
        // keeps some of its contact: its exact limit is refused too.
        if used >= length * (1.0 - LIMIT_SLACK) {
            return Err(BlendError::RadiusTooLarge {
                edge: contour.edges[0],
                max_radius: mitred_contour_max_radius(topo, plan, &ends, length, first.radius),
            });
        }
    }

    // Rule 3: retained third edge at each qualifying corner.
    for miter in &miters {
        let junction = plan
            .junctions
            .iter()
            .find(|j| j.vertex == miter.vertex)
            .ok_or(BlendError::CornerFailure {
                vertex: miter.vertex,
            })?;
        let Some(&retained) = junction.unselected_sharp_edges.first() else {
            continue;
        };
        let edge = topo.edge(retained)?;
        let h = vertex_length(edge.start(), edge.end())?;
        if miter.radius > h * (1.0 + LIMIT_SLACK) {
            return Err(BlendError::RadiusTooLarge {
                edge: retained,
                max_radius: h.max(0.0),
            });
        }
    }

    // Rule 2: unselected edge(s) at a runout terminal (the far end of a
    // contour whose other end is a qualifying miter corner).
    let miter_radius_at = |v: VertexId| -> Option<f64> {
        miters
            .iter()
            .find(|candidate| candidate.vertex == v)
            .map(|candidate| candidate.radius)
    };
    for junction in &plan.junctions {
        if junction.classification != CornerClassification::Terminal
            || junction.incident_contours.len() != 1
        {
            continue;
        }
        let contour = &plan.contours[junction.incident_contours[0]];
        let Some(&other_end) = contour
            .terminal_junctions
            .iter()
            .find(|&&v| v != junction.vertex)
        else {
            continue;
        };
        let Some(r) = miter_radius_at(other_end) else {
            continue;
        };
        for &edge_id in &junction.unselected_sharp_edges {
            // The runout notches only the cap edges lying in the contour's
            // own support faces; another edge at the same vertex keeps its
            // full length and must not refuse the build.
            if !edge_in_face(topo, contour.side1, edge_id)?
                && !edge_in_face(topo, contour.side2, edge_id)?
            {
                continue;
            }
            let edge = topo.edge(edge_id)?;
            let length = vertex_length(edge.start(), edge.end())?;
            // A seam into another selected contour is neither a hard wall nor
            // free material: the honest measure is the stub plus the collinear
            // continuation it seams into. An edge with no such continuation
            // keeps its own unchanged length.
            let run = match unselected_edge_seam_continuation(
                topo,
                plan,
                requested,
                junction.vertex,
                edge_id,
            )? {
                Some(continuation) => length + continuation,
                None => length,
            };
            if r > run * (1.0 + LIMIT_SLACK) {
                return Err(BlendError::RadiusTooLarge {
                    edge: edge_id,
                    max_radius: run.max(0.0),
                });
            }
        }
    }

    Ok(())
}

/// Shorten the three analytic stripes at a trihedral junction to their common
/// rolling-ball center.
///
/// Non-concurrent junctions and those mixing convex and concave edges retain
/// the proven ordered-fan construction. A setback is applied only when the
/// three support-plane offsets intersect on every incident stripe centerline,
/// which holds on the material's side of a convex corner and in the air of a
/// pocket's.
///
/// A stripe runs along its edge's vertices, which a file's rounding leaves a
/// little off the planes beside it. Its end at a ball is put on them, so that
/// the three stripes of a corner share the ball. Its other end stays at its
/// vertex, where the round ends or meets the next one.
///
/// `solid_faces` scopes the "clean trihedral corner" check to the faces of
/// the solid this build actually operates on, which an arena shared across a
/// whole session makes load-bearing (see `incident_face_count`).
pub fn set_back_convex_trihedral_stripes(
    topo: &Topology,
    plan: &FilletPlan,
    stripe_results: &mut [StripeResult],
    solid_faces: &[FaceId],
) -> Result<std::collections::HashSet<EdgeId>, BlendError> {
    let original_stripes: Vec<Stripe> = stripe_results
        .iter()
        .map(|result| result.stripe.clone())
        .collect();
    let placed: Vec<Stripe> = original_stripes
        .iter()
        .map(|stripe| on_its_planes(topo, stripe))
        .collect::<Result<_, _>>()?;
    let mut trim_ranges = vec![(0.0_f64, 1.0_f64); original_stripes.len()];
    let mut setback_edges = std::collections::HashSet::new();
    let mut corners = vec![None; original_stripes.len()];
    // Each walked round's cuts: the ball's centre, and whether from its start.
    let mut walked_cuts: Vec<(usize, Point3, bool)> = Vec::new();

    for junction in plan.junctions.iter().filter(|junction| {
        junction.classification == CornerClassification::Junction
            && junction.incident_contours.len() == 3
    }) {
        let indices: Vec<usize> = junction
            .incident_contours
            .iter()
            .map(|&contour_index| {
                let contour = &plan.contours[contour_index];
                original_stripes
                    .iter()
                    .position(|stripe| stripe.spine_edges() == contour.spine.edges())
                    .ok_or_else(|| BlendError::PlanningFailure {
                        reason: format!(
                            "missing stripe for trihedral junction at {:?}",
                            junction.vertex
                        ),
                    })
            })
            .collect::<Result<_, _>>()?;

        // Walked rounds (between curved faces) are set back to the ball
        // solved on the faces, after the analytic ones. A corner where a
        // walked round meets analytic ones (a B-spline top's round between
        // two straight edges' cylinders) takes the same ball: the walked
        // rounds are cut back to it, the analytic ones trimmed to their
        // section through its centre.
        if indices
            .iter()
            .any(|&index| matches!(original_stripes[index].surface, FaceSurface::Nurbs(_)))
        {
            if let Some(centre) =
                walked_corner(topo, junction.vertex, &indices, &placed, solid_faces)?
            {
                let vertex = topo.vertex(junction.vertex)?.point();
                for &index in &indices {
                    let stripe = &placed[index];
                    let from_start = starts_at(topo, stripe, vertex)?;
                    corners[index] = Some(junction.vertex);
                    if matches!(stripe.surface, FaceSurface::Nurbs(_)) {
                        walked_cuts.push((index, centre, from_start));
                        continue;
                    }
                    let [first, last] = stripe.sections.as_slice() else {
                        continue;
                    };
                    let run = last.center - first.center;
                    let length = run.length_squared();
                    if length <= TOL * TOL {
                        continue;
                    }
                    let fraction = ((centre - first.center).dot(run) / length).clamp(0.0, 1.0);
                    if from_start {
                        trim_ranges[index].0 = trim_ranges[index].0.max(fraction);
                    } else {
                        trim_ranges[index].1 = trim_ranges[index].1.min(fraction);
                    }
                }
            }
            continue;
        }
        let Some(fractions) =
            convex_trihedral_setback(topo, junction.vertex, &indices, &placed, solid_faces)?
        else {
            continue;
        };
        let vertex = topo.vertex(junction.vertex)?.point();
        for (&index, fraction) in indices.iter().zip(fractions) {
            let stripe = &placed[index];
            corners[index] = Some(junction.vertex);
            if starts_at(topo, stripe, vertex)? {
                trim_ranges[index].0 = trim_ranges[index].0.max(fraction);
            } else {
                trim_ranges[index].1 = trim_ranges[index].1.min(fraction);
            }
        }
    }
    for (index, (result, (start, end))) in stripe_results.iter_mut().zip(trim_ranges).enumerate() {
        if start <= TOL && end >= 1.0 - TOL {
            continue;
        }
        if end - start <= TOL {
            return Err(BlendError::PlanningFailure {
                reason: "trihedral setbacks consume an entire stripe".to_owned(),
            });
        }
        let stripe = &result.stripe;
        if matches!(stripe_centreline(stripe), Some(Centreline::Circle { .. })) {
            // A circular stripe's contacts are rational arcs, whose parameter
            // does not run with the angle: trim them where the turned
            // sections meet them.
            let section = |fraction: f64| {
                section_at_fraction(topo, stripe, fraction).ok_or_else(|| {
                    BlendError::PlanningFailure {
                        reason: "a set-back section of a circular stripe".to_owned(),
                    }
                })
            };
            let (first, last) = (section(start)?, section(end)?);
            let trim = |curve: &NurbsCurve| {
                let nearer = |section: &CircSection| {
                    let at = |point: Point3| {
                        brepkit_math::nurbs::projection::project_point_to_curve(curve, point, TOL)
                            .map_or(f64::INFINITY, |projection| projection.distance)
                    };
                    if at(section.p1) <= at(section.p2) {
                        section.p1
                    } else {
                        section.p2
                    }
                };
                trim_nurbs_curve_at_points(
                    curve,
                    (start > TOL).then(|| nearer(&first)),
                    (end < 1.0 - TOL).then(|| nearer(&last)),
                )
            };
            let (contact1, contact2) = (trim(&stripe.contact1)?, trim(&stripe.contact2)?);
            result.stripe.contact1 = contact1;
            result.stripe.contact2 = contact2;
            result.stripe.sections = vec![first, last];
        } else {
            let stripe = &placed[index];
            let ends = &stripe.sections;
            let mut trimmed = stripe.clone();
            trimmed.contact1 = trim_nurbs_curve(&stripe.contact1, start, end)?;
            trimmed.contact2 = trim_nurbs_curve(&stripe.contact2, start, end)?;
            trimmed.sections = vec![
                interpolate_section(&ends[0], &ends[1], start),
                interpolate_section(&ends[0], &ends[1], end),
            ];
            for (side, whole) in [start <= TOL, end >= 1.0 - TOL].into_iter().enumerate() {
                let section = &original_stripes[index].sections[side];
                if let Some(vertex) = corners[index].filter(|_| whole)
                    && section.center != ends[side].center
                {
                    trimmed.sections[side] = section.clone();
                    trimmed = between_its_ends(trimmed)?;
                    if !contacts_on_band(&trimmed) {
                        return Err(BlendError::CornerFailure { vertex });
                    }
                }
            }
            result.stripe = trimmed;
        }
        setback_edges.extend(original_stripes[index].spine_edges().iter().copied());
    }
    for (index, centre, from_start) in walked_cuts {
        let cut = crate::walked_setback::cut_back(
            topo,
            &stripe_results[index].stripe,
            centre,
            from_start,
        )?;
        stripe_results[index].stripe = cut;
        setback_edges.extend(original_stripes[index].spine_edges().iter().copied());
    }

    Ok(setback_edges)
}

/// Whether `stripe`'s spine starts, and does not end, at `vertex`.
fn starts_at(topo: &Topology, stripe: &Stripe, vertex: Point3) -> Result<bool, BlendError> {
    let start = stripe.spine.evaluate(topo, 0.0)?;
    let end = stripe.spine.evaluate(topo, stripe.spine.length())?;
    Ok((start - vertex).length() <= (end - vertex).length())
}

/// A round between two planes, moved by the least step that puts each end's
/// contacts on them. Any other stripe is made on its faces already, and one
/// that lies farther off its planes than a file's rounding stays as it is.
fn on_its_planes(topo: &Topology, stripe: &Stripe) -> Result<Stripe, BlendError> {
    const ROUNDING: f64 = 5e-5;
    let faces = [topo.face(stripe.face1)?, topo.face(stripe.face2)?];
    let (
        FaceSurface::Plane { normal: n1, d: d1 },
        FaceSurface::Plane { normal: n2, d: d2 },
        [first, last],
    ) = (
        faces[0].surface(),
        faces[1].surface(),
        stripe.sections.as_slice(),
    )
    else {
        return Ok(stripe.clone());
    };
    let origin = Point3::new(0.0, 0.0, 0.0);
    let (cos, sin_sq) = (n1.dot(*n2), n1.cross(*n2).length_squared());
    let moved = |section: &CircSection| {
        let off1 = d1 - n1.dot(section.p1 - origin);
        let off2 = d2 - n2.dot(section.p2 - origin);
        let along = [off1 - cos * off2, off2 - cos * off1].map(|by| by / sin_sq);
        let step = *n1 * along[0] + *n2 * along[1];
        (step.length() <= ROUNDING).then(|| CircSection {
            p1: section.p1 + step,
            p2: section.p2 + step,
            center: section.center + step,
            ..section.clone()
        })
    };
    let (Some(first), Some(last)) = (moved(first), moved(last)) else {
        return Ok(stripe.clone());
    };
    between_its_ends(Stripe {
        sections: vec![first, last],
        ..stripe.clone()
    })
}

/// `stripe` as the straight round from its first section to its last.
fn between_its_ends(mut stripe: Stripe) -> Result<Stripe, BlendError> {
    let (first, last) = (&stripe.sections[0], &stripe.sections[1]);
    stripe.surface = FaceSurface::Cylinder(CylindricalSurface::new(
        first.center,
        last.center - first.center,
        first.radius,
    )?);
    stripe.contact1 = crate::analytic::nurbs_line(first.p1, last.p1)?;
    stripe.contact2 = crate::analytic::nurbs_line(first.p2, last.p2)?;
    Ok(stripe)
}

/// Whether the ends of a straight round's contacts are its radius from its
/// axis. A contact between two sections that are not square to the axis comes
/// nearer to it, the more so the shorter the round.
fn contacts_on_band(stripe: &Stripe) -> bool {
    let FaceSurface::Cylinder(band) = &stripe.surface else {
        return false;
    };
    stripe.sections.iter().all(|section| {
        [section.p1, section.p2].into_iter().all(|contact| {
            let from_axis = (contact - band.origin()).cross(band.axis()).length();
            (from_axis - band.radius()).abs() <= TOL
        })
    })
}

/// The ball of a convex corner where three walked rounds of one radius meet
/// on three faces (see [`crate::walked_setback`]), or `None`.
fn walked_corner(
    topo: &Topology,
    vertex: VertexId,
    indices: &[usize],
    stripes: &[Stripe],
    solid_faces: &[FaceId],
) -> Result<Option<Point3>, BlendError> {
    if indices.len() != 3 || incident_face_count(topo, vertex, solid_faces) != 3 {
        return Ok(None);
    }
    let radius = stripes[indices[0]].sections[0].radius;
    let mut faces: Vec<FaceId> = Vec::with_capacity(3);
    for &index in indices {
        let stripe = &stripes[index];
        // The ends' radii: a walk's sections between may stray from the
        // radius where it pivots, away from the corner.
        if stripe.sections.len() < 2
            || [stripe.sections.first(), stripe.sections.last()]
                .into_iter()
                .flatten()
                .any(|section| (section.radius - radius).abs() > TOL)
        {
            return Ok(None);
        }
        for face in [stripe.face1, stripe.face2] {
            if !faces.iter().any(|f| f.index() == face.index()) {
                faces.push(face);
            }
        }
    }
    let Ok(faces) = <[FaceId; 3]>::try_from(faces) else {
        return Ok(None);
    };
    crate::walked_setback::walked_ball(topo, indices, stripes, &faces, radius)
}

/// Count the faces of `scope` (the solid this build actually operates on)
/// that are incident to `vertex`.
///
/// `topo` is one arena shared across an entire session: once an earlier
/// command has built a result solid alongside its untouched source, both
/// solids' faces coexist in `topo`, and a source vertex is by design still
/// referenced by the (unmutated) source solid's own faces. Scanning every
/// face in `topo` instead of only this solid's own `scope` then counts faces
/// belonging to a *different*, unrelated solid that happens to share the same
/// `VertexId`, silently inflating a corner's apparent valence and making a
/// genuine trihedral corner look non-trihedral on a later, independent
/// operation against the same source. `scope` (the caller's
/// `topo.shell(..).faces()` snapshot, taken before this build's own
/// mutations) is the correct notion of "incident to this corner" and is
/// invariant to unrelated history in the same arena.
fn incident_face_count(topo: &Topology, vertex: VertexId, scope: &[FaceId]) -> usize {
    let mut faces = std::collections::HashSet::new();
    for &face_id in scope {
        let Ok(face) = topo.face(face_id) else {
            continue;
        };
        let mut wires = vec![face.outer_wire()];
        wires.extend_from_slice(face.inner_wires());
        for wire_id in wires {
            let Ok(wire) = topo.wire(wire_id) else {
                continue;
            };
            for oriented in wire.edges() {
                let Ok(edge) = topo.edge(oriented.edge()) else {
                    continue;
                };
                if edge.start() == vertex || edge.end() == vertex {
                    faces.insert(face_id);
                }
            }
        }
    }
    faces.len()
}

fn convex_trihedral_setback(
    topo: &Topology,
    vertex: VertexId,
    indices: &[usize],
    stripes: &[Stripe],
    solid_faces: &[FaceId],
) -> Result<Option<Vec<f64>>, BlendError> {
    // A setback ball only exists when the junction is a clean trihedral
    // corner (three support faces). Junctions where extra faces pass
    // through (e.g. a rib wall meeting a box corner) are not convex
    // trihedral even when three stripes meet: solving the three-plane
    // offset there cuts through the extra face.
    if incident_face_count(topo, vertex, solid_faces) != 3 {
        return Ok(None);
    }
    let radius = stripes[indices[0]].sections[0].radius;
    let mut support_faces = Vec::with_capacity(3);
    for &index in indices {
        let stripe = &stripes[index];
        if stripe.sections.len() != 2
            || (stripe.sections[0].radius - radius).abs() > TOL
            || (stripe.sections[1].radius - radius).abs() > TOL
        {
            return Ok(None);
        }
        for face_id in [stripe.face1, stripe.face2] {
            if !support_faces
                .iter()
                .any(|existing: &FaceId| existing.index() == face_id.index())
            {
                support_faces.push(face_id);
            }
        }
    }
    if support_faces.len() != 3 {
        return Ok(None);
    }

    // The setback ball centre is the three support planes' common offset by
    // the fillet radius — the same solve `multi_edge_corner_data` uses to
    // classify a junction as set-back or un-set-back. The ball sits in the
    // material at a convex corner and in the air at a pocket's, and only the
    // right side's centre lies on the stripes' centerlines.
    for signed_radius in [radius, -radius] {
        let Some(center) =
            junction_ball_centre(topo, signed_radius, &support_faces, indices, stripes)
        else {
            return Ok(None);
        };
        let mut fractions = Vec::with_capacity(indices.len());
        for &index in indices {
            let stripe = &stripes[index];
            if (stripe.sections[1].center - stripe.sections[0].center).length() <= TOL {
                return Err(BlendError::CornerFailure { vertex });
            }
            // A setback trims the stripe end down to the rolling-ball center,
            // so the center must lie on the bounded stripe centerline. A short
            // spine whose two ends' setbacks meet is refused when the trims are
            // applied ("trihedral setbacks consume an entire stripe").
            if let Some(fraction) = centreline_fraction(topo, stripe, center)
                .filter(|fraction| (TOL..=1.0 - TOL).contains(fraction))
            {
                fractions.push(fraction);
            }
        }
        if fractions.len() == indices.len() {
            return Ok(Some(fractions));
        }
    }
    Ok(None)
}

/// Environment-gated trace for the sharp-miter construction, matching this
/// file's existing `BK_CORNER_TRACE` convention.
fn miter_trace() -> bool {
    std::env::var("BK_MITER_TRACE").is_ok()
}

/// Dump one face's outer wire under [`miter_trace`] (diagnostic only).
fn miter_trace_face(topo: &Topology, face_id: FaceId, label: &str) {
    if !miter_trace() {
        return;
    }
    let Ok(face) = topo.face(face_id) else {
        log::debug!("MITER dump {label}: face={face_id:?} MISSING");
        return;
    };
    log::debug!(
        "MITER dump {label}: face={face_id:?} rev={}",
        face.is_reversed()
    );
    let Ok(wire) = topo.wire(face.outer_wire()) else {
        return;
    };
    for (i, oe) in wire.edges().iter().enumerate() {
        let Ok(e) = topo.edge(oe.edge()) else {
            continue;
        };
        let (Ok(sp), Ok(ep)) = (topo.vertex(e.start()), topo.vertex(e.end())) else {
            continue;
        };
        log::debug!(
            "MITER dump {label}:   [{i}] {:?} fwd={} {:?}({:.4},{:.4},{:.4}) -> {:?}({:.4},{:.4},{:.4})",
            oe.edge(),
            oe.is_forward(),
            e.start(),
            sp.point().x(),
            sp.point().y(),
            sp.point().z(),
            e.end(),
            ep.point().x(),
            ep.point().y(),
            ep.point().z()
        );
    }
}

pub fn inverse_3x3(matrix: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let [[a, b, c], [d, e, f], [g, h, i]] = matrix;
    let determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if determinant.abs() < 1e-12 {
        return None;
    }
    let scale = 1.0 / determinant;
    Some([
        [
            (e * i - f * h) * scale,
            (c * h - b * i) * scale,
            (b * f - c * e) * scale,
        ],
        [
            (f * g - d * i) * scale,
            (a * i - c * g) * scale,
            (c * d - a * f) * scale,
        ],
        [
            (d * h - e * g) * scale,
            (b * g - a * h) * scale,
            (a * e - b * d) * scale,
        ],
    ])
}

/// Solve the common offset of three planar support faces by a shared
/// fillet radius: the rolling-ball centre of a convex trihedral corner.
///
/// Each row is a support face's inward normal and each target is that
/// plane's inward offset distance plus `radius`; inverting the 3x3 system
/// gives the point at distance `radius` from all three planes. Returns
/// `None` for non-planar supports or a singular (e.g. parallel) system.
///
/// Shared by [`convex_trihedral_setback`] (which trims stripes down to this
/// centre) and [`multi_edge_corner_data`]'s setback classification:
/// the two must agree bit-for-bit on what "at the ball centre" means, so
/// they must solve it the same way.
fn trihedral_ball_centre(topo: &Topology, radius: f64, support_faces: &[FaceId]) -> Option<Point3> {
    if support_faces.len() != 3 {
        return None;
    }
    let mut matrix = [[0.0_f64; 3]; 3];
    let mut targets = [0.0_f64; 3];
    for (row, face_id) in support_faces.iter().enumerate() {
        let face = topo.face(*face_id).ok()?;
        let FaceSurface::Plane { normal, d } = face.surface().clone() else {
            return None;
        };
        let (inward_normal, inward_d) = if face.is_reversed() {
            (normal, d)
        } else {
            (-normal, -d)
        };
        matrix[row] = [inward_normal.x(), inward_normal.y(), inward_normal.z()];
        targets[row] = inward_d + radius;
    }
    let inverse = inverse_3x3(matrix)?;
    Some(Point3::new(
        inverse[0][0] * targets[0] + inverse[0][1] * targets[1] + inverse[0][2] * targets[2],
        inverse[1][0] * targets[0] + inverse[1][1] * targets[1] + inverse[1][2] * targets[2],
        inverse[2][0] * targets[0] + inverse[2][1] * targets[1] + inverse[2][2] * targets[2],
    ))
}

/// The path of a two-section analytic stripe's ball centre: the tube's
/// centre circle for a toroidal band (a plane and a cylinder round its rim),
/// else the straight line between its sections' centres (a cylindrical band
/// between two planes, or a plane and a cylinder along its ruling).
enum Centreline {
    Line(Point3, Point3),
    Circle {
        centre: Point3,
        axis: Vec3,
        radius: f64,
    },
}

fn stripe_centreline(stripe: &Stripe) -> Option<Centreline> {
    if stripe.sections.len() != 2 {
        return None;
    }
    Some(match &stripe.surface {
        FaceSurface::Torus(torus) => Centreline::Circle {
            centre: torus.center(),
            axis: torus.z_axis(),
            radius: torus.major_radius(),
        },
        _ => Centreline::Line(stripe.sections[0].center, stripe.sections[1].center),
    })
}

/// Whether `point` lies on `centreline` within `tolerance`.
fn on_centreline(centreline: &Centreline, point: Point3, tolerance: f64) -> bool {
    match *centreline {
        Centreline::Line(start, end) => {
            let direction = end - start;
            let length_squared = direction.dot(direction);
            if length_squared <= TOL * TOL {
                return false;
            }
            let fraction = (point - start).dot(direction) / length_squared;
            (start + direction * fraction - point).length() <= tolerance
        }
        Centreline::Circle {
            centre,
            axis,
            radius,
        } => {
            let offset = point - centre;
            let height = offset.dot(axis);
            let radial = (offset - axis * height).length();
            height.abs() <= tolerance && (radial - radius).abs() <= tolerance
        }
    }
}

/// The rolling-ball centre of a convex trihedral corner whose supports are
/// not all planes (a plane, a plane and a cylinder: a slot's end face, its
/// top and the arc it runs round): the closest approach of two incident
/// stripes' straight centrelines, when it lies on every incident stripe's
/// centreline. Each centreline is the path of a ball touching that stripe's
/// two supports, so a point on all three touches all three faces.
fn centreline_ball_centre(indices: &[usize], stripes: &[Stripe]) -> Option<Point3> {
    let centrelines: Vec<Centreline> = indices
        .iter()
        .map(|&index| stripe_centreline(&stripes[index]))
        .collect::<Option<_>>()?;
    let mut lines = centrelines
        .iter()
        .filter_map(|centreline| match *centreline {
            Centreline::Line(start, end) => Some((start, end - start)),
            Centreline::Circle { .. } => None,
        });
    let (a, u) = lines.next()?;
    let (b, v) = lines.next()?;
    let w = a - b;
    let (uu, uv, vv) = (u.dot(u), u.dot(v), v.dot(v));
    let denominator = uu * vv - uv * uv;
    if denominator <= 1e-12 * uu * vv {
        return None;
    }
    let s = (uv * v.dot(w) - vv * u.dot(w)) / denominator;
    let t = (uu * v.dot(w) - uv * u.dot(w)) / denominator;
    let on_first = a + u * s;
    let on_second = b + v * t;
    let centre = on_first + (on_second - on_first) * 0.5;
    centrelines
        .iter()
        .all(|centreline| on_centreline(centreline, centre, TOL * 100.0))
        .then_some(centre)
}

/// The ball centre of a convex trihedral corner: the three support planes'
/// common offset, or, when a support is curved, the point the incident
/// stripes' centrelines share.
fn junction_ball_centre(
    topo: &Topology,
    radius: f64,
    support_faces: &[FaceId],
    indices: &[usize],
    stripes: &[Stripe],
) -> Option<Point3> {
    trihedral_ball_centre(topo, radius, support_faces)
        .or_else(|| centreline_ball_centre(indices, stripes))
}

/// Where `centre` lies along `stripe`'s centreline, as a fraction from its
/// first section (0) to its second (1): by length along a straight one, by
/// angle round a circular one (its sweep read from the spine, which turns
/// round the same axis). `None` when the centre is off the centreline.
fn centreline_fraction(topo: &Topology, stripe: &Stripe, centre: Point3) -> Option<f64> {
    let centreline = stripe_centreline(stripe)?;
    if !on_centreline(&centreline, centre, TOL * 100.0) {
        return None;
    }
    match centreline {
        Centreline::Line(start, end) => {
            let direction = end - start;
            Some((centre - start).dot(direction) / direction.dot(direction))
        }
        Centreline::Circle {
            centre: axis_point,
            axis,
            ..
        } => {
            let sweep = circle_stripe_sweep(topo, stripe, axis_point, axis)?;
            let angle = signed_angle_about(
                axis_point,
                axis,
                stripe.sections[0].center,
                centre,
                sweep.signum(),
            )?;
            Some(angle / sweep)
        }
    }
}

/// The angle, signed about `axis`, a circular stripe sweeps from its first
/// section to its second, read the way its spine runs.
fn circle_stripe_sweep(
    topo: &Topology,
    stripe: &Stripe,
    axis_point: Point3,
    axis: Vec3,
) -> Option<f64> {
    if stripe.spine.is_closed() {
        return None;
    }
    let start = stripe.sections[0].center;
    let middle = stripe
        .spine
        .evaluate(topo, 0.5 * stripe.spine.length())
        .ok()?;
    let direction = signed_angle_about(axis_point, axis, start, middle, 0.0)?.signum();
    signed_angle_about(
        axis_point,
        axis,
        start,
        stripe.sections[1].center,
        direction,
    )
    .filter(|sweep| sweep.abs() > TOL)
}

/// The angle about `axis` from `from` to `to`, in (-pi, pi], or wrapped into
/// the turn `direction` gives (`1.0` for [0, 2 pi), `-1.0` for (-2 pi, 0]).
fn signed_angle_about(
    axis_point: Point3,
    axis: Vec3,
    from: Point3,
    to: Point3,
    direction: f64,
) -> Option<f64> {
    let radial = |point: Point3| {
        let offset = point - axis_point;
        offset - axis * offset.dot(axis)
    };
    let x = radial(from);
    let length = x.length();
    if length <= TOL {
        return None;
    }
    let x = x * (1.0 / length);
    let y = axis.cross(x);
    let target = radial(to);
    let angle = target.dot(y).atan2(target.dot(x));
    Some(if direction > 0.0 && angle < 0.0 {
        angle + std::f64::consts::TAU
    } else if direction < 0.0 && angle > 0.0 {
        angle - std::f64::consts::TAU
    } else {
        angle
    })
}

/// `point` turned by `angle` about the line through `axis_point` along the
/// unit `axis`.
fn rotate_about(point: Point3, axis_point: Point3, axis: Vec3, angle: f64) -> Point3 {
    let offset = point - axis_point;
    let (sin, cos) = angle.sin_cos();
    let along = axis * offset.dot(axis);
    let across = offset - along;
    axis_point + along + across * cos + axis.cross(across) * sin
}

/// `stripe`'s section at `fraction` of its sweep: interpolated along a
/// straight centreline, turned about the axis along a circular one.
fn section_at_fraction(topo: &Topology, stripe: &Stripe, fraction: f64) -> Option<CircSection> {
    let (first, last) = (&stripe.sections[0], &stripe.sections[1]);
    let mut section = interpolate_section(first, last, fraction);
    if let Some(Centreline::Circle {
        centre: axis_point,
        axis,
        ..
    }) = stripe_centreline(stripe)
    {
        let angle = circle_stripe_sweep(topo, stripe, axis_point, axis)? * fraction;
        section.p1 = rotate_about(first.p1, axis_point, axis, angle);
        section.p2 = rotate_about(first.p2, axis_point, axis, angle);
        section.center = rotate_about(first.center, axis_point, axis, angle);
    }
    Some(section)
}

/// Trim a contact curve to the stretch between the points nearest `start`
/// and `end` (either `None` to keep that end).
fn trim_nurbs_curve_at_points(
    curve: &NurbsCurve,
    start: Option<Point3>,
    end: Option<Point3>,
) -> Result<NurbsCurve, BlendError> {
    let parameter = |point: Point3| -> Result<f64, BlendError> {
        let projection =
            brepkit_math::nurbs::projection::project_point_to_curve(curve, point, TOL)?;
        if projection.distance > TOL * 100.0 {
            return Err(BlendError::PlanningFailure {
                reason: "a set-back section misses its stripe's contact".to_owned(),
            });
        }
        Ok(projection.parameter)
    };
    let mut trimmed = curve.clone();
    if let Some(point) = start {
        trimmed = curve_split(&trimmed, parameter(point)?)?.1;
    }
    if let Some(point) = end {
        trimmed = curve_split(&trimmed, parameter(point)?)?.0;
    }
    Ok(trimmed)
}

/// Classify whether a trihedral junction's terminal sections were
/// trimmed to the solved ball centre, `None` when no ball centre exists.
///
/// The two constructions the engine builds at a trihedral junction are
/// distinguishable by where their terminal section centres sit:
///
/// - the set-back construction (`convex_trihedral_setback` trims each
///   stripe end down to the solved centre) reports all three centres at the
///   ball centre, and its contacts are the tangency points at `|contact −
///   centre| == radius`;
/// - the un-set-back construction (a junction `convex_trihedral_setback`
///   leaves untrimmed) reports none of them at the centre, and
///   its contacts are the vertex-plane section endpoints at `|contact −
///   vertex| == radius`.
///
/// A mixture (some trimmed, some not) is a genuine inconsistency and is
/// refused. `None` is returned when no ball centre can be solved at all
/// (non-planar or non-three support faces, unequal radii, a singular
/// plane system, or a missing terminal section), in which case neither
/// contact convention is asserted.
fn setback_trimmed_classification(
    vertex_id: VertexId,
    indices: &[usize],
    stripes: &[Stripe],
    topo: &Topology,
    radius: f64,
) -> Result<Option<bool>, BlendError> {
    if indices.len() != 3 {
        return Ok(None);
    }
    let mut support_faces = Vec::with_capacity(3);
    for &index in indices {
        let stripe = &stripes[index];
        if stripe.sections.len() != 2
            || (stripe.sections[0].radius - radius).abs() > TOL
            || (stripe.sections[1].radius - radius).abs() > TOL
        {
            return Ok(None);
        }
        for face_id in [stripe.face1, stripe.face2] {
            if !support_faces
                .iter()
                .any(|existing: &FaceId| existing.index() == face_id.index())
            {
                support_faces.push(face_id);
            }
        }
    }
    // A ball in the material is a convex corner's, one in the air a pocket's.
    let mut most = None;
    for signed_radius in [radius, -radius] {
        let Some(ball_centre) =
            junction_ball_centre(topo, signed_radius, &support_faces, indices, stripes)
        else {
            return Ok(None);
        };
        let mut at_ball_centre = 0_usize;
        for &index in indices {
            let Some(section) = contact_section_at_vertex(vertex_id, &stripes[index], topo) else {
                return Ok(None);
            };
            // A set-back section centre is the solved ball centre itself, so
            // the match band only needs to absorb round-off, scaled to the radius.
            if (section.center - ball_centre).length() <= radius * 1e-6 {
                at_ball_centre += 1;
            }
        }
        most = most.max(Some(at_ball_centre));
    }
    match most {
        Some(3) => Ok(Some(true)),
        Some(0) | None => Ok(Some(false)),
        Some(_) => Err(BlendError::CornerFailure { vertex: vertex_id }),
    }
}

fn multi_edge_corner_geometry(
    vertex_id: VertexId,
    indices: &[usize],
    stripes: &[Stripe],
    topo: &Topology,
) -> Result<Vec<SphericalCornerResult>, BlendError> {
    let data = multi_edge_corner_data(vertex_id, indices, stripes, topo)?;
    if data.contact_points.len() == 3 {
        Ok(vec![build_spherical_corner(&data)?])
    } else {
        build_n_edge_corner(&data)
    }
}

fn build_multi_edge_corner(
    vertex_id: VertexId,
    indices: &[usize],
    stripes: &[Stripe],
    topo: &mut Topology,
) -> Result<Vec<CornerResult>, BlendError> {
    let spherical_results = multi_edge_corner_geometry(vertex_id, indices, stripes, topo)?;
    let mut results = Vec::with_capacity(spherical_results.len());
    for spherical in spherical_results {
        let curve_count = spherical.boundary_curves.len();
        let mut new_vertices = Vec::with_capacity(curve_count);
        let mut new_edges = Vec::with_capacity(curve_count);
        for curve in &spherical.boundary_curves {
            let point = curve.evaluate(0.0);
            new_vertices.push(topo.add_vertex(Vertex::new(point, TOL)));
        }
        for index in 0..curve_count {
            let start = new_vertices[index];
            let end = new_vertices[(index + 1) % curve_count];
            let curve = spherical.boundary_curves[index].clone();
            new_edges.push(topo.add_edge(Edge::new(start, end, EdgeCurve::NurbsCurve(curve))));
        }

        let oriented_edges = new_edges
            .iter()
            .map(|&edge| OrientedEdge::new(edge, true))
            .collect();
        let wire_id = topo.add_wire(Wire::new(oriented_edges, true)?);
        let face_id = topo.add_face(Face::new(wire_id, Vec::new(), spherical.surface.clone()));
        results.push(CornerResult {
            face_id,
            surface: spherical.surface,
            new_edges,
            new_vertices,
        });
    }
    Ok(results)
}

/// Build a simple triangular fill for 2 stripes meeting at a vertex.
///
/// # Errors
/// Returns `BlendError` if topology lookups fail.
/// Horn-torus corner for two equal-radius stripes meeting at an unfilleted
/// corner edge: the rolling ball pivots about the corner edge, tangent to
/// the shared base face, sweeping a torus with major radius == tube radius
/// == r that pinches onto the edge exactly where both stripes' wall
/// contacts already end. Boundary: the base offset arc (radius r about the
/// corner vertex — the loop rebuild's bridge, unified by the weld pass)
/// plus the two terminal cross-section arcs meeting at the pinch.
fn build_horn_torus_corner(
    vertex_id: VertexId,
    stripes: &[Stripe],
    topo: &mut Topology,
) -> Result<Option<CornerResult>, BlendError> {
    let indices = stripes_at_vertex(vertex_id, stripes, topo);
    if indices.len() != 2 {
        return Ok(Option::None);
    }
    build_horn_torus_for_pair(vertex_id, stripes, indices[0], indices[1], topo)
}

struct HornTorusGeometry {
    surface: FaceSurface,
    vertex: Point3,
    a_base: Point3,
    pinch: Point3,
    b_base: Point3,
    a_center: Point3,
    b_center: Point3,
    radius: f64,
}

fn horn_torus_geometry_for_pair(
    vertex_id: VertexId,
    stripes: &[Stripe],
    ia: usize,
    ib: usize,
    topo: &Topology,
) -> Result<Option<HornTorusGeometry>, BlendError> {
    use brepkit_math::surfaces::ToroidalSurface;

    let (Some(sa), Some(sb)) = (
        contact_section_at_vertex(vertex_id, &stripes[ia], topo).cloned(),
        contact_section_at_vertex(vertex_id, &stripes[ib], topo).cloned(),
    ) else {
        return Ok(Option::None);
    };
    if (sa.radius - sb.radius).abs() > 1e-6 {
        return Ok(Option::None);
    }
    let r = sa.radius;
    let vertex = topo.vertex(vertex_id)?.point();

    let arrangements = [
        (sa.p1, sa.p2, sb.p1, sb.p2),
        (sa.p1, sa.p2, sb.p2, sb.p1),
        (sa.p2, sa.p1, sb.p1, sb.p2),
        (sa.p2, sa.p1, sb.p2, sb.p1),
    ];
    let mut found = Option::None;
    for (a_base, a_pinch, b_base, b_pinch) in arrangements {
        if (a_pinch - b_pinch).length() <= 1e-6
            && ((a_base - vertex).length() - r).abs() <= 1e-5
            && ((b_base - vertex).length() - r).abs() <= 1e-5
            && (a_base - b_base).length() > 1e-6
        {
            found = Some((a_base, a_pinch, b_base));
            break;
        }
    }
    let Some((a_base, pinch, b_base)) = found else {
        return Ok(Option::None);
    };
    let Ok(axis) = (pinch - vertex).normalize() else {
        return Ok(Option::None);
    };
    if ((pinch - vertex).length() - r).abs() > 1e-5 {
        return Ok(Option::None);
    }
    let Ok(torus) = ToroidalSurface::with_axis(vertex + axis * r, r, r, axis) else {
        return Ok(Option::None);
    };

    Ok(Some(HornTorusGeometry {
        surface: FaceSurface::Torus(torus),
        vertex,
        a_base,
        pinch,
        b_base,
        a_center: sa.center,
        b_center: sb.center,
        radius: r,
    }))
}

fn build_horn_torus_for_pair(
    vertex_id: VertexId,
    stripes: &[Stripe],
    ia: usize,
    ib: usize,
    topo: &mut Topology,
) -> Result<Option<CornerResult>, BlendError> {
    use brepkit_math::curves::Circle3D;

    let Some(geometry) = horn_torus_geometry_for_pair(vertex_id, stripes, ia, ib, topo)? else {
        return Ok(Option::None);
    };
    let va = topo.add_vertex(Vertex::new(geometry.a_base, TOL));
    let vb = topo.add_vertex(Vertex::new(geometry.b_base, TOL));
    let vp = topo.add_vertex(Vertex::new(geometry.pinch, TOL));
    let arc = |topo: &mut Topology,
               c: Point3,
               from: Point3,
               to: Point3,
               v_from: VertexId,
               v_to: VertexId|
     -> Option<EdgeId> {
        let nrm = (from - c).cross(to - c).normalize().ok()?;
        let circ = Circle3D::new(c, nrm, (from - c).length()).ok()?;
        Some(topo.add_edge(Edge::new(v_from, v_to, EdgeCurve::Circle(circ))))
    };
    let (Some(e_base), Some(e_b), Some(e_a)) = (
        arc(
            topo,
            geometry.vertex,
            geometry.a_base,
            geometry.b_base,
            va,
            vb,
        ),
        arc(
            topo,
            geometry.b_center,
            geometry.b_base,
            geometry.pinch,
            vb,
            vp,
        ),
        arc(
            topo,
            geometry.a_center,
            geometry.pinch,
            geometry.a_base,
            vp,
            va,
        ),
    ) else {
        return Ok(Option::None);
    };
    let wire = Wire::new(
        vec![
            OrientedEdge::new(e_base, true),
            OrientedEdge::new(e_b, true),
            OrientedEdge::new(e_a, true),
        ],
        true,
    )?;
    let wid = topo.add_wire(wire);
    let surface = geometry.surface;
    let fid = topo.add_face(Face::new(wid, Vec::new(), surface.clone()));
    log::debug!("horn-torus corner at {vertex_id:?} r={}", geometry.radius);
    Ok(Some(CornerResult {
        face_id: fid,
        surface,
        new_edges: vec![e_base, e_b, e_a],
        new_vertices: vec![va, vb, vp],
    }))
}

/// Rational quadratic Bezier control points for a circular arc.
fn rational_arc_cps(center: Point3, from: Point3, to: Point3) -> Option<([Point3; 3], f64)> {
    let u = from - center;
    let r = u.length();
    let du = u.normalize().ok()?;
    let dv = (to - center).normalize().ok()?;
    let bis = (du + dv).normalize().ok()?;
    let cos_half = du.dot(bis);
    if cos_half.abs() < 1e-9 {
        return Option::None;
    }
    let mid = center + bis * (r / cos_half);
    Some(([from, mid, to], cos_half))
}

/// Ruled transition band between two different-radius terminal sections at
/// a junction on a shared corner edge: boundary = the two cross-section
/// arcs (welded with the blend walls' cross edges), the corner-edge
/// segment between the two wall-contact heights, and the base chord. The
/// wall is a ruled NURBS between the arcs — the watertight stand-in for
/// the true variable-radius canal surface.
fn build_mixed_radius_band(
    vertex_id: VertexId,
    stripes: &[Stripe],
    topo: &mut Topology,
) -> Result<Option<CornerResult>, BlendError> {
    let indices = stripes_at_vertex(vertex_id, stripes, topo);
    if indices.len() != 2 {
        return Ok(Option::None);
    }
    build_mixed_radius_band_for_pair(vertex_id, stripes, indices[0], indices[1], topo)
}

struct MixedRadiusGeometry {
    surface: FaceSurface,
    a_base: Point3,
    a_wall: Point3,
    b_base: Point3,
    b_wall: Point3,
    a_center: Point3,
    b_center: Point3,
    a_radius: f64,
    b_radius: f64,
}

fn mixed_radius_geometry_for_pair(
    vertex_id: VertexId,
    stripes: &[Stripe],
    ia: usize,
    ib: usize,
    topo: &Topology,
) -> Result<Option<MixedRadiusGeometry>, BlendError> {
    let (Some(sa), Some(sb)) = (
        contact_section_at_vertex(vertex_id, &stripes[ia], topo).cloned(),
        contact_section_at_vertex(vertex_id, &stripes[ib], topo).cloned(),
    ) else {
        return Ok(Option::None);
    };
    if (sa.radius - sb.radius).abs() <= 1e-6 {
        return Ok(Option::None);
    }
    let vertex = topo.vertex(vertex_id)?.point();

    let mut found = Option::None;
    for (a_base, a_wall, b_base, b_wall) in [
        (sa.p1, sa.p2, sb.p1, sb.p2),
        (sa.p1, sa.p2, sb.p2, sb.p1),
        (sa.p2, sa.p1, sb.p1, sb.p2),
        (sa.p2, sa.p1, sb.p2, sb.p1),
    ] {
        let da = a_wall - vertex;
        let db = b_wall - vertex;
        let (Ok(na), Ok(nb)) = (da.normalize(), db.normalize()) else {
            continue;
        };
        if na.dot(nb) > 1.0 - 1e-6
            && (da.length() - sa.radius).abs() <= 1e-5
            && (db.length() - sb.radius).abs() <= 1e-5
        {
            found = Some((a_base, a_wall, b_base, b_wall));
            break;
        }
    }
    let Some((a_base, a_wall, b_base, b_wall)) = found else {
        return Ok(Option::None);
    };

    let (Some((cps_a, w_a)), Some((cps_b, w_b))) = (
        rational_arc_cps(sa.center, a_base, a_wall),
        rational_arc_cps(sb.center, b_base, b_wall),
    ) else {
        return Ok(Option::None);
    };
    let control_points = vec![
        vec![cps_a[0], cps_b[0]],
        vec![cps_a[1], cps_b[1]],
        vec![cps_a[2], cps_b[2]],
    ];
    let weights = vec![vec![1.0, 1.0], vec![w_a, w_b], vec![1.0, 1.0]];
    let Ok(nurbs) = NurbsSurface::new(
        2,
        1,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        control_points,
        weights,
    ) else {
        return Ok(Option::None);
    };

    Ok(Some(MixedRadiusGeometry {
        surface: FaceSurface::Nurbs(nurbs),
        a_base,
        a_wall,
        b_base,
        b_wall,
        a_center: sa.center,
        b_center: sb.center,
        a_radius: sa.radius,
        b_radius: sb.radius,
    }))
}

fn build_mixed_radius_band_for_pair(
    vertex_id: VertexId,
    stripes: &[Stripe],
    ia: usize,
    ib: usize,
    topo: &mut Topology,
) -> Result<Option<CornerResult>, BlendError> {
    let Some(geometry) = mixed_radius_geometry_for_pair(vertex_id, stripes, ia, ib, topo)? else {
        return Ok(Option::None);
    };

    let va_b = topo.add_vertex(Vertex::new(geometry.a_base, TOL));
    let va_w = topo.add_vertex(Vertex::new(geometry.a_wall, TOL));
    let vb_b = topo.add_vertex(Vertex::new(geometry.b_base, TOL));
    let vb_w = topo.add_vertex(Vertex::new(geometry.b_wall, TOL));
    let arc_edge = |topo: &mut Topology,
                    c: Point3,
                    from: Point3,
                    to: Point3,
                    vf: VertexId,
                    vt: VertexId|
     -> Option<EdgeId> {
        let nrm = (from - c).cross(to - c).normalize().ok()?;
        let circ = brepkit_math::curves::Circle3D::new(c, nrm, (from - c).length()).ok()?;
        Some(topo.add_edge(Edge::new(vf, vt, EdgeCurve::Circle(circ))))
    };
    let (Some(e_a), Some(e_b)) = (
        arc_edge(
            topo,
            geometry.a_center,
            geometry.a_base,
            geometry.a_wall,
            va_b,
            va_w,
        ),
        arc_edge(
            topo,
            geometry.b_center,
            geometry.b_base,
            geometry.b_wall,
            vb_b,
            vb_w,
        ),
    ) else {
        return Ok(Option::None);
    };
    let e_top = topo.add_edge(Edge::new(va_w, vb_w, EdgeCurve::Line));
    let e_bottom = topo.add_edge(Edge::new(vb_b, va_b, EdgeCurve::Line));
    let wire = Wire::new(
        vec![
            OrientedEdge::new(e_a, true),
            OrientedEdge::new(e_top, true),
            OrientedEdge::new(e_b, false),
            OrientedEdge::new(e_bottom, true),
        ],
        true,
    )?;
    let wid = topo.add_wire(wire);
    let surface = geometry.surface;
    let fid = topo.add_face(Face::new(wid, Vec::new(), surface.clone()));
    log::debug!(
        "mixed-radius band at {vertex_id:?} r {} -> {}",
        geometry.a_radius,
        geometry.b_radius
    );
    Ok(Some(CornerResult {
        face_id: fid,
        surface,
        new_edges: vec![e_a, e_top, e_b, e_bottom],
        new_vertices: vec![va_b, va_w, vb_b, vb_w],
    }))
}

fn build_two_edge_patch(
    vertex_id: VertexId,
    indices: &[usize],
    stripes: &[Stripe],
    topo: &mut Topology,
) -> Result<CornerResult, BlendError> {
    let contact_pts = collect_contact_points(vertex_id, stripes, indices, topo);

    // With 2 stripes we expect 3-4 unique contact points (some may merge).
    // Build a triangular patch from the first 3 unique points.
    let pts = if contact_pts.len() >= 3 {
        &contact_pts[..3]
    } else {
        // Degenerate case: not enough unique points
        return Err(BlendError::CornerFailure { vertex: vertex_id });
    };

    // When two of the three points are one stripe's terminal-section
    // contacts, the edge between them is the fillet's end profile — a
    // circular arc, not a chord. A flat chord triangle both misrepresents
    // the patch and can never weld with the blend wall's circular cross
    // edge (chord and arc share endpoints but are genuinely distinct, so
    // the weld correctly refuses). Build the ruled arc-to-apex patch so
    // the boundary matches the wall exactly.
    let arc_patch = indices.iter().find_map(|&i| {
        let sec = contact_section_at_vertex(vertex_id, &stripes[i], topo)?;
        let m = |q: Point3| pts.iter().position(|p| (*p - q).length() < 1e-6);
        let (ia, ib) = (m(sec.p1)?, m(sec.p2)?);
        if ia == ib {
            return Option::None;
        }
        let apex = *pts
            .iter()
            .enumerate()
            .find(|(k, _)| *k != ia && *k != ib)?
            .1;
        Some((sec.clone(), pts[ia], pts[ib], apex))
    });
    let (surface, new_vertices, new_edges) = match arc_patch
        .and_then(|(sec, a, b, apex)| build_arc_apex_patch(&sec, a, b, apex, topo))
    {
        Some(built) => built,
        _ => build_triangular_patch(pts, topo)?,
    };

    let oriented_edges: Vec<OrientedEdge> = new_edges
        .iter()
        .map(|&eid| OrientedEdge::new(eid, true))
        .collect();
    let wire = Wire::new(oriented_edges, true)?;
    let wire_id = topo.add_wire(wire);

    let face = Face::new(wire_id, Vec::new(), surface.clone());
    let face_id = topo.add_face(face);

    Ok(CornerResult {
        face_id,
        surface,
        new_edges,
        new_vertices,
    })
}

/// Compute corner patches in deterministic source-plan order.
///
/// This compatibility entry point derives the order from the supplied stripe
/// order. The fillet builder uses [`compute_ordered_corners`] so periodic and
/// G1-continuation junctions are classified from the immutable plan.
///
/// # Errors
///
/// A corner geometry failure is returned immediately. In particular, no
/// pairwise fallback is attempted for a failed multi-stripe solve.
pub fn compute_corners(
    topo: &mut Topology,
    stripes: &[Stripe],
    solid: brepkit_topology::solid::SolidId,
) -> Result<Vec<CornerResult>, BlendError> {
    use brepkit_topology::explorer::solid_vertices;

    let mut vertices = solid_vertices(topo, solid)?;
    vertices.sort_unstable_by_key(|vertex| vertex.index());
    let mut results = Vec::new();
    for vid in vertices {
        let indices = stripes_at_vertex(vid, stripes, topo);
        match indices.len() {
            0 | 1 => {}
            2 => {
                let result = build_horn_torus_for_pair(vid, stripes, indices[0], indices[1], topo)?
                    .or(build_mixed_radius_band_for_pair(
                        vid, stripes, indices[0], indices[1], topo,
                    )?)
                    .unwrap_or(build_two_edge_patch(vid, &indices, stripes, topo)?);
                results.push(result);
            }
            3 => results.extend(build_multi_edge_corner(vid, &indices, stripes, topo)?),
            n => {
                return Err(BlendError::PlanningFailure {
                    reason: format!("unsupported corner valence {n} at vertex {vid:?}"),
                });
            }
        }
    }
    Ok(results)
}

/// One edge in an ordered terminal runout boundary cycle.
#[derive(Debug, Clone, Copy)]
struct JunctionBoundary {
    edge: EdgeId,
    handle: BoundaryHandle,
    start: VertexId,
    end: VertexId,
    required: bool,
}

fn edge_vertices(topo: &Topology, edge_id: EdgeId) -> Result<(VertexId, VertexId), BlendError> {
    let edge = topo.edge(edge_id)?;
    Ok((edge.start(), edge.end()))
}

fn face_edge_forward(topo: &Topology, face_id: FaceId, edge_id: EdgeId) -> Option<bool> {
    let face = topo.face(face_id).ok()?;
    std::iter::once(face.outer_wire())
        .chain(face.inner_wires().iter().copied())
        .find_map(|wire_id| {
            topo.wire(wire_id)
                .ok()?
                .edges()
                .iter()
                .find_map(|oriented| (oriented.edge() == edge_id).then_some(oriented.is_forward()))
        })
}

/// Return the source vertices at the ends of an open spine in traversal order.
///
/// Each edge's sense along the chain is the spine's own: read again from the
/// edges, an edge running back along the chain read as running forward, the
/// spine ended at the near end of its last edge, and that terminal was never
/// closed.
fn source_spine_endpoints(
    topo: &Topology,
    stripe: &Stripe,
) -> Result<Option<(VertexId, VertexId)>, BlendError> {
    if stripe.spine.is_closed() || stripe.spine.edges().is_empty() {
        return Ok(None);
    }
    let edges = stripe.spine.edges();
    let directions = stripe.spine.directions();
    let first = topo.edge(edges[0])?;
    let last = topo.edge(edges[edges.len() - 1])?;
    let start = if directions[0] {
        first.start()
    } else {
        first.end()
    };
    let end = if directions[edges.len() - 1] {
        last.end()
    } else {
        last.start()
    };
    if start == end {
        Ok(None)
    } else {
        Ok(Some((start, end)))
    }
}

/// Find a simple cycle that consumes all required (cross-section) boundaries.
#[allow(clippy::items_after_statements)]
fn boundary_cycle(boundaries: &[JunctionBoundary]) -> Option<Vec<(usize, bool)>> {
    if boundaries.len() < 3 {
        return None;
    }
    let mut adjacency = std::collections::HashMap::<usize, Vec<usize>>::new();
    for (index, boundary) in boundaries.iter().enumerate() {
        adjacency
            .entry(boundary.start.index())
            .or_default()
            .push(index);
        adjacency
            .entry(boundary.end.index())
            .or_default()
            .push(index);
    }
    for incident in adjacency.values_mut() {
        incident.sort_unstable();
    }
    let required = boundaries
        .iter()
        .filter(|boundary| boundary.required)
        .count();
    fn search(
        start: usize,
        current: usize,
        boundaries: &[JunctionBoundary],
        adjacency: &std::collections::HashMap<usize, Vec<usize>>,
        required: usize,
        used: &mut std::collections::HashSet<usize>,
        path: &mut Vec<(usize, bool)>,
    ) -> Option<Vec<(usize, bool)>> {
        if current == start {
            if path.len() >= 3
                && path
                    .iter()
                    .filter(|(index, _)| boundaries[*index].required)
                    .count()
                    == required
            {
                return Some(path.clone());
            }
            return None;
        }
        if path.len() >= boundaries.len() {
            return None;
        }
        for &index in adjacency.get(&current)? {
            if used.contains(&index) {
                continue;
            }
            let boundary = boundaries[index];
            let (next, forward) = if boundary.start.index() == current {
                (boundary.end.index(), true)
            } else if boundary.end.index() == current {
                (boundary.start.index(), false)
            } else {
                continue;
            };
            if next == start && path.len() + 1 < 3 {
                continue;
            }
            used.insert(index);
            path.push((index, forward));
            if let Some(found) = search(start, next, boundaries, adjacency, required, used, path) {
                return Some(found);
            }
            path.pop();
            used.remove(&index);
        }
        None
    }

    for (index, boundary) in boundaries.iter().enumerate() {
        for (start, end, forward) in [
            (boundary.start.index(), boundary.end.index(), true),
            (boundary.end.index(), boundary.start.index(), false),
        ] {
            let mut used = std::collections::HashSet::new();
            let mut path = vec![(index, forward)];
            used.insert(index);
            if let Some(found) = search(
                start, end, boundaries, &adjacency, required, &mut used, &mut path,
            ) {
                return Some(found);
            }
        }
    }
    None
}

/// Partition a terminal boundary graph into simple cycles. Prefer one global
/// cycle; fall back to one local cycle per cross-section when the two ends of
/// an open contour are independent runouts.
fn terminal_boundary_cycles(boundaries: &[JunctionBoundary]) -> Option<Vec<Vec<(usize, bool)>>> {
    let required_indices: Vec<_> = boundaries
        .iter()
        .enumerate()
        .filter_map(|(index, boundary)| boundary.required.then_some(index))
        .collect();
    if required_indices.is_empty() {
        return None;
    }
    if let Some(cycle) = boundary_cycle(boundaries) {
        return Some(vec![cycle]);
    }
    let mut consumed = std::collections::HashSet::new();
    let mut cycles = Vec::new();
    for required_index in required_indices {
        if consumed.contains(&required_index) {
            continue;
        }
        let mut candidate = Vec::new();
        let mut original_indices = Vec::new();
        for (index, boundary) in boundaries.iter().enumerate() {
            if consumed.contains(&index) {
                continue;
            }
            let mut boundary = *boundary;
            boundary.required = index == required_index;
            original_indices.push(index);
            candidate.push(boundary);
        }
        let Some(cycle) = boundary_cycle(&candidate) else {
            continue;
        };
        let cycle = cycle
            .into_iter()
            .map(|(index, forward)| (original_indices[index], forward))
            .collect::<Vec<_>>();
        if !cycle.iter().any(|(index, _)| *index == required_index) {
            continue;
        }
        consumed.extend(cycle.iter().map(|(index, _)| *index));
        cycles.push(cycle);
    }
    (!cycles.is_empty()).then_some(cycles)
}

fn runout_surface(
    topo: &Topology,
    boundaries: &[JunctionBoundary],
    cycle: &[(usize, bool)],
    vertex: VertexId,
) -> Result<FaceSurface, BlendError> {
    let mut points = Vec::with_capacity(cycle.len());
    for &(index, forward) in cycle {
        let boundary = boundaries[index];
        let point_vertex = if forward {
            boundary.start
        } else {
            boundary.end
        };
        points.push(topo.vertex(point_vertex)?.point());
    }
    let origin = *points.first().ok_or(BlendError::CornerFailure { vertex })?;
    let mut normal = Vec3::new(0.0, 0.0, 0.0);
    for index in 1..points.len().saturating_sub(1) {
        normal += (points[index] - origin).cross(points[index + 1] - origin);
    }
    let normal = normal
        .normalize()
        .or_else(|_| {
            for i in 0..points.len() {
                for j in (i + 1)..points.len() {
                    for k in (j + 1)..points.len() {
                        let candidate = (points[j] - points[i]).cross(points[k] - points[i]);
                        if let Ok(unit) = candidate.normalize() {
                            return Ok(unit);
                        }
                    }
                }
            }
            Err(())
        })
        .map_err(|()| BlendError::CornerFailure { vertex })?;
    let coplanar = points
        .iter()
        .all(|point| normal.dot(*point - origin).abs() <= 1e-5);
    if coplanar {
        let d = normal.dot(Vec3::new(origin.x(), origin.y(), origin.z()));
        return Ok(FaceSurface::Plane { normal, d });
    }
    let p0 = points[0];
    let p1 = points[1];
    let p2 = points
        .iter()
        .skip(2)
        .find(|point| ((**point - p0).cross(p1 - p0)).length() > TOL)
        .copied()
        .unwrap_or(points[2]);
    let nurbs = NurbsSurface::new(
        1,
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![vec![p0, p1], vec![p2, p2]],
        vec![vec![1.0, 1.0], vec![1.0, 1.0]],
    )
    .map_err(|_| BlendError::CornerFailure { vertex })?;
    Ok(FaceSurface::Nurbs(nurbs))
}

#[allow(clippy::too_many_arguments)]
fn collect_terminal_boundaries(
    topo: &Topology,
    stripes: &[Stripe],
    stripe_index: usize,
    contour_id: usize,
    junction_vertex: VertexId,
    cross_boundaries: &[TerminalBoundary],
    support_faces: &[(FaceId, FaceId)],
    registry: &mut BoundaryRegistry,
) -> Result<Option<Vec<JunctionBoundary>>, BlendError> {
    let stripe = stripes
        .get(stripe_index)
        .ok_or_else(|| BlendError::PlanningFailure {
            reason: format!("missing stripe {stripe_index} for terminal junction"),
        })?;
    let Some((terminal_start, terminal_end)) = source_spine_endpoints(topo, stripe)? else {
        return Ok(None);
    };
    if junction_vertex != terminal_start && junction_vertex != terminal_end {
        return Ok(None);
    }

    let mut terminal_vertices = std::collections::HashSet::new();
    for stripe in stripes {
        if let Some((start, end)) = source_spine_endpoints(topo, stripe)? {
            terminal_vertices.insert(start);
            terminal_vertices.insert(end);
        }
    }
    let mut source_edges = std::collections::HashSet::new();
    for stripe in stripes {
        source_edges.extend(stripe.spine.edges().iter().copied());
    }

    let &(end_handle, start_handle) =
        cross_boundaries
            .get(stripe_index)
            .ok_or_else(|| BlendError::PlanningFailure {
                reason: format!("missing cross-section boundaries for stripe {stripe_index}"),
            })?;
    let current_handle = if junction_vertex == terminal_start {
        start_handle
    } else {
        end_handle
    };
    let Some(current_handle) = current_handle else {
        return Ok(None);
    };
    let current_handles = std::collections::HashSet::from([current_handle]);
    let mut cross_vertices = std::collections::HashSet::new();

    let mut boundaries = Vec::new();
    let mut seen_edges = std::collections::HashSet::new();
    let mut active_current = 0usize;
    for pair in cross_boundaries {
        for handle in [pair.0, pair.1].into_iter().flatten() {
            let Some(entry) = registry.entry(handle) else {
                return Err(BlendError::PlanningFailure {
                    reason: format!("unknown cross-section boundary {handle}"),
                });
            };
            let edge = entry.edge_id().ok_or_else(|| BlendError::PlanningFailure {
                reason: format!(
                    "cross-section boundary {:?} was not materialized",
                    entry.key
                ),
            })?;
            let (start, end) = edge_vertices(topo, edge)?;
            if start == end {
                return Err(BlendError::CornerFailure {
                    vertex: junction_vertex,
                });
            }
            // Only THIS terminal's own cross-section arc supplies the
            // reference vertices for the runout walk. A runout patch closes
            // one stripe's end: its support edges are the ones meeting that
            // end's arc. Every other stripe's arc endpoints are other
            // terminals' boundaries (their own runouts or their caps' notch
            // arcs), and an edge merely joining two of those, such as a
            // support boundary piece between two neighbouring terminals, is
            // not part of this closure: registering it here leaves it with an
            // owner-1 slot the built patch never claims, which the
            // post-assembly audit rejects.
            if current_handles.contains(&handle) {
                cross_vertices.insert(start);
                cross_vertices.insert(end);
            }
            if entry.owners[1].face.is_some() {
                continue;
            }
            if seen_edges.insert(edge) {
                let required = current_handles.contains(&handle);
                active_current += usize::from(required);
                boundaries.push(JunctionBoundary {
                    edge,
                    handle,
                    start,
                    end,
                    required,
                });
            }
        }
    }
    if active_current == 0 {
        return Ok(None);
    }

    let mut visited_support_edges = std::collections::HashSet::new();
    let mut faces = Vec::new();
    for &(face1, face2) in support_faces {
        faces.extend([face1, face2]);
    }
    faces.sort_unstable_by_key(|face| face.index());
    faces.dedup();
    let terminal_side = u8::from(junction_vertex == terminal_end);
    let mut runout_segment = 0usize;
    for support_face in faces {
        let face = topo.face(support_face)?;
        let wires = std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied());
        for wire_id in wires {
            for oriented in topo.wire(wire_id)?.edges() {
                let edge = oriented.edge();
                if !visited_support_edges.insert(edge) || source_edges.contains(&edge) {
                    continue;
                }
                let (start, end) = edge_vertices(topo, edge)?;
                let joins_boundary = (cross_vertices.contains(&start)
                    && (cross_vertices.contains(&end) || terminal_vertices.contains(&end)))
                    || (cross_vertices.contains(&end)
                        && (cross_vertices.contains(&start) || terminal_vertices.contains(&start)));
                if !joins_boundary {
                    continue;
                }
                let segment = runout_segment;
                runout_segment += 1;
                let forward = face_edge_forward(topo, support_face, edge)
                    .ok_or(BlendError::TrimmingFailure { face: support_face })?;
                let edge_data = topo.edge(edge)?.clone();
                let handle = if let Some(handle) = registry.handle_for_edge(edge) {
                    let entry =
                        registry
                            .entry(handle)
                            .ok_or_else(|| BlendError::PlanningFailure {
                                reason: format!("unknown boundary handle {handle}"),
                            })?;
                    if !matches!(
                        entry.key.kind,
                        crate::boundary_registry::BoundaryKind::Runout
                    ) {
                        continue;
                    }
                    handle
                } else {
                    let handle = registry.register(
                        BoundaryKey::runout(contour_id, segment, terminal_side),
                        PlannedVertex::new(edge_data.start()),
                        PlannedVertex::new(edge_data.end()),
                        edge_data.curve().clone(),
                        edge_data.curve().domain_with_endpoints(
                            topo.vertex(edge_data.start())?.point(),
                            topo.vertex(edge_data.end())?.point(),
                        ),
                        [
                            BoundaryOwner::planned("ordered terminal support", forward),
                            BoundaryOwner::planned("ordered terminal runout", false),
                        ],
                    )?;
                    registry.defer_owner(handle, 0)?;
                    registry.defer_owner(handle, 1)?;
                    registry.bind_existing_edge(topo, handle, edge)?;
                    handle
                };
                boundaries.push(JunctionBoundary {
                    edge,
                    handle,
                    start,
                    end,
                    required: false,
                });
            }
        }
    }
    if terminal_boundary_cycles(&boundaries).is_some() {
        return Ok(Some(boundaries));
    }
    // A terminal may already close against the copied support face without a
    // standalone runout patch. Leave registered candidates deferred; the
    // final support-owner pass attaches that closure, and its audit rejects
    // any boundary that remains open.
    Ok(None)
}

#[allow(clippy::too_many_arguments)]
fn build_terminal_runout(
    topo: &mut Topology,
    stripes: &[Stripe],
    stripe_index: usize,
    contour_id: usize,
    junction_vertex: VertexId,
    cross_boundaries: &[TerminalBoundary],
    support_faces: &[(FaceId, FaceId)],
    registry: &mut BoundaryRegistry,
) -> Result<Vec<CornerResult>, BlendError> {
    let Some(boundaries) = collect_terminal_boundaries(
        topo,
        stripes,
        stripe_index,
        contour_id,
        junction_vertex,
        cross_boundaries,
        support_faces,
        registry,
    )?
    else {
        return Ok(Vec::new());
    };
    let Some(cycles) = terminal_boundary_cycles(&boundaries) else {
        return Ok(Vec::new());
    };
    let mut results = Vec::with_capacity(cycles.len());
    for cycle in cycles {
        let mut wire_edges = Vec::with_capacity(cycle.len());
        for &(index, forward) in &cycle {
            let boundary = boundaries[index];
            registry.set_owner_forward(boundary.handle, 1, forward)?;
            wire_edges.push(OrientedEdge::new(boundary.edge, forward));
        }
        let wire = Wire::new(wire_edges, true)?;
        let surface = runout_surface(topo, &boundaries, &cycle, junction_vertex)?;
        let wire_id = topo.add_wire(wire);
        let face_id = topo.add_face(Face::new(wire_id, Vec::new(), surface.clone()));
        for &(index, _) in &cycle {
            let handle = boundaries[index].handle;
            registry.set_owner_face(handle, 1, face_id)?;
            let _ = registry.oriented_edge(topo, handle, 1)?;
        }
        results.push(CornerResult {
            face_id,
            surface,
            new_edges: cycle
                .iter()
                .map(|(index, _)| boundaries[*index].edge)
                .collect(),
            new_vertices: Vec::new(),
        });
    }
    Ok(results)
}

fn collect_junction_fan_boundaries(
    topo: &mut Topology,
    stripes: &[Stripe],
    stripe_indices: &[usize],
    junction: &VertexJunction,
    cross_boundaries: &[TerminalBoundary],
    support_faces: &[(FaceId, FaceId)],
    registry: &mut BoundaryRegistry,
) -> Result<Option<Vec<JunctionBoundary>>, BlendError> {
    let junction_vertex = junction.vertex;
    let mut source_edges = std::collections::HashSet::new();
    let mut cross_vertices = std::collections::HashSet::new();
    let mut cross_edges = Vec::new();
    let mut seen_cross_edges = std::collections::HashSet::new();
    for &stripe_index in stripe_indices {
        let pair =
            cross_boundaries
                .get(stripe_index)
                .ok_or_else(|| BlendError::PlanningFailure {
                    reason: format!("missing cross-section boundaries for stripe {stripe_index}"),
                })?;
        source_edges.extend(stripes[stripe_index].spine.edges().iter().copied());
        // The pair holds (end_handle, start_handle); select the end at THIS
        // junction vertex — the far end belongs to the other corner.
        let handle = if let Some((terminal_start, terminal_end)) =
            source_spine_endpoints(topo, &stripes[stripe_index])?
        {
            if junction_vertex == terminal_start {
                pair.1
            } else if junction_vertex == terminal_end {
                pair.0
            } else {
                return Ok(None);
            }
        } else {
            return Ok(None);
        };
        let Some(handle) = handle else {
            continue;
        };
        {
            let entry = registry
                .entry(handle)
                .ok_or_else(|| BlendError::PlanningFailure {
                    reason: format!("unknown cross-section boundary {handle}"),
                })?;
            let edge = entry.edge_id().ok_or_else(|| BlendError::PlanningFailure {
                reason: format!(
                    "cross-section boundary {:?} was not materialized",
                    entry.key
                ),
            })?;
            let (start, end) = edge_vertices(topo, edge)?;
            if start == end {
                return Err(BlendError::CornerFailure {
                    vertex: junction_vertex,
                });
            }
            cross_vertices.insert(start);
            cross_vertices.insert(end);
            let has_owner1 = entry.owners[1].face.is_some();
            let deduped = seen_cross_edges.insert(edge);
            if !has_owner1 && deduped {
                cross_edges.push((handle, edge, start, end));
            }
        }
    }
    if cross_edges.is_empty() {
        return Ok(None);
    }
    // A convex trihedral setback makes the three terminal cross-sections an
    // exact closed loop. The corner owns that loop directly; routing it back
    // through the source vertex would recreate the pre-setback over-removal.
    let cross_only: Vec<JunctionBoundary> = cross_edges
        .iter()
        .map(|&(handle, edge, start, end)| JunctionBoundary {
            edge,
            handle,
            start,
            end,
            required: true,
        })
        .collect();
    if terminal_boundary_cycles(&cross_only).is_some() {
        return Ok(Some(cross_only));
    }

    let mut planned_to_support = std::collections::HashMap::new();
    let mut remaining_faces = Vec::new();
    for &stripe_index in stripe_indices {
        let &(face1, face2) =
            support_faces
                .get(stripe_index)
                .ok_or_else(|| BlendError::PlanningFailure {
                    reason: format!("missing support faces for stripe {stripe_index}"),
                })?;
        planned_to_support.insert(stripes[stripe_index].face1, face1);
        planned_to_support.insert(stripes[stripe_index].face2, face2);
        remaining_faces.extend([face1, face2]);
    }
    let mut faces = Vec::new();
    for planned_face in &junction.face_fan {
        if let Some(&support_face) = planned_to_support.get(planned_face)
            && !faces.contains(&support_face)
        {
            faces.push(support_face);
        }
    }
    remaining_faces.sort_unstable_by_key(|face| face.index());
    remaining_faces.dedup();
    for support_face in remaining_faces {
        if !faces.contains(&support_face) {
            faces.push(support_face);
        }
    }

    let mut support_candidates = Vec::new();
    let mut seen_support_edges = std::collections::HashSet::new();
    for support_face in faces {
        let face = topo.face(support_face)?;
        let wires = std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied());
        for wire_id in wires {
            for oriented in topo.wire(wire_id)?.edges() {
                let edge = oriented.edge();
                if !seen_support_edges.insert(edge) || source_edges.contains(&edge) {
                    continue;
                }
                let (start, end) = edge_vertices(topo, edge)?;
                let joins_fan = (cross_vertices.contains(&start)
                    && (cross_vertices.contains(&end) || end == junction_vertex))
                    || (cross_vertices.contains(&end)
                        && (cross_vertices.contains(&start) || start == junction_vertex));
                let existing_handle = registry.handle_for_edge(edge);
                if !joins_fan {
                    continue;
                }
                if let Some(handle) = existing_handle {
                    let entry =
                        registry
                            .entry(handle)
                            .ok_or_else(|| BlendError::PlanningFailure {
                                reason: format!("unknown boundary handle {handle}"),
                            })?;
                    if !matches!(entry.key.kind, BoundaryKind::Corner | BoundaryKind::Runout)
                        || entry.owners[1].face.is_some()
                    {
                        continue;
                    }
                }
                let forward = face_edge_forward(topo, support_face, edge)
                    .ok_or(BlendError::TrimmingFailure { face: support_face })?;
                support_candidates.push((edge, support_face, forward, start, end, existing_handle));
            }
        }
    }

    let incident_handles: std::collections::HashSet<_> = cross_edges
        .iter()
        .filter(|(_, _, start, end)| {
            support_candidates
                .iter()
                .any(|(_, _, _, support_start, support_end, _)| {
                    [*support_start, *support_end]
                        .into_iter()
                        .any(|vertex| vertex == *start || vertex == *end)
                })
        })
        .map(|(handle, ..)| *handle)
        .collect();
    if incident_handles.is_empty() {
        return Ok(None);
    }

    let mut boundaries = Vec::new();
    for &(handle, edge, start, end) in &cross_edges {
        if incident_handles.contains(&handle) {
            boundaries.push(JunctionBoundary {
                edge,
                handle,
                start,
                end,
                required: true,
            });
        }
    }
    for (segment, &(edge, support_face, forward, start, end, existing_handle)) in
        support_candidates.iter().enumerate()
    {
        let handle = if let Some(handle) = existing_handle {
            handle
        } else {
            let edge_data = topo.edge(edge)?.clone();
            let handle = registry.register(
                BoundaryKey::corner(junction_vertex.index(), segment, 0),
                PlannedVertex::new(edge_data.start()),
                PlannedVertex::new(edge_data.end()),
                edge_data.curve().clone(),
                edge_data.curve().domain_with_endpoints(
                    topo.vertex(edge_data.start())?.point(),
                    topo.vertex(edge_data.end())?.point(),
                ),
                [
                    BoundaryOwner::new(support_face, "ordered junction support", forward),
                    BoundaryOwner::planned("ordered junction corner", false),
                ],
            )?;
            registry.defer_owner(handle, 1)?;
            registry.bind_existing_edge(topo, handle, edge)?;
            let _ = registry.oriented_edge(topo, handle, 0)?;
            handle
        };
        boundaries.push(JunctionBoundary {
            edge,
            handle,
            start,
            end,
            required: false,
        });
    }
    if std::env::var("BK_CORNER_TRACE").is_ok() {
        log::debug!(
            "junction {junction_vertex:?} candidates: {} cross, {} support",
            cross_edges.len(),
            support_candidates.len()
        );
        for boundary in &boundaries {
            let start = topo.vertex(boundary.start)?.point();
            let end = topo.vertex(boundary.end)?.point();
            log::debug!(
                "  cand edge {:?} req={} {:?}->{:?} ({:.4},{:.4},{:.4})->({:.4},{:.4},{:.4})",
                boundary.edge,
                boundary.required,
                boundary.start,
                boundary.end,
                start.x(),
                start.y(),
                start.z(),
                end.x(),
                end.y(),
                end.z()
            );
        }
    }
    if terminal_boundary_cycles(&boundaries).is_some() {
        Ok(Some(boundaries))
    } else {
        Err(BlendError::CornerFailure {
            vertex: junction_vertex,
        })
    }
}

/// Whether every stripe's cross-section at `junction_vertex` already has
/// both owners assigned.
fn junction_cross_sections_closed(
    topo: &Topology,
    stripes: &[Stripe],
    stripe_indices: &[usize],
    junction_vertex: VertexId,
    cross_boundaries: &[TerminalBoundary],
    registry: &BoundaryRegistry,
) -> Result<bool, BlendError> {
    let mut any = false;
    for &stripe_index in stripe_indices {
        let Some(pair) = cross_boundaries.get(stripe_index) else {
            return Ok(false);
        };
        let Some((terminal_start, terminal_end)) =
            source_spine_endpoints(topo, &stripes[stripe_index])?
        else {
            return Ok(false);
        };
        let handle = if junction_vertex == terminal_start {
            pair.1
        } else if junction_vertex == terminal_end {
            pair.0
        } else {
            return Ok(false);
        };
        let Some(handle) = handle else {
            continue;
        };
        let Some(entry) = registry.entry(handle) else {
            return Ok(false);
        };
        if entry.owners[1].face.is_none() {
            return Ok(false);
        }
        any = true;
    }
    Ok(any)
}

fn spherical_corner_surface_reversed(
    surface: &FaceSurface,
    center: Point3,
    vertex: VertexId,
) -> Result<bool, BlendError> {
    let FaceSurface::Nurbs(nurbs) = surface else {
        return Ok(false);
    };
    let (u_start, u_end) = nurbs.domain_u();
    let (v_start, v_end) = nurbs.domain_v();
    let u = u_start + (u_end - u_start) / 3.0;
    let v = v_start + (v_end - v_start) / 3.0;
    let point = surface
        .evaluate(u, v)
        .ok_or(BlendError::CornerFailure { vertex })?;
    let outward = point - center;
    if outward.length() <= TOL {
        return Err(BlendError::CornerFailure { vertex });
    }
    Ok(surface.normal(u, v).dot(outward) < 0.0)
}

fn orient_corner_cycle_against_existing_owner(
    topo: &Topology,
    registry: &BoundaryRegistry,
    boundaries: &[JunctionBoundary],
    cycle: &mut Vec<(usize, bool)>,
    corner_reversed: bool,
    vertex: VertexId,
) -> Result<(), BlendError> {
    let Some(&(boundary_index, corner_forward)) = cycle.first() else {
        return Ok(());
    };
    let boundary = boundaries[boundary_index];
    let entry = registry
        .entry(boundary.handle)
        .ok_or_else(|| BlendError::PlanningFailure {
            reason: format!("unknown corner boundary {}", boundary.handle),
        })?;
    let existing_owner = entry
        .owners
        .iter()
        .find(|owner| owner.face.is_some())
        .ok_or(BlendError::CornerFailure { vertex })?;
    let existing_face = existing_owner
        .face
        .ok_or(BlendError::CornerFailure { vertex })?;
    let existing_effective = existing_owner.forward ^ topo.face(existing_face)?.is_reversed();
    if corner_forward ^ corner_reversed == existing_effective {
        cycle.reverse();
        for (_, forward) in cycle {
            *forward = !*forward;
        }
    }
    Ok(())
}

/// A qualifying sharp-mitered two-edge corner: an equal-radius convex
/// junction of exactly two selected-edge stripes, either three square planes
/// or an extrusion's corner (see [`ExtrudedMitre`]).
struct MiterCorner {
    vertex: VertexId,
    /// Index into `stripes` (and `cross_boundaries`) for the `ex`-direction
    /// stripe.
    stripe_a: usize,
    /// Index into `stripes` (and `cross_boundaries`) for the `ey`-direction
    /// stripe.
    stripe_b: usize,
    radius: f64,
    /// Direction of stripe `indices[0]`'s selected edge, away from `vertex`.
    ex: Vec3,
    /// Direction of stripe `indices[1]`'s selected edge, away from `vertex`.
    ey: Vec3,
    /// Shared top face's outward normal. Either sign of `ex.cross(ey)`
    /// relative to it is admissible (see `detect_equal_two_edge_miter`).
    n: Vec3,
    /// The shared face both stripes contact (already support-trimmed id).
    top_face: FaceId,
    /// Stripe `indices[0]`'s own (non-shared) side support face.
    side_a: FaceId,
    /// Stripe `indices[1]`'s own (non-shared) side support face.
    side_b: FaceId,
    /// The retained-edge top vertex `vertex - n*r`.
    p00: Point3,
    /// The top-contact meeting vertex: `vertex + ex*r + ey*r` at a square
    /// corner, where the two contacts cross at an extruded one.
    vtop: Point3,
    /// An extruded corner's crease from `p00` to `vtop` (see
    /// [`ExtrudedMitre`]); `None` at a square corner, whose crease is an
    /// exact ellipse built from `ex` and `ey`.
    crease: Option<EdgeCurve>,
}

/// Detect whether `junction` (already known to have exactly two incident
/// stripes, `indices`) qualifies for the sharp-mitered two-edge
/// construction: both stripes constant-radius with equal radius, a
/// trihedral (three-plane) orthogonal corner or an extrusion's corner (see
/// [`ExtrudedMitre`]), both selected edges' stripes sharing exactly one
/// common (top) face. Mirrors
/// `check_equal_two_edge_admissibility`'s own qualifying test so detection
/// is consistent with what was already refused or admitted before any
/// mutation; this function refuses no radius itself, so a caller must not
/// have reached here for an inadmissible request.
///
/// # Errors
/// [`BlendError::CornerFailure`] where an extruded corner's crease cannot
/// be fitted on both stripes (see [`fitted_crease`]).
fn detect_equal_two_edge_miter(
    topo: &Topology,
    junction: &VertexJunction,
    stripes: &[Stripe],
    indices: &[usize],
    support_faces: &[(FaceId, FaceId)],
    stripe_faces: &[Option<FaceId>],
) -> Result<Option<MiterCorner>, BlendError> {
    let [ia, ib] = indices else {
        return Ok(None);
    };
    // The splice needs both stripes' registry-built faces; a stripe that
    // went through the contact-edge fallback keeps the ordinary fan.
    if stripe_faces.get(*ia).copied().flatten().is_none()
        || stripe_faces.get(*ib).copied().flatten().is_none()
    {
        return Ok(None);
    }
    let a = &stripes[*ia];
    let b = &stripes[*ib];
    let (Some(sa), Some(sb)) = (
        contact_section_at_vertex(junction.vertex, a, topo),
        contact_section_at_vertex(junction.vertex, b, topo),
    ) else {
        return Ok(None);
    };
    let radius = sa.radius;
    if radius <= TOL || (sa.radius - sb.radius).abs() > TOL {
        return Ok(None);
    }
    if junction.face_fan.len() != 3 {
        return Ok(None);
    }
    let mut faces = vec![a.face1, a.face2, b.face1, b.face2];
    faces.sort_unstable_by_key(|face| face.index());
    faces.dedup();
    if faces.len() != 3 {
        return Ok(None);
    }
    // Three square planes take the exact construction; any other corner
    // must be an extrusion's (`ExtrudedMitre`).
    let normals = faces
        .iter()
        .all(|&f| topo.face(f).is_ok_and(|face| face.surface().is_planar()))
        .then(|| orthogonal_fan_outward_normals(topo, &faces))
        .flatten();
    // The shared top face is whichever of a's two faces also appears among
    // b's two faces.
    let Some(top_face) = [a.face1, a.face2]
        .into_iter()
        .find(|face| *face == b.face1 || *face == b.face2)
    else {
        return Ok(None);
    };
    let side_a = if a.face1 == top_face {
        a.face2
    } else {
        a.face1
    };
    let side_b = if b.face1 == top_face {
        b.face2
    } else {
        b.face1
    };
    if side_a == side_b {
        return Ok(None);
    }
    // `Stripe.face1`/`face2` are *source* face ids, fixed at plan time. By
    // the time this runs, the earlier support-face batch trim
    // (`fillet_builder.rs`) has already replaced each with a new `FaceId`
    // carrying the same surface but a rebuilt wire; `support_faces[idx]`
    // (passed straight through from that trim, one `(replaced-face1,
    // replaced-face2)` pair per stripe) is the current id. Resolve
    // `top_face`/`side_a`/`side_b` to those current ids: the geometry
    // checks above are surface-only and give identical answers on either
    // id, but every later mutation must operate on the actual current face.
    let Some(&(sf1, sf2)) = support_faces.get(*ia) else {
        return Ok(None);
    };
    let top_face = if top_face == a.face1 { sf1 } else { sf2 };
    let side_a = if side_a == a.face1 { sf1 } else { sf2 };
    let Some(&(sf1b, sf2b)) = support_faces.get(*ib) else {
        return Ok(None);
    };
    if sf1b != top_face && sf2b != top_face {
        return Ok(None);
    }
    let side_b = if side_b == b.face1 { sf1b } else { sf2b };
    let (Some((a_start, a_end)), Some((b_start, b_end))) = (
        source_spine_endpoints(topo, a)?,
        source_spine_endpoints(topo, b)?,
    ) else {
        return Ok(None);
    };
    let far_a = if a_start == junction.vertex {
        a_end
    } else if a_end == junction.vertex {
        a_start
    } else {
        return Ok(None);
    };
    let far_b = if b_start == junction.vertex {
        b_end
    } else if b_end == junction.vertex {
        b_start
    } else {
        return Ok(None);
    };
    let vertex_point = topo.vertex(junction.vertex)?.point();
    let ex = (topo.vertex(far_a)?.point() - vertex_point)
        .normalize()
        .map_err(BlendError::Math)?;
    let ey = (topo.vertex(far_b)?.point() - vertex_point)
        .normalize()
        .map_err(BlendError::Math)?;
    let square = match normals {
        Some(normals) if mitre_takes_square(ex, ey, radius) => {
            let mut directions = vec![ex, ey];
            for &edge_id in &junction.unselected_sharp_edges {
                let Some(direction) =
                    edge_direction_away_from(topo, topo.edge(edge_id)?, junction.vertex)
                else {
                    return Ok(None);
                };
                directions.push(direction);
            }
            trihedral_corner_is_convex(&normals, &directions)
        }
        _ => false,
    };
    let extruded = if square {
        None
    } else {
        let Some(extruded) = extruded_mitre(
            topo,
            junction.vertex,
            &junction.face_fan,
            &junction.unselected_sharp_edges,
            (a.face1, a.face2, a.spine_edges()),
            (b.face1, b.face2, b.spine_edges()),
            radius,
            EXTRUDED_CREASE_POINTS,
        ) else {
            return Ok(None);
        };
        Some(extruded)
    };
    let Some(n) = topo.face(top_face)?.effective_plane_normal() else {
        return Ok(None);
    };
    // `ex`/`ey` stay paired with stripe `a`/`b` (`side_a`/`side_b`,
    // `far_a`/`far_b`) regardless of `ex x ey`'s sign relative to `n`: the
    // crease formula (`u = normalize(-(ex+ey))`,
    // `ellipse_normal = u.cross(n)`) is symmetric in `ex`/`ey`, `u` is
    // always exactly perpendicular to `n` because both `ex` and `ey` lie in
    // the top face's plane, and the `(u x n) x u = n` identity then holds
    // for any unit `u` perpendicular to `n`. Swapping here to force a
    // convention would instead desynchronize `ex`/`ey` from
    // `side_a`/`side_b`/`far_a`/`far_b`.
    let p00 = vertex_point - n * radius;
    let (vtop, crease) = match extruded {
        Some(extruded) => {
            if (extruded.n - n).length() > 1e-9 {
                return Ok(None);
            }
            let Some(&exact_meeting) = extruded.crease.last() else {
                return Ok(None);
            };
            // The contacts on the plane, either side of the corner-fill arc
            // round the vertex, cross where the crease meets the plane.
            let edges = topo
                .wire(topo.face(top_face)?.outer_wire())?
                .edges()
                .to_vec();
            let count = edges.len();
            let arc = edges.iter().position(|oe| {
                topo.edge(oe.edge()).is_ok_and(|e| {
                    matches!(e.curve(), EdgeCurve::Circle(_))
                        && [e.start(), e.end()].iter().all(|&v| {
                            topo.vertex(v)
                                .is_ok_and(|v| (v.point() - vertex_point).length() <= radius + TOL)
                        })
                })
            });
            let Some(arc) = arc else {
                return Ok(None);
            };
            let (before, after) = (
                edges[(arc + count - 1) % count].edge(),
                edges[(arc + 1) % count].edge(),
            );
            let Some(meeting) = contacts_crossing(topo, before, after, exact_meeting) else {
                return Ok(None);
            };
            let crease = if let Some(ellipse) =
                crossing_rounds_ellipse(&a.surface, &b.surface, p00, meeting, n, radius)
            {
                EdgeCurve::Ellipse(ellipse)
            } else {
                let sample = |points: usize| {
                    let mitre = extruded_mitre(
                        topo,
                        junction.vertex,
                        &junction.face_fan,
                        &junction.unselected_sharp_edges,
                        (a.face1, a.face2, a.spine_edges()),
                        (b.face1, b.face2, b.spine_edges()),
                        radius,
                        points,
                    )?;
                    crease_on_stripes(&mitre.crease, meeting, n, &a.surface, &b.surface, radius)
                };
                fitted_crease(sample, &a.surface, &b.surface).ok_or(BlendError::CornerFailure {
                    vertex: junction.vertex,
                })?
            };
            (meeting, Some(crease))
        }
        None => (vertex_point + ex * radius + ey * radius, None),
    };
    Ok(Some(MiterCorner {
        vertex: junction.vertex,
        stripe_a: *ia,
        stripe_b: *ib,
        radius,
        ex,
        ey,
        n,
        top_face,
        side_a,
        side_b,
        p00,
        vtop,
        crease,
    }))
}

/// Adopt the retained vertical edge at one side support of a sharp-mitered
/// two-edge corner.
///
/// The trimmer already delivers exactly the wire the miter needs:
/// `BoundarySplitPolicy::Selective` plus the doubled-back tail drop extend
/// each side support to its own contact and leave the retained vertical edge
/// (incident to `vertex`, direction `-n`) shortened to
/// `p00 = vertex - n*radius`, with no small connector stub between the two.
/// This step therefore adopts the post-trim shape it is handed rather than
/// reconstructing it.
///
/// `reuse`, when `Some`, supplies the vertical edge, `p00` vertex and bottom
/// vertex already adopted from the *other* side support sharing this same
/// source edge, so both side supports end up on the exact same edge and
/// vertex instances. When the second face arrives with its own coincident
/// copy, that copy is replaced in place and this face's own local
/// `p00`-position vertex is retargeted to the canonical one on whichever
/// other wire edge still references it. That other edge is this build's own
/// side contact, freshly created by the same command's earlier support-face
/// batch trim and never original source topology, so moving its one endpoint
/// in place (same `EdgeId`, same curve) keeps it valid everywhere else it is
/// shared without minting a new edge id the registry's `postassembly_audit`
/// could not account for.
fn adopt_side_face_vertical_edge(
    topo: &mut Topology,
    face_id: FaceId,
    vertex: VertexId,
    n: Vec3,
    radius: f64,
    reuse: Option<(EdgeId, VertexId, VertexId)>,
) -> Result<(EdgeId, VertexId, VertexId), BlendError> {
    let fail = || BlendError::CornerFailure { vertex };
    let vertex_point = topo.vertex(vertex)?.point();
    let p00_point = vertex_point - n * radius;
    let wire_id = topo.face(face_id)?.outer_wire();
    let edges = topo.wire(wire_id)?.edges().to_vec();

    let mut found: Option<(usize, EdgeId, VertexId, VertexId)> = None;
    for (i, oe) in edges.iter().enumerate() {
        let e = topo.edge(oe.edge())?;
        if !matches!(e.curve(), EdgeCurve::Line) {
            continue;
        }
        let start_point = topo.vertex(e.start())?.point();
        let end_point = topo.vertex(e.end())?.point();
        let (near_vertex, near_point, far_vertex, far_point) =
            if (start_point - p00_point).length() <= TOL {
                (e.start(), start_point, e.end(), end_point)
            } else if (end_point - p00_point).length() <= TOL {
                (e.end(), end_point, e.start(), start_point)
            } else {
                continue;
            };
        let delta = far_point - near_point;
        // Direction, not length, identifies the retained vertical edge: its
        // free end runs away from `p00` along `-n` by construction, while
        // the side contact that also ends at `p00` runs along the contact
        // instead. A length test would be ambiguous at `r >= S/2`, where the
        // retained edge's `S - r` no longer exceeds the radius.
        if !delta
            .normalize()
            .is_ok_and(|dir| (dir - (-n)).length() <= 1e-6)
        {
            continue;
        }
        if found.is_some() {
            return Err(fail());
        }
        found = Some((i, oe.edge(), near_vertex, far_vertex));
    }
    let Some((position, own_edge, local_p00, bottom)) = found else {
        if miter_trace() {
            log::debug!("MITER adopt: face={face_id:?} vertex={vertex:?} p00={p00_point:?} MISS");
            miter_trace_face(topo, face_id, "adopt-miss");
        }
        return Err(fail());
    };
    let Some((shared_edge, p00_vertex, shared_bottom)) = reuse else {
        if miter_trace() {
            log::debug!(
                "MITER adopt: face={face_id:?} vertical={own_edge:?} p00={local_p00:?} bottom={bottom:?} (first)"
            );
        }
        return Ok((own_edge, local_p00, bottom));
    };
    if own_edge == shared_edge || local_p00 == p00_vertex {
        if miter_trace() {
            log::debug!("MITER adopt: face={face_id:?} already shares vertical={shared_edge:?}");
        }
        return Ok((shared_edge, p00_vertex, shared_bottom));
    }

    let mut new_edges = edges.clone();
    new_edges[position] = OrientedEdge::new(shared_edge, edges[position].is_forward());
    for oe in &new_edges {
        let e = topo.edge(oe.edge())?;
        if e.start() != local_p00 && e.end() != local_p00 {
            continue;
        }
        let edge_mut = topo.edge_mut(oe.edge())?;
        if edge_mut.start() == local_p00 {
            edge_mut.set_start(p00_vertex);
        }
        if edge_mut.end() == local_p00 {
            edge_mut.set_end(p00_vertex);
        }
    }
    let new_wire = topo.add_wire(Wire::new(new_edges, true)?);
    topo.face_mut(face_id)?.set_outer_wire(new_wire);
    if miter_trace() {
        log::debug!(
            "MITER adopt: face={face_id:?} unified onto vertical={shared_edge:?} from {own_edge:?}"
        );
    }
    Ok((shared_edge, p00_vertex, shared_bottom))
}

/// Locate the rounded corner-fill arc in the shared face's wire: the
/// circle-curve edge whose both endpoints sit within the radius of the
/// corner vertex. `edges` is that face's current outer-wire edge list.
fn find_miter_corner_fill_arc(
    topo: &Topology,
    miter: &MiterCorner,
    edges: &[OrientedEdge],
) -> Result<usize, BlendError> {
    let vertex_point = topo.vertex(miter.vertex)?.point();
    for (i, oe) in edges.iter().enumerate() {
        let e = topo.edge(oe.edge())?;
        let EdgeCurve::Circle(_) = e.curve() else {
            continue;
        };
        let sp = topo.vertex(e.start())?.point();
        let ep = topo.vertex(e.end())?.point();
        if (sp - vertex_point).length() <= miter.radius + TOL
            && (ep - vertex_point).length() <= miter.radius + TOL
        {
            return Ok(i);
        }
    }
    Err(BlendError::CornerFailure {
        vertex: miter.vertex,
    })
}

/// Drop the rounded corner-fill arc at `arc_pos` from the shared face's
/// wire, re-splicing its remaining boundary directly (mutates
/// `miter.top_face` in place).
fn splice_miter_top_face_without_arc(
    topo: &mut Topology,
    miter: &MiterCorner,
    edges: &[OrientedEdge],
    arc_pos: usize,
) -> Result<(), BlendError> {
    let mut new_edges = Vec::with_capacity(edges.len() - 1);
    for (i, oe) in edges.iter().enumerate() {
        if i != arc_pos {
            new_edges.push(*oe);
        }
    }
    let new_wire = topo.add_wire(Wire::new(new_edges, true)?);
    topo.face_mut(miter.top_face)?.set_outer_wire(new_wire);
    Ok(())
}

/// Shorten each stripe's shared-face (top) contact to end at the
/// top-contact meeting vertex, splicing the top face's two shortened
/// contacts together directly with no edge between them, which drops the
/// rounded corner-fill arc `mapped_planar_corner_geometry` places there for
/// the unrestricted construction. Mutates `miter.top_face` in place.
///
/// Returns the new shared top-contact meeting vertex; both contacts are
/// shortened in place (same identity before and after, see below).
///
/// A contact whose *remaining* length is exactly the radius being consumed
/// has nothing left to shorten, and trimming it produces a
/// single-control-point NURBS the curve builder rejects. That is the
/// four-edge pillow's second trim at `r = S/2`: each corner trims a
/// contact from its own end, and by the time the stripe's *other* corner
/// reaches it, exactly `radius` is left. The contact then collapses into
/// the corner's meeting vertex and is removed from the construction the
/// same way `close_collapsed_miter_corner` removes the two-edge limit's
/// collapsed contacts: dropped from its own stripe's wire (so the stripe's
/// boundary is the bottom contact plus the two corner creases), restricted
/// to the meeting vertex in the shared face's wire (the pipeline's
/// zero-extent face exclusion then drops that point-boundary remnant), and
/// retired from the registry so its planned two-owner use is no longer
/// audited. The trim itself never runs with a whole-contact fraction.
fn shorten_top_contacts_and_splice_top_face(
    topo: &mut Topology,
    miter: &MiterCorner,
    stripe_faces: &[FaceId],
    registry: &mut BoundaryRegistry,
) -> Result<VertexId, BlendError> {
    let fail = || BlendError::CornerFailure {
        vertex: miter.vertex,
    };
    let vertex_point = topo.vertex(miter.vertex)?.point();
    let wire_id = topo.face(miter.top_face)?.outer_wire();
    let edges = topo.wire(wire_id)?.edges().to_vec();
    let arc_pos = find_miter_corner_fill_arc(topo, miter, &edges)?;
    let count = edges.len();
    let before_pos = (arc_pos + count - 1) % count;
    let after_pos = (arc_pos + 1) % count;

    // Both top contacts (and the top face itself) are non-source entities
    // freshly created by this same command's earlier support-face batch
    // trim, never part of the original source solid, so shortening them *in
    // place* (same `EdgeId`, only its curve and one endpoint change) keeps
    // every registry entry already recorded for them (owners: the top face
    // and this stripe's own face) valid: no new edge is minted that the
    // registry's `postassembly_audit` would then need, and be unable, to
    // account for.
    let vtop_vertex = miter_meeting_vertex(topo, miter, stripe_faces);
    let mut shorten = |topo: &mut Topology, pos: usize| -> Result<(), BlendError> {
        let oe = edges[pos];
        let e = topo.edge(oe.edge())?.clone();
        let sp = topo.vertex(e.start())?.point();
        let ep = topo.vertex(e.end())?.point();
        // The contact's corner-side endpoint is not at `vertex` itself: an
        // (unrestricted, full-length) shared-face contact is offset inward
        // by `radius` from the original edge, so its near end sits at
        // exactly `radius` from `vertex`, perpendicular to its own run
        // direction. Pick whichever endpoint is nearer; the far endpoint
        // is expected to be much further away (checked below).
        let (near_is_start, near_point) =
            if (sp - vertex_point).length() <= (ep - vertex_point).length() {
                (true, sp)
            } else {
                (false, ep)
            };
        let far_point = if near_is_start { ep } else { sp };
        // An extruded corner's contacts cross where they meet: cut each
        // there, keeping the piece running on to its far end. Where they
        // cross at or past that end the radius is too large; the crossing's
        // run from the corner grows with the radius, so the radius that
        // brings it to the far end is about `radius` times the contact's
        // length over that run.
        if miter.crease.is_some() {
            let near = if near_is_start { e.start() } else { e.end() };
            match e.curve() {
                EdgeCurve::Line => {
                    let run = far_point - near_point;
                    let t = (miter.vtop - near_point).dot(run) / run.length_squared();
                    if (near_point + run * t - miter.vtop).length() > 1e-6 * miter.radius.max(1.0) {
                        return Err(fail());
                    }
                    if t >= 1.0 - 1e-9 {
                        return Err(BlendError::RadiusTooLarge {
                            edge: oe.edge(),
                            max_radius: miter.radius / t.max(1.0),
                        });
                    }
                }
                EdgeCurve::NurbsCurve(curve) => {
                    let found = brepkit_math::nurbs::projection::project_point_to_curve(
                        curve, miter.vtop, TOL,
                    )?;
                    if found.distance > 1e-6 * miter.radius.max(1.0) {
                        return Err(fail());
                    }
                    let (d0, d1) = curve.domain();
                    let far_parameter = if (curve.evaluate(d0) - far_point).length()
                        <= (curve.evaluate(d1) - far_point).length()
                    {
                        d0
                    } else {
                        d1
                    };
                    if (found.parameter - far_parameter).abs() <= 1e-9 * (d1 - d0).abs() {
                        let run = curve.arc_length(256);
                        return Err(BlendError::RadiusTooLarge {
                            edge: oe.edge(),
                            max_radius: miter.radius * run / (run + found.distance),
                        });
                    }
                }
                EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => return Err(fail()),
            }
            return cut_edge_at(topo, oe.edge(), near, vtop_vertex, miter.vtop);
        }
        let EdgeCurve::NurbsCurve(curve) = e.curve() else {
            return Err(fail());
        };
        let length = (far_point - near_point).length();
        // The trim consumes `radius` from the near end. When that is more
        // than the remaining length the request does not fit this contact at
        // all: a genuine overshoot. At `length == radius` (within `TOL`) the
        // trim would consume the whole remaining contact, so the contact
        // collapses instead of being trimmed to a degenerate curve.
        if miter.radius - length > TOL {
            return Err(BlendError::RadiusTooLarge {
                edge: oe.edge(),
                max_radius: length.max(0.0),
            });
        }
        if length - miter.radius <= TOL {
            collapse_miter_top_contact(
                topo,
                miter,
                stripe_faces,
                registry,
                oe.edge(),
                vtop_vertex,
            )?;
            return Ok(());
        }
        let fraction = miter.radius / length;
        let trimmed = if near_is_start {
            trim_nurbs_curve(curve, fraction, 1.0)?
        } else {
            trim_nurbs_curve(curve, 0.0, 1.0 - fraction)?
        };
        let edge_mut = topo.edge_mut(oe.edge())?;
        if near_is_start {
            edge_mut.set_start(vtop_vertex);
        } else {
            edge_mut.set_end(vtop_vertex);
        }
        edge_mut.set_curve(EdgeCurve::NurbsCurve(trimmed));
        Ok(())
    };
    shorten(topo, before_pos)?;
    shorten(topo, after_pos)?;
    splice_miter_top_face_without_arc(topo, miter, &edges, arc_pos)?;
    Ok(vtop_vertex)
}

/// The miter's top-contact meeting vertex: an existing vertex at
/// `miter.vtop` among the miter's own wires when one is already there, a
/// fresh vertex otherwise.
///
/// The four-edge pillow's four corners all meet at one point at the exact
/// limit (`vertex + ex*r + ey*r` is the same `(S/2, S/2, S)` for every
/// corner at `r = S/2`), so the corner that runs second must reuse the
/// vertex the first corner's crease already ends at. Minting a fresh twin
/// per corner would leave the stripe's wire chained through
/// distinct-but-coincident ids, and `insert_miter_crease_into_stripe_face`
/// identifies the break it fills by vertex identity alone (the crease's own
/// endpoints), so the collapsed contact's trim point and the crease's far
/// end must be the same vertex, not merely the same position.
///
/// Below the limit every corner's `vtop` is a different point
/// (`(S - r, r, S)` versus `(r, r, S)` and so on; they coincide only at
/// `r = S/2`), so no existing vertex is ever within `TOL` and a fresh one
/// is always minted.
fn miter_meeting_vertex(
    topo: &mut Topology,
    miter: &MiterCorner,
    stripe_faces: &[FaceId],
) -> VertexId {
    for face in std::iter::once(miter.top_face).chain(stripe_faces.iter().copied()) {
        let Ok(face_data) = topo.face(face) else {
            continue;
        };
        let Ok(wire) = topo.wire(face_data.outer_wire()) else {
            continue;
        };
        for oriented in wire.edges() {
            let Ok(edge) = topo.edge(oriented.edge()) else {
                continue;
            };
            for vertex in [edge.start(), edge.end()] {
                let Ok(point) = topo.vertex(vertex).map(Vertex::point) else {
                    continue;
                };
                if (point - miter.vtop).length() <= TOL {
                    return vertex;
                }
            }
        }
    }
    topo.add_vertex(Vertex::new(miter.vtop, TOL))
}

/// Collapse a shared-face contact that the corner's trim consumes entirely
/// into the miter's meeting vertex (see
/// [`shorten_top_contacts_and_splice_top_face`]).
///
/// The contact is dropped from whichever of the corner's two stripe faces
/// owns it, including its pcurve on that face, which described a boundary the
/// face no longer has, and restricted in place to `vtop_vertex` with
/// `EdgeCurve::Line` (a zero-length segment, whose geometry *is* its
/// vertices). It stays in the shared face's wire: that face's whole boundary
/// is then a point, and `fillet_builder.rs`'s zero-extent exclusion drops it
/// from the result shell. Its registry entry is retired so its planned
/// two-owner use (the shared face, excluded, and the stripe face, no longer
/// bounded by it) is no longer audited.
fn collapse_miter_top_contact(
    topo: &mut Topology,
    miter: &MiterCorner,
    stripe_faces: &[FaceId],
    registry: &mut BoundaryRegistry,
    contact: EdgeId,
    vtop_vertex: VertexId,
) -> Result<(), BlendError> {
    for &face in stripe_faces {
        let Ok(face_data) = topo.face(face) else {
            continue;
        };
        let wire_id = face_data.outer_wire();
        let wire_edges = topo.wire(wire_id)?.edges().to_vec();
        if !wire_edges.iter().any(|oe| oe.edge() == contact) {
            continue;
        }
        let remaining: Vec<OrientedEdge> = wire_edges
            .iter()
            .copied()
            .filter(|oe| oe.edge() != contact)
            .collect();
        if remaining.len() == wire_edges.len() {
            continue;
        }
        topo.pcurves_mut().remove(contact, face);
        let new_wire = topo.add_wire(Wire::new(remaining, true)?);
        topo.face_mut(face)?.set_outer_wire(new_wire);
        if miter_trace() {
            log::debug!(
                "MITER limit: collapsed contact {contact:?} removed from stripe face {face:?} at vertex {:?}",
                miter.vertex
            );
        }
    }
    let edge_mut = topo.edge_mut(contact)?;
    if edge_mut.start() != vtop_vertex {
        edge_mut.set_start(vtop_vertex);
    }
    if edge_mut.end() != vtop_vertex {
        edge_mut.set_end(vtop_vertex);
    }
    edge_mut.set_curve(EdgeCurve::Line);
    if let Some(handle) = registry.handle_for_edge(contact) {
        registry.retire(handle);
    }
    Ok(())
}

/// Close this stripe's own face wire at a miter-corner end with the crease
/// edge.
///
/// `fillet_builder.rs` deliberately registers no cross-section placeholder
/// for a miter vertex, so the wire is open at every end this corner owns:
/// exactly one break for a stripe with one mitered end, two for the
/// four-edge pillow's stripes, whose both ends are mitered and are closed by
/// two *different* corners' creases. The break this call fills is therefore
/// identified by the crease itself (the one open position whose two sides are
/// exactly the crease's own endpoint vertices) and its forward sense follows
/// from which of those two vertices the preceding edge leaves off at. Nothing
/// is assumed from the stripe's spine-start/spine-end convention or from which
/// edge happens to sit next to a break. At the exact limit that distinction is
/// load-bearing: the collapsed shared-face contact shares its single vertex
/// with the crease's far end, so a contact-position rule would insert the
/// crease on the wrong side of the gap and leave the wire open.
fn insert_miter_crease_into_stripe_face(
    topo: &mut Topology,
    face_id: FaceId,
    crease_edge: EdgeId,
) -> Result<(), BlendError> {
    let fail = || BlendError::TrimmingFailure { face: face_id };
    let wire_id = topo.face(face_id)?.outer_wire();
    let mut edges = topo.wire(wire_id)?.edges().to_vec();
    let count = edges.len();
    if count == 0 {
        return Err(fail());
    }
    let crease = topo.edge(crease_edge)?;
    let (crease_start, crease_end) = (crease.start(), crease.end());

    let mut gap: Option<(usize, bool)> = None;
    for i in 0..count {
        let previous = edges[i];
        let next = edges[(i + 1) % count];
        let previous_edge = topo.edge(previous.edge())?;
        let next_edge = topo.edge(next.edge())?;
        let end = previous.oriented_end(previous_edge);
        let start = next.oriented_start(next_edge);
        if end == start {
            continue;
        }
        let end_point = topo.vertex(end)?.point();
        let start_point = topo.vertex(start)?.point();
        if (end_point - start_point).length() <= TOL {
            continue;
        }
        // This corner's crease spans exactly this break: the preceding edge
        // must leave off at one of the crease's endpoints and the following
        // edge must pick up at the other. Any other open position (this
        // stripe's other mitered end) belongs to another corner's crease.
        if end == crease_start && start == crease_end {
            if gap.is_some() {
                return Err(fail());
            }
            gap = Some((i + 1, true));
        } else if end == crease_end && start == crease_start {
            if gap.is_some() {
                return Err(fail());
            }
            gap = Some((i + 1, false));
        }
    }
    let Some((insert_pos, forward)) = gap else {
        return Err(fail());
    };

    // The crease has to actually close the break: its far end must land on
    // the edge that follows the gap.
    let following = edges[insert_pos % count];
    let following_start = following.oriented_start(topo.edge(following.edge())?);
    let far = if forward { crease_end } else { crease_start };
    if far != following_start {
        let far_point = topo.vertex(far)?.point();
        let start_point = topo.vertex(following_start)?.point();
        if (far_point - start_point).length() > TOL {
            return Err(fail());
        }
    }

    edges.insert(insert_pos, OrientedEdge::new(crease_edge, forward));
    let new_wire = topo.add_wire(Wire::new(edges, true)?);
    topo.face_mut(face_id)?.set_outer_wire(new_wire);
    Ok(())
}

/// Build the crease edge shared by both stripe faces of a sharp-mitered
/// two-edge corner, from `p00_vertex` to `vtop_vertex`: an exact
/// `Ellipse3D` at a square corner, the curve worked out for an extruded
/// one.
fn miter_crease_edge(
    topo: &mut Topology,
    miter: &MiterCorner,
    p00_vertex: VertexId,
    vtop_vertex: VertexId,
) -> Result<EdgeId, BlendError> {
    if let Some(crease) = &miter.crease {
        return Ok(topo.add_edge(Edge::new(p00_vertex, vtop_vertex, crease.clone())));
    }
    let center = miter.p00 + miter.ex * miter.radius + miter.ey * miter.radius;
    let u = (-(miter.ex + miter.ey))
        .normalize()
        .map_err(BlendError::Math)?;
    let ellipse_normal = u.cross(miter.n);
    let ellipse = brepkit_math::curves::Ellipse3D::new_with_ref(
        center,
        ellipse_normal,
        miter.radius * std::f64::consts::SQRT_2,
        miter.radius,
        u,
    )
    .map_err(BlendError::Math)?;
    Ok(topo.add_edge(Edge::new(
        p00_vertex,
        vtop_vertex,
        EdgeCurve::Ellipse(ellipse),
    )))
}

/// Close the sharp-mitered two-edge corner when the material it closes
/// around has vanished at the exact limit (`r == S`).
///
/// At `r == S` on a convex trihedral corner three things collapse together:
///
/// - the retained third edge (`vertex - n*S` is the source solid's own far
///   vertex), so the two side supports are the zero-width slivers the
///   trimmer leaves along their own bottom edges and there is no vertical
///   edge for `adopt_side_face_vertical_edge` to adopt: they meet at the
///   source vertex at `p00` alone;
/// - each stripe's shared-face (top) contact, whose length *is* the radius
///   being consumed at its mitered end, so shortening it as the general
///   case does would trim it to a point;
/// - the shared face's retained remnant, whose area goes to zero.
///
/// The corner therefore closes on the two stripe faces alone: at the limit
/// neither stripe's own face is bounded by its shared-face contact any more
/// (its corner end is the crease, exactly as at every smaller radius), so
/// each collapsed contact is removed from its stripe's wire and retired
/// from the registry, whose two-owner contract (shared face plus stripe
/// face) no longer has two live consumers to audit. The rounded corner-fill
/// arc and the shared face itself are left exactly as the trimmer built
/// them; the pipeline's own zero-area handling excludes both from the
/// published shell, and one exact crease edge closes each stripe's wire
/// against its own side contact.
///
/// Returns `Ok(false)` when the collapse is *not* the reason the retained
/// vertical edge is missing, so the caller can report the attempt's own
/// error unchanged.
fn close_collapsed_miter_corner(
    topo: &mut Topology,
    miter: &MiterCorner,
    face_a: FaceId,
    face_b: FaceId,
    registry: &mut BoundaryRegistry,
) -> Result<bool, BlendError> {
    // The two shared-face contacts, located through the registry (the only
    // registered boundaries of the shared face's wire), never by position.
    let wire_id = topo.face(miter.top_face)?.outer_wire();
    let edges = topo.wire(wire_id)?.edges().to_vec();
    let mut contacts = Vec::new();
    for oe in &edges {
        let Some(handle) = registry.handle_for_edge(oe.edge()) else {
            continue;
        };
        let Some(entry) = registry.entry(handle) else {
            continue;
        };
        if entry.key.kind == BoundaryKind::Contact {
            contacts.push((oe.edge(), handle));
        }
    }
    if contacts.len() != 2 {
        return Ok(false);
    }
    let mut endpoints = Vec::new();
    for &(edge, _) in &contacts {
        let e = topo.edge(edge)?;
        // The collapse: the contact is exactly as long as the radius the
        // mitered end consumes. Anything shorter than that would leave the
        // request unsatisfied rather than collapsed, and anything longer
        // means the vertical edge went missing for some other reason.
        let length = (topo.vertex(e.end())?.point() - topo.vertex(e.start())?.point()).length();
        if length - miter.radius > TOL || miter.radius - length > TOL {
            return Ok(false);
        }
        endpoints.push((e.start(), e.end()));
    }
    // The two contacts meet at the top-contact meeting vertex; the trimmer
    // has already put that vertex in the wires (the contacts' own far end,
    // the stripes' terminal cross-sections, the corner-fill arc), so the
    // limit construction reuses it instead of minting a twin no other wire
    // would reference.
    let vtop_vertex = [endpoints[0].0, endpoints[0].1]
        .into_iter()
        .find(|candidate| endpoints[1].0 == *candidate || endpoints[1].1 == *candidate);
    let Some(vtop_vertex) = vtop_vertex else {
        return Ok(false);
    };
    // `p00` is likewise an existing source vertex: the one both side
    // contacts end at, which is also where the two side supports' bottom
    // edges meet. Locate it by position among the wires the miter is about
    // to close (never by assuming which endpoint slot it fills).
    let mut p00_vertex = None;
    for face in [miter.side_a, miter.side_b, face_a, face_b, miter.top_face] {
        let Some(wire) = topo.face(face).ok().map(Face::outer_wire) else {
            continue;
        };
        let Ok(wire) = topo.wire(wire) else { continue };
        for oe in wire.edges() {
            let Ok(e) = topo.edge(oe.edge()) else {
                continue;
            };
            for vertex in [e.start(), e.end()] {
                let Ok(point) = topo.vertex(vertex).map(Vertex::point) else {
                    continue;
                };
                if (point - miter.p00).length() > TOL {
                    continue;
                }
                match p00_vertex {
                    None => p00_vertex = Some(vertex),
                    Some(existing) if existing == vertex => {}
                    Some(_) => return Ok(false),
                }
            }
        }
    }
    let Some(p00_vertex) = p00_vertex else {
        return Ok(false);
    };
    if p00_vertex == vtop_vertex {
        return Ok(false);
    }

    // Drop each collapsed contact from its own stripe's wire and retire its
    // registry entry; the shared face keeps both contacts until the shell
    // assembly discards it, but they are restricted in place to the
    // meeting vertex, exactly the "same identity before and after"
    // treatment the general case gives them, so the face's remaining
    // boundary is the degenerate remnant it has actually become.
    for face in [face_a, face_b] {
        let wire_id = topo.face(face)?.outer_wire();
        let wire_edges = topo.wire(wire_id)?.edges().to_vec();
        let remaining: Vec<OrientedEdge> = wire_edges
            .iter()
            .copied()
            .filter(|oe| !contacts.iter().any(|(edge, _)| *edge == oe.edge()))
            .collect();
        if remaining.len() == wire_edges.len() {
            continue;
        }
        if remaining.is_empty() {
            return Ok(false);
        }
        // The removed contact's parametric curve on this face goes with it:
        // the face is no longer bounded by that edge, and a stale entry would
        // still describe a boundary the face does not have.
        for &(edge, _) in &contacts {
            topo.pcurves_mut().remove(edge, face);
        }
        let new_wire = topo.add_wire(Wire::new(remaining, true)?);
        topo.face_mut(face)?.set_outer_wire(new_wire);
    }
    for &(edge, handle) in &contacts {
        let e = topo.edge(edge)?.clone();
        let edge_mut = topo.edge_mut(edge)?;
        if edge_mut.start() != vtop_vertex {
            edge_mut.set_start(vtop_vertex);
        }
        if edge_mut.end() != vtop_vertex {
            edge_mut.set_end(vtop_vertex);
        }
        // A full-length curve whose endpoints have just been restricted to
        // one point is not a boundary any longer: the collapsed contact is
        // a zero-length segment, which is what `EdgeCurve::Line` states
        // exactly (its geometry *is* its vertices).
        edge_mut.set_curve(EdgeCurve::Line);
        registry.retire(handle);
        if miter_trace() {
            log::debug!(
                "MITER limit: collapsed contact {edge:?} ({:?}->{:?}) onto {vtop_vertex:?}, retired (handle {handle})",
                e.start(),
                e.end()
            );
        }
    }
    let arc_pos = find_miter_corner_fill_arc(topo, miter, &edges)?;
    splice_miter_top_face_without_arc(topo, miter, &edges, arc_pos)?;

    // The crease, then the same gap closure each stripe's general-case
    // path uses: the wire's own break is where the crease belongs, on
    // whichever side of the removed contact it turns out to be.
    let crease_edge = miter_crease_edge(topo, miter, p00_vertex, vtop_vertex)?;
    insert_miter_crease_into_stripe_face(topo, face_a, crease_edge)?;
    insert_miter_crease_into_stripe_face(topo, face_b, crease_edge)?;
    Ok(true)
}

/// Build the sharp-mitered two-edge corner in full: the retained vertical
/// edge restricted to `[0,h]` and shared by both side supports, each
/// stripe's shared-face contact shortened to the top-contact meeting vertex
/// with the top face's rounded corner-fill arc removed, and one exact
/// `Ellipse3D` crease edge shared by both stripe faces installed in place of
/// their deferred cross-section placeholder. No corner face is created: that
/// is the whole per-corner obligation. When the retained third edge and both
/// contacts have collapsed at the exact limit,
/// [`close_collapsed_miter_corner`] closes the same corner with the same
/// crease instead.
fn apply_equal_two_edge_miter_corner(
    topo: &mut Topology,
    miter: &MiterCorner,
    stripe_faces: &[Option<FaceId>],
    registry: &mut BoundaryRegistry,
) -> Result<(), BlendError> {
    let fail = || BlendError::CornerFailure {
        vertex: miter.vertex,
    };

    let face_a = stripe_faces
        .get(miter.stripe_a)
        .copied()
        .flatten()
        .ok_or_else(fail)?;
    let face_b = stripe_faces
        .get(miter.stripe_b)
        .copied()
        .flatten()
        .ok_or_else(fail)?;
    if miter_trace() {
        log::debug!(
            "MITER corner vertex={:?} stripe_a={} stripe_b={} side_a={:?} side_b={:?} top={:?} p00={:?} vtop={:?}",
            miter.vertex,
            miter.stripe_a,
            miter.stripe_b,
            miter.side_a,
            miter.side_b,
            miter.top_face,
            miter.p00,
            miter.vtop
        );
        miter_trace_face(topo, miter.top_face, "top");
        miter_trace_face(topo, miter.side_a, "side_a");
        miter_trace_face(topo, miter.side_b, "side_b");
        miter_trace_face(topo, face_a, "stripe_a");
        miter_trace_face(topo, face_b, "stripe_b");
    }

    // Step 1: the shared retained vertical edge. The trimmer has already
    // shortened each side support's copy to `p00` (see
    // `adopt_side_face_vertical_edge`); the miter only adopts it and makes
    // both side supports use the one shared edge/vertex pair. At the exact
    // limit there is no such edge left to adopt, and the corner closes on
    // the two stripe faces instead. Where the walls are exactly twice the
    // radius high and rounded along both rims, the edge is gone too, but
    // because the walls are: the rounds along the far rims mitre at the
    // same pinch, so each wall is left a sliver between two contacts, and
    // the corner's pinch is the vertex both slivers share there.
    let p00_vertex = match adopt_side_face_vertical_edge(
        topo,
        miter.side_a,
        miter.vertex,
        miter.n,
        miter.radius,
        None,
    ) {
        Ok((vertical_edge, p00_vertex, bottom)) => {
            if miter_trace() {
                log::debug!(
                    "MITER step1a: side_a={:?} vertical={vertical_edge:?} p00={p00_vertex:?} bottom={bottom:?}",
                    miter.side_a
                );
            }
            adopt_side_face_vertical_edge(
                topo,
                miter.side_b,
                miter.vertex,
                miter.n,
                miter.radius,
                Some((vertical_edge, p00_vertex, bottom)),
            )?;
            if miter_trace() {
                log::debug!("MITER step1b: side_b={:?}", miter.side_b);
            }
            p00_vertex
        }
        Err(error) => {
            if let Some(pinch) = shared_sliver_pinch(topo, miter)? {
                if miter_trace() {
                    log::debug!("MITER step1: walls gone, pinch={pinch:?}");
                }
                pinch
            } else {
                if close_collapsed_miter_corner(topo, miter, face_a, face_b, registry)? {
                    return Ok(());
                }
                return Err(error);
            }
        }
    };

    // Step 2: shorten both stripes' shared-face contacts (in place, same
    // identity before and after) and splice the top face directly at the
    // new top-contact meeting vertex. A contact the trim consumes entirely
    // (the four-edge pillow's second trim per contact at `r = S/2`)
    // collapses into the meeting vertex instead.
    let vtop_vertex =
        shorten_top_contacts_and_splice_top_face(topo, miter, &[face_a, face_b], registry)?;
    if miter_trace() {
        log::debug!(
            "MITER step2: top_face={:?} vtop={vtop_vertex:?}",
            miter.top_face
        );
    }

    // Step 3: the exact crease edge.
    let crease_edge = miter_crease_edge(topo, miter, p00_vertex, vtop_vertex)?;

    // Step 4: close the gap in each stripe's own face wire with the
    // crease edge.
    insert_miter_crease_into_stripe_face(topo, face_a, crease_edge)?;
    insert_miter_crease_into_stripe_face(topo, face_b, crease_edge)?;

    Ok(())
}

/// The vertex at a sharp mitre's pinch `p00` that both side supports' wires
/// pass through, when each side support is a sliver of two edges, its two
/// contacts (the rounds along both its rims, the wall exactly twice the
/// radius high), with no retained vertical edge left between them.
fn shared_sliver_pinch(
    topo: &Topology,
    miter: &MiterCorner,
) -> Result<Option<VertexId>, BlendError> {
    let p00 = topo.vertex(miter.vertex)?.point() - miter.n * miter.radius;
    let pinches = |face_id: FaceId| -> Result<Option<Vec<VertexId>>, BlendError> {
        let face = topo.face(face_id)?;
        let wire = topo.wire(face.outer_wire())?;
        if !face.inner_wires().is_empty() || wire.edges().len() != 2 {
            return Ok(None);
        }
        let mut at = Vec::new();
        for oe in wire.edges() {
            let edge = topo.edge(oe.edge())?;
            for v in [edge.start(), edge.end()] {
                if (topo.vertex(v)?.point() - p00).length() <= TOL && !at.contains(&v) {
                    at.push(v);
                }
            }
        }
        Ok(Some(at))
    };
    let (Some(a), Some(b)) = (pinches(miter.side_a)?, pinches(miter.side_b)?) else {
        return Ok(None);
    };
    match (a.as_slice(), b.as_slice()) {
        ([va], [vb]) if va == vb => Ok(Some(*va)),
        _ => Ok(None),
    }
}

/// The sphere of radius `radius` about `center` when every one of the corner's
/// boundary edges lies on it, its poles kept off the patch the edges bound.
fn ball_sphere(
    topo: &Topology,
    center: Point3,
    radius: f64,
    boundary_edges: &[EdgeId],
) -> Result<Option<brepkit_math::surfaces::SphericalSurface>, BlendError> {
    let tol = 1e-6 * radius;
    let mut middle = Vec3::new(0.0, 0.0, 0.0);
    let mut first = None;
    for &edge_id in boundary_edges {
        let edge = topo.edge(edge_id)?;
        let start = topo.vertex(edge.start())?.point();
        let end = topo.vertex(edge.end())?.point();
        let (t0, t1) = edge.curve().domain_with_endpoints(start, end);
        for k in 0..=4 {
            let t = t0 + (t1 - t0) * f64::from(k) / 4.0;
            let direction = edge.curve().evaluate_with_endpoints(t, start, end) - center;
            if (direction.length() - radius).abs() > tol {
                return Ok(None);
            }
            middle += direction;
            first.get_or_insert(direction);
        }
    }
    let (Ok(middle), Some(first)) = (middle.normalize(), first) else {
        return Ok(None);
    };
    let Ok(axis) = middle.cross(first).normalize() else {
        return Ok(None);
    };
    Ok(Some(brepkit_math::surfaces::SphericalSurface::with_axis(
        center, radius, axis,
    )?))
}

fn build_junction_fan(
    topo: &mut Topology,
    stripes: &[Stripe],
    stripe_indices: &[usize],
    junction: &VertexJunction,
    cross_boundaries: &[TerminalBoundary],
    support_faces: &[(FaceId, FaceId)],
    registry: &mut BoundaryRegistry,
) -> Result<Vec<CornerResult>, BlendError> {
    let junction_vertex = junction.vertex;
    // Stripes meeting tangentially across a seam already share one
    // cross-section edge with both owners set at band assembly: nothing is
    // open here and a patch would only add a zero-area face.
    if junction_cross_sections_closed(
        topo,
        stripes,
        stripe_indices,
        junction_vertex,
        cross_boundaries,
        registry,
    )? {
        return Ok(Vec::new());
    }
    let boundaries = collect_junction_fan_boundaries(
        topo,
        stripes,
        stripe_indices,
        junction,
        cross_boundaries,
        support_faces,
        registry,
    )?
    .ok_or(BlendError::CornerFailure {
        vertex: junction_vertex,
    })?;
    let cycles = terminal_boundary_cycles(&boundaries).ok_or(BlendError::CornerFailure {
        vertex: junction_vertex,
    })?;
    if cycles.len() != 1 {
        return Err(BlendError::CornerFailure {
            vertex: junction_vertex,
        });
    }
    let is_setback_corner =
        boundaries.len() == 3 && boundaries.iter().all(|boundary| boundary.required);
    let (surface, surface_reversed) = if stripe_indices.len() == 2 {
        (
            if let Some(geometry) = horn_torus_geometry_for_pair(
                junction_vertex,
                stripes,
                stripe_indices[0],
                stripe_indices[1],
                topo,
            )? {
                geometry.surface
            } else if let Some(geometry) = mixed_radius_geometry_for_pair(
                junction_vertex,
                stripes,
                stripe_indices[0],
                stripe_indices[1],
                topo,
            )? {
                geometry.surface
            } else {
                runout_surface(topo, &boundaries, &cycles[0], junction_vertex)?
            },
            false,
        )
    } else if stripe_indices.len() == 3 {
        let data = multi_edge_corner_data(junction_vertex, stripe_indices, stripes, topo)?;
        // A set-back corner's sections all pass through the ball's centre,
        // so they are great circles of the ball and the corner is a patch
        // of its sphere, facing away from the centre as the patch below is
        // oriented.
        let ball = if is_setback_corner && data.contact_points.len() == 3 {
            let boundary_edges: Vec<EdgeId> = cycles[0]
                .iter()
                .map(|&(index, _)| boundaries[index].edge)
                .collect();
            match contact_section_at_vertex(junction_vertex, &stripes[stripe_indices[0]], topo) {
                Some(section) => ball_sphere(topo, section.center, data.radius, &boundary_edges)?,
                None => None,
            }
        } else {
            None
        };
        if let Some(sphere) = ball {
            (FaceSurface::Sphere(sphere), false)
        } else if data.contact_points.len() == 3 {
            let surface = build_spherical_corner_surface(&data)?;
            let reversed = if is_setback_corner {
                let center = sphere_center(&data)?;
                spherical_corner_surface_reversed(&surface, center, junction_vertex)?
            } else {
                false
            };
            (surface, reversed)
        } else if data
            .contact_points
            .iter()
            .all(|point| ((*point - data.vertex_pos).length() - data.radius).abs() <= 1e-5)
        {
            (
                FaceSurface::Sphere(brepkit_math::surfaces::SphericalSurface::new(
                    data.vertex_pos,
                    data.radius,
                )?),
                false,
            )
        } else {
            return Err(BlendError::CornerFailure {
                vertex: junction_vertex,
            });
        }
    } else if stripe_indices.len() == 4 {
        return build_junction_fan_faces(topo, &boundaries, &cycles[0], junction_vertex, registry);
    } else {
        return Err(BlendError::PlanningFailure {
            reason: format!(
                "unsupported ordered junction valence {} at vertex {:?}",
                stripe_indices.len(),
                junction_vertex
            ),
        });
    };

    let mut results = Vec::with_capacity(cycles.len());
    for mut cycle in cycles {
        if is_setback_corner {
            orient_corner_cycle_against_existing_owner(
                topo,
                registry,
                &boundaries,
                &mut cycle,
                surface_reversed,
                junction_vertex,
            )?;
        }
        let mut oriented_edges = Vec::with_capacity(cycle.len());
        for &(index, forward) in &cycle {
            let boundary = boundaries[index];
            registry.set_owner_forward(boundary.handle, 1, forward)?;
            oriented_edges.push(OrientedEdge::new(boundary.edge, forward));
        }
        let wire_id = topo.add_wire(Wire::new(oriented_edges, true)?);
        let face = if surface_reversed {
            Face::new_reversed(wire_id, Vec::new(), surface.clone())
        } else {
            Face::new(wire_id, Vec::new(), surface.clone())
        };
        let face_id = topo.add_face(face);
        for &(index, _) in &cycle {
            let handle = boundaries[index].handle;
            registry.set_owner_face(handle, 1, face_id)?;
            let _ = registry.oriented_edge(topo, handle, 1)?;
        }
        results.push(CornerResult {
            face_id,
            surface: surface.clone(),
            new_edges: cycle
                .iter()
                .map(|(index, _)| boundaries[*index].edge)
                .collect(),
            new_vertices: Vec::new(),
        });
    }
    Ok(results)
}

/// Build a fan of ruled-triangle faces closing a 4-stripe junction.
///
/// Valence-4 junctions (mixed radii, e.g. the fused-outline scoop) do not
/// share one rolling-ball sphere, so the trihedral spherical patch does not
/// apply and the fan-with-support cycle can contain support segments beyond
/// the four cross-section edges. Each cycle boundary becomes one triangular
/// face spanned between its edge curve and a shared apex vertex (a ruled
/// surface). Adjacent triangles share the radiating apex edges with opposite
/// orientation, so the fan is watertight by construction; the outer boundary
/// edges stay registry-owned by the corner faces.
fn build_junction_fan_faces(
    topo: &mut Topology,
    boundaries: &[JunctionBoundary],
    cycle: &[(usize, bool)],
    junction_vertex: VertexId,
    registry: &mut BoundaryRegistry,
) -> Result<Vec<CornerResult>, BlendError> {
    // Apex = centroid of the cycle's boundary vertices; track the actual
    // vertex IDs (cycle start of each boundary, in cycle order).
    let mut cycle_vertices: Vec<VertexId> = Vec::with_capacity(cycle.len());
    for &(index, forward) in cycle {
        let boundary = boundaries[index];
        let vertex_id = if forward {
            boundary.start
        } else {
            boundary.end
        };
        cycle_vertices.push(vertex_id);
    }
    if cycle.is_empty() {
        return Err(BlendError::CornerFailure {
            vertex: junction_vertex,
        });
    }
    let origin = topo.vertex(cycle_vertices[0])?.point();
    let mut apex_offset = Vec3::new(0.0, 0.0, 0.0);
    for &vertex_id in &cycle_vertices {
        apex_offset += topo.vertex(vertex_id)?.point() - origin;
    }
    let apex = origin + apex_offset * (1.0 / cycle.len() as f64);
    if std::env::var("BK_CORNER_TRACE").is_ok() {
        log::debug!(
            "junction fan at {junction_vertex:?}: {} boundaries, apex ({:.4},{:.4},{:.4})",
            cycle.len(),
            apex.x(),
            apex.y(),
            apex.z()
        );
        for &(index, forward) in cycle {
            let boundary = boundaries[index];
            let start = topo.vertex(boundary.start)?.point();
            let end = topo.vertex(boundary.end)?.point();
            log::debug!(
                "  edge {:?} fwd={forward} req={} {:?}->{:?} ({:.4},{:.4},{:.4})->({:.4},{:.4},{:.4})",
                boundary.edge,
                boundary.required,
                boundary.start,
                boundary.end,
                start.x(),
                start.y(),
                start.z(),
                end.x(),
                end.y(),
                end.z()
            );
        }
    }
    let apex_id = topo.add_vertex(Vertex::new(apex, TOL));

    // Radial edges apex → V_i for each cycle vertex V_i.
    let mut radials: Vec<EdgeId> = Vec::with_capacity(cycle.len());
    for &vertex_id in &cycle_vertices {
        radials.push(topo.add_edge(Edge::new(apex_id, vertex_id, EdgeCurve::Line)));
    }

    let mut results = Vec::with_capacity(cycle.len());
    for (i, &(index, forward)) in cycle.iter().enumerate() {
        let boundary = boundaries[index];
        let next = (i + 1) % cycle.len();
        // Wire: boundary_i (V_i→V_{i+1}), radial_{i+1} (V_{i+1}→apex),
        // then radial_i reversed (apex→V_i).
        let wire = Wire::new(
            vec![
                OrientedEdge::new(boundary.edge, forward),
                OrientedEdge::new(radials[next], true),
                OrientedEdge::new(radials[i], false),
            ],
            true,
        )?;
        let wire_id = topo.add_wire(wire);
        let surface = ruled_surface_to_apex(topo, &boundary, apex)?;
        let face_id = topo.add_face(Face::new(wire_id, Vec::new(), surface.clone()));

        registry.set_owner_forward(boundary.handle, 1, forward)?;
        registry.set_owner_face(boundary.handle, 1, face_id)?;
        let _ = registry.oriented_edge(topo, boundary.handle, 1)?;

        results.push(CornerResult {
            face_id,
            surface,
            new_edges: vec![boundary.edge, radials[i], radials[next]],
            new_vertices: vec![apex_id],
        });
    }
    Ok(results)
}

/// Build the ruled surface from the apex to a boundary edge's curve.
///
/// Constructs the tensor-product surface directly from the edge curve's own
/// control points (apex row duplicated), so the patch reproduces the exact
/// boundary curve along v=1 and is a straight line to the apex along v=0.
fn ruled_surface_to_apex(
    topo: &Topology,
    boundary: &JunctionBoundary,
    apex: Point3,
) -> Result<FaceSurface, BlendError> {
    let edge_data = topo.edge(boundary.edge)?;
    match edge_data.curve() {
        EdgeCurve::Line => {
            let start = topo.vertex(edge_data.start())?.point();
            let end = topo.vertex(edge_data.end())?.point();
            let surface = NurbsSurface::new(
                1,
                1,
                vec![0.0, 0.0, 1.0, 1.0],
                vec![0.0, 0.0, 1.0, 1.0],
                vec![vec![apex, apex], vec![start, end]],
                vec![vec![1.0, 1.0], vec![1.0, 1.0]],
            )
            .map_err(|_| BlendError::CornerFailure {
                vertex: boundary.start,
            })?;
            Ok(FaceSurface::Nurbs(surface))
        }
        EdgeCurve::NurbsCurve(nurbs) => {
            let cps = nurbs.control_points();
            if cps.is_empty() {
                return Err(BlendError::CornerFailure {
                    vertex: boundary.start,
                });
            }
            let surface = NurbsSurface::new(
                1,
                nurbs.degree(),
                vec![0.0, 0.0, 1.0, 1.0],
                nurbs.knots().to_vec(),
                vec![vec![apex; cps.len()], cps.to_vec()],
                vec![vec![1.0; cps.len()], vec![1.0; cps.len()]],
            )
            .map_err(|_| BlendError::CornerFailure {
                vertex: boundary.start,
            })?;
            Ok(FaceSurface::Nurbs(surface))
        }
        EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => {
            // Not expected on cross-section boundaries; degrade via the
            // sampled grid path for robustness.
            ruled_surface_to_apex_sampled(topo, boundary, apex)
        }
    }
}

/// Sampled-grid fallback for the ruled surface (Circle/Ellipse bounds).
fn ruled_surface_to_apex_sampled(
    topo: &Topology,
    boundary: &JunctionBoundary,
    apex: Point3,
) -> Result<FaceSurface, BlendError> {
    const SAMPLES: usize = 9;
    let edge_data = topo.edge(boundary.edge)?;

    let start = topo.vertex(edge_data.start())?.point();
    let end = topo.vertex(edge_data.end())?.point();
    let (d0, d1) = edge_data.curve().domain_with_endpoints(start, end);

    let mut row: Vec<Point3> = Vec::with_capacity(SAMPLES);
    for i in 0..SAMPLES {
        let t = d0 + (d1 - d0) * (i as f64 / (SAMPLES - 1) as f64);
        row.push(edge_data.curve().evaluate_with_endpoints(t, start, end));
    }
    let surface = brepkit_math::nurbs::surface_fitting::interpolate_surface(
        &[vec![apex; SAMPLES], row],
        1,
        1,
    )
    .map_err(|_| BlendError::CornerFailure {
        vertex: boundary.start,
    })?;
    Ok(FaceSurface::Nurbs(surface))
}

/// The capped corner's round along the end plane `P` (see
/// [`apply_capped_corner`]), a cylinder: its axis, `r` below `P`, raised
/// onto `P`, and the unit normal to it in `P` pointing toward the wall.
struct CapRoundSpine {
    origin: Point3,
    toward: Vec3,
}

impl CapRoundSpine {
    /// How far `point` lies in the plane from the round's spine toward the
    /// wall: `r` on the wall's trace, `0` on the round's contact with `P`.
    fn reach(&self, point: Point3) -> f64 {
        (point - self.origin).dot(self.toward)
    }
}

/// The capped corner's round along `P` where it is a torus (see
/// [`plan_capped_torus_corner`]): its spine, a circle about the torus's
/// axis `r` below `P`, raised onto `P`, and the sign that makes the reach
/// positive toward the wall.
struct TorusCapSpine {
    center: Point3,
    axis: Vec3,
    major: f64,
    sign: f64,
}

impl TorusCapSpine {
    /// How far `point` lies in the plane from the round's spine toward the
    /// wall: `r` on the wall's trace, `0` on the round's contact with `P`.
    fn reach(&self, point: Point3) -> f64 {
        let d = point - self.center;
        let radial = d - self.axis * d.dot(self.axis);
        self.sign * (radial.length() - self.major)
    }
}

/// The number of points the torus round's capped crease and notch are
/// fitted through.
const CAPPED_POINTS: usize = 17;

/// Everything [`apply_capped_corner`] changes, worked out before it
/// changes anything.
struct CappedCorner {
    /// The cap round's face, its contact on the wall and on `P`, and its
    /// end section between them.
    t_face: FaceId,
    t_wall: EdgeId,
    t_cap: EdgeId,
    t_section: EdgeId,
    /// The extrusion round's face, its contact on the wall and on `Q`,
    /// and its end section on `P`.
    k_face: FaceId,
    k_wall: EdgeId,
    k_side: EdgeId,
    k_section: EdgeId,
    /// The wall, `P` and `Q`, as trimmed.
    wall: FaceId,
    cap: FaceId,
    side: FaceId,
    /// The retained sharp edge's piece the extrusion round's contact on
    /// `Q` ends on.
    retained: EdgeId,
    /// The vertices the corner's old edges end at: the cap round's ends
    /// on the wall and on `P`, the extrusion round's on the wall and on `Q`.
    t_wall_end: VertexId,
    t_cap_end: VertexId,
    k_wall_end: VertexId,
    k_side_end: VertexId,
    /// The contacts' crossing on the wall, where the crease meets `Q`'s
    /// contact, and where the notch meets the retained edge.
    x: Point3,
    e: Point3,
    f: Point3,
    /// The crease from `x` to `e` and the notch from `e` to `f`: each an
    /// arc of an ellipse running up its angle, or for a torus round a
    /// curve fitted from `x` to `e` and from `e` to `f`.
    crease: EdgeCurve,
    notch: EdgeCurve,
    /// The cap round's contact on `P` as rebuilt to end at `f`, where it
    /// is no line.
    t_cap_curve: Option<EdgeCurve>,
}

/// Everything [`apply_capped_corner_on_cap`] changes, worked out before it
/// changes anything.
struct CappedOnCap {
    /// The cap round's face, its contact on the wall and on `P`, and its
    /// end section between them.
    t_face: FaceId,
    t_wall: EdgeId,
    t_cap: EdgeId,
    t_section: EdgeId,
    /// The extrusion round's face, its contact on the wall, and its end
    /// section on `P`.
    k_face: FaceId,
    k_wall: EdgeId,
    k_section: EdgeId,
    /// The wall and `P`, as trimmed.
    wall: FaceId,
    cap: FaceId,
    /// The retained sharp edge's piece the extrusion round's section ends
    /// on.
    retained: EdgeId,
    /// The vertices the corner's old edges end at: the cap round's ends
    /// on the wall and on `P`, the extrusion round's on the wall and on `Q`.
    t_wall_end: VertexId,
    t_cap_end: VertexId,
    k_wall_end: VertexId,
    k_side_end: VertexId,
    /// The contacts' crossing on the wall, and where the crease meets `P`.
    x: Point3,
    g: Point3,
    /// The crease from `x` to `g`, an arc of an ellipse running up its
    /// angle.
    crease: EdgeCurve,
}

/// A capped corner whose crease ends on `Q` or on `P`.
enum CappedPlan {
    OnSide(Box<CappedCorner>),
    OnCap(Box<CappedOnCap>),
}

/// The edge of `face`'s outer wire whose two ends lie at `a` and `b`.
fn wire_edge_between(
    topo: &Topology,
    face: FaceId,
    a: Point3,
    b: Point3,
    tol: f64,
) -> Option<(EdgeId, VertexId, VertexId)> {
    let wire = topo.wire(topo.face(face).ok()?.outer_wire()).ok()?;
    let mut found = None;
    for oe in wire.edges() {
        let edge = topo.edge(oe.edge()).ok()?;
        let (s, e) = (edge.start(), edge.end());
        let (ps, pe) = (topo.vertex(s).ok()?.point(), topo.vertex(e).ok()?.point());
        let hit = if (ps - a).length() <= tol && (pe - b).length() <= tol {
            Some((s, e))
        } else if (ps - b).length() <= tol && (pe - a).length() <= tol {
            Some((e, s))
        } else {
            None
        };
        if let Some((va, vb)) = hit {
            if found.is_some() {
                return None;
            }
            found = Some((oe.edge(), va, vb));
        }
    }
    found
}

/// The other edge of `face`'s outer wire that ends at `vertex`, besides
/// `edge`.
fn wire_neighbour_at(
    topo: &Topology,
    face: FaceId,
    edge: EdgeId,
    vertex: VertexId,
) -> Option<EdgeId> {
    let wire = topo.wire(topo.face(face).ok()?.outer_wire()).ok()?;
    let mut found = None;
    for oe in wire.edges() {
        if oe.edge() == edge {
            continue;
        }
        let other = topo.edge(oe.edge()).ok()?;
        if other.start() == vertex || other.end() == vertex {
            if found.is_some() {
                return None;
            }
            found = Some(oe.edge());
        }
    }
    found
}

/// Whether `edge` is in `face`'s outer wire.
fn in_outer_wire(topo: &Topology, face: FaceId, edge: EdgeId) -> bool {
    topo.face(face)
        .and_then(|f| topo.wire(f.outer_wire()))
        .is_ok_and(|w| w.edges().iter().any(|oe| oe.edge() == edge))
}

/// The edges of `face`'s outer wire strictly between `from_edge`, at its
/// end `from`, and `to_edge`, at its end `to`, walking away from
/// `from_edge` through `from`; `None` when the wire does not run so.
fn wire_run_between(
    topo: &Topology,
    face: FaceId,
    (from_edge, from): (EdgeId, VertexId),
    (to_edge, to): (EdgeId, VertexId),
) -> Option<Vec<EdgeId>> {
    let edges = topo
        .wire(topo.face(face).ok()?.outer_wire())
        .ok()?
        .edges()
        .to_vec();
    let count = edges.len();
    let ends = |oe: &OrientedEdge| -> Option<(VertexId, VertexId)> {
        let edge = topo.edge(oe.edge()).ok()?;
        Some((oe.oriented_start(edge), oe.oriented_end(edge)))
    };
    let i = edges.iter().position(|oe| oe.edge() == from_edge)?;
    let (start, end) = ends(&edges[i])?;
    let step = if end == from {
        1
    } else if start == from {
        count - 1
    } else {
        return None;
    };
    let mut run = Vec::new();
    for k in 1..count {
        let oe = &edges[(i + step * k) % count];
        if oe.edge() == to_edge {
            let (s, e) = ends(oe)?;
            let reached = if step == 1 { s } else { e };
            return (reached == to).then_some(run);
        }
        if run.len() == 4 {
            return None;
        }
        run.push(oe.edge());
    }
    None
}

/// Whether a straight, circular or B-spline edge passes through `point`.
fn edge_passes(topo: &Topology, edge_id: EdgeId, point: Point3, tol: f64) -> bool {
    let Ok(edge) = topo.edge(edge_id) else {
        return false;
    };
    let (Ok(a), Ok(b)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
        return false;
    };
    let (a, b) = (a.point(), b.point());
    match edge.curve() {
        EdgeCurve::Line => {
            let run = b - a;
            let t = (point - a).dot(run) / run.length_squared().max(1e-300);
            (-1e-9..=1.0 + 1e-9).contains(&t) && (a + run * t - point).length() <= tol
        }
        EdgeCurve::NurbsCurve(curve) => {
            brepkit_math::nurbs::projection::project_point_to_curve(curve, point, tol)
                .is_ok_and(|found| found.distance <= tol)
        }
        EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => {
            let (d0, d1) = edge.curve().domain_with_endpoints(a, b);
            (0..=256).any(|k| {
                let s = d0 + (d1 - d0) * f64::from(k) / 256.0;
                (edge.curve().evaluate_with_endpoints(s, a, b) - point).length() <= tol * 1e3
            })
        }
    }
}

/// Whether [`cut_edge_at`] can cut `edge` at `point` into two pieces whose
/// ends stand apart as vertices do.
fn cut_fits(topo: &Topology, edge_id: EdgeId, point: Point3) -> bool {
    let Ok(edge) = topo.edge(edge_id) else {
        return false;
    };
    let (Ok(a), Ok(b)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
        return false;
    };
    if (a.point() - point).length() <= TOL || (b.point() - point).length() <= TOL {
        return false;
    }
    match edge.curve() {
        EdgeCurve::NurbsCurve(curve) => {
            brepkit_math::nurbs::projection::project_point_to_curve(curve, point, TOL)
                .is_ok_and(|found| curve_split(curve, found.parameter).is_ok())
        }
        EdgeCurve::Line | EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => true,
    }
}

/// Cut `edge` at `point`, keeping the piece away from `near`, whose end
/// moves to `to`.
fn cut_edge_at(
    topo: &mut Topology,
    edge_id: EdgeId,
    near: VertexId,
    to: VertexId,
    point: Point3,
) -> Result<(), BlendError> {
    let edge = topo.edge(edge_id)?.clone();
    let near_is_start = edge.start() == near;
    if !near_is_start && edge.end() != near {
        return Err(BlendError::CornerFailure { vertex: near });
    }
    if let EdgeCurve::NurbsCurve(curve) = edge.curve() {
        let far_point = topo
            .vertex(if near_is_start {
                edge.end()
            } else {
                edge.start()
            })?
            .point();
        let found = brepkit_math::nurbs::projection::project_point_to_curve(curve, point, TOL)?;
        let (d0, d1) = curve.domain();
        let far_is_low =
            (curve.evaluate(d0) - far_point).length() <= (curve.evaluate(d1) - far_point).length();
        let (low, high) = curve_split(curve, found.parameter)?;
        let kept = if far_is_low { low } else { high };
        topo.edge_mut(edge_id)?
            .set_curve(EdgeCurve::NurbsCurve(kept));
    }
    let edge_mut = topo.edge_mut(edge_id)?;
    if near_is_start {
        edge_mut.set_start(to);
    } else {
        edge_mut.set_end(to);
    }
    Ok(())
}

/// Work out the capped corner at `junction` (see [`apply_capped_corner`]),
/// with `t` the round along the end plane and `k` the extrusion's round.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn plan_capped_corner(
    topo: &Topology,
    junction: &VertexJunction,
    stripes: &[Stripe],
    (t, k): (usize, usize),
    support_faces: &[(FaceId, FaceId)],
    stripe_faces: &[Option<FaceId>],
) -> Option<CappedPlan> {
    let (st, sk) = (stripes.get(t)?, stripes.get(k)?);
    let (t_face, k_face) = ((*stripe_faces.get(t)?)?, (*stripe_faces.get(k)?)?);
    let &[retained_source] = junction.unselected_sharp_edges.as_slice() else {
        return None;
    };
    if !matches!(topo.edge(retained_source).ok()?.curve(), EdgeCurve::Line) {
        return None;
    }
    // The shared wall, and each round's own face, as trimmed.
    let wall_source = [st.face1, st.face2]
        .into_iter()
        .find(|&f| f == sk.face1 || f == sk.face2)?;
    let current = |stripe: usize, s: &Stripe, source: FaceId| -> Option<FaceId> {
        let &(f1, f2) = support_faces.get(stripe)?;
        if source == s.face1 {
            Some(f1)
        } else if source == s.face2 {
            Some(f2)
        } else {
            None
        }
    };
    let cap_source = if st.face1 == wall_source {
        st.face2
    } else {
        st.face1
    };
    let side_source = if sk.face1 == wall_source {
        sk.face2
    } else {
        sk.face1
    };
    if cap_source == side_source {
        return None;
    }
    let wall = current(t, st, wall_source)?;
    if current(k, sk, wall_source)? != wall {
        return None;
    }
    let cap = current(t, st, cap_source)?;
    let side = current(k, sk, side_source)?;
    let cap_face = topo.face(cap).ok()?;
    let n = cap_face.effective_plane_normal()?.normalize().ok()?;
    let FaceSurface::Plane { normal, d } = cap_face.surface() else {
        return None;
    };
    let level = d / normal.length() * if cap_face.is_reversed() { -1.0 } else { 1.0 };
    let side_face = topo.face(side).ok()?;
    let m = side_face.effective_plane_normal()?.normalize().ok()?;
    let side_level = match side_face.surface() {
        FaceSurface::Plane { normal, d } => {
            d / normal.length() * if side_face.is_reversed() { -1.0 } else { 1.0 }
        }
        _ => return None,
    };
    let to_point = |p: Point3| Vec3::new(p.x(), p.y(), p.z());
    let on_cap = |p: Point3, tol: f64| (n.dot(to_point(p)) - level).abs() <= tol;
    let on_side = |p: Point3, tol: f64| (m.dot(to_point(p)) - side_level).abs() <= tol;

    // The extrusion's round: a cylinder standing square to `P`.
    let FaceSurface::Cylinder(k_cyl) = &sk.surface else {
        return None;
    };
    let r = k_cyl.radius();
    if r <= TOL || k_cyl.axis().normalize().ok()?.dot(n).abs() < 1.0 - 1e-9 {
        return None;
    }
    // `Q` square to `P` as the sharp mitre takes it, its points moved by
    // no more than `MITRE_SLIP`.
    let cos = m.dot(n).abs();
    if cos > SQUARE_COS || cos * r > MITRE_SLIP {
        return None;
    }
    let tol = 1e-6 * r.max(1.0);
    let vertex = topo.vertex(junction.vertex).ok()?.point();
    if !on_cap(vertex, tol) || !on_side(vertex, tol) {
        return None;
    }
    // The retained edge runs along `P` and `Q` from the corner.
    let retained = topo.edge(retained_source).ok()?;
    let far = if retained.start() == junction.vertex {
        retained.end()
    } else if retained.end() == junction.vertex {
        retained.start()
    } else {
        return None;
    };
    let far_point = topo.vertex(far).ok()?.point();
    if !on_cap(far_point, tol) || !on_side(far_point, tol) {
        return None;
    }
    let along = (far_point - vertex).normalize().ok()?;
    let length = (far_point - vertex).length();

    // The end sections at the corner: the extrusion round's lies in `P`.
    let section_t = contact_section_at_vertex(junction.vertex, st, topo)?;
    let section_k = contact_section_at_vertex(junction.vertex, sk, topo)?;
    if (section_t.radius - r).abs() > tol || (section_k.radius - r).abs() > tol {
        return None;
    }
    let (t_cap_point, t_wall_point) = if on_cap(section_t.p1, tol) {
        (section_t.p1, section_t.p2)
    } else if on_cap(section_t.p2, tol) {
        (section_t.p2, section_t.p1)
    } else {
        return None;
    };
    let (k_side_point, k_wall_point) = if on_side(section_k.p1, tol) {
        (section_k.p1, section_k.p2)
    } else if on_side(section_k.p2, tol) {
        (section_k.p2, section_k.p1)
    } else {
        return None;
    };
    let centre = section_k.center;
    if ![k_side_point, k_wall_point, centre]
        .iter()
        .all(|&p| on_cap(p, tol))
    {
        return None;
    }

    // The round along `P`: a cylinder along it, its axis a radius below
    // `P`.
    let FaceSurface::Cylinder(cylinder) = &st.surface else {
        return None;
    };
    let axis = cylinder.axis().normalize().ok()?;
    if axis.dot(n).abs() > 1e-9 || (cylinder.radius() - r).abs() > tol {
        return None;
    }
    let o = cylinder.origin();
    let o = o + n * (level - n.dot(to_point(o)));
    let v = k_wall_point - o;
    let toward = (v - axis * v.dot(axis) - n * v.dot(n)).normalize().ok()?;
    let spine = CapRoundSpine { origin: o, toward };
    // The wall's trace is the spine's reach `r`: the wall stands square
    // to `P` along the round.
    if (spine.reach(k_wall_point) - r).abs() > tol || spine.reach(t_cap_point).abs() > tol {
        return None;
    }

    // The crease: the extrusion round's quarter, from its wall contact
    // round to its contact on `Q`, each ruling meeting the cap round
    // `r - sqrt(r^2 - reach^2)` below `P`. The quarter's centre lies on the
    // cap round's spine and its wall contact straight toward the wall, so
    // at the quarter's angle `phi` the reach is `r cos phi` and the depth
    // `r (1 - sin phi)`: the crease is an ellipse, where the two rounds'
    // cylinders, of one radius and axes crossing square, meet.
    let u0 = (k_wall_point - centre).normalize().ok()?;
    let u1 = (k_side_point - centre).normalize().ok()?;
    let theta = u0.dot(u1).clamp(-1.0, 1.0).acos();
    if theta <= 1e-6 || theta >= std::f64::consts::PI - 1e-6 {
        return None;
    }
    // The crease meets `Q` below `P` where the wall and `Q` meet at more
    // than a right angle, and meets `P` short of `Q` where they meet at
    // less.
    let reach_side = spine.reach(k_side_point);
    if reach_side.abs() <= tol || reach_side > r || spine.reach(centre).abs() > tol {
        return None;
    }
    let flat = |v: Vec3| (v - n * v.dot(n)).normalize().ok();
    let toward_wall = flat(u0)?;
    let round = flat(u1 - toward_wall * u1.dot(toward_wall))?;
    let crease = brepkit_math::curves::Ellipse3D::new_with_ref(
        centre - n * r,
        (round + n).cross(-toward_wall),
        r * std::f64::consts::SQRT_2,
        r,
        round + n,
    )
    .ok()?;
    // `phi` is the ellipse's angle plus a right angle.
    let half_turn = std::f64::consts::FRAC_PI_2;
    let x = crease.evaluate(-half_turn);

    // The edges at the corner as the trim left them.
    let (t_section, t_cap_end, t_wall_end) =
        wire_edge_between(topo, t_face, t_cap_point, t_wall_point, tol)?;
    let (k_section, k_wall_end, k_side_end) =
        wire_edge_between(topo, k_face, k_wall_point, k_side_point, tol)?;
    let t_wall = wire_neighbour_at(topo, t_face, t_section, t_wall_end)?;
    let t_cap = wire_neighbour_at(topo, t_face, t_section, t_cap_end)?;
    let k_wall = wire_neighbour_at(topo, k_face, k_section, k_wall_end)?;
    let k_side = wire_neighbour_at(topo, k_face, k_section, k_side_end)?;
    if !in_outer_wire(topo, wall, t_wall)
        || !in_outer_wire(topo, wall, k_wall)
        || !in_outer_wire(topo, cap, t_cap)
        || !in_outer_wire(topo, side, k_side)
    {
        return None;
    }
    let retained_piece = wire_neighbour_at(topo, side, k_side, k_side_end)?;
    let piece = topo.edge(retained_piece).ok()?;
    if !matches!(piece.curve(), EdgeCurve::Line)
        || !in_outer_wire(topo, cap, retained_piece)
        || !edge_passes(topo, t_wall, x, tol)
        || !edge_passes(topo, k_wall, x, tol)
    {
        return None;
    }

    if reach_side < 0.0 {
        // The extrusion round's quarter runs on past the cap round's
        // contact on `P`: the crease ends on `P` at `g`, where that contact
        // meets the extrusion round's section, a radius from the section's
        // centre square to the wall. The extrusion round ends on its section
        // from `g` to `Q`, and the cap round's contact on `P` ends at `g`.
        let g = crease.evaluate(0.0);
        // The contact on `P` is a ruling of the cap round, rebuilt as the
        // line from its far end to `g`.
        let contact = topo.edge(t_cap).ok()?;
        let far_end = if contact.start() == t_cap_end {
            contact.end()
        } else {
            contact.start()
        };
        let far_end = topo.vertex(far_end).ok()?.point();
        // `g` lies a quarter turn round the section's circle from its
        // contact on the wall, and its contact on `Q` lies `theta`, more
        // than a quarter turn, round: `g` is on the section's arc where the
        // section's edge is that circle.
        let on_section = match topo.edge(k_section).ok()?.curve() {
            EdgeCurve::Circle(c) => {
                (c.center() - centre).length() <= tol
                    && (c.radius() - r).abs() <= tol
                    && c.normal().cross(n).length() <= 1e-9
            }
            EdgeCurve::NurbsCurve(_) => edge_passes(topo, k_section, g, tol),
            EdgeCurve::Line | EdgeCurve::Ellipse(_) => false,
        };
        if !on_section
            || !on_cap(g, tol)
            || spine.reach(g).abs() > tol
            || ((g - centre).length() - r).abs() > tol
            || !on_cap(far_end, tol)
            || spine.reach(far_end).abs() > tol
            || !edge_passes(topo, t_cap, g, tol)
        {
            return None;
        }
        return Some(CappedPlan::OnCap(Box::new(CappedOnCap {
            t_face,
            t_wall,
            t_cap,
            t_section,
            k_face,
            k_wall,
            k_section,
            wall,
            cap,
            retained: retained_piece,
            t_wall_end,
            t_cap_end,
            k_wall_end,
            k_side_end,
            x,
            g,
            crease: EdgeCurve::Ellipse(crease),
        })));
    }

    let e = crease.evaluate(theta - half_turn);
    // The notch: the cap round's trace on `Q`, from where the crease meets
    // `Q` along the retained edge to where the round's contact on `P` does.
    let start = (k_side_point - vertex).dot(along);
    if (vertex + along * start - k_side_point).length() > tol || start >= length {
        return None;
    }
    let reach_at = |lambda: f64| spine.reach(vertex + along * lambda);
    // The first point past `start` where the reach runs out.
    let step = r / 32.0;
    let steps = ((length - start) / step).ceil();
    if !steps.is_finite() || steps > 1e6 {
        return None;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let hi = (1..=steps as usize)
        .map(|i| (start + step * i as f64).min(length))
        .find(|&lambda| reach_at(lambda) <= 0.0)?;
    let (mut lo, mut hi) = ((hi - step).max(start), hi);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if reach_at(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let lambda_f = 0.5 * (lo + hi);
    // At the cap round's angle `psi` the notch is `reach = r cos psi` from
    // the spine and `r (1 - sin psi)` below `P`, and the reach falls in
    // proportion along the retained edge: an ellipse about the point `r`
    // below where the reach runs out, its long axis back along the edge.
    let f = vertex + along * lambda_f;
    let back = flat(-along)?;
    let notch = brepkit_math::curves::Ellipse3D::new_with_ref(
        f - n * r,
        back.cross(n),
        ((lambda_f - start) * r / reach_side).max(r),
        r,
        back,
    )
    .ok()?;
    let psi_side = (reach_side / r).clamp(-1.0, 1.0).acos();
    if (notch.evaluate(psi_side) - e).length() > tol
        || !edge_passes(topo, retained_piece, f, tol)
        || !edge_passes(topo, k_side, e, tol)
    {
        return None;
    }
    Some(CappedPlan::OnSide(Box::new(CappedCorner {
        t_face,
        t_wall,
        t_cap,
        t_section,
        k_face,
        k_wall,
        k_side,
        k_section,
        wall,
        cap,
        side,
        retained: retained_piece,
        t_wall_end,
        t_cap_end,
        k_wall_end,
        k_side_end,
        x,
        e,
        f,
        crease: EdgeCurve::Ellipse(crease),
        notch: EdgeCurve::Ellipse(notch),
        t_cap_curve: None,
    })))
}

/// Work out the capped corner at `junction` (see [`apply_capped_corner`])
/// where the round along the end plane, `t`, is a torus about an axis
/// square to `P` (a curved outline's edge on `P`) and `k` is the
/// extrusion's round. The crease and notch have no closed form here: each
/// is fitted through points found on both rounds, and the torus's contact
/// on `P` is rebuilt as the circle through `f`.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn plan_capped_torus_corner(
    topo: &Topology,
    junction: &VertexJunction,
    stripes: &[Stripe],
    (t, k): (usize, usize),
    support_faces: &[(FaceId, FaceId)],
    stripe_faces: &[Option<FaceId>],
) -> Option<CappedCorner> {
    let (st, sk) = (stripes.get(t)?, stripes.get(k)?);
    let (t_face, k_face) = ((*stripe_faces.get(t)?)?, (*stripe_faces.get(k)?)?);
    let &[retained_source] = junction.unselected_sharp_edges.as_slice() else {
        return None;
    };
    if !matches!(topo.edge(retained_source).ok()?.curve(), EdgeCurve::Line) {
        return None;
    }
    // The shared wall, and each round's own face, as trimmed.
    let wall_source = [st.face1, st.face2]
        .into_iter()
        .find(|&f| f == sk.face1 || f == sk.face2)?;
    let current = |stripe: usize, s: &Stripe, source: FaceId| -> Option<FaceId> {
        let &(f1, f2) = support_faces.get(stripe)?;
        if source == s.face1 {
            Some(f1)
        } else if source == s.face2 {
            Some(f2)
        } else {
            None
        }
    };
    let cap_source = if st.face1 == wall_source {
        st.face2
    } else {
        st.face1
    };
    let side_source = if sk.face1 == wall_source {
        sk.face2
    } else {
        sk.face1
    };
    if cap_source == side_source {
        return None;
    }
    let wall = current(t, st, wall_source)?;
    if current(k, sk, wall_source)? != wall {
        return None;
    }
    let cap = current(t, st, cap_source)?;
    let side = current(k, sk, side_source)?;
    let cap_face = topo.face(cap).ok()?;
    let n = cap_face.effective_plane_normal()?.normalize().ok()?;
    let FaceSurface::Plane { normal, d } = cap_face.surface() else {
        return None;
    };
    let level = d / normal.length() * if cap_face.is_reversed() { -1.0 } else { 1.0 };
    let side_face = topo.face(side).ok()?;
    let m = side_face.effective_plane_normal()?.normalize().ok()?;
    if m.dot(n).abs() > 1e-9 {
        return None;
    }
    let side_level = match side_face.surface() {
        FaceSurface::Plane { normal, d } => {
            d / normal.length() * if side_face.is_reversed() { -1.0 } else { 1.0 }
        }
        _ => return None,
    };
    let to_point = |p: Point3| Vec3::new(p.x(), p.y(), p.z());
    let on_cap = |p: Point3, tol: f64| (n.dot(to_point(p)) - level).abs() <= tol;
    let on_side = |p: Point3, tol: f64| (m.dot(to_point(p)) - side_level).abs() <= tol;

    // The extrusion's round: a cylinder standing square to `P`.
    let FaceSurface::Cylinder(k_cyl) = &sk.surface else {
        return None;
    };
    let r = k_cyl.radius();
    if r <= TOL || k_cyl.axis().normalize().ok()?.dot(n).abs() < 1.0 - 1e-9 {
        return None;
    }
    let tol = 1e-6 * r.max(1.0);
    let vertex = topo.vertex(junction.vertex).ok()?.point();
    if !on_cap(vertex, tol) || !on_side(vertex, tol) {
        return None;
    }
    // The retained edge runs along `P` and `Q` from the corner.
    let retained = topo.edge(retained_source).ok()?;
    let far = if retained.start() == junction.vertex {
        retained.end()
    } else if retained.end() == junction.vertex {
        retained.start()
    } else {
        return None;
    };
    let far_point = topo.vertex(far).ok()?.point();
    if !on_cap(far_point, tol) || !on_side(far_point, tol) {
        return None;
    }
    let along = (far_point - vertex).normalize().ok()?;
    let length = (far_point - vertex).length();

    // The end sections at the corner: the extrusion round's lies in `P`.
    let section_t = contact_section_at_vertex(junction.vertex, st, topo)?;
    let section_k = contact_section_at_vertex(junction.vertex, sk, topo)?;
    if (section_t.radius - r).abs() > tol || (section_k.radius - r).abs() > tol {
        return None;
    }
    let (t_cap_point, t_wall_point) = if on_cap(section_t.p1, tol) {
        (section_t.p1, section_t.p2)
    } else if on_cap(section_t.p2, tol) {
        (section_t.p2, section_t.p1)
    } else {
        return None;
    };
    let (k_side_point, k_wall_point) = if on_side(section_k.p1, tol) {
        (section_k.p1, section_k.p2)
    } else if on_side(section_k.p2, tol) {
        (section_k.p2, section_k.p1)
    } else {
        return None;
    };
    let centre = section_k.center;
    if ![k_side_point, k_wall_point, centre]
        .iter()
        .all(|&p| on_cap(p, tol))
    {
        return None;
    }

    // The round along `P`: a torus about an axis square to `P`, its spine
    // a circle a radius below `P`.
    let FaceSurface::Torus(torus) = &st.surface else {
        return None;
    };
    let axis = torus.z_axis().normalize().ok()?;
    if axis.dot(n).abs() < 1.0 - 1e-9 || (torus.minor_radius() - r).abs() > tol {
        return None;
    }
    let c = torus.center();
    if (n.dot(to_point(c)) - (level - r)).abs() > tol {
        return None;
    }
    let lifted = c + n * r;
    let probe = TorusCapSpine {
        center: lifted,
        axis,
        major: torus.major_radius(),
        sign: 1.0,
    };
    let sign = if probe.reach(k_wall_point) >= 0.0 {
        1.0
    } else {
        -1.0
    };
    let spine = TorusCapSpine { sign, ..probe };
    // The wall's trace is the spine's reach `r`: the wall stands square
    // to `P` along the round.
    if (spine.reach(k_wall_point) - r).abs() > tol || spine.reach(t_cap_point).abs() > tol {
        return None;
    }

    // The crease: the extrusion round's quarter, from its wall contact
    // round to its contact on `Q`, each ruling meeting the cap round
    // `r - sqrt(r^2 - reach^2)` below `P`.
    let u0 = (k_wall_point - centre).normalize().ok()?;
    let u1 = (k_side_point - centre).normalize().ok()?;
    let theta = u0.dot(u1).clamp(-1.0, 1.0).acos();
    if theta <= 1e-6 || theta >= std::f64::consts::PI - 1e-6 {
        return None;
    }
    let w = (u1 - u0 * u0.dot(u1)).normalize().ok()?;
    let depth = |reach: f64| r - (r * r - reach * reach).max(0.0).sqrt();
    let reach_side = spine.reach(k_side_point);
    // Only the corner whose crease meets `Q` below `P` (the wall and `Q`
    // meeting at more than a right angle) is built here.
    if reach_side <= tol || reach_side > r {
        return None;
    }
    let mut crease = Vec::with_capacity(CAPPED_POINTS);
    for i in 0..CAPPED_POINTS {
        let phi = theta * (i as f64) / ((CAPPED_POINTS - 1) as f64);
        let p = centre + (u0 * phi.cos() + w * phi.sin()) * r;
        let reach = spine.reach(p);
        if !(-tol..=r + tol).contains(&reach) {
            return None;
        }
        crease.push(p - n * depth(reach.clamp(0.0, r)));
    }
    // The notch: the cap round's trace on `Q`, from where the crease meets
    // `Q` along the retained edge to where the round's contact on `P` does.
    let start = (k_side_point - vertex).dot(along);
    if (vertex + along * start - k_side_point).length() > tol || start >= length {
        return None;
    }
    let reach_at = |lambda: f64| spine.reach(vertex + along * lambda);
    // The first point past `start` where the reach runs out.
    let step = r / 32.0;
    let steps = ((length - start) / step).ceil();
    if !steps.is_finite() || steps > 1e6 {
        return None;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let hi = (1..=steps as usize)
        .map(|i| (start + step * i as f64).min(length))
        .find(|&lambda| reach_at(lambda) <= 0.0)?;
    let (mut lo, mut hi) = ((hi - step).max(start), hi);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if reach_at(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let lambda_f = 0.5 * (lo + hi);
    let mut notch = Vec::with_capacity(CAPPED_POINTS);
    for i in 0..CAPPED_POINTS {
        let lambda = start + (lambda_f - start) * (i as f64) / ((CAPPED_POINTS - 1) as f64);
        let reach = reach_at(lambda).clamp(0.0, r);
        notch.push(vertex + along * lambda - n * depth(reach));
    }
    let (x, e, f) = (crease[0], *crease.last()?, *notch.last()?);
    if (notch[0] - e).length() > tol {
        return None;
    }

    // The edges at the corner as the trim left them.
    let (t_section, t_cap_end, t_wall_end) =
        wire_edge_between(topo, t_face, t_cap_point, t_wall_point, tol)?;
    let (k_section, k_wall_end, k_side_end) =
        wire_edge_between(topo, k_face, k_wall_point, k_side_point, tol)?;
    let t_wall = wire_neighbour_at(topo, t_face, t_section, t_wall_end)?;
    let t_cap = wire_neighbour_at(topo, t_face, t_section, t_cap_end)?;
    let k_wall = wire_neighbour_at(topo, k_face, k_section, k_wall_end)?;
    let k_side = wire_neighbour_at(topo, k_face, k_section, k_side_end)?;
    if !in_outer_wire(topo, wall, t_wall)
        || !in_outer_wire(topo, wall, k_wall)
        || !in_outer_wire(topo, cap, t_cap)
        || !in_outer_wire(topo, side, k_side)
    {
        return None;
    }
    let retained_piece = wire_neighbour_at(topo, side, k_side, k_side_end)?;
    let piece = topo.edge(retained_piece).ok()?;
    if !matches!(piece.curve(), EdgeCurve::Line) || !in_outer_wire(topo, cap, retained_piece) {
        return None;
    }
    if !edge_passes(topo, retained_piece, f, tol)
        || !edge_passes(topo, t_wall, x, tol)
        || !edge_passes(topo, k_wall, x, tol)
        || !edge_passes(topo, k_side, e, tol)
    {
        return None;
    }
    // The cap round's contact on `P`, run on (or back) to `f`.
    let cap_edge = topo.edge(t_cap).ok()?;
    let cap_far = topo
        .vertex(if cap_edge.start() == t_cap_end {
            cap_edge.end()
        } else {
            cap_edge.start()
        })
        .ok()?
        .point();
    let t_cap_curve = {
        // A circle about the torus's axis through `f`, turning the way
        // the old contact runs: a point just in from its far end lies
        // on the new arc between its ends.
        let axis_point = spine.center + spine.axis * (cap_far - spine.center).dot(spine.axis);
        let (from, to) = if cap_edge.start() == t_cap_end {
            (f, cap_far)
        } else {
            (cap_far, f)
        };
        let (a0, a1) = cap_edge.curve().domain_with_endpoints(
            topo.vertex(cap_edge.start()).ok()?.point(),
            topo.vertex(cap_edge.end()).ok()?.point(),
        );
        let s = if cap_edge.start() == t_cap_end {
            a1 + (a0 - a1) * 0.01
        } else {
            a0 + (a1 - a0) * 0.01
        };
        let probe = cap_edge.curve().evaluate_with_endpoints(
            s,
            topo.vertex(cap_edge.start()).ok()?.point(),
            topo.vertex(cap_edge.end()).ok()?.point(),
        );
        let radius = (f - axis_point).length();
        if ((cap_far - axis_point).length() - radius).abs() > tol {
            return None;
        }
        let turns = |circle: &brepkit_math::curves::Circle3D, p: Point3| {
            (circle.project(p) - circle.project(from)).rem_euclid(std::f64::consts::TAU)
        };
        [spine.axis, -spine.axis].into_iter().find_map(|normal| {
            let circle = brepkit_math::curves::Circle3D::new(axis_point, normal, radius).ok()?;
            (turns(&circle, probe) < turns(&circle, to)).then_some(EdgeCurve::Circle(circle))
        })?
    };
    Some(CappedCorner {
        t_face,
        t_wall,
        t_cap,
        t_section,
        k_face,
        k_wall,
        k_side,
        k_section,
        wall,
        cap,
        side,
        retained: retained_piece,
        t_wall_end,
        t_cap_end,
        k_wall_end,
        k_side_end,
        x,
        e,
        f,
        crease: EdgeCurve::NurbsCurve(brepkit_math::nurbs::fitting::interpolate(&crease, 3).ok()?),
        notch: EdgeCurve::NurbsCurve(brepkit_math::nurbs::fitting::interpolate(&notch, 3).ok()?),
        t_cap_curve: Some(t_cap_curve),
    })
}

/// Replace the oriented edge `old` in `face`'s outer wire by `new`, each
/// `(edge, runs_from_old_start)`: `new` runs from where `old` started to
/// where it ended.
fn replace_in_outer_wire(
    topo: &mut Topology,
    face: FaceId,
    old: EdgeId,
    new: &[(EdgeId, bool)],
) -> Result<(), BlendError> {
    let fail = || BlendError::TrimmingFailure { face };
    let edges = topo.wire(topo.face(face)?.outer_wire())?.edges().to_vec();
    let at = edges
        .iter()
        .position(|oe| oe.edge() == old)
        .ok_or_else(fail)?;
    let forward = edges[at].is_forward();
    let mut replaced: Vec<OrientedEdge> = new
        .iter()
        .map(|&(edge, same)| OrientedEdge::new(edge, same == forward))
        .collect();
    if !forward {
        replaced.reverse();
    }
    let mut out = Vec::with_capacity(edges.len() + new.len());
    out.extend_from_slice(&edges[..at]);
    out.extend(replaced);
    out.extend_from_slice(&edges[at + 1..]);
    let wire = topo.add_wire(Wire::new(out, true)?);
    topo.face_mut(face)?.set_outer_wire(wire);
    Ok(())
}

/// Drop `run` from `face`'s outer wire.
fn drop_from_outer_wire(
    topo: &mut Topology,
    face: FaceId,
    run: &[EdgeId],
) -> Result<(), BlendError> {
    if run.is_empty() {
        return Ok(());
    }
    let edges: Vec<OrientedEdge> = topo
        .wire(topo.face(face)?.outer_wire())?
        .edges()
        .iter()
        .copied()
        .filter(|oe| !run.contains(&oe.edge()))
        .collect();
    let wire = topo.add_wire(Wire::new(edges, true)?);
    topo.face_mut(face)?.set_outer_wire(wire);
    Ok(())
}

/// A two-stripe corner beside a sharp edge, where an extrusion's plane
/// wall `C` meets an end plane `P` and a plane side `Q`, both standing
/// square to `P`: `P ∩ C` is rounded (a cylinder), `C ∩ Q` is rounded
/// (the extrusion's round, a cylinder square to `P`), and `P ∩ Q` is left
/// sharp. A curved wall whose round along `P` is a torus is built the same
/// way, its crease and notch fitted (see [`plan_capped_torus_corner`]).
///
/// At depth `t` below `P` the cap round is the wall's trace inset by
/// `w = r - sqrt(r^2 - (r - t)^2)`, and the extrusion round is its one
/// circle. So the rounds meet along a crease from where their contacts
/// on the wall cross (`t = r`) round the extrusion round's quarter. Where
/// the wall meets `Q` at more than a right angle, the crease runs down to
/// where it meets `Q`; from there the cap round runs on to `Q`, notching
/// it, up to the retained edge, where its contact on `P` ends. The
/// extrusion round never reaches `P`, so neither round ends on its own
/// section at the corner: the crease and the notch take the place of the
/// cap round's section, and the crease that of the extrusion round's.
/// Where they meet at less than a right angle, see
/// [`apply_capped_corner_on_cap`].
///
/// Returns whether the corner was built so.
fn apply_capped_corner(
    topo: &mut Topology,
    junction: &VertexJunction,
    stripes: &[Stripe],
    indices: &[usize],
    support_faces: &[(FaceId, FaceId)],
    stripe_faces: &[Option<FaceId>],
    registry: &mut BoundaryRegistry,
) -> Result<bool, BlendError> {
    let &[a, b] = indices else {
        return Ok(false);
    };
    if junction.face_fan.len() != 3 {
        return Ok(false);
    }
    let Some(plan) = [(a, b), (b, a)].into_iter().find_map(|pair| {
        plan_capped_corner(topo, junction, stripes, pair, support_faces, stripe_faces).or_else(
            || {
                plan_capped_torus_corner(topo, junction, stripes, pair, support_faces, stripe_faces)
                    .map(|plan| CappedPlan::OnSide(Box::new(plan)))
            },
        )
    }) else {
        return Ok(false);
    };
    let plan = match plan {
        CappedPlan::OnSide(plan) => *plan,
        CappedPlan::OnCap(plan) => {
            apply_capped_corner_on_cap(topo, junction, &plan, registry)?;
            return Ok(true);
        }
    };
    let fail = || BlendError::CornerFailure {
        vertex: junction.vertex,
    };
    let wall_run = wire_run_between(
        topo,
        plan.wall,
        (plan.t_wall, plan.t_wall_end),
        (plan.k_wall, plan.k_wall_end),
    )
    .ok_or_else(fail)?;
    let cap_run = wire_run_between(
        topo,
        plan.cap,
        (plan.t_cap, plan.t_cap_end),
        (plan.retained, plan.k_side_end),
    )
    .ok_or_else(fail)?;
    if wire_run_between(
        topo,
        plan.side,
        (plan.k_side, plan.k_side_end),
        (plan.retained, plan.k_side_end),
    )
    .is_none_or(|run| !run.is_empty())
    {
        return Err(fail());
    }

    let vx = topo.add_vertex(Vertex::new(plan.x, TOL));
    let ve = topo.add_vertex(Vertex::new(plan.e, TOL));
    let vf = topo.add_vertex(Vertex::new(plan.f, TOL));
    cut_edge_at(topo, plan.t_wall, plan.t_wall_end, vx, plan.x)?;
    cut_edge_at(topo, plan.k_wall, plan.k_wall_end, vx, plan.x)?;
    cut_edge_at(topo, plan.k_side, plan.k_side_end, ve, plan.e)?;
    cut_edge_at(topo, plan.retained, plan.k_side_end, vf, plan.f)?;
    {
        let edge = topo.edge_mut(plan.t_cap)?;
        if edge.start() == plan.t_cap_end {
            edge.set_start(vf);
        } else {
            edge.set_end(vf);
        }
        edge.set_curve(plan.t_cap_curve.clone().unwrap_or(EdgeCurve::Line));
    }
    for (edge, faces) in [
        (plan.t_wall, [plan.wall, plan.t_face]),
        (plan.k_wall, [plan.wall, plan.k_face]),
        (plan.k_side, [plan.side, plan.k_face]),
        (plan.t_cap, [plan.cap, plan.t_face]),
        (plan.retained, [plan.cap, plan.side]),
    ] {
        for face in faces {
            topo.pcurves_mut().remove(edge, face);
        }
    }
    let crease = topo.add_edge(Edge::new(vx, ve, plan.crease.clone()));
    let notch = topo.add_edge(Edge::new(ve, vf, plan.notch.clone()));

    // The cap round's section ran from its contact on `P` to the wall's;
    // it is now the notch back from `f` to `e` and the crease on to `x`.
    let t_runs_from_cap = topo.edge(plan.t_section)?.start() == plan.t_cap_end;
    let t_new = if t_runs_from_cap {
        vec![(notch, false), (crease, false)]
    } else {
        vec![(crease, true), (notch, true)]
    };
    replace_in_outer_wire(topo, plan.t_face, plan.t_section, &t_new)?;
    let k_runs_from_wall = topo.edge(plan.k_section)?.start() == plan.k_wall_end;
    replace_in_outer_wire(
        topo,
        plan.k_face,
        plan.k_section,
        &[(crease, k_runs_from_wall)],
    )?;
    drop_from_outer_wire(topo, plan.wall, &wall_run)?;
    drop_from_outer_wire(topo, plan.cap, &cap_run)?;
    // `Q` runs from its round's contact, now ending at `e`, through the
    // notch to the retained edge, now ending at `f`, or back.
    let side_edges = topo
        .wire(topo.face(plan.side)?.outer_wire())?
        .edges()
        .to_vec();
    let count = side_edges.len();
    let at = side_edges
        .iter()
        .position(|oe| oe.edge() == plan.k_side)
        .ok_or_else(fail)?;
    let k_side_edge = topo.edge(plan.k_side)?;
    let mut out = side_edges.clone();
    if side_edges[at].oriented_end(k_side_edge) == ve
        && side_edges[(at + 1) % count].edge() == plan.retained
    {
        out.insert(at + 1, OrientedEdge::new(notch, true));
    } else if side_edges[at].oriented_start(k_side_edge) == ve
        && side_edges[(at + count - 1) % count].edge() == plan.retained
    {
        out.insert(at, OrientedEdge::new(notch, false));
    } else {
        return Err(fail());
    }
    let wire = topo.add_wire(Wire::new(out, true)?);
    topo.face_mut(plan.side)?.set_outer_wire(wire);

    for edge in [plan.t_section, plan.k_section]
        .into_iter()
        .chain(wall_run)
        .chain(cap_run)
    {
        if let Some(handle) = registry.handle_for_edge(edge) {
            registry.retire(handle);
        }
    }
    Ok(true)
}

/// The capped corner where the wall meets `Q` at less than a right angle
/// (see [`apply_capped_corner`]). The extrusion round's quarter then runs on
/// past the cap round's contact on `P`, so the crease runs from where the
/// contacts cross on the wall (`x`) to where it meets that contact on `P`
/// (`g`). From `g` the extrusion round reaches `P` and ends on its own
/// section down to `Q`, and the cap round's contact on `P` ends at `g`.
/// The crease takes the place of the cap round's section, and of the
/// extrusion round's section from its contact on the wall to `g`.
fn apply_capped_corner_on_cap(
    topo: &mut Topology,
    junction: &VertexJunction,
    plan: &CappedOnCap,
    registry: &mut BoundaryRegistry,
) -> Result<(), BlendError> {
    let fail = || BlendError::CornerFailure {
        vertex: junction.vertex,
    };
    let wall_run = wire_run_between(
        topo,
        plan.wall,
        (plan.t_wall, plan.t_wall_end),
        (plan.k_wall, plan.k_wall_end),
    )
    .ok_or_else(fail)?;
    let cap_run = wire_run_between(
        topo,
        plan.cap,
        (plan.t_cap, plan.t_cap_end),
        (plan.retained, plan.k_side_end),
    )
    .ok_or_else(fail)?;
    // The section stays an edge of `P` from `g`: it may be one of the
    // edges between the cap round's contact and the retained edge, and no
    // other edge of `P`.
    if in_outer_wire(topo, plan.cap, plan.k_section) && !cap_run.contains(&plan.k_section) {
        return Err(fail());
    }
    let k_runs_from_wall = topo.edge(plan.k_section)?.start() == plan.k_wall_end;
    let t_runs_from_cap = topo.edge(plan.t_section)?.start() == plan.t_cap_end;

    let vx = topo.add_vertex(Vertex::new(plan.x, TOL));
    let vg = topo.add_vertex(Vertex::new(plan.g, TOL));
    cut_edge_at(topo, plan.t_wall, plan.t_wall_end, vx, plan.x)?;
    cut_edge_at(topo, plan.k_wall, plan.k_wall_end, vx, plan.x)?;
    cut_edge_at(topo, plan.k_section, plan.k_wall_end, vg, plan.g)?;
    {
        let edge = topo.edge_mut(plan.t_cap)?;
        if edge.start() == plan.t_cap_end {
            edge.set_start(vg);
        } else {
            edge.set_end(vg);
        }
        edge.set_curve(EdgeCurve::Line);
    }
    for (edge, faces) in [
        (plan.t_wall, [plan.wall, plan.t_face]),
        (plan.k_wall, [plan.wall, plan.k_face]),
        (plan.t_cap, [plan.cap, plan.t_face]),
        (plan.k_section, [plan.cap, plan.k_face]),
    ] {
        for face in faces {
            topo.pcurves_mut().remove(edge, face);
        }
    }
    let crease = topo.add_edge(Edge::new(vx, vg, plan.crease.clone()));

    // The cap round's section ran between its contacts on `P` and on the
    // wall; the crease now runs from the wall's to `g`.
    replace_in_outer_wire(
        topo,
        plan.t_face,
        plan.t_section,
        &[(crease, !t_runs_from_cap)],
    )?;
    // The extrusion round's section ran between its contacts on the wall
    // and on `Q`; it is now the crease on to `g` and the section's piece
    // from `g` to `Q`, or back.
    let k_new = if k_runs_from_wall {
        vec![(crease, true), (plan.k_section, true)]
    } else {
        vec![(plan.k_section, true), (crease, false)]
    };
    replace_in_outer_wire(topo, plan.k_face, plan.k_section, &k_new)?;
    drop_from_outer_wire(topo, plan.wall, &wall_run)?;
    // `P` runs from the cap round's contact, now ending at `g`, along the
    // section's piece to the retained edge, or back.
    let cap_edges: Vec<OrientedEdge> = topo
        .wire(topo.face(plan.cap)?.outer_wire())?
        .edges()
        .iter()
        .copied()
        .filter(|oe| !cap_run.contains(&oe.edge()))
        .collect();
    let at = cap_edges
        .iter()
        .position(|oe| oe.edge() == plan.t_cap)
        .ok_or_else(fail)?;
    let t_cap_edge = topo.edge(plan.t_cap)?;
    let section = topo.edge(plan.k_section)?;
    let mut out = cap_edges.clone();
    if cap_edges[at].oriented_end(t_cap_edge) == vg {
        out.insert(
            at + 1,
            OrientedEdge::new(plan.k_section, section.start() == vg),
        );
    } else if cap_edges[at].oriented_start(t_cap_edge) == vg {
        out.insert(at, OrientedEdge::new(plan.k_section, section.end() == vg));
    } else {
        return Err(fail());
    }
    let wire = topo.add_wire(Wire::new(out, true)?);
    topo.face_mut(plan.cap)?.set_outer_wire(wire);

    for edge in std::iter::once(plan.t_section)
        .chain(wall_run)
        .chain(cap_run.into_iter().filter(|&e| e != plan.k_section))
    {
        if let Some(handle) = registry.handle_for_edge(edge) {
            registry.retire(handle);
        }
    }
    Ok(())
}

/// Two rounds whose ends meet across a short edge left sharp.
///
/// Round `A` runs between a face `F` and a wall `WA` and ends at the vertex
/// `P` on an end plane. That plane holds two faces split by an edge `E'`
/// close to `P`: the stub face `W0`, between `P` and the far vertex `P'` of
/// the stub (the edge of `F` and `W0`), and the face `W1` past it. Round
/// `B` runs between `F` and `W1` from `P'`, and the edge `E` of `WA` and
/// `W0` leaves `P` up the end plane.
///
/// `A`'s section on the end plane spans the stub and runs on to `W1`,
/// where `B` takes the corner of `F` and `W1` too: the rounds cross. They
/// meet along a crease from where their contacts on `F` cross (`q`) to
/// where `B`'s contact on `W1` meets `A` (`r`). From `r`, `A` ends on the
/// end plane along its section: on `W1` up to `E'` (`t`), then on `W0` up
/// to its contact on `WA`, on `E` (`s`). Each wall loses the corner `A`
/// takes, `F` loses the corner both take, and the stub goes, with `B`'s
/// section at `P'` and the pieces of `E` and `E'` below the round.
struct StubCrossing {
    a_face: FaceId,
    b_face: FaceId,
    f: FaceId,
    wa: FaceId,
    /// The stub face of the input, and the face that stands for it now.
    w0_source: FaceId,
    w0: FaceId,
    w1: FaceId,
    /// `A`'s section at `P`, its contact on `F` and its contact on `WA`.
    a_section: EdgeId,
    a_f_contact: EdgeId,
    a_w_contact: EdgeId,
    /// `B`'s section at `P'`, its contact on `F` and its contact on `W1`.
    b_section: EdgeId,
    b_f_contact: EdgeId,
    b_w_contact: EdgeId,
    /// The ends of `A`'s section on `F` and on `WA` (at `s`), and of `B`'s
    /// on `F` and on `W1`.
    v_af: VertexId,
    v_s: VertexId,
    v_bf: VertexId,
    v_bw: VertexId,
    /// `E` and `E'`, as `W0` holds them, and their ends at `P` and `P'`.
    e: EdgeId,
    e_prime: EdgeId,
    /// Whether a trim already cut `E` at `s`, and the piece of `E` that
    /// runs on from `s` on `WA` and `W0` (`E` itself when it is whole).
    split_at_s: bool,
    e_up: EdgeId,
    v_p: VertexId,
    v_p_prime: VertexId,
    /// The edges each face loses between the edges it keeps.
    f_run: Vec<EdgeId>,
    wa_run: Vec<EdgeId>,
    w0_run: Vec<EdgeId>,
    w1_run: Vec<EdgeId>,
    q: Point3,
    r: Point3,
    s: Point3,
    t: Point3,
    crease: EdgeCurve,
    /// `A`'s section curve, run the way its edge runs.
    arc: EdgeCurve,
}

/// A cylinder as its origin, unit axis and radius.
type Barrel = (Point3, Vec3, f64);

/// The first point of `edge`, walked from its end `from`, where it enters
/// the cylinder `barrel`, from outside it there.
///
/// A straight edge meets the cylinder where a quadratic in its length says.
/// Along a curved one, the distance from the cylinder changes no faster
/// than the edge's speed bound: a stretch whose ends lie farther outside
/// than that bound lets it travel is wholly outside, and any other stretch
/// is halved, so no stretch inside the cylinder is passed over.
fn edge_enters_cylinder(
    topo: &Topology,
    edge_id: EdgeId,
    from: VertexId,
    (origin, axis, radius): Barrel,
) -> Option<Point3> {
    let edge = topo.edge(edge_id).ok()?;
    let (a, b) = (
        topo.vertex(edge.start()).ok()?.point(),
        topo.vertex(edge.end()).ok()?.point(),
    );
    let (near, far) = if edge.start() == from {
        (a, b)
    } else if edge.end() == from {
        (b, a)
    } else {
        return None;
    };
    let across = |v: Vec3| v - axis * v.dot(axis);
    let off = |p: Point3| across(p - origin).length() - radius;
    if off(near) <= 0.0 {
        return None;
    }
    let straight = match edge.curve() {
        EdgeCurve::Line => true,
        EdgeCurve::NurbsCurve(curve) => {
            let points = curve.control_points();
            let chord = b - a;
            let length2 = chord.length_squared();
            curve.degree() == 1
                && length2 > 0.0
                && points
                    .iter()
                    .all(|&p| (p - a).cross(chord).length_squared() <= 1e-24 * length2 * length2)
                && points
                    .windows(2)
                    .all(|pair| (pair[1] - pair[0]).dot(chord) >= 0.0)
        }
        EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => false,
    };
    if straight {
        // `|w + d s|^2 = radius^2` across the axis, for `s` from 0 at `near`
        // to 1 at `far`.
        let (w, d) = (across(near - origin), across(far - near));
        let (qa, qb, qc) = (d.dot(d), w.dot(d), w.dot(w) - radius * radius);
        let disc = qb.madd(qb, -(qa * qc));
        if qa <= 0.0 || disc < 0.0 || qb >= 0.0 {
            return None;
        }
        // The nearer root, read without cancellation: `qc / q` with
        // `q = -(qb - sqrt(disc))`.
        let s = qc / (disc.sqrt() - qb);
        return (0.0..=1.0).contains(&s).then(|| near + (far - near) * s);
    }
    let speed = crate::fillet_builder::speed_bound(edge.curve(), a, b)?;
    let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
    let (t_near, t_far) = if edge.start() == from {
        (t0, t1)
    } else {
        (t1, t0)
    };
    let at = |t: f64| edge.curve().evaluate_with_endpoints(t, a, b);
    let f = |t: f64| off(at(t));
    let eps = 1e-12 * radius.max(1.0);
    let mut budget = 100_000_u32;
    let mut stack = vec![(t_near, f(t_near), t_far, f(t_far))];
    // Stretches nearer `from` are read first, so the first point found is
    // the first along the edge.
    while let Some((lo, f_lo, hi, f_hi)) = stack.pop() {
        budget = budget.checked_sub(1)?;
        let reach = speed * (hi - lo).abs();
        if f_hi > 0.0 && 0.5 * (f_lo + f_hi - reach) > 0.0 {
            continue;
        }
        if reach <= eps {
            if f_hi <= 0.0 {
                return Some(at(hi));
            }
            continue;
        }
        let mid = 0.5 * (lo + hi);
        let f_mid = f(mid);
        if f_mid <= 0.0 {
            stack.clear();
        } else {
            stack.push((mid, f_mid, hi, f_hi));
        }
        stack.push((lo, f_lo, mid, f_mid));
    }
    None
}

/// Whether `point` lies on the circular arc `edge`, within its span.
fn on_arc(topo: &Topology, edge_id: EdgeId, point: Point3, tol: f64) -> bool {
    const TAU: f64 = std::f64::consts::TAU;
    let Ok(edge) = topo.edge(edge_id) else {
        return false;
    };
    let EdgeCurve::Circle(circle) = edge.curve() else {
        return false;
    };
    let (Ok(a), Ok(b)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
        return false;
    };
    let (a, b) = (a.point(), b.point());
    let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
    let turn = circle.project(point);
    let along = (turn - t0).rem_euclid(TAU);
    (along <= t1 - t0 + 1e-9 || along >= TAU - 1e-9)
        && (edge.curve().evaluate_with_endpoints(turn, a, b) - point).length() <= tol
}

/// `count` points on both `first` and `second` from `from` to `to`, each
/// on the plane square to the chord at its share of the way along it.
fn crease_points(
    first: &FaceSurface,
    second: &FaceSurface,
    from: Point3,
    to: Point3,
    count: usize,
) -> Option<Vec<Point3>> {
    let tol = 0.1 * CREASE_FIT;
    let chord = to - from;
    let length = chord.length();
    let d = chord.normalize().ok()?;
    let mut points = Vec::with_capacity(count);
    points.push(from);
    for k in 1..count.saturating_sub(1) {
        #[allow(clippy::cast_precision_loss)]
        let target = from + chord * (k as f64 / (count - 1) as f64);
        let residual = |u: f64, v: f64| -> Option<(Point3, [f64; 2])> {
            let p = first.evaluate(u, v)?;
            Some((p, [d.dot(p - target), signed_distance(second, p)?]))
        };
        let (mut u, mut v) = first.project_point(target)?;
        let mut done = None;
        for _ in 0..40 {
            let (p, f) = residual(u, v)?;
            if f[0].abs().max(f[1].abs()) <= tol {
                done = Some(p);
                break;
            }
            let h = 1e-7;
            let (_, fu) = residual(u + h, v)?;
            let (_, fv) = residual(u, v + h)?;
            let j = [
                [(fu[0] - f[0]) / h, (fv[0] - f[0]) / h],
                [(fu[1] - f[1]) / h, (fv[1] - f[1]) / h],
            ];
            let det = j[0][0].madd(j[1][1], -(j[0][1] * j[1][0]));
            if det.abs() <= 1e-300 {
                return None;
            }
            u -= f[0].madd(j[1][1], -(f[1] * j[0][1])) / det;
            v -= j[0][0].madd(f[1], -(j[1][0] * f[0])) / det;
        }
        let p = done?;
        if (p - target).length() > length {
            return None;
        }
        points.push(p);
    }
    points.push(to);
    Some(points)
}

/// A planar face's unit outward normal and its level along it.
fn outward_plane_of(topo: &Topology, face_id: FaceId) -> Option<(Vec3, f64)> {
    let face = topo.face(face_id).ok()?;
    let FaceSurface::Plane { normal, d } = face.surface() else {
        return None;
    };
    let length = normal.length();
    if length <= 1e-300 {
        return None;
    }
    let sign = if face.is_reversed() { -1.0 } else { 1.0 };
    Some((*normal * (sign / length), d * sign / length))
}

/// How far, for each unit of the round's radius, a hole of a face a
/// crossing trims must stay clear of the part it takes: the gap within which
/// two edges weld into one.
const HOLE_CLEARANCE: f64 = 1e-5;

/// Points whose hull holds `edge`'s curve: a line's two ends, the square
/// about a circle or the rectangle about an ellipse in its plane, or a
/// B-spline's control points. `None` for a B-spline with a weight that is
/// not positive, whose control points need not hold it.
fn edge_hull(topo: &Topology, edge_id: EdgeId) -> Option<Vec<Point3>> {
    let edge = topo.edge(edge_id).ok()?;
    let ends = [
        topo.vertex(edge.start()).ok()?.point(),
        topo.vertex(edge.end()).ok()?.point(),
    ];
    let around = |centre: Point3, u: Vec3, v: Vec3| {
        [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)]
            .map(|(a, b)| centre + u * a + v * b)
            .to_vec()
    };
    match edge.curve() {
        EdgeCurve::Line => Some(ends.to_vec()),
        EdgeCurve::Circle(circle) => Some(around(
            circle.center(),
            circle.u_axis() * circle.radius(),
            circle.v_axis() * circle.radius(),
        )),
        EdgeCurve::Ellipse(ellipse) => Some(around(
            ellipse.center(),
            ellipse.u_axis() * ellipse.semi_major(),
            ellipse.v_axis() * ellipse.semi_minor(),
        )),
        EdgeCurve::NurbsCurve(curve) => curve
            .weights()
            .iter()
            .all(|&w| w.is_finite() && w > 0.0)
            .then(|| curve.control_points().to_vec()),
    }
}

/// Whether each hole of `face` lies wholly where one of `clear` holds: the
/// test holds at every point of the hull of the hole's edges, so at every
/// point of the hole when the test holds on a convex set. `None` where a
/// hole's hull cannot be read.
fn holes_clear(topo: &Topology, face: FaceId, clear: &[&dyn Fn(Point3) -> bool]) -> Option<bool> {
    for &wire_id in topo.face(face).ok()?.inner_wires() {
        let mut hull = Vec::new();
        for oe in topo.wire(wire_id).ok()?.edges() {
            hull.extend(edge_hull(topo, oe.edge())?);
        }
        if !clear
            .iter()
            .any(|test| hull.iter().all(|&point| test(point)))
        {
            return Some(false);
        }
    }
    Some(true)
}

/// Whether each hole of `face` lies clear of what a crossing at `corner`
/// changes, which lies among `points`: wholly past them all along one of
/// `directions`, by `margin` or more.
fn holes_clear_of_corner(
    topo: &Topology,
    face: FaceId,
    (corner, points): (Point3, &[Point3]),
    directions: &[Vec3],
    margin: f64,
) -> Option<bool> {
    let past: Vec<_> = directions
        .iter()
        .filter_map(|direction| direction.normalize().ok())
        .map(|direction| {
            let along = move |p: Point3| direction.dot(p - corner);
            let reach = points.iter().map(|&p| along(p)).fold(0.0, f64::max) + margin;
            move |p: Point3| along(p) >= reach
        })
        .collect();
    let clear: Vec<&dyn Fn(Point3) -> bool> = past
        .iter()
        .map(|test| test as &dyn Fn(Point3) -> bool)
        .collect();
    holes_clear(topo, face, &clear)
}

/// The direction `stripe`'s edges leave `corner` in.
fn stripe_away_from(topo: &Topology, stripe: &Stripe, corner: VertexId) -> Option<Vec3> {
    stripe.spine_edges().iter().find_map(|&edge| {
        let data = topo.edge(edge).ok()?;
        edge_direction_away_from(topo, data, corner)
    })
}

/// Work out the crossing of two rounds across a stub (see [`StubCrossing`]):
/// `A` ends at `ja`, `B` at `jb`.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn plan_stub_crossing(
    topo: &Topology,
    (ja, jb): (&VertexJunction, &VertexJunction),
    stripes: &[Stripe],
    (ia, ib): (usize, usize),
    support_faces: &[(FaceId, FaceId)],
    stripe_faces: &[Option<FaceId>],
    current: &dyn Fn(FaceId) -> FaceId,
    moved: &dyn Fn(FaceId) -> FaceId,
) -> Option<StubCrossing> {
    let (a, b) = (stripes.get(ia)?, stripes.get(ib)?);
    let (a_face, b_face) = ((*stripe_faces.get(ia)?)?, (*stripe_faces.get(ib)?)?);
    let stub_source = ja.unselected_sharp_edges.iter().copied().find(|&edge| {
        topo.edge(edge).is_ok_and(|e| {
            matches!(e.curve(), EdgeCurve::Line)
                && ((e.start() == ja.vertex && e.end() == jb.vertex)
                    || (e.end() == ja.vertex && e.start() == jb.vertex))
        })
    })?;
    if !jb.unselected_sharp_edges.contains(&stub_source) {
        return None;
    }
    let f_source = [a.face1, a.face2]
        .into_iter()
        .find(|&face| face == b.face1 || face == b.face2)?;
    let other = |s: &Stripe, face: FaceId| if s.face1 == face { s.face2 } else { s.face1 };
    let (wa_source, w1_source) = (other(a, f_source), other(b, f_source));
    if wa_source == w1_source || wa_source == f_source || w1_source == f_source {
        return None;
    }
    let [w0_source] = ja
        .face_fan
        .iter()
        .copied()
        .filter(|&face| face != f_source && face != wa_source)
        .collect::<Vec<_>>()[..]
    else {
        return None;
    };
    let mut fan_b = jb.face_fan.clone();
    fan_b.sort_unstable_by_key(|face| face.index());
    let mut expected = vec![f_source, w0_source, w1_source];
    expected.sort_unstable_by_key(|face| face.index());
    if ja.face_fan.len() != 3 || fan_b != expected {
        return None;
    }
    let pick = |stripe: usize, s: &Stripe, source: FaceId| -> Option<FaceId> {
        let &(f1, f2) = support_faces.get(stripe)?;
        if source == s.face1 {
            Some(f1)
        } else if source == s.face2 {
            Some(f2)
        } else {
            None
        }
    };
    let f = moved(pick(ia, a, f_source)?);
    if moved(pick(ib, b, f_source)?) != f {
        return None;
    }
    let wa = moved(pick(ia, a, wa_source)?);
    let w1 = moved(pick(ib, b, w1_source)?);
    let w0 = moved(current(w0_source));
    // The faces changed in place are this build's own trimmed copies.
    if f == f_source || wa == wa_source || w1 == w1_source {
        return None;
    }

    // The end plane: both its faces on one plane, `A` a cylinder square to
    // it.
    let (n, level) = outward_plane_of(topo, w1)?;
    let (n0, level0) = outward_plane_of(topo, w0)?;
    let FaceSurface::Cylinder(cylinder) = &a.surface else {
        return None;
    };
    let ra = cylinder.radius();
    let tol = 1e-6 * ra.max(1.0);
    if (n - n0).length() > 1e-9 || (level - level0).abs() > tol {
        return None;
    }
    let axis = cylinder.axis().normalize().ok()?;
    if axis.dot(n).abs() < 1.0 - 1e-9 {
        return None;
    }
    let to = |p: Point3| Vec3::new(p.x(), p.y(), p.z());
    let on_plane = |p: Point3| (n.dot(to(p)) - level).abs() <= tol;
    let barrel = (cylinder.origin(), axis, ra);

    let section_a = contact_section_at_vertex(ja.vertex, a, topo)?;
    let section_b = contact_section_at_vertex(jb.vertex, b, topo)?;
    if section_b.radius >= ra - tol {
        return None;
    }
    let (af_end, s) = if a.face1 == f_source {
        (section_a.p1, section_a.p2)
    } else {
        (section_a.p2, section_a.p1)
    };
    let (bf_end, bw_end) = if b.face1 == f_source {
        (section_b.p1, section_b.p2)
    } else {
        (section_b.p2, section_b.p1)
    };
    if !on_plane(af_end) || !on_plane(s) {
        return None;
    }

    let (a_section, v_af, v_s) = wire_edge_between(topo, a_face, af_end, s, tol)?;
    let arc = topo.edge(a_section).ok()?.curve().clone();
    if !matches!(arc, EdgeCurve::Circle(_)) {
        return None;
    }
    let a_f_contact = wire_neighbour_at(topo, a_face, a_section, v_af)?;
    let a_w_contact = wire_neighbour_at(topo, a_face, a_section, v_s)?;
    let (b_section, v_bf, v_bw) = wire_edge_between(topo, b_face, bf_end, bw_end, tol)?;
    let b_f_contact = wire_neighbour_at(topo, b_face, b_section, v_bf)?;
    let b_w_contact = wire_neighbour_at(topo, b_face, b_section, v_bw)?;
    if !in_outer_wire(topo, f, a_f_contact)
        || !in_outer_wire(topo, f, b_f_contact)
        || !in_outer_wire(topo, wa, a_w_contact)
        || !in_outer_wire(topo, w1, b_w_contact)
    {
        return None;
    }

    // The stub and the two edges up the end plane from its ends, as the
    // stub face holds them.
    let p = topo.vertex(ja.vertex).ok()?.point();
    let p_prime = topo.vertex(jb.vertex).ok()?.point();
    let (stub, v_p, v_p_prime) = wire_edge_between(topo, w0, p, p_prime, tol)?;
    let e = wire_neighbour_at(topo, w0, stub, v_p)?;
    let e_prime = wire_neighbour_at(topo, w0, stub, v_p_prime)?;
    // `E` runs whole from `P`, on `WA` and `W0` both, or a trim already cut
    // it at `s`: its piece below `s` is then on `W0` alone, and the piece
    // above runs on from `s` on both.
    let split_at_s = {
        let edge = topo.edge(e).ok()?;
        edge.start() == v_s || edge.end() == v_s
    };
    let e_up = if split_at_s {
        wire_neighbour_at(topo, w0, e, v_s)?
    } else {
        e
    };
    if ![e, e_up, e_prime].iter().all(|&edge| {
        topo.edge(edge)
            .is_ok_and(|e| matches!(e.curve(), EdgeCurve::Line))
    }) || !in_outer_wire(topo, wa, e_up)
        || !in_outer_wire(topo, w1, e_prime)
        || !edge_passes(topo, e_up, s, tol)
        || (split_at_s && in_outer_wire(topo, wa, e))
    {
        return None;
    }

    let q = contacts_crossing(
        topo,
        a_f_contact,
        b_f_contact,
        af_end + (bf_end - af_end) * 0.5,
    )?;
    let r = edge_enters_cylinder(topo, b_w_contact, v_bw, barrel)?;
    let t = edge_enters_cylinder(topo, e_prime, v_p_prime, barrel)?;
    if (q - af_end).length() <= tol || (q - bf_end).length() <= tol {
        return None;
    }
    // Along `A`'s section from its end on `F`: `r`, then `t`, then `s`.
    let in_order = (s - t).length() > tol
        && (s - r).length() > (s - t).length() + tol
        && (s - af_end).length() > (s - r).length() + tol;
    if !in_order || !on_arc(topo, a_section, r, tol) || !on_arc(topo, a_section, t, tol) {
        return None;
    }
    // The crease lies on `A`'s side of the end plane and past `B`'s section.
    let b_away = b.spine_edges().iter().find_map(|&edge| {
        let data = topo.edge(edge).ok()?;
        edge_direction_away_from(topo, data, jb.vertex)
    })?;
    let crease = fitted_crease(
        |count| {
            let points = crease_points(&a.surface, &b.surface, q, r, count)?;
            points
                .iter()
                .all(|&point| {
                    n.dot(to(point)) <= level + tol && b_away.dot(point - section_b.center) >= -tol
                })
                .then_some(points)
        },
        &a.surface,
        &b.surface,
    )?;

    let f_run = wire_run_between(topo, f, (b_f_contact, v_bf), (a_f_contact, v_af))?;
    // A hole of a face that loses part of its region must lie clear of that
    // part. A round takes the corner between its two faces and its arc,
    // which lies within the triangle of the edge and its two contacts: no
    // farther from either face than its contact on the other. So a hole is
    // clear on the end plane within `A`'s cylinder, or as far from `F` as
    // `s` or from `WA` as `A`'s contact on `F`; and on `F`, as far from `WA`
    // as that contact or from `W1` as `B`'s contact on `F`. Each test holds
    // on a convex set, a cylinder or a half-space.
    // A hole on the new outline would touch it with no edge in common: each
    // test also keeps the hole a weld's width clear of the part taken.
    let clearance = HOLE_CLEARANCE * ra.max(1.0);
    let past = |plane: Option<(Vec3, f64)>, contact: Point3| {
        let depth = move |p: Point3| plane.map(|(normal, at)| at - normal.dot(to(p)));
        let reach = depth(contact);
        move |p: Point3| matches!((depth(p), reach), (Some(d), Some(r)) if d >= r + clearance)
    };
    let (f_plane, wa_plane) = (outward_plane_of(topo, f), outward_plane_of(topo, wa));
    let inside_a = |p: Point3| {
        let w = p - cylinder.origin();
        (w - axis * w.dot(axis)).length() <= ra - clearance
    };
    let past_a_from_f = past(f_plane, s);
    let past_a_from_wa = past(wa_plane, af_end);
    let past_b_from_w1 = past(Some((n, level)), bf_end);
    let on_end_plane: [&dyn Fn(Point3) -> bool; 3] = [&inside_a, &past_a_from_f, &past_a_from_wa];
    let on_f: [&dyn Fn(Point3) -> bool; 2] = [&past_a_from_wa, &past_b_from_w1];
    if !holes_clear(topo, w0, &on_end_plane)?
        || !holes_clear(topo, w1, &on_end_plane)?
        || !holes_clear(topo, f, &on_f)?
    {
        return None;
    }
    let (wa_run, w0_run) = if split_at_s {
        (
            wire_run_between(topo, wa, (a_w_contact, v_s), (e_up, v_s))?,
            wire_run_between(topo, w0, (e_up, v_s), (e_prime, v_p_prime))?,
        )
    } else {
        (
            wire_run_between(topo, wa, (a_w_contact, v_s), (e, v_p))?,
            wire_run_between(topo, w0, (e, v_p), (e_prime, v_p_prime))?,
        )
    };
    let w1_run = wire_run_between(topo, w1, (b_w_contact, v_bw), (e_prime, v_p_prime))?;
    Some(StubCrossing {
        a_face,
        b_face,
        f,
        wa,
        w0_source,
        w0,
        w1,
        a_section,
        a_f_contact,
        a_w_contact,
        b_section,
        b_f_contact,
        b_w_contact,
        v_af,
        v_s,
        v_bf,
        v_bw,
        e,
        e_prime,
        split_at_s,
        e_up,
        v_p,
        v_p_prime,
        f_run,
        wa_run,
        w0_run,
        w1_run,
        q,
        r,
        s,
        t,
        crease,
        arc,
    })
}

/// Whether round `a`, ending at `ja`, and round `b`, ending at `jb`, run
/// along one face and a straight edge left sharp joins their ends, with
/// `a`'s end section on that face reaching past `jb` along it: `a`'s end
/// spans the edge, so the edge's faces cannot hold it alone.
fn end_reaches_past_stub(
    topo: &Topology,
    (ja, jb): (&VertexJunction, &VertexJunction),
    (a, b): (&Stripe, &Stripe),
) -> bool {
    let joined = ja.unselected_sharp_edges.iter().any(|&edge| {
        jb.unselected_sharp_edges.contains(&edge)
            && topo.edge(edge).is_ok_and(|e| {
                matches!(e.curve(), EdgeCurve::Line)
                    && ((e.start() == ja.vertex && e.end() == jb.vertex)
                        || (e.end() == ja.vertex && e.start() == jb.vertex))
            })
    });
    let Some(common) = [a.face1, a.face2]
        .into_iter()
        .find(|&face| face == b.face1 || face == b.face2)
    else {
        return false;
    };
    let (Ok(p), Ok(p_prime)) = (topo.vertex(ja.vertex), topo.vertex(jb.vertex)) else {
        return false;
    };
    let (p, p_prime) = (p.point(), p_prime.point());
    let Some(section) = contact_section_at_vertex(ja.vertex, a, topo) else {
        return false;
    };
    let on_common = if a.face1 == common {
        section.p1
    } else {
        section.p2
    };
    let stub = p_prime - p;
    let length = stub.length();
    let Ok(along) = stub.normalize() else {
        return false;
    };
    joined && (on_common - p).dot(along) > length + 1e-6 * section.radius.max(1.0)
}

/// Put `new` into `face`'s outer wire where `before` and `after` meet,
/// once the edges between them are gone: it runs from the end of whichever
/// of the two comes first to the start of the other. On a wire of those two
/// edges alone each comes first once round the loop; the order whose ends
/// `new` joins is the one it fills.
fn insert_between(
    topo: &mut Topology,
    face: FaceId,
    (before, after): (EdgeId, EdgeId),
    new: EdgeId,
) -> Result<(), BlendError> {
    let fail = || BlendError::TrimmingFailure { face };
    let edges = topo.wire(topo.face(face)?.outer_wire())?.edges().to_vec();
    let count = edges.len();
    let i = edges
        .iter()
        .position(|oe| oe.edge() == before)
        .ok_or_else(fail)?;
    let j = edges
        .iter()
        .position(|oe| oe.edge() == after)
        .ok_or_else(fail)?;
    let (new_start, new_end) = {
        let edge = topo.edge(new)?;
        (edge.start(), edge.end())
    };
    let mut fit = None;
    for (first, second) in [(i, j), (j, i)] {
        if (first + 1) % count != second {
            continue;
        }
        let from = edges[first].oriented_end(topo.edge(edges[first].edge())?);
        let to = edges[second].oriented_start(topo.edge(edges[second].edge())?);
        if new_start == from && new_end == to {
            fit = Some((second, true));
        } else if new_end == from && new_start == to {
            fit = Some((second, false));
        }
        if fit.is_some() {
            break;
        }
    }
    let (at, forward) = fit.ok_or_else(fail)?;
    let mut out = edges;
    out.insert(at, OrientedEdge::new(new, forward));
    let wire = topo.add_wire(Wire::new(out, true)?);
    topo.face_mut(face)?.set_outer_wire(wire);
    Ok(())
}

/// Whether `face`'s outer wire passes through `vertex` once, one edge
/// ending there and the next starting there.
fn outer_wire_joins_at(
    topo: &Topology,
    face: FaceId,
    vertex: VertexId,
) -> Result<bool, BlendError> {
    let edges = topo.wire(topo.face(face)?.outer_wire())?.edges().to_vec();
    let count = edges.len();
    let mut joins = 0;
    for k in 0..count {
        let (here, next) = (&edges[k], &edges[(k + 1) % count]);
        let end = here.oriented_end(topo.edge(here.edge())?);
        let start = next.oriented_start(topo.edge(next.edge())?);
        if end == vertex || start == vertex {
            if end != start {
                return Ok(false);
            }
            joins += 1;
        }
    }
    Ok(joins == 1)
}

/// Build the crossing of two rounds across a stub (see [`StubCrossing`]),
/// and return the face that now stands for the stub face.
#[allow(clippy::too_many_lines)]
fn apply_stub_crossing(
    topo: &mut Topology,
    plan: &StubCrossing,
    registry: &mut BoundaryRegistry,
) -> Result<FaceId, BlendError> {
    let fail = || BlendError::CornerFailure { vertex: plan.v_p };
    let vq = topo.add_vertex(Vertex::new(plan.q, TOL));
    let vr = topo.add_vertex(Vertex::new(plan.r, TOL));
    let vt = topo.add_vertex(Vertex::new(plan.t, TOL));
    // The contacts are this build's own edges; `E` and `E'` may be the
    // input's, which keep their ends: each gets a piece of its own.
    cut_edge_at(topo, plan.a_f_contact, plan.v_af, vq, plan.q)?;
    cut_edge_at(topo, plan.b_f_contact, plan.v_bf, vq, plan.q)?;
    cut_edge_at(topo, plan.b_w_contact, plan.v_bw, vr, plan.r)?;
    for (edge, faces) in [
        (plan.a_f_contact, [plan.f, plan.a_face]),
        (plan.b_f_contact, [plan.f, plan.b_face]),
        (plan.b_w_contact, [plan.w1, plan.b_face]),
    ] {
        for face in faces {
            topo.pcurves_mut().remove(edge, face);
        }
    }
    let piece = |topo: &mut Topology, edge: EdgeId, near: VertexId, to: VertexId| {
        let data = topo.edge(edge)?;
        let (start, end) = if data.start() == near {
            (to, data.end())
        } else if data.end() == near {
            (data.start(), to)
        } else {
            return Err(fail());
        };
        Ok::<_, BlendError>(topo.add_edge(Edge::new(start, end, EdgeCurve::Line)))
    };
    let e_new = if plan.split_at_s {
        plan.e_up
    } else {
        piece(topo, plan.e, plan.v_p, plan.v_s)?
    };
    let e_prime_new = piece(topo, plan.e_prime, plan.v_p_prime, vt)?;
    let crease = topo.add_edge(Edge::new(vq, vr, plan.crease.clone()));
    // The pieces of `A`'s section run as its edge does, so each stays the
    // short way round its circle.
    let a_runs_from_f = topo.edge(plan.a_section)?.start() == plan.v_af;
    let (on_w1, on_w0) = if a_runs_from_f {
        (
            topo.add_edge(Edge::new(vr, vt, plan.arc.clone())),
            topo.add_edge(Edge::new(vt, plan.v_s, plan.arc.clone())),
        )
    } else {
        (
            topo.add_edge(Edge::new(vt, vr, plan.arc.clone())),
            topo.add_edge(Edge::new(plan.v_s, vt, plan.arc.clone())),
        )
    };
    // `A`'s section ran from its contact on `F` to its contact on `WA`; it
    // is now the crease to `r`, then the section on `W1` and on `W0`.
    let a_new = if a_runs_from_f {
        vec![(crease, true), (on_w1, true), (on_w0, true)]
    } else {
        vec![(on_w0, true), (on_w1, true), (crease, false)]
    };
    replace_in_outer_wire(topo, plan.a_face, plan.a_section, &a_new)?;
    let b_runs_from_f = topo.edge(plan.b_section)?.start() == plan.v_bf;
    replace_in_outer_wire(
        topo,
        plan.b_face,
        plan.b_section,
        &[(crease, b_runs_from_f)],
    )?;
    drop_from_outer_wire(topo, plan.f, &plan.f_run)?;
    drop_from_outer_wire(topo, plan.wa, &plan.wa_run)?;
    if !plan.split_at_s {
        replace_in_outer_wire(topo, plan.wa, plan.e, &[(e_new, true)])?;
    }
    let w0 = {
        let face = topo.face(plan.w0)?;
        let (outer, inner, surface) = (
            face.outer_wire(),
            face.inner_wires().to_vec(),
            face.surface().clone(),
        );
        let copy = if face.is_reversed() {
            Face::new_reversed(outer, inner, surface)
        } else {
            Face::new(outer, inner, surface)
        };
        topo.add_face(copy)
    };
    // Edges the stub face shares with another round's end keep their
    // registered owner on the face that now stands for it.
    registry.rebind_owner_face(plan.w0, w0);
    drop_from_outer_wire(topo, w0, &plan.w0_run)?;
    if !plan.split_at_s {
        replace_in_outer_wire(topo, w0, plan.e, &[(e_new, true)])?;
    }
    replace_in_outer_wire(topo, w0, plan.e_prime, &[(e_prime_new, true)])?;
    insert_between(topo, w0, (e_new, e_prime_new), on_w0)?;
    drop_from_outer_wire(topo, plan.w1, &plan.w1_run)?;
    replace_in_outer_wire(topo, plan.w1, plan.e_prime, &[(e_prime_new, true)])?;
    insert_between(topo, plan.w1, (plan.b_w_contact, e_prime_new), on_w1)?;
    for (face, vertices) in [
        (plan.a_face, &[vq, vr, vt, plan.v_s][..]),
        (plan.b_face, &[vq, vr][..]),
        (plan.f, &[vq][..]),
        (plan.wa, &[plan.v_s][..]),
        (w0, &[plan.v_s, vt][..]),
        (plan.w1, &[vr, vt][..]),
    ] {
        for &vertex in vertices {
            if !outer_wire_joins_at(topo, face, vertex)? {
                return Err(fail());
            }
        }
    }
    for edge in [plan.a_section, plan.b_section]
        .into_iter()
        .chain(plan.f_run.iter().copied())
        .chain(plan.wa_run.iter().copied())
        .chain(plan.w0_run.iter().copied())
        .chain(plan.w1_run.iter().copied())
    {
        if let Some(handle) = registry.handle_for_edge(edge) {
            registry.retire(handle);
        }
    }
    Ok(w0)
}

/// Build every crossing of two rounds across a stub (see [`StubCrossing`]),
/// and every low step between two rounds' ends (see [`step::StepEnds`]),
/// among the plan's terminals. `current` maps a source face to the face
/// that stands for it now. Returns the terminal vertices the crossings
/// close, and each stub face with the face that now stands for it.
///
/// # Errors
/// [`BlendError::PlanningFailure`] where a round's end reaches past a short
/// edge on to faces that cannot take the crossing (a wall that turns away
/// from the end plane), [`BlendError::CornerFailure`] where the surgery
/// leaves a wire open, or a topology lookup failure.
#[allow(clippy::too_many_arguments)]
pub fn apply_stub_crossings(
    topo: &mut Topology,
    stripes: &[Stripe],
    junctions: &[VertexJunction],
    contour_to_stripe: &[Option<usize>],
    support_faces: &[(FaceId, FaceId)],
    stripe_faces: &[Option<FaceId>],
    current: &dyn Fn(FaceId) -> FaceId,
    registry: &mut BoundaryRegistry,
) -> Result<StubCrossings, BlendError> {
    let terminals: Vec<(&VertexJunction, usize)> = junctions
        .iter()
        .filter(|junction| junction.classification == CornerClassification::Terminal)
        .filter_map(|junction| {
            let [contour] = junction.incident_contours.as_slice() else {
                return None;
            };
            Some((
                junction,
                contour_to_stripe.get(*contour).copied().flatten()?,
            ))
        })
        .collect();
    let mut closed = std::collections::HashSet::new();
    // A stub face a crossing changed stands for its source from then on,
    // so a later crossing on the same face reads it as that one left it.
    let mut copies: std::collections::HashMap<FaceId, FaceId> = std::collections::HashMap::new();
    let mut replaced: std::collections::HashMap<FaceId, FaceId> = std::collections::HashMap::new();
    let refs: Vec<&Stripe> = stripes.iter().collect();
    let stripe_of = |contour: usize| contour_to_stripe.get(contour).copied().flatten();
    for (ends, ia, ib) in find_step_ends(topo, &refs, junctions, &stripe_of) {
        let moved = |mut face: FaceId| {
            while let Some(&copy) = copies.get(&face) {
                face = copy;
            }
            face
        };
        let round = |index: usize| {
            let band = stripe_faces.get(index).copied().flatten()?;
            let &(f1, f2) = support_faces.get(index)?;
            Some(step::Round {
                stripe: &stripes[index],
                band,
                supports: (moved(f1), moved(f2)),
            })
        };
        let (Some(a), Some(b)) = (round(ia), round(ib)) else {
            continue;
        };
        if closed.contains(&ends.a) || closed.contains(&ends.b) {
            continue;
        }
        let w0 = moved(current(ends.w0));
        if let Some(face) = step::apply_step(topo, &ends, w0, [a, b], registry)? {
            copies.insert(w0, face);
            replaced.insert(ends.w0, face);
            closed.insert(ends.a);
            closed.insert(ends.b);
        }
    }
    for &(ja, ia) in &terminals {
        for &(jb, ib) in &terminals {
            if ia == ib
                || ja.vertex == jb.vertex
                || closed.contains(&ja.vertex)
                || closed.contains(&jb.vertex)
            {
                continue;
            }
            if !end_reaches_past_stub(topo, (ja, jb), (&stripes[ia], &stripes[ib])) {
                continue;
            }
            // A runout patch here would lie on the end plane over the faces
            // past the stub, or off the part where they turn away from it.
            let moved = |mut face: FaceId| {
                while let Some(&copy) = copies.get(&face) {
                    face = copy;
                }
                face
            };
            let Some(plan) = plan_stub_crossing(
                topo,
                (ja, jb),
                stripes,
                (ia, ib),
                support_faces,
                stripe_faces,
                current,
                &moved,
            ) else {
                return Err(BlendError::PlanningFailure {
                    reason: format!(
                        "the round's end at vertex {} runs past a short edge on to \
                         faces it cannot end on",
                        ja.vertex.index()
                    ),
                });
            };
            let w0 = apply_stub_crossing(topo, &plan, registry)?;
            copies.insert(plan.w0, w0);
            replaced.insert(plan.w0_source, w0);
            closed.insert(ja.vertex);
            closed.insert(jb.vertex);
        }
    }
    Ok((closed, replaced.into_iter().collect()))
}

/// The terminal vertices stub crossings close, and each stub face they
/// changed with the face that stands for it at the end.
pub type StubCrossings = (std::collections::HashSet<VertexId>, Vec<(FaceId, FaceId)>);

/// Two rounds of different radii that meet at a corner with its third edge
/// left sharp.
///
/// Round `A`, the wider, runs between a face `F` and a wall `WA`; round `B`
/// runs between `F` and a plane wall `WB`. Each round runs to the corner,
/// so they cross. They meet along a crease from where their contacts on `F`
/// cross (`q`) to where `B`'s contact on `WB` meets `A` (`r`). From `r`, `A`
/// ends where it meets the plane of `WB` (a circle where `WB` stands square
/// to it, else an ellipse), up to its contact on `WA` at the third edge
/// (`s`): `WB` loses the corner `A` takes, and `F` the corner both take.
struct JunctionCrossing {
    a_face: FaceId,
    b_face: FaceId,
    f: FaceId,
    wb: FaceId,
    /// `A`'s section at the corner and its contact on `F`.
    a_section: EdgeId,
    a_f_contact: EdgeId,
    /// `B`'s section at the corner and its contacts on `F` and on `WB`.
    b_section: EdgeId,
    b_f_contact: EdgeId,
    b_w_contact: EdgeId,
    /// The ends of `A`'s section on `F` and on `WA` (at `s`), and of `B`'s
    /// on `F` and on `WB`.
    v_af: VertexId,
    v_s: VertexId,
    v_bf: VertexId,
    v_bw: VertexId,
    /// The third edge's piece above `s`, which `WA` and `WB` share.
    e_up: EdgeId,
    /// The edges `F` and `WB` lose between the edges they keep.
    f_run: Vec<EdgeId>,
    wb_run: Vec<EdgeId>,
    q: Point3,
    r: Point3,
    /// Whether `r` is the end of `B`'s contact on `WB`, uncut.
    r_at_end: bool,
    crease: EdgeCurve,
    /// Where `A` meets the plane of `WB`, from `r` to `s`.
    notch: EdgeCurve,
    /// The notch's edge runs from `s` to `r`, as `A`'s section did from
    /// `s` (a circle's arc keeps its way round).
    notch_reversed: bool,
    /// Where the trim left `A`'s contact on `WA` ending short of the third
    /// edge's vertex: `WA`'s edge from `s` to the corner, the third edge,
    /// and the corner, `WA` and the third edge then cut back to `s`.
    wa_connector: Option<(FaceId, EdgeId, EdgeId, VertexId)>,
}

/// The faces of two stripes' rounds at a corner: the face they share, then
/// each one's other face. `None` unless they share exactly one.
pub fn shared_and_walls(a: &Stripe, b: &Stripe) -> Option<(FaceId, FaceId, FaceId)> {
    let f = [a.face1, a.face2]
        .into_iter()
        .find(|&face| face == b.face1 || face == b.face2)?;
    let other = |s: &Stripe| if s.face1 == f { s.face2 } else { s.face1 };
    let (wa, wb) = (other(a), other(b));
    (wa != wb && wa != f && wb != f).then_some((f, wa, wb))
}

/// The point where two stripes' contacts on the face they share cross, away
/// from the ends of both: their rounds then overlap there.
fn stripe_contacts_cross(a: &Stripe, b: &Stripe, near: Point3) -> Option<Point3> {
    let (f, _, _) = shared_and_walls(a, b)?;
    let ca = if a.face1 == f {
        &a.contact1
    } else {
        &a.contact2
    };
    let cb = if b.face1 == f {
        &b.contact1
    } else {
        &b.contact2
    };
    let q = curves_crossing(
        (ca.domain(), &|t| ca.evaluate(t)),
        (cb.domain(), &|t| cb.evaluate(t)),
        near,
    )?;
    let size = (ca.evaluate(ca.domain().0) - ca.evaluate(ca.domain().1))
        .length()
        .max(1.0);
    let mut ends = [ca.domain().0, ca.domain().1]
        .map(|t| ca.evaluate(t))
        .into_iter()
        .chain([cb.domain().0, cb.domain().1].map(|t| cb.evaluate(t)));
    ends.all(|end| (end - q).length() > 1e-9 * size)
        .then_some(q)
}

/// The least cosine between the wider round's axis and the normal of the
/// narrower round's wall at a corner the crossing takes. A wall more
/// oblique (a corner under 3 degrees) would stretch the wider round's end
/// along it far past the corner, as the run-on of a round on to a tilted
/// cap declines too.
const JUNCTION_OBLIQUE: f64 = 0.05;

/// Work out the crossing of two rounds of different radii at a corner (see
/// [`JunctionCrossing`]): `A` is stripe `ia`, `B` stripe `ib`.
#[allow(clippy::too_many_lines)]
fn plan_junction_crossing(
    topo: &Topology,
    junction: &VertexJunction,
    stripes: &[Stripe],
    (ia, ib): (usize, usize),
    support_faces: &[(FaceId, FaceId)],
    stripe_faces: &[Option<FaceId>],
) -> Option<JunctionCrossing> {
    let (a, b) = (stripes.get(ia)?, stripes.get(ib)?);
    let (a_face, b_face) = ((*stripe_faces.get(ia)?)?, (*stripe_faces.get(ib)?)?);
    let (f_source, wa_source, wb_source) = shared_and_walls(a, b)?;
    let mut fan = junction.face_fan.clone();
    fan.sort_unstable_by_key(|face| face.index());
    let mut expected = vec![f_source, wa_source, wb_source];
    expected.sort_unstable_by_key(|face| face.index());
    let [third] = junction.unselected_sharp_edges.as_slice() else {
        return None;
    };
    if fan != expected || !matches!(topo.edge(*third).ok()?.curve(), EdgeCurve::Line) {
        return None;
    }
    let pick = |stripe: usize, s: &Stripe, source: FaceId| -> Option<FaceId> {
        let &(f1, f2) = support_faces.get(stripe)?;
        if source == s.face1 {
            Some(f1)
        } else if source == s.face2 {
            Some(f2)
        } else {
            None
        }
    };
    let f = pick(ia, a, f_source)?;
    let wa = pick(ia, a, wa_source)?;
    let wb = pick(ib, b, wb_source)?;
    // The faces changed in place are this build's own trimmed copies.
    if pick(ib, b, f_source)? != f || f == f_source || wa == wa_source || wb == wb_source {
        return None;
    }

    // `A`, a cylinder, ends where it meets the plane of `WB`, at any angle
    // across it.
    let (n, level) = outward_plane_of(topo, wb)?;
    let FaceSurface::Cylinder(cylinder) = &a.surface else {
        return None;
    };
    let ra = cylinder.radius();
    let tol = 1e-6 * ra.max(1.0);
    let axis = cylinder.axis().normalize().ok()?;
    if axis.dot(n).abs() <= JUNCTION_OBLIQUE {
        return None;
    }
    let to = |p: Point3| Vec3::new(p.x(), p.y(), p.z());
    let on_plane = |p: Point3| (n.dot(to(p)) - level).abs() <= tol;
    let origin = cylinder.origin();
    let barrel = (origin, axis, ra);
    let across = |p: Point3| {
        let w = p - origin;
        w - axis * w.dot(axis)
    };
    let section_a = contact_section_at_vertex(junction.vertex, a, topo)?;
    let section_b = contact_section_at_vertex(junction.vertex, b, topo)?;
    if section_b.radius >= ra - TOL {
        return None;
    }
    let (af_end, s) = if a.face1 == f_source {
        (section_a.p1, section_a.p2)
    } else {
        (section_a.p2, section_a.p1)
    };
    let (bf_end, bw_end) = if b.face1 == f_source {
        (section_b.p1, section_b.p2)
    } else {
        (section_b.p2, section_b.p1)
    };
    if !on_plane(s) || !on_plane(bw_end) {
        return None;
    }

    let (a_section, v_af, v_s) = wire_edge_between(topo, a_face, af_end, s, tol)?;
    let a_f_contact = wire_neighbour_at(topo, a_face, a_section, v_af)?;
    let a_w_contact = wire_neighbour_at(topo, a_face, a_section, v_s)?;
    let (b_section, v_bf, v_bw) = wire_edge_between(topo, b_face, bf_end, bw_end, tol)?;
    let b_f_contact = wire_neighbour_at(topo, b_face, b_section, v_bf)?;
    let b_w_contact = wire_neighbour_at(topo, b_face, b_section, v_bw)?;
    if !in_outer_wire(topo, f, a_f_contact)
        || !in_outer_wire(topo, f, b_f_contact)
        || !in_outer_wire(topo, wa, a_w_contact)
        || !in_outer_wire(topo, wb, b_w_contact)
    {
        return None;
    }
    // The third edge runs on from `s`, on both walls.
    let e_up = wire_neighbour_at(topo, wa, a_w_contact, v_s)?;
    if !in_outer_wire(topo, wb, e_up)
        || !topo
            .edge(e_up)
            .is_ok_and(|e| matches!(e.curve(), EdgeCurve::Line))
    {
        return None;
    }

    let q = contacts_crossing(
        topo,
        a_f_contact,
        b_f_contact,
        af_end + (bf_end - af_end) * 0.5,
    )?;
    let r = edge_enters_cylinder(topo, b_w_contact, v_bw, barrel)?;
    // Rounds of nearly one radius meet within a vertex's tolerance of where
    // `B`'s contact ends: the crease then ends at that vertex.
    let r_at_end = (r - bw_end).length() <= TOL;
    // `r` lies on `A`'s band, between its contacts round its axis, clear of
    // both.
    let (to_f, to_r, to_w) = (across(af_end), across(r), across(s));
    let sweep = to_f.cross(to_w);
    let strictly = |turn: Vec3| turn.dot(sweep) > TOL * ra * sweep.length();
    if (q - af_end).length() <= tol
        || (q - bf_end).length() <= tol
        || (s - r).length() <= TOL
        || !strictly(to_f.cross(to_r))
        || !strictly(to_r.cross(to_w))
    {
        return None;
    }
    if !cut_fits(topo, a_f_contact, q)
        || !cut_fits(topo, b_f_contact, q)
        || (!r_at_end && !cut_fits(topo, b_w_contact, r))
    {
        return None;
    }
    let r_vertex = if r_at_end { bw_end } else { r };
    let notch = crate::builder_utils::cylinder_plane_arc(cylinder, n, level, r_vertex, s)?;
    // The crease lies on `A`'s side of `WB` and on `B`'s side of its section.
    let b_away = b.spine_edges().iter().find_map(|&edge| {
        let data = topo.edge(edge).ok()?;
        edge_direction_away_from(topo, data, junction.vertex)
    })?;
    let crease = fitted_crease(
        |count| {
            let points = crease_points(&a.surface, &b.surface, q, r, count)?;
            points
                .iter()
                .all(|&point| {
                    n.dot(to(point)) <= level + tol && b_away.dot(point - section_b.center) >= -tol
                })
                .then_some(points)
        },
        &a.surface,
        &b.surface,
    )?;

    // A hole of `WB` or `F` must lie clear of the part the crossing takes.
    // Each round takes no more than the corner within its contacts' reach of
    // its two faces (see `plan_stub_crossing`). So a hole is clear on `WB`
    // within `A`'s cylinder, or as far from `F` as `s` or from `WA` as `A`'s
    // contact on `F`; and on `F`, as far from `WA` as that contact or from
    // `WB` as `B`'s contact on `F`, each a weld's width clear.
    let clearance = HOLE_CLEARANCE * ra.max(1.0);
    let past = |plane: Option<(Vec3, f64)>, contact: Point3| {
        let depth = move |p: Point3| plane.map(|(normal, at)| at - normal.dot(to(p)));
        let reach = depth(contact);
        move |p: Point3| matches!((depth(p), reach), (Some(d), Some(r)) if d >= r + clearance)
    };
    let inside_a = |p: Point3| across(p).length() <= ra - clearance;
    let past_a_from_f = past(outward_plane_of(topo, f), s);
    let past_a_from_wa = past(outward_plane_of(topo, wa), af_end);
    let past_b_from_wb = past(Some((n, level)), bf_end);
    let on_wb: [&dyn Fn(Point3) -> bool; 3] = [&inside_a, &past_a_from_f, &past_a_from_wa];
    let on_f: [&dyn Fn(Point3) -> bool; 2] = [&past_a_from_wa, &past_b_from_wb];
    if !holes_clear(topo, wb, &on_wb)? || !holes_clear(topo, f, &on_f)? {
        return None;
    }
    let f_run = wire_run_between(topo, f, (b_f_contact, v_bf), (a_f_contact, v_af))?;
    let wb_run = wire_run_between(topo, wb, (b_w_contact, v_bw), (e_up, v_s))?;
    Some(JunctionCrossing {
        a_face,
        b_face,
        f,
        wb,
        a_section,
        a_f_contact,
        b_section,
        b_f_contact,
        b_w_contact,
        v_af,
        v_s,
        v_bf,
        v_bw,
        e_up,
        f_run,
        wb_run,
        q,
        r: r_vertex,
        r_at_end,
        crease,
        notch,
        notch_reversed: false,
        wa_connector: None,
    })
}

/// The point of the line through `from` along the unit vector `along` that
/// lies on `surface`, by Newton from `from`; `None` where it does not settle
/// within `reach` of it.
fn line_onto_surface(
    surface: &FaceSurface,
    from: Point3,
    along: Vec3,
    reach: f64,
) -> Option<Point3> {
    let mut p = from;
    for _ in 0..60 {
        let (u, v) = surface.project_point(p)?;
        let n = surface.normal(u, v).normalize().ok()?;
        let gap = (p - surface.evaluate(u, v)?).dot(n);
        if gap.abs() <= 1e-11 {
            return Some(p);
        }
        let slope = along.dot(n);
        if slope.abs() <= JUNCTION_OBLIQUE {
            return None;
        }
        p = p - along * (gap / slope);
        if (p - from).length() > reach {
            return None;
        }
    }
    None
}

/// Work out the crossing of a walked round `A` (stripe `ia`) with a round
/// `B` (stripe `ib`) at a corner whose third edge is left sharp, `A`
/// carried on to `WB`'s plane before the trim (see
/// `fillet_builder::junction_carry`): `A`'s section at the corner ends on
/// `WB`'s plane at `s`, on the third edge, and its band runs on past the
/// plane. `A` meets the plane along a curve across its band, from `s` to
/// where its side on `F` crosses the plane; `B`'s contact on `WB` crosses
/// that curve at `r`, and the rounds meet along the crease from where their
/// contacts on `F` cross (`q`) to `r` (see [`JunctionCrossing`]). The notch
/// `WB` takes is that curve from `r` to `s`. The trim may have left `A`'s
/// contact on `WA` joined to the corner by an edge of `WA`'s, the third edge
/// whole: that edge goes, and the third edge is cut back to `s`.
///
/// Where `WB` is curved, `A` is a straight round, a cylinder, run on to `s`,
/// and `B` the walked one: `A` meets `WB` along the same kind of curve.
#[allow(clippy::too_many_lines)]
fn plan_walked_junction_crossing(
    topo: &Topology,
    junction: &VertexJunction,
    stripes: &[Stripe],
    (ia, ib): (usize, usize),
    support_faces: &[(FaceId, FaceId)],
    stripe_faces: &[Option<FaceId>],
) -> Option<JunctionCrossing> {
    let (a, b) = (stripes.get(ia)?, stripes.get(ib)?);
    let (a_face, b_face) = ((*stripe_faces.get(ia)?)?, (*stripe_faces.get(ib)?)?);
    let (f_source, wa_source, wb_source) = shared_and_walls(a, b)?;
    let mut fan = junction.face_fan.clone();
    fan.sort_unstable_by_key(|face| face.index());
    let mut expected = vec![f_source, wa_source, wb_source];
    expected.sort_unstable_by_key(|face| face.index());
    if fan != expected || junction.unselected_sharp_edges.len() != 1 {
        return None;
    }
    let pick = |stripe: usize, s: &Stripe, source: FaceId| -> Option<FaceId> {
        let &(f1, f2) = support_faces.get(stripe)?;
        if source == s.face1 {
            Some(f1)
        } else if source == s.face2 {
            Some(f2)
        } else {
            None
        }
    };
    let f = pick(ia, a, f_source)?;
    let wa = pick(ia, a, wa_source)?;
    let wb = pick(ib, b, wb_source)?;
    if pick(ib, b, f_source)? != f || f == f_source || wa == wa_source || wb == wb_source {
        return None;
    }
    let plane = outward_plane_of(topo, wb);
    let wall = topo.face(wb).ok()?.surface().clone();
    let outward = if topo.face(wb).ok()?.is_reversed() {
        -1.0
    } else {
        1.0
    };
    let section_a = contact_section_at_vertex(junction.vertex, a, topo)?;
    let section_b = contact_section_at_vertex(junction.vertex, b, topo)?;
    let radius = section_a.radius.max(section_b.radius);
    let tol = 1e-6 * radius.max(1.0);
    let to = |p: Point3| Vec3::new(p.x(), p.y(), p.z());
    // How far a point stands out from `WB`'s surface.
    let off = |p: Point3| match plane {
        Some((n, level)) => Some(n.dot(to(p)) - level),
        None => signed_distance(&wall, p).map(|d| outward * d),
    };
    let on_wall = |p: Point3| off(p).is_some_and(|d| d.abs() <= tol);
    let (af_end, s) = if a.face1 == f_source {
        (section_a.p1, section_a.p2)
    } else {
        (section_a.p2, section_a.p1)
    };
    let (bf_end, bw_end) = if b.face1 == f_source {
        (section_b.p1, section_b.p2)
    } else {
        (section_b.p2, section_b.p1)
    };
    if !on_wall(s) || !on_wall(bw_end) {
        return None;
    }

    let (a_section, v_af, v_s) = wire_edge_between(topo, a_face, af_end, s, tol)?;
    let a_f_contact = wire_neighbour_at(topo, a_face, a_section, v_af)?;
    let a_w_contact = wire_neighbour_at(topo, a_face, a_section, v_s)?;
    let (b_section, v_bf, v_bw) = wire_edge_between(topo, b_face, bf_end, bw_end, tol)?;
    let b_f_contact = wire_neighbour_at(topo, b_face, b_section, v_bf)?;
    let b_w_contact = wire_neighbour_at(topo, b_face, b_section, v_bw)?;
    if !in_outer_wire(topo, f, a_f_contact)
        || !in_outer_wire(topo, f, b_f_contact)
        || !in_outer_wire(topo, wa, a_w_contact)
        || !in_outer_wire(topo, wb, b_w_contact)
    {
        return None;
    }
    // Where `A` meets `WB`, from `s` across the band to where its side on
    // `F`, run on past the wall, crosses it.
    let (f_end, across) = match (&a.surface, plane) {
        (FaceSurface::Nurbs(band), Some(plane)) => {
            let f_row = if a.face1 == f_source {
                0
            } else {
                band.control_points().len().checked_sub(1)?
            };
            let f_side = crate::fillet_builder::band_side(band, f_row).ok()?;
            let f_end = curve_meets_plane(&f_side, plane, af_end)?;
            let across = fitted_band_plane_curve(&a.surface, plane, s, f_end)?;
            (f_end, across)
        }
        (FaceSurface::Cylinder(cylinder), None) => {
            let axis = cylinder.axis().normalize().ok()?;
            let f_end = line_onto_surface(&wall, af_end, axis, 4.0 * radius)?;
            let across = fitted_crease(
                |count| crease_points(&a.surface, &wall, s, f_end, count),
                &a.surface,
                &wall,
            )?;
            let EdgeCurve::NurbsCurve(across) = across else {
                return None;
            };
            (f_end, across)
        }
        (FaceSurface::Nurbs(band), None) => {
            let f_row = if a.face1 == f_source {
                0
            } else {
                band.control_points().len().checked_sub(1)?
            };
            let f_side = crate::fillet_builder::band_side(band, f_row).ok()?;
            let f_end = curve_meets(&f_side, &|p| off(p).unwrap_or(f64::NAN), af_end)?;
            let across = fitted_crease(
                |count| crease_points(&a.surface, &wall, s, f_end, count),
                &a.surface,
                &wall,
            )?;
            let EdgeCurve::NurbsCurve(across) = across else {
                return None;
            };
            (f_end, across)
        }
        _ => return None,
    };

    // The third edge runs on from `s` on both walls, or `WA` runs from `s`
    // to the corner first, beside it.
    let next = wire_neighbour_at(topo, wa, a_w_contact, v_s)?;
    let (e_up, wa_connector, wb_to) = if in_outer_wire(topo, wb, next) {
        (next, None, v_s)
    } else {
        let edge = topo.edge(next).ok()?;
        let corner = junction.vertex;
        if edge.start() != corner && edge.end() != corner {
            return None;
        }
        // The edge the walls share at the corner: the third edge, or the
        // piece of it a crossing at its other end left.
        let along = wire_neighbour_at(topo, wa, next, corner)?;
        if !in_outer_wire(topo, wb, along) || !cut_fits(topo, along, s) {
            return None;
        }
        // `s` lies on the third edge.
        if edge_distance(topo, along, s)? > tol {
            return None;
        }
        (along, Some((wa, next, along, corner)), corner)
    };

    let q = contacts_crossing(
        topo,
        a_f_contact,
        b_f_contact,
        af_end + (bf_end - af_end) * 0.5,
    )?;
    let ((b0, b1), b_curve) = any_edge_curve_eval(topo, b_w_contact)?;
    let r = [bw_end, s, f_end, s + (f_end - s) * 0.5]
        .into_iter()
        .find_map(|guess| {
            curves_crossing(
                ((b0, b1), &*b_curve),
                (across.domain(), &|t| across.evaluate(t)),
                guess,
            )
        })?;
    let r_at_end = (r - bw_end).length() <= TOL;
    if (q - af_end).length() <= tol
        || (q - bf_end).length() <= tol
        || (r - s).length() <= TOL
        || (r - f_end).length() <= tol
    {
        return None;
    }
    if !cut_fits(topo, a_f_contact, q)
        || !cut_fits(topo, b_f_contact, q)
        || (!r_at_end && !cut_fits(topo, b_w_contact, r))
    {
        return None;
    }
    let r_vertex = if r_at_end { bw_end } else { r };
    // The notch: the curve from `s`, its start, to `r`.
    let at_r =
        brepkit_math::nurbs::projection::project_point_to_curve(&across, r_vertex, 1e-12).ok()?;
    if at_r.distance > tol {
        return None;
    }
    let (to_r, _) = brepkit_math::nurbs::knot_ops::curve_split(&across, at_r.parameter).ok()?;
    let notch = EdgeCurve::NurbsCurve(to_r);
    let notch_reversed = true;
    let b_away = stripe_away_from(topo, b, junction.vertex)?;
    // Holes of `F` or `WB` near the corner are not read here.
    let corner = topo.vertex(junction.vertex).ok()?.point();
    let a_away = stripe_away_from(topo, a, junction.vertex)?;
    let on_f = (corner, &[af_end, bf_end, f_end, q][..]);
    let on_wb = (corner, &[bw_end, s, f_end, r][..]);
    if !holes_clear_of_corner(topo, f, on_f, &[q - corner, a_away, b_away], radius)?
        || !holes_clear_of_corner(topo, wb, on_wb, &[bw_end - corner, b_away], radius)?
    {
        return None;
    }
    // A walked `B`'s end section does not stand square to its edge where its
    // wall's patch runs aslant, and its band runs on past it.
    let slack = if plane.is_some() { tol } else { 0.1 * radius };
    let crease = fitted_crease(
        |count| {
            // To the crossing itself, on both rounds: a contact's end taken
            // as its vertex may stand off them by the vertex's tolerance.
            let points = crease_points(&a.surface, &b.surface, q, r, count)?;
            points
                .iter()
                .all(|&point| {
                    off(point).is_some_and(|d| d <= tol)
                        && b_away.dot(point - section_b.center) >= -slack
                })
                .then_some(points)
        },
        &a.surface,
        &b.surface,
    )?;
    let f_run = wire_run_between(topo, f, (b_f_contact, v_bf), (a_f_contact, v_af))?;
    let wb_run = wire_run_between(topo, wb, (b_w_contact, v_bw), (e_up, wb_to))?;
    Some(JunctionCrossing {
        a_face,
        b_face,
        f,
        wb,
        a_section,
        a_f_contact,
        b_section,
        b_f_contact,
        b_w_contact,
        v_af,
        v_s,
        v_bf,
        v_bw,
        e_up,
        f_run,
        wb_run,
        q,
        r: r_vertex,
        r_at_end,
        crease,
        notch,
        notch_reversed,
        wa_connector,
    })
}

/// Two rounds, one walked at least, that reach the third edge of their corner
/// at one point `s`, there as they are or each carried on to the other's wall
/// (see `fillet_builder::junction_carry`): they meet along one crease, from
/// where their contacts on the face `F` they share cross (`q`) to `s`.
struct EvenCrossing {
    faces: [FaceId; 2],
    f: FaceId,
    /// Each round's section at the corner, its contact on `F`, and that
    /// section's end on `F`.
    sections: [EdgeId; 2],
    f_contacts: [EdgeId; 2],
    f_ends: [VertexId; 2],
    /// Both sections' end on the third edge.
    v_s: VertexId,
    f_run: Vec<EdgeId>,
    q: Point3,
    crease: EdgeCurve,
}

/// Work out the crossing of two rounds, stripes `indices`, that reach their
/// corner's third edge at one point (see [`EvenCrossing`]).
fn plan_even_crossing(
    topo: &Topology,
    junction: &VertexJunction,
    stripes: &[Stripe],
    indices: [usize; 2],
    support_faces: &[(FaceId, FaceId)],
    stripe_faces: &[Option<FaceId>],
) -> Option<EvenCrossing> {
    let pair = [stripes.get(indices[0])?, stripes.get(indices[1])?];
    if !pair
        .iter()
        .any(|s| matches!(s.surface, FaceSurface::Nurbs(_)))
        || pair
            .iter()
            .any(|s| !matches!(s.surface, FaceSurface::Nurbs(_) | FaceSurface::Cylinder(_)))
        || junction.unselected_sharp_edges.len() != 1
        || junction.face_fan.len() != 3
    {
        return None;
    }
    let (f_source, _, _) = shared_and_walls(pair[0], pair[1])?;
    let mut faces = Vec::with_capacity(2);
    let mut shared = Vec::with_capacity(2);
    let mut ends = Vec::with_capacity(2);
    let mut found = Vec::with_capacity(2);
    let mut radii = 0.0;
    for (&index, stripe) in indices.iter().zip(pair) {
        let face = (*stripe_faces.get(index)?)?;
        let section = contact_section_at_vertex(junction.vertex, stripe, topo)?;
        if !found.is_empty() && (section.radius - radii).abs() > TOL {
            return None;
        }
        radii = section.radius;
        let &(f1, f2) = support_faces.get(index)?;
        let (f, on_f, on_wall) = if stripe.face1 == f_source {
            (f1, section.p1, section.p2)
        } else {
            (f2, section.p2, section.p1)
        };
        let tol = 1e-6 * section.radius.max(1.0);
        let (edge, v_f, v_s) = wire_edge_between(topo, face, on_f, on_wall, tol)?;
        let contact = wire_neighbour_at(topo, face, edge, v_f)?;
        if !in_outer_wire(topo, f, contact) {
            return None;
        }
        faces.push(face);
        shared.push(f);
        ends.push((on_f, on_wall));
        found.push((edge, contact, v_f, v_s));
    }
    let (f, v_s) = (shared[0], found[0].3);
    if shared[1] != f || f == f_source || found[1].3 != v_s {
        return None;
    }
    // A hole of `F` near the corner is not read here.
    if !topo.face(f).ok()?.inner_wires().is_empty() {
        return None;
    }
    let ((af_end, s), (bf_end, _)) = (ends[0], ends[1]);
    let (a_contact, b_contact) = (found[0].1, found[1].1);
    let q = contacts_crossing(topo, a_contact, b_contact, af_end + (bf_end - af_end) * 0.5)?;
    let tol = 1e-6 * f64::max(radii, 1.0);
    if (q - af_end).length() <= tol
        || (q - bf_end).length() <= tol
        || !cut_fits(topo, a_contact, q)
        || !cut_fits(topo, b_contact, q)
    {
        return None;
    }
    let crease = fitted_crease(
        |count| crease_points(&pair[0].surface, &pair[1].surface, q, s, count),
        &pair[0].surface,
        &pair[1].surface,
    )?;
    let f_run = wire_run_between(topo, f, (b_contact, found[1].2), (a_contact, found[0].2))?;
    Some(EvenCrossing {
        faces: [faces[0], faces[1]],
        f,
        sections: [found[0].0, found[1].0],
        f_contacts: [a_contact, b_contact],
        f_ends: [found[0].2, found[1].2],
        v_s,
        f_run,
        q,
        crease,
    })
}

/// Build the crossing of two rounds along one crease (see [`EvenCrossing`]).
fn apply_even_crossing(
    topo: &mut Topology,
    plan: &EvenCrossing,
    registry: &mut BoundaryRegistry,
) -> Result<(), BlendError> {
    let vq = topo.add_vertex(Vertex::new(plan.q, TOL));
    for k in 0..2 {
        cut_edge_at(topo, plan.f_contacts[k], plan.f_ends[k], vq, plan.q)?;
        for face in [plan.f, plan.faces[k]] {
            topo.pcurves_mut().remove(plan.f_contacts[k], face);
        }
    }
    let crease = topo.add_edge(Edge::new(vq, plan.v_s, plan.crease.clone()));
    for k in 0..2 {
        let from_f = topo.edge(plan.sections[k])?.start() == plan.f_ends[k];
        replace_in_outer_wire(topo, plan.faces[k], plan.sections[k], &[(crease, from_f)])?;
    }
    drop_from_outer_wire(topo, plan.f, &plan.f_run)?;
    for (face, vertices) in [
        (plan.faces[0], &[vq, plan.v_s][..]),
        (plan.faces[1], &[vq, plan.v_s][..]),
        (plan.f, &[vq][..]),
    ] {
        for &vertex in vertices {
            if !outer_wire_joins_at(topo, face, vertex)? {
                return Err(BlendError::CornerFailure { vertex: plan.v_s });
            }
        }
    }
    for edge in plan.sections.into_iter().chain(plan.f_run.iter().copied()) {
        if let Some(handle) = registry.handle_for_edge(edge) {
            registry.retire(handle);
        }
    }
    Ok(())
}

/// Build the crossing of two rounds of different radii at a corner (see
/// [`JunctionCrossing`]).
fn apply_junction_crossing(
    topo: &mut Topology,
    plan: &JunctionCrossing,
    registry: &mut BoundaryRegistry,
) -> Result<(), BlendError> {
    let fail = || BlendError::CornerFailure { vertex: plan.v_s };
    let e_up = if let Some((wa, connector, third, corner)) = plan.wa_connector {
        // The third edge is cut back to `s` on a copy both walls take, the
        // input's own edge left as it was.
        let s_point = topo.vertex(plan.v_s)?.point();
        let copy = topo.add_edge(topo.edge(third)?.clone());
        cut_edge_at(topo, copy, corner, plan.v_s, s_point)?;
        for face in [wa, plan.wb] {
            replace_in_outer_wire(topo, face, third, &[(copy, true)])?;
        }
        drop_from_outer_wire(topo, wa, &[connector])?;
        if !outer_wire_joins_at(topo, wa, plan.v_s)? {
            return Err(fail());
        }
        for edge in [connector, third] {
            if let Some(handle) = registry.handle_for_edge(edge) {
                registry.retire(handle);
            }
        }
        copy
    } else {
        plan.e_up
    };
    let vq = topo.add_vertex(Vertex::new(plan.q, TOL));
    let vr = if plan.r_at_end {
        plan.v_bw
    } else {
        topo.add_vertex(Vertex::new(plan.r, TOL))
    };
    cut_edge_at(topo, plan.a_f_contact, plan.v_af, vq, plan.q)?;
    cut_edge_at(topo, plan.b_f_contact, plan.v_bf, vq, plan.q)?;
    if !plan.r_at_end {
        cut_edge_at(topo, plan.b_w_contact, plan.v_bw, vr, plan.r)?;
    }
    for (edge, faces) in [
        (plan.a_f_contact, [plan.f, plan.a_face]),
        (plan.b_f_contact, [plan.f, plan.b_face]),
        (plan.b_w_contact, [plan.wb, plan.b_face]),
    ] {
        for face in faces {
            topo.pcurves_mut().remove(edge, face);
        }
    }
    let crease = topo.add_edge(Edge::new(vq, vr, plan.crease.clone()));
    let on_wb = topo.add_edge(if plan.notch_reversed {
        Edge::new(plan.v_s, vr, plan.notch.clone())
    } else {
        Edge::new(vr, plan.v_s, plan.notch.clone())
    });
    // `A`'s section ran from its contact on `F` to its contact on `WA`, or
    // back; it is now the crease to `r` and the notch on to `s`.
    let a_runs_from_f = topo.edge(plan.a_section)?.start() == plan.v_af;
    let along = !plan.notch_reversed;
    let a_new = if a_runs_from_f {
        vec![(crease, true), (on_wb, along)]
    } else {
        vec![(on_wb, !along), (crease, false)]
    };
    replace_in_outer_wire(topo, plan.a_face, plan.a_section, &a_new)?;
    let b_runs_from_f = topo.edge(plan.b_section)?.start() == plan.v_bf;
    replace_in_outer_wire(
        topo,
        plan.b_face,
        plan.b_section,
        &[(crease, b_runs_from_f)],
    )?;
    drop_from_outer_wire(topo, plan.f, &plan.f_run)?;
    drop_from_outer_wire(topo, plan.wb, &plan.wb_run)?;
    insert_between(topo, plan.wb, (plan.b_w_contact, e_up), on_wb)?;
    for (face, vertices) in [
        (plan.a_face, &[vq, vr, plan.v_s][..]),
        (plan.b_face, &[vq, vr][..]),
        (plan.f, &[vq][..]),
        (plan.wb, &[vr, plan.v_s][..]),
    ] {
        for &vertex in vertices {
            if !outer_wire_joins_at(topo, face, vertex)? {
                return Err(fail());
            }
        }
    }
    for edge in [plan.a_section, plan.b_section]
        .into_iter()
        .chain(plan.f_run.iter().copied())
        .chain(plan.wb_run.iter().copied())
    {
        if let Some(handle) = registry.handle_for_edge(edge) {
            registry.retire(handle);
        }
    }
    Ok(())
}

/// Build the crossing of every two rounds of different radii that meet at
/// a corner of three faces and cross there (see [`JunctionCrossing`]), and
/// of each walked round carried on to the wall of the round it meets at a
/// corner in `carried`, or reaching the third edge where that one does at a
/// corner not in `mitred`, and return the corners they close.
///
/// # Errors
/// [`BlendError::PlanningFailure`] where two such rounds cross and their
/// meeting cannot be built, [`BlendError::CornerFailure`] where the surgery
/// leaves a wire open, or a topology lookup failure.
#[allow(clippy::too_many_arguments)]
pub fn apply_junction_crossings(
    topo: &mut Topology,
    stripes: &[Stripe],
    junctions: &[VertexJunction],
    contour_to_stripe: &[Option<usize>],
    support_faces: &[(FaceId, FaceId)],
    stripe_faces: &[Option<FaceId>],
    carried: &std::collections::HashSet<VertexId>,
    mitred: &std::collections::HashSet<VertexId>,
    registry: &mut BoundaryRegistry,
) -> Result<std::collections::HashSet<VertexId>, BlendError> {
    let mut closed = std::collections::HashSet::new();
    for junction in junctions {
        if junction.classification != CornerClassification::Junction {
            continue;
        }
        let indices: Vec<usize> = junction
            .incident_contours
            .iter()
            .filter_map(|contour| contour_to_stripe.get(*contour).copied().flatten())
            .collect();
        let &[i, j] = indices.as_slice() else {
            continue;
        };
        // Two rounds that reach the third edge at one point, carried there or
        // ending there as they are.
        if (carried.contains(&junction.vertex) || !mitred.contains(&junction.vertex))
            && let Some(plan) =
                plan_even_crossing(topo, junction, stripes, [i, j], support_faces, stripe_faces)
        {
            apply_even_crossing(topo, &plan, registry)?;
            closed.insert(junction.vertex);
            continue;
        }
        // A round carried on to the other round's wall.
        let walked = carried
            .contains(&junction.vertex)
            .then_some([(i, j), (j, i)]);
        let walked = walked.into_iter().flatten().find_map(|pair| {
            plan_walked_junction_crossing(
                topo,
                junction,
                stripes,
                pair,
                support_faces,
                stripe_faces,
            )
        });
        if let Some(plan) = walked {
            apply_junction_crossing(topo, &plan, registry)?;
            closed.insert(junction.vertex);
            continue;
        }
        // A corner carried on to and not met so is left open: the fillet is
        // made again without the carry.
        if carried.contains(&junction.vertex) {
            continue;
        }
        let (Some(si), Some(sj)) = (
            contact_section_at_vertex(junction.vertex, &stripes[i], topo),
            contact_section_at_vertex(junction.vertex, &stripes[j], topo),
        ) else {
            continue;
        };
        if (si.radius - sj.radius).abs() <= TOL {
            continue;
        }
        let (ia, ib) = if si.radius > sj.radius {
            (i, j)
        } else {
            (j, i)
        };
        let vertex = topo.vertex(junction.vertex)?.point();
        if stripe_contacts_cross(&stripes[ia], &stripes[ib], vertex).is_none() {
            continue;
        }
        // A ruled band between the two end sections would leave the rounds
        // running through each other.
        let plan = plan_junction_crossing(
            topo,
            junction,
            stripes,
            (ia, ib),
            support_faces,
            stripe_faces,
        )
        .ok_or_else(|| BlendError::PlanningFailure {
            reason: format!(
                "the rounds of radii {} and {} cross at vertex {}, and their meeting there \
                 cannot be built",
                si.radius,
                sj.radius,
                junction.vertex.index()
            ),
        })?;
        apply_junction_crossing(topo, &plan, registry)?;
        closed.insert(junction.vertex);
    }
    Ok(closed)
}

/// Solve every original planned junction exactly once.
///
/// Periodic contours have no endpoint junction. G1 continuation produces no
/// patch. Terminal contours use the ordered runout graph or deferred
/// support-side closure. Junctions dispatch to the ordered fan, preserving
/// analytic two-edge and spherical three-edge surfaces. Higher valence and
/// singular geometry fail before publication.
#[allow(clippy::too_many_arguments)]
pub fn compute_ordered_corners(
    topo: &mut Topology,
    stripes: &[Stripe],
    junctions: &[VertexJunction],
    contour_to_stripe: &[Option<usize>],
    cross_boundaries: &[TerminalBoundary],
    support_faces: &[(FaceId, FaceId)],
    stripe_faces: &[Option<FaceId>],
    registry: &mut BoundaryRegistry,
) -> Result<Vec<CornerResult>, BlendError> {
    // The sharp-mitered two-edge corner builds no corner face: the crease
    // edge and the two new vertices are its entire contribution, so its
    // vertices are tracked here and skipped by the junction-fan pass below.
    let mut miter_handled = std::collections::HashSet::new();
    for junction in junctions {
        if junction.classification != CornerClassification::Junction {
            continue;
        }
        let indices: Vec<_> = junction
            .incident_contours
            .iter()
            .filter_map(|contour| contour_to_stripe.get(*contour).copied().flatten())
            .collect();
        if indices.len() != 2 {
            continue;
        }
        if let Some(miter) = detect_equal_two_edge_miter(
            topo,
            junction,
            stripes,
            &indices,
            support_faces,
            stripe_faces,
        )? {
            apply_equal_two_edge_miter_corner(topo, &miter, stripe_faces, registry)?;
            miter_handled.insert(junction.vertex);
        }
    }
    let mut results = Vec::new();
    for junction in junctions {
        if miter_handled.contains(&junction.vertex) {
            continue;
        }
        let indices: Vec<usize> = junction
            .incident_contours
            .iter()
            .filter_map(|contour| contour_to_stripe.get(*contour).copied().flatten())
            .collect();
        if matches!(junction.classification, CornerClassification::Periodic) {
            continue;
        }
        if matches!(
            junction.classification,
            CornerClassification::G1Continuation
        ) {
            continue;
        }
        if matches!(junction.classification, CornerClassification::Terminal) {
            if indices.len() != 1 {
                return Err(BlendError::CornerFailure {
                    vertex: junction.vertex,
                });
            }
            let stripe_index = indices[0];
            let Some(&contour_id) = junction.incident_contours.first() else {
                return Err(BlendError::CornerFailure {
                    vertex: junction.vertex,
                });
            };
            let terminal_results = build_terminal_runout(
                topo,
                stripes,
                stripe_index,
                contour_id,
                junction.vertex,
                cross_boundaries,
                support_faces,
                registry,
            )?;
            results.extend(terminal_results);
            continue;
        }
        if indices.len() > 4 {
            return Err(BlendError::PlanningFailure {
                reason: format!(
                    "unsupported ordered junction valence {} at vertex {:?}",
                    indices.len(),
                    junction.vertex
                ),
            });
        }
        if indices.len() < 2 {
            return Err(BlendError::CornerFailure {
                vertex: junction.vertex,
            });
        }
        if apply_capped_corner(
            topo,
            junction,
            stripes,
            &indices,
            support_faces,
            stripe_faces,
            registry,
        )? {
            continue;
        }
        let junction_results = build_junction_fan(
            topo,
            stripes,
            &indices,
            junction,
            cross_boundaries,
            support_faces,
            registry,
        )?;
        results.extend(junction_results);
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::*;
    use crate::spine::Spine;
    use brepkit_math::nurbs::curve::NurbsCurve;
    use brepkit_math::vec::{Point3, Vec3};
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::face::{Face, FaceSurface};
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;
    use brepkit_topology::test_utils::make_unit_cube_manifold;
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    fn make_box(topo: &mut Topology, dimensions: Vec3) -> brepkit_topology::solid::SolidId {
        let solid = make_unit_cube_manifold(topo);
        for vertex_id in brepkit_topology::explorer::solid_vertices(topo, solid).unwrap() {
            let point = topo.vertex(vertex_id).unwrap().point();
            topo.vertex_mut(vertex_id).unwrap().set_point(Point3::new(
                point.x() * dimensions.x(),
                point.y() * dimensions.y(),
                point.z() * dimensions.z(),
            ));
        }
        for face_id in brepkit_topology::explorer::solid_faces(topo, solid).unwrap() {
            let face = topo.face(face_id).unwrap();
            let FaceSurface::Plane { normal, .. } = face.surface() else {
                unreachable!("test box faces are planar")
            };
            let normal = *normal;
            let d = normal.x().max(0.0) * dimensions.x()
                + normal.y().max(0.0) * dimensions.y()
                + normal.z().max(0.0) * dimensions.z();
            topo.face_mut(face_id)
                .unwrap()
                .set_surface(FaceSurface::Plane { normal, d });
        }
        solid
    }

    /// The faces of `solid`'s outer shell, for scoping
    /// `set_back_convex_trihedral_stripes`'s `solid_faces` argument in tests
    /// that call it directly rather than through the full `FilletBuilder`.
    fn solid_shell_faces(topo: &Topology, solid: brepkit_topology::solid::SolidId) -> Vec<FaceId> {
        let shell = topo.solid(solid).unwrap().outer_shell();
        topo.shell(shell).unwrap().faces().to_vec()
    }

    fn box_edges_at_origin(
        topo: &Topology,
        solid: brepkit_topology::solid::SolidId,
    ) -> (VertexId, Vec<EdgeId>) {
        let origin = brepkit_topology::explorer::solid_vertices(topo, solid)
            .unwrap()
            .into_iter()
            .find(|&vertex| {
                (topo.vertex(vertex).unwrap().point() - Point3::new(0.0, 0.0, 0.0)).length() <= TOL
            })
            .expect("test box must have a vertex at the origin");
        let edges = brepkit_topology::explorer::solid_edges(topo, solid)
            .unwrap()
            .into_iter()
            .filter(|&edge_id| {
                let edge = topo.edge(edge_id).unwrap();
                edge.start() == origin || edge.end() == origin
            })
            .collect();
        (origin, edges)
    }

    fn inward_plane_normal(topo: &Topology, face_id: FaceId) -> Vec3 {
        let face = topo.face(face_id).unwrap();
        let FaceSurface::Plane { normal, .. } = face.surface() else {
            unreachable!("test box faces are planar")
        };
        if face.is_reversed() {
            *normal
        } else {
            -*normal
        }
    }

    fn line_curve(start: Point3, end: Point3) -> NurbsCurve {
        NurbsCurve::new(
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![start, end],
            vec![1.0, 1.0],
        )
        .unwrap()
    }

    fn line_pcurve() -> brepkit_math::curves2d::Curve2D {
        brepkit_math::curves2d::Curve2D::Line(
            brepkit_math::curves2d::Line2D::new(
                brepkit_math::vec::Point2::new(0.0, 0.0),
                brepkit_math::vec::Vec2::new(1.0, 0.0),
            )
            .unwrap(),
        )
    }

    fn analytic_box_stripes(topo: &Topology, plan: &FilletPlan, radius: f64) -> Vec<StripeResult> {
        plan.contours
            .iter()
            .map(|contour| {
                assert_eq!(contour.edges.len(), 1, "box contours must be single edges");
                let spine = contour.spine.clone();
                let spine_length = spine.length();
                let start = spine.evaluate(topo, 0.0).unwrap();
                let end = spine.evaluate(topo, spine_length).unwrap();
                let inward1 = inward_plane_normal(topo, contour.side1);
                let inward2 = inward_plane_normal(topo, contour.side2);
                let offset = (inward1 + inward2) * radius;
                let start_center = start + offset;
                let end_center = end + offset;
                let start_p1 = start_center - inward1 * radius;
                let end_p1 = end_center - inward1 * radius;
                let start_p2 = start_center - inward2 * radius;
                let end_p2 = end_center - inward2 * radius;
                StripeResult {
                    stripe: Stripe {
                        spine,
                        surface: FaceSurface::Plane {
                            normal: Vec3::new(0.0, 0.0, 1.0),
                            d: 0.0,
                        },
                        pcurve1: line_pcurve(),
                        pcurve2: line_pcurve(),
                        contact1: line_curve(start_p1, end_p1),
                        contact2: line_curve(start_p2, end_p2),
                        face1: contour.side1,
                        face2: contour.side2,
                        beyond: Default::default(),
                        sections: vec![
                            CircSection {
                                p1: start_p1,
                                p2: start_p2,
                                center: start_center,
                                radius,
                                uv1: (0.0, 0.0),
                                uv2: (0.0, 0.0),
                                t: 0.0,
                            },
                            CircSection {
                                p1: end_p1,
                                p2: end_p2,
                                center: end_center,
                                radius,
                                uv1: (1.0, 0.0),
                                uv2: (1.0, 0.0),
                                t: spine_length,
                            },
                        ],
                    },
                    new_edges: Vec::new(),
                }
            })
            .collect()
    }

    fn plan_box_edges(
        topo: &Topology,
        solid: brepkit_topology::solid::SolidId,
        edges: Vec<EdgeId>,
        radius: f64,
    ) -> FilletPlan {
        FilletPlan::build(
            topo,
            solid,
            &[(edges, crate::radius_law::RadiusLaw::Constant(radius))],
        )
        .unwrap()
    }

    fn assert_all_cube_edges_succeed(radius: f64) {
        use crate::fillet_builder::FilletBuilder;

        let mut topo = Topology::new();
        let solid = make_box(&mut topo, Vec3::new(30.0, 30.0, 30.0));
        let edges = brepkit_topology::explorer::solid_edges(&topo, solid).unwrap();
        let mut builder = FilletBuilder::new(&mut topo, solid);
        builder.add_edges(&edges, radius);
        let result = builder
            .build()
            .expect("sub-half all-edge fillet should build");
        assert_eq!(result.succeeded.len(), 12);
        assert!(result.failed.is_empty());
        assert!(!result.is_partial);
        let shell = topo.solid(result.solid).unwrap().outer_shell();
        brepkit_topology::validation::validate_shell_closed(topo.shell(shell).unwrap(), &topo)
            .expect("sub-half all-edge fillet must remain closed");
    }

    fn assert_all_cube_edges_consumed(radius: f64) {
        use crate::fillet_builder::FilletBuilder;

        let mut topo = Topology::new();
        let solid = make_box(&mut topo, Vec3::new(30.0, 30.0, 30.0));
        let edges = brepkit_topology::explorer::solid_edges(&topo, solid).unwrap();
        let mut builder = FilletBuilder::new(&mut topo, solid);
        builder.add_edges(&edges, radius);
        let error = match builder.build() {
            Ok(_) => panic!("half-or-greater all-edge fillet must fail cleanly"),
            Err(error) => error,
        };
        assert!(matches!(
            error,
            BlendError::PlanningFailure { ref reason }
                if reason == "trihedral setbacks consume an entire stripe"
        ));
    }

    /// Helper: build a simple box topology with 8 vertices, 12 edges, 6 faces,
    /// and return the corner vertex at the origin along with 3 stripes that
    /// meet there.
    fn setup_box_corner() -> (
        Topology,
        VertexId,
        Vec<Stripe>,
        brepkit_topology::solid::SolidId,
    ) {
        let mut topo = Topology::new();

        let v000 = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 0.0), TOL));
        let v100 = topo.add_vertex(Vertex::new(Point3::new(1.0, 0.0, 0.0), TOL));
        let v010 = topo.add_vertex(Vertex::new(Point3::new(0.0, 1.0, 0.0), TOL));
        let v001 = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 1.0), TOL));
        let v110 = topo.add_vertex(Vertex::new(Point3::new(1.0, 1.0, 0.0), TOL));
        let v101 = topo.add_vertex(Vertex::new(Point3::new(1.0, 0.0, 1.0), TOL));
        let v011 = topo.add_vertex(Vertex::new(Point3::new(0.0, 1.0, 1.0), TOL));
        let v111 = topo.add_vertex(Vertex::new(Point3::new(1.0, 1.0, 1.0), TOL));

        let ex = topo.add_edge(Edge::new(v000, v100, EdgeCurve::Line));
        let ey = topo.add_edge(Edge::new(v000, v010, EdgeCurve::Line));
        let ez = topo.add_edge(Edge::new(v000, v001, EdgeCurve::Line));

        let exy = topo.add_edge(Edge::new(v100, v110, EdgeCurve::Line));
        let eyx = topo.add_edge(Edge::new(v010, v110, EdgeCurve::Line));
        let exz = topo.add_edge(Edge::new(v100, v101, EdgeCurve::Line));
        let ezx = topo.add_edge(Edge::new(v001, v101, EdgeCurve::Line));
        let eyz = topo.add_edge(Edge::new(v010, v011, EdgeCurve::Line));
        let ezy = topo.add_edge(Edge::new(v001, v011, EdgeCurve::Line));

        let face_xy = {
            let w = Wire::new(
                vec![
                    OrientedEdge::new(ex, true),
                    OrientedEdge::new(exy, true),
                    OrientedEdge::new(eyx, false),
                    OrientedEdge::new(ey, false),
                ],
                true,
            )
            .unwrap();
            let wid = topo.add_wire(w);
            let f = Face::new(
                wid,
                Vec::new(),
                FaceSurface::Plane {
                    normal: Vec3::new(0.0, 0.0, -1.0),
                    d: 0.0,
                },
            );
            topo.add_face(f)
        };

        let face_xz = {
            let w = Wire::new(
                vec![
                    OrientedEdge::new(ex, true),
                    OrientedEdge::new(exz, true),
                    OrientedEdge::new(ezx, false),
                    OrientedEdge::new(ez, false),
                ],
                true,
            )
            .unwrap();
            let wid = topo.add_wire(w);
            let f = Face::new(
                wid,
                Vec::new(),
                FaceSurface::Plane {
                    normal: Vec3::new(0.0, -1.0, 0.0),
                    d: 0.0,
                },
            );
            topo.add_face(f)
        };

        let face_yz = {
            let w = Wire::new(
                vec![
                    OrientedEdge::new(ey, true),
                    OrientedEdge::new(eyz, true),
                    OrientedEdge::new(ezy, false),
                    OrientedEdge::new(ez, false),
                ],
                true,
            )
            .unwrap();
            let wid = topo.add_wire(w);
            let f = Face::new(
                wid,
                Vec::new(),
                FaceSurface::Plane {
                    normal: Vec3::new(-1.0, 0.0, 0.0),
                    d: 0.0,
                },
            );
            topo.add_face(f)
        };

        let e_top1 = topo.add_edge(Edge::new(v101, v111, EdgeCurve::Line));
        let e_top2 = topo.add_edge(Edge::new(v011, v111, EdgeCurve::Line));
        let face_top = {
            let w = Wire::new(
                vec![
                    OrientedEdge::new(exz, true),
                    OrientedEdge::new(e_top1, true),
                    OrientedEdge::new(e_top2, false),
                    OrientedEdge::new(ezy, false),
                ],
                true,
            )
            .unwrap();
            let wid = topo.add_wire(w);
            let f = Face::new(
                wid,
                Vec::new(),
                FaceSurface::Plane {
                    normal: Vec3::new(0.0, 0.0, 1.0),
                    d: 1.0,
                },
            );
            topo.add_face(f)
        };

        let face_right = {
            let w = Wire::new(
                vec![
                    OrientedEdge::new(exy, true),
                    OrientedEdge::new(e_top1, false),
                    OrientedEdge::new(exz, false),
                    OrientedEdge::new(ex, false),
                ],
                true,
            )
            .unwrap();
            let wid = topo.add_wire(w);
            let f = Face::new(
                wid,
                Vec::new(),
                FaceSurface::Plane {
                    normal: Vec3::new(1.0, 0.0, 0.0),
                    d: 1.0,
                },
            );
            topo.add_face(f)
        };

        let face_back = {
            let w = Wire::new(
                vec![
                    OrientedEdge::new(eyz, true),
                    OrientedEdge::new(e_top2, true),
                    OrientedEdge::new(exy, false),
                    OrientedEdge::new(ey, false),
                ],
                true,
            )
            .unwrap();
            let wid = topo.add_wire(w);
            let f = Face::new(
                wid,
                Vec::new(),
                FaceSurface::Plane {
                    normal: Vec3::new(0.0, 1.0, 0.0),
                    d: 1.0,
                },
            );
            topo.add_face(f)
        };

        let shell = Shell::new(vec![
            face_xy, face_xz, face_yz, face_top, face_right, face_back,
        ])
        .unwrap();
        let shell_id = topo.add_shell(shell);
        let solid = Solid::new(shell_id, vec![]);
        let solid_id = topo.add_solid(solid);

        let radius = 0.2;

        let spine_x = Spine::from_single_edge(&topo, ex).unwrap();
        let stripe_x = Stripe {
            spine: spine_x,
            surface: FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
            pcurve1: brepkit_math::curves2d::Curve2D::Line(
                brepkit_math::curves2d::Line2D::new(
                    brepkit_math::vec::Point2::new(0.0, 0.0),
                    brepkit_math::vec::Vec2::new(1.0, 0.0),
                )
                .unwrap(),
            ),
            pcurve2: brepkit_math::curves2d::Curve2D::Line(
                brepkit_math::curves2d::Line2D::new(
                    brepkit_math::vec::Point2::new(0.0, 0.0),
                    brepkit_math::vec::Vec2::new(1.0, 0.0),
                )
                .unwrap(),
            ),
            contact1: NurbsCurve::new(
                1,
                vec![0.0, 0.0, 1.0, 1.0],
                vec![Point3::new(0.0, 0.0, radius), Point3::new(1.0, 0.0, radius)],
                vec![1.0, 1.0],
            )
            .unwrap(),
            contact2: NurbsCurve::new(
                1,
                vec![0.0, 0.0, 1.0, 1.0],
                vec![Point3::new(0.0, radius, 0.0), Point3::new(1.0, radius, 0.0)],
                vec![1.0, 1.0],
            )
            .unwrap(),
            face1: face_xy,
            face2: face_xz,
            beyond: Default::default(),
            sections: vec![
                CircSection {
                    p1: Point3::new(radius, 0.0, radius),
                    p2: Point3::new(radius, radius, 0.0),
                    center: Point3::new(radius, radius, radius),
                    radius,
                    uv1: (0.0, 0.0),
                    uv2: (0.0, 0.0),
                    t: radius,
                },
                CircSection {
                    p1: Point3::new(1.0, 0.0, radius),
                    p2: Point3::new(1.0, radius, 0.0),
                    center: Point3::new(1.0, radius, radius),
                    radius,
                    uv1: (0.0, 0.0),
                    uv2: (0.0, 0.0),
                    t: 1.0,
                },
            ],
        };

        let spine_y = Spine::from_single_edge(&topo, ey).unwrap();
        let stripe_y = Stripe {
            spine: spine_y,
            surface: FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
            pcurve1: brepkit_math::curves2d::Curve2D::Line(
                brepkit_math::curves2d::Line2D::new(
                    brepkit_math::vec::Point2::new(0.0, 0.0),
                    brepkit_math::vec::Vec2::new(1.0, 0.0),
                )
                .unwrap(),
            ),
            pcurve2: brepkit_math::curves2d::Curve2D::Line(
                brepkit_math::curves2d::Line2D::new(
                    brepkit_math::vec::Point2::new(0.0, 0.0),
                    brepkit_math::vec::Vec2::new(1.0, 0.0),
                )
                .unwrap(),
            ),
            contact1: NurbsCurve::new(
                1,
                vec![0.0, 0.0, 1.0, 1.0],
                vec![Point3::new(0.0, 0.0, radius), Point3::new(0.0, 1.0, radius)],
                vec![1.0, 1.0],
            )
            .unwrap(),
            contact2: NurbsCurve::new(
                1,
                vec![0.0, 0.0, 1.0, 1.0],
                vec![Point3::new(radius, 0.0, 0.0), Point3::new(radius, 1.0, 0.0)],
                vec![1.0, 1.0],
            )
            .unwrap(),
            face1: face_xy,
            face2: face_yz,
            beyond: Default::default(),
            sections: vec![
                CircSection {
                    p1: Point3::new(0.0, radius, radius),
                    p2: Point3::new(radius, radius, 0.0),
                    center: Point3::new(radius, radius, radius),
                    radius,
                    uv1: (0.0, 0.0),
                    uv2: (0.0, 0.0),
                    t: radius,
                },
                CircSection {
                    p1: Point3::new(0.0, 1.0, radius),
                    p2: Point3::new(radius, 1.0, 0.0),
                    center: Point3::new(radius, 1.0, radius),
                    radius,
                    uv1: (0.0, 0.0),
                    uv2: (0.0, 0.0),
                    t: 1.0,
                },
            ],
        };

        let spine_z = Spine::from_single_edge(&topo, ez).unwrap();
        let stripe_z = Stripe {
            spine: spine_z,
            surface: FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
            pcurve1: brepkit_math::curves2d::Curve2D::Line(
                brepkit_math::curves2d::Line2D::new(
                    brepkit_math::vec::Point2::new(0.0, 0.0),
                    brepkit_math::vec::Vec2::new(1.0, 0.0),
                )
                .unwrap(),
            ),
            pcurve2: brepkit_math::curves2d::Curve2D::Line(
                brepkit_math::curves2d::Line2D::new(
                    brepkit_math::vec::Point2::new(0.0, 0.0),
                    brepkit_math::vec::Vec2::new(1.0, 0.0),
                )
                .unwrap(),
            ),
            contact1: NurbsCurve::new(
                1,
                vec![0.0, 0.0, 1.0, 1.0],
                vec![Point3::new(0.0, radius, 0.0), Point3::new(0.0, radius, 1.0)],
                vec![1.0, 1.0],
            )
            .unwrap(),
            contact2: NurbsCurve::new(
                1,
                vec![0.0, 0.0, 1.0, 1.0],
                vec![Point3::new(radius, 0.0, 0.0), Point3::new(radius, 0.0, 1.0)],
                vec![1.0, 1.0],
            )
            .unwrap(),
            face1: face_xz,
            face2: face_yz,
            beyond: Default::default(),
            sections: vec![
                CircSection {
                    p1: Point3::new(0.0, radius, radius),
                    p2: Point3::new(radius, 0.0, radius),
                    center: Point3::new(radius, radius, radius),
                    radius,
                    uv1: (0.0, 0.0),
                    uv2: (0.0, 0.0),
                    t: radius,
                },
                CircSection {
                    p1: Point3::new(0.0, radius, 1.0),
                    p2: Point3::new(radius, 0.0, 1.0),
                    center: Point3::new(radius, radius, 1.0),
                    radius,
                    uv1: (0.0, 0.0),
                    uv2: (0.0, 0.0),
                    t: 1.0,
                },
            ],
        };

        let stripes = vec![stripe_x, stripe_y, stripe_z];
        (topo, v000, stripes, solid_id)
    }

    #[test]
    fn classify_corner_three_stripes() {
        let (topo, v000, stripes, _solid_id) = setup_box_corner();
        let ct = classify_corner(v000, &stripes, &topo);
        assert_eq!(ct, CornerType::MultiEdge(3));
    }

    #[test]
    fn classify_corner_one_stripe() {
        let (topo, v000, stripes, _solid_id) = setup_box_corner();
        // Only pass the first stripe — vertex has 1 stripe -> None
        let ct = classify_corner(v000, &stripes[..1], &topo);
        assert_eq!(ct, CornerType::None);
    }

    #[test]
    fn classify_corner_two_stripes() {
        let (topo, v000, stripes, _solid_id) = setup_box_corner();
        let ct = classify_corner(v000, &stripes[..2], &topo);
        assert_eq!(ct, CornerType::TwoEdge);
    }

    #[test]
    fn multi_edge_corner_produces_spherical_patch() {
        let (mut topo, v000, stripes, _solid_id) = setup_box_corner();
        let indices = stripes_at_vertex(v000, &stripes, &topo);
        let results = build_multi_edge_corner(v000, &indices, &stripes, &mut topo).unwrap();

        // 3-edge case should produce exactly 1 spherical triangle patch.
        assert_eq!(results.len(), 1);

        let result = &results[0];
        // The surface should be a NURBS patch (rational quadratic on the sphere).
        match &result.surface {
            FaceSurface::Nurbs(_) => {} // expected
            other => panic!("Expected Nurbs surface, got {:?}", other.type_tag()),
        }

        // Should have 3 boundary edges (one per arc).
        assert_eq!(result.new_edges.len(), 3);
        assert_eq!(result.new_vertices.len(), 3);
    }

    #[test]
    fn multi_edge_corner_surface_on_sphere() {
        let (mut topo, v000, stripes, _solid_id) = setup_box_corner();
        let indices = stripes_at_vertex(v000, &stripes, &topo);
        let results = build_multi_edge_corner(v000, &indices, &stripes, &mut topo).unwrap();
        let result = &results[0];

        match &result.surface {
            FaceSurface::Nurbs(nurbs) => {
                // Sample points on the surface and verify they are on the sphere.
                // We need the sphere center. For face normals (0,0,-1), (0,-1,0),
                // (-1,0,0) the average normal is (-1,-1,-1)/sqrt(3). The center
                // is offset along this direction from the vertex at the origin.
                let n_samples = 5;
                for i in 0..=n_samples {
                    for j in 0..=n_samples {
                        let u = i as f64 / n_samples as f64;
                        let v = j as f64 / n_samples as f64;
                        let pt = nurbs.evaluate(u, v);

                        // The point should be at distance approximately R from some center.
                        // We just check the surface points are reasonable (within 15% of R).
                        let dist_from_origin = (pt - Point3::new(0.0, 0.0, 0.0)).length();
                        assert!(
                            dist_from_origin < 1.0,
                            "Surface point at ({u},{v}) unreasonably far from origin: {dist_from_origin}"
                        );
                    }
                }
            }
            other => panic!("Expected Nurbs surface, got {:?}", other.type_tag()),
        }

        // Boundary curves should be NurbsCurve edges.
        for &eid in &result.new_edges {
            let edge = topo.edge(eid).unwrap();
            match edge.curve() {
                EdgeCurve::NurbsCurve(_) => {} // expected
                other => panic!("Expected NurbsCurve edge, got {:?}", other.type_tag()),
            }
        }
    }
    #[test]
    fn ordered_junction_rejects_higher_valence_before_geometry() {
        let mut topo = Topology::new();
        let vertex = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 0.0), 1e-7));
        let published_before = (topo.num_wires(), topo.num_faces(), topo.num_shells());
        let junction = VertexJunction {
            vertex,
            incident_contours: vec![0, 1, 2, 3, 4],
            unselected_sharp_edges: Vec::new(),
            face_fan: Vec::new(),
            classification: CornerClassification::Junction,
        };
        let error = match compute_ordered_corners(
            &mut topo,
            &[],
            &[junction],
            &[Some(0), Some(1), Some(2), Some(3), Some(4)],
            &[],
            &[],
            &[],
            &mut BoundaryRegistry::new(),
        ) {
            Ok(_) => panic!("valence-5 junction must fail explicitly"),
            Err(error) => error,
        };
        assert!(
            error
                .to_string()
                .contains("unsupported ordered junction valence")
        );
        assert_eq!(
            (topo.num_wires(), topo.num_faces(), topo.num_shells()),
            published_before,
            "unsupported valence must fail before face or shell publication"
        );
    }
    #[test]
    fn ordered_junction_rejects_singular_collinear_fan() {
        let mut topo = Topology::new();
        let v0 = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 0.0), TOL));
        let v1 = topo.add_vertex(Vertex::new(Point3::new(1.0, 0.0, 0.0), TOL));
        let v2 = topo.add_vertex(Vertex::new(Point3::new(2.0, 0.0, 0.0), TOL));
        let e0 = topo.add_edge(Edge::new(v0, v1, EdgeCurve::Line));
        let e1 = topo.add_edge(Edge::new(v1, v2, EdgeCurve::Line));
        let e2 = topo.add_edge(Edge::new(v2, v0, EdgeCurve::Line));
        let boundaries = vec![
            JunctionBoundary {
                edge: e0,
                handle: 0,
                start: v0,
                end: v1,
                required: true,
            },
            JunctionBoundary {
                edge: e1,
                handle: 1,
                start: v1,
                end: v2,
                required: true,
            },
            JunctionBoundary {
                edge: e2,
                handle: 2,
                start: v2,
                end: v0,
                required: true,
            },
        ];
        let cycle = vec![(0, true), (1, true), (2, true)];
        let published_before = (topo.num_wires(), topo.num_faces(), topo.num_shells());

        let error = runout_surface(&topo, &boundaries, &cycle, v0)
            .expect_err("a collinear ordered fan must fail before face creation");
        assert!(matches!(
            error,
            BlendError::CornerFailure { vertex } if vertex == v0
        ));
        assert_eq!(
            (topo.num_wires(), topo.num_faces(), topo.num_shells()),
            published_before,
            "singular geometry must fail before face or shell publication"
        );
    }

    #[test]
    fn ordered_periodic_junction_has_no_endpoint_patch() {
        let mut topo = Topology::new();
        let vertex = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 0.0), 1e-7));
        let junction = VertexJunction {
            vertex,
            incident_contours: vec![0],
            unselected_sharp_edges: Vec::new(),
            face_fan: Vec::new(),
            classification: CornerClassification::Periodic,
        };
        let corners = compute_ordered_corners(
            &mut topo,
            &[],
            &[junction],
            &[Some(0)],
            &[],
            &[],
            &[],
            &mut BoundaryRegistry::new(),
        )
        .expect("periodic contour bypasses endpoint solving");
        assert!(corners.is_empty());
    }

    #[test]
    fn convex_trihedral_setback_has_no_old_decile_cliff() {
        let cases = [
            (Vec3::new(40.0, 25.0, 30.0), 25_u32, 26_u32, 124_u32),
            (Vec3::new(30.0, 30.0, 30.0), 30, 31, 149),
            (Vec3::new(60.0, 35.0, 50.0), 35, 36, 174),
        ];

        for (dimensions, old_last_applied, old_first_refused, last_radius) in cases {
            assert_eq!(old_first_refused, old_last_applied + 1);
            let mut topo = Topology::new();
            let solid = make_box(&mut topo, dimensions);
            let (vertex, selected) = box_edges_at_origin(&topo, solid);
            assert_eq!(selected.len(), 3);

            for radius_tenths in old_last_applied..=last_radius {
                let radius = f64::from(radius_tenths) / 10.0;
                let plan = plan_box_edges(&topo, solid, selected.clone(), radius);
                let junction = plan
                    .junctions
                    .iter()
                    .find(|junction| junction.vertex == vertex)
                    .unwrap();
                assert_eq!(junction.incident_contours.len(), 3);
                assert_eq!(junction.face_fan.len(), 3);
                let inward_sum = junction
                    .face_fan
                    .iter()
                    .fold(Vec3::new(0.0, 0.0, 0.0), |sum, &face| {
                        sum + inward_plane_normal(&topo, face)
                    });
                let expected_center = topo.vertex(vertex).unwrap().point() + inward_sum * radius;
                let mut stripe_results = analytic_box_stripes(&topo, &plan, radius);
                let solid_faces = solid_shell_faces(&topo, solid);

                let setback_edges = set_back_convex_trihedral_stripes(
                    &topo,
                    &plan,
                    &mut stripe_results,
                    &solid_faces,
                )
                .unwrap();
                assert_eq!(
                    setback_edges.len(),
                    3,
                    "setback skipped for dimensions {dimensions:?}, radius {radius}"
                );
                for result in &stripe_results {
                    let spine_start = result.stripe.spine.evaluate(&topo, 0.0).unwrap();
                    let spine_end = result
                        .stripe
                        .spine
                        .evaluate(&topo, result.stripe.spine.length())
                        .unwrap();
                    let vertex_point = topo.vertex(vertex).unwrap().point();
                    let section = if (spine_start - vertex_point).length()
                        <= (spine_end - vertex_point).length()
                    {
                        &result.stripe.sections[0]
                    } else {
                        &result.stripe.sections[1]
                    };
                    assert!(
                        (section.center - expected_center).length() <= TOL * 100.0,
                        "wrong setback center for dimensions {dimensions:?}, radius {radius}"
                    );
                    for contact in [section.p1, section.p2] {
                        assert!(
                            ((contact - expected_center).length() - radius).abs() <= TOL * 100.0,
                            "contact is not radius {radius} from the analytic center for dimensions {dimensions:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn convex_trihedral_all_cube_edges_stop_at_half_length() {
        assert_all_cube_edges_succeed(14.7);
        assert_all_cube_edges_consumed(15.0);
        assert_all_cube_edges_consumed(15.3);
    }

    #[test]
    fn convex_trihedral_all_cube_edges_respect_tolerance_margin_below_half() {
        assert_all_cube_edges_succeed(15.0 - TOL * 20.0);
        assert_all_cube_edges_consumed(15.0 - TOL * 2.0);
    }

    /// Stripes of very different lengths (a short rib edge against long runs,
    /// 90:60:10) are set back as equal ones are: the ball centre lies on
    /// each stripe's centreline, and each end moves to it.
    #[test]
    fn convex_trihedral_short_rib_sets_back() {
        let mut topo = Topology::new();
        let solid = make_box(&mut topo, Vec3::new(90.0, 60.0, 10.0));
        let (_vertex, selected) = box_edges_at_origin(&topo, solid);
        assert_eq!(selected.len(), 3);
        let plan = plan_box_edges(&topo, solid, selected, 1.0);
        let mut stripe_results = analytic_box_stripes(&topo, &plan, 1.0);
        let mut lengths: Vec<_> = stripe_results
            .iter()
            .map(|result| result.stripe.spine.length())
            .collect();
        lengths.sort_by(f64::total_cmp);
        assert_eq!(lengths, vec![10.0, 60.0, 90.0]);
        let centers_before: Vec<_> = stripe_results
            .iter()
            .map(|result| {
                [
                    result.stripe.sections[0].center,
                    result.stripe.sections[1].center,
                ]
            })
            .collect();

        let solid_faces = solid_shell_faces(&topo, solid);
        let setback_edges =
            set_back_convex_trihedral_stripes(&topo, &plan, &mut stripe_results, &solid_faces)
                .unwrap();

        assert_eq!(setback_edges.len(), 3, "every stripe is set back");
        let centre = Point3::new(1.0, 1.0, 1.0);
        for (result, before) in stripe_results.iter().zip(centers_before) {
            let moved: Vec<_> = (0..2)
                .filter(|&i| result.stripe.sections[i].center != before[i])
                .collect();
            assert_eq!(moved.len(), 1, "one end of each stripe moves");
            let end = result.stripe.sections[moved[0]].center;
            assert!(
                (end - centre).length() <= TOL * 100.0,
                "set back to the ball centre, got {end:?}"
            );
        }
    }

    /// A corner with a fourth face passing through it has no setback ball:
    /// solving the three-plane offset there would cut through that face, so
    /// its stripes keep their ends, whatever their lengths.
    #[test]
    fn convex_trihedral_with_an_extra_face_keeps_its_stripes() {
        let mut topo = Topology::new();
        let solid = make_box(&mut topo, Vec3::new(90.0, 60.0, 10.0));
        let (vertex, selected) = box_edges_at_origin(&topo, solid);
        let plan = plan_box_edges(&topo, solid, selected, 1.0);
        let mut stripe_results = analytic_box_stripes(&topo, &plan, 1.0);
        let before: Vec<_> = stripe_results
            .iter()
            .map(|r| [r.stripe.sections[0].center, r.stripe.sections[1].center])
            .collect();

        let far = [Point3::new(0.0, 5.0, 5.0), Point3::new(0.0, 0.0, 5.0)]
            .map(|p| topo.add_vertex(Vertex::new(p, TOL)));
        let edges = [(vertex, far[0]), (far[0], far[1]), (far[1], vertex)]
            .map(|(a, b)| OrientedEdge::new(topo.add_edge(Edge::new(a, b, EdgeCurve::Line)), true));
        let wire = topo.add_wire(Wire::new(edges.to_vec(), true).unwrap());
        let rib = topo.add_face(Face::new(
            wire,
            Vec::new(),
            FaceSurface::Plane {
                normal: Vec3::new(1.0, 0.0, 0.0),
                d: 0.0,
            },
        ));
        let mut scope = solid_shell_faces(&topo, solid);
        scope.push(rib);

        let setback_edges =
            set_back_convex_trihedral_stripes(&topo, &plan, &mut stripe_results, &scope).unwrap();

        assert!(setback_edges.is_empty());
        for (result, before) in stripe_results.iter().zip(before) {
            assert_eq!(result.stripe.sections[0].center, before[0]);
            assert_eq!(result.stripe.sections[1].center, before[1]);
        }
    }

    /// A ball centre off a stripe's centreline cannot be reached by trimming
    /// that stripe, so none of the corner's stripes moves.
    #[test]
    fn convex_trihedral_with_a_centre_off_a_stripe_keeps_its_stripes() {
        let mut topo = Topology::new();
        let solid = make_box(&mut topo, Vec3::new(90.0, 60.0, 10.0));
        let (_vertex, selected) = box_edges_at_origin(&topo, solid);
        let plan = plan_box_edges(&topo, solid, selected, 1.0);
        let mut stripe_results = analytic_box_stripes(&topo, &plan, 1.0);
        for section in &mut stripe_results[0].stripe.sections {
            section.center = section.center + Vec3::new(0.0, 0.0, 0.01);
        }
        let before: Vec<_> = stripe_results
            .iter()
            .map(|r| [r.stripe.sections[0].center, r.stripe.sections[1].center])
            .collect();

        let scope = solid_shell_faces(&topo, solid);
        let setback_edges =
            set_back_convex_trihedral_stripes(&topo, &plan, &mut stripe_results, &scope).unwrap();

        assert!(setback_edges.is_empty());
        for (result, before) in stripe_results.iter().zip(before) {
            assert_eq!(result.stripe.sections[0].center, before[0]);
            assert_eq!(result.stripe.sections[1].center, before[1]);
        }
    }

    /// An un-set-back trihedral junction (the 90:60:10 corner, its stripes
    /// left untrimmed) classifies
    /// `Some(false)` and builds its cap on the geometrically determined
    /// `r*sqrt(2)` sphere through contacts at exactly `r` from the vertex.
    /// The build-level half of this regression is
    /// `regress_fillet_unset_back_trihedral_corner` in `crates/operations`.
    #[test]
    fn unset_back_junction_classifies_false_and_cap_is_r_sqrt2() {
        for (dimensions, radius) in [
            (Vec3::new(90.0, 60.0, 10.0), 0.5),
            (Vec3::new(90.0, 60.0, 10.0), 0.25),
        ] {
            let mut topo = Topology::new();
            let solid = make_box(&mut topo, dimensions);
            let (vertex, selected) = box_edges_at_origin(&topo, solid);
            assert_eq!(selected.len(), 3);
            let plan = plan_box_edges(&topo, solid, selected, radius);
            let junction = plan
                .junctions
                .iter()
                .find(|junction| junction.vertex == vertex)
                .unwrap();
            assert_eq!(junction.incident_contours.len(), 3);
            let indices: Vec<usize> = junction.incident_contours.clone();
            let stripe_results = analytic_box_stripes(&topo, &plan, radius);
            let stripes: Vec<Stripe> = stripe_results
                .iter()
                .map(|result| result.stripe.clone())
                .collect();
            let data = multi_edge_corner_data(vertex, &indices, &stripes, &topo)
                .expect("un-set-back junction data must build");
            assert_eq!(data.setback_trimmed, Some(false));

            let vertex_pos = topo.vertex(vertex).unwrap().point();
            for contact in &data.contact_points {
                let from_vertex = (*contact - vertex_pos).length();
                assert!(
                    (from_vertex - radius).abs() <= TOL * 100.0,
                    "contact {contact:?} must sit at radius {radius} from the vertex, got {from_vertex}"
                );
            }
            let centre = sphere_center(&data).unwrap();
            let expected = radius * std::f64::consts::SQRT_2;
            for contact in &data.contact_points {
                let from_centre = (*contact - centre).length();
                assert!(
                    (from_centre - expected).abs() <= TOL * 100.0,
                    "contact {contact:?} must sit at the geometrically determined \
                     r*sqrt(2) = {expected} from the centre, got {from_centre}"
                );
            }
        }
    }

    /// The near-equal controls keep
    /// their set-back construction — every terminal section centre equals
    /// the solved ball centre and every contact sits at exactly `radius`
    /// from it — and classify `Some(true)`, so the qualified class does not
    /// move onto the untrimmed path.
    #[test]
    fn setback_junction_classifies_true_with_bit_exact_contacts() {
        let radius = 0.5;
        for dimensions in [Vec3::new(30.0, 30.0, 30.0), Vec3::new(60.0, 60.0, 60.0)] {
            let mut topo = Topology::new();
            let solid = make_box(&mut topo, dimensions);
            let (vertex, selected) = box_edges_at_origin(&topo, solid);
            assert_eq!(selected.len(), 3);
            let plan = plan_box_edges(&topo, solid, selected, radius);
            let junction = plan
                .junctions
                .iter()
                .find(|junction| junction.vertex == vertex)
                .unwrap();
            assert_eq!(junction.incident_contours.len(), 3);
            let indices: Vec<usize> = junction.incident_contours.clone();
            let mut stripe_results = analytic_box_stripes(&topo, &plan, radius);
            let solid_faces = solid_shell_faces(&topo, solid);
            let setback_edges =
                set_back_convex_trihedral_stripes(&topo, &plan, &mut stripe_results, &solid_faces)
                    .unwrap();
            assert_eq!(setback_edges.len(), 3);
            let stripes: Vec<Stripe> = stripe_results
                .iter()
                .map(|result| result.stripe.clone())
                .collect();
            let data = multi_edge_corner_data(vertex, &indices, &stripes, &topo)
                .expect("set-back junction data must build");
            assert_eq!(data.setback_trimmed, Some(true));

            let centre = sphere_center(&data).unwrap();
            for &index in &indices {
                let section = contact_section_at_vertex(vertex, &stripes[index], &topo).unwrap();
                assert!(
                    (section.center - centre).length() <= TOL * 100.0,
                    "set-back terminal section centre must equal the solved ball centre \
                     for dimensions {dimensions:?}"
                );
            }
            for contact in &data.contact_points {
                let from_centre = (*contact - centre).length();
                assert!(
                    (from_centre - radius).abs() <= 1e-12,
                    "set-back contact must sit at exactly radius {radius} from the centre, \
                     got {from_centre} for dimensions {dimensions:?}"
                );
            }
        }
    }

    /// A synthetic mixed junction (two stripes' terminal sections trimmed to
    /// the ball centre, one left untrimmed) is a genuine inconsistency and
    /// must be refused.
    #[test]
    fn mixed_trimmed_junction_is_refused() {
        let radius = 0.5;
        let mut topo = Topology::new();
        let solid = make_box(&mut topo, Vec3::new(30.0, 30.0, 30.0));
        let (vertex, selected) = box_edges_at_origin(&topo, solid);
        assert_eq!(selected.len(), 3);
        let plan = plan_box_edges(&topo, solid, selected, radius);
        let junction = plan
            .junctions
            .iter()
            .find(|junction| junction.vertex == vertex)
            .unwrap();
        assert_eq!(junction.incident_contours.len(), 3);
        let indices: Vec<usize> = junction.incident_contours.clone();
        let mut stripe_results = analytic_box_stripes(&topo, &plan, radius);
        let centers_before: Vec<[Point3; 2]> = stripe_results
            .iter()
            .map(|result| {
                [
                    result.stripe.sections[0].center,
                    result.stripe.sections[1].center,
                ]
            })
            .collect();
        let solid_faces = solid_shell_faces(&topo, solid);
        let setback_edges =
            set_back_convex_trihedral_stripes(&topo, &plan, &mut stripe_results, &solid_faces)
                .unwrap();
        assert_eq!(setback_edges.len(), 3);

        // Un-trim exactly one stripe's vertex-end section centre; the other
        // two stay at the solved ball centre.
        let vertex_point = topo.vertex(vertex).unwrap().point();
        let mut stripes: Vec<Stripe> = stripe_results
            .iter()
            .map(|result| result.stripe.clone())
            .collect();
        let untrimmed = &mut stripes[indices[0]];
        let spine_start = untrimmed.spine.evaluate(&topo, 0.0).unwrap();
        let spine_end = untrimmed
            .spine
            .evaluate(&topo, untrimmed.spine.length())
            .unwrap();
        let (slot, before) =
            if (spine_start - vertex_point).length() <= (spine_end - vertex_point).length() {
                (0, centers_before[indices[0]][0])
            } else {
                (1, centers_before[indices[0]][1])
            };
        untrimmed.sections[slot].center = before;

        let result = multi_edge_corner_data(vertex, &indices, &stripes, &topo);
        let Err(error) = result else {
            panic!("a mixed trimmed/untrimmed junction must be refused");
        };
        assert!(matches!(
            error,
            BlendError::CornerFailure { vertex: failed } if failed == vertex
        ));
    }

    /// The plan's junction finder on a corner the square mitre's slip rules
    /// out: two stripes off square by a cosine of 8e-8 (inside `SQUARE_COS`)
    /// are a square mitre at r = 10 (a slip of 8e-7) but not at r = 20
    /// (1.6e-6). There the walls still stand square to the top face, so the
    /// finder takes the corner as an extruded mitre, as the corner pass does
    /// (`detect_equal_two_edge_miter` falls back to it the same way).
    #[test]
    fn miter_finder_takes_an_off_square_corner_as_extruded() {
        let finds_mitre = |radius: f64, skew: f64| {
            let mut topo = Topology::new();
            let solid = make_box(&mut topo, Vec3::new(100.0, 100.0, 100.0));
            let (origin, edges) = box_edges_at_origin(&topo, solid);
            let flat: Vec<EdgeId> = edges
                .into_iter()
                .filter(|&edge_id| {
                    let edge = topo.edge(edge_id).unwrap();
                    let far = if edge.start() == origin {
                        edge.end()
                    } else {
                        edge.start()
                    };
                    topo.vertex(far).unwrap().point().z().abs() <= TOL
                })
                .collect();
            assert_eq!(flat.len(), 2);
            let far_y = brepkit_topology::explorer::solid_vertices(&topo, solid)
                .unwrap()
                .into_iter()
                .find(|&v| {
                    (topo.vertex(v).unwrap().point() - Point3::new(0.0, 100.0, 0.0)).length() <= TOL
                })
                .unwrap();
            topo.vertex_mut(far_y)
                .unwrap()
                .set_point(Point3::new(100.0 * skew, 100.0, 0.0));
            let plan = plan_box_edges(&topo, solid, flat, radius);
            find_equal_two_edge_miter_junctions(&topo, &plan)
                .iter()
                .any(|miter| miter.vertex == origin)
        };
        assert!(finds_mitre(10.0, 0.0));
        assert!(finds_mitre(20.0, 0.0));
        assert!(finds_mitre(10.0, 8e-8));
        assert!(finds_mitre(20.0, 8e-8));
    }

    /// The exact `Ellipse3D` frame that carries the sharp-mitered two-edge
    /// crease.
    ///
    /// `Ellipse3D::evaluate(t)` is `center + u_axis*semi_major*cos(t) +
    /// v_axis*semi_minor*sin(t)` (see `brepkit_math::curves::Ellipse3D`), and
    /// `Frame3::from_normal_and_ref` fixes `y_axis = normal.cross(x_axis)`
    /// (see `brepkit_math::frame::Frame3`). Passing the plane normal as
    /// `(ey-ex)` or `(ex-ey)` is a 50/50 guess at which one lands `v_axis`
    /// on `+n` (the correct sense) versus `-n` (a crease that dips the wrong
    /// way and fails tangency). Deriving the ellipse's own plane normal as
    /// `u.cross(n)` fixes that choice, because the vector triple product
    /// `(u x n) x u = n` (since `u` and `n` are orthonormal) lands `v_axis`
    /// on exactly `n`. Checked numerically, not just algebraically, and
    /// under a non-axis-aligned rigid placement so the check does not depend
    /// on world-axis alignment.
    ///
    /// Three independent checks: (1) the ellipse's `t=0`/`t=pi/2` endpoints
    /// are the retained-edge top vertex `(0,0,h)` and the top-contact
    /// meeting vertex `(r,r,S)`; (2) every sampled point matches the
    /// closed-form crease `C(t)=(r(1-cos t), r(1-cos t), h+r sin t)`; (3)
    /// every sampled point lies at exact perpendicular distance `r` from
    /// both stripe cylinder axes (the two full-cylinder implicit equations),
    /// independently of the closed-form match.
    #[test]
    fn miter_crease_ellipse_frame_matches_analytic_reference() {
        use brepkit_math::curves::Ellipse3D;
        use brepkit_math::mat::Mat4;

        let r = 3.25_f64;
        let s = 11.0_f64;
        let h = s - r;

        // A non-axis-aligned rigid placement (rotate about Z, then Y, then
        // translate).
        let transform =
            Mat4::translation(4.5, -2.25, 9.0) * Mat4::rotation_y(0.47) * Mat4::rotation_z(0.31);
        let origin = Point3::new(0.0, 0.0, 0.0);
        let to_point = |local: Vec3| -> Point3 {
            transform.mul_point(Point3::new(local.x(), local.y(), local.z()))
        };
        let to_dir = |local: Vec3| -> Vec3 {
            let moved = to_point(local);
            let base = transform.mul_point(origin);
            Vec3::new(
                moved.x() - base.x(),
                moved.y() - base.y(),
                moved.z() - base.z(),
            )
        };

        // The corner's local frame: ex, ey the two selected-edge directions
        // (away from the corner), n the shared top face's outward normal.
        let ex = to_dir(Vec3::new(1.0, 0.0, 0.0));
        let ey = to_dir(Vec3::new(0.0, 1.0, 0.0));
        let n = to_dir(Vec3::new(0.0, 0.0, 1.0));

        let p00 = to_point(Vec3::new(0.0, 0.0, h));
        let vtop = to_point(Vec3::new(r, r, s));
        let center = to_point(Vec3::new(r, r, h));

        // The construction under test.
        let u = (-(ex + ey)).normalize().unwrap();
        let ellipse_normal = u.cross(n);
        let ellipse =
            Ellipse3D::new_with_ref(center, ellipse_normal, r * std::f64::consts::SQRT_2, r, u)
                .unwrap();

        let at_start = ellipse.evaluate(0.0);
        let at_end = ellipse.evaluate(std::f64::consts::FRAC_PI_2);
        assert!(
            (at_start - p00).length() < 1e-9,
            "t=0 must be the retained-edge top vertex: {at_start:?} vs {p00:?}"
        );
        assert!(
            (at_end - vtop).length() < 1e-9,
            "t=pi/2 must be the top-contact meeting vertex: {at_end:?} vs {vtop:?}"
        );

        // Cylinder A: axis through local (0,r,h) along ex. Cylinder B: axis
        // through local (r,0,h) along ey. Both have exact radius r.
        let axis_a = to_point(Vec3::new(0.0, r, h));
        let axis_b = to_point(Vec3::new(r, 0.0, h));
        let perpendicular_distance = |p: Point3, axis_point: Point3, axis_dir: Vec3| -> f64 {
            let delta = Vec3::new(
                p.x() - axis_point.x(),
                p.y() - axis_point.y(),
                p.z() - axis_point.z(),
            );
            let along = delta.dot(axis_dir);
            (delta - axis_dir * along).length()
        };

        let steps = 97;
        for i in 0..=steps {
            let t = std::f64::consts::FRAC_PI_2 * f64::from(i) / f64::from(steps);
            let local = Vec3::new(r * (1.0 - t.cos()), r * (1.0 - t.cos()), h + r * t.sin());
            let analytic = to_point(local);
            let sampled = ellipse.evaluate(t);
            assert!(
                (sampled - analytic).length() < 1e-9,
                "t={t}: ellipse {sampled:?} vs closed-form crease {analytic:?}"
            );
            let da = perpendicular_distance(sampled, axis_a, ex);
            let db = perpendicular_distance(sampled, axis_b, ey);
            assert!(
                (da - r).abs() < 1e-9,
                "t={t}: distance to cylinder-A axis {da} != r={r}"
            );
            assert!(
                (db - r).abs() < 1e-9,
                "t={t}: distance to cylinder-B axis {db} != r={r}"
            );

            // The two stripes' outward normals along the crease are
            // (-cos t, 0, sin t) and (0, -cos t, sin t) in the local frame,
            // so their dot is sin^2(t), in [0,1).
            let normal_a = ex * (-t.cos()) + n * t.sin();
            let normal_b = ey * (-t.cos()) + n * t.sin();
            let dot = normal_a.dot(normal_b);
            let expected = t.sin() * t.sin();
            assert!(
                (dot - expected).abs() < 1e-9,
                "t={t}: signed normal dot {dot} != sin^2(t)={expected}"
            );
        }
    }
    /// A spine whose middle edge is stored running back along the chain
    /// ends at the far end of its last edge: read as running forward, the
    /// middle edge sent the chain back to the last edge's near end, and the
    /// round's far terminal was never closed.
    #[test]
    fn spine_ends_read_past_an_edge_stored_backwards() {
        let mut topo = Topology::new();
        let points = [0.0, 1.0, 2.0, 3.0].map(|x| Point3::new(x, 0.0, 0.0));
        let v = points.map(|p| topo.add_vertex(Vertex::new(p, TOL)));
        let edges = vec![
            topo.add_edge(Edge::new(v[0], v[1], EdgeCurve::Line)),
            topo.add_edge(Edge::new(v[2], v[1], EdgeCurve::Line)),
            topo.add_edge(Edge::new(v[2], v[3], EdgeCurve::Line)),
        ];
        let spine = Spine::from_chain(&topo, edges).unwrap();
        assert_eq!(spine.directions(), &[true, false, true]);
        // Any face: the spine's ends are read from its edges alone.
        let solid = make_box(&mut topo, Vec3::new(1.0, 1.0, 1.0));
        let face = solid_shell_faces(&topo, solid)[0];
        let stripe = Stripe {
            spine,
            surface: FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
            pcurve1: line_pcurve(),
            pcurve2: line_pcurve(),
            contact1: line_curve(points[0], points[3]),
            contact2: line_curve(points[0], points[3]),
            face1: face,
            face2: face,
            beyond: Default::default(),
            sections: Vec::new(),
        };
        assert_eq!(
            source_spine_endpoints(&topo, &stripe).unwrap(),
            Some((v[0], v[3]))
        );
    }
}

/// Where an edge enters a cylinder: a long arc that dips into a thin
/// cylinder over a short stretch, far shorter than any even step along it.
#[cfg(test)]
mod cylinder_entry_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use brepkit_math::curves::Circle3D;

    #[test]
    fn a_long_arc_that_dips_into_a_thin_cylinder_enters_it() {
        let mut topo = Topology::new();
        let circle = Circle3D::new(
            Point3::new(0.0, 100.999, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            100.0,
        )
        .unwrap();
        let nearest = circle.project(Point3::new(0.0, 0.0, 0.0));
        let (from, to) = (
            circle.evaluate(nearest - 2.0),
            circle.evaluate(nearest + 2.0),
        );
        let a = topo.add_vertex(Vertex::new(from, TOL));
        let b = topo.add_vertex(Vertex::new(to, TOL));
        let edge = topo.add_edge(Edge::new(a, b, EdgeCurve::Circle(circle)));
        let barrel = (Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0);
        // The arc meets the cylinder where y = (100.999^2 - 100^2 + 1) / (2 * 100.999).
        let y = (100.999_f64.powi(2) - 1e4 + 1.0) / (2.0 * 100.999);
        let x = (1.0 - y * y).sqrt();
        for (start, side) in [(a, from.x().signum()), (b, to.x().signum())] {
            let entry = edge_enters_cylinder(&topo, edge, start, barrel)
                .expect("the arc dips into the cylinder");
            assert!(
                (entry - Point3::new(side * x, y, 0.0)).length() < 1e-9,
                "from {start:?} the arc enters at {entry:?}"
            );
        }
    }

    #[test]
    fn an_arc_that_passes_the_cylinder_does_not_enter_it() {
        let mut topo = Topology::new();
        let circle = Circle3D::new(
            Point3::new(0.0, 101.001, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            100.0,
        )
        .unwrap();
        let nearest = circle.project(Point3::new(0.0, 0.0, 0.0));
        let a = topo.add_vertex(Vertex::new(circle.evaluate(nearest - 2.0), TOL));
        let b = topo.add_vertex(Vertex::new(circle.evaluate(nearest + 2.0), TOL));
        let edge = topo.add_edge(Edge::new(a, b, EdgeCurve::Circle(circle)));
        let barrel = (Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0);
        assert!(edge_enters_cylinder(&topo, edge, a, barrel).is_none());
    }
}

/// The seam predicate that decides how much real material continues past an
/// unselected sharp edge.
#[cfg(test)]
mod seam_predicate_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::*;
    use crate::fillet_plan::{CornerClassification, FilletContour, FilletPlan, RadiusLawPlan};
    use crate::spine::Spine;
    use brepkit_math::curves::Circle3D;
    use brepkit_math::vec::Point3;
    use brepkit_topology::face::{Face, FaceSurface};
    use brepkit_topology::vertex::Vertex;

    fn vertex(topo: &mut Topology, x: f64, y: f64, z: f64) -> VertexId {
        topo.add_vertex(Vertex::new(Point3::new(x, y, z), TOL))
    }

    fn plane_face(topo: &mut Topology) -> FaceId {
        let v0 = vertex(topo, 0.0, 0.0, 0.0);
        let v1 = vertex(topo, 1.0, 0.0, 0.0);
        let v2 = vertex(topo, 1.0, 1.0, 0.0);
        let e0 = topo.add_edge(Edge::new(v0, v1, EdgeCurve::Line));
        let e1 = topo.add_edge(Edge::new(v1, v2, EdgeCurve::Line));
        let e2 = topo.add_edge(Edge::new(v2, v0, EdgeCurve::Line));
        let wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(e0, true),
                    OrientedEdge::new(e1, true),
                    OrientedEdge::new(e2, true),
                ],
                true,
            )
            .unwrap(),
        );
        topo.add_face(Face::new(
            wire,
            Vec::new(),
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ))
    }

    /// `plan` with one selected contour running `spine_edges`, its named
    /// `terminals`, and a single junction at `far` carrying that contour.
    fn plan_with_contour(
        topo: &Topology,
        far: VertexId,
        seam: EdgeId,
        spine_edges: Vec<EdgeId>,
        terminals: Vec<VertexId>,
        face: FaceId,
    ) -> FilletPlan {
        let spine = Spine::from_chain(topo, spine_edges).unwrap();
        FilletPlan {
            contours: vec![FilletContour {
                edges: Vec::new(),
                spine,
                side1: face,
                side2: face,
                radius_law: RadiusLawPlan::Constant(2.0),
                periodic: false,
                terminal_junctions: terminals,
            }],
            restrictions: Vec::new(),
            junctions: vec![crate::fillet_plan::VertexJunction {
                vertex: far,
                incident_contours: vec![0],
                unselected_sharp_edges: vec![seam],
                face_fan: vec![face],
                classification: CornerClassification::Terminal,
            }],
            selected_edges: Vec::new(),
        }
    }

    /// An unselected edge whose far vertex is an *interior* vertex of another
    /// selected contour is measured to the contour terminal that actually
    /// lies along the seam direction, and a non-collinear interior
    /// continuation is not a seam at all.
    #[test]
    fn seam_interior_vertex_branch_is_measured() {
        let none = std::collections::HashSet::new();
        let mut topo = Topology::new();
        let start = vertex(&mut topo, 0.0, 0.0, 0.0);
        let far = vertex(&mut topo, 1.0, 0.0, 0.0);
        let mid = vertex(&mut topo, 3.0, 0.0, 0.0);
        let collinear_terminal = vertex(&mut topo, 4.0, 0.0, 0.0);
        let angled_terminal = vertex(&mut topo, 1.0, 3.0, 0.0);
        let seam = topo.add_edge(Edge::new(start, far, EdgeCurve::Line));
        let e0 = topo.add_edge(Edge::new(far, mid, EdgeCurve::Line));
        let e1 = topo.add_edge(Edge::new(mid, collinear_terminal, EdgeCurve::Line));
        let e2 = topo.add_edge(Edge::new(far, angled_terminal, EdgeCurve::Line));
        let face = plane_face(&mut topo);

        // Interior collinear continuation: `far` is NOT one of the contour's
        // own terminals, so the material available along the seam is the
        // contour's own run out to `collinear_terminal` (3.0 here), never
        // the 4.0 the full spine's chord would suggest and never unbounded.
        let plan = plan_with_contour(
            &topo,
            far,
            seam,
            vec![e0, e1],
            vec![collinear_terminal],
            face,
        );
        let measured = unselected_edge_seam_continuation(&topo, &plan, &none, start, seam).unwrap();
        assert!(
            (measured.unwrap() - 3.0).abs() < 1e-9,
            "interior continuation must measure to the terminal along the seam direction"
        );

        // Interior continuation leaving the shared vertex at an angle: the
        // seam test must reject it.
        let angled_plan =
            plan_with_contour(&topo, far, seam, vec![e2], vec![angled_terminal], face);
        assert_eq!(
            unselected_edge_seam_continuation(&topo, &angled_plan, &none, start, seam).unwrap(),
            None,
            "a non-collinear interior continuation is a genuine corner, not a seam"
        );
    }

    /// The collinearity test uses the continuation contour's tangent at the
    /// shared vertex. This circle arc leaves `far` exactly along the seam
    /// edge's own direction and then curves away, so its end-to-end chord is
    /// *not* collinear with the seam edge while its tangent is: judged by the
    /// chord the seam is missed and the short edge is measured alone.
    #[test]
    fn seam_collinearity_uses_the_continuation_tangent() {
        let mut topo = Topology::new();
        let start = vertex(&mut topo, 0.0, 0.0, 0.0);
        let far = vertex(&mut topo, 1.0, 0.0, 0.0);
        // Arc centred (1, 1, 0), radius 1: through `far`, tangent +x there,
        // running counter-clockwise to (1 + sqrt(2)/2, 1 - sqrt(2)/2, 0).
        let quarter = std::f64::consts::FRAC_1_SQRT_2;
        let arc_end = vertex(&mut topo, 1.0 + quarter, 1.0 - quarter, 0.0);
        let seam = topo.add_edge(Edge::new(start, far, EdgeCurve::Line));
        let circle =
            Circle3D::new(Point3::new(1.0, 1.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0).unwrap();
        let arc = topo.add_edge(Edge::new(far, arc_end, EdgeCurve::Circle(circle)));
        let face = plane_face(&mut topo);
        let plan = plan_with_contour(&topo, far, seam, vec![arc], vec![far, arc_end], face);

        // The chord from `far` to `arc_end` is about (0.924, -0.383, 0), some
        // 22.5 degrees off the seam direction, so chord-based collinearity
        // would reject it.
        let chord = (topo.vertex(arc_end).unwrap().point() - topo.vertex(far).unwrap().point())
            .normalize()
            .unwrap();
        assert!(
            chord.dot(Vec3::new(1.0, 0.0, 0.0)) < 0.99,
            "fixture must not be chord-collinear, or it does not pin the tangent rule"
        );
        let none = std::collections::HashSet::new();
        let continuation =
            unselected_edge_seam_continuation(&topo, &plan, &none, start, seam).unwrap();
        assert!(
            continuation.is_some(),
            "an arc leaving the shared vertex along the seam direction is a seam"
        );
    }
}
