//! UV boundary polygon construction and containment tests for face trimming.
//!
//! Provides the core algorithms for determining whether a ray-surface hit
//! point falls within a face's trimming boundary, using UV-space projection
//! for analytic surfaces and 3D polygon containment for surfaces with
//! pole singularities (spheres).

use std::borrow::Cow;
use std::f64::consts::{PI, TAU};

use smallvec::SmallVec;

use brepkit_math::madd::Madd;
use brepkit_math::predicates::point_in_polygon;
use brepkit_math::traits::ParametricSurface;
use brepkit_math::vec::{Point2, Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::wire::WireId;

use crate::CheckError;
use crate::classify::nurbs_region::NurbsFaceRegion;
use crate::classify::ray_surface;
use crate::outline::{FlatOutline, Reader, UvLoop, wire_chords};
use crate::util::{face_polygon, point_in_polygon_3d};

/// Minimum positive ray parameter to count as a forward hit.
const RAY_T_MIN: f64 = 1e-12;

/// How near two of a ray's hits on a NURBS face lie to be one hit.
const NURBS_HIT_REACH: f64 = 1e-6;

/// Threshold for half-space sign test (negative side rejection).
const HALF_SPACE_EPS: f64 = 1e-10;

/// Threshold for coincident vertex detection (squared distance).
const COINCIDENT_SQ: f64 = 1e-12;

/// Unwrap a step in a periodic (angular) coordinate so the difference
/// lies in `[-PI, PI)`.
///
/// Given the previous unwrapped value `prev` and the next raw value `next`,
/// returns the next value adjusted so the step is continuous.
#[inline]
fn unwrap_angle(prev: f64, next: f64) -> f64 {
    let diff = next - prev;
    prev + diff - TAU * ((diff + PI) / TAU).floor()
}

/// The copy of the next `(u, v)` that follows on from the previous one: `u` a
/// whole number of turns away, and `v` too where `v_periodic` (a torus).
/// Cylinder and cone have linear `v` (height or distance).
fn follow_turns(v_periodic: bool) -> impl Fn((f64, f64), (f64, f64)) -> (f64, f64) {
    move |prev, next| {
        let v = if v_periodic {
            unwrap_angle(prev.1, next.1)
        } else {
            next.1
        };
        (unwrap_angle(prev.0, next.0), v)
    }
}

/// `wire` drawn in the `(u, v)` that `project` reads.
fn uv_loop<F>(
    topo: &Topology,
    wire: WireId,
    project: &F,
    v_periodic: bool,
) -> Result<UvLoop, CheckError>
where
    F: Fn(Point3) -> (f64, f64),
{
    let follow = follow_turns(v_periodic);
    let reader = Reader {
        project,
        follow: &follow,
    };
    UvLoop::of(topo, wire_chords(topo, wire)?, &reader)
}

/// Whether `p`, at `(u, v)`, lies inside a loop drawn by [`uv_loop`], read on
/// the edges themselves close to it.
fn loop_holds<F>(
    topo: &Topology,
    drawn: &UvLoop,
    (p, (u, v)): (Point3, (f64, f64)),
    project: &F,
    (u_periodic, v_periodic): (bool, bool),
) -> Result<bool, CheckError>
where
    F: Fn(Point3) -> (f64, f64),
{
    let follow = follow_turns(v_periodic);
    let reader = Reader {
        project,
        follow: &follow,
    };
    let polygon = drawn.read_near(topo, p, (u, v), &reader)?;
    Ok(point_in_uv_boundary(u, v, &polygon, u_periodic, v_periodic))
}

/// Test if a (u,v) point is inside the UV boundary polygon.
///
/// Adjusts the test point's u coordinate (and v when periodic) to lie within
/// the unwrapped polygon's coordinate range before testing.
fn point_in_uv_boundary(
    hit_u: f64,
    hit_v: f64,
    uv_boundary: &[(f64, f64)],
    u_periodic: bool,
    v_periodic: bool,
) -> bool {
    let bounds = |pick: fn(&(f64, f64)) -> f64| {
        uv_boundary
            .iter()
            .map(pick)
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| {
                (lo.min(x), hi.max(x))
            })
    };
    let (u_min, u_max) = bounds(|p| p.0);
    let (v_min, v_max) = bounds(|p| p.1);

    let poly: Vec<Point2> = uv_boundary
        .iter()
        .map(|(u, v)| Point2::new(*u, *v))
        .collect();
    // The copies of `hit` the boundary's range reaches. A band whose seam runs
    // slantwise spans more than a period, with its two ends each a piece of
    // the same turn, so the copy nearest its centre can miss it while another
    // lies inside.
    let copies = |hit: f64, lo: f64, hi: f64| -> Vec<f64> {
        let nearest = unwrap_angle((lo + hi) * 0.5, hit);
        let reach = ((hi - lo) * 0.5 / TAU).ceil() as i32;
        (-reach..=reach)
            .map(|k| nearest + f64::from(k) * TAU)
            .filter(|x| (lo..=hi).contains(x))
            .collect()
    };
    // A NURBS face's `u` runs in knot values, so no further copy is read. Its
    // boundary is still unwrapped a turn at a time, and the point goes with it.
    let us = if u_periodic {
        copies(hit_u, u_min, u_max)
    } else {
        vec![unwrap_angle((u_min + u_max) * 0.5, hit_u)]
    };
    let vs = if v_periodic {
        copies(hit_v, v_min, v_max)
    } else {
        vec![hit_v]
    };
    us.iter().any(|&u| {
        vs.iter()
            .any(|&v| point_in_polygon(Point2::new(u, v), &poly))
    })
}

/// Compute the normal of a polygon via Newell's method.
///
/// Returns a unit-length normal, or `(0,0,1)` for degenerate polygons.
pub fn polygon_normal(verts: &[Point3]) -> Vec3 {
    crate::util::polygon_normal(verts)
}

fn point_in_polygon_along(point: &Point3, polygon: &[Point3], normal: Vec3) -> bool {
    let Ok(frame) = brepkit_math::frame::Frame3::from_normal(polygon[0], normal) else {
        return false;
    };
    let flat = |p: Point3| {
        let d = p - frame.origin;
        Point2::new(d.dot(frame.x), d.dot(frame.y))
    };
    let flat_poly: Vec<Point2> = polygon.iter().map(|&p| flat(p)).collect();
    point_in_polygon(flat(*point), &flat_poly)
}

/// Whether a hit on a sphere face lands in one of its holes. A hole in one
/// plane is the sphere's part beyond that plane, away from the face (whose
/// outer loop lies on the near side); any other hole is tested by polygon,
/// projected along the outer loop's `normal`.
fn hit_in_sphere_hole(
    topo: &Topology,
    face_id: FaceId,
    hit: Point3,
    outer: &[Point3],
    normal: Vec3,
) -> Result<bool, CheckError> {
    Ok(in_sphere_hole(
        &face_holes(topo, face_id)?,
        hit,
        outer,
        normal,
        HALF_SPACE_EPS,
    ))
}

/// The samples of each of a face's holes with three or more of them.
fn face_holes(topo: &Topology, face_id: FaceId) -> Result<Vec<Vec<Point3>>, CheckError> {
    let mut holes = Vec::new();
    for &iw in topo.face(face_id)?.inner_wires() {
        let hole = crate::util::wire_polygon(topo, iw)?;
        if hole.len() >= 3 {
            holes.push(hole);
        }
    }
    Ok(holes)
}

/// [`hit_in_sphere_hole`] for a face's `holes` as [`face_holes`] reads them,
/// a point in a hole in one plane only past `slack` of its plane.
fn in_sphere_hole(
    holes: &[Vec<Point3>],
    hit: Point3,
    outer: &[Point3],
    normal: Vec3,
    slack: f64,
) -> bool {
    for hole in holes {
        let hole_normal = polygon_normal(hole);
        let in_hole = if loop_is_planar(hole, hole_normal) {
            let at = hole[0];
            let near = outer
                .iter()
                .map(|p| (*p - at).dot(hole_normal))
                .fold(0.0_f64, |a, d| if d.abs() > a.abs() { d } else { a });
            let side = (hit - at).dot(hole_normal);
            near != 0.0 && side * near.signum() < -slack
        } else {
            point_in_polygon_along(&hit, hole, normal)
        };
        if in_hole {
            return true;
        }
    }
    false
}

fn loop_is_planar(pts: &[Point3], normal: Vec3) -> bool {
    let extent = loop_extent(pts);
    pts.iter()
        .all(|p| (*p - pts[0]).dot(normal).abs() <= 1e-9 * extent)
}

/// A wire whose every edge runs out and back as often (a seam, with no
/// rim) bounds nothing. A band's two rims can cancel each other's vector
/// area, so the area cannot tell; the wire's own edge uses can. An edge
/// closing on its start at a point (a pole) is skipped.
fn wire_runs_out_and_back(
    topo: &Topology,
    wire: brepkit_topology::wire::WireId,
) -> Result<bool, CheckError> {
    let mut runs: Vec<(brepkit_topology::edge::EdgeId, i32)> = Vec::new();
    for oe in topo.wire(wire)?.edges() {
        let edge = topo.edge(oe.edge())?;
        let start = topo.vertex(edge.start())?.point();
        if edge.start() == edge.end() {
            // A closed rim passes its vertex once, and one sample could
            // land there.
            let (t0, t1) = edge.curve().domain_with_endpoints(start, start);
            let at_vertex = [0.25, 0.5, 0.75].iter().all(|f| {
                let p = edge
                    .curve()
                    .evaluate_with_endpoints((t1 - t0).madd(*f, t0), start, start);
                (p - start).length() <= brepkit_math::tolerance::Tolerance::new().linear
            });
            if at_vertex {
                continue;
            }
        }
        let step = if oe.is_forward() { 1 } else { -1 };
        match runs.iter_mut().find(|(id, _)| *id == oe.edge()) {
            Some((_, n)) => *n += step,
            None => runs.push((oe.edge(), step)),
        }
    }
    Ok(!runs.is_empty() && runs.iter().all(|&(_, n)| n == 0))
}

fn loop_extent(pts: &[Point3]) -> f64 {
    pts.iter()
        .map(|p| (*p - pts[0]).length())
        .fold(0.0, f64::max)
}

/// Whether a hit inside the outer wire actually lands in one of the face's
/// holes.
///
/// A ray leaving a solid through the mouth of a pocket passes through the hole
/// of the ring face around it. Without this test that hole counts as a
/// crossing, and the extra count flips the parity: an open pocket reads as
/// solid material.
fn hit_in_inner_wire_3d(
    topo: &Topology,
    face_id: FaceId,
    hit: Point3,
    normal: &Vec3,
) -> Result<bool, CheckError> {
    for &iw in topo.face(face_id)?.inner_wires() {
        let hole = crate::util::wire_polygon(topo, iw)?;
        if hole.len() >= 3 && point_in_polygon_3d(&hit, &hole, normal) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// A face's holes in `(u, v)`: the UV-space counterpart of
/// [`hit_in_inner_wire_3d`]'s holes for curved faces.
fn uv_holes<F>(
    topo: &Topology,
    face_id: FaceId,
    project: &F,
    v_periodic: bool,
) -> Result<Vec<UvLoop>, CheckError>
where
    F: Fn(Point3) -> (f64, f64),
{
    let mut holes = Vec::new();
    for &wire in topo.face(face_id)?.inner_wires() {
        let hole = uv_loop(topo, wire, project, v_periodic)?;
        if hole.uv.len() >= 3 {
            holes.push(hole);
        }
    }
    Ok(holes)
}

/// What a batch of points reads once of a face's holes: built when a point
/// first needs them.
pub type Holes<T> = std::cell::OnceCell<Vec<T>>;

/// The holes in `cell`, read by `read` if no point has read them yet.
fn holes_of<T>(
    cell: &Holes<T>,
    read: impl FnOnce() -> Result<Vec<T>, CheckError>,
) -> Result<&[T], CheckError> {
    if let Some(holes) = cell.get() {
        return Ok(holes);
    }
    let holes = read()?;
    Ok(cell.get_or_init(|| holes))
}

/// Count crossings for analytic (non-planar) faces using UV containment.
///
/// Given ray parameter roots (where the ray hits the infinite surface),
/// checks whether each hit point falls within the face's trimming boundary
/// by projecting to the surface's (u,v) parameter space.
///
/// If the face boundary is degenerate (all vertices coincide, as in a full
/// torus face with seam edges), every positive-t root outside the face's
/// holes is counted as a crossing.
///
/// # Errors
///
/// Returns an error if topology lookups fail.
#[allow(clippy::too_many_arguments)]
fn count_analytic_crossings<F>(
    topo: &Topology,
    face_id: FaceId,
    origin: Point3,
    direction: Vec3,
    roots: &SmallVec<[f64; 4]>,
    project: F,
    v_periodic: bool,
    apex: Option<Point3>,
    cache: &FaceRayCache,
) -> Result<u32, CheckError>
where
    F: Fn(Point3) -> (f64, f64),
{
    if roots.is_empty() {
        return Ok(0);
    }
    let region = if let Some(region) = cache.uv.get() {
        region
    } else {
        let built = uv_region(topo, face_id, &project, v_periodic, apex)?;
        cache.uv.get_or_init(|| built)
    };
    let holes = &cache.uv_holes;
    let mut crossings = 0u32;
    for &t in roots {
        if t <= RAY_T_MIN {
            continue;
        }
        let hit = origin + direction * t;
        if uv_region_contains(region, holes, topo, face_id, hit, &project, v_periodic)? {
            crossings += 1;
        }
    }
    Ok(crossings)
}

/// A curved face's outer region in its `(u, v)`.
enum UvRegion {
    /// The whole surface: a wire of fewer than three distinct points.
    Whole,
    /// The outer loop.
    Bounded(UvLoop),
    /// A band with no seam: its outer loop and its one hole each wind the
    /// axis once, and the face lies between them.
    Band([UvLoop; 2]),
    /// A cone face whose outer loop winds the axis once, with no vertex at
    /// the apex and no hole winding with it: the face holds the apex, and lies
    /// between the loop and the apex's row (the second rim), less its holes.
    Cap([UvLoop; 2]),
}

/// Whether a loop of unwrapped `(u, v)` samples winds the axis once.
fn winds_once(loop_uv: &[(f64, f64)]) -> bool {
    let (Some(&(u0, _)), Some(&(un, _))) = (loop_uv.first(), loop_uv.last()) else {
        return false;
    };
    let turn = unwrap_angle(un, u0) - u0;
    loop_uv.len() >= 3 && (turn.abs() - TAU).abs() < 1e-6
}

/// Whether `(u, v)` lies between a band's two rims: a line along `v` from
/// it crosses the rims an odd number of times on one side.
fn band_contains(rims: &[Cow<'_, [(f64, f64)]>; 2], (u, v): (f64, f64)) -> bool {
    let mut above = 0;
    for rim in rims {
        for (i, &(ua, va)) in rim.iter().enumerate() {
            let (ub, vb) = rim[(i + 1) % rim.len()];
            let ub = unwrap_angle(ua, ub);
            let at = unwrap_angle(ua, u);
            if (ua <= at && at < ub) || (ub <= at && at < ua) {
                let f = (at - ua) / (ub - ua);
                if (vb - va).madd(f, va) > v {
                    above += 1;
                }
            }
        }
    }
    above % 2 == 1
}

/// The vertex of a torus face's outer wire on the torus's axis, where its
/// ring angle `u` is undefined: a horn torus's pinch, where a fillet's corner
/// patch closes. Its wire closes along that point's tube angle there, as a
/// pointed cone's does along its apex.
fn torus_axis_vertex(
    topo: &Topology,
    face_id: FaceId,
    tor: &brepkit_math::surfaces::ToroidalSurface,
) -> Result<Option<Point3>, CheckError> {
    let axis = tor.z_axis();
    let reach = brepkit_math::tolerance::Tolerance::new().linear
        * (tor.major_radius() + tor.minor_radius()).max(1.0);
    for oe in topo.wire(topo.face(face_id)?.outer_wire())?.edges() {
        let p = topo.vertex(topo.edge(oe.edge())?.start())?.point();
        let from_center = p - tor.center();
        if (from_center - axis * axis.dot(from_center)).length() <= reach {
            return Ok(Some(p));
        }
    }
    Ok(None)
}

/// Whether a hole of the face winds the axis once: a second rim, past
/// which the face does not reach.
fn has_winding_hole<F>(topo: &Topology, face_id: FaceId, project: &F) -> Result<bool, CheckError>
where
    F: Fn(Point3) -> (f64, f64),
{
    for &hole in topo.face(face_id)?.inner_wires() {
        if winds_once(&uv_loop(topo, hole, project, false)?.uv) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The outer region of a cylinder, cone or torus face in its `(u, v)`.
fn uv_region<F>(
    topo: &Topology,
    face_id: FaceId,
    project: &F,
    v_periodic: bool,
    apex: Option<Point3>,
) -> Result<UvRegion, CheckError>
where
    F: Fn(Point3) -> (f64, f64),
{
    let chords = wire_chords(topo, topo.face(face_id)?.outer_wire())?;

    // Detect degenerate boundary: a "full-surface" face whose wire has fewer
    // than 3 distinct vertices.
    let at = |p: Point3, q: Point3| (p - q).length_squared() < COINCIDENT_SQ;
    if chords.len() < 3 || chords.iter().all(|chord| at(chord.from, chords[0].from)) {
        return Ok(UvRegion::Whole);
    }

    let follow = follow_turns(v_periodic);
    let reader = Reader {
        project,
        follow: &follow,
    };
    // A pointed cone's wire runs up its seam to the apex and straight back,
    // which bounds nothing in (u, v): its region is the rim's run closed
    // along the apex row, as a pole closes a sphere cap.
    // The wire may start anywhere on it, so the chords are turned to end at
    // the apex first.
    let turn = apex
        .filter(|_| chords.len() >= 4)
        .and_then(|apex| chords.iter().position(|chord| at(chord.from, apex)));
    let outer = UvLoop::of(topo, chords.clone(), &reader)?;
    if !v_periodic && let &[hole] = topo.face(face_id)?.inner_wires() {
        let hole = UvLoop::of(topo, wire_chords(topo, hole)?, &reader)?;
        if winds_once(&outer.uv) && winds_once(&hole.uv) {
            return Ok(UvRegion::Band([outer, hole]));
        }
    }
    if let (Some(apex), Some(turn)) = (apex, turn) {
        let mut rim = chords;
        rim.rotate_left(turn + 1);
        rim.pop();
        let mut rim = UvLoop::of(topo, rim, &reader)?;
        let (_, v_apex) = project(apex);
        let (first_u, last_u) = (rim.uv[0].0, rim.uv[rim.uv.len() - 1].0);
        rim.uv.push((last_u, v_apex));
        rim.uv.push((first_u, v_apex));
        return Ok(UvRegion::Bounded(rim));
    }
    if let Some(apex) = apex
        && !v_periodic
        && winds_once(&outer.uv)
        && !has_winding_hole(topo, face_id, project)?
    {
        // Closed straight back across the turn, the loop would bound the
        // strip between itself and its first point's `v`.
        let (_, v_apex) = project(apex);
        let row = outer.uv.iter().map(|&(u, _)| (u, v_apex)).collect();
        return Ok(UvRegion::Cap([outer, UvLoop::row(row)]));
    }
    Ok(UvRegion::Bounded(outer))
}

/// Whether `p`, a point on the surface, lies in the region and outside the
/// face's holes, kept in `holes` from one point to the next.
fn uv_region_contains<F>(
    region: &UvRegion,
    holes: &Holes<UvLoop>,
    topo: &Topology,
    face_id: FaceId,
    p: Point3,
    project: &F,
    v_periodic: bool,
) -> Result<bool, CheckError>
where
    F: Fn(Point3) -> (f64, f64),
{
    let periodic = (true, v_periodic);
    let at = (p, project(p));
    let between = |[a, b]: &[UvLoop; 2]| -> Result<bool, CheckError> {
        let follow = follow_turns(v_periodic);
        let reader = Reader {
            project,
            follow: &follow,
        };
        let rims = [
            a.read_near(topo, p, at.1, &reader)?,
            b.read_near(topo, p, at.1, &reader)?,
        ];
        Ok(band_contains(&rims, at.1))
    };
    let in_outer = match region {
        UvRegion::Whole => true,
        UvRegion::Bounded(outer) => loop_holds(topo, outer, at, project, periodic)?,
        UvRegion::Band(rims) => return between(rims),
        UvRegion::Cap(rims) => between(rims)?,
    };
    if !in_outer {
        return Ok(false);
    }
    for hole in holes_of(holes, || uv_holes(topo, face_id, project, v_periodic))? {
        if loop_holds(topo, hole, at, project, periodic)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// A `(u, v)` loop's enclosed area, by the shoelace sum.
pub(super) fn uv_area(loop_uv: &[(f64, f64)]) -> f64 {
    let n = loop_uv.len();
    // Taken from the first point: far from the origin the products of raw
    // parameters round away a small loop's whole area.
    let Some(&(u0, v0)) = loop_uv.first() else {
        return 0.0;
    };
    (0..n)
        .map(|i| {
            let (a, b) = (loop_uv[i], loop_uv[(i + 1) % n]);
            (a.0 - u0).madd(b.1 - v0, -((b.0 - u0) * (a.1 - v0)))
        })
        .sum::<f64>()
        .abs()
        / 2.0
}

/// The area of a `(u, v)` loop's bounding box.
pub(super) fn uv_extent(loop_uv: &[(f64, f64)]) -> f64 {
    let (mut lo, mut hi) = (
        (f64::INFINITY, f64::INFINITY),
        (f64::NEG_INFINITY, f64::NEG_INFINITY),
    );
    for &(u, v) in loop_uv {
        lo = (lo.0.min(u), lo.1.min(v));
        hi = (hi.0.max(u), hi.1.max(v));
    }
    (hi.0 - lo.0).max(0.0) * (hi.1 - lo.1).max(0.0)
}

/// Whether `p`, a point on a face's surface, lies on the face: inside its
/// outer loop and outside its holes, read as the ray-cast classifier reads a
/// hit.
///
/// # Errors
///
/// Returns an error if topology lookups fail.
pub fn face_contains(topo: &Topology, face_id: FaceId, p: Point3) -> Result<bool, CheckError> {
    Ok(face_contains_each(topo, face_id, &[p])?
        .first()
        .copied()
        .unwrap_or(false))
}

/// [`face_contains`] for each of `points`, reading the face's boundary once.
///
/// # Errors
///
/// Returns an error if topology lookups fail.
pub fn face_contains_each(
    topo: &Topology,
    face_id: FaceId,
    points: &[Point3],
) -> Result<Vec<bool>, CheckError> {
    let face = topo.face(face_id)?;
    match face.surface() {
        FaceSurface::Plane { normal, .. } => {
            let region = std::cell::OnceCell::new();
            points
                .iter()
                .map(|&p| plane_face_holds(topo, face_id, p, *normal, &region))
                .collect()
        }
        FaceSurface::Cylinder(cyl) => {
            let project = |q: Point3| cyl.project_point(q);
            let region = uv_region(topo, face_id, &project, false, None)?;
            let holes = Holes::new();
            points
                .iter()
                .map(|&p| uv_region_contains(&region, &holes, topo, face_id, p, &project, false))
                .collect()
        }
        FaceSurface::Cone(cone) => {
            let project = |q: Point3| cone.project_point(q);
            let region = uv_region(topo, face_id, &project, false, Some(cone.apex()))?;
            let holes = Holes::new();
            points
                .iter()
                .map(|&p| uv_region_contains(&region, &holes, topo, face_id, p, &project, false))
                .collect()
        }
        FaceSurface::Torus(tor) => {
            let project = |q: Point3| tor.project_point_nearest(q);
            let apex = torus_axis_vertex(topo, face_id, tor)?;
            let region = uv_region(topo, face_id, &project, true, apex)?;
            let holes = Holes::new();
            points
                .iter()
                .map(|&p| uv_region_contains(&region, &holes, topo, face_id, p, &project, true))
                .collect()
        }
        FaceSurface::Sphere(_) => match SphereRegion::of(topo, face_id)? {
            Some(region) => {
                let holes = Holes::new();
                points
                    .iter()
                    .map(|&p| region.contains_with(&holes, topo, face_id, p))
                    .collect()
            }
            None => Ok(vec![true; points.len()]),
        },
        FaceSurface::Nurbs(surface) => {
            let region = NurbsFaceRegion::of(topo, face_id, surface)?;
            Ok(points
                .iter()
                .map(|&p| region.contains(surface, p))
                .collect())
        }
    }
}

/// Whether a NURBS face's outer wire bounds the whole of its surface, which
/// closes round `u` or `v`: the wire runs its seam once each way, and its
/// other edges are closed rims. Its loop in `(u, v)` need not fold flat: a
/// wall turned a whole turn that closes to a pole (a dome, an egg) has its
/// pole project to any `u`, which gives the loop a sliver of area.
fn bounds_whole_closed_surface(
    topo: &Topology,
    face_id: FaceId,
    surface: &brepkit_math::nurbs::surface::NurbsSurface,
) -> Result<bool, CheckError> {
    let cps = surface.control_points();
    let (Some(first), Some(last)) = (cps.first(), cps.last()) else {
        return Ok(false);
    };
    let size = cps
        .iter()
        .flatten()
        .fold(0.0_f64, |m, p| m.max((*p - first[0]).length()));
    let near = 1e-9 * size.max(1.0);
    let same = |a: &[Point3], b: &[Point3]| {
        a.len() == b.len() && a.iter().zip(b).all(|(p, q)| (*p - *q).length() <= near)
    };
    let closed_u = if clamped(surface.knots_u(), surface.degree_u()) {
        same(first, last)
    } else {
        ends_meet(surface, true, near)
    };
    let closed_v = if clamped(surface.knots_v(), surface.degree_v()) {
        cps.iter().all(|row| {
            row.first()
                .zip(row.last())
                .is_some_and(|(a, b)| (*a - *b).length() <= near)
        })
    } else {
        ends_meet(surface, false, near)
    };
    if closed_u == closed_v {
        return Ok(false);
    }
    // A closed rim bounds the whole surface only where it is the surface's
    // own end along its open direction: a band between two closed curves
    // round the middle of the wall has the same wire.
    let ends = surface_ends(surface, closed_u);
    let wire = topo.wire(topo.face(face_id)?.outer_wire())?;
    let mut seams = 0;
    for oe in wire.edges() {
        let edge = topo.edge(oe.edge())?;
        if edge.start() == edge.end() {
            let at = topo.vertex(edge.start())?.point();
            let on_end = rim_curve(edge.curve(), at)
                .is_some_and(|rim| ends.iter().flatten().any(|end| same_curve(&rim, end, near)));
            if !on_end {
                return Ok(false);
            }
            continue;
        }
        let uses: Vec<bool> = wire
            .edges()
            .iter()
            .filter(|o| o.edge() == oe.edge())
            .map(brepkit_topology::wire::OrientedEdge::is_forward)
            .collect();
        if uses.len() != 2 || uses[0] == uses[1] {
            return Ok(false);
        }
        seams += 1;
    }
    // Each seam use is counted once: one seam is two uses.
    Ok(seams == 2)
}

/// Whether a knot vector starts and ends with `degree + 1` equal knots, so
/// that the first and last control points lie on the curve's ends.
fn clamped(knots: &[f64], degree: usize) -> bool {
    let n = knots.len();
    let one = |run: &[f64]| run.iter().all(|k| k.to_bits() == run[0].to_bits());
    n > degree && one(&knots[..=degree]) && one(&knots[n - degree - 1..])
}

/// Whether a surface's two ends round `u` (when `round_u`) or round `v` are
/// one curve, within `near`. Periodic knots run on past the domain, and leave
/// the first and last control rows of a closed surface apart.
fn ends_meet(
    surface: &brepkit_math::nurbs::surface::NurbsSurface,
    round_u: bool,
    near: f64,
) -> bool {
    let (knots, degree, (lo, hi), (start, end)) = if round_u {
        (
            surface.knots_v(),
            surface.degree_v(),
            surface.domain_v(),
            surface.domain_u(),
        )
    } else {
        (
            surface.knots_u(),
            surface.degree_u(),
            surface.domain_u(),
            surface.domain_v(),
        )
    };
    let at = |round: f64, along: f64| {
        if round_u {
            surface.evaluate(round, along)
        } else {
            surface.evaluate(along, round)
        }
    };
    // Two rational pieces that agree at `2 degree + 1` places are the same.
    let places = 2 * degree.max(1);
    knots
        .windows(2)
        .filter(|span| span[1] > span[0] && span[0] >= lo && span[1] <= hi)
        .all(|span| {
            (0..=places).all(|k| {
                #[allow(clippy::cast_precision_loss)]
                let share = k as f64 / places as f64;
                let along = (span[1] - span[0]).madd(share, span[0]);
                (at(start, along) - at(end, along)).length() <= near
            })
        })
}

/// The two ends of a surface closed round `u` (when `closed_u`) or round
/// `v` along its open direction, as curves: an end row or column of its
/// control net, where its knots there are clamped. `None` for an end that
/// is not clamped, whose curve the net does not hold.
fn surface_ends(
    surface: &brepkit_math::nurbs::surface::NurbsSurface,
    closed_u: bool,
) -> [Option<brepkit_math::nurbs::curve::NurbsCurve>; 2] {
    let (cps, ws) = (surface.control_points(), surface.weights());
    let (open_knots, open_degree, knots, degree) = if closed_u {
        (
            surface.knots_v(),
            surface.degree_v(),
            surface.knots_u(),
            surface.degree_u(),
        )
    } else {
        (
            surface.knots_u(),
            surface.degree_u(),
            surface.knots_v(),
            surface.degree_v(),
        )
    };
    let clamped = |run: &[f64]| run.iter().all(|k| k.to_bits() == run[0].to_bits());
    let n = open_knots.len();
    let at_end = |last: bool| -> Option<brepkit_math::nurbs::curve::NurbsCurve> {
        let run = if last {
            &open_knots[n - open_degree - 1..]
        } else {
            &open_knots[..=open_degree]
        };
        if !clamped(run) {
            return None;
        }
        let (points, weights): (Vec<Point3>, Vec<f64>) = if closed_u {
            cps.iter()
                .zip(ws)
                .map(|(row, w)| {
                    let k = if last { row.len() - 1 } else { 0 };
                    (row[k], w[k])
                })
                .unzip()
        } else {
            let k = if last { cps.len() - 1 } else { 0 };
            (cps[k].clone(), ws[k].clone())
        };
        brepkit_math::nurbs::curve::NurbsCurve::new(degree, knots.to_vec(), points, weights).ok()
    };
    [at_end(false), at_end(true)]
}

/// A closed rim edge's curve as a B-spline from its vertex `at`: a circle or
/// an ellipse a whole turn from there, a B-spline as it is.
fn rim_curve(
    curve: &brepkit_topology::edge::EdgeCurve,
    at: Point3,
) -> Option<brepkit_math::nurbs::curve::NurbsCurve> {
    match curve {
        brepkit_topology::edge::EdgeCurve::NurbsCurve(n) => Some(n.clone()),
        brepkit_topology::edge::EdgeCurve::Circle(c) => {
            let t0 = c.project(at);
            brepkit_geometry::convert::circle_to_nurbs(c, t0, t0 + TAU).ok()
        }
        brepkit_topology::edge::EdgeCurve::Ellipse(e) => {
            let t0 = e.project(at);
            brepkit_geometry::convert::ellipse_to_nurbs(e, t0, t0 + TAU).ok()
        }
        brepkit_topology::edge::EdgeCurve::Line => None,
    }
}

/// Whether two B-splines are one curve, run the same way or opposite ways:
/// the same degree, knots to a common shift and scale, weights to a common
/// factor, and control points within `near`. Points on both at a few
/// parameters do not show it: a rational curve through each of them can
/// leave the other between them.
fn same_curve(
    a: &brepkit_math::nurbs::curve::NurbsCurve,
    b: &brepkit_math::nurbs::curve::NurbsCurve,
    near: f64,
) -> bool {
    let unit = |knots: &[f64]| -> Option<Vec<f64>> {
        let (lo, hi) = (*knots.first()?, *knots.last()?);
        (hi > lo).then(|| knots.iter().map(|k| (k - lo) / (hi - lo)).collect())
    };
    let (Some(ka), Some(kb)) = (unit(a.knots()), unit(b.knots())) else {
        return false;
    };
    if a.degree() != b.degree()
        || ka.len() != kb.len()
        || a.control_points().len() != b.control_points().len()
    {
        return false;
    }
    let (wa, wb) = (a.weights(), b.weights());
    let matches = |reverse: bool| {
        let pick = |i: usize| if reverse { wb.len() - 1 - i } else { i };
        let knots = ka.iter().enumerate().all(|(i, &x)| {
            let y = if reverse {
                1.0 - kb[kb.len() - 1 - i]
            } else {
                kb[i]
            };
            (x - y).abs() <= 1e-12
        });
        let scale = wb[pick(0)] / wa[0];
        knots
            && scale.is_finite()
            && scale > 0.0
            && wa
                .iter()
                .enumerate()
                .all(|(i, &w)| (w * scale - wb[pick(i)]).abs() <= 1e-12 * wb[pick(i)].abs())
            && a.control_points()
                .iter()
                .enumerate()
                .all(|(i, &p)| (p - b.control_points()[pick(i)]).length() <= near)
    };
    matches(false) || matches(true)
}

/// A sphere face's region, read in 3D from its outer loop (a sphere's
/// `(u, v)` is singular at its poles).
///
/// The outer loop's Newell normal points to the face's side of the loop. A
/// loop in one plane bounds exactly the sphere's part on that side; any
/// other loop is read by the parity of great-circle arcs ([`SphereRims`]),
/// and where that parity ties it bounds the points that project inside it
/// along that normal. A wire that only runs a seam out and back bounds
/// nothing, and the face is the whole sphere. Holes come off by
/// [`hit_in_sphere_hole`] where the parity does not count them.
pub struct SphereRegion {
    outer: Vec<Point3>,
    normal: Vec3,
    whole: bool,
    planar: bool,
    /// Set for a loop in no one plane.
    rims: Option<SphereRims>,
}

impl SphereRegion {
    /// `None` when the outer loop samples to fewer than three points.
    pub fn of(topo: &Topology, face_id: FaceId) -> Result<Option<Self>, CheckError> {
        let outer = face_polygon(topo, face_id)?;
        if outer.len() < 3 {
            return Ok(None);
        }
        // The wire runs about the sphere's outward normal on a reversed face
        // too, so its polygon normal points to the face's side of the loop.
        let normal = polygon_normal(&outer);
        let whole = wire_runs_out_and_back(topo, topo.face(face_id)?.outer_wire())?;
        // A loop in one plane bounds exactly the sphere's part on its side,
        // at any size; a polygon test would only add the chords' sagitta and
        // miss a cap larger than a hemisphere.
        let planar = loop_is_planar(&outer, normal);
        let rims = if whole || planar {
            None
        } else {
            SphereRims::of(topo, face_id)?
        };
        Ok(Some(Self {
            outer,
            normal,
            whole,
            planar,
            rims,
        }))
    }

    /// Whether `p`, a point on the sphere, lies on the face.
    pub fn contains(
        &self,
        topo: &Topology,
        face_id: FaceId,
        p: Point3,
    ) -> Result<bool, CheckError> {
        if let Some(inside) = self.rims.as_ref().and_then(|rims| rims.contains(p)) {
            return Ok(inside);
        }
        // Projected along the loop's own normal, not the nearest world axis:
        // a tilted face is not a graph over an axis plane, and the part of it
        // past the axis's silhouette projects outside its own boundary.
        let in_outer = self.whole
            || ((p - self.outer[0]).dot(self.normal) >= -HALF_SPACE_EPS
                && (self.planar || point_in_polygon_along(&p, &self.outer, self.normal)));
        Ok(in_outer && !hit_in_sphere_hole(topo, face_id, p, &self.outer, self.normal)?)
    }

    /// [`Self::contains`] with the face's holes kept in `holes` from one
    /// point to the next.
    pub fn contains_with(
        &self,
        holes: &Holes<Vec<Point3>>,
        topo: &Topology,
        face_id: FaceId,
        p: Point3,
    ) -> Result<bool, CheckError> {
        self.contains_within(holes, topo, face_id, p, HALF_SPACE_EPS)
    }

    /// [`Self::contains_with`] for a point that stands inside by more than
    /// the slack of the tests against a wire's plane: a point within that
    /// slack of the plane of the outline or of a hole is not inside.
    pub fn contains_strictly(
        &self,
        holes: &Holes<Vec<Point3>>,
        topo: &Topology,
        face_id: FaceId,
        p: Point3,
    ) -> Result<bool, CheckError> {
        self.contains_within(holes, topo, face_id, p, -HALF_SPACE_EPS)
    }

    /// Whether `p` lies on the face, a point within `slack` of the plane of
    /// the outline taken as inside, and one within it of a hole's plane as
    /// outside the hole.
    fn contains_within(
        &self,
        holes: &Holes<Vec<Point3>>,
        topo: &Topology,
        face_id: FaceId,
        p: Point3,
        slack: f64,
    ) -> Result<bool, CheckError> {
        if let Some(inside) = self.rims.as_ref().and_then(|rims| rims.contains(p)) {
            return Ok(inside);
        }
        let in_outer = self.whole
            || ((p - self.outer[0]).dot(self.normal) >= -slack
                && (self.planar || point_in_polygon_along(&p, &self.outer, self.normal)));
        if !in_outer {
            return Ok(false);
        }
        let holes = holes_of(holes, || face_holes(topo, face_id))?;
        Ok(!in_sphere_hole(holes, p, &self.outer, self.normal, slack))
    }
}

/// Angular band, in radians, within which a crossing touches a vertex, an
/// end of the test arc or a rim tangentially, leaving its parity unread.
const SPHERE_GRAZE: f64 = 1e-9;

/// Chords an ellipse or NURBS edge on a sphere is read as: a quarter turn
/// of a circle strays under 1e-4 of the radius from the arcs they stand for.
const CURVE_CHORDS: u32 = 64;

/// A sphere face's edges read on the sphere, holes included, and points
/// just inside its outer wire. A circle is an arc of itself; a line is a
/// chord standing for the great-circle arc it projects to from the centre;
/// an ellipse or NURBS curve, which lies on the sphere, is a run of such
/// chords between points along it.
struct SphereRims {
    center: Point3,
    radius: f64,
    rims: Vec<SphereRim>,
    inside: Vec<Point3>,
}

enum SphereRim {
    /// Centre, in-plane axes and radius of the circle, and its span.
    Arc {
        center: Vec3,
        u: Vec3,
        v: Vec3,
        radius: f64,
        t0: f64,
        span: f64,
    },
    /// Ends, from the sphere's centre.
    Chord(Vec3, Vec3),
}

impl SphereRims {
    /// `None` when the face is not on a sphere.
    fn of(topo: &Topology, face_id: FaceId) -> Result<Option<Self>, CheckError> {
        use brepkit_topology::edge::EdgeCurve;
        let face = topo.face(face_id)?;
        let FaceSurface::Sphere(sphere) = face.surface() else {
            return Ok(None);
        };
        let (center, radius) = (sphere.center(), sphere.radius());
        let on_sphere = |q: Point3| {
            let d = q - center;
            let len = d.length();
            (len > 0.0).then(|| center + d * (radius / len))
        };
        let mut rims = Vec::new();
        // (length, point on the sphere, direction of travel) at a quarter,
        // a half and three quarters along each outer edge.
        let mut marks: Vec<(f64, Point3, Vec3)> = Vec::new();
        let wires = std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied());
        for (w, wid) in wires.enumerate() {
            let wire = topo.wire(wid)?;
            for oe in wire.edges() {
                // A wire that runs an edge out and back (a seam) has the
                // face on both sides of it: the edge crosses any arc as
                // often each way and drops out of the parity.
                if wire
                    .edges()
                    .iter()
                    .filter(|o| o.edge() == oe.edge())
                    .count()
                    > 1
                {
                    continue;
                }
                let edge = topo.edge(oe.edge())?;
                let (a, b) = (
                    topo.vertex(edge.start())?.point(),
                    topo.vertex(edge.end())?.point(),
                );
                let sign = if oe.is_forward() { 1.0 } else { -1.0 };
                match edge.curve() {
                    EdgeCurve::Line => {
                        rims.push(SphereRim::Chord(a - center, b - center));
                        if w == 0 {
                            for f in [0.25, 0.5, 0.75] {
                                if let Some(q) = on_sphere(a + (b - a) * f) {
                                    marks.push(((b - a).length(), q, (b - a) * sign));
                                }
                            }
                        }
                    }
                    EdgeCurve::Circle(c) => {
                        let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
                        rims.push(SphereRim::Arc {
                            center: c.center() - center,
                            u: c.u_axis(),
                            v: c.v_axis(),
                            radius: c.radius(),
                            t0,
                            span: t1 - t0,
                        });
                        if w == 0 {
                            // A closed rim's domain starts at its circle's
                            // own origin, which may be its vertex.
                            let from = if (a - b).length() < 1e-9 {
                                c.project(a)
                            } else {
                                t0
                            };
                            for f in [0.25, 0.5, 0.75] {
                                let t = (t1 - t0).madd(f, from);
                                marks.push((
                                    c.radius() * (t1 - t0),
                                    c.evaluate(t),
                                    c.tangent(t) * sign,
                                ));
                            }
                        }
                    }
                    curve @ (EdgeCurve::Ellipse(_) | EdgeCurve::NurbsCurve(_)) => {
                        let (t0, t1) = curve.domain_with_endpoints(a, b);
                        let at = |f: f64| (t1 - t0).madd(f, t0);
                        let mut from = a;
                        let mut length = 0.0;
                        for i in 1..=CURVE_CHORDS {
                            let to = if i == CURVE_CHORDS {
                                b
                            } else {
                                curve.evaluate_with_endpoints(
                                    at(f64::from(i) / f64::from(CURVE_CHORDS)),
                                    a,
                                    b,
                                )
                            };
                            rims.push(SphereRim::Chord(from - center, to - center));
                            length += (to - from).length();
                            from = to;
                        }
                        if w == 0 {
                            // Each mark at a chord's middle, clear of the
                            // points between chords. A descending domain runs
                            // the curve against its tangent.
                            let n = f64::from(CURVE_CHORDS);
                            let along = if t1 < t0 { -sign } else { sign };
                            for f in [0.25, 0.5, 0.75] {
                                let t = at(((f * n).floor() + 0.5) / n);
                                if let Some(q) = on_sphere(curve.evaluate_with_endpoints(t, a, b)) {
                                    marks.push((
                                        length,
                                        q,
                                        curve.tangent_with_endpoints(t, a, b) * along,
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut region = Self {
            center,
            radius,
            rims,
            inside: Vec::new(),
        };
        // The wire runs about the sphere's outward normal, so the face lies
        // to the left of each edge seen from outside. A point that far left
        // is inside only when the arc to it from as far right crosses the
        // edge alone: on a face narrower than the step it crosses the far
        // side too, and the step shrinks.
        marks.sort_by(|x, y| y.0.total_cmp(&x.0));
        for (len, mid, along) in marks.into_iter().take(6) {
            let n = mid - center;
            let Ok(left) = n.cross(along).normalize() else {
                continue;
            };
            let mut step = 1e-3 * len.min(radius);
            for _ in 0..3 {
                if let (Some(q), Some(out)) =
                    (on_sphere(mid + left * step), on_sphere(mid - left * step))
                    && region.crossings(out, q) == Some(1)
                {
                    region.inside.push(q);
                    break;
                }
                step /= 16.0;
            }
        }
        Ok(Some(region))
    }

    /// Whether `p`, on the sphere, lies on the face: the great-circle arc
    /// from `p` to a point inside crosses the edges an even number of
    /// times. The points inside vote, and at least two must carry it;
    /// `None` on a tie, or when fewer than two arcs clear the vertices.
    fn contains(&self, p: Point3) -> Option<bool> {
        let (mut on, mut off) = (0_u32, 0_u32);
        for &q in &self.inside {
            let Some(crossings) = self.crossings(p, q) else {
                continue;
            };
            if crossings % 2 == 0 {
                on += 1;
            } else {
                off += 1;
            }
            if on >= 2 && off == 0 {
                return Some(true);
            }
            if off >= 2 && on == 0 {
                return Some(false);
            }
        }
        match on.cmp(&off) {
            std::cmp::Ordering::Greater if on >= 2 => Some(true),
            std::cmp::Ordering::Less if off >= 2 => Some(false),
            _ => None,
        }
    }

    /// Crossings of the minor great-circle arc from `p` to `q` with the
    /// edges; `None` when it touches a vertex or an edge tangentially,
    /// or when `p` lies on an edge.
    fn crossings(&self, p: Point3, q: Point3) -> Option<u32> {
        let (pv, qv) = (p - self.center, q - self.center);
        let rr = self.radius * self.radius;
        let g = pv.cross(qv);
        if g.length() < SPHERE_GRAZE * rr {
            return None;
        }
        let g = g.normalize().ok()?;
        // Whether `x`, on the sphere and in the test arc's plane, lies on
        // the arc between `p` and `q`.
        let on_path = |x: Vec3| -> Option<bool> {
            let (s0, s1) = (pv.cross(x).dot(g) / rr, x.cross(qv).dot(g) / rr);
            if (s0.abs() < SPHERE_GRAZE && pv.dot(x) > 0.0)
                || (s1.abs() < SPHERE_GRAZE && qv.dot(x) > 0.0)
            {
                return None;
            }
            Some(s0 > 0.0 && s1 > 0.0)
        };
        let mut count = 0;
        for rim in &self.rims {
            match *rim {
                SphereRim::Arc {
                    center,
                    u,
                    v,
                    radius,
                    t0,
                    span,
                } => {
                    // g . x(t) = 0 along the circle x(t) = center + radius
                    // (cos t u + sin t v).
                    let (a, b, d) = (radius * g.dot(u), radius * g.dot(v), g.dot(center));
                    let m = a.hypot(b);
                    if m < SPHERE_GRAZE * self.radius {
                        if d.abs() < SPHERE_GRAZE * self.radius {
                            return None;
                        }
                        continue;
                    }
                    let c = -d / m;
                    if (c.abs() - 1.0).abs() <= SPHERE_GRAZE {
                        return None;
                    }
                    if c.abs() > 1.0 {
                        continue;
                    }
                    let (phi, w) = (b.atan2(a), c.acos());
                    let closed = span >= std::f64::consts::TAU - 1e-12;
                    for t in [phi + w, phi - w] {
                        let rel = (t - t0).rem_euclid(std::f64::consts::TAU);
                        // A rim's end leaves the parity unread only on the
                        // test arc: the great circle through it meets far
                        // vertices too, as a small circle's pole.
                        let at_end = !closed
                            && (rel < SPHERE_GRAZE
                                || std::f64::consts::TAU - rel < SPHERE_GRAZE
                                || (rel - span).abs() < SPHERE_GRAZE);
                        if (at_end || rel <= span)
                            && on_path(center + (u * t.cos() + v * t.sin()) * radius)?
                        {
                            if at_end {
                                return None;
                            }
                            count += 1;
                        }
                    }
                }
                SphereRim::Chord(a, b) => {
                    let h = a.cross(b);
                    let Ok(h) = h.normalize() else {
                        continue;
                    };
                    let Ok(dir) = g.cross(h).normalize() else {
                        return None;
                    };
                    let x0 = dir * self.radius;
                    for x in [x0, -x0] {
                        let (s0, s1) = (
                            a.cross(x).dot(h) / (a.length() * self.radius),
                            x.cross(b).dot(h) / (b.length() * self.radius),
                        );
                        let at_end = (s0.abs() < SPHERE_GRAZE && a.dot(x) > 0.0)
                            || (s1.abs() < SPHERE_GRAZE && b.dot(x) > 0.0);
                        if (at_end || (s0 > 0.0 && s1 > 0.0)) && on_path(x)? {
                            if at_end {
                                return None;
                            }
                            count += 1;
                        }
                    }
                }
            }
        }
        Some(count)
    }
}

/// Count a ray's crossings of a sphere face.
///
/// # Errors
///
/// Returns an error if topology lookups fail.
fn count_3d_polygon_crossings(
    topo: &Topology,
    face_id: FaceId,
    origin: Point3,
    direction: Vec3,
    roots: &SmallVec<[f64; 4]>,
    region: &std::cell::OnceCell<Option<SphereRegion>>,
) -> Result<u32, CheckError> {
    if roots.is_empty() {
        return Ok(0);
    }
    let region = if let Some(region) = region.get() {
        region
    } else {
        let built = SphereRegion::of(topo, face_id)?;
        region.get_or_init(|| built)
    };
    let Some(region) = region else {
        return Ok(0);
    };
    let mut crossings = 0u32;
    for &t in roots {
        if t > RAY_T_MIN && region.contains(topo, face_id, origin + direction * t)? {
            crossings += 1;
        }
    }
    Ok(crossings)
}

/// Count ray crossings for a single face, dispatching by surface type.
///
/// For plane faces, uses the ray's hit on the plane, read on the face's edges.
/// For analytic curved faces, uses ray-surface intersection + UV containment.
/// For sphere faces, uses 3D polygon containment (avoids UV pole singularity).
/// For NURBS faces, uses line-surface intersection, patch by patch. `cache`
/// keeps what a face builds from one ray to the next,
/// and `unsure` is set when the ray grazes a NURBS face, so that its count of
/// crossings there may be wrong.
///
/// # Errors
///
/// Returns an error if topology lookups or intersection computations fail.
#[allow(clippy::too_many_lines)]
pub fn count_face_ray_crossings(
    topo: &Topology,
    face_id: FaceId,
    origin: Point3,
    direction: Vec3,
    cache: &FaceRayCache,
    unsure: &mut bool,
) -> Result<u32, CheckError> {
    let face = topo.face(face_id)?;
    match face.surface() {
        FaceSurface::Plane { normal, d } => {
            let Some(t) = ray_surface::ray_plane(origin, direction, *normal, *d) else {
                return Ok(0);
            };
            let hit = origin + direction * t;
            plane_face_holds(topo, face_id, hit, *normal, &cache.plane).map(u32::from)
        }
        FaceSurface::Cylinder(cyl) => {
            let cyl = cyl.clone();
            let roots = ray_surface::ray_cylinder(origin, direction, &cyl);
            count_analytic_crossings(
                topo,
                face_id,
                origin,
                direction,
                &roots,
                |p| cyl.project_point(p),
                false,
                None,
                cache,
            )
        }
        FaceSurface::Cone(cone) => {
            let cone = cone.clone();
            let roots = ray_surface::ray_cone(origin, direction, &cone);
            count_analytic_crossings(
                topo,
                face_id,
                origin,
                direction,
                &roots,
                |p| cone.project_point(p),
                false,
                Some(cone.apex()),
                cache,
            )
        }
        FaceSurface::Sphere(sph) => {
            let sph = sph.clone();
            let roots = ray_surface::ray_sphere(origin, direction, &sph);
            count_3d_polygon_crossings(topo, face_id, origin, direction, &roots, &cache.sphere)
        }
        FaceSurface::Torus(tor) => {
            let tor = tor.clone();
            let roots = ray_surface::ray_torus(origin, direction, &tor);
            let apex = torus_axis_vertex(topo, face_id, &tor)?;
            count_analytic_crossings(
                topo,
                face_id,
                origin,
                direction,
                &roots,
                |p| tor.project_point_nearest(p),
                true,
                apex,
                cache,
            )
        }
        FaceSurface::Nurbs(surface) => {
            ray_crossings_nurbs(topo, face_id, origin, direction, surface, cache, unsure)
        }
    }
}

/// Whether `hit`, on a plane face's plane, lies inside the face.
///
/// It is read on the face's own curves. On the boundary, or where a B-spline
/// edge has no region (see [`face_region_2d`]), it is read on their chords.
///
/// [`face_region_2d`]: brepkit_topology::planar::face_region_2d
fn plane_face_holds(
    topo: &Topology,
    face_id: FaceId,
    hit: Point3,
    normal: Vec3,
    region: &std::cell::OnceCell<Option<PlaneRegion>>,
) -> Result<bool, CheckError> {
    if let Some(inside) = plane_hit_inside(topo, face_id, hit, normal)? {
        return Ok(inside);
    }
    let region = if let Some(region) = region.get() {
        region
    } else {
        let built = PlaneRegion::of(topo, face_id, normal)?;
        region.get_or_init(|| built)
    };
    if let Some(region) = region
        && let Some(inside) = region.side(topo, face_id, hit)?
    {
        return Ok(inside);
    }
    let verts = face_polygon(topo, face_id)?;
    Ok(verts.len() >= 3
        && point_in_polygon_3d(&hit, &verts, &normal)
        && !hit_in_inner_wire_3d(topo, face_id, hit, &normal)?)
}

/// A plane face's region, drawn in a frame of its plane at one of the face's
/// vertices.
struct PlaneRegion {
    frame: brepkit_math::frame::Frame3,
    chords: FlatOutline,
    /// The region on the edges themselves, which costs a Bezier piece for
    /// each knot span: built for the first point close to an edge. `None`
    /// where a B-spline edge has no region.
    exact: std::cell::OnceCell<Option<brepkit_topology::planar::PlanarRegion>>,
}

impl PlaneRegion {
    /// `None` where the outline has no edge or the plane no normal.
    fn of(topo: &Topology, face_id: FaceId, normal: Vec3) -> Result<Option<Self>, CheckError> {
        let face = topo.face(face_id)?;
        let Some(first) = topo.wire(face.outer_wire())?.edges().first() else {
            return Ok(None);
        };
        let at = topo.vertex(topo.edge(first.edge())?.start())?.point();
        let Ok(frame) = brepkit_math::frame::Frame3::from_normal(at, normal) else {
            return Ok(None);
        };
        let wires: Vec<WireId> = std::iter::once(face.outer_wire())
            .chain(face.inner_wires().iter().copied())
            .collect();
        Ok(Some(Self {
            frame,
            chords: FlatOutline::of(topo, &wires)?,
            exact: std::cell::OnceCell::new(),
        }))
    }

    /// The side of the boundary `p` lies on, `None` on it.
    fn side(&self, topo: &Topology, face: FaceId, p: Point3) -> Result<Option<bool>, CheckError> {
        let tol = brepkit_math::tolerance::Tolerance::new().linear;
        let (at, x, y) = (self.frame.origin, self.frame.x, self.frame.y);
        let flat = Point2::new((p - at).dot(x), (p - at).dot(y));
        if let Some(inside) = self
            .chords
            .holds(at + x * flat.x() + y * flat.y(), (x, y), tol)
        {
            return Ok(Some(inside));
        }
        let exact = if let Some(exact) = self.exact.get() {
            exact
        } else {
            let built = brepkit_topology::planar::face_region_2d(topo, face, at, x, y, tol)?;
            self.exact.get_or_init(|| built)
        };
        Ok(exact.as_ref().and_then(|exact| exact.side(flat, tol)))
    }
}

/// Whether a plane hit lies inside its face, read on the face's own lines
/// and arcs rather than on chords of them. `None` when an edge is a NURBS
/// curve or the hit lies on the boundary.
///
/// # Errors
///
/// Returns an error if a topology lookup fails.
pub fn plane_hit_inside(
    topo: &Topology,
    face_id: FaceId,
    hit: Point3,
    normal: Vec3,
) -> Result<Option<bool>, CheckError> {
    let Ok(frame) = brepkit_math::frame::Frame3::from_normal(hit, normal) else {
        return Ok(None);
    };
    let Some(mut pieces) =
        brepkit_topology::planar::face_boundary_2d(topo, face_id, hit, frame.x, frame.y)?
    else {
        return Ok(None);
    };
    let tol = brepkit_math::tolerance::Tolerance::new().linear;
    // One piece for each edge, wire by wire.
    let face = topo.face(face_id)?;
    let (mut closing, mut from) = (Vec::new(), 0);
    for wire in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        let to = (from + topo.wire(wire)?.edges().len()).min(pieces.len());
        closing.extend(brepkit_math::region2d::closing_segments(
            &pieces[from..to],
            tol,
        ));
        from = to;
    }
    pieces.extend(closing);
    Ok(brepkit_math::region2d::point_in_region(
        &pieces,
        Point2::new(0.0, 0.0),
        tol,
    ))
}

/// What a face's ray crossings build once and keep from one ray to the
/// next: a plane or sphere face's region, a cylinder, cone or torus face's
/// loops in its `(u, v)`, or a NURBS face's surface cut into the Bezier
/// patches the ray is tested against, its periods and its boundary in the
/// patch's parameters.
#[derive(Default)]
pub struct FaceRayCache {
    uv: std::cell::OnceCell<UvRegion>,
    uv_holes: Holes<UvLoop>,
    plane: std::cell::OnceCell<Option<PlaneRegion>>,
    sphere: std::cell::OnceCell<Option<SphereRegion>>,
    nurbs:
        std::cell::OnceCell<Option<std::sync::Arc<brepkit_math::nurbs::intersection::RaySurface>>>,
    nurbs_periods: std::cell::OnceCell<(Option<f64>, Option<f64>)>,
    nurbs_uv: std::cell::OnceCell<Option<NurbsUvBoundary>>,
    /// A NURBS face's region for the on-boundary test, `None` where it did
    /// not build.
    pub(crate) nurbs_region: std::cell::OnceCell<Option<NurbsFaceRegion>>,
}

/// A NURBS face's outer and hole polygons in its patch's parameters; `None`
/// in the cache for a face whose outer polygon has under three points. The
/// outer polygon is `None` for a face whose outer wire bounds the whole of
/// its surface (see [`bounds_whole_closed_surface`]): its holes still bound
/// it.
struct NurbsUvBoundary {
    outer: Option<UvLoop>,
    holes: Vec<UvLoop>,
}

/// Whether a face's outline runs out along an edge and straight back at two
/// places: a wall closed round on itself that shrinks to a point at both ends,
/// its seam run out to each. Its outline drawn as a polygon in `(u, v)` has no
/// side there that the surface's own side would close.
fn turns_back_twice(topo: &Topology, face_id: FaceId) -> Result<bool, CheckError> {
    let edges = topo.wire(topo.face(face_id)?.outer_wire())?.edges();
    let next = edges.iter().cycle().skip(1);
    let turns = edges
        .iter()
        .zip(next)
        .filter(|(out, back)| out.edge() == back.edge() && out.is_forward() != back.is_forward());
    Ok(edges.len() > 2 && turns.count() > 1)
}

/// Count ray crossings for a NURBS face using ray-surface intersection.
///
/// The ray is tested against each Bezier patch's control hull, so a
/// crossing inside a knot span however narrow is found; a grid of the
/// whole domain passes over a feature that spans a sliver of it. A surface
/// the patches cannot hold (a weight not positive) is sampled on that grid,
/// and the ray is unsure of its count there.
fn ray_crossings_nurbs(
    topo: &Topology,
    face_id: FaceId,
    origin: Point3,
    direction: Vec3,
    surface: &brepkit_math::nurbs::surface::NurbsSurface,
    cache: &FaceRayCache,
    unsure: &mut bool,
) -> Result<u32, CheckError> {
    let patches = cache.nurbs.get_or_init(|| surface.ray_surface());
    let hits = if let Some(patches) = patches {
        let found = patches.hits(origin, direction, NURBS_HIT_REACH);
        *unsure |= found.grazed;
        // `hits` reads `t` along the unit direction.
        let scale = direction.length();
        found
            .hits
            .iter()
            .map(|h| (h.t / scale, h.u, h.v))
            .filter(|&(t, _, _)| t > RAY_T_MIN)
            .collect()
    } else {
        // The grid can pass over a crossing inside a narrow knot span.
        *unsure = true;
        ray_surface::ray_nurbs(origin, direction, surface, 20)?
    };
    if hits.is_empty() {
        return Ok(0);
    }

    if turns_back_twice(topo, face_id)?
        && let Some(region) = cache
            .nurbs_region
            .get_or_init(|| NurbsFaceRegion::of(topo, face_id, surface).ok())
    {
        let mut crossings = 0;
        for &(_, u, v) in &hits {
            crossings += u32::from(region.contains_at((u, v)));
            *unsure |= region.beside_edge_at(surface, (u, v));
        }
        return Ok(crossings);
    }

    let periods = *cache.nurbs_periods.get_or_init(|| nurbs_periods(surface));
    // Each point is unwrapped against the one before it, so a wire running
    // along a closed patch's seam reads at both of its parameter ends rather
    // than folding across the patch.
    let reader = Reader {
        project: &|p| surface.project_point(p),
        follow: &|prev, next| {
            (
                unwrap_by(prev.0, next.0, periods.0),
                unwrap_by(prev.1, next.1, periods.1),
            )
        },
    };
    // The boundary is projected once per face, on its first hit: it does not
    // depend on the ray.
    let uv = &cache.nurbs_uv;
    let boundary = if let Some(boundary) = uv.get() {
        boundary
    } else {
        let outline = wire_chords(topo, topo.face(face_id)?.outer_wire())?;
        let boundary = if outline.len() < 3 {
            None
        } else {
            // A wall bounded by its rims and seam is the whole surface, its
            // pole (a dome's, an egg's) projecting to any `u`.
            let outer = if bounds_whole_closed_surface(topo, face_id, surface)? {
                None
            } else {
                Some(UvLoop::of(topo, outline, &reader)?)
            };
            let mut holes = Vec::new();
            for &iw in topo.face(face_id)?.inner_wires() {
                let hole = wire_chords(topo, iw)?;
                if hole.len() >= 3 {
                    holes.push(UvLoop::of(topo, hole, &reader)?);
                }
            }
            Some(NurbsUvBoundary { outer, holes })
        };
        uv.get_or_init(|| boundary)
    };
    let Some(NurbsUvBoundary { outer, holes }) = boundary else {
        // Full-surface face — every forward hit is a crossing.
        #[allow(clippy::cast_possible_truncation)]
        return Ok(hits.len() as u32);
    };

    let mut crossings = 0u32;
    for &(t, u, v) in &hits {
        let hit = origin + direction * t;
        let inside = |drawn: &UvLoop| -> Result<bool, CheckError> {
            let polygon = drawn.read_near(topo, hit, (u, v), &reader)?;
            Ok(in_nurbs_uv_polygon((u, v), &polygon, periods))
        };
        if let Some(outer) = outer
            && !inside(outer)?
        {
            continue;
        }
        let mut held = true;
        for hole in holes {
            held &= !inside(hole)?;
        }
        crossings += u32::from(held);
    }

    Ok(crossings)
}

/// A closed NURBS patch's period in each direction: its parameter span
/// where its two ends are one curve.
pub fn nurbs_periods(
    surface: &brepkit_math::nurbs::surface::NurbsSurface,
) -> (Option<f64>, Option<f64>) {
    let near = 1e-7;
    let span = |(lo, hi): (f64, f64)| hi - lo;
    let closed_u = if clamped(surface.knots_u(), surface.degree_u()) {
        surface.is_periodic_u() && ends_meet(surface, true, near)
    } else {
        ends_meet(surface, true, near)
    };
    let closed_v = if clamped(surface.knots_v(), surface.degree_v()) {
        surface.is_periodic_v() && ends_meet(surface, false, near)
    } else {
        ends_meet(surface, false, near)
    };
    (
        closed_u.then(|| span(surface.domain_u())),
        closed_v.then(|| span(surface.domain_v())),
    )
}

/// `next` moved by whole periods to lie within half a period of `prev`.
fn unwrap_by(prev: f64, next: f64, period: Option<f64>) -> f64 {
    period.map_or(next, |p| p.madd(-((next - prev) / p).round(), next))
}

/// Whether a patch point lies in an unwrapped polygon, read at the period
/// copy nearest the polygon's centre.
fn in_nurbs_uv_polygon(
    (u, v): (f64, f64),
    poly: &[(f64, f64)],
    periods: (Option<f64>, Option<f64>),
) -> bool {
    let middle = |of: fn(&(f64, f64)) -> f64| {
        let (lo, hi) = poly
            .iter()
            .map(of)
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| {
                (lo.min(x), hi.max(x))
            });
        f64::midpoint(lo, hi)
    };
    let test = Point2::new(
        unwrap_by(middle(|q| q.0), u, periods.0),
        unwrap_by(middle(|q| q.1), v, periods.1),
    );
    let poly: Vec<Point2> = poly.iter().map(|&(u, v)| Point2::new(u, v)).collect();
    point_in_polygon(test, &poly)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use std::f64::consts::FRAC_PI_2;

    use super::*;
    use brepkit_math::surfaces::ToroidalSurface;

    /// A pocket corner's spindle torus (major 0.1, minor 2.45): a point on
    /// the tube swung across the axis takes that tube's parameters, and a
    /// point on the near tube keeps its projection.
    #[test]
    fn a_spindle_torus_point_takes_its_own_tube_parameters() {
        let tor = ToroidalSurface::new(Point3::new(41.0, 17.0, 4.7), 0.1, 2.45).unwrap();
        for (u, v) in [(2.3, 4.0), (0.4, 3.6), (5.9, 2.9)] {
            assert!(0.1 + 2.45 * f64::cos(v) < 0.0);
            let p = tor.evaluate(u, v);
            let (pu, pv) = tor.project_point_nearest(p);
            assert!((tor.evaluate(pu, pv) - p).length() < 1e-9, "({u}, {v})");
            assert!(
                pv > FRAC_PI_2 && pv < 3.0 * FRAC_PI_2,
                "({u}, {v}) read at v {pv}"
            );
        }
        let p = tor.evaluate(0.3, 5.5);
        let (pu, pv) = tor.project_point_nearest(p);
        assert!((pu - 0.3).abs() < 1e-9 && (pv - 5.5).abs() < 1e-9);
    }

    /// A square plate whose corners a file leaves open by 1e-5: the first ray
    /// from the point runs out through the gap at one of them.
    #[test]
    fn a_ray_out_through_an_open_corner_of_a_flat_face_is_counted() {
        use brepkit_math::frame::Frame3;
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::Face;
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};

        let (normal, gap) = (Vec3::new(0.0, 0.0, 1.0), 1e-5);
        let origin = Point3::new(0.0, 0.0, 0.0);
        let frame = Frame3::from_normal(origin, normal).unwrap();
        // The first ray runs at 0.613 in the plane's frame, so 0.4 from a side.
        let (sin, cos) = (0.613_f64 - 0.4).sin_cos();
        let (along, up) = (frame.x * cos + frame.y * sin, frame.y * cos - frame.x * sin);
        let at = |a: f64, b: f64| origin + along * a + up * b;
        let corners = [at(0.0, 0.0), at(1.0, 0.0), at(1.0, 1.0), at(0.0, 1.0)];
        let mut topo = Topology::new();
        let edges = (0..4)
            .map(|i| {
                let (a, b) = (corners[i], corners[(i + 1) % 4]);
                let a_vertex = topo.add_vertex(Vertex::new(a, 1e-7));
                let b_vertex = topo.add_vertex(Vertex::new(b + (a - b) * gap, 1e-7));
                let edge = Edge::new(a_vertex, b_vertex, EdgeCurve::Line);
                OrientedEdge::new(topo.add_edge(edge), true)
            })
            .collect();
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        let plane = FaceSurface::Plane { normal, d: 0.0 };
        let face = topo.add_face(Face::new(wire, vec![], plane));
        let (sin, cos) = 0.4_f64.sin_cos();
        for (far, inside) in [(-0.4, true), (0.4, false)] {
            let p = at(1.0 + far * cos, 1.0 - 0.5 * gap + far * sin);
            let read = plane_hit_inside(&topo, face, p, normal).unwrap();
            assert_eq!(read, Some(inside), "{far} along the ray from the gap");
        }
    }

    /// A patch round a unit sphere's pole whose rim dips below the equator is
    /// no graph over the equator's plane: near a low corner a vertical line
    /// meets it twice. Its rim is eight great-circle arcs held as NURBS,
    /// between corners an eighth of a turn apart at heights 0.5 and -0.3 in
    /// turn. A point below the rim, whose twin above it lies on the patch,
    /// reads off it.
    #[test]
    fn a_patch_rimmed_by_nurbs_arcs_reads_both_sides_of_the_sphere() {
        use std::f64::consts::{FRAC_PI_4, TAU};

        use brepkit_geometry::convert::curve_to_nurbs::circle_to_nurbs;
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::SphericalSurface;
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::Face;
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};

        let mut topo = Topology::new();
        let origin = Point3::new(0.0, 0.0, 0.0);
        let corners: Vec<Point3> = (0..8)
            .map(|k| {
                let z: f64 = if k % 2 == 0 { 0.5 } else { -0.3 };
                let (s, c) = (f64::from(k) * FRAC_PI_4).sin_cos();
                let r = (1.0 - z * z).sqrt();
                Point3::new(r * c, r * s, z)
            })
            .collect();
        let vertices: Vec<_> = corners
            .iter()
            .map(|&p| topo.add_vertex(Vertex::new(p, 1e-7)))
            .collect();
        let mut edges = Vec::new();
        for k in 0..8 {
            let (a, b) = (corners[k], corners[(k + 1) % 8]);
            let normal = (a - origin).cross(b - origin).normalize().unwrap();
            let circle = Circle3D::new(origin, normal, 1.0).unwrap();
            let t0 = circle.project(a);
            let t1 = t0 + (circle.project(b) - t0).rem_euclid(TAU);
            let arc = circle_to_nurbs(&circle, t0, t1).unwrap();
            let e = topo.add_edge(Edge::new(
                vertices[k],
                vertices[(k + 1) % 8],
                EdgeCurve::NurbsCurve(arc),
            ));
            edges.push(OrientedEdge::new(e, true));
        }
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        let sphere = SphericalSurface::new(origin, 1.0).unwrap();
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Sphere(sphere)));

        let below = Point3::new(0.897_531_44, 0.392_985_12, -0.2);
        let above = Point3::new(below.x(), below.y(), 0.2);
        assert!(!face_contains(&topo, face, below).unwrap());
        assert!(face_contains(&topo, face, above).unwrap());
        assert!(face_contains(&topo, face, Point3::new(0.0, 0.0, 1.0)).unwrap());
        assert!(!face_contains(&topo, face, Point3::new(0.0, 0.0, -1.0)).unwrap());
    }

    /// A whole patch through (k, u, z_k) for k = 0..=8 along a cubic `v`,
    /// flat but for (4, u, 1), whose interior knots sit `width` apart after
    /// 0.5: its bump rises to z = 2/3 at x = 4 inside v from 0.5 + width to
    /// 0.5 + 5 width, where no even grid of the domain samples it. At
    /// 1e-8 a unit in the last place of `v` moves the point farther than
    /// 1e-12 of the patch's size, which Newton cannot then reach. A ray up
    /// through the bump crosses the face once, and one above it not at all.
    #[test]
    fn a_ray_crosses_a_bump_inside_narrow_knot_spans() {
        for width in [1e-4, 1e-6, 1e-8] {
            crosses_a_bump(width);
        }
    }

    fn crosses_a_bump(width: f64) {
        let (topo, face) = bump_face(width);
        let up = Vec3::new(0.0, 0.0, 1.0);
        let cell = FaceRayCache::default();
        let below = Point3::new(4.0, 0.5, 0.3);
        let above = Point3::new(4.0, 0.5, 1.0);
        let crossings = |from| {
            let mut unsure = false;
            let n = count_face_ray_crossings(&topo, face, from, up, &cell, &mut unsure).unwrap();
            assert!(!unsure, "width {width}: unsure from {from:?}");
            n
        };
        assert_eq!(crossings(below), 1, "width {width}: below");
        assert_eq!(crossings(above), 0, "width {width}: above");
    }

    /// Along `u` the bump is straight: a ray along its ridge, at the top of
    /// the bump, runs in the face, and its count there is not to be trusted.
    #[test]
    fn a_ray_along_a_nurbs_face_is_unsure_of_its_crossings() {
        let width = 1e-4_f64;
        let (topo, face) = bump_face(width);
        let surface = match topo.face(face).unwrap().surface() {
            FaceSurface::Nurbs(surface) => Some(surface),
            _ => None,
        }
        .unwrap();
        let top = surface.evaluate(0.5, width.madd(3.0, 0.5));
        let along = Vec3::new(0.0, 1.0, 0.0);
        let mut unsure = false;
        let from = Point3::new(top.x(), -0.5, top.z());
        count_face_ray_crossings(
            &topo,
            face,
            from,
            along,
            &FaceRayCache::default(),
            &mut unsure,
        )
        .unwrap();
        assert!(unsure, "a ray along the ridge at {top:?}");
    }

    /// How many times a ray up through the middle of a flat patch at z = 1,
    /// its `u` knots not clamped and its weights all `weight`, crosses it,
    /// and whether the count is unsure.
    fn up_through_a_flat_patch(weight: f64) -> (u32, bool) {
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::Face;
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let p = Point3::new;
        let surface = NurbsSurface::new(
            1,
            1,
            vec![0.0, 0.25, 0.5, 0.75, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![
                vec![p(0.0, 0.0, 1.0), p(0.0, 1.0, 1.0)],
                vec![p(0.5, 0.0, 1.0), p(0.5, 1.0, 1.0)],
                vec![p(1.0, 0.0, 1.0), p(1.0, 1.0, 1.0)],
            ],
            vec![vec![weight; 2]; 3],
        )
        .unwrap();
        let (u0, u1) = surface.domain_u();
        let corners =
            [(u0, 0.0), (u1, 0.0), (u1, 1.0), (u0, 1.0)].map(|(u, v)| surface.evaluate(u, v));
        let mut topo = Topology::new();
        let v: Vec<_> = corners
            .iter()
            .map(|&c| topo.add_vertex(Vertex::new(c, 1e-7)))
            .collect();
        let edges = (0..4)
            .map(|k| {
                OrientedEdge::new(
                    topo.add_edge(Edge::new(v[k], v[(k + 1) % 4], EdgeCurve::Line)),
                    true,
                )
            })
            .collect();
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(surface)));
        let mut unsure = false;
        let count = count_face_ray_crossings(
            &topo,
            face,
            p(0.5, 0.5, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            &FaceRayCache::default(),
            &mut unsure,
        )
        .unwrap();
        (count, unsure)
    }

    /// A surface whose weights are not positive is not cut into Bezier
    /// patches: its grid of samples could pass over a crossing, so a ray
    /// through it is unsure of its count.
    #[test]
    fn a_ray_through_a_patch_read_on_its_grid_is_unsure() {
        assert!(up_through_a_flat_patch(-1.0).1);
    }

    #[test]
    fn a_ray_through_a_patch_whose_knots_are_not_clamped_is_sure() {
        assert_eq!(up_through_a_flat_patch(1.0), (1, false));
    }

    /// A wall closed round `u` on periodic cubic knots, whose first and last
    /// control rows lie apart: whole, and a window across its seam. A ray out
    /// from its axis crosses each just where the face lies, and is sure.
    #[test]
    fn rays_out_of_a_wall_on_periodic_knots_see_its_face_across_the_seam() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        use brepkit_math::nurbs::knot_ops::closed_curve_span;
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::Face;
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};

        let (degree, n) = (3, 8_u32);
        let knots: Vec<f64> = (0..n + 7).map(f64::from).collect();
        let ring = |z: f64| -> Vec<Point3> {
            (0..n + 3)
                .map(|k| {
                    let turn = std::f64::consts::TAU * f64::from(k % n) / f64::from(n);
                    Point3::new(3.0 * turn.cos(), 2.0 * turn.sin(), z)
                })
                .collect()
        };
        let rim = |z: f64| {
            NurbsCurve::new(degree, knots.clone(), ring(z), vec![1.0; ring(z).len()]).unwrap()
        };
        let rows = ring(0.0).into_iter().zip(ring(1.0));
        let wall = NurbsSurface::new(
            degree,
            1,
            knots.clone(),
            vec![0.0, 0.0, 1.0, 1.0],
            rows.map(|(a, b)| vec![a, b]).collect(),
            vec![vec![1.0; 2]; ring(0.0).len()],
        )
        .unwrap();
        assert!(!wall.is_periodic_u());
        let (lo, hi) = wall.domain_u();
        let (from, to) = (hi - 1.2, lo + 1.3);
        for whole in [true, false] {
            let mut topo = Topology::new();
            let ends = if whole { [lo, hi] } else { [from, to] };
            let heights = if whole { [0.0, 1.0] } else { [0.25, 0.75] };
            let mut corner = |u: f64, z: f64| {
                let p = wall.evaluate(u, z);
                topo.add_vertex(Vertex::new(p, 1e-7))
            };
            let a = heights.map(|z| corner(ends[0], z));
            let b = if whole {
                a
            } else {
                heights.map(|z| corner(ends[1], z))
            };
            let arcs = [0, 1].map(|i| {
                let curve = if whole {
                    rim(heights[i])
                } else {
                    closed_curve_span(&rim(heights[i]), from, to).unwrap()
                };
                topo.add_edge(Edge::new(a[i], b[i], EdgeCurve::NurbsCurve(curve)))
            });
            let up = topo.add_edge(Edge::new(b[0], b[1], EdgeCurve::Line));
            let down = if whole {
                up
            } else {
                topo.add_edge(Edge::new(a[0], a[1], EdgeCurve::Line))
            };
            let wire = Wire::new(
                vec![
                    OrientedEdge::new(arcs[0], true),
                    OrientedEdge::new(up, true),
                    OrientedEdge::new(arcs[1], false),
                    OrientedEdge::new(down, false),
                ],
                true,
            );
            let wire = topo.add_wire(wire.unwrap());
            let surface = FaceSurface::Nurbs(wall.clone());
            let face = topo.add_face(Face::new(wire, vec![], surface));
            let cache = FaceRayCache::default();
            let axis = Point3::new(0.0, 0.0, 0.5);
            for k in 0..80 {
                let u = lo + (hi - lo) * (f64::from(k) + 0.5) / 80.0;
                let mut unsure = false;
                let way = wall.evaluate(u, 0.53) - axis;
                let count =
                    count_face_ray_crossings(&topo, face, axis, way, &cache, &mut unsure).unwrap();
                let on = whole || u > from || u < to;
                assert_eq!(count, u32::from(on), "whole {whole}, at {u}");
                assert!(!unsure, "whole {whole}, at {u}");
            }
        }
    }

    /// A NURBS face's region, built once, answers as `face_contains` does,
    /// in its holes, inside it, past its edges and off its surface.
    #[test]
    fn a_nurbs_region_built_once_answers_as_face_contains() {
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::Face;
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};

        let (mut topo, bump) = bump_face(0.05);
        let (outer, surface) = {
            let f = topo.face(bump).unwrap();
            (f.outer_wire(), f.surface().clone())
        };
        // A square hole on the flat part of the patch, where it is z = 0.
        let v: Vec<_> = [(0.3, 0.3), (0.3, 0.7), (0.8, 0.7), (0.8, 0.3)]
            .iter()
            .map(|&(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), 1e-7)))
            .collect();
        let edges = (0..4)
            .map(|i| {
                let e = topo.add_edge(Edge::new(v[i], v[(i + 1) % 4], EdgeCurve::Line));
                OrientedEdge::new(e, true)
            })
            .collect();
        let hole = topo.add_wire(Wire::new(edges, true).unwrap());
        let face = topo.add_face(Face::new(outer, vec![hole], surface));
        let FaceSurface::Nurbs(nurbs) = topo.face(face).unwrap().surface().clone() else {
            unreachable!()
        };
        let region = NurbsFaceRegion::of(&topo, face, &nurbs).unwrap();

        let (mut inside, mut outside) = (0, 0);
        for i in 0..=20 {
            for j in 0..=6 {
                for z in [-0.4, 0.0, 0.3] {
                    let p = Point3::new(
                        0.45f64.madd(f64::from(i), -0.5),
                        0.24f64.madd(f64::from(j), -0.2),
                        z,
                    );
                    let want = face_contains(&topo, face, p).unwrap();
                    assert_eq!(region.contains(&nurbs, p), want, "{p:?}");
                    if want {
                        inside += 1;
                    } else {
                        outside += 1;
                    }
                }
            }
        }
        assert!(inside > 40 && outside > 40, "{inside} in, {outside} out");
        // The hole itself reads outside.
        assert!(!region.contains(&nurbs, Point3::new(0.55, 0.5, 0.0)));
        assert!(region.contains(&nurbs, Point3::new(2.0, 0.5, 0.0)));
    }

    /// The face of [`crosses_a_bump`], its bump inside knot spans `width`
    /// apart.
    fn bump_face(width: f64) -> (Topology, FaceId) {
        use brepkit_math::nurbs::curve::NurbsCurve;
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::Face;
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};

        let mut knots_v = vec![0.0; 4];
        knots_v.extend((1..=5).map(|k| width.madd(f64::from(k), 0.5)));
        knots_v.extend([1.0; 4]);
        let z = |k: usize| if k == 4 { 1.0 } else { 0.0 };
        #[allow(clippy::cast_precision_loss)]
        let row =
            |u: f64| -> Vec<Point3> { (0..9).map(|k| Point3::new(k as f64, u, z(k))).collect() };
        let surface = NurbsSurface::new(
            1,
            3,
            vec![0.0, 0.0, 1.0, 1.0],
            knots_v.clone(),
            vec![row(0.0), row(1.0)],
            vec![vec![1.0; 9]; 2],
        )
        .unwrap();
        let side = |u: f64| {
            EdgeCurve::NurbsCurve(
                NurbsCurve::new(3, knots_v.clone(), row(u), vec![1.0; 9]).unwrap(),
            )
        };
        let mut topo = Topology::new();
        let v: Vec<_> = [(0.0, 0.0), (8.0, 0.0), (8.0, 1.0), (0.0, 1.0)]
            .iter()
            .map(|&(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), 1e-7)))
            .collect();
        let edges = [
            Edge::new(v[0], v[1], side(0.0)),
            Edge::new(v[1], v[2], EdgeCurve::Line),
            Edge::new(v[3], v[2], side(1.0)),
            Edge::new(v[0], v[3], EdgeCurve::Line),
        ]
        .into_iter()
        .zip([true, true, false, false])
        .map(|(e, forward)| OrientedEdge::new(topo.add_edge(e), forward))
        .collect();
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(surface)));
        (topo, face)
    }

    #[test]
    fn a_small_loop_far_from_the_parameter_origin_keeps_its_area() {
        let far = 1e8;
        let square = [
            (far, far),
            (far + 1.0, far),
            (far + 1.0, far + 1.0),
            (far, far + 1.0),
        ];
        assert!((uv_area(&square) - 1.0).abs() < 1e-12);
    }

    /// A cylinder wall of radius 5 and height 10 about z as a rational
    /// B-spline closed round `u`, bounded by its rims and its seam each way,
    /// with a hole about the point (-5, 0, 5): its outer wire bounds the
    /// whole surface, and its hole still bounds it. A ray through the hole
    /// crosses no part of the face; one through the wall beside it does.
    #[test]
    fn a_whole_closed_wall_with_a_hole_counts_no_crossing_in_the_hole() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::Face;
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};

        let h = std::f64::consts::FRAC_1_SQRT_2;
        let ring = [
            (1.0, 0.0, 1.0),
            (1.0, 1.0, h),
            (0.0, 1.0, 1.0),
            (-1.0, 1.0, h),
            (-1.0, 0.0, 1.0),
            (-1.0, -1.0, h),
            (0.0, -1.0, 1.0),
            (1.0, -1.0, h),
            (1.0, 0.0, 1.0),
        ];
        let knots = vec![
            0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
        ];
        let rim = |z: f64| -> Vec<Point3> {
            ring.iter()
                .map(|&(x, y, _)| Point3::new(5.0 * x, 5.0 * y, z))
                .collect()
        };
        let weights: Vec<f64> = ring.iter().map(|&(_, _, w)| w).collect();
        let (bottom, top) = (rim(0.0), rim(10.0));
        let surface = NurbsSurface::new(
            2,
            1,
            knots.clone(),
            vec![0.0, 0.0, 1.0, 1.0],
            bottom.iter().zip(&top).map(|(&b, &t)| vec![b, t]).collect(),
            weights.iter().map(|&w| vec![w, w]).collect(),
        )
        .unwrap();
        let mut topo = Topology::new();
        let a = topo.add_vertex(Vertex::new(bottom[0], 1e-7));
        let b = topo.add_vertex(Vertex::new(top[0], 1e-7));
        let mut rim_edge = |v, points: Vec<Point3>| {
            let curve = NurbsCurve::new(2, knots.clone(), points, weights.clone()).unwrap();
            topo.add_edge(Edge::new(v, v, EdgeCurve::NurbsCurve(curve)))
        };
        let low = rim_edge(a, bottom);
        let high = rim_edge(b, top);
        let seam = topo.add_edge(Edge::new(a, b, EdgeCurve::Line));
        let outer = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(low, true),
                    OrientedEdge::new(seam, true),
                    OrientedEdge::new(high, false),
                    OrientedEdge::new(seam, false),
                ],
                true,
            )
            .unwrap(),
        );
        let corners: Vec<_> = [(170.0_f64, 4.0), (190.0, 4.0), (190.0, 6.0), (170.0, 6.0)]
            .iter()
            .map(|&(deg, z)| {
                let (sin, cos) = deg.to_radians().sin_cos();
                topo.add_vertex(Vertex::new(Point3::new(5.0 * cos, 5.0 * sin, z), 1e-7))
            })
            .collect();
        let sides: Vec<OrientedEdge> = (0..4)
            .map(|k| {
                let edge = Edge::new(corners[k], corners[(k + 1) % 4], EdgeCurve::Line);
                OrientedEdge::new(topo.add_edge(edge), true)
            })
            .collect();
        let hole = topo.add_wire(Wire::new(sides, true).unwrap());
        let face = topo.add_face(Face::new(outer, vec![hole], FaceSurface::Nurbs(surface)));
        let origin = Point3::new(0.0, 0.0, 5.0);
        for (direction, crossings) in [
            (Vec3::new(-1.0, 0.0, 0.0), 0),
            (Vec3::new(0.0, 1.0, 0.0), 1),
        ] {
            let cache = FaceRayCache::default();
            let mut unsure = false;
            let got = count_face_ray_crossings(&topo, face, origin, direction, &cache, &mut unsure)
                .unwrap();
            assert_eq!(got, crossings, "{direction:?}");
        }
    }

    /// The same cylinder wall with its top rim's odd control points let down
    /// from z = 10 to z = 5: the rim meets the wall's top at each quarter
    /// turn, where its even points are, and dips below it between them, to
    /// z = 7.9 at the eighth turns. The face is the wall below the rim, not
    /// the whole wall: a ray through the wall above the dip crosses no part
    /// of it, and one below the rim crosses it.
    #[test]
    fn a_closed_wall_under_a_rim_that_dips_from_its_top_is_not_whole() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::Face;
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};

        let h = std::f64::consts::FRAC_1_SQRT_2;
        let ring = [
            (1.0, 0.0, 1.0),
            (1.0, 1.0, h),
            (0.0, 1.0, 1.0),
            (-1.0, 1.0, h),
            (-1.0, 0.0, 1.0),
            (-1.0, -1.0, h),
            (0.0, -1.0, 1.0),
            (1.0, -1.0, h),
            (1.0, 0.0, 1.0),
        ];
        let knots = vec![
            0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
        ];
        let weights: Vec<f64> = ring.iter().map(|&(_, _, w)| w).collect();
        let rim = |z: f64, odd_z: f64| -> Vec<Point3> {
            ring.iter()
                .enumerate()
                .map(|(k, &(x, y, _))| {
                    Point3::new(5.0 * x, 5.0 * y, if k % 2 == 0 { z } else { odd_z })
                })
                .collect()
        };
        let (bottom, top) = (rim(0.0, 0.0), rim(10.0, 10.0));
        let surface = NurbsSurface::new(
            2,
            1,
            knots.clone(),
            vec![0.0, 0.0, 1.0, 1.0],
            bottom.iter().zip(&top).map(|(&b, &t)| vec![b, t]).collect(),
            weights.iter().map(|&w| vec![w, w]).collect(),
        )
        .unwrap();
        let mut topo = Topology::new();
        let a = topo.add_vertex(Vertex::new(bottom[0], 1e-7));
        let b = topo.add_vertex(Vertex::new(top[0], 1e-7));
        let mut rim_edge = |v, points: Vec<Point3>| {
            let curve = NurbsCurve::new(2, knots.clone(), points, weights.clone()).unwrap();
            topo.add_edge(Edge::new(v, v, EdgeCurve::NurbsCurve(curve)))
        };
        let low = rim_edge(a, bottom);
        let high = rim_edge(b, rim(10.0, 5.0));
        let seam = topo.add_edge(Edge::new(a, b, EdgeCurve::Line));
        let outer = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(low, true),
                    OrientedEdge::new(seam, true),
                    OrientedEdge::new(high, false),
                    OrientedEdge::new(seam, false),
                ],
                true,
            )
            .unwrap(),
        );
        let face = topo.add_face(Face::new(outer, vec![], FaceSurface::Nurbs(surface)));
        let across = Vec3::new(1.0, 1.0, 0.0);
        for (height, crossings) in [(9.0, 0), (3.0, 1)] {
            let cache = FaceRayCache::default();
            let mut unsure = false;
            let origin = Point3::new(0.0, 0.0, height);
            let got =
                count_face_ray_crossings(&topo, face, origin, across, &cache, &mut unsure).unwrap();
            assert_eq!(got, crossings, "at z = {height}");
        }
    }
}
