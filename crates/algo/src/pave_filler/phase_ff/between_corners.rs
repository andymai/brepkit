//! A short section of a cylinder and a B-spline wall, traced between the two
//! corners where the faces' boundaries cross.
//!
//! A fillet's cutter reaching just past the edge its flush side lies on meets
//! the wall beyond in such a section: the cylinder touches the flush side
//! along a ruling, so the section leaves one of its corners along the wall's
//! own edge, and may be shorter than a march's step. The march stops a few
//! thousandths short of the corners, or finds nothing, and the cylinder's
//! piece past the edge stays open. The corners are vertices already, where
//! the boundary edges cross.

use brepkit_math::aabb::Aabb3;
use brepkit_math::tolerance::Tolerance;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeCurve;
use brepkit_topology::face::{FaceId, FaceSurface};

use super::{FaceExtent, RawCurve, parameter_nearest, surface_gap};
use crate::ds::GfaArena;

/// Steps of the trace.
const STEPS: u32 = 32;

/// The sine of the least angle the two surfaces may meet at along the trace.
const LEAST_ANGLE: f64 = 1e-3;

/// The pair's sections, with the one between the faces' only two common
/// corners in place of any stretch of it the march found. `raws` as they are
/// where that section is already whole, or is not proved: every step of the
/// trace must land on both surfaces, near its place on the chord and with the
/// surfaces crossing at an angle there, inside both faces halfway, and every
/// marched section must lie along it.
pub(super) fn section_between_corners(
    topo: &Topology,
    arena: &GfaArena,
    (fa, surf_a, ext_a): (FaceId, &FaceSurface, Option<&FaceExtent>),
    (fb, surf_b, ext_b): (FaceId, &FaceSurface, Option<&FaceExtent>),
    raws: Vec<RawCurve>,
    tol: Tolerance,
) -> Vec<RawCurve> {
    if !matches!(
        (surf_a, surf_b),
        (FaceSurface::Nurbs(_), FaceSurface::Cylinder(_))
            | (FaceSurface::Cylinder(_), FaceSurface::Nurbs(_))
    ) {
        return raws;
    }
    let (Some(ext_a), Some(ext_b)) = (ext_a, ext_b) else {
        return raws;
    };
    let hug = tol.linear * 10.0;
    let corners = super::common_corners(topo, arena, fa, fb, tol);
    let mut ends: Vec<Point3> = Vec::new();
    for c in corners {
        if ends.iter().all(|&e| (e - c).length() > hug) {
            ends.push(c);
        }
    }
    let &[from, to] = ends.as_slice() else {
        return raws;
    };
    let at_corner = |p: Point3| (p - from).length() <= hug || (p - to).length() <= hug;
    if raws
        .iter()
        .any(|r| at_corner(r.p_start) && at_corner(r.p_end))
    {
        return raws;
    }
    let Some(trace) = trace(surf_a, surf_b, (from, to), tol) else {
        return raws;
    };
    // An edge the faces share, or one lying on the other face, runs between
    // the corners too and is no section.
    let middle = trace[trace.len() / 2];
    if !holds_inside(topo, (fa, surf_a, ext_a), middle, tol)
        || !holds_inside(topo, (fb, surf_b, ext_b), middle, tol)
    {
        return raws;
    }
    let step = (to - from).length() / f64::from(STEPS);
    let along = |r: &RawCurve| {
        (0..=16).all(|k| {
            let t = r.t_range.0 + (r.t_range.1 - r.t_range.0) * f64::from(k) / 16.0;
            let p = r.curve.evaluate_with_endpoints(t, r.p_start, r.p_end);
            super::polyline_gap(&trace, p) <= step
        })
    };
    if !raws.iter().all(along) {
        return raws;
    }
    let Ok(curve) = brepkit_math::nurbs::fitting::interpolate(&trace, 3) else {
        return raws;
    };
    let (t0, t1) = curve.domain();
    let samples: Vec<Point3> = (0..=8 * STEPS)
        .map(|k| curve.evaluate(t0 + (t1 - t0) * f64::from(k) / f64::from(8 * STEPS)))
        .collect();
    let off = |p: Point3| {
        surface_gap(surf_a, p)
            .unwrap_or(f64::INFINITY)
            .max(surface_gap(surf_b, p).unwrap_or(f64::INFINITY))
    };
    if samples.iter().any(|&p| off(p) > hug) {
        return raws;
    }
    log::debug!("FF: faces {fa:?} {fb:?} section traced between corners {from:?} {to:?}");
    vec![RawCurve {
        curve: EdgeCurve::NurbsCurve(curve),
        bbox: Aabb3::from_points(samples).expanded(hug),
        t_range: (t0, t1),
        p_start: from,
        p_end: to,
    }]
}

/// Points of both surfaces from one corner to the other, each the foot, by
/// alternating projections, of its place on the chord.
fn trace(
    surf_a: &FaceSurface,
    surf_b: &FaceSurface,
    (from, to): (Point3, Point3),
    tol: Tolerance,
) -> Option<Vec<Point3>> {
    let chord = to - from;
    let step = chord.length() / f64::from(STEPS);
    if step <= tol.linear {
        return None;
    }
    let foot = |surface: &FaceSurface, q: Point3| {
        let (u, v) = surface.project_point(q)?;
        Some((surface.evaluate(u, v)?, surface.normal(u, v)))
    };
    let mut points = vec![from];
    for k in 1..STEPS {
        let mut q = from + chord * (f64::from(k) / f64::from(STEPS));
        let mut settled = false;
        for _ in 0..60 {
            let (on_a, normal_a) = foot(surf_a, q)?;
            let (on_b, normal_b) = foot(surf_b, on_a)?;
            // The step along both tangent planes to where they meet, taken
            // square to the section: plain alternation creeps at a small
            // angle.
            let along = normal_a.cross(normal_b);
            let sine2 = along.dot(along);
            if sine2 < LEAST_ANGLE * LEAST_ANGLE {
                return None;
            }
            let gap = (on_a - on_b).dot(normal_a);
            q = on_b + normal_b.cross(along) * (gap / sine2);
            if gap.abs() <= tol.linear * 0.1 {
                settled = true;
                break;
            }
        }
        let last = *points.last()?;
        let run = (q - last).dot(chord) / chord.length();
        if !settled || run <= 0.0 || run > 4.0 * step || (q - last).length() > 4.0 * step {
            return None;
        }
        points.push(q);
    }
    if (to - *points.last()?).length() > 4.0 * step {
        return None;
    }
    points.push(to);
    Some(points)
}

/// Whether `p`, on the face's surface, lies inside the face and off its
/// edges: on the side of the nearest edge that the face lies on. A section
/// this short can leave an edge by less than the samples of the face's
/// outline stand off it, so the outline is read farther out, square to the
/// edge, where it holds one side alone, and at `p` itself only where the
/// nearest edge ends.
fn holds_inside(
    topo: &Topology,
    (face, surface, extent): (FaceId, &FaceSurface, &FaceExtent),
    p: Point3,
    tol: Tolerance,
) -> bool {
    const SAMPLES: u32 = 64;
    let Ok(face) = topo.face(face) else {
        return false;
    };
    // The distance to the nearest edge, and the edge's direction at its foot
    // where the foot is not an end.
    let mut nearest: Option<(f64, Option<(Point3, Vec3)>)> = None;
    for wire in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        let Ok(wire) = topo.wire(wire) else {
            return false;
        };
        for oriented in wire.edges() {
            let Ok(edge) = topo.edge(oriented.edge()) else {
                return false;
            };
            let (Ok(start), Ok(end)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
                return false;
            };
            let (start, end) = (start.point(), end.point());
            let (t0, t1) = edge.curve().domain_with_endpoints(start, end);
            let at = |t: f64| edge.curve().evaluate_with_endpoints(t, start, end);
            let ts: Vec<f64> = (0..=SAMPLES)
                .map(|k| t0 + (t1 - t0) * f64::from(k) / f64::from(SAMPLES))
                .collect();
            let Some(t) = parameter_nearest(&at, &ts, p) else {
                return false;
            };
            let foot = at(t);
            let off = (foot - p).length();
            if nearest.as_ref().is_some_and(|n| n.0 <= off) {
                continue;
            }
            let inner = (foot - start).length() > tol.linear && (foot - end).length() > tol.linear;
            let way = inner.then(|| (foot, edge.curve().tangent_with_endpoints(t, start, end)));
            nearest = Some((off, way));
        }
    }
    match nearest {
        Some((off, _)) if off <= tol.linear => false,
        Some((off, Some((foot, way)))) => {
            let Some((u, v)) = surface.project_point(foot) else {
                return false;
            };
            let Ok(side) = surface.normal(u, v).cross(way).normalize() else {
                return false;
            };
            // Past the end of an open patch a point's foot is on the patch's
            // side, a step away.
            let holds = |q: Point3, h: f64| {
                surface_gap(surface, q).is_some_and(|gap| gap <= 0.25 * h)
                    && extent.contains_strict(q, 0.0)
            };
            (1..=16)
                .map(|k| off * f64::from(1u32 << k))
                .find_map(|h| {
                    let left = holds(foot + side * h, h);
                    let right = holds(foot + side * -h, h);
                    (left != right).then_some(left)
                })
                .is_some_and(|left| (side.dot(p - foot) > 0.0) == left)
        }
        _ => extent.contains_strict(p, 0.0),
    }
}
