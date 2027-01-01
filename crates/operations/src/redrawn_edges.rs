//! A solid's edges redrawn where their two faces cross.
//!
//! A file's edge may stand off the faces it bounds by its tolerance: an edge
//! fitted between two exact corners bows a few 1e-6 off one of them. A round
//! ends where the faces cross. Two rounds that meet at such an edge end off
//! it, and the corner solver, which looks for their ends on the edge, finds
//! none. On a copy with the edge redrawn where the faces cross, it does.

use std::collections::{HashMap, HashSet};

use brepkit_math::nurbs::fitting::interpolate;
use brepkit_math::tolerance::Tolerance;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{EdgeCurve, EdgeId};
use brepkit_topology::explorer::{edge_to_face_map, solid_edges};
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::VertexId;

use crate::OperationsError;

/// How far an edge may stand off its faces and still be taken for theirs.
const FILE_TOLERANCE: f64 = 1e-4;

/// The most spans an edge is redrawn in.
const MOST_SPANS: u32 = 512;

/// The foot of `point` on `surface`, and the surface's unit normal there.
fn foot(surface: &FaceSurface, point: Point3) -> Option<(Point3, Vec3)> {
    if let FaceSurface::Plane { normal, d } = surface {
        let length = normal.length();
        let unit = normal.normalize().ok()?;
        let off = unit.dot(Vec3::new(point.x(), point.y(), point.z())) - d / length;
        return Some((point - unit * off, unit));
    }
    let (u, v) = surface.project_point(point)?;
    let unit = surface.normal(u, v).normalize().ok()?;
    Some((surface.evaluate(u, v)?, unit))
}

/// How far `point` stands off the farther of two surfaces.
fn off_both(surfaces: [&FaceSurface; 2], point: Point3) -> Option<f64> {
    let [a, b] = surfaces;
    let (on_a, _) = foot(a, point)?;
    let (on_b, _) = foot(b, point)?;
    Some((point - on_a).length().max((point - on_b).length()))
}

/// `point` moved the shortest way on to both surfaces. `None` where they
/// run too nearly alike there to cross in a curve that is well placed, or
/// the point does not settle within a file's tolerance.
fn onto_both(surfaces: [&FaceSurface; 2], point: Point3) -> Option<Point3> {
    // The square of the sine of the least angle the faces may cross at.
    const ALIKE: f64 = 1e-4;
    let [a, b] = surfaces;
    let mut p = point;
    for _ in 0..30 {
        let ((on_a, na), (on_b, nb)) = (foot(a, p)?, foot(b, p)?);
        let (ga, gb) = ((on_a - p).dot(na), (on_b - p).dot(nb));
        if ga.abs().max(gb.abs()) <= 1e-11 {
            return ((p - point).length() <= 10.0 * FILE_TOLERANCE).then_some(p);
        }
        let c = na.dot(nb);
        let square = 1.0 - c * c;
        if square <= ALIKE {
            return None;
        }
        p = p + na * ((ga - c * gb) / square) + nb * ((gb - c * ga) / square);
    }
    None
}

/// How far the curve of an edge from `start` to `end` stands off the farther
/// of `surfaces`, at the farthest of its samples.
fn farthest_off(
    curve: &EdgeCurve,
    (start, end): (Point3, Point3),
    surfaces: [&FaceSurface; 2],
) -> Option<f64> {
    const SAMPLES: u32 = 40;
    let (t0, t1) = curve.domain_with_endpoints(start, end);
    let mut farthest: f64 = 0.0;
    for k in 0..=SAMPLES {
        let t = t0 + (t1 - t0) * (f64::from(k) / f64::from(SAMPLES));
        farthest = farthest.max(off_both(
            surfaces,
            curve.evaluate_with_endpoints(t, start, end),
        )?);
    }
    Some(farthest)
}

/// Whether two of `picks` end at one corner where an edge stands off one of
/// its two faces by more than rounding, and by no more than a file's
/// tolerance.
///
/// # Errors
///
/// Topology lookups.
pub fn meet_off_their_faces(
    topo: &Topology,
    solid: SolidId,
    picks: &[EdgeId],
) -> Result<bool, OperationsError> {
    let linear = Tolerance::new().linear;
    let mut ends: HashMap<VertexId, usize> = HashMap::new();
    for &pick in picks {
        let edge = topo.edge(pick)?;
        if !edge.is_closed() {
            *ends.entry(edge.start()).or_default() += 1;
            *ends.entry(edge.end()).or_default() += 1;
        }
    }
    ends.retain(|_, count| *count > 1);
    if ends.is_empty() {
        return Ok(false);
    }
    let uses = edge_to_face_map(topo, solid)?;
    for id in solid_edges(topo, solid)? {
        let edge = topo.edge(id)?;
        if !ends.contains_key(&edge.start()) && !ends.contains_key(&edge.end()) {
            continue;
        }
        let Some(&[a, b]) = uses.get(&id.index()).map(std::ops::Deref::deref) else {
            continue;
        };
        let points = (
            topo.vertex(edge.start())?.point(),
            topo.vertex(edge.end())?.point(),
        );
        let surfaces = [topo.face(a)?.surface(), topo.face(b)?.surface()];
        if farthest_off(edge.curve(), points, surfaces)
            .is_some_and(|off| off > linear && off <= FILE_TOLERANCE)
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The curve of an edge from `start` to `end`, redrawn where `surfaces`
/// cross. `None` where it lies on both already, within `linear`, or stands
/// farther off than a file's tolerance, or cannot be redrawn within `linear`.
fn redrawn(
    curve: &EdgeCurve,
    (start, end): (Point3, Point3),
    surfaces: [&FaceSurface; 2],
    linear: f64,
) -> Option<EdgeCurve> {
    let (t0, t1) = curve.domain_with_endpoints(start, end);
    let at = |k: u32, of: u32| {
        let t = t0 + (t1 - t0) * (f64::from(k) / f64::from(of));
        curve.evaluate_with_endpoints(t, start, end)
    };
    let farthest = farthest_off(curve, (start, end), surfaces)?;
    if farthest <= linear || farthest > FILE_TOLERANCE {
        return None;
    }
    let mut spans = 16;
    while spans <= MOST_SPANS {
        let mut points = vec![start];
        for k in 1..spans {
            points.push(onto_both(surfaces, at(k, spans))?);
        }
        points.push(end);
        let fitted = interpolate(&points, 3).ok()?;
        let (s0, s1) = fitted.domain();
        let checks = 4 * spans;
        let mut on = true;
        for k in 0..=checks {
            let s = s0 + (s1 - s0) * (f64::from(k) / f64::from(checks));
            if off_both(surfaces, fitted.evaluate(s))? > linear {
                on = false;
                break;
            }
        }
        if on {
            return Some(EdgeCurve::NurbsCurve(fitted));
        }
        spans *= 2;
    }
    None
}

/// A copy of a solid, and its edge for each of the solid's.
pub type Redrawn = (SolidId, HashMap<EdgeId, EdgeId>);

/// A copy of `solid` with the edges that meet an end of a pick, and are not
/// picked themselves, redrawn where their two faces cross; with the copy's
/// edge for each of `solid`'s. `None` where no such edge stands off its faces
/// by a file's tolerance.
///
/// # Errors
///
/// Topology lookups.
pub fn with_redrawn_edges(
    topo: &mut Topology,
    solid: SolidId,
    picks: &[EdgeId],
) -> Result<Option<Redrawn>, OperationsError> {
    let linear = Tolerance::new().linear;
    let mut reached: HashSet<VertexId> = HashSet::new();
    for &pick in picks {
        let edge = topo.edge(pick)?;
        reached.extend([edge.start(), edge.end()]);
    }
    let uses = edge_to_face_map(topo, solid)?;
    let mut drawn: Vec<(EdgeId, [FaceId; 2], EdgeCurve)> = Vec::new();
    for id in solid_edges(topo, solid)? {
        let edge = topo.edge(id)?;
        if picks.contains(&id)
            || edge.is_closed()
            || !(reached.contains(&edge.start()) || reached.contains(&edge.end()))
        {
            continue;
        }
        let Some(&[a, b]) = uses.get(&id.index()).map(std::ops::Deref::deref) else {
            continue;
        };
        if a == b {
            continue;
        }
        let ends = (
            topo.vertex(edge.start())?.point(),
            topo.vertex(edge.end())?.point(),
        );
        let surfaces = [topo.face(a)?.surface(), topo.face(b)?.surface()];
        if let Some(curve) = redrawn(edge.curve(), ends, surfaces, linear) {
            drawn.push((id, [a, b], curve));
        }
    }
    if drawn.is_empty() {
        return Ok(None);
    }
    let copy = crate::copy::copy_solid(topo, solid)?;
    let (faces, edges) = crate::blend_ops::copy_maps(topo, solid, copy)?;
    for (id, beside, curve) in drawn {
        let Some(&on_copy) = edges.get(&id) else {
            return Ok(None);
        };
        topo.edge_mut(on_copy)?.set_curve(curve);
        for face in beside {
            if let Some(&face) = faces.get(&face) {
                topo.pcurves_mut().remove(on_copy, face);
            }
        }
    }
    Ok(Some((copy, edges)))
}
