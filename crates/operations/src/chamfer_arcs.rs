//! Chamfers of the convex arcs of a cylinder's rim, cut as the bevel's ring.
//!
//! A rim between a cylinder and a plane square to its axis can be in arcs,
//! some of them convex (the cap on top of the wall's material) and others
//! concave (the wall meeting a face that overhangs it). The chain turns from
//! convex to concave where a wall rises from the cap, and the blend engine's
//! chamfer refuses it. Each picked convex arc is chamfered exactly by cutting
//! away the ring its bevel sweeps round the axis, kept to the prism of the
//! cap it runs along, so the cut ends where the cap does, on the walls rising
//! from it. The ring is cut only when the bevel it makes on the cap and the
//! wall meets nothing but the picked arcs and those walls: no other edge of
//! the cap lies within the chamfer's distance of the rim, and no other edge
//! of the wall lies under the picked arcs within the chamfer's depth.
//!
//! A pick that holds a concave arc is declined: this cut cannot chamfer it,
//! and a solid with that arc sharp would read as the whole request done. The
//! wall's seam joins no two faces, so it is skipped.

use std::collections::HashMap;
use std::f64::consts::TAU;

use brepkit_math::frame::Frame3;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::adjacency::AdjacencyIndex;
use brepkit_topology::edge::{EdgeCurve, EdgeId};
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;

/// How far parallel two directions must be, as `1 - |a . b|`.
const PARALLEL_TOL: f64 = 1e-9;

/// One cap's cut: the cap, the walls and arcs it runs along, their circle,
/// and the bevel's triangle in a half-plane through the axis.
struct Ring {
    cap: FaceId,
    walls: Vec<FaceId>,
    arcs: Vec<EdgeId>,
    origin: Point3,
    axis: Vec3,
    radius: f64,
    /// Out of the material across the cap.
    up: Vec3,
    /// A point of the rim, on the cap's plane.
    on_rim: Point3,
    /// Which way the cap runs off the rim: `1` out from the axis, `-1` in.
    side: f64,
    /// How far the bevel runs across the cap.
    width: f64,
    triangle: [Point3; 3],
    /// How deep the bevel runs down the wall.
    depth: f64,
}

/// A surface's own normal at `point` (not turned by the face's orientation):
/// a plane's, or a cylinder's, away from its axis.
fn surface_normal(surface: &FaceSurface, point: Point3) -> Option<Vec3> {
    match surface {
        FaceSurface::Plane { normal, .. } => Some(*normal),
        FaceSurface::Cylinder(c) => {
            let off = point - c.origin();
            (off - c.axis() * off.dot(c.axis())).normalize().ok()
        }
        _ => None,
    }
}

/// The edges of `face`'s wires, each as often as the wires run along it.
fn wire_edges(topo: &Topology, face_id: FaceId) -> Result<Vec<EdgeId>, crate::OperationsError> {
    let face = topo.face(face_id)?;
    let mut edges = Vec::new();
    for wire in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        edges.extend(
            topo.wire(wire)?
                .edges()
                .iter()
                .map(brepkit_topology::wire::OrientedEdge::edge),
        );
    }
    Ok(edges)
}

/// The ways `face`'s wires run along `edge` from its start to its end, as
/// `true` for forward.
fn ways_along(
    topo: &Topology,
    face_id: FaceId,
    edge: EdgeId,
) -> Result<Vec<bool>, crate::OperationsError> {
    let face = topo.face(face_id)?;
    let mut ways = Vec::new();
    for wire in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        for oe in topo.wire(wire)?.edges() {
            if oe.edge() == edge {
                ways.push(oe.is_forward());
            }
        }
    }
    Ok(ways)
}

/// The direction into `face` square to the edge at `point`, where the edge
/// runs along `tangent`: the face lies to the left of its wires seen from
/// the side its surface's normal points to.
fn into_face(
    topo: &Topology,
    face_id: FaceId,
    edge: EdgeId,
    point: Point3,
    tangent: Vec3,
) -> Result<Option<Vec3>, crate::OperationsError> {
    let ways = ways_along(topo, face_id, edge)?;
    let [forward] = ways[..] else {
        return Ok(None);
    };
    let Some(normal) = surface_normal(topo.face(face_id)?.surface(), point) else {
        return Ok(None);
    };
    let way = if forward { tangent } else { -tangent };
    Ok(normal.cross(way).normalize().ok())
}

/// The face's outward normal at `point`.
fn outward(
    topo: &Topology,
    face_id: FaceId,
    point: Point3,
) -> Result<Option<Vec3>, crate::OperationsError> {
    let face = topo.face(face_id)?;
    Ok(surface_normal(face.surface(), point).map(|n| if face.is_reversed() { -n } else { n }))
}

/// The nearest and farthest an edge comes to the line through `origin`
/// along `axis`, or bounds holding them; `None` for a curve with no bound
/// here.
fn radial_bounds(
    topo: &Topology,
    edge: EdgeId,
    origin: Point3,
    axis: Vec3,
) -> Result<Option<(f64, f64)>, crate::OperationsError> {
    let off = |p: Point3| {
        let d = p - origin;
        d - axis * d.dot(axis)
    };
    let data = topo.edge(edge)?;
    Ok(match data.curve() {
        EdgeCurve::Line => {
            let (a, b) = (
                off(topo.vertex(data.start())?.point()),
                off(topo.vertex(data.end())?.point()),
            );
            let ab = b - a;
            let len2 = ab.dot(ab);
            let t = if len2 > 0.0 {
                (-a.dot(ab) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            Some(((a + ab * t).length(), a.length().max(b.length())))
        }
        EdgeCurve::Circle(c) => {
            let from_axis = off(c.center()).length();
            if from_axis <= 1e-9 * c.radius().max(1.0)
                && 1.0 - c.normal().dot(axis).abs() <= PARALLEL_TOL
            {
                Some((c.radius(), c.radius()))
            } else {
                Some(((from_axis - c.radius()).max(0.0), from_axis + c.radius()))
            }
        }
        EdgeCurve::Ellipse(e) => {
            let from_axis = off(e.center()).length();
            Some((
                (from_axis - e.semi_major()).max(0.0),
                from_axis + e.semi_major(),
            ))
        }
        EdgeCurve::NurbsCurve(n) => {
            if n.weights().iter().any(|&w| w <= 0.0) {
                None
            } else {
                hull_bounds(n.control_points(), |p| off(p).length())
            }
        }
    })
}

/// Bounds on a distance over the convex hull of `points`: the largest is at
/// a point, and none is nearer than the nearest point less the hull's span.
fn hull_bounds(points: &[Point3], distance: impl Fn(Point3) -> f64) -> Option<(f64, f64)> {
    let (&first, rest) = points.split_first()?;
    let (mut lo, mut hi) = (first, first);
    let (mut near, mut far) = (distance(first), distance(first));
    for &p in rest {
        lo = Point3::new(lo.x().min(p.x()), lo.y().min(p.y()), lo.z().min(p.z()));
        hi = Point3::new(hi.x().max(p.x()), hi.y().max(p.y()), hi.z().max(p.z()));
        near = near.min(distance(p));
        far = far.max(distance(p));
    }
    Some(((near - (hi - lo).length()).max(0.0), far))
}

/// The least and greatest depth of an edge below the plane through `level`
/// square to `up`, or bounds holding them; `None` for a curve with no bound
/// here.
fn depth_bounds(
    topo: &Topology,
    edge: EdgeId,
    level: Point3,
    up: Vec3,
) -> Result<Option<(f64, f64)>, crate::OperationsError> {
    let depth = |p: Point3| (level - p).dot(up);
    let data = topo.edge(edge)?;
    Ok(match data.curve() {
        EdgeCurve::Line => {
            let (a, b) = (
                depth(topo.vertex(data.start())?.point()),
                depth(topo.vertex(data.end())?.point()),
            );
            Some((a.min(b), a.max(b)))
        }
        EdgeCurve::Circle(c) => {
            let reach = c.radius() * (1.0 - c.normal().dot(up).powi(2)).max(0.0).sqrt();
            let mid = depth(c.center());
            Some((mid - reach, mid + reach))
        }
        EdgeCurve::Ellipse(e) => {
            let mid = depth(e.center());
            Some((mid - e.semi_major(), mid + e.semi_major()))
        }
        EdgeCurve::NurbsCurve(n) => {
            if n.weights().iter().any(|&w| w <= 0.0) {
                None
            } else {
                let mut range: Option<(f64, f64)> = None;
                for &p in n.control_points() {
                    let d = depth(p);
                    range = Some(range.map_or((d, d), |(a, b)| (a.min(d), b.max(d))));
                }
                range
            }
        }
    })
}

/// The angles round `frame`'s axis an arc of a circle about that axis spans:
/// where it starts, turning the frame's way, and how far it runs.
fn angular_span(
    topo: &Topology,
    edge: EdgeId,
    frame: &Frame3,
) -> Result<Option<(f64, f64)>, crate::OperationsError> {
    let data = topo.edge(edge)?;
    if !matches!(data.curve(), EdgeCurve::Circle(_)) {
        return Ok(None);
    }
    let angle = |p: Point3| {
        let d = p - frame.origin;
        d.dot(frame.y).atan2(d.dot(frame.x))
    };
    let (a, b) = (
        topo.vertex(data.start())?.point(),
        topo.vertex(data.end())?.point(),
    );
    let (t0, t1) = data.curve().domain_with_endpoints(a, b);
    let sweep = t1 - t0;
    if sweep >= TAU - 1e-9 {
        return Ok(Some((0.0, TAU)));
    }
    let mid = data.curve().evaluate_with_endpoints(0.5 * (t0 + t1), a, b);
    let turned = (angle(mid) - angle(a)).rem_euclid(TAU);
    let start = if (turned - 0.5 * sweep).abs() < 1e-6 {
        angle(a)
    } else {
        angle(b)
    };
    Ok(Some((start, sweep)))
}

/// Whether two spans of angles share more than their ends.
fn spans_overlap(a: (f64, f64), b: (f64, f64), eps: f64) -> bool {
    if a.1 <= eps || b.1 <= eps {
        return false;
    }
    if a.1 >= TAU - eps || b.1 >= TAU - eps {
        return true;
    }
    (b.0 - a.0).rem_euclid(TAU) < a.1 - eps || (a.0 - b.0).rem_euclid(TAU) < b.1 - eps
}

/// What a picked edge is to this chamfer.
enum Pick {
    /// A convex arc, cut as its ring.
    Cut(Box<Ring>),
    /// The wall's seam, which joins no two faces: skipped.
    Seam,
}

/// Whether the line `edge` of `cap` runs along plane walls rising from the
/// cap (square to it, no point of them below its plane), which end a cut.
fn rises_from_cap(
    topo: &Topology,
    faces: &[FaceId],
    adjacency: &AdjacencyIndex,
    ring: &Ring,
    edge: EdgeId,
) -> Result<bool, crate::OperationsError> {
    if !matches!(topo.edge(edge)?.curve(), EdgeCurve::Line) {
        return Ok(false);
    }
    let tol = 1e-7 * ring.radius.max(1.0);
    for &other in adjacency.faces_for_edge(edge) {
        if other == ring.cap || !faces.contains(&other) {
            continue;
        }
        let FaceSurface::Plane { normal, .. } = topo.face(other)?.surface() else {
            return Ok(false);
        };
        if normal.dot(ring.up).abs() > PARALLEL_TOL {
            return Ok(false);
        }
        for e in wire_edges(topo, other)? {
            match depth_bounds(topo, e, ring.on_rim, ring.up)? {
                Some((_, deepest)) if deepest <= tol => {}
                _ => return Ok(false),
            }
        }
    }
    Ok(true)
}

/// Whether the ring's bevel meets nothing but its arcs and the walls rising
/// from its cap: every other edge of the cap lies beyond the bevel's width
/// from the rim or along such a wall, and every other edge of the walls lies
/// below the bevel's depth, off the arcs' angles, or on a wall's seam.
fn bevel_fits(
    topo: &Topology,
    faces: &[FaceId],
    adjacency: &AdjacencyIndex,
    ring: &Ring,
) -> Result<bool, crate::OperationsError> {
    let tol = 1e-7 * ring.radius.max(1.0);
    for edge in wire_edges(topo, ring.cap)? {
        if ring.arcs.contains(&edge) {
            continue;
        }
        let Some((near, far)) = radial_bounds(topo, edge, ring.origin, ring.axis)? else {
            return Ok(false);
        };
        let nearest = if ring.side > 0.0 {
            near - ring.radius
        } else {
            ring.radius - far
        };
        if nearest > ring.width + tol || rises_from_cap(topo, faces, adjacency, ring, edge)? {
            continue;
        }
        return Ok(false);
    }
    let frame = Frame3::from_normal(ring.origin, ring.axis)?;
    let mut spans = Vec::with_capacity(ring.arcs.len());
    for &arc in &ring.arcs {
        let Some(span) = angular_span(topo, arc, &frame)? else {
            return Ok(false);
        };
        spans.push(span);
    }
    let eps = 1e-9 + tol / ring.radius;
    for &wall in &ring.walls {
        let edges = wire_edges(topo, wall)?;
        for &edge in &edges {
            if ring.arcs.contains(&edge) || edges.iter().filter(|&&e| e == edge).count() > 1 {
                continue;
            }
            let Some((shallowest, deepest)) = depth_bounds(topo, edge, ring.on_rim, ring.up)?
            else {
                return Ok(false);
            };
            if shallowest > ring.depth + tol || deepest <= -tol {
                continue;
            }
            let on_rim_circle = match topo.edge(edge)?.curve() {
                EdgeCurve::Circle(c) => {
                    let off = c.center() - ring.origin;
                    1.0 - c.normal().dot(ring.axis).abs() <= PARALLEL_TOL
                        && (off - ring.axis * off.dot(ring.axis)).length() <= tol
                }
                _ => false,
            };
            if !on_rim_circle {
                return Ok(false);
            }
            let Some(span) = angular_span(topo, edge, &frame)? else {
                return Ok(false);
            };
            if spans.iter().any(|&s| spans_overlap(s, span, eps)) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// What `edge` is to this chamfer, `d1` into `reference` (the cap when
/// `None`) and `d2` into its other face, or `None` when it is neither a
/// convex rim arc between a cylinder and a plane square to its axis nor the
/// cylinder's seam, or `reference` does not border it.
#[allow(clippy::too_many_lines)]
fn pick(
    topo: &Topology,
    adjacency: &AdjacencyIndex,
    edge: EdgeId,
    reference: Option<FaceId>,
    d1: f64,
    d2: f64,
) -> Result<Option<Pick>, crate::OperationsError> {
    let data = topo.edge(edge)?;
    let owners = adjacency.faces_for_edge(edge);
    if reference.is_some_and(|r| !owners.contains(&r)) {
        return Ok(None);
    }
    // The seam of a cylinder: one face on both sides, along a ruling.
    let one_face = match owners {
        [f] => Some(*f),
        [f, g] if f == g => Some(*f),
        _ => None,
    };
    if let Some(face) = one_face {
        let surface = topo.face(face)?.surface();
        let (a, b) = (
            topo.vertex(data.start())?.point(),
            topo.vertex(data.end())?.point(),
        );
        if let (FaceSurface::Cylinder(c), EdgeCurve::Line) = (surface, data.curve())
            && let Ok(along) = (b - a).normalize()
            && 1.0 - along.dot(c.axis()).abs() <= PARALLEL_TOL
        {
            return Ok(Some(Pick::Seam));
        }
        return Ok(None);
    }
    let EdgeCurve::Circle(circle) = data.curve() else {
        return Ok(None);
    };
    let &[f1, f2] = owners else {
        return Ok(None);
    };
    let (wall, cap) = match (topo.face(f1)?.surface(), topo.face(f2)?.surface()) {
        (FaceSurface::Cylinder(_), FaceSurface::Plane { .. }) => (f1, f2),
        (FaceSurface::Plane { .. }, FaceSurface::Cylinder(_)) => (f2, f1),
        _ => return Ok(None),
    };
    let FaceSurface::Cylinder(cylinder) = topo.face(wall)?.surface().clone() else {
        return Ok(None);
    };
    let FaceSurface::Plane {
        normal: cap_normal, ..
    } = topo.face(cap)?.surface().clone()
    else {
        return Ok(None);
    };
    let axis = cylinder.axis();
    let tol = 1e-7 * cylinder.radius().max(1.0);
    let off = circle.center() - cylinder.origin();
    if 1.0 - circle.normal().dot(axis).abs() > PARALLEL_TOL
        || 1.0 - cap_normal.dot(axis).abs() > PARALLEL_TOL
        || (off - axis * off.dot(axis)).length() > tol
        || (circle.radius() - cylinder.radius()).abs() > tol
    {
        return Ok(None);
    }
    let (d_cap, d_wall) = if reference == Some(wall) {
        (d2, d1)
    } else {
        (d1, d2)
    };
    let (a, b) = (
        topo.vertex(data.start())?.point(),
        topo.vertex(data.end())?.point(),
    );
    let (t0, t1) = data.curve().domain_with_endpoints(a, b);
    let mid_t = 0.5 * (t0 + t1);
    let point = data.curve().evaluate_with_endpoints(mid_t, a, b);
    let Ok(tangent) = data.curve().tangent_with_endpoints(mid_t, a, b).normalize() else {
        return Ok(None);
    };
    let (Some(w_cap), Some(w_wall)) = (
        into_face(topo, cap, edge, point, tangent)?,
        into_face(topo, wall, edge, point, tangent)?,
    ) else {
        return Ok(None);
    };
    let (Some(n_cap), Some(n_wall)) = (outward(topo, cap, point)?, outward(topo, wall, point)?)
    else {
        return Ok(None);
    };
    let convex = w_cap.dot(n_wall) < -1e-9 && w_wall.dot(n_cap) < -1e-9;
    let radial = {
        let off = point - cylinder.origin();
        (off - axis * off.dot(axis)).normalize()?
    };
    // Which way the cap runs off the rim, out from the axis or in.
    let side = w_cap.dot(radial).signum();
    if !convex {
        return Ok(None);
    }
    // The bevel's line run on past both contacts, out over the corner, so
    // it crosses the cap and the wall square enough to cut cleanly; the
    // cap's prism keeps the cut to the cap's side of both.
    let on_cap = point + w_cap * d_cap;
    let on_wall = point + w_wall * d_wall;
    let (past_cap, past_wall) = (
        on_cap + (on_cap - on_wall) * 0.5,
        on_wall + (on_wall - on_cap) * 0.5,
    );
    let corner = point + n_cap * (0.5 * d_wall) + n_wall * (0.5 * d_cap);
    Ok(Some(Pick::Cut(Box::new(Ring {
        cap,
        walls: vec![wall],
        arcs: vec![edge],
        origin: cylinder.origin(),
        axis,
        radius: cylinder.radius(),
        up: n_cap,
        on_rim: point,
        side,
        width: d_cap,
        triangle: [corner, past_cap, past_wall],
        depth: d_wall,
    }))))
}

/// Chamfers `edges` when they are convex arcs of cylinders' rims on planes
/// square to their axes.
///
/// Each arc is chamfered `d1` into its reference face (or into the cap with
/// `None`) and `d2` into the other: its bevel ring, kept to its cap's prism,
/// is cut away. A cylinder's seam is skipped. `None` for any other pick (one
/// with a concave arc included), for a reference face that does not border
/// its edge, when the pick holds no arc, when a ring's bevel would meet an
/// edge of its cap or wall other than its arcs and the plane walls rising
/// from the cap, or when a ring cannot be built, a cut fails, leaves an
/// invalid solid, or a ring's cut takes off other than the ring's own volume.
///
/// # Errors
///
/// Returns an error on a failed topology lookup.
pub fn chamfer_rim_arcs(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[(EdgeId, Option<FaceId>)],
    d1: f64,
    d2: f64,
) -> Result<Option<SolidId>, crate::OperationsError> {
    if edges.is_empty() || d1 <= 0.0 || d2 <= 0.0 {
        return Ok(None);
    }
    let faces = brepkit_topology::explorer::solid_faces(topo, solid)?;
    let adjacency = AdjacencyIndex::build_from_faces(topo, &faces)?;
    // One ring for each cap: its arcs on one circle, at one distance.
    let mut rings: HashMap<FaceId, Ring> = HashMap::new();
    for &(edge, reference) in edges {
        match pick(topo, &adjacency, edge, reference, d1, d2)? {
            None => return Ok(None),
            Some(Pick::Seam) => {}
            Some(Pick::Cut(ring)) => {
                let ring = *ring;
                if let Some(other) = rings.get_mut(&ring.cap) {
                    let off = ring.origin - other.origin;
                    let same = 1.0 - ring.axis.dot(other.axis).abs() <= PARALLEL_TOL
                        && (off - other.axis * off.dot(other.axis)).length() <= 1e-7
                        && (ring.radius - other.radius).abs() <= 1e-7
                        && (ring.depth - other.depth).abs() <= 1e-9
                        && (ring.width - other.width).abs() <= 1e-9;
                    if !same {
                        return Ok(None);
                    }
                    other.arcs.extend(ring.arcs);
                    for wall in ring.walls {
                        if !other.walls.contains(&wall) {
                            other.walls.push(wall);
                        }
                    }
                } else {
                    rings.insert(ring.cap, ring);
                }
            }
        }
    }
    if rings.is_empty() {
        return Ok(None);
    }
    let mut caps: Vec<FaceId> = rings.keys().copied().collect();
    caps.sort_by_key(|f| f.index());
    for cap in &caps {
        if !bevel_fits(topo, &faces, &adjacency, &rings[cap])? {
            log::debug!("chamfer of rim arcs: a bevel would meet another edge of its cap or wall");
            return Ok(None);
        }
    }
    match cut_rings(topo, solid, &caps, &rings) {
        Ok(result) => Ok(result),
        Err(e) => {
            log::debug!("chamfer of rim arcs: a ring could not be cut: {e}");
            Ok(None)
        }
    }
}

/// Cuts each cap's ring from `solid`; `None` when a cut fails, leaves an
/// invalid solid, or a ring's cut takes off other than its ring's volume.
fn cut_rings(
    topo: &mut Topology,
    solid: SolidId,
    caps: &[FaceId],
    rings: &HashMap<FaceId, Ring>,
) -> Result<Option<SolidId>, crate::OperationsError> {
    let opts = crate::boolean::BooleanOptions {
        mesh_fallback: false,
        ..crate::boolean::BooleanOptions::default()
    };
    // Each ring's cut is read on its own: a large ring would hide a small
    // one's shortfall in their sum.
    let mut volume = measured_volume(topo, solid)?;
    let mut result = solid;
    for cap in caps {
        let ring = &rings[cap];
        let margin = 1e-3 * ring.depth;
        let base = brepkit_topology::builder::make_planar_face(topo, &ring.triangle, 1e-7)?;
        let band = crate::revolve::revolve(topo, base, ring.origin, ring.axis, TAU)?;
        // The cap's prism, from the cap to below the bevel. Its sides stop
        // at the cap: lifted past it, they would lie on the walls rising
        // from the cap and leave slivers of them.
        let top = crate::copy::copy_face(topo, ring.cap)?;
        let prism = crate::extrude::extrude(topo, top, -ring.up, ring.depth + margin)?;
        let cutter = match crate::boolean::boolean_with_options(
            topo,
            crate::boolean::BooleanOp::Intersect,
            band,
            prism,
            opts,
        ) {
            Ok(cutter) => cutter,
            Err(e) => {
                log::debug!("chamfer of rim arcs: the ring's cut to its cap failed: {e}");
                return Ok(None);
            }
        };
        let ring_volume = measured_volume(topo, cutter)?;
        match crate::boolean::boolean_with_options(
            topo,
            crate::boolean::BooleanOp::Cut,
            result,
            cutter,
            opts,
        ) {
            Ok(cut) => result = cut,
            Err(e) => {
                log::debug!("chamfer of rim arcs: a cut failed: {e}");
                return Ok(None);
            }
        }
        let after = measured_volume(topo, result)?;
        if !takes_off(volume, after, ring_volume) {
            log::debug!(
                "chamfer of rim arcs: a cut took off {} (to within {}), its ring holds {} (to within {})",
                volume.volume - after.volume,
                volume.spread + after.spread,
                ring_volume.volume,
                ring_volume.spread
            );
            return Ok(None);
        }
        volume = after;
    }
    if !crate::validate::validate_solid(topo, result)?.is_valid() {
        log::debug!("chamfer of rim arcs: the result is not valid");
        return Ok(None);
    }
    Ok(Some(result))
}

/// A solid's volume, and how far from it the true volume may lie.
#[derive(Clone, Copy, Debug)]
struct Measured {
    volume: f64,
    spread: f64,
}

/// A deflection of `solid`'s own size. `solid_volume` caps a request at 5e-5
/// of its vertices' extent, and a wide curved face runs far past its
/// vertices: sized from the box alone, a request and its quarter would both be
/// capped to one tessellation.
fn volume_deflection(topo: &Topology, solid: SolidId) -> Result<f64, crate::OperationsError> {
    let bbox = crate::measure::solid_bounding_box(topo, solid)?;
    let mut corners: Option<(Point3, Point3)> = None;
    for vertex in brepkit_topology::explorer::solid_vertices(topo, solid)? {
        let p = topo.vertex(vertex)?.point();
        let (lo, hi) = corners.unwrap_or((p, p));
        corners = Some((
            Point3::new(lo.x().min(p.x()), lo.y().min(p.y()), lo.z().min(p.z())),
            Point3::new(hi.x().max(p.x()), hi.y().max(p.y()), hi.z().max(p.z())),
        ));
    }
    let mut extent = (bbox.max - bbox.min).length();
    if let Some((lo, hi)) = corners
        && (hi - lo).length() > 0.0
    {
        extent = extent.min((hi - lo).length());
    }
    Ok((extent * 5e-5).max(1e-9))
}

/// The volume of `solid` at [`volume_deflection`] and at a quarter of it: the
/// spread is their difference, and the rounding of the sum.
fn measured_volume(topo: &Topology, solid: SolidId) -> Result<Measured, crate::OperationsError> {
    let deflection = volume_deflection(topo, solid)?;
    let coarse = crate::measure::solid_volume(topo, solid, deflection)?;
    let fine = crate::measure::solid_volume(topo, solid, 0.25 * deflection)?;
    Ok(Measured {
        volume: fine,
        spread: (fine - coarse).abs() + 1e-12 * fine.abs(),
    })
}

/// Whether a cut from `before` to `after` takes off a ring's volume
/// `removed`, to a ten-thousandth of it: the measured shortfall and the
/// three volumes' spreads together stay within that.
fn takes_off(before: Measured, after: Measured, removed: Measured) -> bool {
    let off = ((before.volume - after.volume) - removed.volume).abs();
    off + before.spread + after.spread + removed.spread <= 1e-4 * removed.volume
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use brepkit_math::mat::Mat4;
    use brepkit_topology::Topology;
    use brepkit_topology::edge::EdgeCurve;
    use brepkit_topology::explorer::{solid_edges, solid_faces};
    use brepkit_topology::face::FaceSurface;

    use super::chamfer_rim_arcs;
    use crate::boolean::{BooleanOp, boolean};
    use crate::primitives::{make_box, make_cylinder};

    fn exact(volume: f64) -> super::Measured {
        super::Measured {
            volume,
            spread: 1e-12 * volume,
        }
    }

    /// On a part of 2e8 (a block 600 on a side), rings holding 10: a cut
    /// that takes off nothing, or 1% short of the rings, is not the rings'
    /// cut.
    #[test]
    fn a_wrong_or_empty_cut_on_a_large_part_is_not_the_rings() {
        use super::takes_off;
        let (before, rings) = (2.0e8, exact(10.0));
        assert!(!takes_off(exact(before), exact(before), rings));
        assert!(!takes_off(exact(before), exact(before - 9.9), rings));
        assert!(takes_off(exact(before), exact(before - 10.0), rings));
    }

    /// A ring holding 100, to a ten-thousandth: 0.01. A cut measured to take
    /// off 99.991 with the volumes known to 0.009 may take off 99.982.
    #[test]
    fn a_cut_measured_near_the_ring_within_its_spread_alone_declines() {
        use super::{Measured, takes_off};
        let known = |volume, spread| Measured { volume, spread };
        assert!(!takes_off(
            known(1000.0, 0.004),
            known(1000.0 - 99.991, 0.004),
            known(100.0, 0.001)
        ));
    }

    #[test]
    fn volumes_that_cannot_resolve_the_rings_decline() {
        use super::{Measured, takes_off};
        let rough = |volume| Measured {
            volume,
            spread: 0.01,
        };
        assert!(!takes_off(rough(1.0e6), rough(1.0e6 - 10.0), exact(10.0)));
    }

    /// A boss of radius 250 and 0.69999 tall on a plate: a bevel 0.7 down
    /// its wall would run 0.00001 into the plate, the cutter's excess lying
    /// in the plate's material where the volume cannot tell it apart.
    #[test]
    fn a_wall_a_hair_shorter_than_the_bevel_declines() {
        let mut topo = Topology::new();
        let plate = make_box(&mut topo, 600.0, 600.0, 5.0).unwrap();
        crate::transform::transform_solid(
            &mut topo,
            plate,
            &Mat4::translation(-300.0, -300.0, 0.0),
        )
        .unwrap();
        let boss = make_cylinder(&mut topo, 250.0, 0.69999).unwrap();
        crate::transform::transform_solid(&mut topo, boss, &Mat4::translation(0.0, 0.0, 5.0))
            .unwrap();
        let part = boolean(&mut topo, BooleanOp::Fuse, plate, boss).unwrap();
        let rim: Vec<_> = solid_edges(&topo, part)
            .unwrap()
            .into_iter()
            .filter(|&e| match topo.edge(e).unwrap().curve() {
                EdgeCurve::Circle(c) => (c.center().z() - 5.69999).abs() < 1e-9,
                _ => false,
            })
            .map(|e| (e, None))
            .collect();
        assert!(!rim.is_empty(), "the boss's top rim");
        let got = chamfer_rim_arcs(&mut topo, part, &rim, 0.7, 0.7).unwrap();
        assert!(got.is_none(), "a bevel past the wall's foot");
    }

    /// A disc of radius 250, 1 tall: its vertices lie on its seam, 1 apart,
    /// in a box 500 across. `solid_volume` caps a request at 5e-5 of that 1,
    /// so the deflection must start no higher for its quarter to differ.
    #[test]
    fn a_wide_discs_volume_is_measured_at_two_deflections() {
        let mut topo = Topology::new();
        let disc = make_cylinder(&mut topo, 250.0, 1.0).unwrap();
        let deflection = super::volume_deflection(&topo, disc).unwrap();
        assert!(deflection <= 5e-5, "{deflection}");
    }

    #[test]
    fn a_reference_face_off_the_edge_declines() {
        let mut topo = Topology::new();
        let rod = make_cylinder(&mut topo, 2.5, 5.0).unwrap();
        let block = make_box(&mut topo, 3.4, 5.4, 5.0).unwrap();
        crate::transform::transform_solid(&mut topo, block, &Mat4::translation(-1.7, -2.7, 5.0))
            .unwrap();
        let part = boolean(&mut topo, BooleanOp::Fuse, rod, block).unwrap();
        // The arcs beside the block, the ones this chamfer cuts.
        let rim: Vec<_> = solid_edges(&topo, part)
            .unwrap()
            .into_iter()
            .filter(|&e| {
                let edge = topo.edge(e).unwrap();
                let EdgeCurve::Circle(c) = edge.curve() else {
                    return false;
                };
                let (a, b) = (
                    topo.vertex(edge.start()).unwrap().point(),
                    topo.vertex(edge.end()).unwrap().point(),
                );
                let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
                let mid = edge.curve().evaluate_with_endpoints(0.5 * (t0 + t1), a, b);
                (c.center().z() - 5.0).abs() < 1e-9 && mid.x().abs() > 1.7
            })
            .collect();
        let bottom = solid_faces(&topo, part)
            .unwrap()
            .into_iter()
            .find(|&f| match topo.face(f).unwrap().surface() {
                FaceSurface::Plane { normal, d } => normal.z().abs() > 0.5 && d.abs() < 1e-9,
                _ => false,
            })
            .unwrap();
        let on_cap: Vec<_> = rim.iter().map(|&e| (e, None)).collect();
        assert!(
            chamfer_rim_arcs(&mut topo, part, &on_cap, 0.7, 0.3)
                .unwrap()
                .is_some(),
            "the rim's arcs, 0.7 across the cap"
        );
        let off_edge: Vec<_> = rim.iter().map(|&e| (e, Some(bottom))).collect();
        assert!(
            chamfer_rim_arcs(&mut topo, part, &off_edge, 0.7, 0.3)
                .unwrap()
                .is_none(),
            "the rod's bottom borders none of the rim's arcs"
        );
    }
}
