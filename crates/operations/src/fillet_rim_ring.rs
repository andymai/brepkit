//! A round of a circular rim, cut as the ring its section sweeps.
//!
//! A cylinder wall's rim on a plane cap square to its axis, convex (the cap
//! on top of the wall's material), is rounded by cutting away the ring the
//! round's spandrel sweeps round the axis: the region between the rim's
//! corner and the round's arc, a quarter of the round's circle from its
//! contact on the cap to its contact on the wall. The rim may be an arc,
//! where other faces cut the wall or the cap (a hinge's boss standing over
//! clearance bores): the round then runs on past the arc's ends until those
//! faces cut it off, as the ball rolls on while it has material under it.
//! The blend engine ends such a round at the arc's ends, and its trim can
//! leave a face's outline crossing itself.
//!
//! The ring is swept a whole turn, and only its material reached from the
//! picked rim through the part is cut: a part of the ring's material that
//! the part's own faces cut off from the rim (a knuckle's top, under the
//! same circle on the far side of the slot) is no part of the round, and is
//! boxed off the ring before the cut. The ball must rest on the cap and on the
//! wall under the rim's middle, and the round must meet nothing standing on
//! the cap or out from the wall, which the ring would cut a groove under. The
//! cut is kept only when it builds exactly, takes off no more than the ring
//! holds and something of it, and leaves a valid solid.

use std::f64::consts::{PI, TAU};

use brepkit_math::aabb::Aabb3;
use brepkit_math::curves::Circle3D;
use brepkit_math::madd::Madd;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

/// How far parallel two unit directions must be, as `1 - |a . b|`.
const PARALLEL_TOL: f64 = 1e-9;

/// The rim's circle, the angle it runs, the axis direction into the wall's
/// material, and a radial direction through its start.
struct Rim {
    circle: Circle3D,
    /// The angle the rim runs round the axis from `radial`, about the
    /// circle's normal.
    span: f64,
    into: Vec3,
    radial: Vec3,
    cap: FaceId,
    wall: FaceId,
}

/// The picked edge as a convex rim (a whole circle or an arc of one) between
/// a plane cap square to the axis and a coaxial cylinder wall of the rim's
/// radius under it, or `None`.
fn rim(
    topo: &Topology,
    solid: SolidId,
    edge_id: EdgeId,
) -> Result<Option<Rim>, crate::OperationsError> {
    let edge = topo.edge(edge_id)?;
    let EdgeCurve::Circle(circle) = edge.curve() else {
        return Ok(None);
    };
    let at = topo.vertex(edge.start())?.point();
    let end = topo.vertex(edge.end())?.point();
    let (t0, t1) = edge.curve().domain_with_endpoints(at, end);
    let span = if edge.start() == edge.end() {
        TAU
    } else {
        (t1 - t0).abs()
    };
    let tol = brepkit_math::tolerance::Tolerance::new().linear;
    let reach = tol.max(edge.tolerance().unwrap_or(0.0));
    let uses = brepkit_topology::explorer::edge_to_face_map(topo, solid)?;
    let Some(faces @ [_, _]) = uses.get(&edge_id.index()).map(|f| &f[..]) else {
        return Ok(None);
    };
    let n = circle.normal();
    let mut cap = None;
    let mut wall_ok = false;
    for &f in faces {
        let face = topo.face(f)?;
        let sign = if face.is_reversed() { -1.0 } else { 1.0 };
        match face.surface() {
            FaceSurface::Plane { normal, .. } => {
                if 1.0 - normal.dot(n).abs() > PARALLEL_TOL {
                    return Ok(None);
                }
                cap = Some((f, *normal * sign));
            }
            FaceSurface::Cylinder(c) => {
                let off = circle.center() - c.origin();
                let across = off - c.axis() * off.dot(c.axis());
                if 1.0 - c.axis().dot(n).abs() > PARALLEL_TOL
                    || across.length() > reach
                    || (c.radius() - circle.radius()).abs() > reach
                {
                    return Ok(None);
                }
                // The wall faces away from its axis: the material is inside.
                wall_ok = sign > 0.0;
            }
            FaceSurface::Cone(_)
            | FaceSurface::Sphere(_)
            | FaceSurface::Torus(_)
            | FaceSurface::Nurbs(_) => return Ok(None),
        }
    }
    let Some((cap, cap_out)) = cap else {
        return Ok(None);
    };
    if !wall_ok {
        return Ok(None);
    }
    let into = -cap_out;
    // The wall runs from the rim into the material, under the cap.
    let wall = faces.iter().copied().find(|&f| {
        topo.face(f)
            .is_ok_and(|face| matches!(face.surface(), FaceSurface::Cylinder(_)))
    });
    let Some(wall) = wall else {
        return Ok(None);
    };
    let mut below = false;
    for v in brepkit_topology::explorer::face_vertices(topo, wall)? {
        let h = (topo.vertex(v)?.point() - circle.center()).dot(into);
        if h < -reach {
            return Ok(None);
        }
        below |= h > reach;
    }
    if !below {
        return Ok(None);
    }
    let Ok(radial) = (at - circle.center()).normalize() else {
        return Ok(None);
    };
    // The arc runs from its start round the circle's normal by `span`; read
    // the way it runs from its middle.
    let mid = edge
        .curve()
        .evaluate_with_endpoints(0.5 * (t0 + t1), at, end);
    let turns = (at - circle.center()).cross(mid - circle.center()).dot(n) >= 0.0;
    let span = if turns { span } else { -span };
    Ok(Some(Rim {
        circle: circle.clone(),
        span,
        into,
        radial,
        cap,
        wall,
    }))
}

/// The axis the rim turns about (by a positive angle from its start).
fn turn_axis(rim: &Rim) -> Vec3 {
    if rim.span >= 0.0 {
        rim.circle.normal()
    } else {
        -rim.circle.normal()
    }
}

/// `rim`'s radial direction turned by `angle` about `axis`.
fn radial_at(rim: &Rim, axis: Vec3, angle: f64) -> Vec3 {
    rim.radial * angle.cos() + axis.cross(rim.radial) * angle.sin()
}

/// The ring the round of `rim` at `radius` cuts away: its section swept a
/// whole turn about the rim's axis, from `from` (an angle about
/// [`turn_axis`] from the rim's start), where the ring's seam lies.
fn ring(
    topo: &mut Topology,
    rim: &Rim,
    radius: f64,
    from: f64,
) -> Result<SolidId, crate::OperationsError> {
    let face = section(topo, rim, radius, from)?;
    crate::revolve::revolve_with_spindle_bands(topo, face, rim.circle.center(), turn_axis(rim))
}

/// The section of what the round of `rim` at `radius` cuts away, at the
/// angle `from` about [`turn_axis`] from the rim's start.
fn section(
    topo: &mut Topology,
    rim: &Rim,
    radius: f64,
    from: f64,
) -> Result<FaceId, crate::OperationsError> {
    let axis = turn_axis(rim);
    let (o, h) = (rim.circle.center(), rim.into);
    let u = radial_at(rim, axis, from);
    let big = rim.circle.radius();
    let a = o + u * (big - radius);
    let b = o + u * big;
    let c = o + u * big + h * radius;
    let centre = o + u * (big - radius) + h * radius;
    let tol = brepkit_math::tolerance::Tolerance::new().linear;
    let [va, vb, vc] = [a, b, c].map(|q| topo.add_vertex(Vertex::new(q, tol)));
    let ab = topo.add_edge(Edge::new(va, vb, EdgeCurve::Line));
    let bc = topo.add_edge(Edge::new(vb, vc, EdgeCurve::Line));
    // From the wall's contact (at angle 0, along `u`) a quarter turn to the
    // cap's contact, against `h`.
    let arc = Circle3D::new_with_ref(centre, h.cross(u), radius, u)?;
    let ca = topo.add_edge(Edge::new(vc, va, EdgeCurve::Circle(arc)));
    let wire = Wire::new(
        [ab, bc, ca]
            .into_iter()
            .map(|e| OrientedEdge::new(e, true))
            .collect(),
        true,
    )?;
    let wire = topo.add_wire(wire);
    Ok(brepkit_topology::builder::make_planar_face_from_wire(
        topo, wire,
    )?)
}

/// Where the round of a rim's arc stops at one of its ends.
#[derive(Clone, Copy)]
enum ArcEnd {
    /// On the arc's own section there: a picked edge runs on from it, or a
    /// plane face square to it ends the part.
    Square,
    /// On a plane face leaning to it: the face's outward normal, and how far
    /// round the ring runs past the rim's end to clear the face's plane.
    Leaning(Vec3, f64),
}

/// Where the round of `rim` stops at its end `vertex`, at the angle `at`
/// from its start, the arc running out along `out`. `None` where neither a
/// picked edge nor one plane face ends it.
#[allow(clippy::too_many_arguments)]
fn arc_end(
    topo: &Topology,
    solid: SolidId,
    rim: &Rim,
    radius: f64,
    edge_id: EdgeId,
    vertex: brepkit_topology::vertex::VertexId,
    (at, forward): (f64, bool),
    picked: &[EdgeId],
) -> Result<Option<ArcEnd>, crate::OperationsError> {
    const STEPS: u32 = 256;
    let axis = turn_axis(rim);
    let sign = if forward { 1.0 } else { -1.0 };
    let out = axis.cross(radial_at(rim, axis, at)) * sign;
    let p = topo.vertex(vertex)?.point();
    for &other in picked {
        let edge = topo.edge(other)?;
        if other == edge_id || (edge.start() != vertex && edge.end() != vertex) {
            continue;
        }
        let (a, b) = (
            topo.vertex(edge.start())?.point(),
            topo.vertex(edge.end())?.point(),
        );
        let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
        let t = if edge.start() == vertex { t0 } else { t1 };
        if let Ok(d) = edge.curve().tangent_with_endpoints(t, a, b).normalize()
            && 1.0 - d.dot(out).abs() <= 1e-9
        {
            return Ok(Some(ArcEnd::Square));
        }
    }
    let mut normal = None;
    for face_id in brepkit_topology::explorer::solid_faces(topo, solid)? {
        if face_id == rim.cap
            || face_id == rim.wall
            || !brepkit_topology::explorer::face_vertices(topo, face_id)?.contains(&vertex)
        {
            continue;
        }
        let face = topo.face(face_id)?;
        let FaceSurface::Plane { normal: n, .. } = face.surface() else {
            return Ok(None);
        };
        let n = if face.is_reversed() { -*n } else { *n };
        if n.dot(out) > 0.2 && normal.replace(n).is_some() {
            return Ok(None);
        }
    }
    let Some(n) = normal else {
        return Ok(None);
    };
    if 1.0 - n.dot(out) <= PARALLEL_TOL {
        return Ok(Some(ArcEnd::Square));
    }
    // The rim itself stays on the face's material side.
    let (o, big) = (rim.circle.center(), rim.circle.radius());
    let off = |angle: f64, rho: f64| (o + radial_at(rim, axis, angle) * rho - p).dot(n);
    let tol = 1e-6 * big.max(1.0);
    if (0..=STEPS).any(|k| off(rim.span.abs() * f64::from(k) / f64::from(STEPS), big) > tol) {
        return Ok(None);
    }
    // On round until the whole section is past the plane.
    let step = radius / big / 16.0;
    for k in 1..=STEPS {
        let past = step * f64::from(k);
        if past > 0.25 * PI {
            break;
        }
        let angle = at + sign * past;
        if off(angle, big) > 0.01 * radius && off(angle, big - radius) > 0.01 * radius {
            return Ok(Some(ArcEnd::Leaning(n, past)));
        }
    }
    Ok(None)
}

/// What rounding `edge` of `solid` at `radius` cuts away where it is an arc
/// of a rim: the ring's sector under the arc, stopping at each end on the
/// plane face the arc ends on, or on the arc's own section where one of
/// `picked` runs on from it. `None` for any other edge.
///
/// # Errors
///
/// Returns an error if a topology lookup fails.
pub fn arc_tool(
    topo: &mut Topology,
    solid: SolidId,
    edge: EdgeId,
    radius: f64,
    picked: &[EdgeId],
) -> Result<Option<SolidId>, crate::OperationsError> {
    let Some(rim) = rim(topo, solid, edge)? else {
        return Ok(None);
    };
    let span = rim.span.abs();
    if radius <= 0.0 || radius >= rim.circle.radius() || span > PI {
        return Ok(None);
    }
    if !rests_under_its_middle(topo, &rim, radius)? {
        return Ok(None);
    }
    let (start, end) = (topo.edge(edge)?.start(), topo.edge(edge)?.end());
    let mut ends = Vec::with_capacity(2);
    for (vertex, at) in [(start, (0.0, false)), (end, (span, true))] {
        let Some(stop) = arc_end(topo, solid, &rim, radius, edge, vertex, at, picked)? else {
            return Ok(None);
        };
        ends.push((vertex, stop));
    }
    let past = |k: usize| match ends[k].1 {
        ArcEnd::Square => 0.0,
        ArcEnd::Leaning(_, past) => past,
    };
    let face = section(topo, &rim, radius, -past(0))?;
    let (o, axis) = (rim.circle.center(), turn_axis(&rim));
    let mut tool = crate::revolve::revolve(topo, face, o, axis, span + past(0) + past(1))?;
    for &(vertex, stop) in &ends {
        let ArcEnd::Leaning(n, past) = stop else {
            continue;
        };
        // A block past the face's plane that takes in what ran on past it.
        let p = topo.vertex(vertex)?.point();
        let size = 2.0f64.madd(rim.circle.radius() * past, 4.0 * radius);
        let across = rim.into.cross(n);
        let corners = [
            p + across * size + rim.into * size,
            p - across * size + rim.into * size,
            p - across * size - rim.into * size,
            p + across * size - rim.into * size,
        ];
        let wire = brepkit_topology::builder::make_polygon_wire(topo, &corners, 1e-7)?;
        let base = brepkit_topology::builder::make_planar_face_from_wire(topo, wire)?;
        let block = crate::extrude::extrude(topo, base, n, size)?;
        match crate::boolean::boolean_with_options(
            topo,
            crate::boolean::BooleanOp::Cut,
            tool,
            block,
            crate::boolean::BooleanOptions {
                mesh_fallback: false,
                ..crate::boolean::BooleanOptions::default()
            },
        ) {
            Ok(kept) => tool = kept,
            Err(e) => {
                log::debug!("fillet rim by ring: stopping an arc on its end face failed: {e}");
                return Ok(None);
            }
        }
    }
    Ok(Some(tool))
}

/// Whether the round of `edge`, an arc of a rim of `solid`, cut a groove
/// into something standing beside it in `result` (see [`grooves`]).
///
/// # Errors
///
/// Returns an error if a topology lookup fails.
pub fn arc_grooves(
    topo: &Topology,
    solid: SolidId,
    edge: EdgeId,
    radius: f64,
    result: SolidId,
) -> Result<bool, crate::OperationsError> {
    match rim(topo, solid, edge)? {
        Some(rim) => grooves(topo, result, &rim, radius),
        None => Ok(false),
    }
}

/// Points along every edge of `face`'s wires, and the farthest an edge
/// strays half way between two of them from the chord there.
fn edge_samples(
    topo: &Topology,
    face: FaceId,
) -> Result<(Vec<Point3>, f64), crate::OperationsError> {
    let face = topo.face(face)?;
    let mut points = Vec::new();
    let mut stray = 0.0_f64;
    for wire in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        for oe in topo.wire(wire)?.edges() {
            let edge = topo.edge(oe.edge())?;
            let (a, b) = (
                topo.vertex(edge.start())?.point(),
                topo.vertex(edge.end())?.point(),
            );
            let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
            let at = |x: f64| {
                let t = (t1 - t0).madd(x / 16.0, t0);
                edge.curve().evaluate_with_endpoints(t, a, b)
            };
            for k in 0..=16 {
                let k = f64::from(k);
                points.push(at(k));
                if k > 0.0 {
                    let (p, q) = (at(k - 1.0), at(k));
                    stray = stray.max((at(k - 0.5) - (p + (q - p) * 0.5)).length());
                }
            }
        }
    }
    Ok((points, stray))
}

/// The root of `k`'s set in a union-find forest.
fn root(group: &mut [usize], mut k: usize) -> usize {
    while group[k] != k {
        group[k] = group[group[k]];
        k = group[k];
    }
    k
}

/// The faces of `solid` on the torus of `rim`'s round.
fn round_faces(
    topo: &Topology,
    solid: SolidId,
    rim: &Rim,
    radius: f64,
) -> Result<Vec<FaceId>, crate::OperationsError> {
    let big = rim.circle.radius();
    let centre = rim.circle.center() + rim.into * radius;
    let reach = 1e-6 * big.max(1.0);
    let mut found = Vec::new();
    for face in brepkit_topology::explorer::solid_faces(topo, solid)? {
        if let FaceSurface::Torus(t) = topo.face(face)?.surface()
            && 1.0 - t.z_axis().dot(rim.into).abs() <= PARALLEL_TOL
            && (t.center() - centre).length() <= reach
            && (t.major_radius() - (big - radius)).abs() <= reach
            && (t.minor_radius() - radius).abs() <= reach
        {
            found.push(face);
        }
    }
    Ok(found)
}

/// Whether the ball under the middle of `rim` rests on its cap and its wall:
/// past the end of either, or under something standing there, the round has
/// no contact to end on.
fn rests_under_its_middle(
    topo: &Topology,
    rim: &Rim,
    radius: f64,
) -> Result<bool, crate::OperationsError> {
    let mid = radial_at(rim, turn_axis(rim), 0.5 * rim.span.abs());
    let (o, big) = (rim.circle.center(), rim.circle.radius());
    for (point, face) in [
        (o + mid * (big - radius), rim.cap),
        (o + mid * big + rim.into * radius, rim.wall),
    ] {
        if crate::distance::point_to_face(topo, point, face)?.distance > 1e-3 * radius {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether the ring cut a groove into something standing on the cap or out
/// from the wall: the round then meets, in the cut's `result`, the groove's
/// roof in the cap's plane or its side on the wall's cylinder, each facing
/// back into the ring.
fn grooves(
    topo: &Topology,
    result: SolidId,
    rim: &Rim,
    radius: f64,
) -> Result<bool, crate::OperationsError> {
    let (o, h, big) = (rim.circle.center(), rim.into, rim.circle.radius());
    let reach = 1e-6 * big.max(1.0);
    let uses = brepkit_topology::explorer::edge_to_face_map(topo, result)?;
    for round in round_faces(topo, result, rim, radius)? {
        let face = topo.face(round)?;
        for wire in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            for oe in topo.wire(wire)?.edges() {
                for &beside in uses.get(&oe.edge().index()).into_iter().flatten() {
                    let face = topo.face(beside)?;
                    let sign = if face.is_reversed() { -1.0 } else { 1.0 };
                    let groove = match face.surface() {
                        FaceSurface::Plane { normal, d } => {
                            let on = normal.dot(Vec3::new(o.x(), o.y(), o.z())) - d;
                            on.abs() <= reach && sign * normal.dot(h) > 1.0 - PARALLEL_TOL
                        }
                        FaceSurface::Cylinder(c) => {
                            let off = c.origin() - o;
                            sign < 0.0
                                && 1.0 - c.axis().dot(h).abs() <= PARALLEL_TOL
                                && (off - h * off.dot(h)).length() <= reach
                                && (c.radius() - big).abs() <= reach
                        }
                        FaceSurface::Cone(_)
                        | FaceSurface::Sphere(_)
                        | FaceSurface::Torus(_)
                        | FaceSurface::Nurbs(_) => false,
                    };
                    if groove {
                        return Ok(true);
                    }
                }
            }
        }
    }
    Ok(false)
}

/// The boxes of the ring's pieces in `cut` (the part with the whole ring
/// cut away) that the part's own faces keep apart from the round: the
/// round's torus left in `cut` falls into pieces joined by edges, and the
/// pieces joined to the one under the rim's middle are the round; each other
/// piece's material lies between it and the wall, which its box takes in.
/// `None` where a box would take in any of the round.
fn stray_boxes(
    topo: &Topology,
    cut: SolidId,
    rim: &Rim,
    radius: f64,
) -> Result<Option<Vec<Aabb3>>, crate::OperationsError> {
    use std::collections::{BTreeMap, HashMap};
    let axis = turn_axis(rim);
    let (o, h, big) = (rim.circle.center(), rim.into, rim.circle.radius());
    let pieces = round_faces(topo, cut, rim, radius)?;
    // Pieces sharing an edge are one.
    let mut group: Vec<usize> = (0..pieces.len()).collect();
    let mut by_edge: HashMap<EdgeId, usize> = HashMap::new();
    for (k, &face) in pieces.iter().enumerate() {
        let f = topo.face(face)?;
        for wire in std::iter::once(f.outer_wire()).chain(f.inner_wires().iter().copied()) {
            for oe in topo.wire(wire)?.edges() {
                if let Some(&other) = by_edge.get(&oe.edge()) {
                    let (a, b) = (root(&mut group, k), root(&mut group, other));
                    group[a] = b;
                } else {
                    by_edge.insert(oe.edge(), k);
                }
            }
        }
    }
    // The round's point under the rim's middle: on its arc, half way round.
    let mid = radial_at(rim, axis, 0.5 * rim.span.abs());
    let centre = o + mid * (big - radius) + h * radius;
    let under = centre + (mid - h) * (radius * std::f64::consts::FRAC_1_SQRT_2);
    let mut samples = Vec::with_capacity(pieces.len());
    for &face in &pieces {
        samples.push(edge_samples(topo, face)?);
    }
    let mut nearest: Option<(f64, usize)> = None;
    for (k, &face) in pieces.iter().enumerate() {
        let d = crate::distance::point_to_face(topo, under, face)?.distance;
        if nearest.is_none_or(|(best, _)| d < best) {
            nearest = Some((d, k));
        }
    }
    let Some((d, round)) = nearest else {
        return Ok(None);
    };
    if d > 1e-3 * radius {
        log::debug!("fillet rim by ring: no piece of the round lies under the rim ({d})");
        return Ok(None);
    }
    let round = root(&mut group, round);
    let mut boxes = Vec::new();
    let mut held = Vec::new();
    let mut stray: BTreeMap<usize, (Vec<Point3>, f64)> = BTreeMap::new();
    for k in 0..pieces.len() {
        if root(&mut group, k) == round {
            held.extend(samples[k].0.iter().copied());
            continue;
        }
        // Each point with its run out to the wall at its height.
        let (points, between) = stray.entry(root(&mut group, k)).or_default();
        *between = between.max(samples[k].1);
        for &p in &samples[k].0 {
            let off = p - o;
            let along = h * off.dot(h);
            if let Ok(out) = (off - along).normalize() {
                points.push(o + along + out * big);
            }
            points.push(p);
        }
    }
    // The ring's edges at the wall bend as those of the torus do, at most
    // twice as far off their chords where the round is no more than half the
    // wall's radius, and by the ratio of the two radii past that.
    let widen = (big / (big - radius)).max(2.0);
    for (points, between) in stray.values() {
        let margin = 0.05f64.madd(radius, widen * between);
        boxes.push(Aabb3::from_points(points.iter().copied()).expanded(margin));
    }
    if held
        .iter()
        .any(|&p| boxes.iter().any(|b| b.contains_point(p)))
    {
        log::debug!("fillet rim by ring: a stray piece lies too near the round to box off");
        return Ok(None);
    }
    Ok(Some(boxes))
}

/// `edges` of `solid` rounded at `radius` by cutting the ring a circular
/// rim's round sweeps, or `None` where `edges` is not one such rim or the
/// cut does not build exactly.
///
/// # Errors
///
/// Returns an error if a topology lookup fails.
pub fn fillet_rim_by_ring(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
) -> Result<Option<SolidId>, crate::OperationsError> {
    let mut picked = edges.to_vec();
    picked.sort_unstable_by_key(|e| e.index());
    picked.dedup();
    let [edge] = picked[..] else {
        return Ok(None);
    };
    let Some(rim) = rim(topo, solid, edge)? else {
        return Ok(None);
    };
    if radius <= 0.0 || radius >= rim.circle.radius() {
        return Ok(None);
    }
    if !rests_under_its_middle(topo, &rim, radius)? {
        log::debug!("fillet rim by ring: the ball rests off the cap or the wall");
        return Ok(None);
    }
    let opts = crate::boolean::BooleanOptions {
        mesh_fallback: false,
        ..crate::boolean::BooleanOptions::default()
    };
    // The ring's seam lies opposite the arc's middle, away from the round.
    let seam = 0.5f64.madd(rim.span.abs(), PI);
    let whole = ring(topo, &rim, radius, seam)?;
    let mut tool = crate::copy::copy_solid(topo, whole)?;
    let part = crate::copy::copy_solid(topo, solid)?;
    let cut = match crate::boolean::boolean_with_options(
        topo,
        crate::boolean::BooleanOp::Cut,
        part,
        whole,
        opts,
    ) {
        Ok(cut) => cut,
        Err(e) => {
            log::debug!("fillet rim by ring: the whole ring's cut failed: {e}");
            return Ok(None);
        }
    };
    let Some(boxes) = stray_boxes(topo, cut, &rim, radius)? else {
        return Ok(None);
    };
    for b in &boxes {
        log::debug!("fillet rim by ring: boxing off {:?} .. {:?}", b.min, b.max);
        let size = b.max - b.min;
        let block = crate::primitives::make_box(topo, size.x(), size.y(), size.z())?;
        crate::transform::transform_solid(
            topo,
            block,
            &brepkit_math::mat::Mat4::translation(b.min.x(), b.min.y(), b.min.z()),
        )?;
        match crate::boolean::boolean_with_options(
            topo,
            crate::boolean::BooleanOp::Cut,
            tool,
            block,
            opts,
        ) {
            Ok(rest) => tool = rest,
            Err(e) => {
                log::debug!("fillet rim by ring: boxing off a stray piece failed: {e}");
                return Ok(None);
            }
        }
    }
    let held = crate::measure::solid_volume(topo, tool, 1e-3 * radius)?;
    let before = crate::measure::solid_volume(topo, solid, 1e-3 * radius)?;
    let result = if boxes.is_empty() {
        cut
    } else {
        match crate::boolean::boolean_with_options(
            topo,
            crate::boolean::BooleanOp::Cut,
            solid,
            tool,
            opts,
        ) {
            Ok(cut) => cut,
            Err(e) => {
                log::debug!("fillet rim by ring: the cut failed: {e}");
                return Ok(None);
            }
        }
    };
    let after = crate::measure::solid_volume(topo, result, 1e-3 * radius)?;
    let removed = before - after;
    if removed > held * (1.0 + 1e-3) || removed <= 1e-3 * held {
        log::debug!("fillet rim by ring: took off {removed}, the ring holds {held}");
        return Ok(None);
    }
    if !crate::validate::validate_solid(topo, result)?.is_valid() {
        log::debug!("fillet rim by ring: the result is not valid");
        return Ok(None);
    }
    if grooves(topo, result, &rim, radius)? {
        log::debug!("fillet rim by ring: the ring cuts under what stands beside the rim");
        return Ok(None);
    }
    // A boss whose whole foot lies on the ring is cut free of the part.
    let pieces = crate::compound_ops::solid_pieces(topo, result)?.len();
    if pieces > 1 && pieces > crate::compound_ops::solid_pieces(topo, solid)?.len() {
        log::debug!("fillet rim by ring: the cut parts the solid");
        return Ok(None);
    }
    Ok(Some(result))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    /// A rim is read by the faces of the part it is picked on, whatever other
    /// face in the topology shares its edge.
    #[test]
    fn a_face_of_another_part_on_the_rim_does_not_hide_it() {
        let mut topo = Topology::new();
        let drum = crate::primitives::make_cylinder(&mut topo, 5.0, 4.0).unwrap();
        let edges = brepkit_topology::explorer::solid_edges(&topo, drum).unwrap();
        let round = |e: &EdgeId| matches!(topo.edge(*e).unwrap().curve(), EdgeCurve::Circle(_));
        let edge = edges.into_iter().find(round).unwrap();
        assert!(rim(&topo, drum, edge).unwrap().is_some());
        let wire = Wire::new(vec![OrientedEdge::new(edge, true)], true).unwrap();
        let wire = topo.add_wire(wire);
        brepkit_topology::builder::make_planar_face_from_wire(&mut topo, wire).unwrap();
        assert!(topo.faces_of_edge(edge).len() > 2);
        assert!(rim(&topo, drum, edge).unwrap().is_some());
    }
}
