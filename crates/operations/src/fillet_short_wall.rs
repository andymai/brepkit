//! A round on the whole rim of a plane cap whose walls are shorter than the
//! radius.
//!
//! The part is a prism: a plane cap, a plane floor parallel to it, and walls
//! square to both, planes and cylinders along the cap's normal. When the
//! round's radius `r` exceeds the walls' height `h`, a ball touching the cap
//! and a wall would touch the wall below the floor, so the blend engine
//! refuses the edges. A ball of radius `r` can still roll touching the cap
//! and passing over the floor's rim: its centre is `r` below the cap and
//! `s = sqrt(r² - (r - h)²)` in from the wall, and the wall goes whole.
//!
//! That round is the one the blend engine makes on the same prism with its
//! walls set out by `δ = r - s` and made taller than `r`: the ball touches the
//! cap and the set-out wall, so its centre is `r` below the cap and `r` in
//! from the set-out wall, which is `s` in from the original wall. Cut back to
//! the floor, the rounded prism passes through the floor's rim, and between
//! the floor and the cap it lies inside the original walls.
//!
//! The result is returned only when it is proved. Every edge must be run
//! once each way by the faces' wires, each read about its face's outward
//! side, and the volume the round takes off, read by exact integration over
//! the faces about two points far apart, must be the round's. That volume follows from the rim: at a height `z` above the
//! floor the ball reaches `f(z)` in from the wall, and the cap's outline set
//! in by `t` holds `A - P t + K t²`, where `P` is the rim's length and `K`
//! sums `tan(τ/2)` over the corners and half the turn of each arc. The round
//! takes off `P ∫ f - K ∫ f²` up the wall's height.
//!
//! Where an arc meets a neighbour at a corner (a disc with a flat along its
//! side), the outline set in loses area at no such fixed rate: there each
//! line is moved in and each arc's radius cut, the corners found where they
//! meet, and the area kept read exactly at each height of a Gauss-Legendre
//! rule up the wall.

use std::collections::HashSet;
use std::f64::consts::TAU;

use brepkit_blend::BlendResult;
use brepkit_blend::fillet_builder::FilletBuilder;
use brepkit_math::frame::Frame3;
use brepkit_math::madd::Madd;
use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{EdgeCurve, EdgeId};
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;

use crate::OperationsError;
use crate::boolean::{BooleanOp, BooleanOptions, boolean_with_options};

/// A face's outward normal when it is a plane, with a point on it.
fn outward_plane(topo: &Topology, face: FaceId) -> Result<Option<(Vec3, Point3)>, OperationsError> {
    let f = topo.face(face)?;
    let FaceSurface::Plane { normal, .. } = f.surface() else {
        return Ok(None);
    };
    let normal = if f.is_reversed() { -*normal } else { *normal };
    let wire = topo.wire(f.outer_wire())?;
    let Some(first) = wire.edges().first() else {
        return Ok(None);
    };
    let p = topo.vertex(topo.edge(first.edge())?.start())?.point();
    Ok(Some((normal, p)))
}

/// The edges of a face's outer wire.
fn outer_edges(topo: &Topology, face: FaceId) -> Result<HashSet<EdgeId>, OperationsError> {
    let f = topo.face(face)?;
    Ok(topo
        .wire(f.outer_wire())?
        .edges()
        .iter()
        .map(brepkit_topology::wire::OrientedEdge::edge)
        .collect())
}

/// The prism's cap, floor and the walls' height, when `edges` are the whole
/// rim of a plane cap of a prism whose walls are shorter than `radius`.
fn short_walled_cap(
    topo: &Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
) -> Result<Option<(FaceId, Vec3, Point3, f64)>, OperationsError> {
    const ANGLE: f64 = 1e-9;
    if !topo.solid(solid)?.inner_shells().is_empty() {
        return Ok(None);
    }
    let picked: HashSet<EdgeId> = edges.iter().copied().collect();
    let faces = solid_faces(topo, solid)?;
    let mut cap = None;
    for &f in &faces {
        if topo.face(f)?.inner_wires().is_empty()
            && outer_edges(topo, f)? == picked
            && let Some((n, p)) = outward_plane(topo, f)?
        {
            cap = Some((f, n, p));
            break;
        }
    }
    let Some((cap, n, on_cap)) = cap else {
        return Ok(None);
    };
    let mut floor = None;
    for &f in faces.iter().filter(|&&f| f != cap) {
        let face = topo.face(f)?;
        match face.surface() {
            FaceSurface::Plane { normal, .. } if normal.cross(n).length() < ANGLE => {
                let Some((m, p)) = outward_plane(topo, f)? else {
                    return Ok(None);
                };
                if m.dot(n) > 0.0 || floor.is_some() || !face.inner_wires().is_empty() {
                    return Ok(None);
                }
                floor = Some(p);
            }
            FaceSurface::Plane { normal, .. } if normal.dot(n).abs() < ANGLE => {}
            FaceSurface::Cylinder(c) if c.axis().cross(n).length() < ANGLE => {}
            _ => return Ok(None),
        }
    }
    let Some(on_floor) = floor else {
        return Ok(None);
    };
    let height = n.dot(on_cap - on_floor);
    let scale = radius.max(height);
    if height <= 1e-9 * scale || radius <= height * (1.0 + 1e-9) {
        return Ok(None);
    }
    Ok(Some((cap, n, on_floor, height)))
}

/// How the cap's outline set in by `t` loses area while no edge of it
/// vanishes.
enum RimShape {
    /// It holds `A - P t + K t²`: the rim's length `P`, and `K` summing
    /// `tan(τ/2)` for each corner turning by `τ` and half the turn of each
    /// arc. So it is while every arc meets its neighbours tangent.
    Steiner(f64, f64),
    /// An arc meets a neighbour at a corner, where the two set in meet at no
    /// fixed turn: the area is read from the outline set in
    /// ([`inset_area`]).
    ArcCorner,
}

/// How the cap's outline loses area set in (see [`RimShape`]). `None`
/// unless the rim is lines and arcs about `n`, convex, and set in by
/// `reach` it keeps every edge (read here for the Steiner form, by
/// [`inset_area`] otherwise).
#[allow(clippy::too_many_lines)]
fn rim_shape(
    topo: &Topology,
    cap: FaceId,
    n: Vec3,
    reach: f64,
) -> Result<Option<RimShape>, OperationsError> {
    struct Piece {
        start: Vec3,
        end: Vec3,
        length: f64,
        turn: f64,
        radius: Option<f64>,
    }
    const ANGLE: f64 = 1e-9;
    let face = topo.face(cap)?;
    let mut pieces = Vec::new();
    for oe in topo.wire(face.outer_wire())?.edges() {
        let edge = topo.edge(oe.edge())?;
        let (sp, ep) = (
            topo.vertex(edge.start())?.point(),
            topo.vertex(edge.end())?.point(),
        );
        let curve = edge.curve();
        let (t0, t1) = curve.domain_with_endpoints(sp, ep);
        let tangent = |t: f64| curve.tangent_with_endpoints(t, sp, ep).normalize();
        let (Ok(a), Ok(b), Ok(m)) = (tangent(t0), tangent(t1), tangent(0.5 * (t0 + t1))) else {
            return Ok(None);
        };
        let (start, end, travel) = if oe.is_forward() {
            (a, b, m)
        } else {
            (-b, -a, -m)
        };
        match curve {
            EdgeCurve::Line => pieces.push(Piece {
                start,
                end,
                length: (ep - sp).length(),
                turn: 0.0,
                radius: None,
            }),
            EdgeCurve::Circle(c) => {
                let sweep = t1 - t0;
                let mid = curve.evaluate_with_endpoints(0.5 * (t0 + t1), sp, ep);
                let left = (c.center() - mid).dot(n.cross(travel)) > 0.0;
                pieces.push(Piece {
                    start,
                    end,
                    length: c.radius() * sweep,
                    turn: if left { sweep } else { -sweep },
                    radius: Some(c.radius()),
                });
            }
            EdgeCurve::Ellipse(_) | EdgeCurve::NurbsCurve(_) => return Ok(None),
        }
    }
    let count = pieces.len();
    if count == 0 {
        return Ok(None);
    }
    // The turn at the corner after each piece, into the next.
    let corners: Vec<f64> = (0..count)
        .map(|i| {
            let (a, b) = (pieces[i].end, pieces[(i + 1) % count].start);
            n.dot(a.cross(b)).atan2(a.dot(b))
        })
        .collect();
    let total = corners.iter().sum::<f64>() + pieces.iter().map(|p| p.turn).sum::<f64>();
    if (total.abs() - std::f64::consts::TAU).abs() > 1e-6 {
        return Ok(None);
    }
    let sign = total.signum();
    let (mut length, mut k) = (0.0, 0.0);
    let mut arc_corner = false;
    for (i, piece) in pieces.iter().enumerate() {
        length += piece.length;
        let turn = sign * piece.turn;
        if let Some(radius) = piece.radius {
            if turn < 0.0 || radius < reach {
                return Ok(None);
            }
            k += 0.5 * turn;
        }
        let corner = sign * corners[i];
        if !(-ANGLE..=std::f64::consts::PI - 1e-6).contains(&corner) {
            return Ok(None);
        }
        if corner > ANGLE {
            if piece.radius.is_some() || pieces[(i + 1) % count].radius.is_some() {
                arc_corner = true;
            }
            k += (0.5 * corner).tan();
        }
    }
    if arc_corner {
        return Ok(Some(RimShape::ArcCorner));
    }
    for (i, piece) in pieces.iter().enumerate() {
        if piece.radius.is_none() {
            let set_in = |c: f64| (0.5 * (sign * c).max(0.0)).tan();
            let kept = piece.length
                - reach * (set_in(corners[(i + count - 1) % count]) + set_in(corners[i]));
            if kept < 0.0 {
                return Ok(None);
            }
        }
    }
    Ok(Some(RimShape::Steiner(length, k)))
}

/// A piece of the cap's rim drawn in its plane.
#[derive(Debug, Clone, Copy)]
enum Flat {
    /// A line from `a` to `b`.
    Line { a: [f64; 2], b: [f64; 2] },
    /// An arc about `c` of radius `rho` from `a` to `b`, counterclockwise.
    Arc {
        c: [f64; 2],
        rho: f64,
        a: [f64; 2],
        b: [f64; 2],
    },
}

/// The rim of `cap` drawn in its plane and run counterclockwise (the plane
/// mirrored where it runs the other way about `n`). `None` unless it is
/// lines and arcs, or where its area does not read.
fn flat_rim(topo: &Topology, cap: FaceId, n: Vec3) -> Result<Option<Vec<Flat>>, OperationsError> {
    let face = topo.face(cap)?;
    let wire = topo.wire(face.outer_wire())?;
    let Some(first) = wire.edges().first() else {
        return Ok(None);
    };
    let origin = topo.vertex(topo.edge(first.edge())?.start())?.point();
    let frame = Frame3::from_normal(origin, n)?;
    let draw = |pieces: &mut Vec<Flat>, mirror: f64| -> Result<bool, OperationsError> {
        let flat = |p: Point3| {
            let v = p - origin;
            [v.dot(frame.x), mirror * v.dot(frame.y)]
        };
        pieces.clear();
        for oe in wire.edges() {
            let edge = topo.edge(oe.edge())?;
            let (sp, ep) = (
                topo.vertex(edge.start())?.point(),
                topo.vertex(edge.end())?.point(),
            );
            let (from, to) = if oe.is_forward() { (sp, ep) } else { (ep, sp) };
            match edge.curve() {
                EdgeCurve::Line => pieces.push(Flat::Line {
                    a: flat(from),
                    b: flat(to),
                }),
                EdgeCurve::Circle(c) => {
                    let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
                    let mid = edge
                        .curve()
                        .evaluate_with_endpoints(0.5 * (t0 + t1), sp, ep);
                    let (c, a, m, b) = (flat(c.center()), flat(from), flat(mid), flat(to));
                    // Counterclockwise from `a`, the arc reaches its middle
                    // before its end; drawn the other way, it is not.
                    let angle = |p: [f64; 2]| (p[1] - c[1]).atan2(p[0] - c[0]);
                    let sweep = |p: [f64; 2], q: [f64; 2]| (angle(q) - angle(p)).rem_euclid(TAU);
                    if sweep(a, m) > sweep(a, b) {
                        return Ok(false);
                    }
                    pieces.push(Flat::Arc {
                        c,
                        rho: (a[0] - c[0]).hypot(a[1] - c[1]),
                        a,
                        b,
                    });
                }
                EdgeCurve::Ellipse(_) | EdgeCurve::NurbsCurve(_) => return Ok(false),
            }
        }
        Ok(true)
    };
    // A convex rim's arcs all run counterclockwise when the rim does: drawn
    // with one running the other way, the plane is mirrored.
    let mut pieces = Vec::new();
    if draw(&mut pieces, 1.0)? || draw(&mut pieces, -1.0)? {
        return Ok(Some(pieces));
    }
    Ok(None)
}

/// The area the outline `pieces` (run counterclockwise, convex) holds set
/// in by `t`: each line moved in by `t`, each arc's radius cut by `t`, and
/// each corner where the two set in meet nearest it. `None` where an edge
/// vanishes or turns back, or two pieces set in do not meet.
fn inset_area(pieces: &[Flat], t: f64) -> Option<f64> {
    let cross = |p: [f64; 2], q: [f64; 2]| p[0] * q[1] - p[1] * q[0];
    let count = pieces.len();
    if count < 2 {
        return None;
    }
    // Each piece's carrier set in: a line through `p` along `d`, or a circle.
    let carriers: Vec<([f64; 2], [f64; 2], Option<f64>)> = pieces
        .iter()
        .map(|piece| match *piece {
            Flat::Line { a, b } => {
                let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
                let len = dx.hypot(dy);
                let d = [dx / len, dy / len];
                ([a[0] - d[1] * t, a[1] + d[0] * t], d, None)
            }
            Flat::Arc { c, rho, .. } => (c, [0.0, 0.0], Some(rho - t)),
        })
        .collect();
    if carriers.iter().any(|&(_, d, rho)| {
        rho.is_some_and(|rho| rho <= 0.0) || !(d[0].is_finite() && d[1].is_finite())
    }) {
        return None;
    }
    let nearest = |q: [f64; 2], options: [[f64; 2]; 2]| {
        let dist = |p: [f64; 2]| (p[0] - q[0]).hypot(p[1] - q[1]);
        if dist(options[0]) <= dist(options[1]) {
            options[0]
        } else {
            options[1]
        }
    };
    let mut corners = Vec::with_capacity(count);
    for i in 0..count {
        let q = match pieces[i] {
            Flat::Line { b, .. } | Flat::Arc { b, .. } => b,
        };
        let (one, two) = (carriers[i], carriers[(i + 1) % count]);
        let corner = match (one.2, two.2) {
            (None, None) => {
                let denom = cross(one.1, two.1);
                if denom.abs() < 1e-12 {
                    return None;
                }
                let w = [two.0[0] - one.0[0], two.0[1] - one.0[1]];
                let s = cross(w, two.1) / denom;
                [one.0[0] + one.1[0] * s, one.0[1] + one.1[1] * s]
            }
            (None, Some(rho)) | (Some(rho), None) => {
                let ((p, d), c) = if one.2.is_none() {
                    ((one.0, one.1), two.0)
                } else {
                    ((two.0, two.1), one.0)
                };
                let w = [p[0] - c[0], p[1] - c[1]];
                let along = w[0] * d[0] + w[1] * d[1];
                let off = cross(d, w);
                // Tangent where the line stands `rho` off the centre: the
                // two roots meet, and rounding may leave a hair below zero.
                let gap = rho * rho - off * off;
                if gap < -1e-9 * rho * rho {
                    return None;
                }
                let root = gap.max(0.0).sqrt();
                let at = |s: f64| [p[0] + d[0] * s, p[1] + d[1] * s];
                nearest(q, [at(-along - root), at(-along + root)])
            }
            (Some(r0), Some(r1)) => {
                let (c0, c1) = (one.0, two.0);
                let (dx, dy) = (c1[0] - c0[0], c1[1] - c0[1]);
                let dist = dx.hypot(dy);
                if dist <= 1e-9 * r0 {
                    // Two pieces of one circle: the corner moves in along
                    // its radius.
                    let (qx, qy) = (q[0] - c0[0], q[1] - c0[1]);
                    let out = qx.hypot(qy);
                    if (r0 - r1).abs() > 1e-9 * r0 || out <= 0.0 {
                        return None;
                    }
                    corners.push([c0[0] + qx * r0 / out, c0[1] + qy * r0 / out]);
                    continue;
                }
                let along = (r0 * r0 - r1 * r1 + dist * dist) / (2.0 * dist);
                let gap = r0 * r0 - along * along;
                if gap < -1e-9 * r0 * r0 {
                    return None;
                }
                let h = gap.max(0.0).sqrt();
                let base = [c0[0] + dx * along / dist, c0[1] + dy * along / dist];
                let (ox, oy) = (-dy * h / dist, dx * h / dist);
                nearest(
                    q,
                    [[base[0] + ox, base[1] + oy], [base[0] - ox, base[1] - oy]],
                )
            }
        };
        corners.push(corner);
    }
    let mut area = 0.0;
    for (i, piece) in pieces.iter().enumerate() {
        let (from, to) = (corners[(i + count - 1) % count], corners[i]);
        match *piece {
            Flat::Line { a, b } => {
                if (to[0] - from[0]) * (b[0] - a[0]) + (to[1] - from[1]) * (b[1] - a[1]) <= 0.0 {
                    return None;
                }
                area += 0.5 * cross(from, to);
            }
            Flat::Arc { c, rho, a, b } => {
                let angle = |p: [f64; 2]| (p[1] - c[1]).atan2(p[0] - c[0]);
                let sweep = |p: [f64; 2], q: [f64; 2]| (angle(q) - angle(p)).rem_euclid(TAU);
                let (whole, kept) = (sweep(a, b), sweep(from, to));
                if kept <= 0.0 || kept > whole + 1e-9 {
                    return None;
                }
                let rho = rho - t;
                let (t0, t1) = (angle(from), angle(from) + kept);
                area += 0.5
                    * rho.madd(
                        rho * kept,
                        rho * (c[0] * (t1.sin() - t0.sin()) - c[1] * (t1.cos() - t0.cos())),
                    );
            }
        }
    }
    Some(area)
}

/// The volume a round of `radius` takes off the outline `pieces` up a wall
/// `height` tall, its ball reaching `reach` in at the cap: at a height `z`
/// above the floor the ball reaches `f(z) = reach - sqrt(r² - u²)` in, `u`
/// running from `r - h` at the floor to `r` at the cap, and the outline set
/// in by `f` keeps `inset_area(f)`. Read as `u = r cos φ`, which keeps the
/// integrand smooth at the cap, by Gauss-Legendre in panels. `None` where
/// the outline set in by `reach` loses an edge.
fn inset_removal(pieces: &[Flat], radius: f64, height: f64, reach: f64) -> Option<f64> {
    const PANELS: u32 = 16;
    let whole = inset_area(pieces, 0.0)?;
    if whole <= 0.0 {
        return None;
    }
    inset_area(pieces, reach)?;
    let top = ((radius - height) / radius).clamp(-1.0, 1.0).acos();
    let points = brepkit_math::quadrature::gauss_legendre_points(20);
    let mut total = 0.0;
    for panel in 0..PANELS {
        let lo = top * f64::from(panel) / f64::from(PANELS);
        let half = 0.5 * top / f64::from(PANELS);
        for point in points {
            let phi = point.x.madd(half, lo + half);
            let rise = radius * phi.sin();
            let kept = inset_area(pieces, (reach - rise).max(0.0))?;
            total += point.w * half * (whole - kept) * rise;
        }
    }
    Some(total)
}

/// `∫ f` and `∫ f²` up a wall `height` tall, where a ball of `radius`
/// rolling over the floor's rim reaches `f(z)` in from the wall at a height
/// `z` above the floor.
fn round_section(radius: f64, height: f64) -> (f64, f64) {
    let (r, h) = (radius, height);
    let s = (r * r - (r - h) * (r - h)).sqrt();
    // The circle's half-chord `sqrt(r² - u²)` integrated, `u` from its centre.
    let g = |u: f64| {
        0.5 * (u * (r * r - u * u).max(0.0).sqrt() + r * r * (u / r).clamp(-1.0, 1.0).asin())
    };
    let chord = g(r) - g(r - h);
    let cube = |u: f64| r * r * u - u * u * u / 3.0;
    (
        s * h - chord,
        s * s * h - 2.0 * s * chord + (cube(r) - cube(r - h)),
    )
}

/// Whether every edge of `solid`'s faces, over all its shells, is run once
/// each way by their wires, each wire read about its face's outward side (a
/// reversed face's wires run about its surface's normal).
fn edges_paired(topo: &Topology, solid: SolidId) -> Result<bool, OperationsError> {
    let mut uses: std::collections::HashMap<EdgeId, (u32, u32)> = std::collections::HashMap::new();
    for f in solid_faces(topo, solid)? {
        let face = topo.face(f)?;
        let reversed = face.is_reversed();
        for wire in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            for oe in topo.wire(wire)?.edges() {
                let entry = uses.entry(oe.edge()).or_default();
                if oe.is_forward() == reversed {
                    entry.1 += 1;
                } else {
                    entry.0 += 1;
                }
            }
        }
    }
    Ok(!uses.is_empty() && uses.values().all(|&u| u == (1, 1)))
}

/// `solid`'s volume integrated exactly over its faces about `about`, with
/// the sum of the faces' parts' sizes; `None` when a face does not read.
fn exact_volume_about(
    topo: &Topology,
    solid: SolidId,
    about: Point3,
) -> Result<Option<(f64, f64)>, OperationsError> {
    let (mut volume, mut size) = (0.0, 0.0);
    for f in solid_faces(topo, solid)? {
        let Some(part) = brepkit_check::properties::exact_face_volume(topo, f, about)? else {
            return Ok(None);
        };
        volume += part;
        size += part.abs();
    }
    Ok(Some((volume, size)))
}

/// `solid`'s volume read exactly about each of `anchors`, and the size of
/// the parts summed; `None` when a face does not read or the readings
/// differ, as they do when a face is turned the wrong way.
fn exact_volume(
    topo: &Topology,
    solid: SolidId,
    anchors: [Point3; 2],
) -> Result<Option<(f64, f64)>, OperationsError> {
    let (Some((v0, s0)), Some((v1, s1))) = (
        exact_volume_about(topo, solid, anchors[0])?,
        exact_volume_about(topo, solid, anchors[1])?,
    ) else {
        return Ok(None);
    };
    let size = s0.max(s1);
    Ok(((v0 - v1).abs() <= 1e-9 * size).then_some((v0, size)))
}

/// Round the whole rim of a prism's plane cap when its walls are shorter
/// than `radius`: the ball touches the cap and rolls over the floor's rim,
/// and the walls go. `None` when `edges` are not such a rim, or the round
/// cannot be proved: a step of it fails, or the result does not pair its
/// edges, read the same about two points, and take off the round's volume.
///
/// # Errors
/// Returns an error if a step of the construction before the cut fails.
pub fn fillet_over_short_walls(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
) -> Result<Option<BlendResult>, OperationsError> {
    let Some((cap, n, on_floor, height)) = short_walled_cap(topo, solid, edges, radius)? else {
        return Ok(None);
    };
    let reach = (radius * radius - (radius - height).powi(2)).sqrt();
    let set_out = radius - reach;
    let removal = match rim_shape(topo, cap, n, reach)? {
        Some(RimShape::Steiner(length, k)) => {
            let (first, second) = round_section(radius, height);
            length * first - k * second
        }
        Some(RimShape::ArcCorner) => {
            let Some(pieces) = flat_rim(topo, cap, n)? else {
                return Ok(None);
            };
            let Some(removal) = inset_removal(&pieces, radius, height, reach) else {
                return Ok(None);
            };
            removal
        }
        None => return Ok(None),
    };
    let bbox = crate::measure::solid_bounding_box(topo, solid)?;
    let diagonal = bbox.max - bbox.min;
    let anchors = [
        bbox.min,
        bbox.max + Vec3::new(3.0, 5.0, 7.0) * diagonal.length().max(1.0),
    ];
    let Some((before, before_size)) = exact_volume(topo, solid, anchors)? else {
        return Ok(None);
    };
    // The prism made taller than the radius below the cap, its walls and
    // ends set out by `set_out`, then lowered back to the cap.
    let tall = crate::extrude::extrude(topo, cap, -n, height + radius)?;
    let outer = crate::offset_v2::offset_solid_v2(topo, tall, set_out)?;
    let lift = -n * set_out;
    crate::transform::transform_solid(
        topo,
        outer,
        &Mat4::translation(lift.x(), lift.y(), lift.z()),
    )?;
    let on_cap = on_floor + n * height;
    let mut top = None;
    for f in solid_faces(topo, outer)? {
        if let Some((m, p)) = outward_plane(topo, f)?
            && m.dot(n) > 1.0 - 1e-9
            && n.dot(p - on_cap).abs() < 1e-7 * radius.max(1.0)
        {
            top = Some(f);
        }
    }
    let Some(top) = top else {
        return Err(OperationsError::InvalidInput {
            reason: "the set-out prism has no cap at the cap's plane".into(),
        });
    };
    let rim: Vec<EdgeId> = outer_edges(topo, top)?.into_iter().collect();
    let mut builder = FilletBuilder::new(topo, outer);
    builder.add_edges(&rim, radius);
    let rounded = builder.build()?;
    if !rounded.failed.is_empty() {
        return Err(OperationsError::InvalidInput {
            reason: format!(
                "the set-out prism's rim was rounded on {} of {} edges",
                rounded.succeeded.len(),
                rim.len()
            ),
        });
    }
    // Everything beyond the floor goes: a box past the floor's plane, wider
    // than the part.
    let span = diagonal.length() + 2.0 * radius;
    let frame = Frame3::from_normal(on_floor, -n)?;
    let corner = on_floor - frame.x * span - frame.y * span;
    let block = crate::primitives::make_box(topo, 2.0 * span, 2.0 * span, 2.0 * span)?;
    let place = Mat4([
        [frame.x.x(), frame.y.x(), frame.z.x(), corner.x()],
        [frame.x.y(), frame.y.y(), frame.z.y(), corner.y()],
        [frame.x.z(), frame.y.z(), frame.z.z(), corner.z()],
        [0.0, 0.0, 0.0, 1.0],
    ]);
    crate::transform::transform_solid(topo, block, &place)?;
    let opts = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    let result = match boolean_with_options(topo, BooleanOp::Cut, rounded.solid, block, opts) {
        Ok(result) => result,
        Err(e) => {
            log::debug!("fillet over short walls: the cut back to the floor failed: {e}");
            return Ok(None);
        }
    };
    if !crate::validate::validate_solid(topo, result)?.is_valid() || !edges_paired(topo, result)? {
        log::debug!("fillet over short walls: the cut is not a closed solid");
        return Ok(None);
    }
    let Some((after, after_size)) = exact_volume(topo, result, anchors)? else {
        log::debug!("fillet over short walls: the cut's volume does not read the same exactly");
        return Ok(None);
    };
    let tol = 1e-6 * removal;
    if 1e-12 * (before_size + after_size) > tol || ((before - after) - removal).abs() > tol {
        log::debug!(
            "fillet over short walls: took off {}, the round takes {removal}",
            before - after
        );
        return Ok(None);
    }
    let mut succeeded = edges.to_vec();
    succeeded.sort_unstable_by_key(|edge| edge.index());
    succeeded.dedup_by_key(|edge| edge.index());
    Ok(Some(BlendResult {
        solid: result,
        succeeded,
        failed: Vec::new(),
        is_partial: false,
    }))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use brepkit_math::mat::Mat4;
    use brepkit_math::vec::{Point3, Vec3};
    use brepkit_topology::Topology;
    use brepkit_topology::edge::EdgeId;
    use brepkit_topology::explorer::{solid_edges, solid_faces};
    use brepkit_topology::face::FaceSurface;
    use brepkit_topology::solid::SolidId;

    use super::fillet_over_short_walls;
    use crate::primitives::{make_box, make_cylinder};

    const POSES: [&str; 3] = ["upright", "turned", "mirrored"];

    fn turn() -> Mat4 {
        Mat4::translation(1.0, -2.0, 0.5) * Mat4::rotation_x(0.6) * Mat4::rotation_z(0.4)
    }

    fn posed(topo: &mut Topology, s: SolidId, pose: &str) -> (SolidId, Vec3) {
        let up = Vec3::new(0.0, 0.0, 1.0);
        match pose {
            "turned" => {
                crate::transform::transform_solid(topo, s, &turn()).unwrap();
                let o = Point3::new(0.0, 0.0, 0.0);
                (s, turn().mul_point(o + up) - turn().mul_point(o))
            }
            "mirrored" => {
                let n = Vec3::new(1.0, 0.3, 0.2).normalize().unwrap();
                let s = crate::mirror::mirror(topo, s, Point3::new(0.3, 0.0, 0.0), n).unwrap();
                (s, up - n * (2.0 * up.dot(n)))
            }
            _ => (s, up),
        }
    }

    /// The edges of the outer wire of the plane face facing `up` farthest
    /// along it.
    fn rim_facing(topo: &Topology, solid: SolidId, up: Vec3) -> Vec<EdgeId> {
        let mut best: Option<(f64, brepkit_topology::face::FaceId)> = None;
        for f in solid_faces(topo, solid).unwrap() {
            let face = topo.face(f).unwrap();
            if let FaceSurface::Plane { normal, d } = face.surface() {
                let out = if face.is_reversed() {
                    -*normal
                } else {
                    *normal
                };
                let height = *d * normal.dot(up);
                if out.dot(up) > 0.999 && best.is_none_or(|(h, _)| height > h) {
                    best = Some((height, f));
                }
            }
        }
        let face = topo.face(best.unwrap().1).unwrap();
        topo.wire(face.outer_wire())
            .unwrap()
            .edges()
            .iter()
            .map(brepkit_topology::wire::OrientedEdge::edge)
            .collect()
    }

    /// A 120 x 80 plate `h` thick, its upright edges rounded at 10.
    fn rounded_rectangle(topo: &mut Topology, h: f64) -> SolidId {
        let plate = make_box(topo, 120.0, 80.0, h).unwrap();
        let upright: Vec<EdgeId> = solid_edges(topo, plate)
            .unwrap()
            .into_iter()
            .filter(|&e| {
                let edge = topo.edge(e).unwrap();
                let (a, b) = (
                    topo.vertex(edge.start()).unwrap().point(),
                    topo.vertex(edge.end()).unwrap().point(),
                );
                (a.z() - b.z()).abs() > 1.0
            })
            .collect();
        crate::blend_ops::fillet_v2(topo, plate, &upright, 10.0)
            .unwrap()
            .solid
    }

    /// The ball's reach in from the wall at each of `n` heights up a wall
    /// `h` tall, and the height's step.
    fn reaches(r: f64, h: f64, n: u32) -> (Vec<f64>, f64) {
        let s = (r * r - (r - h).powi(2)).sqrt();
        let dz = h / f64::from(n);
        let f = (0..n)
            .map(|i| {
                let z = (f64::from(i) + 0.5) * dz;
                (s - (r * r - (z - (h - r)).powi(2)).sqrt()).max(0.0)
            })
            .collect();
        (f, dz)
    }

    /// The volume a round of `r` over walls `h` tall takes off, summed over
    /// the heights: a strip as wide as the ball's reach along the straight
    /// runs (out to the corners), the strip turned by `turn` about each arc's
    /// centre `rho` away, less the square at each square corner that both
    /// runs' strips take.
    fn removal(r: f64, h: f64, straight: f64, arcs: &[(f64, f64)], corners: u32) -> f64 {
        let (f, dz) = reaches(r, h, 200_000);
        let mut total = 0.0;
        for &reach in &f {
            total += straight * reach * dz;
            for &(rho, turn) in arcs {
                total += turn * (rho * reach - 0.5 * reach * reach) * dz;
            }
            total -= f64::from(corners) * reach * reach * dz;
        }
        total
    }

    /// A part's name, how it is made, the round's radius, and the volume the
    /// round takes off.
    type Part = (&'static str, fn(&mut Topology) -> SolidId, f64, f64);

    fn parts() -> Vec<Part> {
        use std::f64::consts::{PI, TAU};
        vec![
            (
                "disc h25 r27.5",
                |t| make_cylinder(t, 60.0, 25.0).unwrap(),
                27.5,
                removal(27.5, 25.0, 0.0, &[(60.0, TAU)], 0),
            ),
            (
                "plate h6 r8",
                |t| make_box(t, 120.0, 80.0, 6.0).unwrap(),
                8.0,
                // The four runs out to the corners, less, at each corner, the
                // square both runs' strips take.
                removal(8.0, 6.0, 400.0, &[], 4),
            ),
            (
                "disc h0.5 r60",
                |t| make_cylinder(t, 60.0, 0.5).unwrap(),
                60.0,
                removal(60.0, 0.5, 0.0, &[(60.0, TAU)], 0),
            ),
            (
                "rounded rect h6 r8",
                |t| rounded_rectangle(t, 6.0),
                8.0,
                removal(8.0, 6.0, 320.0, &[(10.0, 0.5 * PI); 4], 0),
            ),
        ]
    }

    /// Each call on each part in each pose either returns a valid solid that
    /// takes off the round's volume, read off its faces and off a closed
    /// mesh, or declines, and no cut falls back to a mesh. The plate comes
    /// back in every pose. (The blend engine rounds the disc 25 thick, and
    /// the disc 0.5 thick and the rounded plate, itself; this path is called
    /// on them directly.)
    #[test]
    fn a_round_over_short_walls_is_proved_or_declined() {
        for (name, make, r, want) in parts() {
            for pose in POSES {
                let what = format!("{name}, {pose}");
                let mut topo = Topology::new();
                let part = make(&mut topo);
                let (part, up) = posed(&mut topo, part, pose);
                let before = crate::measure::solid_volume(&topo, part, 1e-3).unwrap();
                let rim = rim_facing(&topo, part, up);
                let fallbacks = crate::boolean::mesh_fallback_count();
                let got = fillet_over_short_walls(&mut topo, part, &rim, r).unwrap();
                assert_eq!(
                    crate::boolean::mesh_fallback_count(),
                    fallbacks,
                    "{what}: a mesh fallback"
                );
                let Some(got) = got else {
                    assert!(!name.starts_with("plate"), "{what}: declined");
                    continue;
                };
                let report = crate::validate::validate_solid(&topo, got.solid).unwrap();
                assert!(report.is_valid(), "{what}: {:?}", report.issues);
                let after = crate::measure::solid_volume(&topo, got.solid, 1e-3).unwrap();
                assert!(
                    ((before - after) - want).abs() < 1e-4 * want,
                    "{what}: took off {}, the round takes {want}",
                    before - after
                );
                let mesh = crate::tessellate::tessellate_solid(&topo, got.solid, 0.02).unwrap();
                assert!(crate::tessellate::is_watertight(&mesh), "{what}: open mesh");
                let o = Point3::new(0.0, 0.0, 0.0);
                let meshed: f64 = mesh
                    .indices
                    .chunks(3)
                    .map(|t| {
                        let p = |i: u32| mesh.positions[i as usize] - o;
                        p(t[0]).dot(p(t[1]).cross(p(t[2]))) / 6.0
                    })
                    .sum();
                assert!(
                    ((before - meshed) - want).abs() < 2e-2 * want,
                    "{what}: the mesh takes off {}, the round takes {want}",
                    before - meshed
                );
            }
        }
    }

    /// The plate's rim picked with one edge twice: each edge is rounded once,
    /// and the result names each once, in order, as the blend engine's does.
    #[test]
    fn a_rim_picked_with_an_edge_twice_names_each_edge_once() {
        let mut topo = Topology::new();
        let plate = make_box(&mut topo, 120.0, 80.0, 6.0).unwrap();
        let mut rim = rim_facing(&topo, plate, Vec3::new(0.0, 0.0, 1.0));
        assert_eq!(rim.len(), 4);
        rim.push(rim[1]);
        let got = fillet_over_short_walls(&mut topo, plate, &rim, 8.0)
            .unwrap()
            .unwrap();
        let mut want = rim[..4].to_vec();
        want.sort_unstable_by_key(|edge| edge.index());
        assert_eq!(got.succeeded, want);
    }

    /// The disc 0.5 thick rounded at 60, turned: the cut back to the floor
    /// gives a solid of a plane and a torus that validates and holds no
    /// volume. The round declines it.
    #[test]
    fn a_cut_back_to_nothing_is_declined() {
        let mut topo = Topology::new();
        let disc = make_cylinder(&mut topo, 60.0, 0.5).unwrap();
        let (disc, up) = posed(&mut topo, disc, "turned");
        let rim = rim_facing(&topo, disc, up);
        let got = fillet_over_short_walls(&mut topo, disc, &rim, 60.0).unwrap();
        assert!(
            got.is_none(),
            "accepted: faces {:?}, volume {:?}",
            got.as_ref()
                .map(|g| solid_faces(&topo, g.solid).unwrap().len()),
            got.as_ref()
                .map(|g| crate::measure::solid_volume(&topo, g.solid, 1e-3).unwrap())
        );
    }
}
