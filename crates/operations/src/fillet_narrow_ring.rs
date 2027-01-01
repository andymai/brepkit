//! A round of a circular rim whose cap is a ring narrower than the round.
//!
//! A flat ring lies round the mouth of a socket (or a flat end round a bore,
//! picked on its outer rim), and the round's contact would land past the
//! ring's other circle. The ball then rolls on that circle, which is an edge,
//! and on the wall under the rim: the ring goes whole, the round takes its
//! other circle, and the wall is cut back to its contact.
//!
//! Everything turns about the rim's axis, so the ball's centre is found in
//! one half-plane through it. The wall may be any surface that turns about
//! that axis, a B-spline's too. The round stands as one torus patch for each
//! edge of the ring's other circle, in place of the ring.

use std::f64::consts::{PI, TAU};

use brepkit_math::curves::Circle3D;
use brepkit_math::madd::Madd;
use brepkit_math::nurbs::knot_ops::curve_split;
use brepkit_math::nurbs::projection::project_point_to_curve;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::surfaces::ToroidalSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{edge_to_face_map, solid_faces};
use brepkit_topology::face::{Face, FaceId, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::vertex::{Vertex, VertexId};
use brepkit_topology::wire::{OrientedEdge, Wire, WireId};

use crate::OperationsError;

/// How far the wall may stand off turning about the rim's axis.
const ON_AXIS: f64 = 1e-6;

/// How far a file's edges and vertices may stand off the ring's other circle.
const FILE_SLACK: f64 = 1e-4;

/// The most triangles a part's faces near the round are read by, which a
/// B-spline face takes half a second for.
const MOST_TRIANGLES: usize = 20_000;

/// The half-planes through the rim's axis: a point is its distance from the
/// axis and its depth under the ring.
struct Frame {
    centre: Point3,
    into: Vec3,
    x: Vec3,
    y: Vec3,
}

impl Frame {
    fn out(&self, angle: f64) -> Vec3 {
        self.x * angle.cos() + self.y * angle.sin()
    }

    fn at(&self, angle: f64, (rho, depth): (f64, f64)) -> Point3 {
        self.centre + self.out(angle) * rho + self.into * depth
    }

    fn read(&self, p: Point3) -> (f64, f64) {
        let off = p - self.centre;
        let depth = off.dot(self.into);
        ((off - self.into * depth).length(), depth)
    }

    fn angle(&self, p: Point3) -> f64 {
        let off = p - self.centre;
        off.dot(self.y).atan2(off.dot(self.x)).rem_euclid(TAU)
    }
}

/// The ring, its rim's wall, and the circle the ball rolls on.
struct Ring {
    frame: Frame,
    cap: FaceId,
    wall: FaceId,
    /// The ring's other loop.
    far: Vec<OrientedEdge>,
    rim: f64,
    held: f64,
}

/// `edges` run as a face standing forward on the same side runs them, where
/// `reversed` tells whether theirs stands reversed.
fn along_forward(edges: &[OrientedEdge], reversed: bool) -> Vec<OrientedEdge> {
    if reversed {
        turned(edges)
    } else {
        edges.to_vec()
    }
}

/// `edges` run the other way.
fn turned(edges: &[OrientedEdge]) -> Vec<OrientedEdge> {
    edges
        .iter()
        .rev()
        .map(|oe| OrientedEdge::new(oe.edge(), !oe.is_forward()))
        .collect()
}

/// Points along an edge, its ends and those between `pieces` even steps.
fn along(topo: &Topology, edge: EdgeId, pieces: u32) -> Result<Vec<Point3>, OperationsError> {
    let edge = topo.edge(edge)?;
    let a = topo.vertex(edge.start())?.point();
    let b = topo.vertex(edge.end())?.point();
    let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
    Ok((0..=pieces)
        .map(|k| {
            let t = (t1 - t0).madd(f64::from(k) / f64::from(pieces), t0);
            edge.curve().evaluate_with_endpoints(t, a, b)
        })
        .collect())
}

/// `edge_id` as a whole circular rim of a flat ring, or `None`.
fn ring(topo: &Topology, solid: SolidId, edge_id: EdgeId) -> Result<Option<Ring>, OperationsError> {
    let edge = topo.edge(edge_id)?;
    let EdgeCurve::Circle(circle) = edge.curve() else {
        return Ok(None);
    };
    if edge.start() != edge.end() {
        return Ok(None);
    }
    let uses = edge_to_face_map(topo, solid)?;
    let Some(&[f1, f2]) = uses.get(&edge_id.index()).map(|f| &f[..]) else {
        return Ok(None);
    };
    let flat = |f: FaceId| topo.face(f).is_ok_and(|face| face.surface().is_planar());
    let (cap, wall) = match (flat(f1), flat(f2)) {
        (true, false) => (f1, f2),
        (false, true) => (f2, f1),
        _ => return Ok(None),
    };
    let face = topo.face(cap)?;
    let Some(up) = face.effective_plane_normal() else {
        return Ok(None);
    };
    let [hole] = face.inner_wires() else {
        return Ok(None);
    };
    if 1.0 - circle.normal().dot(up).abs() > 1e-9 {
        return Ok(None);
    }
    let alone = |wire: WireId| -> Result<bool, OperationsError> {
        let edges = topo.wire(wire)?.edges();
        Ok(edges.len() == 1 && edges[0].edge() == edge_id)
    };
    let far = if alone(*hole)? {
        face.outer_wire()
    } else if alone(face.outer_wire())? {
        *hole
    } else {
        return Ok(None);
    };
    // As a face standing forward takes them.
    let far = along_forward(topo.wire(far)?.edges(), face.is_reversed());
    let into = -up;
    let start = topo.vertex(edge.start())?.point();
    let off = start - circle.center();
    let x = (off - into * off.dot(into)).normalize()?;
    let frame = Frame {
        centre: circle.center(),
        into,
        x,
        y: into.cross(x),
    };
    // The far loop is one circle about the rim's axis, read from an edge that
    // is written as one.
    let mut held = None;
    for oe in &far {
        if let EdgeCurve::Circle(c) = topo.edge(oe.edge())?.curve()
            && held.is_none_or(|h| c.radius() > h)
        {
            held = Some(c.radius());
        }
    }
    let Some(held) = held else {
        return Ok(None);
    };
    for oe in &far {
        for p in along(topo, oe.edge(), 8)? {
            let (rho, depth) = frame.read(p);
            if (rho - held).abs() > FILE_SLACK || depth.abs() > FILE_SLACK {
                return Ok(None);
            }
        }
    }
    Ok(Some(Ring {
        rim: circle.radius(),
        frame,
        cap,
        wall,
        far,
        held,
    }))
}

/// The ball held on the ring's far circle and resting on the wall: its centre
/// and its contact on the wall.
struct Ball {
    centre: (f64, f64),
    contact: (f64, f64),
}

/// The ball of `radius` on the far circle that touches the wall, or `None`
/// where a ball resting on the ring itself does, or where the wall does not
/// turn about the axis.
fn ball(topo: &Topology, ring: &Ring, radius: f64) -> Result<Option<Ball>, OperationsError> {
    const HALVINGS: u32 = 80;
    let wall = topo.face(ring.wall)?.surface();
    let side = (ring.held - ring.rim).signum();
    let foot = |angle: f64, centre: (f64, f64)| {
        let c = ring.frame.at(angle, centre);
        let (u, mut v) = wall.project_point(c)?;
        // A cone reads a point off it at the point's own height, not at the
        // nearest point.
        if let FaceSurface::Cone(cone) = wall {
            let from = c - cone.apex();
            let up = from.dot(cone.axis());
            let (sin, cos) = cone.half_angle().sin_cos();
            v = up.madd(sin, (from - cone.axis() * up).length() * cos);
        }
        let foot = wall.evaluate(u, v)?;
        Some(((foot - c).length(), ring.frame.read(foot)))
    };
    // From the ball on the ring at its far circle, swung out over that circle
    // away from the wall.
    let centre = |swing: f64| {
        (
            (side * radius).madd(swing.sin(), ring.held),
            radius * swing.cos(),
        )
    };
    let off = |swing: f64| foot(0.0, centre(swing)).map(|(d, _)| d - radius);
    let (mut low, mut high) = (0.0, 0.5 * PI);
    let (Some(near), Some(clear)) = (off(low), off(high)) else {
        return Ok(None);
    };
    if near >= 0.0 || clear <= 0.0 {
        return Ok(None);
    }
    for _ in 0..HALVINGS {
        let middle = 0.5 * (low + high);
        match off(middle) {
            Some(d) if d < 0.0 => low = middle,
            Some(_) => high = middle,
            None => return Ok(None),
        }
    }
    let centre = centre(0.5 * (low + high));
    let Some((_, contact)) = foot(0.0, centre) else {
        return Ok(None);
    };
    // Clear of the axis, the ball turning round it without meeting itself.
    if centre.0 <= 1.001 * radius || contact.0 <= 1e-3 * radius || contact.1 <= 0.0 {
        return Ok(None);
    }
    for k in 1..16 {
        let angle = TAU * f64::from(k) / 16.0;
        let Some((d, at)) = foot(angle, centre) else {
            return Ok(None);
        };
        if (d - radius).abs() > ON_AXIS || (at.0 - contact.0).hypot(at.1 - contact.1) > ON_AXIS {
            return Ok(None);
        }
        let on = ring.frame.at(angle, contact);
        if crate::distance::point_to_face(topo, on, ring.wall)?.distance > ON_AXIS {
            return Ok(None);
        }
    }
    Ok(Some(Ball { centre, contact }))
}

/// Whether what the round takes off is the part's own material all round: a
/// bore or a cavity in its way, or a face beside the ring that runs in under
/// it, is outside it.
fn is_all_material(
    topo: &Topology,
    solid: SolidId,
    rim: EdgeId,
    ring: &Ring,
    ball: &Ball,
    radius: f64,
) -> Result<bool, OperationsError> {
    const ROUND: u32 = 48;
    // The wall is cut back to the contact, so its holes lie past it, and the
    // seam from the rim reaches it.
    let corner = topo.edge(rim)?.start();
    for edge in brepkit_topology::explorer::face_edges(topo, ring.wall)? {
        if edge == rim {
            continue;
        }
        let (start, end) = (topo.edge(edge)?.start(), topo.edge(edge)?.end());
        let depths = along(topo, edge, 64)?.into_iter();
        let depths = depths.map(|p| ring.frame.read(p).1);
        let reached = if start == corner || end == corner {
            depths.fold(f64::NEG_INFINITY, f64::max)
        } else {
            depths.fold(f64::INFINITY, f64::min)
        };
        if reached <= ball.contact.1 {
            return Ok(false);
        }
    }
    let from = |p: (f64, f64)| (p.1 - ball.centre.1).atan2(p.0 - ball.centre.0);
    let (a, b) = (from((ring.held, 0.0)), from(ball.contact));
    let turn = (b - a + PI).rem_euclid(TAU) - PI;
    let arc = |t: f64| {
        let angle = turn.madd(t, a);
        (
            radius.madd(angle.cos(), ball.centre.0),
            radius.madd(angle.sin(), ball.centre.1),
        )
    };
    let corner = (ring.rim, 0.0);
    let mut section = Vec::new();
    for t in [0.02, 0.1, 0.25, 0.5, 0.75, 0.95] {
        let on = arc(t);
        // Just off the arc, and half way up to the ring over it: towards the
        // corner a bowed wall can stand in between.
        section.push((
            (corner.0 - on.0).madd(0.05, on.0),
            (corner.1 - on.1).madd(0.05, on.1),
        ));
        if (on.0 - corner.0) * (ring.held - on.0) > 0.0 {
            section.push((on.0, 0.5 * on.1));
        }
    }
    let inside = crate::classify::PointClassification::Inside;
    for k in 0..ROUND {
        let angle = TAU * (f64::from(k) + 0.37) / f64::from(ROUND);
        for &q in &section {
            let p = ring.frame.at(angle, q);
            if crate::classify::classify_point(topo, solid, p, 0.01, 1e-9)? != inside {
                return Ok(false);
            }
        }
    }
    // Between the angles, by every other face.
    let (cx, cy) = (ball.contact.0 - corner.0, ball.contact.1 - corner.1);
    let across = |x: f64, y: f64| cx.madd(y - corner.1, -(cy * (x - corner.0))) / cx.hypot(cy);
    let side = across(ring.held, 0.0).signum();
    // How far the wall bows out past the chord from the corner to the
    // contact: the round takes off what lies between the two as well.
    let bow = match topo.face(ring.wall)?.surface() {
        FaceSurface::Cylinder(_) | FaceSurface::Cone(_) => 0.0,
        FaceSurface::Plane { .. }
        | FaceSurface::Nurbs(_)
        | FaceSurface::Sphere(_)
        | FaceSurface::Torus(_) => {
            let deflection = 1e-2 * radius;
            let mesh = crate::tessellate::tessellate(topo, ring.wall, deflection)?;
            let mut bow = 0.0_f64;
            for t in mesh.indices.chunks_exact(3) {
                let [a, b, c] = [0, 1, 2].map(|k| ring.frame.read(mesh.positions[t[k] as usize]));
                for (p, q) in [(a, b), (b, c), (c, a)] {
                    // The part of the side between the ring and the contact.
                    let (p, q) = if p.1 <= q.1 { (p, q) } else { (q, p) };
                    if q.1 < 0.0 || p.1 > ball.contact.1 {
                        continue;
                    }
                    for depth in [p.1.max(0.0), q.1.min(ball.contact.1)] {
                        let t = if q.1 > p.1 {
                            (depth - p.1) / (q.1 - p.1)
                        } else {
                            0.0
                        };
                        bow = bow.max(-side * across((q.0 - p.0).madd(t, p.0), depth));
                    }
                }
            }
            bow + 2.0 * deflection
        }
    };
    // How far a point must move at least to come in between the ring, the arc
    // and the wall.
    let off = |p: Point3| {
        let (rho, depth) = ring.frame.read(p);
        [
            radius - (rho - ball.centre.0).hypot(depth - ball.centre.1),
            -depth,
            depth - ball.contact.1,
            (-side).madd(across(rho, depth), -bow),
            (ring.held - rho) * (ring.rim - ring.held).signum(),
        ]
        .into_iter()
        .fold(f64::NEG_INFINITY, f64::max)
    };
    // Whether a mesh stays `margin` clear, read down to triangles of `least`;
    // one that size still in doubt is clear if `lenient`.
    let clear = |mesh: &crate::tessellate::TriangleMesh, margin: f64, least: f64, lenient: bool| {
        let mut left: Vec<[Point3; 3]> = mesh
            .indices
            .chunks_exact(3)
            .map(|t| [0, 1, 2].map(|k| mesh.positions[t[k] as usize]))
            .collect();
        if left.iter().flatten().any(|&p| off(p) <= margin) {
            return false;
        }
        while let Some([a, b, c]) = left.pop() {
            let middle = a + ((b - a) + (c - a)) * (1.0 / 3.0);
            let reach = [a, b, c].map(|p| (p - middle).length());
            let reach = reach.into_iter().fold(0.0, f64::max);
            let off = off(middle) - margin;
            if off <= 0.0 {
                return false;
            }
            if off > reach {
                continue;
            }
            if reach < least {
                if lenient {
                    continue;
                }
                return false;
            }
            let long = [(a, b), (b, c), (c, a)].map(|(p, q)| (q - p).length());
            let (a, b, c) = if long[0] >= long[1] && long[0] >= long[2] {
                (a, b, c)
            } else if long[1] >= long[2] {
                (b, c, a)
            } else {
                (c, a, b)
            };
            let half = a + (b - a) * 0.5;
            left.extend([[a, half, c], [half, b, c]]);
        }
        true
    };
    // A B-spline face is clear where the hull of each of its patches is.
    let hull_clear = |surface: &NurbsSurface| {
        surface.weights().iter().flatten().all(|&w| w > 0.0)
            && surface.bezier_patches().is_ok_and(|patches| {
                patches.iter().all(|patch| {
                    let hull = patch.aabb();
                    let middle = hull.min + (hull.max - hull.min) * 0.5;
                    off(middle) > (hull.max - middle).length()
                })
            })
    };
    // A face far off is clear by a coarse mesh, which keeps within its
    // deflection of it. One near the round is read finely: too large for
    // that, it is taken to be in the way.
    let mut spent = 0;
    'faces: for face in solid_faces(topo, solid)? {
        if face == ring.cap || face == ring.wall {
            continue;
        }
        // A B-spline's mesh is sampled, and a coarse one can miss a bump.
        // A mesh ten times finer has ten times the triangles on a face that
        // curves both ways, and about three times on another.
        let (proves, grows) = match topo.face(face)?.surface() {
            FaceSurface::Nurbs(surface) => {
                if hull_clear(surface) {
                    continue;
                }
                (false, 10)
            }
            FaceSurface::Plane { .. } | FaceSurface::Cylinder(_) | FaceSurface::Cone(_) => {
                (true, 4)
            }
            FaceSurface::Sphere(_) | FaceSurface::Torus(_) => (true, 10),
        };
        for level in [1.0, 1e-1, 1e-2, 1e-3] {
            let deflection = level * radius;
            let Ok(mesh) = crate::tessellate::tessellate(topo, face, deflection) else {
                continue;
            };
            let far = proves && !mesh.indices.is_empty();
            if far && clear(&mesh, 2.0 * deflection, deflection, false) {
                continue 'faces;
            }
            let next = grows * (mesh.indices.len() / 3);
            if spent + next > MOST_TRIANGLES {
                return Ok(false);
            }
            if level < 5e-3 {
                spent += next;
            }
        }
        let deflection = 1e-4 * radius;
        let mesh = crate::tessellate::tessellate(topo, face, deflection)?;
        let slack = 2.0f64.madd(deflection, FILE_SLACK);
        if !clear(&mesh, -slack, 1e-3 * radius, true) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// A seam edge from the rim cut back to start at `at`, on it.
fn cut_back(
    topo: &mut Topology,
    seam: EdgeId,
    rim_vertex: VertexId,
    at: VertexId,
) -> Result<Option<EdgeId>, OperationsError> {
    let edge = topo.edge(seam)?.clone();
    let forward = edge.start() == rim_vertex;
    let curve = match edge.curve() {
        EdgeCurve::NurbsCurve(curve) => {
            let foot = project_point_to_curve(curve, topo.vertex(at)?.point(), 1e-10)?;
            if foot.distance > 10.0 * ON_AXIS {
                return Ok(None);
            }
            let (before, after) = curve_split(curve, foot.parameter)?;
            EdgeCurve::NurbsCurve(if forward { after } else { before })
        }
        other => other.clone(),
    };
    let (start, end) = if forward {
        (at, edge.end())
    } else {
        (edge.start(), at)
    };
    Ok(Some(topo.add_edge(Edge::with_tolerance(
        start,
        end,
        curve,
        edge.tolerance(),
    ))))
}

/// The wall with its rim moved down to the round's contact.
fn cut_wall(
    topo: &mut Topology,
    wall: FaceId,
    rim: EdgeId,
    contact: &[OrientedEdge],
    at: VertexId,
) -> Result<Option<FaceId>, OperationsError> {
    let face = topo.face(wall)?.clone();
    let rim_vertex = topo.edge(rim)?.start();
    let mut seam = None;
    let mut wires = Vec::new();
    for wire in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        let edges = topo.wire(wire)?.edges().to_vec();
        for oe in &edges {
            let edge = topo.edge(oe.edge())?;
            if oe.edge() != rim
                && (edge.start() == rim_vertex || edge.end() == rim_vertex)
                && seam.replace(oe.edge()).is_some_and(|s| s != oe.edge())
            {
                return Ok(None);
            }
        }
        wires.push(edges);
    }
    let seam = match seam {
        Some(seam) => match cut_back(topo, seam, rim_vertex, at)? {
            Some(cut) => Some((seam, cut)),
            None => return Ok(None),
        },
        None => None,
    };
    let mut made = Vec::with_capacity(wires.len());
    for edges in wires {
        let mut out = Vec::with_capacity(edges.len() + contact.len());
        for oe in &edges {
            if oe.edge() == rim {
                out.extend_from_slice(contact);
            } else if let Some((_, cut)) = seam.filter(|(s, _)| *s == oe.edge()) {
                out.push(OrientedEdge::new(cut, oe.is_forward()));
            } else {
                out.push(*oe);
            }
        }
        made.push(topo.add_wire(Wire::new(out, true)?));
    }
    let outer = made.remove(0);
    let surface = face.surface().clone();
    Ok(Some(topo.add_face(if face.is_reversed() {
        Face::new_reversed(outer, made, surface)
    } else {
        Face::new(outer, made, surface)
    })))
}

/// The ring's rim rounded at `radius` with the ball rolling on the ring's
/// other circle, or `None` where `edges` is not one such rim, the ring is
/// wide enough for the round, or the result is not valid.
///
/// # Errors
///
/// Returns an error if a topology lookup or the construction fails.
pub fn fillet_past_narrow_ring(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
) -> Result<Option<SolidId>, OperationsError> {
    let mut picked = edges.to_vec();
    picked.sort_unstable_by_key(|e| e.index());
    picked.dedup();
    let [rim] = picked[..] else {
        return Ok(None);
    };
    let Some(ring) = ring(topo, solid, rim)? else {
        return Ok(None);
    };
    let Some(ball) = ball(topo, &ring, radius)? else {
        return Ok(None);
    };
    if !is_all_material(topo, solid, rim, &ring, &ball, radius)? {
        log::debug!("fillet past a narrow ring: something stands in the round's way");
        return Ok(None);
    }
    let frame = &ring.frame;
    // The ring's way round its rim, and the far loop's the other way.
    let rim_curve = topo.edge(rim)?.curve().clone();
    let EdgeCurve::Circle(circle) = &rim_curve else {
        return Ok(None);
    };
    let positive = circle.normal().dot(ring.frame.x.cross(ring.frame.y)) > 0.0;
    // The far loop's corners, in its order.
    let mut corners = Vec::with_capacity(ring.far.len());
    for oe in &ring.far {
        let edge = topo.edge(oe.edge())?;
        let v = if oe.is_forward() {
            edge.start()
        } else {
            edge.end()
        };
        corners.push((v, frame.angle(topo.vertex(v)?.point())));
    }
    // The contact's vertices: under each corner and on the wall's seam (the
    // rim's own vertex, at angle 0), in order of angle.
    let near = |a: f64, b: f64| {
        let d = (a - b).rem_euclid(TAU);
        d.min(TAU - d) * ball.contact.0 < 1e-6
    };
    let seam = topo.add_vertex(Vertex::new(frame.at(0.0, ball.contact), 1e-7));
    let mut stops = vec![(0.0, seam)];
    let mut under = Vec::with_capacity(corners.len());
    for &(_, angle) in &corners {
        if near(angle, 0.0) {
            under.push(seam);
            continue;
        }
        let v = topo.add_vertex(Vertex::new(frame.at(angle, ball.contact), 1e-7));
        under.push(v);
        stops.push((angle, v));
    }
    stops.sort_by(|a, b| a.0.total_cmp(&b.0));
    let turn = frame.x.cross(frame.y);
    let contact_centre = frame.centre + frame.into * ball.contact.1;
    let contact = Circle3D::new_with_ref(contact_centre, turn, ball.contact.0, frame.x)?;
    // One arc from each stop to the next, by rising angle.
    let arcs: Vec<(VertexId, VertexId, EdgeId)> = (0..stops.len())
        .map(|k| {
            let (a, b) = (stops[k].1, stops[(k + 1) % stops.len()].1);
            let edge = Edge::new(a, b, EdgeCurve::Circle(contact.clone()));
            (a, b, topo.add_edge(edge))
        })
        .collect();
    // From the seam round: the rim's own direction.
    let mut run: Vec<OrientedEdge> = arcs
        .iter()
        .map(|&(_, _, e)| OrientedEdge::new(e, true))
        .collect();
    let rim_forward = brepkit_topology::explorer::solid_faces(topo, solid)?
        .into_iter()
        .find(|&f| f == ring.wall)
        .map(|f| -> Result<Option<bool>, OperationsError> {
            let face = topo.face(f)?;
            for w in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
                if let Some(oe) = topo.wire(w)?.edges().iter().find(|oe| oe.edge() == rim) {
                    return Ok(Some(oe.is_forward()));
                }
            }
            Ok(None)
        })
        .transpose()?
        .flatten();
    let Some(rim_forward) = rim_forward else {
        return Ok(None);
    };
    if rim_forward != positive {
        run = turned(&run);
    }
    let Some(wall) = cut_wall(topo, ring.wall, rim, &run, seam)? else {
        log::debug!("fillet past a narrow ring: the wall has no seam to cut back");
        return Ok(None);
    };
    // The bands take the contact the other way.
    let back = turned(&along_forward(&run, topo.face(wall)?.is_reversed()));
    let torus_centre = ring.frame.centre + ring.frame.into * ball.centre.1;
    let ref_dir = ring.frame.out(corners[0].1);
    let torus = ToroidalSurface::with_axis_and_ref_dir(
        torus_centre,
        ball.centre.0,
        radius,
        -ring.frame.into,
        ref_dir,
    )?;
    // The section's arc at each corner, from the far circle to the contact.
    let mut sections = Vec::with_capacity(corners.len());
    for (k, &(v, angle)) in corners.iter().enumerate() {
        let c = ring.frame.at(angle, ball.centre);
        let (a, b) = (topo.vertex(v)?.point(), ring.frame.at(angle, ball.contact));
        let normal = (a - c).cross(b - c).normalize()?;
        let arc = Circle3D::new_with_ref(c, normal, radius, (a - c).normalize()?)?;
        sections.push(topo.add_edge(Edge::new(v, under[k], EdgeCurve::Circle(arc))));
    }
    let mut bands = Vec::with_capacity(corners.len());
    for (k, &far) in ring.far.iter().enumerate() {
        let next = (k + 1) % corners.len();
        let mut wire = vec![far, OrientedEdge::new(sections[next], true)];
        // Back along the contact from under this edge's end to its start.
        let begins = |oe: &OrientedEdge, v: VertexId| -> Result<bool, OperationsError> {
            let edge = topo.edge(oe.edge())?;
            Ok(if oe.is_forward() {
                edge.start() == v
            } else {
                edge.end() == v
            })
        };
        let mut from = None;
        for (i, oe) in back.iter().enumerate() {
            if begins(oe, under[next])? {
                from = Some(i);
            }
        }
        let Some(from) = from else {
            return Ok(None);
        };
        for i in 0..back.len() {
            let oe = back[(from + i) % back.len()];
            if i > 0 && begins(&oe, under[k])? {
                break;
            }
            wire.push(oe);
        }
        wire.push(OrientedEdge::new(sections[k], false));
        let wire = topo.add_wire(Wire::new(wire, true)?);
        bands.push(topo.add_face(Face::new(
            wire,
            Vec::new(),
            FaceSurface::Torus(torus.clone()),
        )));
    }
    // The part with the ring and the wall changed for these.
    let old = topo.solid(solid)?.clone();
    let mut shells = Vec::new();
    for shell in std::iter::once(old.outer_shell()).chain(old.inner_shells().iter().copied()) {
        let faces = topo.shell(shell)?.faces().to_vec();
        let mut out = Vec::with_capacity(faces.len() + bands.len());
        for face in faces {
            if face == ring.cap {
                out.extend_from_slice(&bands);
            } else if face == ring.wall {
                out.push(wall);
            } else {
                out.push(face);
            }
        }
        shells.push(topo.add_shell(Shell::new(out)?));
    }
    let outer = shells.remove(0);
    let result = topo.add_solid(Solid::new(outer, shells));
    // Its own edges and faces, the part's left as they were.
    let result = crate::copy::copy_solid(topo, result)?;
    let report = crate::validate::validate_solid(topo, result)?;
    if !report.is_valid() {
        log::debug!(
            "fillet past a narrow ring: the result is not valid: {:?}",
            report.issues
        );
        return Ok(None);
    }
    Ok(Some(result))
}
