//! Rounds a hole's mouth reaches under, where the hole's walls run straight.
//!
//! A hole or slot opening in a plane face beside a rounded edge, straight or
//! slanted, blind or through, cuts the round's contact with that face. Where
//! its walls are planes and cylinders all running one way, a slice of it just
//! under the mouth is an exact prism: the mouth's outline moved along the
//! walls. The slice is filled, the edges are rounded, and the slice is cut
//! out again a little taller, by the walls' own surfaces. What the hole does
//! below the slice (a step, a slanted floor, another opening) does not matter.

use std::collections::{HashMap, HashSet};

use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{edge_to_face_map, solid_faces};
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::vertex::{Vertex, VertexId};
use brepkit_topology::wire::{OrientedEdge, Wire, WireId};

use crate::OperationsError;
use crate::classify::PointClassification;
use crate::fillet_over_recess::{
    add_face, chained, cut_out, ends, is_whole, points_along, samples, turned,
};

/// More mouths than this are not filled together.
const MOST_MOUTHS: usize = 8;

/// How far two walls' directions may differ, or a wall lean off them: a
/// file's digits.
const ALIKE: f64 = 1e-8;

/// How much of the walls' shortest straight edge the slice takes.
const SLICE: f64 = 0.5;

/// How far down the slice the rounds may come: the hole is open under its
/// floor, and a round that came through it would stand in the hole.
const DEEPEST: f64 = 0.9;

/// Spans an edge is read in to find its nearest point to another.
const FINE: u32 = 64;

/// A mouth: the hole's wire in its plane face, that plane's outward normal,
/// the way its walls run down into the part, and how deep the slice is.
struct Mouth {
    wire: WireId,
    out: Vec3,
    down: Vec3,
    deep: f64,
}

/// `edges` of `solid` rounded at `radius` with the holes that open in the
/// plane faces beside them filled just under their mouths first, and cut out
/// again after. `None` where no such hole has straight walls, the rounds do
/// not build on the filled part either, or the result is not whole.
///
/// # Errors
///
/// Returns an error if a topology lookup fails.
pub fn fillet_over_mouths(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
) -> Result<Option<SolidId>, OperationsError> {
    // Filling makes one shell of the faces.
    if !topo.solid(solid)?.inner_shells().is_empty() {
        return Ok(None);
    }
    let mouths = mouths(topo, solid, edges, radius)?;
    if mouths.is_empty() || mouths.len() > MOST_MOUTHS {
        return Ok(None);
    }
    let mut tools = Vec::new();
    for mouth in &mouths {
        let Some(tool) = slice(topo, solid, mouth)? else {
            return Ok(None);
        };
        tools.push(tool);
    }
    let Some(filled) = fill(topo, solid, &mouths)? else {
        log::debug!("fillet over mouths: a mouth cannot be filled");
        return Ok(None);
    };
    let Some(rounded) = crate::blend_ops::rounded_with_kinks(topo, filled, edges, radius)? else {
        log::debug!("fillet over mouths: the filled part does not round");
        return Ok(None);
    };
    if !stays_in_slices(topo, rounded, &mouths, edges)? {
        log::debug!("fillet over mouths: a round comes down to a slice's floor");
        return Ok(None);
    }
    let Some(result) = cut_out(topo, solid, filled, rounded, &tools, radius)? else {
        return Ok(None);
    };
    Ok(is_whole(topo, solid, filled, rounded, result, radius)?.then_some(result))
}

/// Whether the rounds of `edges` on the filled part stay clear of the floors
/// of the mouths' slices: `rounded` still holds the slice's walls near their
/// feet. A round comes down deepest where the wall is nearest its edge.
fn stays_in_slices(
    topo: &Topology,
    rounded: SolidId,
    mouths: &[Mouth],
    edges: &[EdgeId],
) -> Result<bool, OperationsError> {
    let chains = edges
        .iter()
        .map(|&edge| points_along(topo, edge, FINE))
        .collect::<Result<Vec<_>, _>>()?;
    for mouth in mouths {
        let by = mouth.down * (DEEPEST * mouth.deep);
        for oe in topo.wire(mouth.wire)?.edges() {
            let mut feet: Vec<Point3> = samples(topo, oe.edge())?
                .into_iter()
                .map(|p| p + by)
                .collect();
            for chain in &chains {
                feet.push(nearest_foot(topo, oe.edge(), by, chain)?);
            }
            for low in feet {
                let class = crate::classify::classify_point(topo, rounded, low, 0.0, 1e-7)?;
                if class != PointClassification::Inside {
                    return Ok(false);
                }
            }
        }
    }
    Ok(true)
}

/// The point of `edge` moved `by` that lies nearest a chain of points.
fn nearest_foot(
    topo: &Topology,
    edge: EdgeId,
    by: Vec3,
    chain: &[Point3],
) -> Result<Point3, OperationsError> {
    let edge = topo.edge(edge)?;
    let (p, q) = (
        topo.vertex(edge.start())?.point(),
        topo.vertex(edge.end())?.point(),
    );
    let (t0, t1) = edge.curve().domain_with_endpoints(p, q);
    let at = |t: f64| edge.curve().evaluate_with_endpoints(t, p, q) + by;
    let off = |t: f64| off_chain(at(t), chain);
    let step = (t1 - t0) / f64::from(FINE);
    let mut nearest = (f64::INFINITY, t0);
    for k in 0..=FINE {
        let t = t0 + step * f64::from(k);
        let far = off(t);
        if far < nearest.0 {
            nearest = (far, t);
        }
    }
    let (mut low, mut high) = ((nearest.1 - step).max(t0), (nearest.1 + step).min(t1));
    for _ in 0..40 {
        let third = (high - low) / 3.0;
        if off(low + third) < off(high - third) {
            high -= third;
        } else {
            low += third;
        }
    }
    Ok(at(f64::midpoint(low, high)))
}

/// The holes with straight walls in the plane faces beside `edges`, with a
/// point of their mouths nearer one of those edges than twice `radius`.
fn mouths(
    topo: &Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
) -> Result<Vec<Mouth>, OperationsError> {
    let uses = edge_to_face_map(topo, solid)?;
    let mut near = Vec::new();
    let mut beside: Vec<FaceId> = Vec::new();
    for &edge in edges {
        near.push(samples(topo, edge)?);
        for &face in uses.get(&edge.index()).into_iter().flatten() {
            if !beside.contains(&face) {
                beside.push(face);
            }
        }
    }
    let mut found = Vec::new();
    for face in beside {
        let data = topo.face(face)?;
        let Some(out) = data.effective_plane_normal() else {
            continue;
        };
        for &wire in data.inner_wires() {
            let mut reached = false;
            for oe in topo.wire(wire)?.edges() {
                for p in samples(topo, oe.edge())? {
                    reached |= near.iter().any(|along| off_chain(p, along) < 2.0 * radius);
                }
            }
            if !reached {
                continue;
            }
            if let Some((down, deep)) = straight_walls(topo, solid, face, wire, out)? {
                found.push(Mouth {
                    wire,
                    out,
                    down,
                    deep,
                });
            }
        }
    }
    Ok(found)
}

/// How far `p` lies from a chain of points.
fn off_chain(p: Point3, chain: &[Point3]) -> f64 {
    chain
        .windows(2)
        .map(|pair| {
            let (along, to) = (pair[1] - pair[0], p - pair[0]);
            let t = to.dot(along) / along.dot(along).max(f64::MIN_POSITIVE);
            (to - along * t.clamp(0.0, 1.0)).length()
        })
        .fold(f64::INFINITY, f64::min)
}

/// The way the walls of the hole `wire` in `host` run down into the part, and
/// how deep its slice goes. `None` where its walls are not planes and
/// cylinders running one way from it.
fn straight_walls(
    topo: &Topology,
    solid: SolidId,
    host: FaceId,
    wire: WireId,
    out: Vec3,
) -> Result<Option<(Vec3, f64)>, OperationsError> {
    let uses = edge_to_face_map(topo, solid)?;
    let rim: HashSet<EdgeId> = topo
        .wire(wire)?
        .edges()
        .iter()
        .map(OrientedEdge::edge)
        .collect();
    let mut walls = Vec::new();
    for edge in &rim {
        for &face in uses.get(&edge.index()).into_iter().flatten() {
            if face != host {
                walls.push(face);
            }
        }
    }
    let mut down: Option<Vec3> = None;
    let mut shortest = f64::INFINITY;
    for &wall in &walls {
        let outline = topo.wire(topo.face(wall)?.outer_wire())?.edges();
        let n = outline.len();
        for k in 0..n {
            if !rim.contains(&outline[k].edge()) {
                continue;
            }
            // The edges the wall's outline comes up to the mouth by, and
            // leaves it by.
            for (oe, leaves) in [
                (outline[(k + 1) % n], true),
                (outline[(k + n - 1) % n], false),
            ] {
                if rim.contains(&oe.edge()) {
                    continue;
                }
                if !matches!(topo.edge(oe.edge())?.curve(), EdgeCurve::Line) {
                    log::debug!("fillet over mouths: a side is no line");
                    return Ok(None);
                }
                let (from, to) = ends(topo, oe)?;
                let (from, to) = (topo.vertex(from)?.point(), topo.vertex(to)?.point());
                let run = if leaves { to - from } else { from - to };
                let Ok(way) = run.normalize() else {
                    log::debug!("fillet over mouths: a side has no length");
                    return Ok(None);
                };
                if down.is_some_and(|known| (known - way).length() > ALIKE.max(1e-9 / run.length()))
                {
                    log::debug!("fillet over mouths: the sides run apart");
                    return Ok(None);
                }
                down.get_or_insert(way);
                shortest = shortest.min(run.length());
            }
        }
    }
    let Some(down) = down.filter(|down| down.dot(out) < -0.1) else {
        log::debug!("fillet over mouths: the sides do not run in");
        return Ok(None);
    };
    for &wall in &walls {
        let straight = match topo.face(wall)?.surface() {
            FaceSurface::Plane { normal, .. } => normal.dot(down).abs() <= ALIKE,
            FaceSurface::Cylinder(c) => c.axis().cross(down).length() <= ALIKE,
            FaceSurface::Nurbs(_)
            | FaceSurface::Cone(_)
            | FaceSurface::Sphere(_)
            | FaceSurface::Torus(_) => false,
        };
        if !straight {
            log::debug!("fillet over mouths: a wall does not run along the sides");
            return Ok(None);
        }
    }
    Ok(Some((down, SLICE * shortest)))
}

/// The slice of a mouth's hole from `mouth.deep` under it to as far over it,
/// along its walls, as a solid.
fn slice(
    topo: &mut Topology,
    solid: SolidId,
    mouth: &Mouth,
) -> Result<Option<SolidId>, OperationsError> {
    let uses = edge_to_face_map(topo, solid)?;
    let rim = topo.wire(mouth.wire)?.edges().to_vec();
    let (low, high) = (mouth.down * mouth.deep, mouth.down * -mouth.deep);
    // Each vertex and edge of the mouth, moved to either end of the slice.
    let mut corners: Vec<(VertexId, [VertexId; 2], EdgeId)> = Vec::new();
    for &oe in &rim {
        let (vertex, _) = ends(topo, oe)?;
        if corners.iter().any(|&(known, ..)| known == vertex) {
            continue;
        }
        let at = topo.vertex(vertex)?.point();
        let bottom = topo.add_vertex(Vertex::new(at + low, 1e-7));
        let top = topo.add_vertex(Vertex::new(at + high, 1e-7));
        let line = topo.add_edge(Edge::new(bottom, top, EdgeCurve::Line));
        corners.push((vertex, [bottom, top], line));
    }
    let corner = |vertex: VertexId| corners.iter().find(|&&(known, ..)| known == vertex);
    let mut faces = Vec::new();
    let mut caps = [Vec::new(), Vec::new()];
    for &oe in &rim {
        let edge = topo.edge(oe.edge())?.clone();
        let (Some(&(_, starts, start_line)), Some(&(_, stops, end_line))) =
            (corner(edge.start()), corner(edge.end()))
        else {
            return Ok(None);
        };
        let mut moved = [oe.edge(); 2];
        for (k, by) in [low, high].into_iter().enumerate() {
            let shift = Mat4::translation(by.x(), by.y(), by.z());
            let (curve, _) = crate::transform::curve_image(edge.curve(), &shift)?;
            moved[k] = topo.add_edge(Edge::new(starts[k], stops[k], curve));
        }
        let [bottom, top] = moved;
        // The wall across the mouth's edge, and the way it runs the edge.
        let mut wall = None;
        for &face in uses.get(&oe.edge().index()).into_iter().flatten() {
            let outline = topo.wire(topo.face(face)?.outer_wire())?.edges();
            if let Some(on) = outline.iter().find(|o| o.edge() == oe.edge())
                && !topo.face(face)?.inner_wires().contains(&mouth.wire)
            {
                wall = Some((topo.face(face)?.clone(), on.is_forward()));
            }
        }
        let Some((wall, forward)) = wall else {
            return Ok(None);
        };
        // The wall faces into the hole; the slice's face, on the same
        // surface and run the same way, faces out of it.
        let ring = [
            OrientedEdge::new(top, true),
            OrientedEdge::new(end_line, false),
            OrientedEdge::new(bottom, false),
            OrientedEdge::new(start_line, true),
        ];
        let ring = turned(&ring, forward);
        let reversed = !wall.is_reversed();
        faces.push(add_face(topo, ring, wall.surface().clone(), reversed)?);
        caps[0].push(OrientedEdge::new(bottom, forward != reversed));
        caps[1].push(OrientedEdge::new(top, forward == reversed));
    }
    let at = topo.vertex(corners[0].0)?.point();
    let [bottom, top] = caps;
    for (edges, by, normal) in [(bottom, low, -mouth.out), (top, high, mouth.out)] {
        let Some(ring) = chained(topo, edges)? else {
            return Ok(None);
        };
        let d = normal.dot(at + by - Point3::new(0.0, 0.0, 0.0));
        faces.push(add_face(
            topo,
            ring,
            FaceSurface::Plane { normal, d },
            false,
        )?);
    }
    let shell = topo.add_shell(Shell::new(faces)?);
    let slice = topo.add_solid(Solid::new(shell, vec![]));
    let report = crate::validate::validate_solid(topo, slice)?;
    if !report.is_valid() {
        log::debug!(
            "fillet over mouths: a slice is not valid: {:?}",
            report.issues
        );
        return Ok(None);
    }
    Ok(Some(slice))
}

/// `solid` with each mouth's hole filled down to its slice's floor: its host
/// without the hole, its walls ending on the floor, and the floor.
fn fill(
    topo: &mut Topology,
    solid: SolidId,
    mouths: &[Mouth],
) -> Result<Option<SolidId>, OperationsError> {
    // The mouths' edges at their floors, and the edges down from them,
    // shortened to begin there.
    let mut moved: HashMap<EdgeId, EdgeId> = HashMap::new();
    let mut floors: Vec<(Vec<OrientedEdge>, Vec3, Point3)> = Vec::new();
    let faces = solid_faces(topo, solid)?;
    let edges = brepkit_topology::explorer::solid_edges(topo, solid)?;
    for mouth in mouths {
        let rim = topo.wire(mouth.wire)?.edges().to_vec();
        let low = mouth.down * mouth.deep;
        let shift = Mat4::translation(low.x(), low.y(), low.z());
        let mut feet: HashMap<VertexId, VertexId> = HashMap::new();
        for &oe in &rim {
            let (vertex, _) = ends(topo, oe)?;
            let at = topo.vertex(vertex)?.point();
            feet.entry(vertex)
                .or_insert_with(|| topo.add_vertex(Vertex::new(at + low, 1e-7)));
        }
        let on_rim: HashSet<EdgeId> = rim.iter().map(OrientedEdge::edge).collect();
        for &edge in &edges {
            let data = topo.edge(edge)?.clone();
            let foot = |v: VertexId| feet.get(&v).copied();
            let (start, end) = (foot(data.start()), foot(data.end()));
            let curve = if on_rim.contains(&edge) {
                crate::transform::curve_image(data.curve(), &shift)?.0
            } else if start.is_some() != end.is_some() && !moved.contains_key(&edge) {
                EdgeCurve::Line
            } else if start.is_none() && end.is_none() {
                continue;
            } else {
                return Ok(None);
            };
            let ends = (
                start.unwrap_or_else(|| data.start()),
                end.unwrap_or_else(|| data.end()),
            );
            moved.insert(edge, topo.add_edge(Edge::new(ends.0, ends.1, curve)));
        }
        let mut floor = Vec::new();
        let mut at = None;
        for &face in &faces {
            let data = topo.face(face)?;
            for oe in topo.wire(data.outer_wire())?.edges() {
                if on_rim.contains(&oe.edge()) {
                    let along = oe.is_forward() == data.is_reversed();
                    floor.push(OrientedEdge::new(moved[&oe.edge()], along));
                    at = Some(topo.vertex(ends(topo, *oe)?.0)?.point() + low);
                }
            }
        }
        let (Some(at), true) = (at, floor.len() == rim.len()) else {
            return Ok(None);
        };
        floors.push((floor, -mouth.out, at));
    }
    let mut kept = Vec::new();
    for face in faces {
        let mut data = topo.face(face)?.clone();
        let outline = topo.wire(data.outer_wire())?.edges().to_vec();
        let holes = data.inner_wires().len();
        data.inner_wires_mut()
            .retain(|wire| mouths.iter().all(|mouth| mouth.wire != *wire));
        let shortened = outline.iter().any(|oe| moved.contains_key(&oe.edge()));
        if shortened {
            let ring = outline
                .iter()
                .map(|oe| match moved.get(&oe.edge()) {
                    Some(&edge) => OrientedEdge::new(edge, oe.is_forward()),
                    None => *oe,
                })
                .collect();
            data.set_outer_wire(topo.add_wire(Wire::new(ring, true)?));
        }
        kept.push(if shortened || data.inner_wires().len() < holes {
            topo.add_face(data)
        } else {
            face
        });
    }
    for (edges, normal, at) in floors {
        let Some(ring) = chained(topo, edges)? else {
            return Ok(None);
        };
        let d = normal.dot(at - Point3::new(0.0, 0.0, 0.0));
        kept.push(add_face(
            topo,
            ring,
            FaceSurface::Plane { normal, d },
            false,
        )?);
    }
    let shell = topo.add_shell(Shell::new(kept)?);
    let filled = topo.add_solid(Solid::new(shell, vec![]));
    let report = crate::validate::validate_solid(topo, filled)?;
    if !report.is_valid() {
        log::debug!("fillet over mouths: filled: {:?}", report.issues);
    }
    Ok(report.is_valid().then_some(filled))
}
