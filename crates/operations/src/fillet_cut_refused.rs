//! A fillet some of whose edges the walking engine cannot round.
//!
//! The walking engine builds all of a fillet's rounds or none. Where a few of
//! its edges end in ways it cannot trim (a round run over a wall beside its
//! narrowing face, a rim's arc running into the part it stands on), those
//! edges' rounds may still be exact cuts: a straight edge's prism
//! (`fillet_prism`), or a rim's arc's sector of its ring (`fillet_rim_ring`).
//! The walking engine then rounds the others together, and each of these is
//! cut from its result, so rounds that meet do so along their intersection.

use std::collections::{HashMap, HashSet};

use brepkit_topology::Topology;
use brepkit_topology::edge::{EdgeCurve, EdgeId};
use brepkit_topology::face::{Face, FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::VertexId;

use crate::OperationsError;

/// More edges than this are not tried one by one.
const MOST_EDGES: usize = 64;

/// More walked edges than this are not tried again with one left out.
const MOST_LEFT_OUT: usize = 16;

/// `edges` of `solid` rounded at `radius`, those the walking engine cannot
/// round on their own by cutting. Where the others do not round together,
/// one of them is cut too. `None` where an edge to be cut has no such cut or
/// meets two other rounds at a corner (which close on a ball), the walked
/// edges still do not round together, a cut breaks into a bore or a cavity
/// or leaves a groove under another round, or the result is not whole.
///
/// # Errors
///
/// Returns an error if a topology lookup fails.
pub fn fillet_cutting_refused(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
) -> Result<Option<SolidId>, OperationsError> {
    let mut picked = edges.to_vec();
    picked.sort_unstable_by_key(|e| e.index());
    picked.dedup();
    if picked.len() > MOST_EDGES {
        return Ok(None);
    }
    let mut meeting: HashMap<VertexId, usize> = HashMap::new();
    for &edge in &picked {
        let edge = topo.edge(edge)?;
        for vertex in [edge.start(), edge.end()] {
            *meeting.entry(vertex).or_default() += 1;
        }
    }
    let mut walked = Vec::new();
    let mut tools = Vec::new();
    for &edge in &picked {
        if crate::blend_ops::rounds_directly(topo, solid, edge, radius) {
            walked.push(edge);
            continue;
        }
        let tool = cut_tool(topo, solid, edge, radius, &picked, &meeting)?;
        let Some(tool) = tool else {
            log::debug!("fillet cutting refused edges: {edge:?} has no cut");
            return Ok(None);
        };
        tools.push((edge, tool));
    }
    let mut result = if walked.is_empty() {
        solid
    } else {
        let mut rounded = if tools.is_empty() {
            None
        } else {
            crate::blend_ops::rounded_directly(topo, solid, &walked, radius)
        };
        // Edges that each round on their own but not together: one of them
        // is cut too, where the rest then round.
        for at in 0..walked.len() {
            if rounded.is_some() || !(2..=MOST_LEFT_OUT).contains(&walked.len()) {
                break;
            }
            let mut rest = walked.clone();
            let edge = rest.remove(at);
            let Some(tool) = cut_tool(topo, solid, edge, radius, &picked, &meeting)? else {
                continue;
            };
            rounded = crate::blend_ops::rounded_directly(topo, solid, &rest, radius);
            if rounded.is_some() {
                tools.push((edge, tool));
            }
        }
        let Some(rounded) = rounded else {
            log::debug!("fillet cutting refused edges: the others do not round together");
            return Ok(None);
        };
        rounded
    };
    let deflection = 1e-3 * radius;
    let mut left = crate::measure::solid_volume(topo, result, deflection)?;
    for &(edge, tool) in &tools {
        let held = crate::measure::solid_volume(topo, tool, deflection)?;
        match crate::boolean::boolean_with_options(
            topo,
            crate::boolean::BooleanOp::Cut,
            result,
            tool,
            crate::boolean::BooleanOptions {
                mesh_fallback: false,
                ..crate::boolean::BooleanOptions::default()
            },
        ) {
            Ok(cut) => result = cut,
            Err(e) => {
                log::debug!("fillet cutting refused edges: {edge:?}'s cut failed: {e}");
                return Ok(None);
            }
        }
        let after = crate::measure::solid_volume(topo, result, deflection)?;
        let removed = left - after;
        if removed <= 1e-3 * held || removed > held * (1.0 + 1e-3) {
            log::debug!("fillet cutting refused edges: {edge:?} took off {removed} of {held}");
            return Ok(None);
        }
        left = after;
    }
    if !crate::validate::validate_solid(topo, result)?.is_valid() {
        log::debug!("fillet cutting refused edges: the result is not valid");
        return Ok(None);
    }
    for &(edge, tool) in &tools {
        if breaks_into(topo, solid, (edge, radius), tool, result)? {
            log::debug!("fillet cutting refused edges: {edge:?}'s cut breaks into or under a face");
            return Ok(None);
        }
        if crate::fillet_rim_ring::arc_grooves(topo, solid, edge, radius, result)? {
            log::debug!("fillet cutting refused edges: {edge:?} cuts under what stands beside it");
            return Ok(None);
        }
    }
    let pieces = crate::compound_ops::solid_pieces(topo, result)?.len();
    if pieces > 1 && pieces > crate::compound_ops::solid_pieces(topo, solid)?.len() {
        log::debug!("fillet cutting refused edges: the cuts part the solid");
        return Ok(None);
    }
    Ok(Some(result))
}

/// Whether the cut of `edge` of `solid` by `tool` meets, in `result`, a face
/// of the part that does not stand beside the edge: a bore or a cavity in the
/// round's way, which it would open. Beside the edge are its two faces, those
/// at its ends, and those round its two faces' outlines (round a straight
/// edge's faces' holes too: its prism already refuses one that runs down
/// into the part, and passes under a boss's foot). Also where it cuts a
/// groove under what a round before it filled in on a face beside the edge.
fn breaks_into(
    topo: &Topology,
    solid: SolidId,
    (edge, radius): (EdgeId, f64),
    tool: SolidId,
    result: SolidId,
) -> Result<bool, OperationsError> {
    use brepkit_topology::explorer::{edge_to_face_map, face_vertices, solid_faces};
    let uses = edge_to_face_map(topo, solid)?;
    let picked = topo.edge(edge)?;
    let straight = matches!(picked.curve(), EdgeCurve::Line);
    let ends = [picked.start(), picked.end()];
    let mut beside: HashSet<FaceId> = HashSet::new();
    for &side in uses.get(&edge.index()).into_iter().flatten() {
        let face = topo.face(side)?;
        let holes = if straight { face.inner_wires() } else { &[] };
        for &wire in std::iter::once(&face.outer_wire()).chain(holes) {
            for oe in topo.wire(wire)?.edges() {
                beside.extend(uses.get(&oe.edge().index()).into_iter().flatten());
            }
        }
    }
    let faces = solid_faces(topo, solid)?;
    for &face in &faces {
        if face_vertices(topo, face)?.iter().any(|v| ends.contains(v)) {
            beside.insert(face);
        }
    }
    // The part's faces on a surface.
    let on = |surface: &FaceSurface| -> Result<Vec<FaceId>, OperationsError> {
        let mut found = Vec::new();
        for &face in &faces {
            if crate::cavities::same_surface(topo.face(face)?.surface(), surface) {
                found.push(face);
            }
        }
        Ok(found)
    };
    let mut cut = Vec::new();
    for face in solid_faces(topo, tool)? {
        let surface = topo.face(face)?.surface();
        if on(surface)?.is_empty() {
            cut.push(surface.clone());
        }
    }
    let uses = edge_to_face_map(topo, result)?;
    for face in solid_faces(topo, result)? {
        let data = topo.face(face)?;
        if !cut
            .iter()
            .any(|s| crate::cavities::same_surface(s, data.surface()))
        {
            continue;
        }
        for wire in std::iter::once(data.outer_wire()).chain(data.inner_wires().iter().copied()) {
            for oe in topo.wire(wire)?.edges() {
                for &next in uses.get(&oe.edge().index()).into_iter().flatten() {
                    let mut met = on(topo.face(next)?.surface())?;
                    if met.is_empty() {
                        continue;
                    }
                    met.retain(|f| beside.contains(f));
                    if met.is_empty() {
                        return Ok(true);
                    }
                    let mut faces_on = false;
                    for face in met {
                        faces_on |= same_way(topo.face(face)?, topo.face(next)?);
                    }
                    if !faces_on && roofs_a_fill(topo, solid, next, result, radius)? {
                        return Ok(true);
                    }
                }
            }
        }
    }
    Ok(false)
}

/// Whether some of the material on `roof`, a face of `result`, is none of
/// `solid`'s, but what a round filled in: under a boss's own foot it all is.
/// What is filled in reaches the face's outline, so points just inside it
/// tell.
fn roofs_a_fill(
    topo: &Topology,
    solid: SolidId,
    roof: FaceId,
    result: SolidId,
    radius: f64,
) -> Result<bool, OperationsError> {
    use crate::classify::{PointClassification, classify_point};
    const STEPS: u32 = 16;
    // In from the outline, and up into the material: a fill `x` in from its
    // tangent contact is `x^2 / 2r` thick.
    let (aside, up) = (1e-2 * radius, 1e-5 * radius);
    let data = topo.face(roof)?;
    for &wire in std::iter::once(&data.outer_wire()).chain(data.inner_wires()) {
        for oe in topo.wire(wire)?.edges() {
            let edge = topo.edge(oe.edge())?;
            let (s, e) = (
                topo.vertex(edge.start())?.point(),
                topo.vertex(edge.end())?.point(),
            );
            let (t0, t1) = edge.curve().domain_with_endpoints(s, e);
            for k in 0..STEPS {
                let t = t0 + (t1 - t0) * (f64::from(k) + 0.5) / f64::from(STEPS);
                let q = edge.curve().evaluate_with_endpoints(t, s, e);
                let tangent = edge.curve().tangent_with_endpoints(t, s, e);
                let Some(out) = crate::fillet_prism::outward(topo, roof, q) else {
                    continue;
                };
                // A wire runs about its surface's normal, with the face to
                // its left.
                let turned = (t1 < t0) != (oe.is_forward() == data.is_reversed());
                let Ok(left) = out
                    .cross(if turned { -tangent } else { tangent })
                    .normalize()
                else {
                    continue;
                };
                let p = q + left * aside - out * up;
                if classify_point(topo, result, p, 0.0, 1e-7)? == PointClassification::Inside
                    && classify_point(topo, solid, p, 0.0, 1e-7)? == PointClassification::Outside
                {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

/// Whether `a` and `b`, faces on one surface, have their material on the same
/// side of it.
fn same_way(a: &Face, b: &Face) -> bool {
    let turned =
        if let (FaceSurface::Plane { normal: n, .. }, FaceSurface::Plane { normal: m, .. }) =
            (a.surface(), b.surface())
        {
            n.dot(*m) < 0.0
        } else {
            false
        };
    turned == (a.is_reversed() != b.is_reversed())
}

/// The part one edge's round takes off, by its prism or its ring's sector.
/// `None` where it has neither, or meets two other rounds at a corner.
fn cut_tool(
    topo: &mut Topology,
    solid: SolidId,
    edge: EdgeId,
    radius: f64,
    picked: &[EdgeId],
    meeting: &HashMap<VertexId, usize>,
) -> Result<Option<SolidId>, OperationsError> {
    let ends = [topo.edge(edge)?.start(), topo.edge(edge)?.end()];
    if ends.iter().any(|v| meeting.get(v).is_some_and(|&n| n > 2)) {
        return Ok(None);
    }
    match crate::fillet_prism::edge_tool(topo, solid, edge, radius)? {
        Some(tool) => Ok(Some(tool)),
        None => crate::fillet_rim_ring::arc_tool(topo, solid, edge, radius, picked),
    }
}
