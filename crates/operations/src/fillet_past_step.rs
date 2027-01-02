//! A round run on past a step in the wall beside it.
//!
//! The wall under a straight edge can step back part way along, by less
//! than the round is wide: the edge ends there on the step's face, and the
//! top runs on behind it with an edge of its own. Ended at the step, the
//! round leaves a wall standing across its own section, as the step's face
//! is too narrow to end it. The ball rolls on instead, on the top and on
//! the plane of the wall it began on, and takes off what of the part beyond
//! the step it reaches, up to the face both walls end on.
//!
//! That round is the edge's prism (see `fillet_prism`) run on to that face.
//! The part beyond the step is the wedge between the top and the wall set
//! back, so what the cut takes off is known: the section less what lies in
//! front of that wall, summed along the run. A cut that takes off anything
//! else has met something else, and is refused.

use brepkit_math::quadrature::gauss_legendre_points;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::adjacency::AdjacencyIndex;
use brepkit_topology::edge::{EdgeCurve, EdgeId};
use brepkit_topology::explorer::{face_vertices, solid_faces};
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::VertexId;

use crate::OperationsError;
use crate::fillet_prism::{Outline, clip_ring, outward, ring_area, ring_of, section_face};

/// How far a wall beyond a step may turn from the one before it, as the
/// sine of the angle: the round's edge still runs along it.
const TURN: f64 = 0.05;

/// The outward normal of a plane face.
fn plane_normal(topo: &Topology, face: FaceId, at: Point3) -> Option<Vec3> {
    matches!(topo.face(face).ok()?.surface(), FaceSurface::Plane { .. })
        .then(|| outward(topo, face, at))
        .flatten()
}

/// The far end of `edge` from `vertex`, where it is a straight one.
fn straight_to(
    topo: &Topology,
    edge: EdgeId,
    vertex: VertexId,
) -> Result<Option<VertexId>, OperationsError> {
    let edge = topo.edge(edge)?;
    if !matches!(edge.curve(), EdgeCurve::Line) {
        return Ok(None);
    }
    Ok(if edge.start() == vertex {
        Some(edge.end())
    } else {
        (edge.end() == vertex).then_some(edge.start())
    })
}

/// The edge `face` and `other` share that ends at `vertex`.
fn shared_at(
    topo: &Topology,
    adjacency: &AdjacencyIndex,
    [face, other]: [FaceId; 2],
    vertex: VertexId,
) -> Result<Option<EdgeId>, OperationsError> {
    for oe in topo.wire(topo.face(face)?.outer_wire())?.edges() {
        let edge = topo.edge(oe.edge())?;
        if (edge.start() == vertex || edge.end() == vertex)
            && adjacency.faces_for_edge(oe.edge()).contains(&other)
        {
            return Ok(Some(oe.edge()));
        }
    }
    Ok(None)
}

/// The one plane face at `vertex` besides `sides` that looks along `out`,
/// and its normal, where every other face there is one of `sides`.
fn end_face(
    topo: &Topology,
    faces: &[FaceId],
    vertex: VertexId,
    sides: [FaceId; 2],
    out: Vec3,
) -> Result<Option<(FaceId, Vec3)>, OperationsError> {
    let at = topo.vertex(vertex)?.point();
    let mut found = None;
    for &face in faces {
        if sides.contains(&face) || !face_vertices(topo, face)?.contains(&vertex) {
            continue;
        }
        let Some(normal) = plane_normal(topo, face, at).filter(|n| n.dot(out) > 0.2) else {
            return Ok(None);
        };
        if found.replace((face, normal)).is_some() {
            return Ok(None);
        }
    }
    Ok(found)
}

/// A plane by its outward normal and a point of it.
type Side = (Vec3, Point3);

/// A step's face, the wall set back beyond it, and the face the round ends
/// on past it.
struct Beyond {
    step: Side,
    wall: Side,
    end: Side,
}

/// What lies past the step at `vertex`, the end of an edge running `out`
/// between the plane faces `top` and `wall`, whose round's contact on the
/// top lies `across` from the edge; `None` where there is no such step.
fn beyond_step(
    topo: &Topology,
    faces: &[FaceId],
    adjacency: &AdjacencyIndex,
    vertex: VertexId,
    [top, wall]: [FaceId; 2],
    [out, across]: [Vec3; 2],
) -> Result<Option<Beyond>, OperationsError> {
    let corner = topo.vertex(vertex)?.point();
    let Some((step, normal)) = end_face(topo, faces, vertex, [top, wall], out)? else {
        return Ok(None);
    };
    // The step goes straight back along the top, short of the contact.
    let Some(inner) = shared_at(topo, adjacency, [top, step], vertex)?
        .map(|edge| straight_to(topo, edge, vertex))
        .transpose()?
        .flatten()
    else {
        return Ok(None);
    };
    let back = topo.vertex(inner)?.point();
    let (width, near) = (across.length(), 1e-6 * across.length());
    let depth = (back - corner).dot(across) / width;
    if depth <= near || depth >= width - near {
        return Ok(None);
    }
    // From there the top runs on beside a wall set back from the first.
    for &face in faces {
        if [top, wall, step].contains(&face) {
            continue;
        }
        let Some(edge) = shared_at(topo, adjacency, [top, face], inner)? else {
            continue;
        };
        let (Some(far), Some(set_back), Some(first)) = (
            straight_to(topo, edge, inner)?,
            plane_normal(topo, face, back),
            plane_normal(topo, wall, corner),
        ) else {
            return Ok(None);
        };
        let end = topo.vertex(far)?.point();
        let (Ok(on), turn) = ((end - back).normalize(), first.cross(set_back).length()) else {
            return Ok(None);
        };
        let proud = (end - corner).dot(first) > near;
        if turn > TURN || set_back.dot(first) <= 0.0 || on.dot(out) < 1.0 - TURN || proud {
            return Ok(None);
        }
        let Some((_, last)) = end_face(topo, faces, far, [top, face], out)? else {
            return Ok(None);
        };
        return Ok(Some(Beyond {
            step: (normal, corner),
            wall: (set_back, back),
            end: (last, end),
        }));
    }
    Ok(None)
}

/// Whether the cut hollowed out something that stands on either plane of
/// `sides`, each an outward normal: a face beside the round about `centre`
/// and `along` then lies in that plane and looks back into it.
fn undercuts(
    topo: &Topology,
    result: SolidId,
    (centre, along, radius): (Point3, Vec3, f64),
    sides: [Vec3; 2],
) -> Result<bool, OperationsError> {
    let near = 1e-6 * radius.max(1.0);
    let faces = solid_faces(topo, result)?;
    let adjacency = AdjacencyIndex::build_from_faces(topo, &faces)?;
    for &round in &faces {
        let face = topo.face(round)?;
        let FaceSurface::Cylinder(c) = face.surface() else {
            continue;
        };
        if (c.radius() - radius).abs() > near
            || c.axis().cross(along).length() > 1e-6
            || (c.origin() - centre).cross(along).length() > near
        {
            continue;
        }
        for wire in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            for oe in topo.wire(wire)?.edges() {
                for &beside in adjacency.faces_for_edge(oe.edge()) {
                    let at = topo.vertex(topo.edge(oe.edge())?.start())?.point();
                    let Some(normal) = plane_normal(topo, beside, at) else {
                        continue;
                    };
                    if sides.iter().any(|&side| {
                        normal.dot(side) < -1.0 + 1e-9
                            && ((at - centre).dot(side) - radius).abs() <= near
                    }) {
                        return Ok(true);
                    }
                }
            }
        }
    }
    Ok(false)
}

/// The round of `edge`, a straight convex edge between two planes, run on
/// past a step at one of its ends or both. `None` where neither end is such
/// a step (see the module docs), or where the cut takes off anything but
/// the round.
///
/// # Errors
///
/// Returns an error on a failed topology lookup.
#[allow(clippy::too_many_lines)]
pub fn fillet_past_step(
    topo: &mut Topology,
    solid: SolidId,
    edge: EdgeId,
    radius: f64,
) -> Result<Option<SolidId>, OperationsError> {
    const FINE: usize = 2048;
    const PIECES: u32 = 16;
    if radius <= 0.0 || !matches!(topo.edge(edge)?.curve(), EdgeCurve::Line) {
        return Ok(None);
    }
    let faces = solid_faces(topo, solid)?;
    let adjacency = AdjacencyIndex::build_from_faces(topo, &faces)?;
    let &[f1, f2] = adjacency.faces_for_edge(edge) else {
        return Ok(None);
    };
    if !crate::blend_ops::is_convex(topo, edge, f1, f2)? {
        return Ok(None);
    }
    let (start, end) = (topo.edge(edge)?.start(), topo.edge(edge)?.end());
    let (a, b) = (topo.vertex(start)?.point(), topo.vertex(end)?.point());
    let (Some(n1), Some(n2), Ok(along)) = (
        plane_normal(topo, f1, a),
        plane_normal(topo, f2, a),
        (b - a).normalize(),
    ) else {
        return Ok(None);
    };
    // The ball's centre, a radius in from both planes, and its contacts.
    let cos = n1.dot(n2);
    if 1.0 + cos < 1e-6 || 1.0 - cos < 1e-6 {
        return Ok(None);
    }
    let centre = a - (n1 + n2) * (radius / (1.0 + cos));
    let contacts = [centre + n1 * radius, centre + n2 * radius];

    // Each end: a step the round runs on past, or a face it ends on.
    let mut steps: [Option<Beyond>; 2] = [None, None];
    let mut ends = [(along, a); 2];
    for (k, (vertex, out)) in [(start, -along), (end, along)].into_iter().enumerate() {
        for (sides, contact) in [([f1, f2], contacts[0]), ([f2, f1], contacts[1])] {
            let way = [out, contact - a];
            if let Some(beyond) = beyond_step(topo, &faces, &adjacency, vertex, sides, way)? {
                ends[k] = beyond.end;
                steps[k] = Some(beyond);
                break;
            }
        }
        if steps[k].is_none() {
            let Some((_, normal)) = end_face(topo, &faces, vertex, [f1, f2], out)? else {
                return Ok(None);
            };
            ends[k] = (normal, topo.vertex(vertex)?.point());
        }
    }
    if steps.iter().all(Option::is_none) {
        return Ok(None);
    }
    let outline: Outline = vec![
        (a, None),
        (contacts[0], None),
        (contacts[1], Some((centre, radius))),
    ];
    let ring = ring_of(&outline, along, FINE);
    // Where the line along the edge through a point of the section meets an
    // end, from the edge's start.
    let reach = |(normal, on): Side, p: Point3| normal.dot(on - p) / normal.dot(along);

    // What the round takes off: at each place along the edge its section,
    // less what lies past an end or, past a step, in front of the wall.
    let taken = |t: f64| {
        let shift = along * t;
        let mut section: Vec<Point3> = ring.iter().map(|&p| p + shift).collect();
        for &(normal, on) in &ends {
            section = clip_ring(&section, normal, on);
        }
        let gone: f64 = steps
            .iter()
            .flatten()
            .map(|Beyond { step, wall, .. }| {
                let past = clip_ring(&section, -step.0, step.1);
                ring_area(&clip_ring(&past, -wall.0, wall.1), along)
            })
            .sum();
        ring_area(&section, along) - gone
    };
    // The section comes to each end, and to each step, over a stretch.
    let stretch = |side: Side| {
        ring.iter()
            .map(|&p| reach(side, p))
            .fold([f64::INFINITY, f64::NEG_INFINITY], |[lo, hi], t| {
                [lo.min(t), hi.max(t)]
            })
    };
    let [[lo, first], [last, hi]] = ends.map(stretch);
    let mut cuts = vec![lo, first, last, hi];
    cuts.extend(steps.iter().flatten().flat_map(|past| stretch(past.step)));
    cuts.sort_by(f64::total_cmp);
    let mut expected = 0.0;
    for pair in cuts.windows(2) {
        let size = (pair[1] - pair[0]) / f64::from(PIECES);
        for k in 0..PIECES {
            let middle = pair[0] + size * (f64::from(k) + 0.5);
            for point in gauss_legendre_points(8) {
                expected += 0.5 * size * point.w * taken(middle + 0.5 * size * point.x);
            }
        }
    }

    let margin = [0, 1].map(|k: usize| {
        let square = 1.0 - ends[k].0.dot(along).abs() <= 1e-9;
        if square { 0.0 } else { 1e-2 * radius }
    });
    let back = margin[0] - lo;
    let base = section_face(topo, &outline, along, back)?;
    let tool = crate::extrude::extrude(topo, base, along, hi + margin[1] + back)?;
    let before = crate::measure::solid_volume(topo, solid, 1e-3 * radius)?;
    let options = crate::boolean::BooleanOptions {
        mesh_fallback: false,
        ..crate::boolean::BooleanOptions::default()
    };
    let cut = crate::boolean::BooleanOp::Cut;
    let result = match crate::boolean::boolean_with_options(topo, cut, solid, tool, options) {
        Ok(result) => result,
        Err(e) => {
            log::debug!("fillet past a step: the cut failed: {e}");
            return Ok(None);
        }
    };
    let removed = before - crate::measure::solid_volume(topo, result, 1e-3 * radius)?;
    if (removed - expected).abs() > 1e-4 * expected + 1e-9 * before {
        log::debug!("fillet past a step: took off {removed}, the round holds {expected}");
        return Ok(None);
    }
    if !crate::validate::validate_solid(topo, result)?.is_valid() {
        log::debug!("fillet past a step: the result is not valid");
        return Ok(None);
    }
    let pieces = crate::compound_ops::solid_pieces(topo, result)?.len();
    if pieces > 1 && pieces > crate::compound_ops::solid_pieces(topo, solid)?.len() {
        log::debug!("fillet past a step: the cut parts the solid");
        return Ok(None);
    }
    if undercuts(topo, result, (centre, along, radius), [n1, n2])? {
        log::debug!("fillet past a step: the cut goes under what stands beside the edge");
        return Ok(None);
    }
    Ok(Some(result))
}
