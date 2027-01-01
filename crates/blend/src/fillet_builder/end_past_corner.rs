//! A walked round whose end runs past the far end of its cap's corner edge.
//!
//! A round's end notches its cap between the cap's two edges at the spine's
//! end, where the contacts end. A corner edge shorter than the round is wide
//! ends inside the notch, at a vertex the round takes off. The side face runs
//! on along its next edge, which bounds either the same cap (its seam, or a
//! split of the edge, meets it at the vertex) or a second one, across an edge
//! that leaves the vertex. The contact then ends on that next edge, and the
//! round's end crosses the edge or seam leaving the vertex: the end is two
//! curves, one on each side of it, and that edge is cut back to them, or run
//! on to them where the caps are walls the round runs into.

use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::face::{Face, FaceId, FaceSurface};
use brepkit_topology::vertex::{Vertex, VertexId};
use brepkit_topology::wire::{OrientedEdge, Wire, WireId};

use super::{RunOnCap, band_meets_run_on_cap, contact_end_at, run_on_cap};
use crate::BlendError;
use crate::stripe::Stripe;
use crate::trimmer::edge_curve_for_span;

/// A round's end that runs past its cap's corner edge.
#[derive(Debug, Clone, Copy)]
pub(super) struct PastCorner {
    /// The spine's end.
    pub(super) corner: VertexId,
    /// The cap at the spine's end.
    pub(super) cap: FaceId,
    /// The face the passing contact ends on: a second cap, or `cap` itself.
    pub(super) next: FaceId,
    /// The far end of the corner edge the contact runs past.
    pub(super) turn: VertexId,
    /// The side face's edge past `turn`, which the contact ends on.
    pub(super) edge: EdgeId,
    /// The edge leaving `turn` between the caps, or `cap`'s own seam there.
    pub(super) spur: Option<EdgeId>,
    /// Which contact runs past (0 or 1).
    pub(super) side: usize,
}

/// The edges of `face`'s wires that end at `vertex`, once for each use.
fn edges_at(topo: &Topology, face: FaceId, vertex: VertexId) -> Result<Vec<EdgeId>, BlendError> {
    let face = topo.face(face)?;
    let mut found = Vec::new();
    for wire in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        for oriented in topo.wire(wire)?.edges() {
            let edge = topo.edge(oriented.edge())?;
            if edge.start() == vertex || edge.end() == vertex {
                found.push(oriented.edge());
            }
        }
    }
    Ok(found)
}

/// Where the contact on `side_face` (the round's contact `side`) goes on past
/// the corner edge of `cap` at `corner`: the next edge of the side face, and
/// the face past it. `faces` are the part's. `None` where the far end of the
/// corner edge is not where just these faces meet.
pub(super) fn past_corner(
    topo: &Topology,
    faces: &[FaceId],
    (cap, corner): (FaceId, VertexId),
    corner_edges: &[EdgeId],
    (side_face, side): (FaceId, usize),
) -> Result<Option<PastCorner>, BlendError> {
    let on_side = edges_at(topo, side_face, corner)?;
    let mut shared = corner_edges.iter().filter(|edge| on_side.contains(edge));
    let (Some(&first), None) = (shared.next(), shared.next()) else {
        return Ok(None);
    };
    let turn = {
        let edge = topo.edge(first)?;
        if edge.start() == corner {
            edge.end()
        } else {
            edge.start()
        }
    };
    let &[a, b] = edges_at(topo, side_face, turn)?.as_slice() else {
        return Ok(None);
    };
    let edge = match (a == first, b == first) {
        (true, false) => b,
        (false, true) => a,
        _ => return Ok(None),
    };
    let mut next = None;
    let mut others: Vec<(FaceId, Vec<EdgeId>)> = Vec::new();
    for &face in faces {
        if face == side_face {
            continue;
        }
        let here = edges_at(topo, face, turn)?;
        if here.is_empty() {
            continue;
        }
        if here.contains(&edge) && next.replace(face).is_some() {
            return Ok(None);
        }
        others.push((face, here));
    }
    let Some(next) = next else {
        return Ok(None);
    };
    let leaving = |face: FaceId| -> Vec<EdgeId> {
        others
            .iter()
            .filter(|(at, _)| *at == face)
            .flat_map(|(_, edges)| edges.iter().copied())
            .filter(|&at| at != first && at != edge)
            .collect()
    };
    let spur = if next == cap {
        match (others.len(), leaving(cap).as_slice()) {
            (1, []) => None,
            (1, &[out, back]) if out == back => Some(out),
            _ => return Ok(None),
        }
    } else {
        match (
            others.len(),
            leaving(cap).as_slice(),
            leaving(next).as_slice(),
        ) {
            (2, &[one], &[two]) if one == two => Some(one),
            _ => return Ok(None),
        }
    };
    if spur.is_some_and(|spur| topo.edge(spur).is_ok_and(|e| e.start() == e.end())) {
        return Ok(None);
    }
    Ok(Some(PastCorner {
        corner,
        cap,
        next,
        turn,
        edge,
        spur,
        side,
    }))
}

/// Where `curve` first meets `band`, from the parameter `from` towards `to`
/// and no farther than `reach` from its start there: its parameter and point.
fn first_meeting(
    band: &FaceSurface,
    curve: &dyn Fn(f64) -> Point3,
    (from, to): (f64, f64),
    (reach, tol): (f64, f64),
) -> Option<(f64, Point3)> {
    const SAMPLES: u32 = 400;
    let read = |t: f64| {
        let point = curve(t);
        let (u, v) = band.project_point(point)?;
        let gap = point - band.evaluate(u, v)?;
        Some((gap.dot(band.normal(u, v)), gap.length()))
    };
    let start = curve(from);
    let begin = read(from)?.0;
    // The spur may be far longer than the round is wide: the samples crowd
    // towards its start.
    let mut before = from;
    for k in 1..=SAMPLES {
        let t = from + (to - from) * (f64::from(k) / f64::from(SAMPLES)).powi(3);
        if (curve(t) - start).length() > reach {
            return None;
        }
        if read(t)?.0 * begin > 0.0 {
            before = t;
            continue;
        }
        let mut after = t;
        for _ in 0..100 {
            let middle = f64::midpoint(before, after);
            if read(middle)?.0 * begin > 0.0 {
                before = middle;
            } else {
                after = middle;
            }
        }
        let t = f64::midpoint(before, after);
        // Off the band's own patch the offset changes sign without meeting it.
        return (read(t)?.1 <= tol).then(|| (t, curve(t)));
    }
    None
}

/// The line of `surface` along which one of its parameters is `at`: `u` with
/// `along_v`, else `v`.
fn parameter_line(
    surface: &NurbsSurface,
    at: f64,
    along_v: bool,
) -> Result<NurbsCurve, BlendError> {
    use brepkit_math::nurbs::basis::{basis_funs, find_span};
    let (points, weights) = (surface.control_points(), surface.weights());
    let (rows, columns) = (points.len(), points.first().map_or(0, Vec::len));
    let (degree, knots, count, other, other_knots, others) = if along_v {
        (
            surface.degree_u(),
            surface.knots_u(),
            rows,
            surface.degree_v(),
            surface.knots_v(),
            columns,
        )
    } else {
        (
            surface.degree_v(),
            surface.knots_v(),
            columns,
            surface.degree_u(),
            surface.knots_u(),
            rows,
        )
    };
    let span = find_span(count, degree, at, knots);
    let basis = basis_funs(span, at, degree, knots);
    let mut line = Vec::with_capacity(others);
    let mut line_weights = Vec::with_capacity(others);
    for k in 0..others {
        let mut sum = Vec3::new(0.0, 0.0, 0.0);
        let mut weight = 0.0;
        for (j, share) in basis.iter().enumerate() {
            let i = span - degree + j;
            let (row, column) = if along_v { (i, k) } else { (k, i) };
            let w = share * weights[row][column];
            let p = points[row][column];
            sum += Vec3::new(p.x(), p.y(), p.z()) * w;
            weight += w;
        }
        line.push(Point3::new(
            sum.x() / weight,
            sum.y() / weight,
            sum.z() / weight,
        ));
        line_weights.push(weight);
    }
    Ok(NurbsCurve::new(
        other,
        other_knots.to_vec(),
        line,
        line_weights,
    )?)
}

/// The spur `curve`, from `turn` to `far`, as a parameter line of `surface`
/// running on past `turn`: the line and its parameters at `turn` and `far`.
/// `None` where the spur is not such a line, within `slack` (a file's edge
/// strays from its surfaces' own), or its far end not on it, within `tol`.
fn as_parameter_line(
    surface: &FaceSurface,
    curve: &dyn Fn(f64) -> Point3,
    (slack, tol): (f64, f64),
) -> Result<Option<(NurbsCurve, f64, f64)>, BlendError> {
    const SAMPLES: u32 = 32;
    let FaceSurface::Nurbs(patch) = surface else {
        return Ok(None);
    };
    let (Some(near), Some(middle), Some(far)) = (
        surface.project_point(curve(0.0)),
        surface.project_point(curve(0.5)),
        surface.project_point(curve(1.0)),
    ) else {
        return Ok(None);
    };
    for along_v in [true, false] {
        let (at, from, to) = if along_v {
            (middle.0, near.1, far.1)
        } else {
            (middle.1, near.0, far.0)
        };
        let line = parameter_line(patch, at, along_v)?;
        let on = |p: Point3, tol: f64| {
            brepkit_math::nurbs::projection::project_point_to_curve(&line, p, 1e-12)
                .is_ok_and(|found| found.distance <= tol)
        };
        if (from - to).abs() > 0.0
            && on(curve(1.0), tol)
            && (0..=SAMPLES).all(|k| on(curve(f64::from(k) / f64::from(SAMPLES)), slack))
        {
            return Ok(Some((line, from, to)));
        }
    }
    Ok(None)
}

/// Where the spur of `past` ends on the band: the point, and the spur's edge
/// from there, `crossing` standing for its end at the turn. The round may take
/// the spur's start off, or the spur may run on past the turn to the round
/// (where the caps are walls the round runs into), along its own curve or
/// along the parameter line of a cap it lies on.
fn spur_to_band(
    topo: &Topology,
    band: &FaceSurface,
    past: &PastCorner,
    spur: EdgeId,
    radius: f64,
) -> Result<Option<(Point3, EdgeCurve)>, BlendError> {
    let limits = (4.0 * radius, 1e-6 * radius.max(1.0));
    let edge = topo.edge(spur)?;
    let (a, b) = (
        topo.vertex(edge.start())?.point(),
        topo.vertex(edge.end())?.point(),
    );
    let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
    let leads = edge.start() == past.turn;
    let (turn, far) = if leads { (t0, t1) } else { (t1, t0) };
    let own = |t: f64| edge.curve().evaluate_with_endpoints(t, a, b);
    // The spur's piece from `t` to its far end, along its own sense.
    let piece = |curve: &EdgeCurve, t: f64, far: f64| {
        if leads {
            edge_curve_for_span(curve, t, far)
        } else {
            edge_curve_for_span(curve, far, t)
        }
    };
    let back = match edge.curve() {
        EdgeCurve::NurbsCurve(curve) => {
            let (d0, d1) = curve.domain();
            if far > turn { d0 } else { d1 }
        }
        EdgeCurve::Line => turn - (far - turn) * limits.0 / (b - a).length().max(limits.1),
        EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => {
            turn - (far - turn).signum() * 0.5 * (std::f64::consts::TAU - (far - turn).abs())
        }
    };
    let start = own(turn);
    let nearest = [far, back]
        .into_iter()
        .filter_map(|to| first_meeting(band, &own, (turn, to), limits))
        .min_by(|(_, p), (_, q)| (*p - start).length().total_cmp(&(*q - start).length()));
    if let Some((t, point)) = nearest {
        return Ok(Some((point, piece(edge.curve(), t, far)?)));
    }
    let along = |s: f64| own(turn + (far - turn) * s);
    for cap in [past.cap, past.next] {
        let surface = topo.face(cap)?.surface();
        let Some((line, turn, far)) =
            as_parameter_line(surface, &along, (1e-4 * radius, limits.1))?
        else {
            continue;
        };
        let (d0, d1) = line.domain();
        let back = if far > turn { d0 } else { d1 };
        let at = |t: f64| line.evaluate(t);
        if let Some((t, point)) = first_meeting(band, &at, (turn, back), limits) {
            return Ok(Some((point, piece(&EdgeCurve::NurbsCurve(line), t, far)?)));
        }
    }
    Ok(None)
}

/// `face` with its wires' runs put in: each `(from, to, count, new)` replaces
/// the `count` edges from vertex `from` to `to`, whichever way the wire runs,
/// by the edge `new` from the one to the other. `swap` names an edge and what
/// takes its place, running the same way.
fn respliced(
    topo: &mut Topology,
    face: FaceId,
    runs: &[(VertexId, VertexId, usize, EdgeId)],
    swap: Option<(EdgeId, EdgeId)>,
) -> Result<FaceId, BlendError> {
    let fail = || BlendError::TrimmingFailure { face };
    let (outer, inner, surface, reversed) = {
        let data = topo.face(face)?;
        (
            data.outer_wire(),
            data.inner_wires().to_vec(),
            data.surface().clone(),
            data.is_reversed(),
        )
    };
    let mut wires: Vec<Vec<OrientedEdge>> = std::iter::once(outer)
        .chain(inner)
        .map(|wire| topo.wire(wire).map(|wire| wire.edges().to_vec()))
        .collect::<Result<_, _>>()?;
    for &(from, to, count, new) in runs {
        let mut done = false;
        for edges in &mut wires {
            let total = edges.len();
            if total <= count {
                continue;
            }
            let ends = |oriented: &OrientedEdge| -> Result<(VertexId, VertexId), BlendError> {
                let edge = topo.edge(oriented.edge())?;
                Ok((oriented.oriented_start(edge), oriented.oriented_end(edge)))
            };
            for at in 0..total {
                let start = ends(&edges[at])?.0;
                let end = ends(&edges[(at + count - 1) % total])?.1;
                let forward = (start, end) == (from, to);
                if !forward && (start, end) != (to, from) {
                    continue;
                }
                edges.rotate_left(at);
                edges.splice(..count, [OrientedEdge::new(new, forward)]);
                done = true;
                break;
            }
            if done {
                break;
            }
        }
        if !done {
            return Err(fail());
        }
    }
    if let Some((old, new)) = swap {
        for oriented in wires.iter_mut().flatten() {
            if oriented.edge() == old {
                *oriented = OrientedEdge::new(new, oriented.is_forward());
            }
        }
    }
    let mut rebuilt: Vec<WireId> = Vec::with_capacity(wires.len());
    for edges in wires {
        for (k, oriented) in edges.iter().enumerate() {
            let next = &edges[(k + 1) % edges.len()];
            let end = oriented.oriented_end(topo.edge(oriented.edge())?);
            if end != next.oriented_start(topo.edge(next.edge())?) {
                return Err(fail());
            }
        }
        rebuilt.push(topo.add_wire(Wire::new(edges, true)?));
    }
    let outer = rebuilt.remove(0);
    Ok(topo.add_face(if reversed {
        Face::new_reversed(outer, rebuilt, surface)
    } else {
        Face::new(outer, rebuilt, surface)
    }))
}

/// Ends the band `band` of `stripe`, left open at its end `end`, on the two
/// caps of `past`, and cuts the caps back to it. `current` gives the face
/// that stands for one of the part's. Returns each cap with the face that
/// now stands for it.
pub(super) fn end_on_caps(
    topo: &mut Topology,
    stripe: &Stripe,
    band: FaceId,
    end: usize,
    past: &PastCorner,
    current: &dyn Fn(FaceId) -> FaceId,
) -> Result<Vec<(FaceId, FaceId)>, BlendError> {
    let fail = || BlendError::CornerFailure {
        vertex: past.corner,
    };
    let section = if end == 0 {
        stripe.sections.first()
    } else {
        stripe.sections.last()
    }
    .ok_or_else(fail)?;
    let contact_ends = [
        contact_end_at(&stripe.contact1, section.p1).0,
        contact_end_at(&stripe.contact2, section.p2).0,
    ];
    let tol = 1e-6 * section.radius.max(1.0);

    // The gap the band's wire was left with at this end.
    let mut edges = topo.wire(topo.face(band)?.outer_wire())?.edges().to_vec();
    let mut gap = None;
    for k in 0..edges.len() {
        let next = &edges[(k + 1) % edges.len()];
        let from = edges[k].oriented_end(topo.edge(edges[k].edge())?);
        let to = next.oriented_start(topo.edge(next.edge())?);
        let (p, q) = (topo.vertex(from)?.point(), topo.vertex(to)?.point());
        let near = |a: Point3, b: Point3| (p - a).length() <= tol && (q - b).length() <= tol;
        if from != to
            && (near(contact_ends[0], contact_ends[1]) || near(contact_ends[1], contact_ends[0]))
        {
            gap = Some((k + 1, from, to, near(contact_ends[0], contact_ends[1])));
        }
    }
    let (slot, from, to, first_leads) = gap.ok_or_else(fail)?;
    // `on_cap` is where the contact that stays on the cap ends, `beyond`
    // where the other one does.
    let passing_leads = first_leads == (past.side == 0);
    let (on_cap, beyond) = if passing_leads {
        (to, from)
    } else {
        (from, to)
    };
    let (on_cap_at, beyond_at) = (topo.vertex(on_cap)?.point(), topo.vertex(beyond)?.point());
    let curve_on = |topo: &Topology, cap: RunOnCap, a: Point3, b: Point3| {
        band_meets_run_on_cap(topo, &stripe.surface, cap, a, b)?.ok_or_else(|| {
            BlendError::PlanningFailure {
                reason: "the round's end past its cap's corner cannot be traced".to_owned(),
            }
        })
    };
    let (cap_face, next_face) = (current(past.cap), current(past.next));

    let Some(spur) = past.spur else {
        let curve = curve_on(topo, run_on_cap(topo, past.cap)?, on_cap_at, beyond_at)?;
        let whole = topo.add_edge(Edge::new(on_cap, beyond, curve));
        edges.insert(slot, OrientedEdge::new(whole, !passing_leads));
        let wire = topo.add_wire(Wire::new(edges, true)?);
        topo.face_mut(band)?.set_outer_wire(wire);
        let cap = respliced(topo, cap_face, &[(on_cap, beyond, 3, whole)], None)?;
        return Ok(vec![(past.cap, cap)]);
    };

    let (point, kept) =
        spur_to_band(topo, &stripe.surface, past, spur, section.radius)?.ok_or_else(fail)?;
    let on_first = curve_on(topo, run_on_cap(topo, past.cap)?, on_cap_at, point)?;
    let on_next = curve_on(topo, run_on_cap(topo, past.next)?, point, beyond_at)?;
    let crossing = topo.add_vertex(Vertex::new(point, tol));
    let kept = {
        let old = topo.edge(spur)?;
        if old.start() == past.turn {
            Edge::new(crossing, old.end(), kept)
        } else {
            Edge::new(old.start(), crossing, kept)
        }
    };
    let kept = topo.add_edge(kept);
    let first = topo.add_edge(Edge::new(on_cap, crossing, on_first));
    let second = topo.add_edge(Edge::new(crossing, beyond, on_next));
    let run = if passing_leads {
        [
            OrientedEdge::new(second, false),
            OrientedEdge::new(first, false),
        ]
    } else {
        [
            OrientedEdge::new(first, true),
            OrientedEdge::new(second, true),
        ]
    };
    edges.splice(slot..slot, run);
    let wire = topo.add_wire(Wire::new(edges, true)?);
    topo.face_mut(band)?.set_outer_wire(wire);

    let on_first = (on_cap, past.turn, 2, first);
    let on_next = (past.turn, beyond, 1, second);
    let swap = Some((spur, kept));
    if past.next == past.cap {
        let cap = respliced(topo, cap_face, &[on_first, on_next], swap)?;
        return Ok(vec![(past.cap, cap)]);
    }
    let cap = respliced(topo, cap_face, &[on_first], swap)?;
    let next = respliced(topo, next_face, &[on_next], swap)?;
    Ok(vec![(past.cap, cap), (past.next, next)])
}
