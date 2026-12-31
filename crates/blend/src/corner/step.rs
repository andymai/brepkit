//! Two rounds ending on either side of a low step in their outline.

use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::face::{Face, FaceId, FaceSurface};
use brepkit_topology::vertex::VertexId;

use super::{
    HOLE_CLEARANCE, contact_section_at_vertex, drop_from_outer_wire, edge_direction_away_from,
    edge_passes, holes_clear, in_outer_wire, insert_between, outer_wire_joins_at, outward_plane_of,
    replace_in_outer_wire, wire_edge_between, wire_neighbour_at, wire_run_between,
};
use crate::BlendError;
use crate::boundary_registry::BoundaryRegistry;
use crate::fillet_plan::{CornerClassification, VertexJunction};
use crate::stripe::Stripe;

/// Two rounds of one face `F` whose edges end at the two ends of a short
/// straight edge left sharp, the top of a step in the part's outline.
///
/// The step's face `W0` is a plane between the walls `WA` and `WB`. `A`
/// ends at the step's outer corner `P`, where `W0` is its end face; `B` runs
/// into `W0` at the step's inner corner `P'`. The step is lower than the
/// rounds are wide, so both contacts on `F` end past it, inside `F`. Each
/// round ends on its section by `W0`'s plane, and the step runs on up
/// between the two sections to `F`: `W0` takes the strip between them.
pub struct StepEnds {
    /// The corners `A` and `B` end at (`P` and `P'`).
    pub a: VertexId,
    pub b: VertexId,
    pub f: FaceId,
    pub w0: FaceId,
}

/// Every low step between the ends of two of `stripes`' rounds, paired with
/// the stripes ending at its corners. `stripe_of` maps a contour to its
/// stripe.
pub fn find_step_ends(
    topo: &Topology,
    stripes: &[&Stripe],
    junctions: &[VertexJunction],
    stripe_of: &dyn Fn(usize) -> Option<usize>,
) -> Vec<(StepEnds, usize, usize)> {
    let terminals: Vec<(&VertexJunction, usize)> = junctions
        .iter()
        .filter(|junction| junction.classification == CornerClassification::Terminal)
        .filter_map(|junction| {
            let &[contour] = junction.incident_contours.as_slice() else {
                return None;
            };
            Some((junction, stripe_of(contour)?))
        })
        .collect();
    let mut found = Vec::new();
    for &(ja, ia) in &terminals {
        for &(jb, ib) in &terminals {
            if ia == ib || ja.vertex == jb.vertex {
                continue;
            }
            if let Some(ends) = step_ends(topo, (ja, jb), (stripes[ia], stripes[ib])) {
                found.push((ends, ia, ib));
            }
        }
    }
    found
}

fn step_ends(
    topo: &Topology,
    (ja, jb): (&VertexJunction, &VertexJunction),
    (a, b): (&Stripe, &Stripe),
) -> Option<StepEnds> {
    // A round this near to running along the step does not end on it.
    const OBLIQUE: f64 = 0.05;
    let round = |s: &Stripe| {
        matches!(s.surface, FaceSurface::Cylinder(_) | FaceSurface::Torus(_))
            && s.sections.len() == 2
    };
    if !round(a) || !round(b) {
        return None;
    }
    ja.unselected_sharp_edges.iter().find(|&&edge| {
        jb.unselected_sharp_edges.contains(&edge)
            && topo.edge(edge).is_ok_and(|e| {
                matches!(e.curve(), EdgeCurve::Line)
                    && ((e.start() == ja.vertex && e.end() == jb.vertex)
                        || (e.end() == ja.vertex && e.start() == jb.vertex))
            })
    })?;
    let f = [a.face1, a.face2]
        .into_iter()
        .find(|&face| face == b.face1 || face == b.face2)?;
    let end_face = |junction: &VertexJunction, s: &Stripe| {
        let mut others = junction
            .face_fan
            .iter()
            .copied()
            .filter(|&face| face != s.face1 && face != s.face2);
        let only = others.next()?;
        (others.next().is_none() && junction.face_fan.len() == 3).then_some(only)
    };
    let w0 = end_face(ja, a)?;
    if end_face(jb, b)? != w0 {
        return None;
    }
    let (n, _) = outward_plane_of(topo, w0)?;
    outward_plane_of(topo, f)?;
    // `A` runs back into the part behind the step, `B` away in front of it.
    let away = |s: &Stripe, vertex: VertexId| {
        s.spine_edges()
            .iter()
            .find_map(|&edge| edge_direction_away_from(topo, topo.edge(edge).ok()?, vertex))
    };
    if n.dot(away(a, ja.vertex)?) > -OBLIQUE || n.dot(away(b, jb.vertex)?) < OBLIQUE {
        return None;
    }
    // Both contacts on `F` end past the step.
    let (p, p_prime) = (
        topo.vertex(ja.vertex).ok()?.point(),
        topo.vertex(jb.vertex).ok()?.point(),
    );
    let step = p_prime - p;
    let along = step.normalize().ok()?;
    let reach = |s: &Stripe, vertex: VertexId| {
        let section = contact_section_at_vertex(vertex, s, topo)?;
        let on_f = if s.face1 == f { section.p1 } else { section.p2 };
        Some(((on_f - p).dot(along), section.radius))
    };
    let ((reach_a, ra), (reach_b, rb)) = (reach(a, ja.vertex)?, reach(b, jb.vertex)?);
    let past = step.length() + 1e-6 * ra.max(rb).max(1.0);
    (reach_a > past && reach_b > past).then_some(StepEnds {
        a: ja.vertex,
        b: jb.vertex,
        f,
        w0,
    })
}

/// One round's end on the step's plane.
struct End {
    band: FaceId,
    wall: FaceId,
    /// The band's end curve, its contacts on `F` and on its wall, and the
    /// curve's ends on each.
    section: EdgeId,
    f_contact: EdgeId,
    v_f: VertexId,
    v_w: VertexId,
    /// The step's side edge on this wall, the piece of it past `v_w` (the
    /// edge itself where no trim cut it there), and its end on `F`.
    side: EdgeId,
    side_up: EdgeId,
    corner: VertexId,
    /// The edges the wall loses between its contact and the side edge.
    wall_run: Vec<EdgeId>,
}

/// The surgery a [`StepEnds`] takes.
struct StepPlan {
    ends: [End; 2],
    f: FaceId,
    w0: FaceId,
    f_run: Vec<EdgeId>,
    w0_run: Vec<EdgeId>,
}

/// A stripe with its band, and its two support faces as they stand.
#[derive(Clone, Copy)]
pub(super) struct Round<'a> {
    pub(super) stripe: &'a Stripe,
    pub(super) band: FaceId,
    pub(super) supports: (FaceId, FaceId),
}

fn plan_step(topo: &Topology, step: &StepEnds, w0: FaceId, rounds: [Round; 2]) -> Option<StepPlan> {
    let (n, level) = outward_plane_of(topo, w0)?;
    let to = |p: Point3| Vec3::new(p.x(), p.y(), p.z());
    let corners = [step.a, step.b];
    let p = topo.vertex(step.a).ok()?.point();
    let p_prime = topo.vertex(step.b).ok()?.point();
    let along = (p_prime - p).normalize().ok()?;
    let sections = [
        contact_section_at_vertex(step.a, rounds[0].stripe, topo)?,
        contact_section_at_vertex(step.b, rounds[1].stripe, topo)?,
    ];
    let radius = sections[0].radius.max(sections[1].radius);
    let tol = 1e-6 * radius.max(1.0);
    let (stub, v_p, v_p_prime) = wire_edge_between(topo, w0, p, p_prime, tol)?;
    let on_w0 = [v_p, v_p_prime];

    let f = if rounds[0].stripe.face1 == step.f {
        rounds[0].supports.0
    } else {
        rounds[0].supports.1
    };
    let mut ends = Vec::with_capacity(2);
    for k in 0..2 {
        let round = rounds[k];
        let (on_f, wall, at_f, at_w) = if round.stripe.face1 == step.f {
            let (on_f, wall) = round.supports;
            (on_f, wall, sections[k].p1, sections[k].p2)
        } else {
            let (wall, on_f) = round.supports;
            (on_f, wall, sections[k].p2, sections[k].p1)
        };
        let on_plane = |point: Point3| (n.dot(to(point)) - level).abs() <= tol;
        // The faces changed in place are this build's own trimmed copies.
        if on_f != f
            || f == step.f
            || [round.stripe.face1, round.stripe.face2].contains(&wall)
            || !on_plane(at_f)
            || !on_plane(at_w)
        {
            return None;
        }
        let (section, v_f, v_w) = wire_edge_between(topo, round.band, at_f, at_w, tol)?;
        let f_contact = wire_neighbour_at(topo, round.band, section, v_f)?;
        let w_contact = wire_neighbour_at(topo, round.band, section, v_w)?;
        let side = wire_neighbour_at(topo, w0, stub, on_w0[k])?;
        let cut = {
            let edge = topo.edge(side).ok()?;
            edge.start() == v_w || edge.end() == v_w
        };
        let side_up = if cut {
            wire_neighbour_at(topo, w0, side, v_w)?
        } else {
            side
        };
        if !in_outer_wire(topo, f, f_contact)
            || !in_outer_wire(topo, wall, w_contact)
            || !in_outer_wire(topo, wall, side_up)
            || !matches!(topo.edge(side_up).ok()?.curve(), EdgeCurve::Line)
            || !edge_passes(topo, side_up, at_w, tol)
        {
            return None;
        }
        let from = if cut { v_w } else { on_w0[k] };
        let wall_run = wire_run_between(topo, wall, (w_contact, v_w), (side_up, from))?;
        ends.push(End {
            band: round.band,
            wall,
            section,
            f_contact,
            v_f,
            v_w,
            side,
            side_up,
            corner: corners[k],
            wall_run,
        });
    }
    let ends: [End; 2] = ends.try_into().ok()?;
    if ends[0].wall == ends[1].wall
        || !strip_keeps_open(topo, &ends, outward_plane_of(topo, f)?, along)
    {
        return None;
    }
    // Between its two contacts `F` meets the step's plane along a line from
    // the step to the farther contact, which no hole of `F` may touch.
    let clearance = HOLE_CLEARANCE * radius.max(1.0);
    let far = (topo.vertex(ends[1].v_f).ok()?.point() - p).dot(along);
    let behind = |point: Point3| n.dot(to(point)) <= level - clearance;
    let before = |point: Point3| n.dot(to(point)) >= level + clearance;
    let beyond = |point: Point3| (point - p).dot(along) >= far + clearance;
    if !holes_clear(topo, f, &[&behind, &before, &beyond])? {
        return None;
    }
    let f_run = wire_run_between(
        topo,
        f,
        (ends[0].f_contact, ends[0].v_f),
        (ends[1].f_contact, ends[1].v_f),
    )?;
    let start = |end: &End, corner: VertexId| {
        if end.side == end.side_up {
            corner
        } else {
            end.v_w
        }
    };
    let w0_run = wire_run_between(
        topo,
        w0,
        (ends[0].side_up, start(&ends[0], v_p)),
        (ends[1].side_up, start(&ends[1], v_p_prime)),
    )?;
    Some(StepPlan {
        ends,
        f,
        w0,
        f_run,
        w0_run,
    })
}

/// Whether `B`'s end curve lies past `A`'s along the step at every depth
/// below `F` where both run, so the strip between them does not cross
/// itself. Each curve sinks steadily from `F` to its wall.
fn strip_keeps_open(
    topo: &Topology,
    ends: &[End; 2],
    (up, level): (Vec3, f64),
    along: Vec3,
) -> bool {
    const SAMPLES: u32 = 64;
    let depth = |p: Point3| level - up.dot(Vec3::new(p.x(), p.y(), p.z()));
    // The point of an end curve at a fraction of the way from `F`.
    let curve = |end: &End| {
        let edge = topo.edge(end.section).ok()?;
        let (a, b) = (
            topo.vertex(edge.start()).ok()?.point(),
            topo.vertex(edge.end()).ok()?.point(),
        );
        let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
        let (t0, t1) = if edge.start() == end.v_f {
            (t0, t1)
        } else {
            (t1, t0)
        };
        let shape = edge.curve().clone();
        Some(move |s: f64| shape.evaluate_with_endpoints(t0 + (t1 - t0) * s, a, b))
    };
    let (Some(a), Some(b)) = (curve(&ends[0]), curve(&ends[1])) else {
        return false;
    };
    let deepest = depth(a(1.0)).min(depth(b(1.0)));
    let at_depth = |c: &dyn Fn(f64) -> Point3, wanted: f64| {
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if depth(c(mid)) < wanted {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        c(0.5 * (lo + hi))
    };
    (0..=SAMPLES).all(|k| {
        let wanted = deepest * f64::from(k) / f64::from(SAMPLES);
        (at_depth(&b, wanted) - at_depth(&a, wanted)).dot(along) > super::TOL
    })
}

/// Build the low step `step` between two rounds' ends (see [`StepEnds`]),
/// and return the face that now stands for the step's face `w0`; `None`
/// where the rounds' ends do not leave the step a strip.
pub(super) fn apply_step(
    topo: &mut Topology,
    step: &StepEnds,
    w0: FaceId,
    rounds: [Round; 2],
    registry: &mut BoundaryRegistry,
) -> Result<Option<FaceId>, BlendError> {
    let Some(plan) = plan_step(topo, step, w0, rounds) else {
        return Ok(None);
    };
    let top = topo.add_edge(Edge::new(
        plan.ends[0].v_f,
        plan.ends[1].v_f,
        EdgeCurve::Line,
    ));
    drop_from_outer_wire(topo, plan.f, &plan.f_run)?;
    insert_between(
        topo,
        plan.f,
        (plan.ends[0].f_contact, plan.ends[1].f_contact),
        top,
    )?;
    let copy = {
        let face = topo.face(plan.w0)?;
        let (outer, inner) = (face.outer_wire(), face.inner_wires().to_vec());
        let surface = face.surface().clone();
        if face.is_reversed() {
            Face::new_reversed(outer, inner, surface)
        } else {
            Face::new(outer, inner, surface)
        }
    };
    let w0 = topo.add_face(copy);
    // Edges the step's face shares with another round's end keep their
    // registered owner on the face that now stands for it.
    registry.rebind_owner_face(plan.w0, w0);
    drop_from_outer_wire(topo, w0, &plan.w0_run)?;
    let mut sides = [plan.ends[0].side_up, plan.ends[1].side_up];
    for (end, side_up) in plan.ends.iter().zip(&mut sides) {
        drop_from_outer_wire(topo, end.wall, &end.wall_run)?;
        if end.side == end.side_up {
            // The side edge may be the input's, which keeps its ends: the
            // faces take a piece of their own.
            let fail = || BlendError::CornerFailure { vertex: end.corner };
            let (start, finish) = {
                let edge = topo.edge(end.side)?;
                (edge.start(), edge.end())
            };
            if start == finish {
                return Err(fail());
            }
            let on_w0 = |vertex: VertexId| {
                topo.vertex(vertex)
                    .and_then(|v| Ok((v.point() - topo.vertex(end.corner)?.point()).length()))
            };
            let piece = if start == end.corner || on_w0(start)? < on_w0(finish)? {
                Edge::new(end.v_w, finish, EdgeCurve::Line)
            } else {
                Edge::new(start, end.v_w, EdgeCurve::Line)
            };
            *side_up = topo.add_edge(piece);
            replace_in_outer_wire(topo, end.wall, end.side, &[(*side_up, true)])?;
            replace_in_outer_wire(topo, w0, end.side, &[(*side_up, true)])?;
        }
    }
    // The step's outline runs up one side, round the strip, and down the
    // other: three edges between the sides, put in one after the other.
    insert_chain(
        topo,
        w0,
        (sides[0], sides[1]),
        [plan.ends[0].section, top, plan.ends[1].section],
        plan.ends[0].v_w,
    )?;
    let v_f = [plan.ends[0].v_f, plan.ends[1].v_f];
    let v_w = [plan.ends[0].v_w, plan.ends[1].v_w];
    for (face, vertices) in [
        (plan.f, &v_f[..]),
        (w0, &[v_f[0], v_f[1], v_w[0], v_w[1]][..]),
        (plan.ends[0].wall, &v_w[..1]),
        (plan.ends[1].wall, &v_w[1..]),
        (plan.ends[0].band, &[v_f[0], v_w[0]][..]),
        (plan.ends[1].band, &[v_f[1], v_w[1]][..]),
    ] {
        for &vertex in vertices {
            if !outer_wire_joins_at(topo, face, vertex)? {
                return Err(BlendError::CornerFailure { vertex: step.a });
            }
        }
    }
    for edge in plan
        .ends
        .iter()
        .flat_map(|end| end.wall_run.iter().copied().chain([end.section]))
        .chain(plan.f_run.iter().copied())
        .chain(plan.w0_run.iter().copied())
    {
        if let Some(handle) = registry.handle_for_edge(edge) {
            registry.retire(handle);
        }
    }
    Ok(Some(w0))
}

/// Put `chain`, running from `from`, into `face`'s outer wire between the
/// neighbouring edges `sides`, the first of which ends at `from`.
fn insert_chain(
    topo: &mut Topology,
    face: FaceId,
    sides: (EdgeId, EdgeId),
    chain: [EdgeId; 3],
    from: VertexId,
) -> Result<(), BlendError> {
    use brepkit_topology::wire::{OrientedEdge, Wire};
    let fail = || BlendError::TrimmingFailure { face };
    let edges = topo.wire(topo.face(face)?.outer_wire())?.edges().to_vec();
    let count = edges.len();
    let at = |edge: EdgeId| {
        edges
            .iter()
            .position(|oe| oe.edge() == edge)
            .ok_or_else(fail)
    };
    let (i, j) = (at(sides.0)?, at(sides.1)?);
    let first = edges[i];
    let runs_on = first.oriented_end(topo.edge(first.edge())?) == from;
    let mut run = Vec::with_capacity(3);
    let mut vertex = from;
    for edge in chain {
        let data = topo.edge(edge)?;
        let forward = data.start() == vertex;
        vertex = if forward { data.end() } else { data.start() };
        run.push(OrientedEdge::new(edge, forward == runs_on));
    }
    // The wire runs from the first side to the second, or the other way.
    let after = if runs_on { i } else { j };
    if (after + 1) % count != if runs_on { j } else { i } {
        return Err(fail());
    }
    if !runs_on {
        run.reverse();
    }
    let mut out = edges;
    out.splice((after + 1)..=after, run);
    let wire = topo.add_wire(Wire::new(out, true)?);
    topo.face_mut(face)?.set_outer_wire(wire);
    Ok(())
}
