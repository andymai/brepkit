//! Where a round's ball, rolling along a wall, leaves the face it rests on
//! for the face beyond a convex crease.
//!
//! A round between a wall and a face `S` takes `S` as an unbounded surface.
//! Where `S` narrows (a strip along the wall that runs out to a point), its
//! contact runs off `S` over a crease `E` into the face `G` beyond. Where
//! `E` is convex the roof the ball rests under is the lower of `S` and `G`,
//! and the ball rests on whichever is deeper: from the section where the
//! ball on the wall and `S` first touches `G` it rests on the wall and `G`.
//! That section's ball touches all three faces: it is found here.

use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeId;
use brepkit_topology::face::FaceId;

use crate::BlendError;
use crate::stripe::Stripe;

use super::tangent_hand_over::foot;

/// Centres taken between two sections when looking for the switch.
const STEPS: usize = 64;

/// The ball touching the wall, the face the round leaves and the face it
/// moves on to.
#[derive(Debug, Clone, Copy)]
pub(super) struct Switch {
    /// The face the ball keeps touching.
    pub wall: FaceId,
    /// The face the round leaves.
    pub from: FaceId,
    /// The face the round moves on to.
    pub to: FaceId,
    /// The crease between `from` and `to`.
    pub crease: EdgeId,
    /// The ball's centre.
    pub centre: Point3,
    /// Its contact on the wall.
    pub on_wall: Point3,
    /// Its contact on `from`.
    pub on_from: Point3,
    /// Its contact on `to`.
    pub on_to: Point3,
    /// Where along the stripe (the sections' `t`) the switch is.
    pub t: f64,
    /// Whether the ball rests on `to` past the switch (higher `t`); else
    /// before it.
    pub to_after: bool,
}

/// How far `p` lies inside `face`'s surface (along its inward normal), the
/// foot and the face's outward normal there.
fn depth(
    topo: &Topology,
    face: FaceId,
    p: Point3,
) -> Result<Option<(f64, Point3, Vec3)>, BlendError> {
    Ok(foot(topo, face, p)?.map(|(at, _, n)| ((at - p).dot(n), at, n)))
}

/// Whether the crease `edge` between `s` and `g` is convex: `g` falls below
/// `s`'s tangent plane beside it. `on_s` is a point on `s`'s side of the
/// crease (the round's own edge, which `s` bounds).
fn convex(
    topo: &Topology,
    edge: EdgeId,
    s: FaceId,
    g: FaceId,
    on_s: Point3,
) -> Result<bool, BlendError> {
    let e = topo.edge(edge)?;
    let (a, b) = (
        topo.vertex(e.start())?.point(),
        topo.vertex(e.end())?.point(),
    );
    let (t0, t1) = e.curve().domain_with_endpoints(a, b);
    let mid = e.curve().evaluate_with_endpoints(0.5 * (t0 + t1), a, b);
    let Ok(tangent) = e
        .curve()
        .tangent_with_endpoints(0.5 * (t0 + t1), a, b)
        .normalize()
    else {
        return Ok(false);
    };
    let Some((_, _, ns)) = foot(topo, s, mid)? else {
        return Ok(false);
    };
    // Across the crease, away from `s`: into `g`.
    let toward_s = on_s - mid;
    let toward_s = toward_s - tangent * toward_s.dot(tangent);
    let Ok(toward_s) = toward_s.normalize() else {
        return Ok(false);
    };
    let h = 1e-3 * (b - a).length().max(1.0);
    let Some((on_g, _, ng)) = foot(topo, g, mid - toward_s * h)? else {
        return Ok(false);
    };
    Ok(ns.dot(ng) < 1.0 - 1e-9 && (on_g - mid).dot(ns) < 0.0)
}

/// The first switch along `stripe`'s spine, of either side, if its contact
/// leaves its face over a convex crease. `radius` is the round's.
///
/// # Errors
///
/// Topology lookups.
pub(super) fn find_switch(
    topo: &Topology,
    adjacency: &brepkit_topology::adjacency::AdjacencyIndex,
    stripe: &Stripe,
    radius: f64,
) -> Result<Option<Switch>, BlendError> {
    let mut sections = stripe.sections.clone();
    sections.sort_by(|a, b| a.t.total_cmp(&b.t));
    if sections.len() < 2 {
        return Ok(None);
    }
    let spine_edges = stripe.spine_edges();
    // A point of the round's own edge: on the side of any crease of either
    // face that the face bounds the round from.
    let on_from_side = {
        let e = topo.edge(spine_edges[0])?;
        let (a, b) = (
            topo.vertex(e.start())?.point(),
            topo.vertex(e.end())?.point(),
        );
        let (t0, t1) = e.curve().domain_with_endpoints(a, b);
        e.curve().evaluate_with_endpoints(0.5 * (t0 + t1), a, b)
    };
    let mut ends = Vec::new();
    for &e in spine_edges {
        let e = topo.edge(e)?;
        ends.extend([e.start(), e.end()]);
    }
    let mut best: Option<Switch> = None;
    for (from, wall) in [(stripe.face1, stripe.face2), (stripe.face2, stripe.face1)] {
        for crease in brepkit_topology::explorer::face_edges(topo, from)? {
            if spine_edges.contains(&crease) {
                continue;
            }
            let Some(&to) = adjacency
                .faces_for_edge(crease)
                .iter()
                .find(|&&f| f != from)
            else {
                continue;
            };
            // A crease at an end of the round where `to` meets the wall
            // along an edge is that corner's (`to` is the next round's
            // wall, or the end cap), not a switch.
            let ce = topo.edge(crease)?;
            let at_end = [ce.start(), ce.end()]
                .into_iter()
                .filter(|v| ends.contains(v));
            let mut corner = false;
            for v in at_end {
                for e in brepkit_topology::explorer::face_edges(topo, to)? {
                    let ed = topo.edge(e)?;
                    if (ed.start() == v || ed.end() == v)
                        && adjacency.faces_for_edge(e).contains(&wall)
                    {
                        corner = true;
                    }
                }
            }
            if corner {
                continue;
            }
            if to == wall || !convex(topo, crease, from, to, on_from_side)? {
                continue;
            }
            // The centres along the stripe, and how far each stands inside
            // `to`'s surface past the radius: below zero the ball pokes
            // through `to`.
            let along = |i: usize, k: usize| -> (f64, Point3) {
                #[allow(clippy::cast_precision_loss)]
                let f = k as f64 / STEPS as f64;
                let (a, b) = (&sections[i], &sections[i + 1]);
                (a.t + (b.t - a.t) * f, a.center + (b.center - a.center) * f)
            };
            let mut last: Option<(f64, Point3, f64)> = None;
            'sections: for i in 0..sections.len() - 1 {
                for k in 0..=STEPS {
                    let (t, c) = along(i, k);
                    let Some((d, at, _)) = depth(topo, to, c)? else {
                        continue;
                    };
                    // Only `to`'s own neighbourhood: its foot near the crease.
                    if crease_distance(topo, crease, at)? > 4.0 * radius {
                        last = None;
                        continue;
                    }
                    let g = d - radius;
                    if let Some((t0, c0, g0)) = last
                        && (g0 >= 0.0) != (g >= 0.0)
                    {
                        {
                            let f = g0 / (g0 - g);
                            let guess = c0 + (c - c0) * f;
                            let t = t0 + (t - t0) * f;
                            if let Some(found) = three_contact(topo, wall, from, to, guess, radius)?
                            {
                                let switch = Switch {
                                    wall,
                                    from,
                                    to,
                                    crease,
                                    centre: found.0,
                                    on_wall: found.1,
                                    on_from: found.2,
                                    on_to: found.3,
                                    t,
                                    to_after: g < 0.0,
                                };
                                log::debug!("support switch: {switch:?}");
                                if best.is_none_or(|b| t < b.t) {
                                    best = Some(switch);
                                }
                            }
                            break 'sections;
                        }
                    }
                    last = Some((t, c, g));
                }
            }
        }
    }
    Ok(best)
}

/// How far `p` lies from the edge's curve (sampled).
fn crease_distance(topo: &Topology, edge: EdgeId, p: Point3) -> Result<f64, BlendError> {
    let e = topo.edge(edge)?;
    let (a, b) = (
        topo.vertex(e.start())?.point(),
        topo.vertex(e.end())?.point(),
    );
    let (t0, t1) = e.curve().domain_with_endpoints(a, b);
    let mut best = f64::INFINITY;
    for k in 0..=128 {
        let t = t0 + (t1 - t0) * f64::from(k) / 128.0;
        best = best.min((e.curve().evaluate_with_endpoints(t, a, b) - p).length());
    }
    Ok(best)
}

/// The ball of `radius` inside three faces' surfaces, touching each, near
/// `guess`: its centre and its contacts on `a`, `b` and `c`.
fn three_contact(
    topo: &Topology,
    a: FaceId,
    b: FaceId,
    c: FaceId,
    guess: Point3,
    radius: f64,
) -> Result<Option<(Point3, Point3, Point3, Point3)>, BlendError> {
    let mut x = guess;
    for _ in 0..50 {
        let (Some(da), Some(db), Some(dc)) =
            (depth(topo, a, x)?, depth(topo, b, x)?, depth(topo, c, x)?)
        else {
            return Ok(None);
        };
        let f = [da.0 - radius, db.0 - radius, dc.0 - radius];
        if f.iter().all(|v| v.abs() <= 1e-10 * radius.max(1.0)) {
            // A foot at the edge of a face's patch is no contact: the depth
            // along the normal there is the radius, the distance is more.
            let touches = |at: Point3| ((at - x).length() - radius).abs() <= 1e-6 * radius.max(1.0);
            let on = [da.1, db.1, dc.1];
            return Ok(on.into_iter().all(touches).then_some((x, da.1, db.1, dc.1)));
        }
        // d(depth)/dx = -n (the outward normal): rows -n_a, -n_b, -n_c.
        let rows = [-da.2, -db.2, -dc.2];
        let Some(step) = solve3(rows, f) else {
            return Ok(None);
        };
        x = x - step;
    }
    Ok(None)
}

/// Solve `rows * x = rhs` for a 3 x 3 system by Cramer's rule.
fn solve3(rows: [Vec3; 3], rhs: [f64; 3]) -> Option<Vec3> {
    let det = rows[0].dot(rows[1].cross(rows[2]));
    if det.abs() < 1e-14 {
        return None;
    }
    // Columns of the inverse are the rows' pairwise crosses over det.
    let c0 = rows[1].cross(rows[2]);
    let c1 = rows[2].cross(rows[0]);
    let c2 = rows[0].cross(rows[1]);
    Some((c0 * rhs[0] + c1 * rhs[1] + c2 * rhs[2]) * (1.0 / det))
}

/// What the faces closing a switch's junction are built from.
#[derive(Debug, Clone, Copy)]
struct Junction {
    /// Where the picked edge was cut.
    at: Point3,
    centre: Point3,
    radius: f64,
    on_wall: Point3,
    vs: brepkit_topology::vertex::VertexId,
    vt: brepkit_topology::vertex::VertexId,
    vx: brepkit_topology::vertex::VertexId,
    s_x: EdgeId,
    x_t: EdgeId,
}

/// What a build past the switches of support reads.
#[derive(Debug, Default)]
pub(super) struct Switches {
    /// The junctions of the switches.
    junctions: Vec<Junction>,
    /// The vertices where picked edges were cut at a switch: no corner is
    /// built there (the sphere and filler faces close the junction).
    vertices: Vec<brepkit_topology::vertex::VertexId>,
    /// The pieces of picked edges past a switch, and the face their round
    /// rests on in place of the one the edge lies on: `(piece, from, to)`.
    overrides: Vec<(EdgeId, FaceId, FaceId)>,
}

thread_local! {
    /// The switches in force, none but inside [`with_switches`].
    static SWITCHES: std::cell::RefCell<Switches> = std::cell::RefCell::default();
}

/// The plan with the junctions at switch vertices taken out.
pub(super) fn drop_switch_junctions(plan: &mut crate::fillet_plan::FilletPlan) {
    SWITCHES.with(|s| {
        let cut = &s.borrow().vertices;
        plan.junctions.retain(|j| !cut.contains(&j.vertex));
    });
}

/// The faces a contour's round rests on, with a switched piece's support
/// face put in.
pub(super) fn override_sides(contour: &mut crate::fillet_plan::FilletContour) {
    SWITCHES.with(|s| {
        for &(piece, from, to) in &s.borrow().overrides {
            if contour.edges.contains(&piece) {
                if contour.side1 == from {
                    contour.side1 = to;
                }
                if contour.side2 == from {
                    contour.side2 = to;
                }
            }
        }
    });
}

/// The picked edges with each single-edge contour whose round switches
/// support cut at the switch, and the piece past it to rest on the new face:
/// the new edge sets, or `None` where no round switches.
///
/// # Errors
///
/// Topology edits.
#[allow(clippy::type_complexity)]
pub(super) fn split_at_switches(
    topo: &mut Topology,
    solid: brepkit_topology::solid::SolidId,
    edge_sets: &[(Vec<EdgeId>, std::sync::Arc<crate::radius_law::RadiusLaw>)],
) -> Result<Option<(Vec<(Vec<EdgeId>, crate::radius_law::RadiusLaw)>, Switches)>, BlendError> {
    // Find the switches on a copy of the work, rolled back.
    let laws: Vec<(Vec<EdgeId>, crate::radius_law::RadiusLaw)> = edge_sets
        .iter()
        .map(|(e, l)| (e.clone(), super::read_law(l)))
        .collect();
    let found: Result<(), Vec<(EdgeId, Point3, Point3, Switch)>> = topo.transaction(|topo| {
        let mut out = Vec::new();
        let Ok(plan) = crate::fillet_plan::FilletPlan::build(topo, solid, &laws) else {
            return Err(out);
        };
        let Ok(adjacency) = topo.build_adjacency(solid) else {
            return Err(out);
        };
        for contour in &plan.contours {
            if contour.edges.len() != 1 || contour.periodic {
                continue;
            }
            let Ok(sr) = super::compute_stripe_for_contour(topo, &adjacency, contour) else {
                continue;
            };
            let r = sr.stripe.sections.first().map_or(0.0, |s| s.radius);
            let Ok(Some(sw)) = find_switch(topo, &adjacency, &sr.stripe, r) else {
                continue;
            };
            let length = contour.spine.length();
            let (Ok(at), Ok(far)) = (
                contour.spine.evaluate(topo, sw.t * length),
                contour
                    .spine
                    .evaluate(topo, if sw.to_after { length } else { 0.0 }),
            ) else {
                continue;
            };
            out.push((contour.edges[0], at, far, sw));
        }
        Err(out)
    });
    let found = found.err().unwrap_or_default();
    if found.is_empty() {
        return Ok(None);
    }
    let scope = crate::trimmer::SplitScope::of_solid(topo, solid)?;
    let mut switches = Switches::default();
    let mut sets: Vec<(Vec<EdgeId>, crate::radius_law::RadiusLaw)> = laws;
    for (edge, at, far, sw) in found {
        let p = topo.add_vertex(brepkit_topology::vertex::Vertex::new(at, 1e-7));
        let oe = brepkit_topology::wire::OrientedEdge::new(edge, true);
        let (a, b) = crate::trimmer::split_edge_at(topo, &scope, &oe, p)?;
        // The piece past the switch is the one reaching `far`.
        let reaches = |e: EdgeId| -> Result<f64, BlendError> {
            let ed = topo.edge(e)?;
            Ok((topo.vertex(ed.start())?.point() - far)
                .length()
                .min((topo.vertex(ed.end())?.point() - far).length()))
        };
        let (keep, past) = if reaches(a.edge())? < reaches(b.edge())? {
            (b.edge(), a.edge())
        } else {
            (a.edge(), b.edge())
        };
        let Some((s_b, g_b, junction)) = imprint(topo, solid, &scope, &sw, p, keep, past)? else {
            return Ok(None);
        };
        switches.junctions.push(junction);
        switches.overrides.push((past, s_b, g_b));
        switches.vertices.push(p);
        for (edges, _) in &mut sets {
            if let Some(i) = edges.iter().position(|&e| e == edge) {
                edges[i] = keep;
                edges.insert(i + 1, past);
            }
        }
    }
    Ok(Some((sets, switches)))
}

/// Runs `build` with `switches` in force.
pub(super) fn with_switches<T>(switches: Switches, build: impl FnOnce() -> T) -> T {
    /// Puts the switches in force before back, also where `build` unwinds.
    struct Restore(Switches);
    impl Drop for Restore {
        fn drop(&mut self) {
            SWITCHES.with(|s| *s.borrow_mut() = std::mem::take(&mut self.0));
        }
    }
    let _restore = Restore(SWITCHES.with(|s| s.replace(switches)));
    build()
}

/// The vertex where `p` lies on `edge` (an end within `tol`), else the
/// edge split there: the vertex and the edge's pieces, if split.
fn vertex_on_edge(
    topo: &mut Topology,
    scope: &crate::trimmer::SplitScope,
    edge: EdgeId,
    p: Point3,
    tol: f64,
) -> Result<(brepkit_topology::vertex::VertexId, Option<(EdgeId, EdgeId)>), BlendError> {
    let e = topo.edge(edge)?;
    let (vs, ve) = (e.start(), e.end());
    for v in [vs, ve] {
        if (topo.vertex(v)?.point() - p).length() <= tol {
            return Ok((v, None));
        }
    }
    let v = topo.add_vertex(brepkit_topology::vertex::Vertex::new(p, 1e-7));
    let oe = brepkit_topology::wire::OrientedEdge::new(edge, true);
    let (a, b) = crate::trimmer::split_edge_at(topo, scope, &oe, v)?;
    Ok((v, Some((a.edge(), b.edge()))))
}

/// A straight edge from `a` to `b`.
fn line_edge(
    topo: &mut Topology,
    a: brepkit_topology::vertex::VertexId,
    b: brepkit_topology::vertex::VertexId,
) -> EdgeId {
    topo.add_edge(brepkit_topology::edge::Edge::new(
        a,
        b,
        brepkit_topology::edge::EdgeCurve::Line,
    ))
}

/// Split `face` (no holes) by `chain`, edges running from vertex `a` to
/// vertex `b`, both on its outline, into two faces on its surface, put in
/// its shell in its place. Returns the face holding `keep_edge` first.
fn split_face(
    topo: &mut Topology,
    solid: brepkit_topology::solid::SolidId,
    face: FaceId,
    a: brepkit_topology::vertex::VertexId,
    b: brepkit_topology::vertex::VertexId,
    chain: &[EdgeId],
    keep_edge: EdgeId,
) -> Result<Option<(FaceId, FaceId)>, BlendError> {
    use brepkit_topology::wire::{OrientedEdge, Wire};
    let f = topo.face(face)?.clone();
    if !f.inner_wires().is_empty() {
        return Ok(None);
    }
    let edges = topo.wire(f.outer_wire())?.edges().to_vec();
    let start_of = |topo: &Topology,
                    oe: &OrientedEdge|
     -> Result<brepkit_topology::vertex::VertexId, BlendError> {
        let e = topo.edge(oe.edge())?;
        Ok(if oe.is_forward() { e.start() } else { e.end() })
    };
    let mut i = None;
    let mut j = None;
    for (k, oe) in edges.iter().enumerate() {
        let s = start_of(topo, oe)?;
        if s == a {
            i = Some(k);
        }
        if s == b {
            j = Some(k);
        }
    }
    let (Some(i), Some(j)) = (i, j) else {
        return Ok(None);
    };
    let n = edges.len();
    let run = |from: usize, to: usize| -> Vec<OrientedEdge> {
        let mut out = Vec::new();
        let mut k = from;
        while k != to {
            out.push(edges[k]);
            k = (k + 1) % n;
        }
        out
    };
    // a -> b along the outline, back b -> a along the chain reversed; and
    // b -> a along the outline, on a -> b along the chain.
    let mut one = run(i, j);
    one.extend(chain.iter().rev().map(|&e| OrientedEdge::new(e, false)));
    let mut two = run(j, i);
    two.extend(chain.iter().map(|&e| OrientedEdge::new(e, true)));
    let make = |topo: &mut Topology, loop_: Vec<OrientedEdge>| -> Result<FaceId, BlendError> {
        let w = topo.add_wire(Wire::new(loop_, true)?);
        let nf = if f.is_reversed() {
            brepkit_topology::face::Face::new_reversed(w, Vec::new(), f.surface().clone())
        } else {
            brepkit_topology::face::Face::new(w, Vec::new(), f.surface().clone())
        };
        Ok(topo.add_face(nf))
    };
    let holds = one.iter().any(|oe| oe.edge() == keep_edge);
    let f1 = make(topo, one)?;
    let f2 = make(topo, two)?;
    let (first, second) = if holds { (f1, f2) } else { (f2, f1) };
    let shell_id = topo.solid(solid)?.outer_shell();
    let mut faces: Vec<FaceId> = topo.shell(shell_id)?.faces().to_vec();
    let Some(at) = faces.iter().position(|&x| x == face) else {
        return Ok(None);
    };
    faces[at] = first;
    faces.insert(at + 1, second);
    *topo.shell_mut(shell_id)? = brepkit_topology::shell::Shell::new(faces)?;
    Ok(Some((first, second)))
}

/// The point of the straight edge `edge` nearest `p`.
fn nearest_on_line(topo: &Topology, edge: EdgeId, p: Point3) -> Result<Point3, BlendError> {
    let e = topo.edge(edge)?;
    let (a, b) = (
        topo.vertex(e.start())?.point(),
        topo.vertex(e.end())?.point(),
    );
    let d = b - a;
    let t = ((p - a).dot(d) / d.dot(d)).clamp(0.0, 1.0);
    Ok(a + d * t)
}

/// The faces' outlines cut for a switch, so each round's contact ends on an
/// edge: the face the round leaves along the first round's end section and
/// the plane through the three-contact ball's contacts on the two faces and
/// the crease point nearest it (`P -> Ps -> X`), the face it moves on to
/// along that plane and the second round's end section (`X -> Pt -> F`).
/// `p` is the vertex where the picked edge was cut, `keep` and `past` its
/// pieces before and past the switch. Returns the piece of the face left
/// past the switch (wholly taken off), the piece of the face moved on to
/// the second round rests on, and what closes the junction; `None` where the
/// faces are not planes.
fn imprint(
    topo: &mut Topology,
    solid: brepkit_topology::solid::SolidId,
    scope: &crate::trimmer::SplitScope,
    sw: &Switch,
    p: brepkit_topology::vertex::VertexId,
    keep: EdgeId,
    past: EdgeId,
) -> Result<Option<(FaceId, FaceId, Junction)>, BlendError> {
    use super::outward_plane;
    let (Some((n_wall, _)), Some((_, _)), Some((n_to, _))) = (
        outward_plane(topo, sw.wall)?,
        outward_plane(topo, sw.from)?,
        outward_plane(topo, sw.to)?,
    ) else {
        return Ok(None);
    };
    if !matches!(
        topo.edge(sw.crease)?.curve(),
        brepkit_topology::edge::EdgeCurve::Line
    ) {
        return Ok(None);
    }
    let x = nearest_on_line(topo, sw.crease, sw.centre)?;
    let (vx, pieces) = vertex_on_edge(topo, scope, sw.crease, x, 1e-9)?;
    let vs = topo.add_vertex(brepkit_topology::vertex::Vertex::new(sw.on_from, 1e-7));
    let vt = topo.add_vertex(brepkit_topology::vertex::Vertex::new(sw.on_to, 1e-7));
    // The face left: P -> Ps -> X.
    let e1 = line_edge(topo, p, vs);
    let e2 = line_edge(topo, vs, vx);
    let Some((s_a, s_b)) = split_face(topo, solid, sw.from, p, vx, &[e1, e2], keep)? else {
        return Ok(None);
    };
    let _ = s_a;
    // The crease's piece past the switch: the one the left piece holds.
    let s_b_edges: Vec<EdgeId> = topo
        .wire(topo.face(s_b)?.outer_wire())?
        .edges()
        .iter()
        .map(brepkit_topology::wire::OrientedEdge::edge)
        .collect();
    let crease_past = match pieces {
        Some((c1, c2)) => {
            if s_b_edges.contains(&c1) {
                c1
            } else if s_b_edges.contains(&c2) {
                c2
            } else {
                return Ok(None);
            }
        }
        None => return Ok(None),
    };
    let _ = past;
    // The face moved on to: X -> Pt, then along the second round's end
    // section, away from the crease, to its outline.
    let axis = n_wall.cross(n_to);
    let mut dir = n_to.cross(axis).normalize()?;
    if (sw.on_to - x).dot(dir) < 0.0 {
        dir = -dir;
    }
    let outline: Vec<EdgeId> = topo
        .wire(topo.face(sw.to)?.outer_wire())?
        .edges()
        .iter()
        .map(brepkit_topology::wire::OrientedEdge::edge)
        .collect();
    let mut hit: Option<(f64, EdgeId, Point3)> = None;
    for e in outline {
        if e == crease_past
            || !matches!(
                topo.edge(e)?.curve(),
                brepkit_topology::edge::EdgeCurve::Line
            )
        {
            continue;
        }
        let ed = topo.edge(e)?;
        let (a, b) = (
            topo.vertex(ed.start())?.point(),
            topo.vertex(ed.end())?.point(),
        );
        // Ray Pt + s dir against segment a + u (b - a), in the face's plane.
        let d = b - a;
        let w = a - sw.on_to;
        let m = dir.cross(d);
        let mm = m.dot(m);
        if mm < 1e-20 {
            continue;
        }
        let s = w.cross(d).dot(m) / mm;
        let u = w.cross(dir).dot(m) / mm;
        if s > 1e-9 && (-1e-9..=1.0 + 1e-9).contains(&u) && hit.is_none_or(|h| s < h.0) {
            hit = Some((s, e, sw.on_to + dir * s));
        }
    }
    let Some((_, far_edge, far)) = hit else {
        return Ok(None);
    };
    let (vf, _) = vertex_on_edge(topo, scope, far_edge, far, 1e-9)?;
    let e3 = line_edge(topo, vx, vt);
    let e4 = line_edge(topo, vt, vf);
    let Some((g_b, _g_a)) = split_face(topo, solid, sw.to, vx, vf, &[e3, e4], crease_past)? else {
        return Ok(None);
    };
    log::debug!("support switch: cut at {x:?} and {far:?}");
    let junction = Junction {
        at: topo.vertex(p)?.point(),
        centre: sw.centre,
        radius: (sw.on_wall - sw.centre).length(),
        on_wall: sw.on_wall,
        vs,
        vt,
        vx,
        s_x: e2,
        x_t: e3,
    };
    Ok(Some((s_b, g_b, junction)))
}

/// The edge among `faces`' wires running between points `a` and `b`.
fn edge_between(
    topo: &Topology,
    faces: &[FaceId],
    a: Point3,
    b: Point3,
    tol: f64,
) -> Result<Option<EdgeId>, BlendError> {
    for &f in faces {
        let face = topo.face(f)?;
        for w in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            for oe in topo.wire(w)?.edges() {
                let e = topo.edge(oe.edge())?;
                let (p, q) = (
                    topo.vertex(e.start())?.point(),
                    topo.vertex(e.end())?.point(),
                );
                if ((p - a).length() <= tol && (q - b).length() <= tol)
                    || ((p - b).length() <= tol && (q - a).length() <= tol)
                {
                    return Ok(Some(oe.edge()));
                }
            }
        }
    }
    Ok(None)
}

/// A closed wire through `edges`, each running between two of `points`
/// in turn (`points[k]` to `points[k + 1]`, the last back to the first).
fn loop_through(
    topo: &mut Topology,
    edges: &[EdgeId],
    points: &[Point3],
) -> Result<brepkit_topology::wire::WireId, BlendError> {
    use brepkit_topology::wire::{OrientedEdge, Wire};
    let mut out = Vec::new();
    for (k, &e) in edges.iter().enumerate() {
        let start = topo.vertex(topo.edge(e)?.start())?.point();
        let forward =
            (start - points[k]).length() <= (start - points[(k + 1) % points.len()]).length();
        out.push(OrientedEdge::new(e, forward));
    }
    Ok(topo.add_wire(Wire::new(out, true)?))
}

/// The faces closing each switch's junction, among the rounds' `bands`: the
/// ball's patch between the rounds' end arcs and the arc in the plane `Q`
/// through its contacts on the two faces and the crease point, and the
/// plane piece of `Q` between that arc and the crease point. Empty where
/// no switch is in force or an arc is not found.
///
/// # Errors
///
/// Topology and geometry.
pub(super) fn junction_faces(
    topo: &mut Topology,
    bands: &[FaceId],
    registry: &mut crate::boundary_registry::BoundaryRegistry,
) -> Result<Vec<FaceId>, BlendError> {
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::face::{Face, FaceSurface};
    let junctions = SWITCHES.with(|s| s.borrow().junctions.clone());
    let mut out = Vec::new();
    for j in junctions {
        let ps = topo.vertex(j.vs)?.point();
        let pt = topo.vertex(j.vt)?.point();
        let px = topo.vertex(j.vx)?.point();
        let tol = 1e-6 * j.radius.max(1.0);
        let (Some(a_end), Some(b_end)) = (
            edge_between(topo, bands, j.on_wall, ps, tol)?,
            edge_between(topo, bands, j.on_wall, pt, tol)?,
        ) else {
            log::debug!("support switch: the rounds' end arcs are not found");
            continue;
        };
        // The plane Q and the ball's circle in it.
        let mut n_q = (px - ps).cross(pt - ps).normalize()?;
        if (ps - j.centre).dot(n_q) < 0.0 {
            n_q = -n_q;
        }
        let off = (ps - j.centre).dot(n_q);
        let o = j.centre + n_q * off;
        let rho = (j.radius * j.radius - off * off).max(0.0).sqrt();
        let mut n_arc = (ps - o).cross(pt - o).normalize()?;
        if n_arc.dot(n_q) < 0.0 {
            n_arc = -n_arc;
        }
        let circle = brepkit_math::curves::Circle3D::new(o, n_arc, rho)?;
        let (start, end) = if n_arc.dot((ps - o).cross(pt - o)) >= 0.0 {
            (j.vs, j.vt)
        } else {
            (j.vt, j.vs)
        };
        let arc = topo.add_edge(Edge::new(start, end, EdgeCurve::Circle(circle)));
        // The ball's patch, wound about its outward normal.
        let w = j.on_wall;
        let mid = Point3::new(
            (w.x() + ps.x() + pt.x()) / 3.0,
            (w.y() + ps.y() + pt.y()) / 3.0,
            (w.z() + ps.z() + pt.z()) / 3.0,
        );
        let out_n = mid - j.centre;
        let sphere_wire = if (ps - w).cross(pt - ps).dot(out_n) >= 0.0 {
            loop_through(topo, &[a_end, arc, b_end], &[w, ps, pt])?
        } else {
            loop_through(topo, &[b_end, arc, a_end], &[w, pt, ps])?
        };
        let sphere = brepkit_math::surfaces::SphericalSurface::new(j.centre, j.radius)?;
        let sphere_face = topo.add_face(Face::new(
            sphere_wire,
            Vec::new(),
            FaceSurface::Sphere(sphere),
        ));
        out.push(sphere_face);
        // The rounds' end arcs were planned with a junction's face as their
        // second owner: the ball's patch is that face.
        let uses: Vec<(EdgeId, bool)> = topo
            .wire(sphere_wire)?
            .edges()
            .iter()
            .map(|oe| (oe.edge(), oe.is_forward()))
            .collect();
        for (edge, forward) in uses {
            if let Some(handle) = registry.handle_for_edge(edge) {
                registry.set_owner_forward(handle, 1, forward)?;
                registry.set_owner_face(handle, 1, sphere_face)?;
                let _ = registry.oriented_edge(topo, handle, 1)?;
            }
        }
        // The filler in Q, facing away from the ball.
        let filler_wire = if (px - ps).cross(pt - px).dot(n_q) >= 0.0 {
            loop_through(topo, &[j.s_x, j.x_t, arc], &[ps, px, pt])?
        } else {
            loop_through(topo, &[arc, j.x_t, j.s_x], &[ps, pt, px])?
        };
        let d = n_q.dot(brepkit_math::vec::Vec3::new(ps.x(), ps.y(), ps.z()));
        out.push(topo.add_face(Face::new(
            filler_wire,
            Vec::new(),
            FaceSurface::Plane { normal: n_q, d },
        )));
    }
    Ok(out)
}

/// The round of a piece of a picked edge past a switch, between plane faces:
/// the cylinder along the faces' own meeting line (not the edge, which does
/// not lie on the face moved on to), starting on the junction's ball.
/// `None` where the spine is no such piece or a face is not a plane.
///
/// # Errors
///
/// Topology and geometry.
pub(super) fn switched_stripe(
    topo: &Topology,
    spine: &crate::spine::Spine,
    face1: FaceId,
    face2: FaceId,
    radius: f64,
) -> Result<Option<crate::stripe::StripeResult>, BlendError> {
    let Some(&edge) = spine.edges().first() else {
        return Ok(None);
    };
    if !SWITCHES.with(|s| {
        s.borrow()
            .overrides
            .iter()
            .any(|&(piece, ..)| piece == edge)
    }) {
        return Ok(None);
    }
    let (Some((n1, _)), Some((n2, _))) = (
        super::outward_plane(topo, face1)?,
        super::outward_plane(topo, face2)?,
    ) else {
        return Ok(None);
    };
    let start = spine.evaluate(topo, 0.0)?;
    let end = spine.evaluate(topo, spine.length())?;
    let junctions = SWITCHES.with(|s| s.borrow().junctions.clone());
    let Some(j) = junctions
        .into_iter()
        .find(|j| (j.at - start).length().min((j.at - end).length()) <= 1e-6 * radius.max(1.0))
    else {
        return Ok(None);
    };
    let axis = n1.cross(n2).normalize()?;
    let far = if (j.at - start).length() < (j.at - end).length() {
        end
    } else {
        start
    };
    let far_centre = j.centre + axis * (far - j.centre).dot(axis);
    let (c_start, c_end) = if (j.at - start).length() < (j.at - end).length() {
        (j.centre, far_centre)
    } else {
        (far_centre, j.centre)
    };
    crate::analytic::plane_plane_fillet_between(spine, n1, n2, c_start, c_end, radius, face1, face2)
        .map(Some)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use brepkit_math::nurbs::surface::NurbsSurface;
    use brepkit_topology::builder::make_planar_face;
    use brepkit_topology::face::FaceSurface;

    use super::*;

    /// A flat B-spline patch in the plane x = 0 over y and z from `lo` to
    /// `hi`, facing -x.
    fn patch(topo: &mut Topology, lo: f64, hi: f64) -> FaceId {
        let at = |y: f64, z: f64| Point3::new(0.0, y, z);
        let ring = [at(lo, lo), at(lo, hi), at(hi, hi), at(hi, lo)];
        let face = make_planar_face(topo, &ring, 1e-7).unwrap();
        let ends = vec![0.0, 0.0, 1.0, 1.0];
        let net = vec![vec![ring[0], ring[3]], vec![ring[1], ring[2]]];
        let flat = NurbsSurface::new(1, 1, ends.clone(), ends, net, vec![vec![1.0; 2]; 2]).unwrap();
        assert!(flat.normal(0.5, 0.5).unwrap().x() < 0.0);
        topo.face_mut(face)
            .unwrap()
            .set_surface(FaceSurface::Nurbs(flat));
        face
    }

    /// The ball of radius 10 in the corner of three planes touches the third
    /// at (0, 10, 10). A patch of that plane holding the point takes the
    /// contact. One that ends 10 short of it has its nearest point at its
    /// corner, 10 deep along its normal and 17.3 from the centre: no contact.
    #[test]
    fn a_ball_past_the_edge_of_a_patch_does_not_touch_it() {
        let mut topo = Topology::new();
        let p = Point3::new;
        let square =
            |topo: &mut Topology, ring: [Point3; 4]| make_planar_face(topo, &ring, 1e-7).unwrap();
        // Facing -z and -y: the ball lies inside both.
        let below = square(
            &mut topo,
            [
                p(0.0, 0.0, 0.0),
                p(0.0, 50.0, 0.0),
                p(50.0, 50.0, 0.0),
                p(50.0, 0.0, 0.0),
            ],
        );
        let behind = square(
            &mut topo,
            [
                p(0.0, 0.0, 0.0),
                p(50.0, 0.0, 0.0),
                p(50.0, 0.0, 50.0),
                p(0.0, 0.0, 50.0),
            ],
        );
        let whole = patch(&mut topo, 0.0, 50.0);
        let short = patch(&mut topo, 20.0, 50.0);
        let guess = p(11.0, 9.0, 10.5);
        let (centre, _, _, on) = three_contact(&topo, below, behind, whole, guess, 10.0)
            .unwrap()
            .expect("the ball touches the whole patch");
        assert!((centre - p(10.0, 10.0, 10.0)).length() < 1e-8);
        assert!((on - p(0.0, 10.0, 10.0)).length() < 1e-6);
        let off = three_contact(&topo, below, behind, short, guess, 10.0).unwrap();
        assert!(off.is_none(), "{off:?}");
    }
}
