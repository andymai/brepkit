//! A round whose contact passes under another wall's foot on the same face.
//!
//! Where a leg stands on the wall a round runs along, its foot is part of the
//! wall's outline, and may reach past the round's contact: the foot crosses
//! the contact at one point and comes back over it at another. The trim
//! keeps both whole, and the wall's outline then crosses itself there. Both
//! are cut where they cross.
//! The leg goes on in to the band there, and the two end on their
//! intersection; the wall keeps what lies outside the leg, in two pieces
//! where the foot had joined them.
//!
//! A foot that crosses the contact once ends over the band: the wall runs on
//! past it, lower than the round reaches. Between the foot and the contact
//! the outline then goes round the other way. That part is the leg's own
//! side, bared where the round took the wall away: a face of its own, turned
//! about.

use std::collections::HashSet;

use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::fitting::interpolate;
use brepkit_math::nurbs::knot_ops::curve_split;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::Point3;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::face::{Face, FaceId, FaceSurface};
use brepkit_topology::vertex::{Vertex, VertexId};
use brepkit_topology::wire::{OrientedEdge, Wire, WireId};

use super::wall_run_up::{edge_curve, one_use, surface_offset};
use crate::BlendError;
use crate::builder_utils::into_face_along_edge;

/// How far the intersection may lie off the leg, over the length of the
/// stretch: the band holds its own faces no closer.
const OFF: f64 = 1e-6;

/// How far apart a contact and a foot may pass where they cross, over the
/// contact's length: a file's edges stand off their faces.
const APART: f64 = 1e-5;

/// How many parts an edge is read in.
const SAMPLES: u32 = 128;

/// A stretch of a contact under a foot, both cut where they cross.
struct Stretch {
    contact: EdgeId,
    /// The foot's edges, in the order the wall's outline runs them.
    foot: Vec<EdgeId>,
    /// Whether the first of them runs the contact's way.
    along: bool,
    band: FaceId,
    leg: FaceId,
    /// Their intersection, from the contact's start to its end.
    curve: NurbsCurve,
}

/// What [`cut_stretch`] found.
enum Cut {
    Stretch(Stretch),
    /// The leg's side bared beside a foot that ends over the band, split off
    /// the wall already.
    Side(FaceId),
}

/// The distance from `point` to `surface`.
fn gap(surface: &FaceSurface, point: Point3) -> Option<f64> {
    if surface.is_planar() {
        return surface_offset(surface, point).map(f64::abs);
    }
    let (u, v) = surface.project_point(point)?;
    Some((surface.evaluate(u, v)? - point).length())
}

/// The intersection of a walked band with `leg` between `from` and `to`, two
/// points of one of the band's contacts: on each of the band's sections
/// between them, the first point in from the contact that lies on the leg.
fn trace(band: &NurbsSurface, leg: &FaceSurface, from: Point3, to: Point3) -> Option<NurbsCurve> {
    const STEPS: u32 = 64;
    let surface = FaceSurface::Nurbs(band.clone());
    let ((u0, u1), (v0, v1)) = (band.domain_u(), band.domain_v());
    let ((ua, va), (ub, vb)) = (surface.project_point(from)?, surface.project_point(to)?);
    let middle = f64::midpoint(u0, u1);
    if (ua < middle) != (ub < middle) || (vb - va).abs() <= 1e-9 * (v1 - v0) {
        return None;
    }
    let (near, far) = if ua < middle { (u0, u1) } else { (u1, u0) };
    let tol = OFF * (to - from).length().max(1.0);
    let meets = |v: f64| {
        let at = |share: f64| band.evaluate(near + (far - near) * share, v);
        let off = |share: f64| surface_offset(leg, at(share));
        let begin = off(0.0)?;
        let mut before = 0.0;
        for k in 1..=STEPS {
            // The samples crowd towards the contact, where the leg leaves it.
            let share = (f64::from(k) / f64::from(STEPS)).powi(2);
            if off(share)? * begin > 0.0 {
                before = share;
                continue;
            }
            let mut after = share;
            for _ in 0..60 {
                let share = f64::midpoint(before, after);
                if off(share)? * begin > 0.0 {
                    before = share;
                } else {
                    after = share;
                }
            }
            let point = at(f64::midpoint(before, after));
            return (gap(leg, point)? <= tol).then_some(point);
        }
        None
    };
    // The intersection leaves the contact at an angle and comes back at one,
    // so sections spread evenly do.
    for count in [32_u32, 64, 128, 256] {
        let mut points = Vec::with_capacity(count as usize + 1);
        points.push(from);
        for k in 1..count {
            points.push(meets(va + (vb - va) * f64::from(k) / f64::from(count))?);
        }
        points.push(to);
        let curve = interpolate(&points, 3).ok()?;
        let (t0, t1) = curve.domain();
        let held = (0..=4 * count).all(|k| {
            let point = curve.evaluate(t0 + (t1 - t0) * f64::from(k) / f64::from(4 * count));
            [&surface, leg]
                .into_iter()
                .all(|on| gap(on, point).is_some_and(|off| off <= 10.0 * tol))
        });
        if held {
            return Some(curve);
        }
    }
    None
}

/// Whether `point` lies over the band: over its sections, not beside one of
/// its contacts or past one of its ends.
fn over(band: &NurbsSurface, surface: &FaceSurface, point: Point3) -> Option<bool> {
    let (u, v) = surface.project_point(point)?;
    let within = |t: f64, (t0, t1): (f64, f64)| {
        let edge = 1e-6 * (t1 - t0);
        t > t0 + edge && t < t1 - edge
    };
    Some(within(u, band.domain_u()) && within(v, band.domain_v()))
}

/// An edge's curve, its ends and its domain.
struct Read {
    curve: EdgeCurve,
    ends: (Point3, Point3),
    domain: (f64, f64),
}

impl Read {
    fn new(topo: &Topology, edge: EdgeId) -> Result<Self, BlendError> {
        let (curve, a, b) = edge_curve(topo, topo.edge(edge)?)?;
        let domain = curve.domain_with_endpoints(a, b);
        Ok(Self {
            curve,
            ends: (a, b),
            domain,
        })
    }

    /// The point a share of the way along.
    fn at(&self, share: f64) -> Point3 {
        self.curve
            .evaluate_with_endpoints(self.parameter(share), self.ends.0, self.ends.1)
    }

    fn parameter(&self, share: f64) -> f64 {
        self.domain.0 + (self.domain.1 - self.domain.0) * share
    }

    /// The share nearest `point` of [`SAMPLES`] even ones.
    fn near(&self, point: Point3) -> f64 {
        (0..=SAMPLES)
            .map(|k| f64::from(k) / f64::from(SAMPLES))
            .min_by(|&a, &b| {
                (self.at(a) - point)
                    .length()
                    .total_cmp(&(self.at(b) - point).length())
            })
            .unwrap_or(0.0)
    }

    /// Its samples' box.
    fn bounds(&self) -> (Point3, Point3) {
        let (mut low, mut high) = self.ends;
        for k in 0..=SAMPLES {
            let p = self.at(f64::from(k) / f64::from(SAMPLES));
            low = Point3::new(low.x().min(p.x()), low.y().min(p.y()), low.z().min(p.z()));
            high = Point3::new(
                high.x().max(p.x()),
                high.y().max(p.y()),
                high.z().max(p.z()),
            );
        }
        (low, high)
    }
}

/// Where two edges cross near the shares given, both strictly inside: the
/// share of each. They need only pass within `tol`: each lies on the face
/// only as closely as it was fitted.
fn crossing(a: &Read, b: &Read, start: (f64, f64), tol: f64) -> Option<(f64, f64)> {
    const STEP: f64 = 1e-6;
    let slope = |read: &Read, share: f64| {
        let (lo, hi) = ((share - STEP).max(0.0), (share + STEP).min(1.0));
        (read.at(hi) - read.at(lo)) * (1.0 / (hi - lo))
    };
    let (mut s, mut t) = start;
    for _ in 0..60 {
        // The least gap, the two read as straight here.
        let gap = b.at(t) - a.at(s);
        let (da, db) = (slope(a, s), slope(b, t));
        let (aa, ab, bb) = (da.dot(da), da.dot(db), db.dot(db));
        let det = aa * bb - ab * ab;
        if det <= 1e-12 * aa * bb {
            return None;
        }
        let (ga, gb) = (gap.dot(da), gap.dot(db));
        let (ds, dt) = ((ga * bb - gb * ab) / det, (ga * ab - gb * aa) / det);
        let (ns, nt) = ((s + ds).clamp(0.0, 1.0), (t + dt).clamp(0.0, 1.0));
        let still = (ns - s).abs() <= 1e-14 && (nt - t).abs() <= 1e-14;
        (s, t) = (ns, nt);
        if still {
            break;
        }
    }
    let inside = |share: f64| share > 1e-9 && share < 1.0 - 1e-9;
    (inside(s) && inside(t) && (b.at(t) - a.at(s)).length() <= tol).then_some((s, t))
}

/// Where a foot crosses a contact: which of the foot's edges does, and the
/// share of the way along it, as the outline runs it, and along the contact.
#[derive(Clone, Copy)]
struct Met {
    part: usize,
    foot: f64,
    contact: f64,
}

/// Whether the foot leaves the contact by more than `tol` between two shares
/// of the way along it, each with the edge it is on. Where it does not, the
/// two lie on each other as far as the part tells.
fn leaves(
    contact: &Read,
    foot: &[(Read, bool)],
    from: (usize, f64),
    to: (usize, f64),
    tol: f64,
) -> bool {
    let off = |point: Point3| {
        let gap = |share: f64| (contact.at(share.clamp(0.0, 1.0)) - point).length();
        let near = contact.near(point);
        let step = 1.0 / f64::from(SAMPLES);
        let (mut lo, mut hi) = (near - step, near + step);
        for _ in 0..60 {
            let (a, b) = (lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0);
            if gap(a) < gap(b) {
                hi = b;
            } else {
                lo = a;
            }
        }
        gap(f64::midpoint(lo, hi))
    };
    (from.0..=to.0).any(|part| {
        let (read, forward) = &foot[part];
        let low = if part == from.0 { from.1 } else { 0.0 };
        let high = if part == to.0 { to.1 } else { 1.0 };
        (0..=32).any(|k| {
            let along = low + (high - low) * f64::from(k) / 32.0;
            off(read.at(if *forward { along } else { 1.0 - along })) > tol
        })
    })
}

/// The first run of `foot`, edges end to end each with whether the outline
/// runs it forward, over the band of `contact`: where it crosses the
/// contact, and where it comes back over it, `None` where the foot starts or
/// ends over the band instead. Nothing where it does not cross, nor where
/// it never leaves the contact while over the band.
fn run_over(
    band: &NurbsSurface,
    contact: &Read,
    foot: &[(Read, bool)],
    tol: f64,
) -> Option<(Met, Option<Met>)> {
    let surface = FaceSurface::Nurbs(band.clone());
    let share = |k: u32| f64::from(k) / f64::from(SAMPLES);
    let mut covered = {
        let (first, forward) = foot.first()?;
        over(band, &surface, first.at(if *forward { 0.0 } else { 1.0 }))?
    };
    let mut open: Option<Met> = None;
    for (part, (read, forward)) in foot.iter().enumerate() {
        let own = |along: f64| if *forward { along } else { 1.0 - along };
        let covers = |along: f64| over(band, &surface, read.at(own(along)));
        for k in 1..=SAMPLES {
            let (mut lo, mut hi) = (share(k - 1), share(k));
            let now = covers(hi)?;
            if now == covered {
                continue;
            }
            covered = now;
            for _ in 0..40 {
                let middle = f64::midpoint(lo, hi);
                if covers(middle)? == now {
                    hi = middle;
                } else {
                    lo = middle;
                }
            }
            let near = own(f64::midpoint(lo, hi));
            let met = crossing(read, contact, (near, contact.near(read.at(near))), tol).map(
                |(at, contact)| Met {
                    part,
                    foot: own(at),
                    contact,
                },
            );
            if now {
                open = met;
                continue;
            }
            let on = |from: Option<Met>| {
                let from = from.map_or((0, 0.0), |from| (from.part, from.foot));
                let to = met.map_or_else(|| (part, own(near)), |to| (to.part, to.foot));
                !leaves(contact, foot, from, to, tol)
            };
            // Off the band past its end: the search for a crossing there comes
            // back to the one it went on by.
            let one = |from: Option<Met>| {
                from.zip(met).is_some_and(|(from, to)| {
                    from.part == to.part && (from.foot - to.foot).abs() <= 1e-9
                })
            };
            match (open.take(), met) {
                (from, _) if one(from) => {}
                (from, _) if on(from) => {}
                (Some(from), to) => return Some((from, to)),
                (None, Some(to)) => return Some((to, None)),
                (None, None) => {}
            }
        }
    }
    let end = (foot.len() - 1, 1.0);
    open.filter(|from| leaves(contact, foot, (from.part, from.foot), end, tol))
        .map(|from| (from, None))
}

/// The edges of a face's outline that may be feet, wire by wire, in runs
/// of one other face's: what one leg stands on.
fn feet_of(
    topo: &Topology,
    faces: &[FaceId],
    face: FaceId,
    feet: &HashSet<EdgeId>,
) -> Result<Vec<Foot>, BlendError> {
    let data = topo.face(face)?;
    let mut found = Vec::new();
    for wire in std::iter::once(data.outer_wire()).chain(data.inner_wires().iter().copied()) {
        let edges = topo.wire(wire)?.edges();
        let mut legs = Vec::with_capacity(edges.len());
        for oe in edges {
            legs.push(if feet.contains(&oe.edge()) {
                one_use(topo, faces, face, oe.edge())?.map(|(leg, _)| leg)
            } else {
                None
            });
        }
        let n = edges.len();
        let first = (0..n).find(|&k| legs[k] != legs[(k + n - 1) % n]);
        let whole = first.is_none();
        let first = first.unwrap_or(0);
        let mut run: Option<Foot> = None;
        for k in (first..first + n).map(|k| k % n) {
            if run.as_ref().map(|run| run.leg) != legs[k] {
                found.extend(run.take());
                run = legs[k].map(|leg| Foot {
                    leg,
                    edges: Vec::new(),
                    reads: Vec::new(),
                    whole,
                });
            }
            if let Some(run) = &mut run {
                let oe = edges[k];
                run.edges.push(oe);
                run.reads
                    .push((Read::new(topo, oe.edge())?, oe.is_forward()));
            }
        }
        found.extend(run);
    }
    Ok(found)
}

/// Edges of a face's outline, end to end, that one leg stands on.
struct Foot {
    leg: FaceId,
    edges: Vec<OrientedEdge>,
    /// Each read, with whether the outline runs it forward.
    reads: Vec<(Read, bool)>,
    /// Whether they are a whole wire.
    whole: bool,
}

/// The part of an edge between two shares of it, each `None` for its end
/// there. A B-spline curve is cut to the part: an edge may be a stretch of a
/// longer curve.
fn piece(
    topo: &mut Topology,
    edge: EdgeId,
    read: &Read,
    from: Option<(f64, VertexId)>,
    to: Option<(f64, VertexId)>,
) -> Result<EdgeId, BlendError> {
    let (start, end) = {
        let edge = topo.edge(edge)?;
        (edge.start(), edge.end())
    };
    let mut curve = read.curve.clone();
    if let EdgeCurve::NurbsCurve(nurbs) = &mut curve {
        let (t0, t1) = nurbs.domain();
        let near = 1e-12 * (t1 - t0);
        let a = read.parameter(from.map_or(0.0, |(share, _)| share));
        let b = read.parameter(to.map_or(1.0, |(share, _)| share));
        let (low, high) = (a.min(b), a.max(b));
        if high < t1 - near {
            *nurbs = curve_split(nurbs, high)?.0;
        }
        if low > t0 + near {
            *nurbs = curve_split(nurbs, low)?.1;
        }
    }
    let (start, end) = (from.map_or(start, |f| f.1), to.map_or(end, |t| t.1));
    Ok(topo.add_edge(Edge::new(start, end, curve)))
}

/// `edges` with `new` in the place of `old`, as [`put_in`] takes them.
fn in_place_of(edges: &[OrientedEdge], old: EdgeId, new: &[(EdgeId, bool)]) -> Vec<OrientedEdge> {
    let mut changed = Vec::with_capacity(edges.len() + new.len());
    for oe in edges {
        if oe.edge() != old {
            changed.push(*oe);
        } else if oe.is_forward() {
            changed.extend(new.iter().map(|&(e, with)| OrientedEdge::new(e, with)));
        } else {
            changed.extend(
                new.iter()
                    .rev()
                    .map(|&(e, with)| OrientedEdge::new(e, !with)),
            );
        }
    }
    changed
}

/// Puts edges in the place of `old` in the wires of `faces`, given in the
/// order they run along it, each with whether it runs its way.
fn put_in(
    topo: &mut Topology,
    faces: &[FaceId],
    old: EdgeId,
    new: &[(EdgeId, bool)],
) -> Result<(), BlendError> {
    for &face in faces {
        let data = topo.face(face)?;
        let (outer, inner) = (data.outer_wire(), data.inner_wires().to_vec());
        for wire in std::iter::once(outer).chain(inner) {
            let edges = topo.wire(wire)?.edges();
            if edges.iter().all(|oe| oe.edge() != old) {
                continue;
            }
            let changed = in_place_of(edges, old, new);
            let changed = topo.add_wire(Wire::new(changed, true)?);
            let data = topo.face_mut(face)?;
            if wire == outer {
                data.set_outer_wire(changed);
            } else {
                for slot in data.inner_wires_mut() {
                    if *slot == wire {
                        *slot = changed;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Finds one stretch of a contact of `face` under another wall's foot and
/// cuts the two where they cross. `feet` are the edges that may be a foot:
/// the part's own, and the pieces left of them.
#[allow(clippy::too_many_lines)]
fn cut_stretch(
    topo: &mut Topology,
    faces: &[FaceId],
    face: FaceId,
    input_edges: &HashSet<EdgeId>,
    feet: &mut HashSet<EdgeId>,
) -> Result<Option<Cut>, BlendError> {
    let data = topo.face(face)?;
    let mut contacts = Vec::new();
    for wire in std::iter::once(data.outer_wire()).chain(data.inner_wires().iter().copied()) {
        for oe in topo.wire(wire)?.edges() {
            let edge = topo.edge(oe.edge())?;
            let own = input_edges.contains(&oe.edge()) || feet.contains(&oe.edge());
            if edge.start() != edge.end() && !own {
                contacts.push(oe.edge());
            }
        }
    }
    let mut soles: Option<Vec<Foot>> = None;
    for contact in contacts {
        let Some((band, _)) = one_use(topo, faces, face, contact)? else {
            continue;
        };
        let FaceSurface::Nurbs(sheet) = topo.face(band)?.surface().clone() else {
            continue;
        };
        let sheet = &sheet;
        let line = Read::new(topo, contact)?;
        // The band's own side, not one of its end sections.
        let (u0, u1) = sheet.domain_u();
        let Some((u, v)) = topo.face(band)?.surface().project_point(line.at(0.5)) else {
            continue;
        };
        if u > u0 + 1e-4 * (u1 - u0) && u < u1 - 1e-4 * (u1 - u0) {
            continue;
        }
        let reach = (sheet.evaluate(u0, v) - sheet.evaluate(u1, v)).length();
        let (low, high) = line.bounds();
        let tol = APART * (high - low).length().max(1.0);
        if soles.is_none() {
            soles = Some(feet_of(topo, faces, face, feet)?);
        }
        for foot in soles.iter_mut().flatten() {
            let apart = |read: &Read| {
                let (near, far) = read.bounds();
                near.x() > high.x() + reach
                    || near.y() > high.y() + reach
                    || near.z() > high.z() + reach
                    || far.x() < low.x() - reach
                    || far.y() < low.y() - reach
                    || far.z() < low.z() - reach
            };
            if foot.leg == band || foot.reads.iter().all(|(read, _)| apart(read)) {
                continue;
            }
            if foot.whole {
                // Read from a vertex off the band.
                let surface = FaceSurface::Nurbs(sheet.clone());
                let clear = foot.reads.iter().position(|(read, forward)| {
                    let start = read.at(if *forward { 0.0 } else { 1.0 });
                    over(sheet, &surface, start) == Some(false)
                });
                if let Some(clear) = clear {
                    foot.edges.rotate_left(clear);
                    foot.reads.rotate_left(clear);
                }
            }
            let sole = &foot.reads;
            let Some((from, to)) = run_over(sheet, &line, sole, tol) else {
                continue;
            };
            let refuse = || BlendError::PlanningFailure {
                reason: format!(
                    "a wall standing on face {} reaches over the round and does not run on to it",
                    face.index()
                ),
            };
            let Some(to) = to else {
                // A plane face's outline crossing itself is refused with the
                // result; what trims it at a corner may still come.
                if topo.face(face)?.surface().is_planar() {
                    continue;
                }
                let (part, leg) = (from.part, foot.leg);
                let foot = (foot.edges[part], &sole[part].0);
                let share = if sole[part].1 {
                    from.foot
                } else {
                    1.0 - from.foot
                };
                let side = split_side_off(
                    topo,
                    faces,
                    (face, leg),
                    (contact, &line, from.contact),
                    (foot.0, foot.1, share),
                    feet,
                )?;
                match side {
                    Side::Bared(side) => return Ok(Some(Cut::Side(side))),
                    Side::OverAir => return Err(refuse()),
                    Side::Apart => continue,
                }
            };
            let leg = foot.leg;
            let own = |met: Met| {
                let forward = sole[met.part].1;
                if forward { met.foot } else { 1.0 - met.foot }
            };
            let with = from.contact < to.contact;
            let ends = [from, to].map(|met| {
                let (a, b) = (sole[met.part].0.at(own(met)), line.at(met.contact));
                (a + (b - a) * 0.5, 1e-7 + 0.5 * (b - a).length())
            });
            let (start, end) = if with {
                (ends[0].0, ends[1].0)
            } else {
                (ends[1].0, ends[0].0)
            };
            let curve = trace(sheet, topo.face(leg)?.surface(), start, end).ok_or_else(refuse)?;
            let [a, b] = ends.map(|(point, slack)| topo.add_vertex(Vertex::new(point, slack)));
            // The foot's edges with a crossing on them, each in its pieces.
            let mut under = Vec::new();
            for part in from.part..=to.part {
                let (oe, (read, forward)) = (foot.edges[part], &sole[part]);
                let first = (part == from.part).then(|| (own(from), a));
                let last = (part == to.part).then(|| (own(to), b));
                let (low, high) = if *forward {
                    (first, last)
                } else {
                    (last, first)
                };
                if low.is_none() && high.is_none() {
                    under.push(oe.edge());
                    continue;
                }
                let mut pieces = Vec::new();
                if low.is_some() {
                    pieces.push((piece(topo, oe.edge(), read, None, low)?, true));
                }
                let middle = piece(topo, oe.edge(), read, low, high)?;
                pieces.push((middle, true));
                if high.is_some() {
                    pieces.push((piece(topo, oe.edge(), read, high, None)?, true));
                }
                put_in(topo, faces, oe.edge(), &pieces)?;
                feet.extend(pieces.iter().map(|p| p.0).filter(|&p| p != middle));
                under.push(middle);
            }
            let (s, t) = ((from.contact, a), (to.contact, b));
            let (s, t) = if with { (s, t) } else { (t, s) };
            let contacts = [
                piece(topo, contact, &line, None, Some(s))?,
                piece(topo, contact, &line, Some(s), Some(t))?,
                piece(topo, contact, &line, Some(t), None)?,
            ];
            put_in(topo, faces, contact, &contacts.map(|e| (e, true)))?;
            return Ok(Some(Cut::Stretch(Stretch {
                contact: contacts[1],
                along: with == sole[from.part].1,
                foot: under,
                band,
                leg,
                curve,
            })));
        }
    }
    Ok(None)
}

/// What [`split_side_off`] made of a foot that crosses a contact once.
enum Side {
    Bared(FaceId),
    /// The leg does not stand out of the wall there: a slot opens in it, or
    /// it ends.
    OverAir,
    /// The outline does not go round the other way between the two.
    Apart,
}

/// Whether `leg` runs out of `wall` at the share `at` of the way along their
/// edge `foot`: its material then lies outside the wall beyond the foot.
fn stands_out(
    topo: &Topology,
    wall: FaceId,
    leg: FaceId,
    foot: EdgeId,
    at: f64,
) -> Result<bool, BlendError> {
    let Some(into) = into_face_along_edge(topo, leg, foot, at)? else {
        return Ok(false);
    };
    let point = Read::new(topo, foot)?.at(at);
    let wall = topo.face(wall)?;
    let (u, v) = wall.surface().project_point(point).unwrap_or((0.0, 0.0));
    let normal = wall.surface().normal(u, v);
    let out = if wall.is_reversed() { -normal } else { normal };
    Ok(into.dot(out) > 1e-6)
}

/// Cuts a contact and a foot where they cross once, and splits the wall's
/// outline there in two. Where the smaller loop goes round the other way, it
/// becomes a face of its own, turned about: the leg's side. The faces stay as
/// they were where the two are not on one wire, or the loops go round alike.
/// Each edge comes with its reading and the share of the way along it of the
/// crossing.
fn split_side_off(
    topo: &mut Topology,
    faces: &[FaceId],
    (face, leg): (FaceId, FaceId),
    (contact, line, along): (EdgeId, &Read, f64),
    (foot, read, share): (OrientedEdge, &Read, f64),
    feet: &mut HashSet<EdgeId>,
) -> Result<Side, BlendError> {
    let (a, b) = (read.at(share), line.at(along));
    let slack = 1e-7 + 0.5 * (b - a).length();
    let met = topo.add_vertex(Vertex::new(a + (b - a) * 0.5, slack));
    let mut cuts = Vec::with_capacity(2);
    for (edge, read, share) in [(foot.edge(), read, share), (contact, line, along)] {
        let pieces = [
            piece(topo, edge, read, None, Some((share, met)))?,
            piece(topo, edge, read, Some((share, met)), None)?,
        ];
        cuts.push((edge, pieces));
    }
    let data = topo.face(face)?;
    let (surface, reversed) = (data.surface().clone(), data.is_reversed());
    let wires: Vec<WireId> = std::iter::once(data.outer_wire())
        .chain(data.inner_wires().iter().copied())
        .collect();
    for (place, wire) in wires.into_iter().enumerate() {
        let mut edges = topo.wire(wire)?.edges().to_vec();
        for (old, new) in &cuts {
            edges = in_place_of(&edges, *old, &new.map(|e| (e, true)));
        }
        let mut at = Vec::new();
        for (k, oe) in edges.iter().enumerate() {
            if oe.oriented_start(topo.edge(oe.edge())?) == met {
                at.push(k);
            }
        }
        let &[first, second] = at.as_slice() else {
            continue;
        };
        edges.rotate_left(first);
        let rest = edges.split_off(second - first);
        let (Some(one), Some(other)) = (
            drawn(topo, &surface, &edges)?,
            drawn(topo, &surface, &rest)?,
        ) else {
            return Ok(Side::Apart);
        };
        let (one, other) = (doubled_area(&one), doubled_area(&other));
        if one * other >= 0.0 {
            return Ok(Side::Apart);
        }
        if !stands_out(topo, face, leg, foot.edge(), share)? {
            return Ok(Side::OverAir);
        }
        let (side, wall) = if one.abs() < other.abs() {
            (edges, rest)
        } else {
            (rest, edges)
        };
        // Turned about, the face runs its edges the other way, and so uses
        // each in the sense that the wall did.
        let side = side
            .iter()
            .rev()
            .map(|oe| OrientedEdge::new(oe.edge(), !oe.is_forward()))
            .collect();
        let (side, wall) = (
            topo.add_wire(Wire::new(side, true)?),
            topo.add_wire(Wire::new(wall, true)?),
        );
        for (old, new) in cuts {
            put_in(topo, faces, old, &new.map(|e| (e, true)))?;
            if old != contact {
                feet.extend(new);
            }
        }
        let data = topo.face_mut(face)?;
        if place == 0 {
            data.set_outer_wire(wall);
        } else if let Some(slot) = data.inner_wires_mut().get_mut(place - 1) {
            *slot = wall;
        }
        log::debug!("face {}: a leg's side bared beside its foot", face.index());
        return Ok(Side::Bared(topo.add_face(if reversed {
            Face::new(side, Vec::new(), surface)
        } else {
            Face::new_reversed(side, Vec::new(), surface)
        })));
    }
    Ok(Side::Apart)
}

/// The loops of `wires` once each stretch's contact and foot are left out:
/// coming to one of the two, the outline goes on after the other. The foot is
/// in the order the outline runs it.
fn loops(
    topo: &Topology,
    wires: &[WireId],
    pairs: &[(EdgeId, Vec<EdgeId>)],
) -> Result<Option<Vec<Vec<OrientedEdge>>>, BlendError> {
    let mut all = Vec::new();
    let mut next = Vec::new();
    for &wire in wires {
        let edges = topo.wire(wire)?.edges();
        let first = all.len();
        for (k, &oe) in edges.iter().enumerate() {
            all.push(oe);
            next.push(first + (k + 1) % edges.len());
        }
    }
    let place = |edge: EdgeId| all.iter().position(|oe: &OrientedEdge| oe.edge() == edge);
    let mut other = vec![None; all.len()];
    let mut left_out = vec![false; all.len()];
    for (contact, foot) in pairs {
        let foot: Option<Vec<usize>> = foot.iter().map(|&edge| place(edge)).collect();
        let (Some(c), Some(foot)) = (place(*contact), foot) else {
            return Ok(None);
        };
        let (Some(&first), Some(&last)) = (foot.first(), foot.last()) else {
            return Ok(None);
        };
        other[c] = Some(last);
        other[first] = Some(c);
        for k in foot.into_iter().chain([c]) {
            left_out[k] = true;
        }
    }
    let mut taken = vec![false; all.len()];
    let mut found = Vec::new();
    for first in 0..all.len() {
        if taken[first] || left_out[first] {
            continue;
        }
        let mut ring = Vec::new();
        let mut at = first;
        loop {
            taken[at] = true;
            ring.push(all[at]);
            let end = all[at].oriented_end(topo.edge(all[at].edge())?);
            at = next[at];
            let mut skipped = 0;
            while let Some(across) = other[at] {
                at = next[across];
                skipped += 1;
                if skipped > all.len() {
                    return Ok(None);
                }
            }
            if end != all[at].oriented_start(topo.edge(all[at].edge())?) {
                return Ok(None);
            }
            if at == first {
                break;
            }
            if taken[at] {
                return Ok(None);
            }
        }
        found.push(ring);
    }
    Ok(Some(found))
}

/// How far each of a surface's parameters runs before it comes back to where
/// it began, `None` for one that does not.
fn periods(surface: &FaceSurface) -> (Option<f64>, Option<f64>) {
    let turn = Some(std::f64::consts::TAU);
    match surface {
        FaceSurface::Plane { .. } => (None, None),
        FaceSurface::Cylinder(_) | FaceSurface::Cone(_) | FaceSurface::Sphere(_) => (turn, None),
        FaceSurface::Torus(_) => (turn, turn),
        FaceSurface::Nurbs(nurbs) => {
            let ((u0, u1), (v0, v1)) = (nurbs.domain_u(), nurbs.domain_v());
            let meets = |along_u: bool| {
                (0..=8).all(|k| {
                    let share = f64::from(k) / 8.0;
                    let (u, v) = (u0 + (u1 - u0) * share, v0 + (v1 - v0) * share);
                    let (a, b) = if along_u {
                        (nurbs.evaluate(u0, v), nurbs.evaluate(u1, v))
                    } else {
                        (nurbs.evaluate(u, v0), nurbs.evaluate(u, v1))
                    };
                    (b - a).length() <= 1e-6
                })
            };
            (
                meets(true).then_some(u1 - u0),
                meets(false).then_some(v1 - v0),
            )
        }
    }
}

/// `t` moved by whole periods to lie nearest `to`.
fn unwrapped(t: f64, to: f64, period: Option<f64>) -> f64 {
    period.map_or(t, |period| t + period * ((to - t) / period).round())
}

/// A loop's points in the surface's own parameters, run on across its seams.
/// `None` for one that goes round the surface and does not close there.
fn drawn(
    topo: &Topology,
    surface: &FaceSurface,
    ring: &[OrientedEdge],
) -> Result<Option<Vec<(f64, f64)>>, BlendError> {
    const PARTS: u32 = 48;
    let (across, up) = periods(surface);
    let mut points: Vec<(f64, f64)> = Vec::new();
    for oe in ring {
        let read = Read::new(topo, oe.edge())?;
        for k in 0..PARTS {
            let share = f64::from(k) / f64::from(PARTS);
            let share = if oe.is_forward() { share } else { 1.0 - share };
            let Some((u, v)) = surface.project_point(read.at(share)) else {
                return Ok(None);
            };
            let (lu, lv) = points.last().copied().unwrap_or((u, v));
            points.push((unwrapped(u, lu, across), unwrapped(v, lv, up)));
        }
    }
    let closes = |first: f64, last: f64, period: Option<f64>| {
        period.is_none_or(|period| (first - last).abs() < 0.5 * period)
    };
    let (Some(first), Some(last)) = (points.first(), points.last()) else {
        return Ok(None);
    };
    Ok((closes(first.0, last.0, across) && closes(first.1, last.1, up)).then_some(points))
}

/// Twice the area a loop goes round, counterclockwise.
fn doubled_area(ring: &[(f64, f64)]) -> f64 {
    ring.iter()
        .zip(ring.iter().cycle().skip(1))
        .map(|(a, b)| a.0 * b.1 - b.0 * a.1)
        .sum()
}

/// Whether `p` lies inside the ring.
fn inside(ring: &[(f64, f64)], p: (f64, f64)) -> bool {
    ring.iter()
        .zip(ring.iter().cycle().skip(1))
        .filter(|(a, b)| {
            (a.1 > p.1) != (b.1 > p.1) && p.0 < a.0 + (b.0 - a.0) * (p.1 - a.1) / (b.1 - a.1)
        })
        .count()
        % 2
        == 1
}

/// Ends the legs standing over the contacts of `faces` on the bands under
/// them. Returns the faces left, a wall in pieces among them.
///
/// # Errors
///
/// Refuses a leg that does not run on to the band under it, and a wall that
/// ends or opens in a slot over it: the wall's outline crosses itself there.
pub(super) fn run_legs_on(
    topo: &mut Topology,
    faces: Vec<FaceId>,
    input_edges: &HashSet<EdgeId>,
) -> Result<Vec<FaceId>, BlendError> {
    let mut result = Vec::with_capacity(faces.len());
    let mut current = faces.clone();
    let mut feet = input_edges.clone();
    for face in faces {
        let mut found = Vec::new();
        while let Some(cut) = cut_stretch(topo, &current, face, input_edges, &mut feet)? {
            match cut {
                Cut::Stretch(stretch) => found.push(stretch),
                Cut::Side(side) => {
                    current.push(side);
                    result.push(side);
                }
            }
        }
        if found.is_empty() {
            result.push(face);
            continue;
        }
        let fail = || BlendError::TrimmingFailure { face };
        let (surface, reversed, wires) = {
            let data = topo.face(face)?;
            (
                data.surface().clone(),
                data.is_reversed(),
                std::iter::once(data.outer_wire())
                    .chain(data.inner_wires().iter().copied())
                    .collect::<Vec<_>>(),
            )
        };
        let pairs: Vec<_> = found.iter().map(|s| (s.contact, s.foot.clone())).collect();
        let rings = loops(topo, &wires, &pairs)?.ok_or_else(fail)?;
        // The largest loop goes round the outside; the loops that go round
        // its way are pieces, the others holes of the piece about them.
        let mut read = Vec::with_capacity(rings.len());
        for ring in &rings {
            read.push(drawn(topo, &surface, ring)?.ok_or_else(fail)?);
        }
        let areas: Vec<f64> = read.iter().map(|ring| doubled_area(ring)).collect();
        let largest = areas
            .iter()
            .copied()
            .max_by(|a, b| a.abs().total_cmp(&b.abs()))
            .ok_or_else(fail)?;
        let mut pieces: Vec<(usize, Vec<usize>)> = (0..rings.len())
            .filter(|&k| areas[k] * largest > 0.0)
            .map(|k| (k, Vec::new()))
            .collect();
        for hole in (0..rings.len()).filter(|&k| areas[k] * largest <= 0.0) {
            let (u, v) = *read[hole].first().ok_or_else(fail)?;
            let (across, up) = periods(&surface);
            // The two may be read whole periods apart.
            let holds = |ring: &[(f64, f64)]| {
                [0.0, -1.0, 1.0].iter().any(|du| {
                    [0.0, -1.0, 1.0].iter().any(|dv| {
                        let at = (u + du * across.unwrap_or(0.0), v + dv * up.unwrap_or(0.0));
                        inside(ring, at)
                    })
                })
            };
            pieces
                .iter_mut()
                .filter(|(k, _)| holds(&read[*k]))
                .min_by(|(a, _), (b, _)| areas[*a].abs().total_cmp(&areas[*b].abs()))
                .ok_or_else(fail)?
                .1
                .push(hole);
        }
        let mut wire_of = Vec::with_capacity(rings.len());
        for ring in rings {
            wire_of.push(topo.add_wire(Wire::new(ring, true)?));
        }
        for stretch in found {
            let (start, end) = {
                let edge = topo.edge(stretch.contact)?;
                (edge.start(), edge.end())
            };
            let edge = topo.add_edge(Edge::new(start, end, EdgeCurve::NurbsCurve(stretch.curve)));
            put_in(topo, &[stretch.band], stretch.contact, &[(edge, true)])?;
            for (k, &foot) in stretch.foot.iter().enumerate() {
                let new = [(edge, stretch.along)];
                put_in(topo, &[stretch.leg], foot, &new[..usize::from(k == 0)])?;
            }
        }
        log::debug!(
            "face {}: {} legs run on to the bands, {} pieces left",
            face.index(),
            pairs.len(),
            pieces.len()
        );
        let new: Vec<FaceId> = pieces
            .into_iter()
            .map(|(outer, holes)| {
                let holes = holes.into_iter().map(|k| wire_of[k]).collect();
                topo.add_face(if reversed {
                    Face::new_reversed(wire_of[outer], holes, surface.clone())
                } else {
                    Face::new(wire_of[outer], holes, surface.clone())
                })
            })
            .collect();
        current.retain(|&other| other != face);
        current.extend(&new);
        result.extend(new);
    }
    Ok(result)
}
