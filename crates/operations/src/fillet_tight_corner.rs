//! Rounds past a corner that bends tighter than the round's radius.
//!
//! A flat cap's outline runs straight, turns an arc of radius `c`, and runs
//! straight again, the walls standing square to it. No ball of a radius
//! `r > c` rolls round the arc: its contact on the cap would run backwards.
//! The rounds of the two straight edges meet before it. They touch the cap at
//! one point, `r` from both walls, and from there they cut each other off
//! along a crease, half an ellipse's quarter, that comes down in the plane
//! that halves the corner. It ends on the arc's own axis. Below that point
//! the round does pass the corner, as a band that runs to the axis at its top.
//!
//! The straight edges are cut at the crease's two feet and rounded up to them
//! by the other engines, which leaves the corner sharp between two flat ends.
//! The corner is then built in place of those: each round is carried on to
//! the crease, and the band is a strip of a surface of revolution.

use std::collections::{HashMap, HashSet};

use brepkit_math::curves::{Circle3D, Ellipse3D};
use brepkit_math::madd::Madd;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{edge_to_face_map, solid_edges, solid_faces};
use brepkit_topology::face::{Face, FaceId, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::vertex::{Vertex, VertexId};
use brepkit_topology::wire::{OrientedEdge, Wire};

use crate::OperationsError;
use crate::blend_ops::rounded_with_kinks;

/// How far a corner may lie from where it is worked out to be.
const AT: f64 = 1e-6;

/// How far from parallel or square a direction may be, as a sine.
const SQUARE: f64 = 1e-7;

/// Vertex tolerance of the new corners.
const TOL: f64 = 1e-7;

/// The faces beside each edge, by the edge's index.
type Beside = HashMap<usize, Vec<FaceId>>;

/// One of a corner's two sides: a straight edge of the cap and its wall.
#[derive(Clone, Copy)]
struct Side {
    line: EdgeId,
    /// Where the line meets the arc.
    start: Point3,
    /// The way the line runs from there.
    way: Vec3,
    /// Out of the part, square to the wall.
    out: Vec3,
}

/// An arc of a cap's outline that bends tighter than the radius.
struct Corner {
    arc: EdgeId,
    /// The arc's middle.
    centre: Point3,
    bend: f64,
    /// Out of the cap.
    up: Vec3,
    sides: [Side; 2],
    /// Half the angle the outline turns by.
    half: f64,
    radius: f64,
}

impl Corner {
    /// How far along each line from the arc the rounds meet.
    fn reach(&self) -> f64 {
        (self.radius - self.bend) * self.half.tan()
    }

    fn foot(&self, side: usize) -> Point3 {
        self.sides[side].start + self.sides[side].way * self.reach()
    }

    /// The way from the arc's middle to the middle of the arc.
    fn outward(&self) -> Vec3 {
        (self.sides[0].out + self.sides[1].out) * (0.5 / self.half.cos())
    }

    /// Where both rounds touch the cap.
    fn top(&self) -> Point3 {
        self.centre - self.outward() * ((self.radius - self.bend) / self.half.cos())
    }

    /// `p`, a point of the outline, moved down to the round's contact.
    fn down(&self, p: Point3) -> Point3 {
        p - self.up * self.radius
    }

    /// The middle of a round's section through `p`, a point of the outline
    /// on `side`.
    fn ball(&self, p: Point3, side: usize) -> Point3 {
        self.down(p) - self.sides[side].out * self.radius
    }

    /// Where the crease ends, on the arc's axis.
    fn tip(&self) -> Point3 {
        let lean = 1.0 - self.bend / self.radius;
        self.centre - self.up * (self.radius * (1.0 - (1.0 - lean * lean).sqrt()))
    }
}

/// `edges` of `solid` rounded at `radius`, where some are arcs between two
/// straight picked edges that bend tighter than the radius. `None` where
/// there is no such arc, or the rounds beside it cannot be made.
///
/// # Errors
///
/// Topology lookups and failed checks.
pub fn fillet_past_tight_corners(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
) -> Result<Option<SolidId>, OperationsError> {
    if !topo.solid(solid)?.inner_shells().is_empty() {
        return Ok(None);
    }
    let picked: HashSet<EdgeId> = edges.iter().copied().collect();
    let beside: Beside = edge_to_face_map(topo, solid)?
        .into_iter()
        .map(|(edge, faces)| (edge, faces.to_vec()))
        .collect();
    let mut corners = Vec::new();
    for &edge in edges {
        if let Some(corner) = corner(topo, &beside, &picked, edge, radius)? {
            if !clear(topo, solid, &corner)? {
                return Ok(None);
            }
            corners.push(corner);
        }
    }
    if corners.is_empty() {
        return Ok(None);
    }
    let Some((cut, rest)) = cut_at_feet(topo, solid, edges, &corners)? else {
        return Ok(None);
    };
    let Some(mut rounded) = rounded_with_kinks(topo, cut, &rest, radius)? else {
        log::debug!("fillet past tight corners: the rounds beside them are not made");
        return Ok(None);
    };
    for corner in &corners {
        let Some(next) = build(topo, rounded, corner)? else {
            log::debug!("fillet past tight corners: the corner is not as it was left");
            return Ok(None);
        };
        rounded = next;
    }
    // Its own edges and faces, the part's left as they were.
    let rounded = crate::copy::copy_solid(topo, rounded)?;
    let report = crate::validate::validate_solid(topo, rounded)?;
    if !report.is_valid() {
        log::debug!("fillet past tight corners: not valid: {:?}", report.issues);
        return Ok(None);
    }
    Ok(Some(rounded))
}

fn ends(topo: &Topology, edge: EdgeId) -> Result<[Point3; 2], OperationsError> {
    let data = topo.edge(edge)?;
    Ok([
        topo.vertex(data.start())?.point(),
        topo.vertex(data.end())?.point(),
    ])
}

/// The corner at `arc`, where it is one a round of `radius` cannot pass.
fn corner(
    topo: &Topology,
    beside: &Beside,
    picked: &HashSet<EdgeId>,
    arc: EdgeId,
    radius: f64,
) -> Result<Option<Corner>, OperationsError> {
    let data = topo.edge(arc)?;
    let EdgeCurve::Circle(circle) = data.curve() else {
        return Ok(None);
    };
    let bend = circle.radius();
    let Some(&[a, b]) = beside.get(&arc.index()).map(|faces| &faces[..]) else {
        return Ok(None);
    };
    if data.start() == data.end() || bend >= radius * (1.0 - 1e-9) {
        return Ok(None);
    }
    let (cap, wall) = if topo.face(a)?.surface().is_planar() {
        (a, b)
    } else {
        (b, a)
    };
    let (Some(up), FaceSurface::Cylinder(cylinder)) = (
        topo.face(cap)?.effective_plane_normal(),
        topo.face(wall)?.surface(),
    ) else {
        return Ok(None);
    };
    let Ok(up) = up.normalize() else {
        return Ok(None);
    };
    // A wall that stands square to the cap, the part inside its cylinder.
    if topo.face(wall)?.is_reversed() || cylinder.axis().cross(up).length() > SQUARE {
        return Ok(None);
    }
    let centre = circle.center();
    let arc_ends = [data.start(), data.end()];
    let [p0, p1] = ends(topo, arc)?;
    let (t0, t1) = data.curve().domain_with_endpoints(p0, p1);
    let middle = circle.evaluate(f64::midpoint(t0, t1)) - centre;
    let mut sides = Vec::with_capacity(2);
    for v in arc_ends {
        let start = topo.vertex(v)?.point();
        let (Ok(out), Some(line)) = (
            (start - centre).normalize(),
            line_at(topo, beside, picked, cap, (arc, v))?,
        ) else {
            return Ok(None);
        };
        let Some(&[a, b]) = beside.get(&line.index()).map(|faces| &faces[..]) else {
            return Ok(None);
        };
        let side = topo.face(if a == cap { b } else { a })?;
        let [p, q] = ends(topo, line)?;
        let far = if topo.edge(line)?.start() == v { q } else { p };
        let Ok(way) = (far - start).normalize() else {
            return Ok(None);
        };
        // The line runs on smoothly from the arc, away from it, under a wall
        // the arc's own is tangent to.
        let smooth = side
            .effective_plane_normal()
            .and_then(|n| n.normalize().ok())
            .is_some_and(|n| (n - out).length() <= AT);
        if !smooth || way.dot(out).abs() > AT || way.dot(middle) >= 0.0 {
            return Ok(None);
        }
        sides.push(Side {
            line,
            start,
            way,
            out,
        });
    }
    let Ok(sides) = <[Side; 2]>::try_from(sides) else {
        return Ok(None);
    };
    let half = 0.5 * sides[0].out.dot(sides[1].out).clamp(-1.0, 1.0).acos();
    if !(1e-3..1.5).contains(&half) || sides[0].line == sides[1].line {
        return Ok(None);
    }
    Ok(Some(Corner {
        arc,
        centre,
        bend,
        up,
        sides,
        half,
        radius,
    }))
}

/// The straight picked edge that runs on from `arc` at its vertex `v`, in a
/// wire of `cap`. `None` where another face meets the vertex too.
fn line_at(
    topo: &Topology,
    beside: &Beside,
    picked: &HashSet<EdgeId>,
    cap: FaceId,
    (arc, v): (EdgeId, VertexId),
) -> Result<Option<EdgeId>, OperationsError> {
    let data = topo.face(cap)?;
    for &wire in std::iter::once(&data.outer_wire()).chain(data.inner_wires()) {
        let wire = topo.wire(wire)?.edges();
        if !wire.iter().any(|oe| oe.edge() == arc) {
            continue;
        }
        for oe in wire {
            let edge = topo.edge(oe.edge())?;
            if oe.edge() == arc || (edge.start() != v && edge.end() != v) {
                continue;
            }
            let [a, b] = ends(topo, oe.edge())?;
            let straight = edge.curve().is_straight_between(a, b, TOL);
            return Ok((straight
                && picked.contains(&oe.edge())
                && beside.get(&oe.edge().index()).is_some_and(|f| f.len() == 2))
            .then_some(oe.edge()));
        }
    }
    Ok(None)
}

/// Whether nothing of the part but the walls about the corner lies in what
/// its round takes off.
fn clear(topo: &Topology, solid: SolidId, corner: &Corner) -> Result<bool, OperationsError> {
    let r = corner.radius;
    // Inside both walls, and on the corner's side of the two sections the
    // rounds beside it end on.
    let within = |p: Point3| {
        let d = p - corner.centre;
        let depth = -d.dot(corner.up);
        (-AT..=r + AT).contains(&depth)
            && corner.sides.iter().enumerate().all(|(k, side)| {
                (p - corner.foot(k)).dot(side.way) <= AT && (p - side.start).dot(side.out) <= AT
            })
    };
    let own = |p: Point3| {
        // The outline itself, and the two lines down the arc's ends.
        let d = p - corner.centre;
        let depth = -d.dot(corner.up);
        corner.sides.iter().any(|side| {
            let along = p - side.start;
            let across = along - corner.up * along.dot(corner.up);
            across.length() <= AT || (depth.abs() <= AT && along.dot(side.out).abs() <= AT)
        }) || (depth.abs() <= AT && ((d.length() - corner.bend).abs() <= AT))
    };
    for edge in solid_edges(topo, solid)? {
        if edge == corner.arc || corner.sides.iter().any(|side| side.line == edge) {
            continue;
        }
        let [a, b] = ends(topo, edge)?;
        let curve = topo.edge(edge)?.curve();
        let (t0, t1) = curve.domain_with_endpoints(a, b);
        let at = |k: u32, n: u32| {
            let t = (t1 - t0).madd(f64::from(k) / f64::from(n), t0);
            curve.evaluate_with_endpoints(t, a, b)
        };
        let length: f64 = (0..32).map(|k| (at(k + 1, 32) - at(k, 32)).length()).sum();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let n = (length / r * 32.0).ceil().clamp(32.0, 8192.0) as u32;
        if (0..=n).map(|k| at(k, n)).any(|p| within(p) && !own(p)) {
            log::debug!("fillet past tight corners: {edge:?} lies in the way");
            return Ok(false);
        }
    }
    // Each wall goes on down past the round.
    for side in &corner.sides {
        let mut down = false;
        for edge in solid_edges(topo, solid)? {
            let [a, b] = ends(topo, edge)?;
            for (a, b) in [(a, b), (b, a)] {
                down |= (a - side.start).length() <= AT
                    && (b - a).cross(corner.up).length() <= AT
                    && (a - b).dot(corner.up) > r + AT
                    && topo.edge(edge)?.curve().is_straight_between(a, b, TOL);
            }
        }
        if !down {
            return Ok(false);
        }
    }
    Ok(true)
}

/// A solid cut at the corners' feet, and the edges left to round on it.
type Cut = (SolidId, Vec<EdgeId>);

/// `solid` with its straight edges cut at the corners' feet, and the edges
/// to round on it: `edges` without the corners' arcs and the stretches from
/// them to the feet. `None` where two corners reach over one another.
fn cut_at_feet(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    corners: &[Corner],
) -> Result<Option<Cut>, OperationsError> {
    // How much of each line the corners take at its start and at its end.
    let mut taken: HashMap<EdgeId, [f64; 2]> = HashMap::new();
    for corner in corners {
        for side in &corner.sides {
            let [start, _] = ends(topo, side.line)?;
            let end = usize::from((start - side.start).length() > AT);
            taken.entry(side.line).or_default()[end] = corner.reach();
        }
    }
    let mut pieces: HashMap<EdgeId, Vec<EdgeId>> = HashMap::new();
    let mut middles: HashMap<EdgeId, EdgeId> = HashMap::new();
    for (&line, &[before, after]) in &taken {
        let data = topo.edge(line)?.clone();
        let [a, b] = ends(topo, line)?;
        let length = (b - a).length();
        if length - before - after <= AT.max(1e-4 * length) {
            return Ok(None);
        }
        let way = (b - a) * (1.0 / length);
        let mut stops = vec![data.start()];
        for (reach, p) in [(before, a + way * before), (after, b - way * after)] {
            if reach > 0.0 {
                stops.push(topo.add_vertex(Vertex::new(p, TOL)));
            }
        }
        stops.push(data.end());
        let run: Vec<EdgeId> = stops
            .windows(2)
            .map(|pair| topo.add_edge(Edge::new(pair[0], pair[1], EdgeCurve::Line)))
            .collect();
        middles.insert(line, run[usize::from(before > 0.0)]);
        pieces.insert(line, run);
    }
    let cut = with_wires(topo, solid, |_, _, wire| {
        if !wire.iter().any(|oe| pieces.contains_key(&oe.edge())) {
            return Ok(None);
        }
        let mut out = Vec::with_capacity(wire.len() + 2);
        for oe in wire {
            let Some(run) = pieces.get(&oe.edge()) else {
                out.push(*oe);
                continue;
            };
            let along = run.iter().map(|&e| OrientedEdge::new(e, oe.is_forward()));
            if oe.is_forward() {
                out.extend(along);
            } else {
                out.extend(along.rev());
            }
        }
        Ok(Some(out))
    })?;
    let arcs: HashSet<EdgeId> = corners.iter().map(|corner| corner.arc).collect();
    let rest = edges
        .iter()
        .filter(|edge| !arcs.contains(edge))
        .map(|edge| middles.get(edge).copied().unwrap_or(*edge))
        .collect();
    Ok(Some((cut, rest)))
}

/// `solid` with new faces where `wire_of` gives a wire of a face another run
/// of edges.
fn with_wires(
    topo: &mut Topology,
    solid: SolidId,
    wire_of: impl Fn(
        &Topology,
        FaceId,
        &[OrientedEdge],
    ) -> Result<Option<Vec<OrientedEdge>>, OperationsError>,
) -> Result<SolidId, OperationsError> {
    let mut faces = Vec::new();
    for face in solid_faces(topo, solid)? {
        let mut data = topo.face(face)?.clone();
        let mut changed = false;
        let wires: Vec<_> = std::iter::once(data.outer_wire())
            .chain(data.inner_wires().iter().copied())
            .collect();
        let mut kept = Vec::with_capacity(wires.len());
        for wire in wires {
            let edges = topo.wire(wire)?.edges().to_vec();
            kept.push(match wire_of(topo, face, &edges)? {
                Some(run) => {
                    changed = true;
                    topo.add_wire(Wire::new(run, true)?)
                }
                None => wire,
            });
        }
        if changed {
            data.set_outer_wire(kept.remove(0));
            *data.inner_wires_mut() = kept;
            faces.push(topo.add_face(data));
        } else {
            faces.push(face);
        }
    }
    let shell = topo.add_shell(Shell::new(faces)?);
    Ok(topo.add_solid(Solid::new(shell, Vec::new())))
}

/// `wire` with its one run of edges in `gone` replaced by edges of `new`.
/// `None` where those edges are no one run, or the new ones do not span it.
fn rerouted(
    topo: &Topology,
    wire: &[OrientedEdge],
    gone: &HashSet<EdgeId>,
    new: &[EdgeId],
) -> Result<Option<Vec<OrientedEdge>>, OperationsError> {
    let n = wire.len();
    let is_gone = |k: usize| gone.contains(&wire[k % n].edge());
    let starts: Vec<usize> = (0..n)
        .filter(|&k| is_gone(k) && !is_gone(k + n - 1))
        .collect();
    let &[start] = &starts[..] else {
        return Ok(None);
    };
    let len = (0..n).take_while(|&k| is_gone(start + k)).count();
    let from = |oe: &OrientedEdge| -> Result<VertexId, OperationsError> {
        let edge = topo.edge(oe.edge())?;
        Ok(if oe.is_forward() {
            edge.start()
        } else {
            edge.end()
        })
    };
    let (mut here, there) = (from(&wire[start])?, from(&wire[(start + len) % n])?);
    let mut out: Vec<OrientedEdge> = (len..n).map(|k| wire[(start + k) % n]).collect();
    let mut left = new.to_vec();
    while here != there {
        let mut next = None;
        for (i, &edge) in left.iter().enumerate() {
            let data = topo.edge(edge)?;
            if data.start() == here {
                next = Some((i, OrientedEdge::new(edge, true), data.end()));
            } else if data.end() == here {
                next = Some((i, OrientedEdge::new(edge, false), data.start()));
            }
        }
        let Some((i, oe, to)) = next else {
            return Ok(None);
        };
        left.remove(i);
        out.push(oe);
        here = to;
    }
    Ok(Some(out))
}

/// `solid`, whose rounds end at `corner`'s feet, with its corner rounded.
#[allow(clippy::too_many_lines)]
fn build(
    topo: &mut Topology,
    solid: SolidId,
    corner: &Corner,
) -> Result<Option<SolidId>, OperationsError> {
    let edges = solid_edges(topo, solid)?;
    let between = |topo: &Topology, p: Point3, q: Point3| -> Result<_, OperationsError> {
        let mut found = None;
        for &edge in &edges {
            let data = topo.edge(edge)?;
            let [a, b] = ends(topo, edge)?;
            for (a, b, from, to) in [
                (a, b, data.start(), data.end()),
                (b, a, data.end(), data.start()),
            ] {
                if (a - p).length() <= AT && (b - q).length() <= AT {
                    if found.is_some() {
                        return Ok(None);
                    }
                    found = Some((edge, [from, to]));
                }
            }
        }
        Ok(found)
    };
    let top = corner.top();
    let tip = corner.tip();
    let Some((arc, arc_ends)) = between(topo, corner.sides[0].start, corner.sides[1].start)? else {
        return Ok(None);
    };
    let mut gone: HashSet<EdgeId> = HashSet::from([arc]);
    let tip_v = topo.add_vertex(Vertex::new(tip, TOL));
    let mut top_v = None;
    let mut low = Vec::with_capacity(2);
    let mut sections = Vec::with_capacity(2);
    let mut ended = Vec::with_capacity(2);
    // The new edges each side's wall and round take, and the line down from
    // the arc's end, which the arc's own wall takes too.
    let mut walls = Vec::with_capacity(2);
    let mut drops = Vec::with_capacity(2);
    for (k, side) in corner.sides.iter().enumerate() {
        let (foot, start) = (corner.foot(k), side.start);
        let (Some((section, [at_top, at_foot])), Some((up, _)), Some((across, _)), Some((near, _))) = (
            between(topo, top, corner.down(foot))?,
            between(topo, corner.down(foot), foot)?,
            between(topo, top, foot)?,
            between(topo, foot, start)?,
        ) else {
            return Ok(None);
        };
        if *top_v.get_or_insert(at_top) != at_top {
            return Ok(None);
        }
        // The line down from the arc's end.
        let mut down = None;
        for &edge in &edges {
            let data = topo.edge(edge)?;
            let other = if data.start() == arc_ends[k] {
                data.end()
            } else if data.end() == arc_ends[k] {
                data.start()
            } else {
                continue;
            };
            if edge != arc && edge != near {
                if down.is_some() {
                    return Ok(None);
                }
                down = Some((edge, other, data.start() == arc_ends[k]));
            }
        }
        let Some((down, bottom, from_arc)) = down else {
            return Ok(None);
        };
        let p = corner.down(start);
        let v = topo.add_vertex(Vertex::new(p, TOL));
        let (a, b) = if from_arc { (v, bottom) } else { (bottom, v) };
        drops.push(topo.add_edge(Edge::new(a, b, EdgeCurve::Line)));
        walls.push(topo.add_edge(Edge::new(at_foot, v, EdgeCurve::Line)));
        let ball = corner.ball(start, k);
        let about = (p - ball).cross(tip - ball).normalize()?;
        let circle = Circle3D::new(ball, about, corner.radius)?;
        sections.push(topo.add_edge(Edge::new(v, tip_v, EdgeCurve::Circle(circle))));
        gone.extend([section, up, across, near, down]);
        ended.push([section, up, across]);
        low.push((v, p));
    }
    let Some(top_v) = top_v else {
        return Ok(None);
    };
    // The crease, on the ellipse the bisecting plane cuts both rounds in.
    let out = corner.outward();
    let middle = top - corner.up * corner.radius;
    let about = (top - middle).cross(out).normalize()?;
    let ellipse = Ellipse3D::new_with_ref(
        middle,
        about,
        corner.radius / corner.half.cos(),
        corner.radius,
        out,
    )?;
    let crease = topo.add_edge(Edge::new(top_v, tip_v, EdgeCurve::Ellipse(ellipse)));
    // The arc, moved down to the band's foot.
    let about = (low[0].1 - corner.down(corner.centre))
        .cross(low[1].1 - corner.down(corner.centre))
        .normalize()?;
    let circle = Circle3D::new(corner.down(corner.centre), about, corner.bend)?;
    let foot = topo.add_edge(Edge::new(low[0].0, low[1].0, EdgeCurve::Circle(circle)));

    // The flat ends of the two rounds go.
    let mut flat = Vec::new();
    for face in solid_faces(topo, solid)? {
        let wire = topo.wire(topo.face(face)?.outer_wire())?.edges();
        if wire.len() == 3
            && ended
                .iter()
                .any(|three| wire.iter().all(|oe| three.contains(&oe.edge())))
        {
            flat.push(face);
        }
    }
    if flat.len() != 2 {
        return Ok(None);
    }
    let new = [
        crease,
        foot,
        sections[0],
        sections[1],
        walls[0],
        walls[1],
        drops[0],
        drops[1],
    ];
    let broken = std::cell::Cell::new(false);
    let rounded = with_wires(topo, solid, |topo, face, wire| {
        if flat.contains(&face) || !wire.iter().any(|oe| gone.contains(&oe.edge())) {
            return Ok(None);
        }
        // The edges this face takes: a side's wall, its round, the arc's
        // wall, or none.
        let has = |edge: EdgeId| wire.iter().any(|oe| oe.edge() == edge);
        let mut takes = Vec::new();
        for k in 0..2 {
            let [section, up, across] = ended[k];
            if has(section) {
                takes = vec![crease, sections[k], walls[k]];
            } else if has(up) {
                takes = vec![walls[k], drops[k]];
            } else if has(across) {
                takes = Vec::new();
            } else if has(arc) {
                takes = vec![drops[0], foot, drops[1]];
            }
        }
        let run = rerouted(topo, wire, &gone, &takes)?;
        broken.set(broken.get() || run.is_none());
        Ok(run)
    })?;
    if broken.get() {
        return Ok(None);
    }
    // The band, its edges run against the faces they border.
    let mut used: HashMap<EdgeId, bool> = HashMap::new();
    let mut faces = Vec::new();
    for face in solid_faces(topo, rounded)? {
        if flat.contains(&face) {
            continue;
        }
        faces.push(face);
        let data = topo.face(face)?;
        for oe in topo.wire(data.outer_wire())?.edges() {
            if new.contains(&oe.edge()) {
                used.insert(oe.edge(), oe.is_forward() != data.is_reversed());
            }
        }
    }
    let surface = band(corner)?;
    let (u, v) = (0.5, 0.5);
    let ball = corner.down(corner.centre) - out * (corner.radius - corner.bend);
    let reversed = surface.normal(u, v)?.dot(surface.evaluate(u, v) - ball) < 0.0;
    let Some(&forward) = used.get(&foot) else {
        return Ok(None);
    };
    // Seen from outside the band runs its foot the other way than the wall.
    let forward = forward == reversed;
    let ring = if forward {
        vec![
            OrientedEdge::new(foot, true),
            OrientedEdge::new(sections[1], true),
            OrientedEdge::new(sections[0], false),
        ]
    } else {
        vec![
            OrientedEdge::new(foot, false),
            OrientedEdge::new(sections[0], true),
            OrientedEdge::new(sections[1], false),
        ]
    };
    let ring = topo.add_wire(Wire::new(ring, true)?);
    let mut face = Face::new(ring, Vec::new(), FaceSurface::Nurbs(surface));
    face.set_reversed(reversed);
    faces.push(topo.add_face(face));
    let shell = topo.add_shell(Shell::new(faces)?);
    Ok(Some(topo.add_solid(Solid::new(shell, Vec::new()))))
}

/// The band round the corner: the round's section turned about the arc's
/// axis, `u` round it and `v` from the foot up to the axis.
fn band(corner: &Corner) -> Result<NurbsSurface, OperationsError> {
    let down = corner.down(corner.centre);
    // The section, as distances out from the axis and up from the foot.
    let (c, r) = (corner.bend, corner.radius);
    let up = (corner.tip() - down).dot(corner.up);
    // Its two ends' tangents meet over the foot's end.
    let lean = (up / r).clamp(-1.0, 1.0).asin();
    let knee = r * (0.5 * lean).tan();
    let profile = [(c, 0.0, 1.0), (c, knee, (0.5 * lean).cos()), (0.0, up, 1.0)];
    let wide = corner.half.cos();
    let ways = [
        (corner.sides[0].out, 1.0),
        (corner.outward() * (1.0 / wide), wide),
        (corner.sides[1].out, 1.0),
    ];
    let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let points = ways
        .iter()
        .map(|&(way, _)| {
            profile
                .iter()
                .map(|&(x, z, _)| down + way * x + corner.up * z)
                .collect()
        })
        .collect();
    let weights = ways
        .iter()
        .map(|&(_, w)| profile.iter().map(|&(_, _, s)| w * s).collect())
        .collect();
    Ok(NurbsSurface::new(
        2,
        2,
        knots.clone(),
        knots,
        points,
        weights,
    )?)
}
