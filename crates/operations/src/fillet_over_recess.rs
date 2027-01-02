//! Rounds an open recess runs into.
//!
//! A recess (a dish, a pocket) whose mouth reaches under a round of an edge
//! beside it cuts the round's contact with the face it opens in, and may cut
//! the crease that face ends on. The walking engine cannot end a round on the
//! recess's rim. But the part is the same part with the recess filled, less
//! the recess: so it is filled, the edges are rounded on the filled part,
//! where nothing is in their way, and the recess is cut out again.
//!
//! Filling closes the faces round the rim: a rim that is a hole in one face
//! goes, and one that bites into two faces across their straight common edge
//! has that edge run on across it (a curved one, a side of one of the faces'
//! surfaces, as that side). The tool that cuts the recess back is its
//! own floor and sides, each side carried on past the rim (a plane is its own
//! continuation; a B-spline runs on as the polynomials of its last span) and
//! then straight up, so the rim is an ordinary crossing of two surfaces and
//! not an edge of one lying in the other.
//!
//! The recess stands beside the rounded edges, on their own faces. One that
//! does not (a bore inside the part, in the round's way) is not looked at.

use std::collections::{HashMap, HashSet};

use brepkit_math::madd::Madd;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::knot_ops::curve_split;
use brepkit_math::nurbs::projection::project_point_to_curve;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::traits::ParametricSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{edge_to_face_map, solid_faces};
use brepkit_topology::face::{Face, FaceId, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::vertex::{Vertex, VertexId};
use brepkit_topology::wire::{OrientedEdge, Wire};

use crate::OperationsError;
use crate::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use crate::classify::PointClassification;

/// More recesses than this are not tried.
const MOST_RECESSES: usize = 4;

/// How far past its rim a side is carried on, over how deep it is.
const PAST_RIM: f64 = 0.25;

/// How far the pieces of one line, or the ends of two sides' continuations,
/// may lie apart.
const APART: f64 = 1e-6;

/// The most an edge is said to lie off its faces: past this a boolean does not
/// take it for a crossing.
const MOST_TOLD: f64 = 1e-3;

/// How far off an edge of its surface's domain, over the domain's length, a
/// side's edge along it may read: an edge is on its surface to a file's digits.
const ON_EDGE: f64 = 1e-4;

/// How far the part cut back out of its filling may be off its volume, as a
/// share of the filling. What a tool takes besides can be little beside a
/// large part.
const SAME: f64 = 1e-4;

/// The rounding of a part's volume, as a share of it.
const ROUNDING: f64 = 1e-9;

/// Points an edge is read at.
const SAMPLES: u32 = 8;

/// `edges` of `solid` rounded at `radius` with a recess in their faces filled
/// first and cut out again after. `None` where no recess opens in a face
/// beside them that can be filled and cut back exactly, the rounds do not
/// build on the filled part either, or the result is not whole.
///
/// # Errors
///
/// Returns an error if a topology lookup fails.
pub fn fillet_over_recess(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
) -> Result<Option<SolidId>, OperationsError> {
    if !topo.solid(solid)?.inner_shells().is_empty() {
        return Ok(None);
    }
    for recess in recesses(topo, solid, edges)?
        .into_iter()
        .take(MOST_RECESSES)
    {
        let Some(filled) = fill(topo, solid, &recess, edges)? else {
            log::debug!("fillet over a recess: it cannot be filled");
            continue;
        };
        let Some(tool) = tool(topo, solid, filled, &recess)? else {
            log::debug!("fillet over a recess: it has no tool");
            continue;
        };
        let Some(rounded) = crate::blend_ops::rounded_with_kinks(topo, filled, edges, radius)?
        else {
            log::debug!("fillet over a recess: the filled part does not round");
            continue;
        };
        let Some(cut) = cut_out(topo, solid, filled, rounded, &[tool], radius)? else {
            continue;
        };
        if is_whole(topo, solid, filled, rounded, cut, radius)? {
            return Ok(Some(cut));
        }
    }
    Ok(None)
}

/// `rounded` with `tools` cut out of it. `None` where one does not cut, or
/// where the tools take more off the `filled` part than what filled `solid`:
/// they reach out of the part past the mouth, and it may stand over them.
pub fn cut_out(
    topo: &mut Topology,
    solid: SolidId,
    filled: SolidId,
    rounded: SolidId,
    tools: &[SolidId],
    radius: f64,
) -> Result<Option<SolidId>, OperationsError> {
    let mut cuts = [filled, rounded];
    for part in &mut cuts {
        for &tool in tools {
            let exact = BooleanOptions {
                mesh_fallback: false,
                ..BooleanOptions::default()
            };
            *part = match boolean_with_options(topo, BooleanOp::Cut, *part, tool, exact) {
                Ok(cut) => cut,
                Err(e) => {
                    log::debug!("fillet over a hole or recess: cutting it back failed: {e}");
                    return Ok(None);
                }
            };
        }
    }
    let [again, cut] = cuts;
    let volume = |s| crate::measure::solid_volume(topo, s, 1e-2 * radius);
    let (was, now) = (volume(solid)?, volume(again)?);
    let filling = (volume(filled)? - was).abs();
    if (was - now).abs() > SAME.madd(filling, ROUNDING * was) {
        log::debug!(
            "fillet over a hole or recess: the tools take {} too much",
            was - now
        );
        return Ok(None);
    }
    Ok(Some(cut))
}

/// Whether `cut` is valid, one piece, and lighter than `solid` by no more
/// than the rounds take off the `filled` part.
pub fn is_whole(
    topo: &mut Topology,
    solid: SolidId,
    filled: SolidId,
    rounded: SolidId,
    cut: SolidId,
    radius: f64,
) -> Result<bool, OperationsError> {
    if !crate::validate::validate_solid(topo, cut)?.is_valid() {
        log::debug!("fillet over a hole or recess: the result is not valid");
        return Ok(false);
    }
    if crate::compound_ops::solid_pieces(topo, cut)?.len() != 1 {
        log::debug!("fillet over a hole or recess: the result is in pieces");
        return Ok(false);
    }
    let volume = |s| crate::measure::solid_volume(topo, s, 1e-2 * radius);
    let whole = volume(filled)?;
    let taken = volume(solid)? - volume(cut)?;
    let most = whole - volume(rounded)?;
    if taken <= 0.0 || taken > most + 1e-4 * whole {
        log::debug!("fillet over a hole or recess: took off {taken}, at most {most} expected");
        return Ok(false);
    }
    Ok(true)
}

/// A recess: its faces, and the edges round its mouth.
#[derive(Debug)]
pub struct Recess {
    /// Its floor and sides.
    pub faces: HashSet<FaceId>,
    /// The edges they share with the faces it opens in.
    pub rim: HashSet<EdgeId>,
}

/// The recesses opening in a face beside one of `edges`: faces joined by
/// edges that are not convex, two at least, none of them with one of `edges`.
fn recesses(
    topo: &Topology,
    solid: SolidId,
    edges: &[EdgeId],
) -> Result<Vec<Recess>, OperationsError> {
    let uses = edge_to_face_map(topo, solid)?;
    let faces = solid_faces(topo, solid)?;
    let mut beside: HashSet<FaceId> = HashSet::new();
    for edge in edges {
        beside.extend(uses.get(&edge.index()).into_iter().flatten());
    }
    let mut joined: HashMap<FaceId, Vec<FaceId>> = HashMap::new();
    let mut convex: Vec<(EdgeId, FaceId, FaceId)> = Vec::new();
    let mut seen: HashSet<EdgeId> = HashSet::new();
    for &face in &faces {
        for edge in brepkit_topology::explorer::face_edges(topo, face)? {
            if !seen.insert(edge) {
                continue;
            }
            let Some(&[a, b]) = uses.get(&edge.index()).map(AsRef::as_ref) else {
                continue;
            };
            if a == b {
                continue;
            }
            if crate::blend_ops::is_convex(topo, edge, a, b)? {
                convex.push((edge, a, b));
            } else {
                joined.entry(a).or_default().push(b);
                joined.entry(b).or_default().push(a);
            }
        }
    }
    let mut found = Vec::new();
    let mut reached: HashSet<FaceId> = HashSet::new();
    for &start in &faces {
        if reached.contains(&start) {
            continue;
        }
        let mut group = HashSet::from([start]);
        let mut open = vec![start];
        while let Some(face) = open.pop() {
            for &next in joined.get(&face).into_iter().flatten() {
                if group.insert(next) {
                    open.push(next);
                }
            }
        }
        reached.extend(&group);
        if group.len() < 2 || group.iter().any(|f| beside.contains(f)) {
            continue;
        }
        let mut rim = HashSet::new();
        let mut opens_beside = false;
        for &(edge, a, b) in &convex {
            if group.contains(&a) == group.contains(&b) {
                continue;
            }
            let host = if group.contains(&a) { b } else { a };
            opens_beside |= beside.contains(&host);
            rim.insert(edge);
        }
        if opens_beside {
            found.push(Recess { faces: group, rim });
        }
    }
    Ok(found)
}

/// Where an oriented edge starts and ends.
pub fn ends(topo: &Topology, oe: OrientedEdge) -> Result<(VertexId, VertexId), OperationsError> {
    let edge = topo.edge(oe.edge())?;
    Ok(if oe.is_forward() {
        (edge.start(), edge.end())
    } else {
        (edge.end(), edge.start())
    })
}

/// Points along an edge, its ends among them.
pub fn samples(topo: &Topology, edge: EdgeId) -> Result<Vec<Point3>, OperationsError> {
    points_along(topo, edge, SAMPLES)
}

/// The ends of `spans` even spans of an edge's parameter.
pub fn points_along(
    topo: &Topology,
    edge: EdgeId,
    spans: u32,
) -> Result<Vec<Point3>, OperationsError> {
    let edge = topo.edge(edge)?;
    let (p, q) = (
        topo.vertex(edge.start())?.point(),
        topo.vertex(edge.end())?.point(),
    );
    let (t0, t1) = edge.curve().domain_with_endpoints(p, q);
    Ok((0..=spans)
        .map(|k| {
            let t = t0 + (t1 - t0) * f64::from(k) / f64::from(spans);
            edge.curve().evaluate_with_endpoints(t, p, q)
        })
        .collect())
}

/// How far `p` lies from the line through `a` and `b`.
fn off_line(p: Point3, a: Point3, b: Point3) -> f64 {
    (b - a)
        .normalize()
        .map_or(f64::INFINITY, |along| (p - a).cross(along).length())
}

/// Whether an edge's curve lies on the line through its ends `a` and `b`. A
/// loft writes a straight edge as a B-spline, which runs on past the ends
/// where the edge was cut shorter.
fn on_line(curve: &EdgeCurve, a: Point3, b: Point3) -> bool {
    match curve {
        EdgeCurve::Line => true,
        EdgeCurve::NurbsCurve(curve) => {
            curve.weights().iter().all(|&w| w > 0.0)
                && curve
                    .control_points()
                    .iter()
                    .all(|&p| off_line(p, a, b) <= APART)
        }
        EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => false,
    }
}

/// How far `p` lies from a surface.
fn off_surface(surface: &FaceSurface, p: Point3) -> f64 {
    match surface {
        FaceSurface::Plane { normal, d } => (normal.dot(p - Point3::new(0.0, 0.0, 0.0)) - d).abs(),
        curved => curved
            .project_point(p)
            .and_then(|(u, v)| curved.evaluate(u, v))
            .map_or(f64::INFINITY, |q| (q - p).length()),
    }
}

/// `wire` turned to start with its one run of edges in `set`, and how many
/// they are. `None` where it has no such run, or several.
fn run_first(wire: &[OrientedEdge], set: &HashSet<EdgeId>) -> Option<(Vec<OrientedEdge>, usize)> {
    let n = wire.len();
    let within = |k: usize| set.contains(&wire[k % n].edge());
    let mut starts = (0..n).filter(|&k| within(k) && !within(k + n - 1));
    let start = starts.next()?;
    if starts.next().is_some() {
        return None;
    }
    let mut turned = wire.to_vec();
    turned.rotate_left(start);
    let count = turned
        .iter()
        .take_while(|o| set.contains(&o.edge()))
        .count();
    Some((turned, count))
}

/// The part with the recess filled: its faces gone, and the faces round its
/// rim closed over it.
///
/// # Errors
///
/// Returns an error if a topology lookup fails.
pub fn fill(
    topo: &mut Topology,
    solid: SolidId,
    recess: &Recess,
    picked: &[EdgeId],
) -> Result<Option<SolidId>, OperationsError> {
    let mut kept = Vec::new();
    // Hosts whose hole the rim is, and those it bites into: the face, its
    // outline from the rim's run on, and the run's length.
    let mut holed = Vec::new();
    let mut bitten = Vec::new();
    for face in solid_faces(topo, solid)? {
        if recess.faces.contains(&face) {
            continue;
        }
        let data = topo.face(face)?;
        let on_rim = |wire| -> Result<(usize, usize), OperationsError> {
            let edges = topo.wire(wire)?.edges();
            let rim = edges.iter().filter(|o| recess.rim.contains(&o.edge()));
            Ok((rim.count(), edges.len()))
        };
        let mut holes = Vec::new();
        for &hole in data.inner_wires() {
            match on_rim(hole)? {
                (0, _) => holes.push(hole),
                (rim, all) if rim == all => {}
                _ => return Ok(None),
            }
        }
        if on_rim(data.outer_wire())?.0 > 0 {
            let outline = topo.wire(data.outer_wire())?.edges();
            let Some((outline, run)) = run_first(outline, &recess.rim) else {
                return Ok(None);
            };
            if holes.len() != data.inner_wires().len() || outline.len() < run + 3 {
                return Ok(None);
            }
            bitten.push((face, outline, run));
        } else if holes.len() == data.inner_wires().len() {
            kept.push(face);
        } else {
            holed.push((face, holes));
        }
    }
    match (holed.as_slice(), bitten.as_slice()) {
        ([(face, holes)], []) => {
            let mut data = topo.face(*face)?.clone();
            data.inner_wires_mut().clone_from(holes);
            kept.push(topo.add_face(data));
        }
        ([], [a, b]) => {
            // The common edge's two pieces, either side of the rim's bite.
            let pieces = |(_, outline, run): &(FaceId, Vec<OrientedEdge>, usize)| {
                (outline[*run], outline[outline.len() - 1])
            };
            let (after, before) = pieces(a);
            let (after_b, before_b) = pieces(b);
            // One of the faces may be stored facing in, and run it the same way.
            let alike = after.edge() == after_b.edge() && before.edge() == before_b.edge();
            let across = after.edge() == before_b.edge() && before.edge() == after_b.edge();
            if !(alike || across)
                || after.edge() == before.edge()
                || picked.contains(&after.edge())
                || picked.contains(&before.edge())
            {
                return Ok(None);
            }
            let (from, to) = (ends(topo, before)?.0, ends(topo, after)?.1);
            let Some((whole, with)) = whole_edge(topo, [a.0, b.0], [before, after], from, to)?
            else {
                return Ok(None);
            };
            for ((face, outline, run), forward) in [(a, with), (b, with == alike)] {
                let mut wire = vec![OrientedEdge::new(whole, forward)];
                wire.extend_from_slice(&outline[run + 1..outline.len() - 1]);
                let wire = topo.add_wire(Wire::new(wire, true)?);
                let mut data = topo.face(*face)?.clone();
                data.set_outer_wire(wire);
                kept.push(topo.add_face(data));
            }
        }
        _ => return Ok(None),
    }
    let shell = topo.add_shell(Shell::new(kept)?);
    let filled = topo.add_solid(Solid::new(shell, vec![]));
    let valid = crate::validate::validate_solid(topo, filled)?.is_valid();
    Ok(valid.then_some(filled))
}

/// The common edge of `faces` whose two `pieces`, in the order the first of
/// them runs along it, a bite has parted, whole from `from` to `to`; and
/// whether it runs that way. A straight one is a line. A curved one is a side
/// of one of the faces' B-spline surfaces, where both pieces lie on it.
fn whole_edge(
    topo: &mut Topology,
    faces: [FaceId; 2],
    pieces: [OrientedEdge; 2],
    from: VertexId,
    to: VertexId,
) -> Result<Option<(EdgeId, bool)>, OperationsError> {
    let (p, q) = (topo.vertex(from)?.point(), topo.vertex(to)?.point());
    let on = pieces.map(|piece| samples(topo, piece.edge()));
    let [before, after] = on;
    let on = [before?, after?];
    let farthest = |surface: &FaceSurface, points: &[Point3]| {
        let off = points.iter().map(|&at| off_surface(surface, at));
        off.fold(0.0, f64::max)
    };
    if from != to && on.iter().flatten().all(|&at| off_line(at, p, q) <= APART) {
        let along: Vec<Point3> = (0..=SAMPLES)
            .map(|k| p + (q - p) * (f64::from(k) / f64::from(SAMPLES)))
            .collect();
        for face in faces {
            if farthest(topo.face(face)?.surface(), &along) > APART {
                return Ok(None);
            }
        }
        let whole = topo.add_edge(Edge::new(from, to, EdgeCurve::Line));
        return Ok(Some((whole, true)));
    }
    let mut loose: Option<f64> = None;
    for piece in pieces {
        let own = topo.edge(piece.edge())?.tolerance();
        loose = own.map_or(loose, |t| Some(loose.map_or(t, |l| l.max(t))));
    }
    // Where the bite parts them, a file may have their vertices on the other
    // face, off this one by some of its digits: those go with the bite.
    let between = [&on[0], &on[1]].map(|points| &points[1..points.len() - 1]);
    let mut sides = Vec::new();
    for face in faces {
        if let FaceSurface::Nurbs(surface) = topo.face(face)?.surface() {
            sides.extend(side_curves(surface));
        }
    }
    for side in sides {
        let (t0, t1) = side.domain();
        let near = 1e-9 * (t1 - t0);
        let mut at = Vec::new();
        for &point in between.into_iter().flatten() {
            let foot = project_point_to_curve(&side, point, 1e-10)?;
            if foot.distance > APART {
                break;
            }
            at.push(foot.parameter);
        }
        if at.len() < between.iter().map(|points| points.len()).sum() {
            continue;
        }
        // Where the pieces' middles lie along it, for which way it runs.
        let middle = SAMPLES as usize / 2;
        let forward = at[middle] < at[between[0].len() + middle];
        let (a, b) = if forward { (p, q) } else { (q, p) };
        let whole = if from == to {
            ((side.evaluate(t0) - a).length() <= APART && (side.evaluate(t1) - b).length() <= APART)
                .then_some(side)
        } else {
            let (first, last) = (
                project_point_to_curve(&side, a, 1e-10)?,
                project_point_to_curve(&side, b, 1e-10)?,
            );
            let (from, to) = (first.parameter, last.parameter);
            let inside = first.distance.max(last.distance) <= APART
                && at.iter().all(|t| (from - near..=to + near).contains(t));
            inside.then(|| stretch(&side, from, to)).flatten()
        };
        let Some(whole) = whole else {
            continue;
        };
        // A file's edge lies off its faces by some of its digits: the stretch
        // across the bite by no more than the pieces either side of it.
        let (t0, t1) = whole.domain();
        let count = 8 * SAMPLES;
        let along: Vec<Point3> = (0..=count)
            .map(|k| whole.evaluate(t0 + (t1 - t0) * f64::from(k) / f64::from(count)))
            .collect();
        let mut lies = true;
        let mut off: f64 = 0.0;
        for face in faces {
            let surface = topo.face(face)?.surface();
            let stored = farthest(surface, &on.concat());
            let stretch = farthest(surface, &along);
            lies &= stretch <= (4.0 * stored).max(APART);
            off = off.max(stretch);
        }
        if !lies {
            continue;
        }
        let (start, end) = if forward { (from, to) } else { (to, from) };
        let mut edge = Edge::new(start, end, EdgeCurve::NurbsCurve(whole));
        // A tool's sides cross it off its faces by as much: the boolean is
        // told, as far as it reads an edge's own distance.
        let told = (2.0 * off).min(MOST_TOLD);
        edge.set_tolerance(if told > APART {
            Some(loose.map_or(told, |t| t.max(told)))
        } else {
            loose
        });
        return Ok(Some((topo.add_edge(edge), forward)));
    }
    Ok(None)
}

/// The stretch of `curve` between two of its parameters.
fn stretch(curve: &NurbsCurve, from: f64, to: f64) -> Option<NurbsCurve> {
    let (min, max) = curve.domain();
    let near = 1e-9 * (max - min);
    if to - from <= near {
        return None;
    }
    let mut own = curve.clone();
    if to < max - near {
        own = curve_split(&own, to).ok()?.0;
    }
    if from > min + near {
        own = curve_split(&own, from).ok()?.1;
    }
    Some(own)
}

/// The curves along the four sides of a B-spline surface, where its knots end
/// on them.
fn side_curves(surface: &NurbsSurface) -> Vec<NurbsCurve> {
    let (net, weights) = (surface.control_points(), surface.weights());
    let clamped = |knots: &[f64], degree: usize, last: bool| {
        let n = knots.len();
        let ends = if last {
            &knots[n - degree - 1..]
        } else {
            &knots[..=degree]
        };
        ends.iter()
            .all(|&k| (k - ends[0]).abs() <= 1e-12 * (knots[n - 1] - knots[0]))
    };
    let (rows, columns) = (net.len(), net[0].len());
    let mut sides = Vec::new();
    for (row, last) in [(0, false), (rows - 1, true)] {
        if clamped(surface.knots_u(), surface.degree_u(), last) {
            sides.push(NurbsCurve::new(
                surface.degree_v(),
                surface.knots_v().to_vec(),
                net[row].clone(),
                weights[row].clone(),
            ));
        }
    }
    for (column, last) in [(0, false), (columns - 1, true)] {
        if clamped(surface.knots_v(), surface.degree_v(), last) {
            sides.push(NurbsCurve::new(
                surface.degree_u(),
                surface.knots_u().to_vec(),
                net.iter().map(|row| row[column]).collect(),
                weights.iter().map(|row| row[column]).collect(),
            ));
        }
    }
    sides.into_iter().filter_map(Result::ok).collect()
}

/// A side of the recess: its face, and its outline from the rim's end on:
/// down one straight edge, along the floor, and up another.
struct Side {
    face: FaceId,
    down: OrientedEdge,
    base: Vec<OrientedEdge>,
    up: OrientedEdge,
}

/// A straight edge between two sides carried on past the rim: its foot, the
/// edge up to its far end, and the edge on from there to the tool's top.
#[derive(Clone, Copy)]
struct Corner {
    far: VertexId,
    edge: EdgeId,
    top: VertexId,
    riser: EdgeId,
}

/// The recess as a solid reaching out of the part: its floor and its sides
/// carried on past the rim, walls up from them, and a flat top.
#[allow(clippy::too_many_lines)]
fn tool(
    topo: &mut Topology,
    solid: SolidId,
    filled: SolidId,
    recess: &Recess,
) -> Result<Option<SolidId>, OperationsError> {
    let mut sides = Vec::new();
    let mut floor = Vec::new();
    for face in solid_faces(topo, solid)? {
        if !recess.faces.contains(&face) {
            continue;
        }
        let data = topo.face(face)?;
        let outline = topo.wire(data.outer_wire())?.edges();
        if !outline.iter().any(|o| recess.rim.contains(&o.edge())) {
            floor.push(face);
            continue;
        }
        let Some((outline, run)) = run_first(outline, &recess.rim) else {
            return Ok(None);
        };
        if !data.inner_wires().is_empty() || outline.len() < run + 3 {
            return Ok(None);
        }
        let last = outline.len() - 1;
        sides.push(Side {
            face,
            down: outline[run],
            base: outline[run + 1..last].to_vec(),
            up: outline[last],
        });
    }
    // Out of the recess is off its flat floor.
    let mut out = None;
    for &face in &floor {
        let data = topo.face(face)?;
        if let FaceSurface::Plane { normal, .. } = data.surface() {
            out = Some(if data.is_reversed() {
                -*normal
            } else {
                *normal
            });
            break;
        }
    }
    let (Some(out), false) = (out, sides.is_empty()) else {
        return Ok(None);
    };
    let up = |p: Point3| out.dot(p - Point3::new(0.0, 0.0, 0.0));

    // How high the floor and the rim reach.
    let mut low = f64::INFINITY;
    let mut high = f64::NEG_INFINITY;
    for side in &sides {
        for oe in &side.base {
            for p in samples(topo, oe.edge())? {
                low = low.min(up(p));
            }
        }
    }
    for &edge in &recess.rim {
        for p in samples(topo, edge)? {
            high = high.max(up(p));
        }
    }
    let depth = high - low;
    if depth <= APART {
        return Ok(None);
    }

    // The B-spline sides, each carried on by the same length in its own
    // parameter, that of the farthest reach of the rim over them all.
    let mut spline_reach = 0.0_f64;
    let mut based = HashMap::new();
    for side in &sides {
        if let FaceSurface::Nurbs(surface) = topo.face(side.face)?.surface() {
            let Some(base) = base_side(topo, surface, side)? else {
                return Ok(None);
            };
            let outline = topo.wire(topo.face(side.face)?.outer_wire())?.edges();
            for oe in outline.iter().filter(|o| recess.rim.contains(&o.edge())) {
                for p in samples(topo, oe.edge())? {
                    spline_reach = spline_reach.max(base.along(surface, p));
                }
            }
            based.insert(side.face, base);
        } else if !matches!(topo.face(side.face)?.surface(), FaceSurface::Plane { .. }) {
            return Ok(None);
        }
    }
    let reach = spline_reach * (1.0 + PAST_RIM);
    let mut carried: HashMap<FaceId, (NurbsSurface, NurbsCurve)> = HashMap::new();
    for (&face, base) in &based {
        let FaceSurface::Nurbs(surface) = topo.face(face)?.surface() else {
            return Ok(None);
        };
        let Some(on) = base.carried_on(surface, reach) else {
            return Ok(None);
        };
        carried.insert(face, on);
    }

    // Where each straight edge between two sides ends once carried on: at the
    // B-spline side's corner where there is one, else past the rim's height.
    let mut far: HashMap<EdgeId, (VertexId, Point3)> = HashMap::new();
    for side in &sides {
        for (oe, is_down) in [(side.down, true), (side.up, false)] {
            let (from, to) = ends(topo, oe)?;
            let (rim_end, foot) = if is_down { (from, to) } else { (to, from) };
            let (p, q) = (topo.vertex(foot)?.point(), topo.vertex(rim_end)?.point());
            if !on_line(topo.edge(oe.edge())?.curve(), p, q) {
                return Ok(None);
            }
            let rise = up(q) - up(p);
            if rise <= 1e-3 * (q - p).length() {
                return Ok(None);
            }
            let at = if let Some((_, curve)) = carried.get(&side.face) {
                let (t0, t1) = curve.domain();
                let (a, b) = (curve.evaluate(t0), curve.evaluate(t1));
                if off_line(a, p, q) < off_line(b, p, q) {
                    a
                } else {
                    b
                }
            } else if far.contains_key(&oe.edge()) {
                continue;
            } else if sides.iter().any(|other| {
                carried.contains_key(&other.face)
                    && (other.down.edge() == oe.edge() || other.up.edge() == oe.edge())
            }) {
                // The B-spline side across the edge sets it.
                continue;
            } else {
                p + (q - p) * ((high + PAST_RIM * depth - up(p)) / rise)
            };
            if off_line(at, p, q) > APART {
                return Ok(None);
            }
            match far.get(&oe.edge()) {
                Some(&(_, known)) if (known - at).length() > APART => return Ok(None),
                Some(_) => {}
                None => {
                    far.insert(oe.edge(), (foot, at));
                }
            }
        }
    }
    let ceiling = far
        .values()
        .map(|&(_, at)| up(at))
        .fold(high, f64::max)
        .max(high_of(topo, filled, up)?)
        + PAST_RIM * depth;
    let lift = |p: Point3| p + out * (ceiling - up(p));
    // What is carried on must stand clear of the part.
    let mut clear = Vec::new();
    for &(_, at) in far.values() {
        clear.push(at);
    }
    for (_, curve) in carried.values() {
        let (t0, t1) = curve.domain();
        clear.extend(
            (0..=SAMPLES)
                .map(|k| curve.evaluate(t0 + (t1 - t0) * f64::from(k) / f64::from(SAMPLES))),
        );
    }
    let deflection = 1e-2 * depth;
    for p in clear {
        for at in [p, p + (lift(p) - p) * 0.5] {
            let class = crate::classify::classify_point(topo, filled, at, deflection, APART)?;
            if class != PointClassification::Outside {
                return Ok(None);
            }
        }
    }

    let mut corners: HashMap<EdgeId, Corner> = HashMap::new();
    let mut lines: Vec<EdgeId> = far.keys().copied().collect();
    lines.sort_unstable_by_key(|e| e.index());
    for line in lines {
        let (foot, at) = far[&line];
        let far_end = topo.add_vertex(Vertex::new(at, 1e-7));
        let top = topo.add_vertex(Vertex::new(lift(at), 1e-7));
        corners.insert(
            line,
            Corner {
                far: far_end,
                edge: topo.add_edge(Edge::new(foot, far_end, EdgeCurve::Line)),
                top,
                riser: topo.add_edge(Edge::new(far_end, top, EdgeCurve::Line)),
            },
        );
    }

    let mut faces = Vec::new();
    let mut top_edges = Vec::new();
    for side in &sides {
        let (Some(&down), Some(&rise)) =
            (corners.get(&side.down.edge()), corners.get(&side.up.edge()))
        else {
            return Ok(None);
        };
        let data = topo.face(side.face)?.clone();
        // The far edge, its image at the top, the side's surface carried on
        // and the wall's over it.
        let (p, q) = (
            topo.vertex(rise.far)?.point(),
            topo.vertex(down.far)?.point(),
        );
        let (start, end, far_curve, top_curve, surface, wall) =
            if let Some((surface, curve)) = carried.get(&side.face) {
                let first = curve.evaluate(curve.domain().0);
                let runs_with = (first - p).length() <= (first - q).length();
                let raised: Vec<Point3> = curve.control_points().iter().map(|&c| lift(c)).collect();
                let top = NurbsCurve::new(
                    curve.degree(),
                    curve.knots().to_vec(),
                    raised.clone(),
                    curve.weights().to_vec(),
                )?;
                let wall = NurbsSurface::new(
                    1,
                    curve.degree(),
                    vec![0.0, 0.0, 1.0, 1.0],
                    curve.knots().to_vec(),
                    vec![curve.control_points().to_vec(), raised],
                    vec![curve.weights().to_vec(); 2],
                )?;
                let (start, end) = if runs_with {
                    (rise, down)
                } else {
                    (down, rise)
                };
                (
                    start,
                    end,
                    EdgeCurve::NurbsCurve(curve.clone()),
                    EdgeCurve::NurbsCurve(top),
                    FaceSurface::Nurbs(surface.clone()),
                    FaceSurface::Nurbs(wall),
                )
            } else {
                let normal = (q - p).cross(out).normalize()?;
                let wall = FaceSurface::Plane {
                    normal,
                    d: normal.dot(p - Point3::new(0.0, 0.0, 0.0)),
                };
                (
                    rise,
                    down,
                    EdgeCurve::Line,
                    EdgeCurve::Line,
                    data.surface().clone(),
                    wall,
                )
            };
        let far_edge = topo.add_edge(Edge::new(start.far, end.far, far_curve));
        let top_edge = topo.add_edge(Edge::new(start.top, end.top, top_curve));
        // The side faces out of the material into the recess; the tool's
        // faces turn the other way.
        let far_forward = start.far == rise.far;
        let mut wire = vec![
            OrientedEdge::new(far_edge, far_forward),
            OrientedEdge::new(down.edge, false),
        ];
        wire.extend_from_slice(&side.base);
        wire.push(OrientedEdge::new(rise.edge, true));
        let flipped = !data.is_reversed();
        faces.push(add_face(topo, wire, surface.clone(), flipped)?);

        // The wall runs on from the side, facing the same way.
        let middle = samples(topo, far_edge)?[SAMPLES as usize / 2];
        let (Some(facing), Some(wall_facing)) =
            (normal_at(&surface, middle), normal_at(&wall, middle))
        else {
            return Ok(None);
        };
        let facing = if flipped { -facing } else { facing };
        let wall_flipped = wall_facing.dot(facing) < 0.0;
        // Two faces run a shared edge opposite ways, each as it faces.
        let forward = far_forward == (flipped != wall_flipped);
        let ring = [
            OrientedEdge::new(far_edge, true),
            OrientedEdge::new(end.riser, true),
            OrientedEdge::new(top_edge, false),
            OrientedEdge::new(start.riser, false),
        ];
        faces.push(add_face(topo, turned(&ring, forward), wall, wall_flipped)?);
        // The top, not flipped, runs its edge against the wall.
        let on_wall = !forward;
        top_edges.push(OrientedEdge::new(top_edge, on_wall == wall_flipped));
    }
    for face in floor {
        let mut data = topo.face(face)?.clone();
        data.set_reversed(!data.is_reversed());
        faces.push(topo.add_face(data));
    }
    let Some(top) = chained(topo, top_edges)? else {
        return Ok(None);
    };
    faces.push(add_face(
        topo,
        top,
        FaceSurface::Plane {
            normal: out,
            d: ceiling,
        },
        false,
    )?);
    let shell = topo.add_shell(Shell::new(faces)?);
    let tool = topo.add_solid(Solid::new(shell, vec![]));
    let report = crate::validate::validate_solid(topo, tool)?;
    if !report.is_valid() {
        log::debug!(
            "fillet over a recess: its tool is not valid: {:?}",
            report.issues
        );
        return Ok(None);
    }
    Ok(Some(tool))
}

/// The highest of a solid's vertices by `up`.
fn high_of(
    topo: &Topology,
    solid: SolidId,
    up: impl Fn(Point3) -> f64,
) -> Result<f64, OperationsError> {
    let mut high = f64::NEG_INFINITY;
    for vertex in brepkit_topology::explorer::solid_vertices(topo, solid)? {
        high = high.max(up(topo.vertex(vertex)?.point()));
    }
    Ok(high)
}

/// A surface's own unit normal at a point on it.
fn normal_at(surface: &FaceSurface, p: Point3) -> Option<Vec3> {
    if let FaceSurface::Plane { normal, .. } = surface {
        return normal.normalize().ok();
    }
    let (u, v) = surface.project_point(p)?;
    surface.normal(u, v).normalize().ok()
}

/// A ring of edges, or the same ring the other way round.
pub fn turned(ring: &[OrientedEdge], forward: bool) -> Vec<OrientedEdge> {
    if forward {
        return ring.to_vec();
    }
    ring.iter()
        .rev()
        .map(|o| OrientedEdge::new(o.edge(), !o.is_forward()))
        .collect()
}

/// Adds a face without holes.
pub fn add_face(
    topo: &mut Topology,
    wire: Vec<OrientedEdge>,
    surface: FaceSurface,
    reversed: bool,
) -> Result<FaceId, OperationsError> {
    let wire = topo.add_wire(Wire::new(wire, true)?);
    let mut face = Face::new(wire, vec![], surface);
    face.set_reversed(reversed);
    Ok(topo.add_face(face))
}

/// The edges in order round their one loop, or `None` where they make none.
pub fn chained(
    topo: &Topology,
    mut edges: Vec<OrientedEdge>,
) -> Result<Option<Vec<OrientedEdge>>, OperationsError> {
    let Some(first) = edges.pop() else {
        return Ok(None);
    };
    let (start, mut at) = ends(topo, first)?;
    let mut ring = vec![first];
    while !edges.is_empty() {
        let mut next = None;
        for (k, &oe) in edges.iter().enumerate() {
            if ends(topo, oe)?.0 == at {
                next = Some(k);
                break;
            }
        }
        let Some(k) = next else {
            return Ok(None);
        };
        let oe = edges.swap_remove(k);
        at = ends(topo, oe)?.1;
        ring.push(oe);
    }
    Ok((at == start).then_some(ring))
}

/// Which edge of a B-spline side's domain runs along the floor.
struct Base {
    /// The floor lies across `v` (the side rises along `u`).
    along_u: bool,
    /// The floor lies at the domain's upper end.
    at_end: bool,
}

/// A B-spline side's base: the domain edge its floor edges lie on, where its
/// two straight edges run up the domain's other two.
fn base_side(
    topo: &Topology,
    surface: &NurbsSurface,
    side: &Side,
) -> Result<Option<Base>, OperationsError> {
    let mut feet = Vec::new();
    for oe in &side.base {
        for p in samples(topo, oe.edge())? {
            feet.push(ParametricSurface::project_point(surface, p));
        }
    }
    let (du, dv) = (surface.domain_u(), surface.domain_v());
    let near = |x: f64, at: f64, (min, max): (f64, f64)| (x - at).abs() <= ON_EDGE * (max - min);
    let runs = |oe: OrientedEdge, u: bool| -> Result<bool, OperationsError> {
        let on = samples(topo, oe.edge())?
            .into_iter()
            .map(|p| ParametricSurface::project_point(surface, p))
            .map(|(a, b)| if u { a } else { b })
            .collect::<Vec<_>>();
        let domain = if u { du } else { dv };
        Ok([domain.0, domain.1]
            .iter()
            .any(|&end| on.iter().all(|&x| near(x, end, domain))))
    };
    for base in [
        Base {
            along_u: false,
            at_end: false,
        },
        Base {
            along_u: false,
            at_end: true,
        },
        Base {
            along_u: true,
            at_end: false,
        },
        Base {
            along_u: true,
            at_end: true,
        },
    ] {
        let domain = if base.along_u { du } else { dv };
        let at = if base.at_end { domain.1 } else { domain.0 };
        if feet
            .iter()
            .all(|&(u, v)| near(if base.along_u { u } else { v }, at, domain))
            && runs(side.down, !base.along_u)?
            && runs(side.up, !base.along_u)?
        {
            return Ok(Some(base));
        }
    }
    Ok(None)
}

impl Base {
    /// How far up from the floor `p` lies, in the surface's parameter.
    fn along(&self, surface: &NurbsSurface, p: Point3) -> f64 {
        let (u, v) = ParametricSurface::project_point(surface, p);
        let (x, (min, max)) = if self.along_u {
            (u, surface.domain_u())
        } else {
            (v, surface.domain_v())
        };
        if self.at_end { max - x } else { x - min }
    }

    /// The surface with its far end moved to `reach` up from the floor, its
    /// last span's polynomials run on, and the curve along that end.
    fn carried_on(&self, surface: &NurbsSurface, reach: f64) -> Option<(NurbsSurface, NurbsCurve)> {
        // The net as rows up from the floor, one for each point across.
        let (degree, knots) = if self.along_u {
            (surface.degree_u(), surface.knots_u())
        } else {
            (surface.degree_v(), surface.knots_v())
        };
        let homogeneous: Vec<Vec<[f64; 4]>> = surface
            .control_points()
            .iter()
            .zip(surface.weights())
            .map(|(row, ws)| {
                row.iter()
                    .zip(ws)
                    .map(|(p, &w)| [p.x() * w, p.y() * w, p.z() * w, w])
                    .collect()
            })
            .collect();
        let mut rows = if self.along_u {
            transposed(&homogeneous)
        } else {
            homogeneous
        };
        let up_knots: Vec<f64> = if self.at_end {
            for row in &mut rows {
                row.reverse();
            }
            knots.iter().rev().map(|k| -k).collect()
        } else {
            knots.to_vec()
        };
        let start = *up_knots.first()?;
        let mut moved = Vec::new();
        for row in &mut rows {
            moved = run_on(row, &up_knots, degree, start + reach)?;
        }
        if self.at_end {
            for row in &mut rows {
                row.reverse();
            }
            moved = moved.iter().rev().map(|k| -k).collect();
        }
        let edge: Vec<[f64; 4]> = rows
            .iter()
            .map(|row| if self.at_end { row.first() } else { row.last() })
            .collect::<Option<Vec<_>>>()?
            .into_iter()
            .copied()
            .collect();
        if rows.iter().flatten().any(|h| h[3] <= 0.0) {
            return None;
        }
        let net = if self.along_u {
            transposed(&rows)
        } else {
            rows
        };
        let (points, weights) = net
            .iter()
            .map(|row| {
                (
                    row.iter().map(|&h| dehomogenised(h)).collect::<Vec<_>>(),
                    row.iter().map(|h| h[3]).collect::<Vec<_>>(),
                )
            })
            .unzip();
        let (knots_u, knots_v) = if self.along_u {
            (moved, surface.knots_v().to_vec())
        } else {
            (surface.knots_u().to_vec(), moved)
        };
        let (across, across_knots) = if self.along_u {
            (surface.degree_v(), surface.knots_v())
        } else {
            (surface.degree_u(), surface.knots_u())
        };
        let on = NurbsSurface::new(
            surface.degree_u(),
            surface.degree_v(),
            knots_u,
            knots_v,
            points,
            weights,
        )
        .ok()?;
        let curve = NurbsCurve::new(
            across,
            across_knots.to_vec(),
            edge.iter().map(|&h| dehomogenised(h)).collect(),
            edge.iter().map(|h| h[3]).collect(),
        )
        .ok()?;
        Some((on, curve))
    }
}

/// The point of homogeneous coordinates.
pub fn dehomogenised(h: [f64; 4]) -> Point3 {
    Point3::new(h[0] / h[3], h[1] / h[3], h[2] / h[3])
}

fn transposed(net: &[Vec<[f64; 4]>]) -> Vec<Vec<[f64; 4]>> {
    (0..net.first().map_or(0, Vec::len))
        .map(|j| net.iter().map(|row| row[j]).collect())
        .collect()
}

/// Moves the end of a clamped B-spline's domain to `end`, its last span's
/// polynomial unchanged: the points over the last knots become its blossom at
/// the new ones. Returns the new knots, or `None` for a curve not clamped
/// there.
pub fn run_on(points: &mut [[f64; 4]], knots: &[f64], degree: usize, end: f64) -> Option<Vec<f64>> {
    let n = points.len();
    if degree == 0 || n <= degree || knots.len() != n + degree + 1 {
        return None;
    }
    let last = knots[n];
    let span = knots[n - 1];
    if knots[n..].iter().any(|&k| (k - last).abs() > 0.0) || span >= last || end <= span {
        return None;
    }
    let mut moved = knots.to_vec();
    for k in &mut moved[n..] {
        *k = end;
    }
    let was = points[n - 1 - degree..].to_vec();
    for i in n - degree..n {
        let mut d = was.clone();
        for r in 1..=degree {
            let t = moved[i + r];
            for j in (r..=degree).rev() {
                let at = n - 1 - degree + j;
                let (lo, hi) = (knots[at], knots[at + degree + 1 - r]);
                let a = (t - lo) / (hi - lo);
                for c in 0..4 {
                    d[j][c] = (1.0 - a) * d[j - 1][c] + a * d[j][c];
                }
            }
        }
        points[i] = d[degree];
    }
    Some(moved)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    /// A curve of several spans run on past its end is the same curve over
    /// its old domain, and runs on smoothly past it.
    #[test]
    fn a_spline_run_on_keeps_its_shape() {
        let knots = vec![0.0, 0.0, 0.0, 0.0, 0.3, 0.7, 1.0, 1.0, 1.0, 1.0];
        let points = [
            (0.0, 0.0, 1.0),
            (1.0, 2.0, 1.0),
            (2.0, -1.0, 0.8),
            (3.0, 1.5, 1.2),
            (4.0, 0.5, 1.0),
            (5.0, 2.0, 1.0),
        ];
        let mut row: Vec<[f64; 4]> = points
            .iter()
            .map(|&(x, y, w)| [x * w, y * w, 0.5 * x * w, w])
            .collect();
        let curve = |row: &[[f64; 4]], knots: &[f64]| {
            NurbsCurve::new(
                3,
                knots.to_vec(),
                row.iter().map(|&h| dehomogenised(h)).collect(),
                row.iter().map(|h| h[3]).collect(),
            )
            .unwrap()
        };
        let was = curve(&row, &knots);
        let moved = run_on(&mut row, &knots, 3, 1.2).unwrap();
        let now = curve(&row, &moved);
        for k in 0..=50 {
            let t = f64::from(k) / 50.0;
            assert!((was.evaluate(t) - now.evaluate(t)).length() < 1e-12, "{t}");
        }
        assert!((now.domain().1 - 1.2).abs() < 1e-15);
        let step = now.evaluate(1.001) - now.evaluate(1.0);
        let before = now.evaluate(1.0) - now.evaluate(0.999);
        assert!((step - before).length() < 1e-2 * step.length());
    }
}
