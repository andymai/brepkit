//! Rounds under a lug that stands on the wall beside them.
//!
//! A lug (a tab, a knuckle) whose foot is a hole in the outline of the wall a
//! round runs along, and reaches over the round, has the round pass under it.
//! Where the lug is a prism standing out of the wall sideways, its sides
//! planes and cylinders between two parallel caps, the part is the same part
//! without the lug, and the lug again carried on inward: so it is taken off,
//! the edges are rounded on the bare wall, and it is fused back with its
//! sides run on in behind the wall, by which it meets the round where its own
//! surfaces do.
//!
//! A pocket of the same kind, sunk in the wall sideways, is the lug's mirror:
//! filled, and cut out again with its sides carried on outward.
//!
//! Either may stand across the edge where an older round meets the wall: it is
//! taken off both faces, and that edge made whole again.
//!
//! What is carried on lies inside the part as it was (a pocket's, outside it),
//! or the lug is left.

use std::collections::{HashMap, HashSet};

use brepkit_math::curves::Circle3D;
use brepkit_math::madd::Madd;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::knot_ops::curve_split;
use brepkit_math::nurbs::projection::project_point_to_surface;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::tolerance::Tolerance;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::builder::make_planar_face_from_wire;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{edge_to_face_map, face_edges, solid_edges, solid_faces};
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::{Vertex, VertexId};
use brepkit_topology::wire::{OrientedEdge, Wire};

use crate::OperationsError;
use crate::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use crate::classify::PointClassification;
use crate::fillet_over_recess::{
    Recess, dehomogenised, ends, fill, is_whole, run_on as spline_run_on, samples,
};

/// More lugs than this are not taken off together.
const MOST_LUGS: usize = 4;

/// How far a side's direction may lean off the caps': a file's digits.
const ALIKE: f64 = 1e-7;

/// The farthest off its wall a walked contact counts as a fit of it.
const MOST_FIT: f64 = 1e-4;

/// How far the sides are carried on past the foot, over the radius, the
/// farthest first.
const REACH: [f64; 3] = [2.0, 1.0, 0.5];

/// Points a side carried on is read at.
const SAMPLES: u32 = 16;

/// A lug or pocket: the wall it stands on, or the two it stands across the
/// common edge of, the edges round its foot there, and its faces.
struct Lug {
    hosts: Vec<FaceId>,
    foot: HashSet<EdgeId>,
    faces: HashSet<FaceId>,
    /// Its two caps.
    caps: [FaceId; 2],
    /// Whether it is a pocket: its caps face each other.
    sunk: bool,
}

/// `edges` of `solid` rounded at `radius` with the lugs on the walls beside
/// them taken off first and fused back again after. `None` where no such lug
/// is a prism, the rounds do not build on the bare wall either, or the result
/// is not whole.
///
/// # Errors
///
/// Returns an error if a topology lookup fails.
pub fn fillet_over_lugs(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
) -> Result<Option<SolidId>, OperationsError> {
    // Taking a lug off makes one shell of the faces left.
    if !topo.solid(solid)?.inner_shells().is_empty() {
        return Ok(None);
    }
    let lugs = lugs(topo, solid, edges)?;
    if lugs.is_empty() || lugs.len() > MOST_LUGS {
        return Ok(None);
    }
    let mut tools = Vec::new();
    for lug in &lugs {
        let Some(tool) = tool(topo, solid, lug, radius)? else {
            log::debug!("fillet over lugs: a lug cannot be carried on inward");
            return Ok(None);
        };
        tools.push((tool, lug.sunk));
    }
    let Some(bare) = bare(topo, solid, &lugs, edges)? else {
        log::debug!("fillet over lugs: the part is not whole without them");
        return Ok(None);
    };
    let Some(rounded) = crate::blend_ops::rounded_with_kinks(topo, bare, edges, radius)? else {
        log::debug!("fillet over lugs: the bare wall does not round");
        return Ok(None);
    };
    // A contact walked along a B-spline wall is a fit, off the wall by more
    // than the boolean's tolerance. A cap a radius below the rim cuts the wall
    // right along it, and the two are one edge within the fit.
    record_fits(topo, bare, rounded)?;
    let mut result = rounded;
    for (tool, sunk) in tools {
        let exact = BooleanOptions {
            mesh_fallback: false,
            ..BooleanOptions::default()
        };
        let op = if sunk {
            BooleanOp::Cut
        } else {
            BooleanOp::Fuse
        };
        result = match boolean_with_options(topo, op, result, tool, exact) {
            Ok(joined) => joined,
            Err(e) => {
                log::debug!("fillet over lugs: a lug does not go back: {e}");
                return Ok(None);
            }
        };
    }
    // A round that ends all under a lug leaves none of the face it stands on:
    // the round has no contact there, and is no round of the part.
    let left = solid_faces(topo, result)?;
    for &host in lugs.iter().flat_map(|lug| &lug.hosts) {
        let wall = topo.face(host)?.surface();
        let mut stays = false;
        for &face in &left {
            stays |= crate::cavities::same_surface(topo.face(face)?.surface(), wall);
        }
        if !stays {
            log::debug!("fillet over lugs: a round ends all under a lug");
            return Ok(None);
        }
    }
    Ok(is_whole(topo, solid, bare, rounded, result, radius)?.then_some(result))
}

/// Gives each B-spline edge of `rounded` that `bare` has not, beside a
/// B-spline face, twice its largest measured distance off those faces as its
/// tolerance, where that is past the linear tolerance and a fit's (up to
/// [`MOST_FIT`]).
fn record_fits(
    topo: &mut Topology,
    bare: SolidId,
    rounded: SolidId,
) -> Result<(), OperationsError> {
    /// Places measured over each knot span.
    const PER_SPAN: u32 = 4;
    let linear = Tolerance::new().linear;
    let mut fits: Vec<(EdgeId, f64)> = Vec::new();
    let old = solid_edges(topo, bare)?;
    for face in solid_faces(topo, rounded)? {
        let FaceSurface::Nurbs(wall) = topo.face(face)?.surface() else {
            continue;
        };
        for edge in face_edges(topo, face)? {
            if old.contains(&edge) {
                continue;
            }
            let EdgeCurve::NurbsCurve(curve) = topo.edge(edge)?.curve() else {
                continue;
            };
            let mut off = 0.0_f64;
            for span in curve.knots().windows(2) {
                if span[1] <= span[0] {
                    continue;
                }
                for k in 0..=PER_SPAN {
                    let along = f64::from(k) / f64::from(PER_SPAN);
                    let p = curve.evaluate((span[1] - span[0]).madd(along, span[0]));
                    let foot = project_point_to_surface(wall, p, 1e-10)?;
                    off = off.max(foot.distance);
                }
            }
            fits.push((edge, 2.0 * off));
        }
    }
    for (edge, off) in fits {
        let edge = topo.edge_mut(edge)?;
        if off > edge.tolerance().unwrap_or(linear) && off <= MOST_FIT {
            edge.set_tolerance(Some(off));
        }
    }
    Ok(())
}

/// The prisms standing on the faces beside `edges`, each on a hole of its own
/// in one of them.
fn lugs(topo: &Topology, solid: SolidId, edges: &[EdgeId]) -> Result<Vec<Lug>, OperationsError> {
    let uses = edge_to_face_map(topo, solid)?;
    let mut beside: Vec<FaceId> = Vec::new();
    for edge in edges {
        for &face in uses.get(&edge.index()).into_iter().flatten() {
            if !beside.contains(&face) {
                beside.push(face);
            }
        }
    }
    let mut found: Vec<Lug> = Vec::new();
    for &host in &beside {
        let face = topo.face(host)?;
        for &foot in face.inner_wires() {
            let foot = topo.wire(foot)?.edges();
            found.extend(standing(topo, &uses, &beside, &[host], foot)?);
        }
        // One that bites into the outline too, across the edge to a face that
        // edge's two pieces still join the host to.
        let outline = topo.wire(face.outer_wire())?.edges();
        let mut pieces: Vec<(FaceId, HashSet<EdgeId>)> = Vec::new();
        for oe in outline {
            for &next in uses.get(&oe.edge().index()).into_iter().flatten() {
                if next == host {
                    continue;
                }
                match pieces.iter_mut().find(|(face, _)| *face == next) {
                    Some((_, shared)) => {
                        shared.insert(oe.edge());
                    }
                    None => pieces.push((next, HashSet::from([oe.edge()]))),
                }
            }
        }
        for (other, _) in pieces.into_iter().filter(|(_, shared)| shared.len() > 1) {
            for oe in outline {
                if found.iter().any(|lug| lug.foot.contains(&oe.edge())) {
                    continue;
                }
                found.extend(standing(topo, &uses, &beside, &[host, other], &[*oe])?);
            }
        }
    }
    Ok(found)
}

/// What stands on `hosts`, reached from `start` without crossing them, where
/// it is a prism, no more of the part is joined to it, and none of the faces
/// `beside` the rounded edges is.
fn standing<Faces: AsRef<[FaceId]>>(
    topo: &Topology,
    uses: &HashMap<usize, Faces>,
    beside: &[FaceId],
    hosts: &[FaceId],
    start: &[OrientedEdge],
) -> Result<Option<Lug>, OperationsError> {
    let across = |edge: EdgeId| {
        let faces = uses.get(&edge.index()).map_or(&[][..], AsRef::as_ref);
        faces.iter().copied()
    };
    let mut faces: HashSet<FaceId> = HashSet::new();
    let mut open: Vec<FaceId> = start.iter().flat_map(|oe| across(oe.edge())).collect();
    let mut foot = HashSet::new();
    while let Some(face) = open.pop() {
        if hosts.contains(&face) || !faces.insert(face) {
            continue;
        }
        if beside.contains(&face) {
            return Ok(None);
        }
        for edge in face_edges(topo, face)? {
            if across(edge).any(|f| hosts.contains(&f)) {
                foot.insert(edge);
            }
            open.extend(across(edge));
        }
    }
    // On one wall it stands on the one hole, and nothing else of the wall's
    // leads to it.
    let whole = hosts.len() > 1 || start.iter().all(|oe| foot.contains(&oe.edge()));
    if !whole || (hosts.len() == 1 && foot.len() != start.len()) {
        return Ok(None);
    }
    // Across two, it stands on both.
    for &host in hosts {
        if !face_edges(topo, host)?.iter().any(|e| foot.contains(e)) {
            return Ok(None);
        }
    }
    Ok(caps(topo, &faces)?.map(|(caps, sunk)| Lug {
        hosts: hosts.to_vec(),
        foot,
        faces,
        caps,
        sunk,
    }))
}

/// The two caps of a prism's faces, and whether they face each other, as a
/// pocket's do. `None` where they are not two parallel planes facing opposite
/// ways, with faces square to them between.
fn caps(
    topo: &Topology,
    faces: &HashSet<FaceId>,
) -> Result<Option<([FaceId; 2], bool)>, OperationsError> {
    let mut planes = Vec::new();
    for &face in faces {
        if let Some(normal) = topo.face(face)?.effective_plane_normal() {
            planes.push((face, normal));
        }
    }
    planes.sort_by_key(|(face, _)| face.index());
    for (k, &(a, out)) in planes.iter().enumerate() {
        for &(b, other) in &planes[k + 1..] {
            if (out + other).length() > ALIKE {
                continue;
            }
            let mut square = true;
            for &face in faces {
                square &= face == a
                    || face == b
                    || match topo.face(face)?.surface() {
                        FaceSurface::Plane { normal, .. } => normal.dot(out).abs() <= ALIKE,
                        FaceSurface::Cylinder(c) => c.axis().cross(out).length() <= ALIKE,
                        FaceSurface::Nurbs(s) => is_swept(s, out),
                        FaceSurface::Cone(_) | FaceSurface::Sphere(_) | FaceSurface::Torus(_) => {
                            false
                        }
                    };
            }
            if square {
                let at = |face| -> Result<Point3, OperationsError> {
                    let first = topo.wire(topo.face(face)?.outer_wire())?.edges()[0];
                    Ok(topo.vertex(topo.edge(first.edge())?.start())?.point())
                };
                let sunk = out.dot(at(a)? - at(b)?) < 0.0;
                return Ok(Some(([a, b], sunk)));
            }
        }
    }
    Ok(None)
}

/// Whether a B-spline surface is a curve swept straight along `way`.
fn is_swept(surface: &NurbsSurface, way: Vec3) -> bool {
    let (net, weights) = (surface.control_points(), surface.weights());
    let along = |a: Point3, b: Point3| (b - a).cross(way).length() <= ALIKE * (b - a).length();
    let same = |a: f64, b: f64| (a - b).abs() <= 1e-12 * a.abs();
    let by_rows = net.len() == 2
        && surface.degree_u() == 1
        && net[0].iter().zip(&net[1]).all(|(&a, &b)| along(a, b))
        && weights[0]
            .iter()
            .zip(&weights[1])
            .all(|(&a, &b)| same(a, b));
    by_rows
        || surface.degree_v() == 1
            && net
                .iter()
                .all(|row| row.len() == 2 && along(row[0], row[1]))
            && weights.iter().all(|row| same(row[0], row[1]))
}

/// An end of a cap's outline where it comes down on the foot, run on.
struct RunOn {
    curve: EdgeCurve,
    /// From the foot inward.
    points: Vec<Point3>,
    /// Whether the curve runs inward.
    forward: bool,
}

/// The edge `oe`, its outline's last before the foot, carried on by `reach`
/// past its end there. `None` for an ellipse, or an arc that would come round
/// on itself.
fn run_on(topo: &Topology, oe: OrientedEdge, reach: f64) -> Result<Option<RunOn>, OperationsError> {
    let edge = topo.edge(oe.edge())?;
    let (from, to) = ends(topo, oe)?;
    let (p, q) = (topo.vertex(from)?.point(), topo.vertex(to)?.point());
    let share = |k: u32| f64::from(k) / f64::from(SAMPLES);
    Ok(match edge.curve() {
        EdgeCurve::Line => {
            let way = (q - p).normalize()?;
            Some(RunOn {
                curve: EdgeCurve::Line,
                points: (0..=SAMPLES)
                    .map(|k| q + way * (reach * share(k)))
                    .collect(),
                forward: true,
            })
        }
        EdgeCurve::Circle(circle) => {
            let (a, b) = if oe.is_forward() { (p, q) } else { (q, p) };
            let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
            let (at, sign) = if oe.is_forward() {
                (t1, 1.0)
            } else {
                (t0, -1.0)
            };
            let turn = reach / circle.radius();
            (t1 - t0 + turn < 0.9 * std::f64::consts::TAU).then(|| RunOn {
                curve: EdgeCurve::Circle(circle.clone()),
                points: (0..=SAMPLES)
                    .map(|k| circle.evaluate(at + sign * turn * share(k)))
                    .collect(),
                forward: oe.is_forward(),
            })
        }
        EdgeCurve::NurbsCurve(curve) => {
            let (a, b) = if oe.is_forward() { (p, q) } else { (q, p) };
            span(curve, a, b).and_then(|own| carried_on(&own, oe.is_forward(), reach))
        }
        EdgeCurve::Ellipse(_) => None,
    })
}

/// The stretch of a B-spline curve between two points on it, `a` first.
fn span(curve: &NurbsCurve, a: Point3, b: Point3) -> Option<NurbsCurve> {
    let (t0, t1) = EdgeCurve::NurbsCurve(curve.clone()).domain_with_endpoints(a, b);
    let (min, max) = curve.domain();
    let near = 1e-9 * (max - min);
    if t1 - t0 <= near || t0 < min - near || t1 > max + near {
        return None;
    }
    let mut own = curve.clone();
    if t1 < max - near {
        own = curve_split(&own, t1).ok()?.0;
    }
    if t0 > min + near {
        own = curve_split(&own, t0).ok()?.1;
    }
    Some(own)
}

/// A B-spline curve run on past one end by `reach`, its last polynomials
/// unchanged. Its points run from the end it had.
fn carried_on(curve: &NurbsCurve, at_end: bool, reach: f64) -> Option<RunOn> {
    let (min, max) = curve.domain();
    let was = if at_end { max } else { min };
    let speed = curve.derivatives(was, 1).get(1)?.length();
    if speed <= 0.0 {
        return None;
    }
    let mut net: Vec<[f64; 4]> = curve
        .control_points()
        .iter()
        .zip(curve.weights())
        .map(|(p, &w)| [p.x() * w, p.y() * w, p.z() * w, w])
        .collect();
    let back = |knots: &[f64]| knots.iter().rev().map(|k| -k).collect::<Vec<_>>();
    let step = reach / speed;
    let knots = if at_end {
        spline_run_on(&mut net, curve.knots(), curve.degree(), max + step)?
    } else {
        net.reverse();
        let moved = spline_run_on(&mut net, &back(curve.knots()), curve.degree(), step - min)?;
        net.reverse();
        back(&moved)
    };
    if net.iter().any(|h| h[3] <= 0.0) {
        return None;
    }
    let weights = net.iter().map(|h| h[3]).collect();
    let points = net.into_iter().map(dehomogenised).collect();
    let on = NurbsCurve::new(curve.degree(), knots, points, weights).ok()?;
    let sign = if at_end { 1.0 } else { -1.0 };
    let points = (0..=SAMPLES)
        .map(|k| on.evaluate(was + sign * step * f64::from(k) / f64::from(SAMPLES)))
        .collect();
    Some(RunOn {
        curve: EdgeCurve::NurbsCurve(on),
        points,
        forward: at_end,
    })
}

/// The outline of a cap without the foot's edges, in order from the foot back
/// to it. `None` where the foot takes more than one run of it.
fn sides(
    topo: &Topology,
    cap: FaceId,
    foot: &HashSet<EdgeId>,
) -> Result<Option<Vec<OrientedEdge>>, OperationsError> {
    let outline = topo.wire(topo.face(cap)?.outer_wire())?.edges().to_vec();
    let n = outline.len();
    let on_foot = |k: usize| foot.contains(&outline[k % n].edge());
    let mut starts = (0..n).filter(|&k| !on_foot(k) && on_foot(k + n - 1));
    let (Some(start), None) = (starts.next(), starts.next()) else {
        return Ok(None);
    };
    Ok(Some(
        (start..start + n)
            .take_while(|&k| !on_foot(k))
            .map(|k| outline[k % n])
            .collect(),
    ))
}

/// The lug as a solid, its sides carried on inward past its foot.
fn tool(
    topo: &mut Topology,
    solid: SolidId,
    lug: &Lug,
    radius: f64,
) -> Result<Option<SolidId>, OperationsError> {
    let foot = &lug.foot;
    let [mut cap, mut far] = lug.caps;
    let (Some(mut outline), Some(mut other)) = (sides(topo, cap, foot)?, sides(topo, far, foot)?)
    else {
        return Ok(None);
    };
    // Where an older round draws the wall back at one cap, the sides reach the
    // whole way at the one they are longest at. A boolean that stood the lug
    // there can leave a side of one cap in pieces: then the other's are whole.
    let longer = length(topo, &other)? > length(topo, &outline)? + ALIKE * radius;
    if other.len() < outline.len() || (other.len() == outline.len() && longer) {
        std::mem::swap(&mut cap, &mut far);
        std::mem::swap(&mut outline, &mut other);
    }
    let Some(out) = topo.face(cap)?.effective_plane_normal() else {
        return Ok(None);
    };
    // Its holes go straight through, so the caps have as many each.
    let holes = topo.face(cap)?.inner_wires().to_vec();
    if holes.len() != topo.face(far)?.inner_wires().len() {
        return Ok(None);
    }
    let (first, last) = (outline[0], outline[outline.len() - 1]);
    let (from, to) = (ends(topo, first)?.0, ends(topo, last)?.1);
    let at =
        |topo: &Topology, v: VertexId| topo.vertex(v).map(brepkit_topology::vertex::Vertex::point);
    let (p, q) = (at(topo, from)?, at(topo, to)?);
    let high = out.dot(p - at(topo, ends(topo, other[0])?.0)?);
    if (high < 0.0) != lug.sunk || high.abs() <= ALIKE * radius || from == to {
        return Ok(None);
    }
    let whole = one_circle(topo, &outline)?;
    // A circle swept a digit off its own normal comes out in several walls,
    // whose seams could lie on the part's.
    let down = match &whole {
        Some(circle) if circle.normal().dot(out) > 0.0 => -circle.normal(),
        Some(circle) => circle.normal(),
        None => -out,
    };
    let (down, side) = if lug.sunk {
        (-down, PointClassification::Outside)
    } else {
        (down, PointClassification::Inside)
    };
    let wire = if let Some(circle) = whole {
        let Some(ring) = whole_circle(topo, solid, side, &circle, [p, q], first, out * high)?
        else {
            return Ok(None);
        };
        ring
    } else {
        let mut closed = None;
        for reach in REACH {
            let sides = [&outline[..], &other];
            closed = closed_clear(topo, solid, side, sides, reach * radius, out * high)?;
            if closed.is_some() {
                break;
            }
        }
        let Some(ring) = closed else {
            return Ok(None);
        };
        ring
    };
    let wire = topo.add_wire(Wire::new(wire, true)?);
    let face = make_planar_face_from_wire(topo, wire)?;
    topo.face_mut(face)?.inner_wires_mut().extend(holes);
    let tool = crate::extrude::extrude(topo, face, down, high.abs())?;
    let report = crate::validate::validate_solid(topo, tool)?;
    if !report.is_valid() {
        log::debug!("fillet over lugs: a tool is not valid: {:?}", report.issues);
        return Ok(None);
    }
    Ok(Some(tool))
}

/// How long a run of edges is, by chords.
fn length(topo: &Topology, run: &[OrientedEdge]) -> Result<f64, OperationsError> {
    let mut sum = 0.0;
    for oe in run {
        let points = samples(topo, oe.edge())?;
        sum += points
            .windows(2)
            .map(|w| (w[1] - w[0]).length())
            .sum::<f64>();
    }
    Ok(sum)
}

/// The circle that every edge of a cap's outline runs along, as one arc or in
/// pieces.
fn one_circle(
    topo: &Topology,
    outline: &[OrientedEdge],
) -> Result<Option<Circle3D>, OperationsError> {
    let mut one: Option<Circle3D> = None;
    for oe in outline {
        let EdgeCurve::Circle(circle) = topo.edge(oe.edge())?.curve() else {
            return Ok(None);
        };
        match &one {
            None => one = Some(circle.clone()),
            Some(first) => {
                let apart = (first.center() - circle.center()).length();
                if apart > ALIKE || (first.radius() - circle.radius()).abs() > ALIKE {
                    return Ok(None);
                }
            }
        }
    }
    Ok(one)
}

/// Whether each of `points` lies on `side` of `solid` at the cap, the far cap
/// `down` below it and half way.
fn all_on(
    topo: &Topology,
    solid: SolidId,
    side: PointClassification,
    points: &[Point3],
    down: Vec3,
) -> Result<bool, OperationsError> {
    for &p in points {
        for share in [0.0, 0.5, 1.0] {
            let at = p - down * share;
            let class = crate::classify::classify_point(topo, solid, at, 0.0, 1e-6)?;
            if class != side {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// A cap whose one side is the arc `arc` of `circle` from `p` to `q`, as the
/// whole circle, where the rest of it lies on `side` of `solid`.
fn whole_circle(
    topo: &mut Topology,
    solid: SolidId,
    side: PointClassification,
    circle: &Circle3D,
    [p, q]: [Point3; 2],
    arc: OrientedEdge,
    down: Vec3,
) -> Result<Option<Vec<OrientedEdge>>, OperationsError> {
    let (a, b) = if arc.is_forward() { (p, q) } else { (q, p) };
    let (t0, t1) = EdgeCurve::Circle(circle.clone()).domain_with_endpoints(b, a);
    let rest: Vec<Point3> = (1..SAMPLES)
        .map(|k| circle.evaluate(t0 + (t1 - t0) * f64::from(k) / f64::from(SAMPLES)))
        .collect();
    if !all_on(topo, solid, side, &rest, down)? {
        return Ok(None);
    }
    // Its one vertex well inside, so no edge of the lug's lies on the wall.
    let middle = circle.evaluate(f64::midpoint(t0, t1));
    let vertex = topo.add_vertex(Vertex::new(middle, 1e-7));
    let ring = topo.add_edge(Edge::new(vertex, vertex, EdgeCurve::Circle(circle.clone())));
    Ok(Some(vec![OrientedEdge::new(ring, arc.is_forward())]))
}

/// A cap's sides `outline`, its first and last carried on past the foot by
/// `reach` and joined by a line, where all of that lies on `side` of `solid`:
/// but where the far cap's sides, `below`, reach farther in, it runs along
/// them first.
fn closed_clear(
    topo: &mut Topology,
    solid: SolidId,
    side: PointClassification,
    [outline, below]: [&[OrientedEdge]; 2],
    reach: f64,
    down: Vec3,
) -> Result<Option<Vec<OrientedEdge>>, OperationsError> {
    let (first, last) = (outline[0], outline[outline.len() - 1]);
    let back = OrientedEdge::new(first.edge(), !first.is_forward());
    let Some(a) = run_on(topo, back, reach)? else {
        return Ok(None);
    };
    // One edge from foot to foot is run on at its other end as it came out at
    // the first.
    let other = match (&a.curve, outline.len()) {
        (EdgeCurve::NurbsCurve(curve), 1) => carried_on(curve, last.is_forward(), reach),
        (_, 1) => None,
        _ => run_on(topo, last, reach)?,
    };
    let Some(b) = other else {
        return Ok(None);
    };
    let n = a.points.len() - 1;
    let (p, q) = (a.points[n], b.points[n]);
    let join = (1..SAMPLES).map(|k| p + (q - p) * (f64::from(k) / f64::from(SAMPLES)));
    let mut inward: Vec<Point3> = join.collect();
    for &p in a.points[1..].iter().chain(&b.points[1..]) {
        if !on_any(topo, below, p - down)? {
            inward.push(p);
        }
    }
    if cross(&a.points, &b.points) || !all_on(topo, solid, side, &inward, down)? {
        return Ok(None);
    }
    // Each of the two sides is one edge through the wall, so no edge of the
    // lug's lies on it.
    let (from, to) = (ends(topo, first)?.1, ends(topo, last)?.0);
    let (low, high) = (
        topo.add_vertex(Vertex::new(p, 1e-7)),
        topo.add_vertex(Vertex::new(q, 1e-7)),
    );
    let mut add = |run: &RunOn, near: VertexId, far: VertexId| {
        let (start, end) = if run.forward {
            (near, far)
        } else {
            (far, near)
        };
        topo.add_edge(Edge::new(start, end, run.curve.clone()))
    };
    let mut ring = if outline.len() == 1 {
        vec![OrientedEdge::new(add(&b, low, high), b.forward)]
    } else {
        let (into, on) = (add(&a, from, low), add(&b, to, high));
        let mut ring = vec![OrientedEdge::new(into, !a.forward)];
        ring.extend_from_slice(&outline[1..outline.len() - 1]);
        ring.push(OrientedEdge::new(on, b.forward));
        ring
    };
    let join = topo.add_edge(Edge::new(high, low, EdgeCurve::Line));
    ring.push(OrientedEdge::new(join, true));
    Ok(Some(ring))
}

/// Whether a point lies on one of `edges`.
fn on_any(topo: &Topology, edges: &[OrientedEdge], p: Point3) -> Result<bool, OperationsError> {
    for oe in edges {
        let edge = topo.edge(oe.edge())?;
        let (a, b) = (topo.vertex(edge.start())?, topo.vertex(edge.end())?);
        if crate::loft::edge_distance(edge.curve(), a.point(), b.point(), p) <= ALIKE {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether two chains of points from the foot inward cross, or trade sides:
/// both in one plane.
fn cross(a: &[Point3], b: &[Point3]) -> bool {
    a.windows(2).any(|s| {
        b.windows(2).any(|t| {
            let (u, v, w) = (s[1] - s[0], t[1] - t[0], t[0] - s[0]);
            let n = u.cross(v);
            let size = n.dot(n);
            let (f, g) = (w.cross(v).dot(n) / size, w.cross(u).dot(n) / size);
            size > 0.0 && (0.0..=1.0).contains(&f) && (0.0..=1.0).contains(&g)
        })
    })
}

/// `solid` without the lugs: their faces gone, and the faces they stood on
/// closed over their feet.
fn bare(
    topo: &mut Topology,
    solid: SolidId,
    lugs: &[Lug],
    picked: &[EdgeId],
) -> Result<Option<SolidId>, OperationsError> {
    let mut bare = solid;
    for lug in lugs {
        let stood = Recess {
            faces: lug.faces.clone(),
            rim: lug.foot.clone(),
        };
        let Some(without) = fill(topo, bare, &stood, picked)? else {
            return Ok(None);
        };
        bare = without;
    }
    Ok(Some(bare))
}
