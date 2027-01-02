//! Rounds of a straight hollow edge over a wall lower than the round.
//!
//! A gear tooth stands on its root by a flat wall, and its flank goes on from
//! the top of that wall with a slight kink. A round of the root wider than
//! the wall is tall touches the root and the flank, and nothing is left of
//! the wall between them. The walking engine follows the two faces of the
//! picked edge, so its contact runs off the wall.
//!
//! Where the root, the wall and the flank all run straight along the edge,
//! between two flat caps square to it, the round is the cylinder that touches
//! the root and the flank. Its centre is found in the cap's plane. The wall
//! goes, the root and the flank are cut back to where the cylinder touches
//! them, and each cap's outline takes the cylinder's arc.
//!
//! An edge that stands out is not for this: there the round keeps to the
//! wall's plane and is cut off at the face beyond.

use std::collections::HashMap;
use std::f64::consts::TAU;

use brepkit_blend::BlendResult;
use brepkit_math::aabb::Aabb3;
use brepkit_math::curves::Circle3D;
use brepkit_math::madd::Madd;
use brepkit_math::nurbs::knot_ops::curve_split;
use brepkit_math::nurbs::projection::project_point_to_curve;
use brepkit_math::surfaces::CylindricalSurface;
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
use crate::blend_ops::fillet_directly;

/// How far a line may stand off a face it is taken to lie on.
const ON_FACE: f64 = 1e-6;

/// How far from parallel or square a direction may be, as a sine.
const SQUARE: f64 = 1e-7;

/// Places the flank is looked at for the round's contact.
const STEPS: u32 = 128;

/// Vertex tolerance of the new corners.
const TOL: f64 = 1e-7;

/// `edges` of `solid` rounded at `radius`, those over a wall lower than the
/// round as cylinders that take the whole wall, and the others after them.
/// `None` where no edge stands by such a wall, or the others do not round.
/// An edge with no angle to round is in neither list of the result.
///
/// # Errors
///
/// Topology lookups and failed checks.
pub fn fillet_swallowed_wall(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
) -> Result<Option<BlendResult>, OperationsError> {
    let mut rounded = solid;
    let mut succeeded = Vec::new();
    let mut others = Vec::new();
    for &edge in edges {
        match over_wall(topo, rounded, edge, radius)? {
            Some(next) => {
                rounded = next;
                succeeded.push(edge);
            }
            None => others.push(edge),
        }
    }
    if rounded == solid {
        return Ok(None);
    }
    // An edge inside one surface has no angle to round, and is passed over.
    let inside = crate::query::edges_in_one_surface(topo, rounded, &others)?;
    others.retain(|edge| !inside.contains(&edge.index()));
    if !others.is_empty() {
        let left = solid_edges(topo, rounded)?;
        if !others.iter().all(|edge| left.contains(edge)) {
            return Ok(None);
        }
        let next = fillet_directly(topo, rounded, &others, radius)?;
        if !next.failed.is_empty() {
            return Ok(None);
        }
        rounded = next.solid;
        succeeded.extend(next.succeeded);
    }
    // Its own edges and faces, the part's left as they were.
    let rounded = crate::copy::copy_solid(topo, rounded)?;
    let report = crate::validate::validate_solid(topo, rounded)?;
    if !report.is_valid() {
        log::debug!(
            "fillet over a swallowed wall: not valid: {:?}",
            report.issues
        );
        return Ok(None);
    }
    Ok(Some(BlendResult {
        solid: rounded,
        succeeded,
        failed: Vec::new(),
        is_partial: false,
    }))
}

/// One of the two flat ends of the round.
struct End {
    cap: FaceId,
    /// The root's, the wall's and the flank's edge on the cap.
    edges: [EdgeId; 3],
    /// The vertex the picked edge ends at, and the one atop the wall.
    corners: [VertexId; 2],
}

/// The edge's surroundings: the root, the wall and the flank, and the line
/// the wall meets the flank in.
struct Place {
    root: FaceId,
    flank: FaceId,
    wall: FaceId,
    top: EdgeId,
    ends: [End; 2],
}

/// An edge run from one of its vertices.
struct Run {
    curve: EdgeCurve,
    start: Point3,
    end: Point3,
    domain: (f64, f64),
    /// Whether the run starts where the edge does.
    forward: bool,
}

impl Run {
    fn of(topo: &Topology, edge: EdgeId, from: VertexId) -> Result<Self, OperationsError> {
        let data = topo.edge(edge)?;
        let [start, end] = [data.start(), data.end()].map(|v| topo.vertex(v).map(Vertex::point));
        let (start, end) = (start?, end?);
        Ok(Self {
            domain: data.curve().domain_with_endpoints(start, end),
            curve: data.curve().clone(),
            forward: data.start() == from,
            start,
            end,
        })
    }

    /// The curve's parameter a share `along` of the run.
    fn param(&self, along: f64) -> f64 {
        let along = if self.forward { along } else { 1.0 - along };
        (self.domain.1 - self.domain.0).madd(along, self.domain.0)
    }

    fn at(&self, along: f64) -> Point3 {
        self.curve
            .evaluate_with_endpoints(self.param(along), self.start, self.end)
    }

    /// The way the run goes there, made unit.
    fn way(&self, along: f64) -> Option<Vec3> {
        let way = self
            .curve
            .tangent_with_endpoints(self.param(along), self.start, self.end)
            .normalize()
            .ok()?;
        Some(if self.forward { way } else { -way })
    }

    /// Shares to look at the run at: even ones up to the share `near`, even
    /// ones over the whole of it, and some in each span of a spline, which
    /// can bend off and back within a short one.
    fn places(&self, near: f64) -> impl Iterator<Item = f64> + '_ {
        const IN_SPAN: u32 = 16;
        let even = (0..=STEPS).map(|k| f64::from(k) / f64::from(STEPS));
        let spans = match &self.curve {
            EdgeCurve::NurbsCurve(spline) => spline.knots(),
            EdgeCurve::Line | EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => &[],
        };
        let in_spans = spans
            .windows(2)
            .filter(|span| span[1] > span[0])
            .flat_map(|span| {
                let step = (span[1] - span[0]) / f64::from(IN_SPAN);
                (0..IN_SPAN).map(move |k| step.madd(f64::from(k), span[0]))
            })
            .map(|t| {
                let along = (t - self.domain.0) / (self.domain.1 - self.domain.0);
                if self.forward { along } else { 1.0 - along }
            })
            .filter(|along| (0.0..=1.0).contains(along));
        even.clone()
            .map(move |s| s * near)
            .chain(even)
            .chain(in_spans)
    }

    /// The share of the run at `p`, a point on its curve. `None` where the
    /// point lies off the curve or not within the run.
    fn share(&self, p: Point3) -> Option<f64> {
        let (t0, t1) = self.domain;
        let t = match &self.curve {
            EdgeCurve::Line => {
                let d = self.end - self.start;
                (t1 - t0).madd((p - self.start).dot(d) / d.dot(d), t0)
            }
            EdgeCurve::Circle(circle) => t0 + (circle.project(p) - t0).rem_euclid(TAU),
            EdgeCurve::Ellipse(ellipse) => t0 + (ellipse.project(p) - t0).rem_euclid(TAU),
            EdgeCurve::NurbsCurve(spline) => {
                project_point_to_curve(spline, p, 1e-10).ok()?.parameter
            }
        };
        let along = (t - t0) / (t1 - t0);
        let along = if self.forward { along } else { 1.0 - along };
        ((1e-6..=1.0 - 1e-6).contains(&along) && (self.at(along) - p).length() <= ON_FACE)
            .then_some(along)
    }
}

/// `solid` with `edge` rounded at `radius`, where the round takes the whole
/// of a wall beside it. Only the faces it changes are new.
fn over_wall(
    topo: &mut Topology,
    solid: SolidId,
    edge: EdgeId,
    radius: f64,
) -> Result<Option<SolidId>, OperationsError> {
    let beside = edge_to_face_map(topo, solid)?;
    let Some(&[a, b]) = beside.get(&edge.index()).map(|faces| &faces[..]) else {
        return Ok(None);
    };
    // The face across `edge` from `face`.
    let across = |edge: EdgeId, face: FaceId| match beside.get(&edge.index()).map(|f| &f[..]) {
        Some(&[a, b]) if a == face => Some(b),
        Some(&[a, b]) if b == face => Some(a),
        _ => None,
    };
    for (wall, root) in [(a, b), (b, a)] {
        let Some(place) = place(topo, &across, edge, wall, root)? else {
            continue;
        };
        if let Some(rounded) = round(topo, solid, edge, &place, radius)? {
            return Ok(Some(rounded));
        }
    }
    Ok(None)
}

/// The edges before and after `edge` in a wire of `face`, ordered so that
/// the first meets it at its start vertex.
fn neighbours(
    topo: &Topology,
    face: FaceId,
    edge: EdgeId,
) -> Result<Option<[EdgeId; 2]>, OperationsError> {
    let data = topo.face(face)?;
    for &wire in std::iter::once(&data.outer_wire()).chain(data.inner_wires()) {
        let edges = topo.wire(wire)?.edges();
        let n = edges.len();
        if let Some(i) = edges.iter().position(|oe| oe.edge() == edge) {
            if n < 3 {
                return Ok(None);
            }
            let (before, after) = (edges[(i + n - 1) % n].edge(), edges[(i + 1) % n].edge());
            return Ok(Some(if edges[i].is_forward() {
                [before, after]
            } else {
                [after, before]
            }));
        }
    }
    Ok(None)
}

/// The way the line `edge` runs, and its length. `None` for another curve.
fn line(topo: &Topology, edge: EdgeId) -> Result<Option<(Vec3, f64)>, OperationsError> {
    let data = topo.edge(edge)?;
    let (a, b) = (
        topo.vertex(data.start())?.point(),
        topo.vertex(data.end())?.point(),
    );
    let d = b - a;
    Ok(
        (data.curve().is_straight_between(a, b, TOL) && d.length() > TOL)
            .then(|| (d * (1.0 / d.length()), d.length())),
    )
}

fn place(
    topo: &Topology,
    across: &impl Fn(EdgeId, FaceId) -> Option<FaceId>,
    edge: EdgeId,
    wall: FaceId,
    root: FaceId,
) -> Result<Option<Place>, OperationsError> {
    let Some((way, length)) = line(topo, edge)? else {
        return Ok(None);
    };
    let data = topo.face(wall)?;
    let edges = topo.wire(data.outer_wire())?.edges();
    if !matches!(data.surface(), FaceSurface::Plane { .. })
        || !data.inner_wires().is_empty()
        || edges.len() != 4
    {
        return Ok(None);
    }
    let Some(i) = edges.iter().position(|oe| oe.edge() == edge) else {
        return Ok(None);
    };
    let top = edges[(i + 2) % 4].edge();
    let Some((along, top_length)) = line(topo, top)? else {
        return Ok(None);
    };
    if along.cross(way).length() > SQUARE || (top_length - length).abs() > ON_FACE {
        return Ok(None);
    }
    let Some(flank) = across(top, wall) else {
        return Ok(None);
    };
    // Each list holds the edge at the line's start, then the one at its end.
    let (Some(roots), Some(walls), Some(mut flanks)) = (
        neighbours(topo, root, edge)?,
        neighbours(topo, wall, edge)?,
        neighbours(topo, flank, top)?,
    ) else {
        return Ok(None);
    };
    let (e, t) = (topo.edge(edge)?, topo.edge(top)?);
    let (low, mut high) = ([e.start(), e.end()], [t.start(), t.end()]);
    if along.dot(way) < 0.0 {
        flanks.reverse();
        high.reverse();
    }
    let mut ends = Vec::with_capacity(2);
    for k in 0..2 {
        let three = [roots[k], walls[k], flanks[k]];
        let Some(cap) = across(walls[k], wall) else {
            return Ok(None);
        };
        let square = topo
            .face(cap)?
            .effective_plane_normal()
            .is_some_and(|n| n.cross(way).length() <= SQUARE);
        if !square
            || cap == root
            || cap == flank
            || across(roots[k], root) != Some(cap)
            || across(flanks[k], flank) != Some(cap)
        {
            return Ok(None);
        }
        // The three run on from one another.
        let has = |edge: EdgeId, v: VertexId| -> Result<bool, OperationsError> {
            let edge = topo.edge(edge)?;
            Ok(edge.start() != edge.end() && (edge.start() == v || edge.end() == v))
        };
        for (edge, v) in [
            (three[0], low[k]),
            (three[1], low[k]),
            (three[1], high[k]),
            (three[2], high[k]),
        ] {
            if !has(edge, v)? {
                return Ok(None);
            }
        }
        ends.push(End {
            cap,
            edges: three,
            corners: [low[k], high[k]],
        });
    }
    let Ok(ends) = <[End; 2]>::try_from(ends) else {
        return Ok(None);
    };
    if flank == root || ends[0].cap == ends[1].cap {
        return Ok(None);
    }
    Ok(Some(Place {
        root,
        flank,
        wall,
        top,
        ends,
    }))
}

/// The outward normal of `face` at the point of it nearest `p`.
fn outward(topo: &Topology, face: FaceId, p: Point3) -> Result<Option<Vec3>, OperationsError> {
    let face = topo.face(face)?;
    let normal = match face.surface() {
        FaceSurface::Plane { normal, .. } => *normal,
        surface @ (FaceSurface::Nurbs(_)
        | FaceSurface::Cylinder(_)
        | FaceSurface::Cone(_)
        | FaceSurface::Sphere(_)
        | FaceSurface::Torus(_)) => {
            let Some((u, v)) = surface.project_point(p) else {
                return Ok(None);
            };
            surface.normal(u, v)
        }
    };
    Ok(Some(if face.is_reversed() { -normal } else { normal }))
}

/// How far `p` stands off `surface`.
fn off(surface: &FaceSurface, p: Point3) -> f64 {
    match surface {
        FaceSurface::Plane { normal, d } => {
            (normal.dot(Vec3::new(p.x(), p.y(), p.z())) - d).abs() / normal.length()
        }
        surface @ (FaceSurface::Nurbs(_)
        | FaceSurface::Cylinder(_)
        | FaceSurface::Cone(_)
        | FaceSurface::Sphere(_)
        | FaceSurface::Torus(_)) => surface
            .project_point(p)
            .and_then(|(u, v)| surface.evaluate(u, v))
            .map_or(f64::INFINITY, |q| (q - p).length()),
    }
}

/// Where the round touches, in the plane of the cap at the edge's start.
struct Touch {
    centre: Point3,
    on_root: Point3,
    on_flank: Point3,
    /// The outline of what the round fills: the root, the round, the flank
    /// and the wall.
    filled: Vec<Point3>,
}

/// The circle outside the part that touches the root and the flank. `None` where it touches the wall itself, or misses.
fn touch(
    topo: &Topology,
    place: &Place,
    way: Vec3,
    radius: f64,
) -> Result<Option<Touch>, OperationsError> {
    let end = &place.ends[0];
    let [corner, top] = end.corners;
    let (root, flank) = (
        Run::of(topo, end.edges[0], corner)?,
        Run::of(topo, end.edges[2], top)?,
    );
    let (corner, top) = (topo.vertex(corner)?.point(), topo.vertex(top)?.point());
    let (Some(from_root), Some(from_flank), Some(first)) = (
        outward(topo, place.root, corner)?,
        outward(topo, place.flank, top)?,
        flank.way(0.0),
    ) else {
        return Ok(None);
    };
    // The flank's normal is its way turned a quarter about the edge's.
    let turn = if way.cross(first).dot(from_flank) < 0.0 {
        -1.0
    } else {
        1.0
    };
    let centre = |along: f64| -> Option<Point3> {
        Some(flank.at(along) + way.cross(flank.way(along)?) * (turn * radius))
    };
    // How much farther than the radius a centre stands off the root, and the
    // root's point nearest it.
    let clear = |c: Point3| -> Option<(f64, Point3)> {
        match &root.curve {
            EdgeCurve::Line => {
                let n = from_root.normalize().ok()?;
                let height = (c - corner).dot(n);
                Some((height - radius, c - n * height))
            }
            EdgeCurve::Circle(circle) => {
                let about = circle.center();
                let bend = if (corner - about).dot(from_root) > 0.0 {
                    1.0
                } else {
                    -1.0
                };
                let arm = c - about;
                let n = arm.normalize().ok()?;
                Some((
                    bend * (arm.length() - circle.radius()) - radius,
                    about + n * circle.radius(),
                ))
            }
            EdgeCurve::NurbsCurve(_) | EdgeCurve::Ellipse(_) => None,
        }
    };
    let gap = |along: f64| centre(along).and_then(clear).map(|(gap, _)| gap);
    // Atop the wall a circle still sinks into the root, or the wall is tall
    // enough for the round.
    let (Some(mut before), mut low) = (gap(0.0), 0.0) else {
        return Ok(None);
    };
    if before >= 0.0 {
        return Ok(None);
    }
    let mut high = None;
    for k in 1..=STEPS {
        let along = f64::from(k) / f64::from(STEPS);
        let Some(here) = gap(along) else {
            return Ok(None);
        };
        if before < 0.0 && here >= 0.0 {
            high = Some(along);
            break;
        }
        (before, low) = (here, along);
    }
    let Some(mut high) = high else {
        return Ok(None);
    };
    for _ in 0..60 {
        let mid = f64::midpoint(low, high);
        if gap(mid).is_some_and(|gap| gap < 0.0) {
            low = mid;
        } else {
            high = mid;
        }
    }
    let along = f64::midpoint(low, high);
    let Some(c) = centre(along) else {
        return Ok(None);
    };
    let Some((left, on_root)) = clear(c) else {
        return Ok(None);
    };
    let Some(on_root_at) = root.share(on_root) else {
        return Ok(None);
    };
    if left.abs() > 1e-9 * radius.max(1.0) || !(1e-6..1.0 - 1e-6).contains(&along) {
        return Ok(None);
    }
    // What goes keeps out of the circle: it touches nothing else on the way.
    let apart = |p: Point3| (p - c).length() >= radius - ON_FACE;
    let all_apart = (0..=STEPS)
        .all(|k| apart(corner + (top - corner) * (f64::from(k) / f64::from(STEPS))))
        && root.places(on_root_at).all(|s| apart(root.at(s)))
        && flank.places(along).all(|s| apart(flank.at(s)));
    if !all_apart {
        return Ok(None);
    }
    // And at the far cap, where the two can run otherwise.
    let [far_corner, far_top] = place.ends[1].corners;
    let shift = topo.vertex(far_corner)?.point() - corner;
    for (edge, from, near) in [
        (place.ends[1].edges[0], far_corner, on_root_at),
        (place.ends[1].edges[2], far_top, along),
    ] {
        let run = Run::of(topo, edge, from)?;
        if !run.places(near).all(|s| apart(run.at(s) - shift)) {
            return Ok(None);
        }
    }
    let on_flank = flank.at(along);
    let shares = || (0..=STEPS).map(|k| f64::from(k) / f64::from(STEPS));
    let mut filled: Vec<Point3> = shares().map(|s| root.at(s * on_root_at)).collect();
    for s in shares() {
        let arm = (on_root - c) * (1.0 - s) + (on_flank - c) * s;
        let Ok(arm) = arm.normalize() else {
            return Ok(None);
        };
        filled.push(c + arm * radius);
    }
    filled.extend(shares().map(|s| flank.at((1.0 - s) * along)));
    Ok(Some(Touch {
        centre: c,
        on_root,
        on_flank,
        filled,
    }))
}

/// Whether another part of the solid stands in what the round fills, or the
/// root or the flank comes through the round between the caps or at the far
/// one. What stands on the root or the flank there crosses their new
/// outlines, which the check of the result reads. A bar that comes from
/// elsewhere and ends short of both touches no face that changes.
fn in_the_way(
    topo: &Topology,
    solid: SolidId,
    place: &Place,
    touch: &Touch,
    (way, length): (Vec3, f64),
    radius: f64,
) -> Result<bool, OperationsError> {
    const SAMPLES: u32 = 32;
    let from = touch.centre;
    let Ok(across) = (touch.on_root - from).normalize() else {
        return Ok(true);
    };
    let up = way.cross(across);
    // A point in the cap's plane, and how far along the edge it lies.
    let flat = |p: Point3| [across, up, way].map(|axis| (p - from).dot(axis));
    let outline: Vec<[f64; 3]> = touch.filled.iter().map(|&p| flat(p)).collect();
    let mut low = [f64::INFINITY, f64::INFINITY, ON_FACE];
    let mut high = [f64::NEG_INFINITY, f64::NEG_INFINITY, length - ON_FACE];
    for p in &outline {
        for k in 0..2 {
            low[k] = low[k].min(p[k]);
            high[k] = high[k].max(p[k]);
        }
    }
    let filled = Aabb3::from_points(touch.filled.iter().flat_map(|&p| [p, p + way * length]));
    let sides = || (0..outline.len()).map(|i| (outline[i], outline[(i + 1) % outline.len()]));
    // Within the outline, and off it.
    let within = |p: [f64; 3]| {
        let mut inside = false;
        for (a, b) in sides() {
            let run = [b[0] - a[0], b[1] - a[1]];
            let arm = [p[0] - a[0], p[1] - a[1]];
            let square = run[0].madd(run[0], run[1] * run[1]);
            let share = if square > 0.0 {
                (arm[0].madd(run[0], arm[1] * run[1]) / square).clamp(0.0, 1.0)
            } else {
                0.0
            };
            if (arm[0] - share * run[0]).hypot(arm[1] - share * run[1]) <= ON_FACE {
                return false;
            }
            if (a[1] > p[1]) != (b[1] > p[1]) && arm[0] < run[0] * arm[1] / run[1] {
                inside = !inside;
            }
        }
        inside
    };
    let gone = [place.wall, place.ends[0].cap, place.ends[1].cap];
    for face in solid_faces(topo, solid)? {
        if gone.contains(&face)
            || !crate::measure::face_set_bounding_box(topo, &[face])?.intersects(filled)
        {
            continue;
        }
        let mesh = crate::tessellate::tessellate(topo, face, 1e-2 * radius)?;
        let corners: Vec<[f64; 3]> = mesh.positions.iter().map(|&p| flat(p)).collect();
        // These two bound what is filled: they only keep off the round.
        if face == place.root || face == place.flank {
            if corners.iter().any(|p| {
                (-ON_FACE..=length + ON_FACE).contains(&p[2]) && p[0].hypot(p[1]) < radius - ON_FACE
            }) {
                return Ok(true);
            }
            continue;
        }
        for side in mesh.indices.chunks_exact(3) {
            for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                let (a, b) = (corners[side[i] as usize], corners[side[j] as usize]);
                // The stretch of it in the outline's box.
                let (mut s, mut t) = (0.0_f64, 1.0_f64);
                for k in 0..3 {
                    let run = b[k] - a[k];
                    if run.abs() <= f64::EPSILON * radius {
                        if a[k] < low[k] || a[k] > high[k] {
                            t = -1.0;
                        }
                        continue;
                    }
                    let (one, two) = ((low[k] - a[k]) / run, (high[k] - a[k]) / run);
                    s = s.max(one.min(two));
                    t = t.min(one.max(two));
                }
                if s > t {
                    continue;
                }
                if (0..=SAMPLES).any(|n| {
                    let at = (t - s).madd(f64::from(n) / f64::from(SAMPLES), s);
                    within([0, 1, 2].map(|k| (b[k] - a[k]).madd(at, a[k])))
                }) {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

/// `edge` cut back to run from the new vertex `to` at `p` instead of its
/// vertex `from`.
fn cut_back(
    topo: &mut Topology,
    edge: EdgeId,
    from: VertexId,
    (to, p): (VertexId, Point3),
) -> Result<Option<EdgeId>, OperationsError> {
    let run = Run::of(topo, edge, from)?;
    let Some(along) = run.share(p) else {
        return Ok(None);
    };
    let curve = match &run.curve {
        EdgeCurve::NurbsCurve(spline) => {
            let (before, after) = curve_split(spline, run.param(along))?;
            EdgeCurve::NurbsCurve(if run.forward { after } else { before })
        }
        curve @ (EdgeCurve::Line | EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_)) => curve.clone(),
    };
    let data = topo.edge(edge)?;
    let mut cut = Edge::new(
        if run.forward { to } else { data.start() },
        if run.forward { data.end() } else { to },
        curve,
    );
    cut.set_tolerance(data.tolerance());
    Ok(Some(topo.add_edge(cut)))
}

fn round(
    topo: &mut Topology,
    solid: SolidId,
    edge: EdgeId,
    place: &Place,
    radius: f64,
) -> Result<Option<SolidId>, OperationsError> {
    let Some((way, length)) = line(topo, edge)? else {
        return Ok(None);
    };
    let [corner, top] = [0, 1].map(|i| topo.vertex(place.ends[0].corners[i]).map(Vertex::point));
    let (corner, top) = (corner?, top?);
    let Some(out) = outward(topo, place.root, corner)? else {
        return Ok(None);
    };
    if out.dot(top - corner) <= 0.0 {
        return Ok(None);
    }
    let Some(touch) = touch(topo, place, way, radius)? else {
        return Ok(None);
    };
    // The root and the flank run straight along the edge where it touches,
    // and face the round's axis all the way.
    for (face, p) in [(place.root, touch.on_root), (place.flank, touch.on_flank)] {
        for k in 0..=8 {
            let p = p + way * (length * f64::from(k) / 8.0);
            let to_axis = touch.centre + way * (length * f64::from(k) / 8.0) - p;
            let faces_it = outward(topo, face, p)?
                .is_some_and(|n| n.dot(to_axis) >= (1.0 - 1e-8) * n.length() * radius);
            if !faces_it || off(topo.face(face)?.surface(), p) > ON_FACE {
                return Ok(None);
            }
        }
    }
    if in_the_way(topo, solid, place, &touch, (way, length), radius)? {
        return Ok(None);
    }
    let arc = (touch.on_root - touch.centre).cross(touch.on_flank - touch.centre);
    let Ok(about) = arc.normalize() else {
        return Ok(None);
    };
    let mut new_edges: HashMap<EdgeId, EdgeId> = HashMap::new();
    let mut corners = Vec::with_capacity(2);
    let mut arcs = Vec::with_capacity(2);
    for (end, shift) in place.ends.iter().zip([0.0, length]) {
        let [r, f] = [touch.on_root, touch.on_flank].map(|p| {
            let p = p + way * shift;
            (topo.add_vertex(Vertex::new(p, TOL)), p)
        });
        let (Some(root), Some(flank)) = (
            cut_back(topo, end.edges[0], end.corners[0], r)?,
            cut_back(topo, end.edges[2], end.corners[1], f)?,
        ) else {
            return Ok(None);
        };
        let circle = Circle3D::new(touch.centre + way * shift, about, radius)?;
        let arc = topo.add_edge(Edge::new(r.0, f.0, EdgeCurve::Circle(circle)));
        new_edges.insert(end.edges[0], root);
        new_edges.insert(end.edges[1], arc);
        new_edges.insert(end.edges[2], flank);
        corners.push([r.0, f.0]);
        arcs.push(arc);
    }
    let lines =
        [0, 1].map(|i| topo.add_edge(Edge::new(corners[0][i], corners[1][i], EdgeCurve::Line)));
    new_edges.insert(edge, lines[0]);
    new_edges.insert(place.top, lines[1]);

    // Whether the edge that takes `old`'s place runs as it does.
    let alike = |topo: &Topology, old: EdgeId| -> Result<bool, OperationsError> {
        let data = topo.edge(old)?;
        if old == edge || old == place.top {
            return Ok(data.start() == place.ends[0].corners[usize::from(old == place.top)]);
        }
        // The arcs run from the root to the flank.
        Ok(place
            .ends
            .iter()
            .all(|end| end.edges[1] != old || data.start() == end.corners[0]))
    };
    let mut new_faces: HashMap<FaceId, FaceId> = HashMap::new();
    // How each new edge runs seen from outside the part, in the faces that
    // are kept.
    let mut used: HashMap<EdgeId, bool> = HashMap::new();
    for face in [
        place.root,
        place.flank,
        place.ends[0].cap,
        place.ends[1].cap,
    ] {
        let mut data = topo.face(face)?.clone();
        let mut wires = Vec::new();
        for &wire in std::iter::once(&data.outer_wire()).chain(data.inner_wires()) {
            let mut edges = topo.wire(wire)?.edges().to_vec();
            for oe in &mut edges {
                let old = oe.edge();
                if let Some(&new) = new_edges.get(&old) {
                    let forward = oe.is_forward() == alike(topo, old)?;
                    used.insert(new, forward != data.is_reversed());
                    *oe = OrientedEdge::new(new, forward);
                }
            }
            wires.push(Wire::new(edges, true)?);
        }
        let mut wires = wires.into_iter().map(|wire| topo.add_wire(wire));
        if let Some(outer) = wires.next() {
            data.set_outer_wire(outer);
        }
        *data.inner_wires_mut() = wires.collect();
        new_faces.insert(face, topo.add_face(data));
    }
    // The round faces its axis, and uses each of its edges the other way.
    let sense = |edge: EdgeId| used.get(&edge).copied().unwrap_or(false);
    let forward = sense(lines[0]);
    let ring = if forward {
        [lines[0], arcs[1], lines[1], arcs[0]]
    } else {
        [lines[0], arcs[0], lines[1], arcs[1]]
    };
    let ring = ring
        .map(|edge| OrientedEdge::new(edge, sense(edge)))
        .to_vec();
    let wire = topo.add_wire(Wire::new(ring, true)?);
    let surface = FaceSurface::Cylinder(CylindricalSurface::new(touch.centre, way, radius)?);
    let mut band = Face::new(wire, Vec::new(), surface);
    band.set_reversed(true);
    let band = topo.add_face(band);
    new_faces.insert(place.wall, band);

    let old = topo.solid(solid)?.clone();
    let mut shells = Vec::new();
    for shell in std::iter::once(old.outer_shell()).chain(old.inner_shells().iter().copied()) {
        let faces = topo.shell(shell)?.faces();
        let faces = faces
            .iter()
            .map(|face| new_faces.get(face).copied().unwrap_or(*face))
            .collect();
        shells.push(topo.add_shell(Shell::new(faces)?));
    }
    let outer = shells.remove(0);
    Ok(Some(topo.add_solid(Solid::new(outer, shells))))
}
