//! Rounds of straight edges cut as prisms.
//!
//! A straight convex edge between two faces that are each a plane or a
//! cylinder whose axis runs along the edge is rounded by a cylinder along
//! the edge: in any section square to the edge the round is the circle of
//! the radius tangent to both faces' traces, and the material it takes off
//! is the region between the edge, the round's two contacts and its arc.
//! Cutting that region, run along the edge, rounds the edge exactly; run on
//! past the edge's ends it notches the end faces as a round running on to
//! them does.
//!
//! Two such rounds on the sides of a strip narrower than their radii
//! together overlap; the blend engine refuses them, but the two cuts leave
//! the rounds meeting along their intersection, a crease along the strip,
//! the strip gone.
//!
//! A round whose plane face narrows under it, a wall standing past the
//! face's far edge (a concave edge along the round), rests on the face's
//! plane there and is cut off by the wall's plane, the wall rising to meet
//! it: over that edge's run the cut keeps what lies on the wall's material
//! side.

use std::collections::{HashMap, HashSet};

use brepkit_math::curves::Circle3D;
use brepkit_math::madd::Madd;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

/// A face's trace in a section square to the edge.
#[derive(Clone, Copy)]
enum Trace {
    /// A plane: a point on it and its outward normal.
    Line { normal: Vec3 },
    /// A cylinder about an axis along the edge: its axis's point in the
    /// section, its radius, and whether the material lies inside it.
    Circle {
        centre: Point3,
        radius: f64,
        inside: bool,
    },
}

/// One edge's prism: its section's corners at the edge's start, the
/// section's outline (the round's arc and the faces' sides), and its run.
struct Prism {
    /// The outline at the section through the edge's start: points and,
    /// for each, the arc centre and radius of the piece that ends there
    /// (`None` for a straight piece).
    outline: Vec<(Point3, Option<(Point3, f64)>)>,
    along: Vec3,
    /// Where the cut starts, back along the edge from its start, and how
    /// far it runs.
    back: f64,
    run: f64,
    /// The volume of material it takes off: its section's area times the
    /// length between the end faces through the section's centroid.
    volume: f64,
    /// Its contacts, as lines along the edge: each face and a point on it.
    contacts: [(FaceId, Point3); 2],
    /// How far along the edge's own run each contact goes, from end face to
    /// end face.
    spans: [[f64; 2]; 2],
    /// Stretches where a contact lies past a concave edge of its plane face
    /// (the face narrower than the round there): the wall beyond rises to
    /// meet the round, so the prism keeps nothing on the wall's material
    /// side over the edge's run.
    clips: Vec<Clip>,
}

/// A wall's plane cutting a prism over a stretch of the edge, short of the
/// contact on a face: its outward normal, a point of it, and the stretch
/// along the edge from the edge's start (unbounded where the wall runs on
/// past the edge's end).
#[derive(Clone, Copy)]
struct Clip {
    /// The face the contact lies on.
    face: FaceId,
    normal: Vec3,
    point: Point3,
    lo: f64,
    hi: f64,
    /// The stretch along the edge that the wall's face itself takes up.
    wall: [f64; 2],
}

/// An earlier round's contact on a face: the face, a point of the line, its
/// direction, and how far the round runs along it from that point.
type ContactLine = (FaceId, Point3, Vec3, [f64; 2]);

/// The outward normal of `face` at the foot of `p` on its surface.
pub fn outward(topo: &Topology, face: FaceId, p: Point3) -> Option<Vec3> {
    let data = topo.face(face).ok()?;
    let surface = data.surface();
    let n = if let FaceSurface::Plane { normal, .. } = surface {
        *normal
    } else {
        let (u, v) = surface.project_point(p)?;
        surface.normal(u, v)
    };
    let n = n.normalize().ok()?;
    Some(if data.is_reversed() { -n } else { n })
}

/// `face`'s trace in the section through `a` square to `along`: a plane
/// containing the edge's direction, or a cylinder whose axis runs along it.
fn trace(topo: &Topology, face: FaceId, a: Point3, along: Vec3) -> Option<Trace> {
    let n = outward(topo, face, a)?;
    match topo.face(face).ok()?.surface() {
        FaceSurface::Plane { normal, .. } => {
            (normal.dot(along).abs() <= 1e-9).then_some(Trace::Line { normal: n })
        }
        FaceSurface::Cylinder(c) => {
            if 1.0 - c.axis().dot(along).abs() > 1e-9 {
                return None;
            }
            let o = c.origin();
            let centre = o + c.axis() * (a - o).dot(c.axis());
            let radial = (a - centre).normalize().ok()?;
            Some(Trace::Circle {
                centre,
                radius: c.radius(),
                inside: n.dot(radial) > 0.0,
            })
        }
        FaceSurface::Cone(_)
        | FaceSurface::Sphere(_)
        | FaceSurface::Torus(_)
        | FaceSurface::Nurbs(_) => None,
    }
}

/// Points on the trace offset `r` into the material: a line (a point and
/// a direction) or a circle (centre and radius).
enum Offset {
    Line(Point3, Vec3),
    Circle(Point3, f64),
}

fn offset(t: Trace, a: Point3, along: Vec3, r: f64) -> Option<Offset> {
    match t {
        Trace::Line { normal } => Some(Offset::Line(
            a - normal * r,
            along.cross(normal).normalize().ok()?,
        )),
        Trace::Circle {
            centre,
            radius,
            inside,
        } => {
            let rho = if inside { radius - r } else { radius + r };
            (rho > 0.0).then_some(Offset::Circle(centre, rho))
        }
    }
}

/// The round's centre in the section: where the two offsets meet, the
/// meeting nearest the edge's point `a`.
fn centre(o1: &Offset, o2: &Offset, a: Point3, along: Vec3) -> Option<Point3> {
    let line_circle = |p: Point3, d: Vec3, c: Point3, rho: f64| -> Vec<Point3> {
        let w = p - c;
        let b = d.dot(w);
        let disc = b * b - (w.dot(w) - rho * rho);
        if disc < 0.0 {
            return Vec::new();
        }
        let s = disc.sqrt();
        vec![p + d * (-b - s), p + d * (-b + s)]
    };
    let candidates = match (o1, o2) {
        (Offset::Line(p1, d1), Offset::Line(p2, d2)) => {
            // p1 + s d1 = p2 + t d2, in the section plane.
            let n = d1.cross(*d2);
            let denom = n.dot(along);
            if denom.abs() < 1e-12 {
                return None;
            }
            let s = (*p2 - *p1).cross(*d2).dot(along) / denom;
            vec![*p1 + *d1 * s]
        }
        (Offset::Line(p, d), Offset::Circle(c, rho))
        | (Offset::Circle(c, rho), Offset::Line(p, d)) => line_circle(*p, *d, *c, *rho),
        (Offset::Circle(c1, r1), Offset::Circle(c2, r2)) => {
            let between = *c2 - *c1;
            let dist = between.length();
            if dist < 1e-12 || dist > r1 + r2 || dist < (r1 - r2).abs() {
                Vec::new()
            } else {
                let x = (dist * dist + r1 * r1 - r2 * r2) / (2.0 * dist);
                let h = (r1 * r1 - x * x).max(0.0).sqrt();
                let u = between * (1.0 / dist);
                let v = along.cross(u);
                let mid = *c1 + u * x;
                vec![mid + v * h, mid - v * h]
            }
        }
    };
    candidates
        .into_iter()
        .min_by(|p, q| (*p - a).length().total_cmp(&(*q - a).length()))
}

/// Where the round of radius `r` centred at `c` touches the trace.
fn contact(t: Trace, c: Point3, r: f64) -> Option<Point3> {
    match t {
        Trace::Line { normal } => Some(c + normal * r),
        Trace::Circle { centre, radius, .. } => {
            Some(centre + (c - centre).normalize().ok()? * radius)
        }
    }
}

/// The trace's tangent direction at `p`, square to the edge.
fn tangent(t: Trace, p: Point3, along: Vec3) -> Option<Vec3> {
    match t {
        Trace::Line { normal } => along.cross(normal).normalize().ok(),
        Trace::Circle { centre, .. } => along.cross(p - centre).normalize().ok(),
    }
}

/// Where the lines through `p` along `dp` and through `q` along `dq` meet,
/// in the section square to `along`.
fn meet(p: Point3, dp: Vec3, q: Point3, dq: Vec3, along: Vec3) -> Option<Point3> {
    let denom = dp.cross(dq).dot(along);
    if denom.abs() < 1e-12 {
        return None;
    }
    let s = (q - p).cross(dq).dot(along) / denom;
    Some(p + dp * s)
}

/// How the material ends past an edge's end: on a plane face it runs out
/// to (the cut runs on past it), or against a wall square to the edge that
/// the material runs on beyond (the cut stops on its plane).
#[derive(Clone, Copy)]
enum End {
    RunOut(Vec3, Point3),
    Wall(Vec3, Point3),
    /// A curved face the material runs out to.
    Curved(FaceId),
}

/// How far along `along` from `p` the line through it meets `face`'s
/// surface, near `guess`; `None` where it does not cross it there.
fn meets_surface(topo: &Topology, face: FaceId, p: Point3, along: Vec3, guess: f64) -> Option<f64> {
    const STEPS: usize = 50;
    let surface = topo.face(face).ok()?.surface();
    let mut t = guess;
    for _ in 0..STEPS {
        let q = p + along * t;
        let (u, v) = surface.project_point(q)?;
        let n = surface.normal(u, v).normalize().ok()?;
        let slope = n.dot(along);
        if slope.abs() < 0.1 {
            return None;
        }
        let foot = surface.evaluate(u, v)?;
        let step = n.dot(foot - q) / slope;
        t += step;
        if step.abs() <= 1e-10 * (t - guess).abs().max(1.0) {
            // The foot stands where the line crosses, not off a trimmed
            // patch's side.
            let q = p + along * t;
            let (u, v) = surface.project_point(q)?;
            return ((surface.evaluate(u, v)? - q).length() <= 1e-7).then_some(t);
        }
    }
    None
}

/// How the material ends past `vertex` along `out` (see [`End`]): a face at
/// the vertex other than the edge's two faces, a plane where there is one.
fn end_plane(
    topo: &Topology,
    faces: &[FaceId],
    vertex: brepkit_topology::vertex::VertexId,
    sides: [FaceId; 2],
    out: Vec3,
) -> Result<Option<End>, crate::OperationsError> {
    let p = topo.vertex(vertex)?.point();
    let mut found = None;
    let mut curved = Vec::new();
    for &face in faces {
        if sides.contains(&face) {
            continue;
        }
        if !brepkit_topology::explorer::face_vertices(topo, face)?.contains(&vertex) {
            continue;
        }
        let Some(n) = outward(topo, face, p) else {
            continue;
        };
        if !topo.face(face)?.surface().is_planar() {
            if n.dot(out) > 0.2 {
                curved.push(face);
            }
            continue;
        }
        // It faces on along the edge, so the material ends there; or it
        // faces back square to the edge, a wall the material runs on past.
        let end = if n.dot(out) > 0.2 {
            End::RunOut(n, p)
        } else if n.dot(out) < -1.0 + 1e-9 {
            End::Wall(n, p)
        } else {
            continue;
        };
        if found.is_some() {
            return Ok(None);
        }
        found = Some(end);
    }
    if let (None, &[face]) = (found, curved.as_slice()) {
        found = Some(End::Curved(face));
    }
    Ok(found)
}

/// How far a plane face reaches from `a` towards `p`: the farthest any
/// point of its outline lies along that way.
fn plane_reach(
    topo: &Topology,
    face: FaceId,
    a: Point3,
    p: Point3,
) -> Result<Option<f64>, crate::OperationsError> {
    const SAMPLES: u32 = 16;
    let Ok(dir) = (p - a).normalize() else {
        return Ok(None);
    };
    let face = topo.face(face)?;
    let mut reach = f64::NEG_INFINITY;
    for oe in topo.wire(face.outer_wire())?.edges() {
        let edge = topo.edge(oe.edge())?;
        let (s, e) = (
            topo.vertex(edge.start())?.point(),
            topo.vertex(edge.end())?.point(),
        );
        let (t0, t1) = edge.curve().domain_with_endpoints(s, e);
        for k in 0..=SAMPLES {
            let t = t0 + (t1 - t0) * f64::from(k) / f64::from(SAMPLES);
            let q = edge.curve().evaluate_with_endpoints(t, s, e);
            reach = reach.max((q - a).dot(dir));
        }
    }
    Ok(Some(reach))
}

/// The prism of `edge` rounded at `r`, or `None` where it is no straight
/// convex edge between planes and cylinders along it, ending on a plane
/// face at each end.
#[allow(clippy::too_many_lines)]
fn prism(
    topo: &Topology,
    faces: &[FaceId],
    adjacency: &brepkit_topology::adjacency::AdjacencyIndex,
    edge: EdgeId,
    r: f64,
    earlier: &[ContactLine],
) -> Result<Option<Prism>, crate::OperationsError> {
    const SAMPLES: usize = 32;
    let data = topo.edge(edge)?;
    if !matches!(data.curve(), EdgeCurve::Line) {
        return Ok(None);
    }
    let (start, end) = (data.start(), data.end());
    let (a, b) = (topo.vertex(start)?.point(), topo.vertex(end)?.point());
    let length = (b - a).length();
    let Ok(along) = (b - a).normalize() else {
        return Ok(None);
    };
    let &[f1, f2] = adjacency.faces_for_edge(edge) else {
        return Ok(None);
    };
    let (Some(t1), Some(t2)) = (trace(topo, f1, a, along), trace(topo, f2, a, along)) else {
        return Ok(None);
    };
    let (Some(n1), Some(n2)) = (outward(topo, f1, a), outward(topo, f2, a)) else {
        return Ok(None);
    };
    let (Some(o1), Some(o2)) = (offset(t1, a, along, r), offset(t2, a, along, r)) else {
        return Ok(None);
    };
    let Some(mut c) = centre(&o1, &o2, a, along) else {
        return Ok(None);
    };
    let (Some(mut p1), Some(mut p2)) = (contact(t1, c, r), contact(t2, c, r)) else {
        return Ok(None);
    };
    // A face an earlier round already ends on, narrower than this round
    // needs: the earlier round's contact there is this round's crease with
    // it, and the ball rolls over that line (a radius from it) and on the
    // other face.
    for (k, face) in [f1, f2].into_iter().enumerate() {
        let own = if k == 0 { p1 } else { p2 };
        let mut crease = None;
        for &(on, point, dir, run) in earlier {
            if on != face || 1.0 - dir.dot(along).abs() > 1e-9 {
                continue;
            }
            // The line's point in this section, and its run along this edge.
            let q = point + along * (a - point).dot(along);
            let [s, t] = run.map(|x| (point + dir * x - a).dot(along));
            let (lo, hi) = (s.min(t), s.max(t));
            // Past the earlier contact: farther from the edge along the face.
            if (q - a).dot(own - a) <= 0.0
                || (own - a).length() <= (q - a).length()
                || hi <= 1e-9 * r
                || lo >= length - 1e-9 * r
            {
                continue;
            }
            // Beside a part of the edge only, the two rounds meet there and
            // this one ends on the face past it: no one section cuts both.
            if lo > 1e-6 * r || hi < length - 1e-6 * r {
                return Ok(None);
            }
            if crease.is_none_or(|c: Point3| (q - a).length() < (c - a).length()) {
                crease = Some(q);
            }
        }
        let Some(q) = crease else {
            continue;
        };
        let other = if k == 0 { &o2 } else { &o1 };
        let Some(moved) = centre(other, &Offset::Circle(q, r), a, along) else {
            return Ok(None);
        };
        let other_trace = if k == 0 { t2 } else { t1 };
        let Some(touch) = contact(other_trace, moved, r) else {
            return Ok(None);
        };
        c = moved;
        if k == 0 {
            (p1, p2) = (q, touch);
        } else {
            (p1, p2) = (touch, q);
        }
    }
    // A contact past the far side of its plane face: the round does not
    // fit the face (its far edge, within a file's digits of the face's
    // width, as the mitre allows).
    for (face, t, p) in [(f1, t1, p1), (f2, t2, p2)] {
        if !matches!(t, Trace::Line { .. }) {
            continue;
        }
        if let Some(reach) = plane_reach(topo, face, a, p)?
            && (p - a).length() > reach + 5e-10 * reach.abs().max(r)
        {
            return Ok(None);
        }
    }
    // A hole in a plane face between the edge and the round's contact lies
    // under the round's band: where it runs down into the part, the round
    // would cut through whatever lies in it (a pin in a slot), so that is
    // refused, as the walking engine refuses it. A boss's foot is left be.
    for (face, t, p) in [(f1, t1, p1), (f2, t2, p2)] {
        if let Trace::Line { normal } = t
            && hole_under_band(topo, adjacency, face, normal, [a, p], along, length)?
        {
            return Ok(None);
        }
    }
    // A contact past a concave edge of its plane face that runs along the
    // edge (the face narrows under the round there, a wall standing beyond
    // it): over that edge's run the round rests on the face's plane and the
    // wall's plane cuts it off, the wall rising to meet it.
    let mut clips = Vec::new();
    for (face, t, p) in [(f1, t1, p1), (f2, t2, p2)] {
        let Trace::Line {
            normal: face_normal,
        } = t
        else {
            continue;
        };
        clips.extend(walls_under_contact(
            topo,
            adjacency,
            face,
            face_normal,
            [a, p],
            along,
            length,
        )?);
    }
    // Convex: the centre lies inside both faces' material, the corner
    // outside the round.
    if (c - a).dot(n1) >= 0.0 || (c - a).dot(n2) >= 0.0 || (a - c).length() <= r {
        return Ok(None);
    }
    // The corner a little outside, so the cut leaves no film along the
    // edge; each side runs from a contact along the face's tangent there to
    // where it meets the face's tangent at the corner, outside a face that
    // bulges. A plane face's side stays on its plane, off whatever stands on
    // the face: the corner moves along the plane, or not at all between two.
    let out = match (t1, t2) {
        (Trace::Line { .. }, Trace::Line { .. }) => Vec3::new(0.0, 0.0, 0.0),
        (Trace::Line { .. }, Trace::Circle { .. }) => a - p1,
        (Trace::Circle { .. }, Trace::Line { .. }) => a - p2,
        (Trace::Circle { .. }, Trace::Circle { .. }) => n1 + n2,
    };
    let corner = a + out.normalize().unwrap_or(out) * (1e-3 * r);
    let side = |t: Trace, p: Point3| -> Option<Option<Point3>> {
        match t {
            Trace::Line { .. } => Some(None),
            Trace::Circle { inside, .. } if !inside => Some(None),
            Trace::Circle { .. } => {
                let k = meet(
                    p,
                    tangent(t, p, along)?,
                    corner,
                    tangent(t, a, along)?,
                    along,
                )?;
                Some(Some(k))
            }
        }
    };
    let (Some(k1), Some(k2)) = (side(t1, p1), side(t2, p2)) else {
        return Ok(None);
    };
    let mut outline: Vec<(Point3, Option<(Point3, f64)>)> = vec![(corner, None)];
    if let Some(k) = k1 {
        outline.push((k, None));
    }
    outline.push((p1, None));
    outline.push((p2, Some((c, r))));
    if let Some(k) = k2 {
        outline.push((k, None));
    }
    // The section's outline, its arc sampled.
    let ring = ring_of(&outline, along, SAMPLES);
    // The section's area and centroid, from its true corner and its arc
    // drawn finely (the corner moved out and the arc's chords would
    // overstate the material it takes off).
    let mut exact = outline.clone();
    exact[0].0 = a;
    let fine = ring_of(&exact, along, FINE_SAMPLES);
    let x = (p1 - a)
        .normalize()
        .map_err(|_| crate::OperationsError::InvalidInput {
            reason: "a round's contact on its edge".into(),
        })?;
    let y = along.cross(x);
    let (mut area, mut cx, mut cy) = (0.0, 0.0, 0.0);
    for (i, p) in fine.iter().enumerate() {
        let q = fine[(i + 1) % fine.len()];
        let (px, py) = ((*p - a).dot(x), (*p - a).dot(y));
        let (qx, qy) = ((q - a).dot(x), (q - a).dot(y));
        let cross = px * qy - qx * py;
        area += cross;
        cx += (px + qx) * cross;
        cy += (py + qy) * cross;
    }
    area *= 0.5;
    if area.abs() < 1e-12 {
        return Ok(None);
    }
    let centroid = a + x * (cx / (6.0 * area)) + y * (cy / (6.0 * area));
    // Each end on a plane face, which the cut runs past.
    let mut along_at = [0.0; 2];
    let mut spans = [[0.0; 2]; 2];
    let mut reach = [0.0_f64; 2];
    let mut stops = [false; 2];
    let mut curved = [false; 2];
    // Whether each end lies square to the edge, and where along the edge the
    // section first comes to it.
    let mut square = [false; 2];
    let mut short_of = [f64::NEG_INFINITY, f64::INFINITY];
    for (k, (vertex, dir)) in [(start, -along), (end, along)].into_iter().enumerate() {
        let Some(end_kind) = end_plane(topo, faces, vertex, [f1, f2], dir)? else {
            return Ok(None);
        };
        // A wall the material runs on past, or an end face square to the
        // edge: the cut stops on its plane (run on, it would cut a step
        // just past the end).
        square[k] = match end_kind {
            End::RunOut(n, _) | End::Wall(n, _) => 1.0 - n.dot(along).abs() <= 1e-9,
            End::Curved(_) => false,
        };
        curved[k] = matches!(end_kind, End::Curved(_));
        stops[k] = matches!(end_kind, End::Wall(..)) || square[k];
        // Along the edge from `a` to the end face through a point `p` of
        // the section.
        let hit = |p: Point3| -> Option<f64> {
            match end_kind {
                End::RunOut(n, q) | End::Wall(n, q) => {
                    let denom = n.dot(along);
                    (denom.abs() > 1e-9).then(|| n.dot(q - p) / denom)
                }
                End::Curved(face) => {
                    let guess = if k == 0 { 0.0 } else { length };
                    meets_surface(topo, face, p, along, guess)
                }
            }
        };
        let Some(t) = hit(centroid) else {
            return Ok(None);
        };
        along_at[k] = t;
        for (span, p) in spans.iter_mut().zip([p1, p2]) {
            let Some(t) = hit(p) else {
                return Ok(None);
            };
            span[k] = if k == 0 { t.max(0.0) } else { t.min(length) };
        }
        for &p in &ring {
            let Some(t) = hit(p) else {
                return Ok(None);
            };
            (reach[k], short_of[k]) = if k == 0 {
                (reach[k].min(t), short_of[k].max(t))
            } else {
                (reach[k].max(t), short_of[k].min(t))
            };
        }
    }
    clips.retain(|clip| clip.hi > reach[0] + 1e-9 * r && clip.lo < reach[1] - 1e-9 * r);
    for (face, t, p) in [(f1, t1, p1), (f2, t2, p2)] {
        if let Trace::Line { normal } = t
            && wall_across_band(topo, adjacency, face, normal, [a, p], along, reach, &clips)?
        {
            return Ok(None);
        }
    }
    // A wall's part of the prism ends square to the edge. Where it reaches an
    // end the material leaves aslant, it would stand out past the part there,
    // unless the wall itself runs on past the end.
    for (k, inner) in short_of.into_iter().enumerate() {
        let reaches = |clip: &Clip| {
            if k == 0 {
                clip.lo < inner && clip.wall[0] > reach[0] - r
            } else {
                clip.hi > inner && clip.wall[1] < reach[1] + r
            }
        };
        if !square[k] && clips.iter().any(reaches) {
            return Ok(None);
        }
    }
    // Past an end the material runs out at, on by a margin; at a wall, to
    // its plane exactly.
    // Past a curved end the prism runs well on: the round leaves its faces
    // along the end's own borders, and an end cap just past where it crosses
    // them would all but graze the crossing.
    let margin = |k: usize| match (stops[k], curved[k]) {
        (true, _) => 0.0,
        (false, true) => 0.5 * r,
        (false, false) => 1e-2 * r,
    };
    let back = -reach[0] + margin(0);
    let run = reach[1] + margin(1) + back;
    if back < 0.0 || run <= 0.0 || length <= 0.0 {
        return Ok(None);
    }
    // Each clip keeps the section's part on the wall's material side over
    // its stretch.
    let mut volume = area.abs() * (along_at[1] - along_at[0]);
    for clip in &clips {
        let kept: Vec<Point3> = clip_ring(&fine, clip.normal, clip.point);
        let stretch = clip.hi.min(along_at[1]) - clip.lo.max(along_at[0]);
        if stretch > 0.0 {
            volume -= ring_area(&kept, along) * stretch;
        }
    }
    Ok(Some(Prism {
        outline,
        along,
        back,
        run,
        volume,
        contacts: [(f1, p1), (f2, p2)],
        spans,
        clips,
    }))
}

/// How finely a section's arc is drawn to measure its area.
const FINE_SAMPLES: usize = 1024;

/// The section's outline as points, each arc drawn in `samples` chords.
fn ring_of(
    outline: &[(Point3, Option<(Point3, f64)>)],
    along: Vec3,
    samples: usize,
) -> Vec<Point3> {
    let mut ring = Vec::new();
    for (i, &(p, arc)) in outline.iter().enumerate() {
        let from = outline[(i + outline.len() - 1) % outline.len()].0;
        if let Some((centre, radius)) = arc {
            let (u, w) = (
                (from - centre) * (1.0 / radius),
                (p - centre) * (1.0 / radius),
            );
            let angle = u.dot(w).clamp(-1.0, 1.0).acos();
            let v = along.cross(u);
            let sign = if v.dot(w) >= 0.0 { 1.0 } else { -1.0 };
            for k in 1..=samples {
                #[allow(clippy::cast_precision_loss)]
                let t = angle * (k as f64) / (samples as f64);
                ring.push(centre + (u * t.cos() + v * (sign * t.sin())) * radius);
            }
        } else {
            ring.push(p);
        }
    }
    ring
}

/// The area of a ring of points in a section square to `along`.
fn ring_area(ring: &[Point3], along: Vec3) -> f64 {
    let Some(&o) = ring.first() else {
        return 0.0;
    };
    let mut sum = Vec3::new(0.0, 0.0, 0.0);
    for (i, &p) in ring.iter().enumerate() {
        let q = ring[(i + 1) % ring.len()];
        sum += (p - o).cross(q - o);
    }
    0.5 * sum.dot(along).abs()
}

/// The part of a ring on the material side of the plane through `point`
/// with outward `normal`.
fn clip_ring(ring: &[Point3], normal: Vec3, point: Point3) -> Vec<Point3> {
    let side = |p: Point3| (p - point).dot(normal);
    let mut kept = Vec::new();
    for (i, &p) in ring.iter().enumerate() {
        let q = ring[(i + 1) % ring.len()];
        let (sp, sq) = (side(p), side(q));
        if sp <= 0.0 {
            kept.push(p);
        }
        if (sp < 0.0) != (sq < 0.0) && (sp - sq).abs() > 0.0 {
            kept.push(p + (q - p) * (sp / (sp - sq)));
        }
    }
    kept
}

/// Whether a hole of the plane `face` (outward `normal`) reaches into the
/// strip between the edge (through `a`, along `along`, `length` long) and
/// its contact `p`, the hole running down into the part under the round
/// (a slot, perhaps with a pin standing in it), where the cut would meet
/// whatever lies in it. A hole whose faces all stand out of the part (the
/// foot of a boss) is passed over: the cut runs under the boss's foot.
fn hole_under_band(
    topo: &Topology,
    adjacency: &brepkit_topology::adjacency::AdjacencyIndex,
    face: FaceId,
    normal: Vec3,
    [a, p]: [Point3; 2],
    along: Vec3,
    length: f64,
) -> Result<bool, crate::OperationsError> {
    const SAMPLES: u32 = 16;
    let reach = (p - a).length();
    let Ok(towards) = (p - a).normalize() else {
        return Ok(false);
    };
    let data = topo.face(face)?;
    for &wire in data.inner_wires() {
        if !runs_down(topo, adjacency, face, wire, normal, a, reach)? {
            continue;
        }
        for oe in topo.wire(wire)?.edges() {
            let edge = topo.edge(oe.edge())?;
            let (s, e) = (
                topo.vertex(edge.start())?.point(),
                topo.vertex(edge.end())?.point(),
            );
            let (t0, t1) = edge.curve().domain_with_endpoints(s, e);
            for k in 0..=SAMPLES {
                let t = t0 + (t1 - t0) * f64::from(k) / f64::from(SAMPLES);
                let q = edge.curve().evaluate_with_endpoints(t, s, e);
                let (across, run) = ((q - a).dot(towards), (q - a).dot(along));
                if across < reach && run > 0.0 && run < length {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

/// Whether any face round the hole `wire` of `face` reaches into the part
/// past the face's plane (through `a`, outward `normal`), past a small
/// fraction of `reach`.
fn runs_down(
    topo: &Topology,
    adjacency: &brepkit_topology::adjacency::AdjacencyIndex,
    face: FaceId,
    wire: brepkit_topology::wire::WireId,
    normal: Vec3,
    a: Point3,
    reach: f64,
) -> Result<bool, crate::OperationsError> {
    const SAMPLES: u32 = 8;
    let below = 1e-6 * reach.max(1.0);
    for oe in topo.wire(wire)?.edges() {
        for &wall in adjacency.faces_for_edge(oe.edge()) {
            if wall == face {
                continue;
            }
            let data = topo.face(wall)?;
            for &w in std::iter::once(&data.outer_wire()).chain(data.inner_wires()) {
                for we in topo.wire(w)?.edges() {
                    let edge = topo.edge(we.edge())?;
                    let (s, e) = (
                        topo.vertex(edge.start())?.point(),
                        topo.vertex(edge.end())?.point(),
                    );
                    let (t0, t1) = edge.curve().domain_with_endpoints(s, e);
                    for k in 0..=SAMPLES {
                        let t = t0 + (t1 - t0) * f64::from(k) / f64::from(SAMPLES);
                        let q = edge.curve().evaluate_with_endpoints(t, s, e);
                        if (q - a).dot(normal) < -below {
                            return Ok(true);
                        }
                    }
                }
            }
        }
    }
    Ok(false)
}

/// Whether a wall standing on the plane `face` (outward `normal`) crosses
/// the strip between the edge (through `a`, along `along`) and its contact
/// `p` over the run from `t0` to `t1`, where none of the `clips` cuts the
/// round off: a wall aslant to the edge, or a curved one, which the round
/// would cut into.
#[allow(clippy::too_many_arguments)]
fn wall_across_band(
    topo: &Topology,
    adjacency: &brepkit_topology::adjacency::AdjacencyIndex,
    face: FaceId,
    normal: Vec3,
    [a, p]: [Point3; 2],
    along: Vec3,
    [t0, t1]: [f64; 2],
    clips: &[Clip],
) -> Result<bool, crate::OperationsError> {
    const SAMPLES: u32 = 256;
    let reach = (p - a).length();
    let Ok(towards) = (p - a).normalize() else {
        return Ok(false);
    };
    let near = 1e-7 * reach.max(1.0);
    for oe in topo.wire(topo.face(face)?.outer_wire())?.edges() {
        let edge = topo.edge(oe.edge())?;
        let (s, e) = (
            topo.vertex(edge.start())?.point(),
            topo.vertex(edge.end())?.point(),
        );
        let (k0, k1) = edge.curve().domain_with_endpoints(s, e);
        let crosses = (0..=SAMPLES).any(|k| {
            let k = k0 + (k1 - k0) * f64::from(k) / f64::from(SAMPLES);
            let q = edge.curve().evaluate_with_endpoints(k, s, e);
            let (across, run) = ((q - a).dot(towards), (q - a).dot(along));
            across > near
                && across < reach - near
                && run > t0 + near
                && run < t1 - near
                && !clips.iter().any(|clip| {
                    (clip.lo - near..=clip.hi + near).contains(&run)
                        && (clip.point - a).dot(towards) <= across + near
                })
        });
        if !crosses {
            continue;
        }
        for &wall in adjacency.faces_for_edge(oe.edge()) {
            if wall != face && stands_over(topo, wall, normal, a, near)? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Whether the face `wall` reaches more than `near` over the plane through
/// `a` with outward `normal`.
fn stands_over(
    topo: &Topology,
    wall: FaceId,
    normal: Vec3,
    a: Point3,
    near: f64,
) -> Result<bool, crate::OperationsError> {
    const SAMPLES: u32 = 8;
    for oe in topo.wire(topo.face(wall)?.outer_wire())?.edges() {
        let edge = topo.edge(oe.edge())?;
        let (s, e) = (
            topo.vertex(edge.start())?.point(),
            topo.vertex(edge.end())?.point(),
        );
        let (k0, k1) = edge.curve().domain_with_endpoints(s, e);
        for k in 0..=SAMPLES {
            let k = k0 + (k1 - k0) * f64::from(k) / f64::from(SAMPLES);
            let q = edge.curve().evaluate_with_endpoints(k, s, e);
            if (q - a).dot(normal) > near {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// The walls past which a contact on the plane `face` lands: each straight
/// edge of the face running along the edge, between the edge's point `a`
/// and the contact `p` in the section, whose other face is a plane along
/// the edge meeting `face` in a concave edge. Each gives the wall's plane
/// and the stretch of the edge's run along it.
fn walls_under_contact(
    topo: &Topology,
    adjacency: &brepkit_topology::adjacency::AdjacencyIndex,
    face: FaceId,
    face_normal: Vec3,
    [a, p]: [Point3; 2],
    along: Vec3,
    length: f64,
) -> Result<Vec<Clip>, crate::OperationsError> {
    const TOL: f64 = 1e-9;
    let reach = (p - a).length();
    let Ok(towards) = (p - a).normalize() else {
        return Ok(Vec::new());
    };
    let mut clips = Vec::new();
    let data = topo.face(face)?;
    for oe in topo.wire(data.outer_wire())?.edges() {
        let edge = topo.edge(oe.edge())?;
        if !matches!(edge.curve(), EdgeCurve::Line) {
            continue;
        }
        let (s, e) = (
            topo.vertex(edge.start())?.point(),
            topo.vertex(edge.end())?.point(),
        );
        let Ok(dir) = (e - s).normalize() else {
            continue;
        };
        if 1.0 - dir.dot(along).abs() > TOL {
            continue;
        }
        // Between the edge and the contact, across the section.
        let across = (s - a).dot(towards);
        if across <= TOL * reach.max(1.0) || across >= reach * (1.0 - TOL) {
            continue;
        }
        let Some(&wall) = adjacency
            .faces_for_edge(oe.edge())
            .iter()
            .find(|&&f| f != face)
        else {
            continue;
        };
        let FaceSurface::Plane { .. } = topo.face(wall)?.surface() else {
            continue;
        };
        let Some(wall_normal) = outward(topo, wall, s) else {
            continue;
        };
        if wall_normal.dot(along).abs() > TOL {
            continue;
        }
        // Concave: the wall faces back towards the edge across the face,
        // and stands on the face's outer side.
        if wall_normal.dot(a - s) <= 0.0 {
            continue;
        }
        let on_wall: Vec<Point3> = brepkit_topology::explorer::face_vertices(topo, wall)?
            .into_iter()
            .filter_map(|v| topo.vertex(v).ok().map(Vertex::point))
            .collect();
        let taken = on_wall
            .iter()
            .map(|&q| (q - a).dot(along))
            .fold([f64::INFINITY, f64::NEG_INFINITY], |[lo, hi], t| {
                [lo.min(t), hi.max(t)]
            });
        let farthest = on_wall
            .iter()
            .map(|&q| (q - s).dot(face_normal))
            .fold(0.0_f64, |m, d| if d.abs() > m.abs() { d } else { m });
        if farthest <= TOL {
            continue;
        }
        let (t0, t1) = ((s - a).dot(along), (e - a).dot(along));
        let (lo, hi) = (t0.min(t1), t0.max(t1));
        clips.push(Clip {
            face,
            normal: wall_normal,
            point: s,
            lo: if lo <= TOL * length.max(1.0) {
                f64::NEG_INFINITY
            } else {
                lo
            },
            hi: if hi >= length * (1.0 - TOL) {
                f64::INFINITY
            } else {
                hi
            },
            wall: taken,
        });
    }
    Ok(clips)
}

/// The prism's section as a face, moved back along the edge by its `back`.
fn section_face(topo: &mut Topology, p: &Prism) -> Result<FaceId, crate::OperationsError> {
    let shift = p.along * (-p.back);
    let points: Vec<Point3> = p.outline.iter().map(|&(q, _)| q + shift).collect();
    let vertices: Vec<_> = points
        .iter()
        .map(|&q| topo.add_vertex(Vertex::new(q, 1e-7)))
        .collect();
    let n = points.len();
    let mut edges = Vec::with_capacity(n);
    for i in 0..n {
        let j = (i + 1) % n;
        let curve = match p.outline[j].1 {
            None => EdgeCurve::Line,
            Some((centre, radius)) => {
                let centre = centre + shift;
                // The arc from `i` to `j` the short way, counter-clockwise
                // about its normal.
                let normal = if (points[i] - centre).cross(points[j] - centre).dot(p.along) >= 0.0 {
                    p.along
                } else {
                    -p.along
                };
                EdgeCurve::Circle(Circle3D::new(centre, normal, radius)?)
            }
        };
        let id = topo.add_edge(Edge::new(vertices[i], vertices[j], curve));
        edges.push(OrientedEdge::new(id, true));
    }
    let wire = topo.add_wire(Wire::new(edges, true)?);
    Ok(brepkit_topology::builder::make_planar_face_from_wire(
        topo, wire,
    )?)
}

/// A block on `clip`'s wall's material side, reaching well past the
/// prism's section, over the clip's stretch of the prism's run.
fn wall_block(
    topo: &mut Topology,
    p: &Prism,
    clip: &Clip,
    r: f64,
) -> Result<SolidId, crate::OperationsError> {
    let size = 10.0 * r;
    let (start, end) = (-p.back - r, p.run - p.back + r);
    let lo = clip.lo.max(start);
    let hi = clip.hi.min(end);
    // The outline lies in the section through the edge's start.
    let start_section = p.outline[0].0;
    let across = p.along.cross(clip.normal);
    let on = clip.point + p.along * ((start_section - clip.point).dot(p.along) + lo);
    let corners = [
        on + across * size,
        on - across * size,
        on - across * size - clip.normal * size,
        on + across * size - clip.normal * size,
    ];
    let wire = brepkit_topology::builder::make_polygon_wire(topo, &corners, 1e-7)?;
    let face = brepkit_topology::builder::make_planar_face_from_wire(topo, wire)?;
    crate::extrude::extrude(topo, face, p.along, hi - lo)
}

/// `p` as a solid, stopping at each wall's plane over the wall's stretch;
/// `None` where a wall's part cannot be cut off it exactly.
fn tool(topo: &mut Topology, p: &Prism, r: f64) -> Result<Option<SolidId>, crate::OperationsError> {
    let base = section_face(topo, p)?;
    let mut tool = crate::extrude::extrude(topo, base, p.along, p.run)?;
    for clip in &p.clips {
        let block = wall_block(topo, p, clip, r)?;
        match crate::boolean::boolean_with_options(
            topo,
            crate::boolean::BooleanOp::Cut,
            tool,
            block,
            crate::boolean::BooleanOptions {
                mesh_fallback: false,
                ..crate::boolean::BooleanOptions::default()
            },
        ) {
            Ok(outside) => tool = outside,
            Err(e) => {
                log::debug!("fillet by prisms: a wall's clip failed: {e}");
                return Ok(None);
            }
        }
    }
    Ok(Some(tool))
}

/// Whether a contact of `p` leaves `solid` between its ends: past an edge of
/// its face that the part falls away over, where a ball rolls on to the face
/// beyond and the prism would leave a crest. A contact goes on or off the
/// part only where an outline of its surface's faces crosses its line or
/// turns off it, so one point between each two such places tells. Where a
/// wall stops the prism short of the contact, nothing is cut there.
fn contact_leaves(
    topo: &Topology,
    solid: SolidId,
    faces: &[FaceId],
    p: &Prism,
    r: f64,
) -> Result<bool, crate::OperationsError> {
    const STEPS: u32 = 64;
    /// An outline's vertex this near the contact's line lies on it.
    const ON_LINE: f64 = 1e-7;
    for ((face, at), [from, to]) in p.contacts.into_iter().zip(p.spans) {
        let Some(normal) = outward(topo, face, at) else {
            return Ok(true);
        };
        let across = p.along.cross(normal);
        let surface = topo.face(face)?.surface();
        let walls = || p.clips.iter().filter(|clip| clip.face == face);
        let mut stops = vec![from, to];
        stops.extend(walls().flat_map(|clip| [clip.lo, clip.hi]));
        for &face in faces {
            let data = topo.face(face)?;
            if !crate::cavities::same_surface(data.surface(), surface) {
                continue;
            }
            for &wire in std::iter::once(&data.outer_wire()).chain(data.inner_wires()) {
                for oe in topo.wire(wire)?.edges() {
                    let edge = topo.edge(oe.edge())?;
                    let (s, e) = (
                        topo.vertex(edge.start())?.point(),
                        topo.vertex(edge.end())?.point(),
                    );
                    let (t0, t1) = edge.curve().domain_with_endpoints(s, e);
                    let mut last: Option<(f64, f64)> = None;
                    for k in 0..=STEPS {
                        let t = (t1 - t0).madd(f64::from(k) / f64::from(STEPS), t0);
                        let q = edge.curve().evaluate_with_endpoints(t, s, e) - at;
                        let (run, side) = (q.dot(p.along), q.dot(across));
                        if let Some((run0, side0)) = last
                            && (side0 > 0.0) != (side > 0.0)
                        {
                            stops.push((run - run0).madd(side0 / (side0 - side), run0));
                        }
                        if (k == 0 || k == STEPS) && side.abs() <= ON_LINE {
                            stops.push(run);
                        }
                        last = Some((run, side));
                    }
                }
            }
        }
        stops.retain(|t| (from..=to).contains(t));
        stops.sort_by(f64::total_cmp);
        for pair in stops.windows(2) {
            if pair[1] - pair[0] <= 1e-6 * r {
                continue;
            }
            let mid = f64::midpoint(pair[0], pair[1]);
            if walls().any(|clip| (clip.lo..=clip.hi).contains(&mid)) {
                continue;
            }
            let q = at + p.along * mid;
            if crate::classify::classify_point(topo, solid, q, 0.0, 1e-7)?
                == crate::classify::PointClassification::Outside
            {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// What rounding the one edge `edge` of `solid` at `r` cuts away, or `None`
/// where it is no edge [`fillet_by_prisms`] takes or its round runs off a
/// face on to one that falls away beyond.
///
/// # Errors
///
/// Returns an error on a failed topology lookup.
pub fn edge_tool(
    topo: &mut Topology,
    solid: SolidId,
    edge: EdgeId,
    r: f64,
) -> Result<Option<SolidId>, crate::OperationsError> {
    let faces = brepkit_topology::explorer::solid_faces(topo, solid)?;
    let adjacency = brepkit_topology::adjacency::AdjacencyIndex::build_from_faces(topo, &faces)?;
    let Some(p) = prism(topo, &faces, &adjacency, edge, r, &[])? else {
        return Ok(None);
    };
    if contact_leaves(topo, solid, &faces, &p, r)? {
        log::debug!("fillet by prisms: {edge:?}'s round runs off its face");
        return Ok(None);
    }
    tool(topo, &p, r)
}

/// Rounds `edges` at `radius` by cutting away each one's prism (see the
/// module docs). `None` unless every edge is a straight convex edge between
/// planes and cylinders along it ending on faces it runs out at, no three of them
/// meeting at a corner, or when a cut fails or takes nothing off, the
/// material taken off is more than the prisms hold or less than the largest,
/// or the result is not valid or falls into more pieces than the part.
///
/// # Errors
///
/// Returns an error on a failed topology lookup.
pub fn fillet_by_prisms(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
) -> Result<Option<SolidId>, crate::OperationsError> {
    if edges.is_empty() || radius <= 0.0 {
        return Ok(None);
    }
    let faces = brepkit_topology::explorer::solid_faces(topo, solid)?;
    let adjacency = brepkit_topology::adjacency::AdjacencyIndex::build_from_faces(topo, &faces)?;
    // Three rounds meeting at a corner close on a ball there, which their
    // prisms do not cut.
    let mut meeting: HashMap<brepkit_topology::vertex::VertexId, usize> = HashMap::new();
    let mut read: HashSet<EdgeId> = HashSet::new();
    for &edge in edges {
        if !read.insert(edge) {
            continue;
        }
        let edge = topo.edge(edge)?;
        for vertex in [edge.start(), edge.end()] {
            let count = meeting.entry(vertex).or_default();
            *count += 1;
            if *count > 2 {
                return Ok(None);
            }
        }
    }
    let mut prisms = Vec::with_capacity(edges.len());
    let mut seen: HashSet<EdgeId> = HashSet::new();
    for &edge in edges {
        if !seen.insert(edge) {
            continue;
        }
        let earlier: Vec<ContactLine> = prisms
            .iter()
            .flat_map(|p: &Prism| {
                let run = [-p.back, p.run - p.back];
                p.contacts.iter().map(move |&(f, q)| (f, q, p.along, run))
            })
            .collect();
        let Some(p) = prism(topo, &faces, &adjacency, edge, radius, &earlier)? else {
            return Ok(None);
        };
        prisms.push(p);
    }
    let opts = crate::boolean::BooleanOptions {
        mesh_fallback: false,
        ..crate::boolean::BooleanOptions::default()
    };
    let before = crate::measure::solid_volume(topo, solid, 1e-3 * radius)?;
    let mut result = solid;
    let mut left = before;
    for p in &prisms {
        let Some(tool) = tool(topo, p, radius)? else {
            return Ok(None);
        };
        match crate::boolean::boolean_with_options(
            topo,
            crate::boolean::BooleanOp::Cut,
            result,
            tool,
            opts,
        ) {
            Ok(cut) => result = cut,
            Err(e) => {
                log::debug!("fillet by prisms: a cut failed: {e}");
                return Ok(None);
            }
        }
        let after = crate::measure::solid_volume(topo, result, 1e-3 * radius)?;
        if left - after <= 1e-3 * p.volume {
            log::debug!(
                "fillet by prisms: a cut took off {}, its prism holds {}",
                left - after,
                p.volume
            );
            return Ok(None);
        }
        left = after;
    }
    let removed = before - left;
    let total: f64 = prisms.iter().map(|p| p.volume).sum();
    let largest = prisms.iter().map(|p| p.volume).fold(0.0, f64::max);
    let tol = 1e-3 * total;
    if removed > total + tol || removed < largest - tol {
        log::debug!(
            "fillet by prisms: took off {removed}, the prisms hold {total} (the largest {largest})"
        );
        return Ok(None);
    }
    if !crate::validate::validate_solid(topo, result)?.is_valid() {
        log::debug!("fillet by prisms: the result is not valid");
        return Ok(None);
    }
    // A boss whose whole foot lies on the strip is cut free of the part.
    let pieces = crate::compound_ops::solid_pieces(topo, result)?.len();
    if pieces > 1 && pieces > crate::compound_ops::solid_pieces(topo, solid)?.len() {
        log::debug!("fillet by prisms: the cut parts the solid");
        return Ok(None);
    }
    Ok(Some(result))
}
