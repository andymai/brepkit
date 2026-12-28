//! Exact offsets by topological image.
//!
//! While no face collapses and no edge turns round, offsetting a solid
//! bounded by analytic faces keeps its topology: each face lies on its
//! surface's offset, each vertex where the offsets of its faces meet, and
//! each line, circle or ellipse edge on the same kind of curve through the
//! moved vertices. This builds that image directly and declines (`None`)
//! wherever the premise fails, so the caller can take another route.

use brepkit_math::madd::Madd;
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{PI, TAU};

use brepkit_math::curves::{Circle3D, Ellipse3D};
use brepkit_math::frame::Frame3;
use brepkit_math::nurbs::fitting::interpolate;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer;
use brepkit_topology::face::{Face, FaceId, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::vertex::{Vertex, VertexId};
use brepkit_topology::wire::{OrientedEdge, Wire, WireId};

use crate::error::OffsetError;
use crate::offset::offset_surface;

/// The offset of every face of `solid` by `distance`, built as the image of
/// the solid's own topology, or `None` when that image is not the offset.
///
/// A solid with cavities is taken outward, where its outer wall grows and
/// each cavity shrinks into itself or closes up, and declined inward, where a
/// cavity's image can pass the outer wall's without either turning round. A
/// lump inside a cavity grows toward the cavity's wall, so a shell of more
/// than one piece is declined beside a cavity.
///
/// # Errors
///
/// Returns [`OffsetError`] if a topology lookup fails.
pub fn offset_solid(
    topo: &mut Topology,
    solid: SolidId,
    distance: f64,
    tol: f64,
) -> Result<Option<SolidId>, OffsetError> {
    let solid_data = topo.solid(solid)?;
    let cavities = solid_data.inner_shells().len();
    let mut shells: Vec<Vec<FaceId>> = std::iter::once(solid_data.outer_shell())
        .chain(solid_data.inner_shells().iter().copied())
        .map(|s| topo.shell(s).map(|s| s.faces().to_vec()))
        .collect::<Result<_, _>>()?;
    if cavities > 0 {
        if distance < 0.0 {
            log::debug!("offset image: the solid has cavities");
            return Ok(None);
        }
        for faces in shells.split_off(1) {
            if !closes_up(topo, &faces, distance, tol)? {
                shells.push(faces);
            }
        }
        for faces in &shells {
            if !one_piece(topo, faces)? {
                log::debug!("offset image: a shell beside a cavity has several pieces");
                return Ok(None);
            }
        }
    }
    let mut images = Vec::with_capacity(shells.len());
    for faces in &shells {
        let keep: BTreeSet<usize> = faces.iter().map(|f| f.index()).collect();
        let Some(image) = build_image(topo, faces, &|_| distance, &keep, false, tol)? else {
            return Ok(None);
        };
        if !image
            .faces
            .values()
            .all(|&f| loops_stay_apart(topo, f, tol))
        {
            log::debug!("offset image: a face's loops meet");
            return Ok(None);
        }
        let mapped = faces.iter().map(|f| image.faces[&f.index()]).collect();
        images.push(topo.add_shell(Shell::new(mapped)?));
    }
    let outer = images.remove(0);
    Ok(Some(topo.add_solid(Solid::new(outer, images))))
}

/// Whether the cavity bounded by `faces` is gone once its walls move
/// `distance` into it: it is no wider than twice that across one of its own
/// faces, so no ball of that radius fits in it.
fn closes_up(
    topo: &Topology,
    faces: &[FaceId],
    distance: f64,
    tol: f64,
) -> Result<bool, OffsetError> {
    let mut across: Vec<Vec3> = Vec::new();
    // Balls of one radius about the points of an ellipse: its centre, its two
    // half axes and the radius, each nought where the part has none.
    let mut parts: Vec<(Point3, [Vec3; 2], f64)> = Vec::new();
    let none = [Vec3::new(0.0, 0.0, 0.0); 2];
    for &id in faces {
        // A plane, a cylinder or a cone reaches furthest on its boundary, or
        // at the tip of a cone.
        match topo.face(id)?.surface() {
            FaceSurface::Plane { normal, .. } => across.push(*normal),
            FaceSurface::Cylinder(c) => across.extend([c.axis(), c.x_axis()]),
            FaceSurface::Cone(c) => {
                across.extend([c.axis(), c.x_axis()]);
                if holds_its_tip(topo, topo.face(id)?) {
                    parts.push((c.apex(), none, 0.0));
                }
            }
            FaceSurface::Sphere(s) => {
                across.push(s.x_axis());
                parts.push((s.center(), none, s.radius()));
            }
            FaceSurface::Torus(t) => {
                across.push(t.z_axis());
                let ring = [t.x_axis(), t.y_axis()].map(|a| a * t.major_radius());
                parts.push((t.center(), ring, t.minor_radius()));
            }
            FaceSurface::Nurbs(_) => return Ok(false),
        }
        for edge in explorer::face_edges(topo, id)? {
            let edge = topo.edge(edge)?;
            match edge.curve() {
                EdgeCurve::Line => {
                    for v in [edge.start(), edge.end()] {
                        parts.push((topo.vertex(v)?.point(), none, 0.0));
                    }
                }
                EdgeCurve::Circle(c) => {
                    let ring = [c.u_axis(), c.v_axis()].map(|a| a * c.radius());
                    parts.push((c.center(), ring, 0.0));
                }
                EdgeCurve::Ellipse(e) => {
                    let ring = [e.u_axis() * e.semi_major(), e.v_axis() * e.semi_minor()];
                    parts.push((e.center(), ring, 0.0));
                }
                EdgeCurve::NurbsCurve(c) => {
                    parts.extend(c.control_points().iter().map(|&p| (p, none, 0.0)));
                }
            }
        }
    }
    let origin = Point3::new(0.0, 0.0, 0.0);
    Ok(across.iter().any(|n| {
        let (low, high) = parts.iter().fold(
            (f64::INFINITY, f64::NEG_INFINITY),
            |(low, high), (center, [a, b], radius)| {
                let at = n.dot(*center - origin);
                let half = radius + n.dot(*a).hypot(n.dot(*b));
                (low.min(at - half), high.max(at + half))
            },
        );
        high - low <= 2.0 * distance + tol
    }))
}

/// Whether a cone's wall holds the cone's tip off its boundary: its one loop
/// runs round the axis, with no seam to the tip and back.
fn holds_its_tip(topo: &Topology, face: &Face) -> bool {
    if !face.inner_wires().is_empty() {
        return false;
    }
    let Some(points) = wire_points(topo, face.outer_wire()) else {
        return true;
    };
    let around = points
        .iter()
        .map(|(p, _)| face.surface().project_point(*p).map_or(0.0, |(u, _)| u));
    let turned: f64 = around
        .clone()
        .zip(around.cycle().skip(1))
        .take(points.len())
        .map(|(u, next)| (next - u + PI).rem_euclid(TAU) - PI)
        .sum();
    turned.abs() > PI
}

/// Whether every one of `faces` is joined to the others across shared edges.
fn one_piece(topo: &Topology, faces: &[FaceId]) -> Result<bool, OffsetError> {
    let mut on_edge: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut edges_of: Vec<Vec<usize>> = Vec::with_capacity(faces.len());
    for (k, &face) in faces.iter().enumerate() {
        let edges: Vec<usize> = explorer::face_edges(topo, face)?
            .iter()
            .map(|e| e.index())
            .collect();
        for &e in &edges {
            on_edge.entry(e).or_default().push(k);
        }
        edges_of.push(edges);
    }
    let mut reached = BTreeSet::from([0]);
    let mut open = vec![0];
    while let Some(k) = open.pop() {
        for &next in edges_of[k].iter().flat_map(|e| &on_edge[e]) {
            if reached.insert(next) {
                open.push(next);
            }
        }
    }
    Ok(reached.len() == faces.len())
}

/// `solid` hollowed to a wall of thickness `|distance|`, inside its faces
/// when `distance` is negative and outside them when positive, with each of
/// `open` removed and a rim closing the wall where it was; built as two
/// images of the solid's topology, or `None` when they are not the offset.
///
/// The open faces must be planar, without holes or seams, and touch no
/// other open face; a solid with cavities is declined.
///
/// # Errors
///
/// Returns [`OffsetError`] if a topology lookup fails.
pub fn thick_solid(
    topo: &mut Topology,
    solid: SolidId,
    distance: f64,
    open: &[FaceId],
    tol: f64,
) -> Result<Option<SolidId>, OffsetError> {
    let solid_data = topo.solid(solid)?;
    if !solid_data.inner_shells().is_empty() {
        return Ok(None);
    }
    let faces = topo.shell(solid_data.outer_shell())?.faces().to_vec();
    let open_set: BTreeSet<usize> = open.iter().map(|f| f.index()).collect();
    if open_set
        .iter()
        .any(|i| !faces.iter().any(|f| f.index() == *i))
    {
        return Ok(None);
    }
    let mut open_vertices: BTreeSet<usize> = BTreeSet::new();
    for &f in open {
        let face = topo.face(f)?;
        if !face.inner_wires().is_empty() || !matches!(face.surface(), FaceSurface::Plane { .. }) {
            return Ok(None);
        }
        let wire = topo.wire(face.outer_wire())?;
        let mut seen = BTreeSet::new();
        let mut vertices = BTreeSet::new();
        for oe in wire.edges() {
            if !seen.insert(oe.edge().index()) {
                return Ok(None);
            }
            let edge = topo.edge(oe.edge())?;
            vertices.insert(edge.start().index());
            vertices.insert(edge.end().index());
        }
        if !vertices.is_disjoint(&open_vertices) {
            return Ok(None);
        }
        open_vertices.extend(vertices);
    }

    let closed: BTreeSet<usize> = faces
        .iter()
        .map(|f| f.index())
        .filter(|i| !open_set.contains(i))
        .collect();
    let (outside, inside) = if distance < 0.0 {
        (0.0, distance)
    } else {
        (distance, 0.0)
    };
    let open_ref = &open_set;
    let at = |d: f64| {
        move |f: FaceId| {
            if open_ref.contains(&f.index()) {
                0.0
            } else {
                d
            }
        }
    };
    let Some(outer) = build_image(topo, &faces, &at(outside), &closed, false, tol)? else {
        return Ok(None);
    };
    let Some(inner) = build_image(topo, &faces, &at(inside), &closed, true, tol)? else {
        return Ok(None);
    };

    let mut shell_faces: Vec<FaceId> = Vec::new();
    for image in [&outer, &inner] {
        for &f in image.faces.values() {
            if !loops_stay_apart(topo, f, tol) {
                log::debug!("offset image: a face's loops meet");
                return Ok(None);
            }
            shell_faces.push(f);
        }
    }
    for &f in open {
        let face = topo.face(f)?;
        let (reversed, surface) = (face.is_reversed(), face.surface().clone());
        let wire = topo.wire(face.outer_wire())?.edges().to_vec();
        let rim_outer: Vec<OrientedEdge> = wire
            .iter()
            .map(|oe| OrientedEdge::new(outer.edges[&oe.edge().index()], oe.is_forward()))
            .collect();
        let rim_inner: Vec<OrientedEdge> = wire
            .iter()
            .rev()
            .map(|oe| OrientedEdge::new(inner.edges[&oe.edge().index()], !oe.is_forward()))
            .collect();
        let outer_wire = topo.add_wire(Wire::new(rim_outer, true)?);
        let inner_wire = topo.add_wire(Wire::new(rim_inner, true)?);
        let rim = if reversed {
            Face::new_reversed(outer_wire, vec![inner_wire], surface)
        } else {
            Face::new(outer_wire, vec![inner_wire], surface)
        };
        let rim = topo.add_face(rim);
        if !loops_stay_apart(topo, rim, tol) {
            log::debug!("offset image: a rim's loops meet");
            return Ok(None);
        }
        shell_faces.push(rim);
    }

    if open.is_empty() {
        let outer_shell = topo.add_shell(Shell::new(outer.faces.values().copied().collect())?);
        let cavity = topo.add_shell(Shell::new(inner.faces.values().copied().collect())?);
        return Ok(Some(topo.add_solid(Solid::new(outer_shell, vec![cavity]))));
    }
    let shell = topo.add_shell(Shell::new(shell_faces)?);
    Ok(Some(topo.add_solid(Solid::new(shell, vec![]))))
}

/// The new entities of an image, keyed by the originals' arena indices.
struct Image {
    edges: BTreeMap<usize, EdgeId>,
    faces: BTreeMap<usize, FaceId>,
}

/// A face read before any entity is added.
struct FaceData {
    id: FaceId,
    reversed: bool,
    surface: FaceSurface,
    offset: FaceSurface,
    wires: Vec<Vec<OrientedEdge>>,
}

/// The image of `faces` with each face moved `distance(face)` along its
/// outward normal: every vertex and edge of `faces`, and a face for each of
/// `keep` (facing the other way when `flip`, as a cavity's wall does).
/// `None` when a face is not analytic, a vertex sits on a cone's apex or
/// finds no point on all its faces' offsets, or an edge is not a line, a
/// circle, a plane's ellipse or the spline seam of a cylinder, a cone or a
/// torus, turns round, collapses, or leaves its faces' offsets.
#[allow(clippy::too_many_lines)]
fn build_image(
    topo: &mut Topology,
    faces: &[FaceId],
    distance: &dyn Fn(FaceId) -> f64,
    keep: &BTreeSet<usize>,
    flip: bool,
    tol: f64,
) -> Result<Option<Image>, OffsetError> {
    let mut data = Vec::with_capacity(faces.len());
    for &id in faces {
        let face = topo.face(id)?;
        let surface = face.surface().clone();
        if matches!(surface, FaceSurface::Nurbs(_)) {
            log::debug!("offset image: face {} is NURBS", id.index());
            return Ok(None);
        }
        let d = distance(id);
        let outward = if face.is_reversed() { -d } else { d };
        let Ok(offset) = offset_surface(id, &surface, outward) else {
            log::debug!("offset image: face {} collapses", id.index());
            return Ok(None);
        };
        let wires = std::iter::once(face.outer_wire())
            .chain(face.inner_wires().iter().copied())
            .map(|w| topo.wire(w).map(|w| w.edges().to_vec()))
            .collect::<Result<_, _>>()?;
        data.push(FaceData {
            id,
            reversed: face.is_reversed(),
            surface,
            offset,
            wires,
        });
    }

    let mut edge_faces: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    let mut vertex_faces: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    let mut edges: BTreeMap<usize, (VertexId, VertexId, EdgeCurve)> = BTreeMap::new();
    let mut vertex_ids: BTreeMap<usize, VertexId> = BTreeMap::new();
    for (k, fd) in data.iter().enumerate() {
        for oe in fd.wires.iter().flatten() {
            let edge = topo.edge(oe.edge())?;
            let (s, e) = (edge.start(), edge.end());
            edge_faces.entry(oe.edge().index()).or_default().insert(k);
            for v in [s, e] {
                vertex_faces.entry(v.index()).or_default().insert(k);
                vertex_ids.insert(v.index(), v);
            }
            edges
                .entry(oe.edge().index())
                .or_insert_with(|| (s, e, edge.curve().clone()));
        }
    }

    let mut points: BTreeMap<usize, Point3> = BTreeMap::new();
    for (&vi, &v) in &vertex_ids {
        points.insert(vi, topo.vertex(v)?.point());
    }
    straighten_seams(&data, &edge_faces, &mut edges, &mut points);

    // A seam, or a line where a cylinder or a cone runs on smoothly into the
    // next face, stays at its angle about the axis: the offsets at its ends
    // meet all round a rim, and do not say where along it.
    let mut held: BTreeMap<usize, Vec<FaceSurface>> = BTreeMap::new();
    for (ei, (s, e, curve)) in &edges {
        if s == e || !matches!(curve, EdgeCurve::Line) {
            continue;
        }
        let surfaces: Vec<&FaceSurface> =
            edge_faces[ei].iter().map(|&k| &data[k].surface).collect();
        for v in [s, e] {
            if let Some(plane) = angle_kept(&surfaces, points[&v.index()]) {
                held.entry(v.index()).or_default().push(plane);
            }
        }
    }

    let mut moved: BTreeMap<usize, Point3> = BTreeMap::new();
    for (vi, ks) in &vertex_faces {
        let p = points[vi];
        let on_apex = ks.iter().any(
            |&k| matches!(&data[k].surface, FaceSurface::Cone(c) if (p - c.apex()).length() <= tol),
        );
        if on_apex {
            log::debug!("offset image: vertex {vi} is a cone's apex");
            return Ok(None);
        }
        let surfaces: Vec<&FaceSurface> = ks
            .iter()
            .map(|&k| &data[k].offset)
            .chain(held.get(vi).into_iter().flatten())
            .collect();
        let Some(q) = place(p, &surfaces) else {
            log::debug!("offset image: vertex {vi}'s {} faces do not meet", ks.len());
            return Ok(None);
        };
        moved.insert(*vi, q);
    }

    let mut curves: BTreeMap<usize, EdgeCurve> = BTreeMap::new();
    for (ei, (s, e, curve)) in &edges {
        let (p0, p1) = (points[&s.index()], points[&e.index()]);
        let (q0, q1) = (moved[&s.index()], moved[&e.index()]);
        let image = match curve {
            EdgeCurve::Line if s == e => {
                curves.insert(*ei, EdgeCurve::Line);
                continue;
            }
            EdgeCurve::Line => {
                let (was, now) = (p1 - p0, q1 - q0);
                if now.length() <= tol || was.dot(now) <= 0.0 {
                    log::debug!("offset image: line {ei} turns round or collapses");
                    return Ok(None);
                }
                EdgeCurve::Line
            }
            EdgeCurve::Circle(c) => {
                let Some(c) = image_circle(c, p0, q0, q1, tol) else {
                    log::debug!("offset image: circle {ei} leaves its axis or collapses");
                    return Ok(None);
                };
                EdgeCurve::Circle(c)
            }
            EdgeCurve::Ellipse(e) if edge_faces[ei].len() > 1 => {
                let sides: Vec<(&FaceSurface, &FaceSurface)> = edge_faces[ei]
                    .iter()
                    .map(|&k| (&data[k].surface, &data[k].offset))
                    .collect();
                let Some(e) = image_ellipse(e, &sides, [q0, q1]) else {
                    log::debug!("offset image: ellipse {ei} is no plane's section, or collapses");
                    return Ok(None);
                };
                EdgeCurve::Ellipse(e)
            }
            EdgeCurve::Ellipse(_) | EdgeCurve::NurbsCurve(_) => {
                let ks = &edge_faces[ei];
                let Some(seam) = seam_image(&data, ks, curve, (p0, p1), (q0, q1), tol) else {
                    log::debug!("offset image: edge {ei} is no plane's section and no seam");
                    return Ok(None);
                };
                curves.insert(*ei, seam);
                continue;
            }
        };
        // Where the edge lies on its faces, its image does too, and an arc's
        // middle stays on its side of the axis (not the complement).
        let (t0, t1) = curve.domain_with_endpoints(p0, p1);
        let x = curve.evaluate_with_endpoints(0.5 * (t0 + t1), p0, p1);
        let ks = &edge_faces[ei];
        let on_faces = ks.iter().all(|&k| {
            residual(&data[k].surface, x).is_some_and(|(r, _)| r.abs() <= 1e-9 * scale_of(x))
        });
        if on_faces {
            let (s0, s1) = image.domain_with_endpoints(q0, q1);
            let z = image.evaluate_with_endpoints(0.5 * (s0 + s1), q0, q1);
            let stays = ks.iter().all(|&k| {
                residual(&data[k].offset, z).is_some_and(|(r, _)| r.abs() <= 1e-8 * scale_of(z))
            });
            let same_side = match (curve, &image) {
                (EdgeCurve::Circle(was), EdgeCurve::Circle(now)) => {
                    (z - now.center()).dot(x - was.center()) > 0.0
                }
                (EdgeCurve::Ellipse(was), EdgeCurve::Ellipse(now)) => {
                    (z - now.center()).dot(x - was.center()) > 0.0
                }
                _ => true,
            };
            if !stays || !same_side {
                log::debug!("offset image: edge {ei}'s image leaves its faces' offsets");
                return Ok(None);
            }
        }
        curves.insert(*ei, image);
    }

    let new_vertices: BTreeMap<usize, VertexId> = moved
        .iter()
        .map(|(&vi, &q)| (vi, topo.add_vertex(Vertex::new(q, tol))))
        .collect();
    let mut new_edges: BTreeMap<usize, EdgeId> = BTreeMap::new();
    for (ei, curve) in curves {
        let (s, e, _) = &edges[&ei];
        let edge = Edge::new(new_vertices[&s.index()], new_vertices[&e.index()], curve);
        new_edges.insert(ei, topo.add_edge(edge));
    }
    let mut new_faces: BTreeMap<usize, FaceId> = BTreeMap::new();
    for fd in data.iter().filter(|fd| keep.contains(&fd.id.index())) {
        let mut wire_ids: Vec<WireId> = Vec::with_capacity(fd.wires.len());
        for wire in &fd.wires {
            let mapped = wire
                .iter()
                .map(|oe| OrientedEdge::new(new_edges[&oe.edge().index()], oe.is_forward()))
                .collect();
            wire_ids.push(topo.add_wire(Wire::new(mapped, true)?));
        }
        let outer = wire_ids.remove(0);
        let face = if fd.reversed == flip {
            Face::new(outer, wire_ids, fd.offset.clone())
        } else {
            Face::new_reversed(outer, wire_ids, fd.offset.clone())
        };
        new_faces.insert(fd.id.index(), topo.add_face(face));
    }
    Ok(Some(Image {
        edges: new_edges,
        faces: new_faces,
    }))
}

/// Runs the spline seam of a cylinder or a cone straight along the wall, where
/// one of its ends can turn round its rim to come in line with the other: no
/// edge but the seam and closed circles meets that end.
fn straighten_seams(
    data: &[FaceData],
    edge_faces: &BTreeMap<usize, BTreeSet<usize>>,
    edges: &mut BTreeMap<usize, (VertexId, VertexId, EdgeCurve)>,
    points: &mut BTreeMap<usize, Point3>,
) {
    let seams: Vec<(usize, usize)> = edges
        .iter()
        .filter(|(_, (s, e, curve))| s != e && matches!(curve, EdgeCurve::NurbsCurve(_)))
        .filter_map(|(ei, _)| {
            let wall = edge_faces[ei]
                .first()
                .filter(|_| edge_faces[ei].len() == 1)?;
            Some((*ei, *wall))
        })
        .collect();
    for (seam, wall) in seams {
        let wall = &data[wall].surface;
        if !matches!(wall, FaceSurface::Cylinder(_) | FaceSurface::Cone(_)) {
            continue;
        }
        let (start, end) = (edges[&seam].0, edges[&seam].1);
        let turns = |v: VertexId| {
            edges.iter().all(|(&ei, (s, e, curve))| {
                ei == seam
                    || (*s != v && *e != v)
                    || (s == e && matches!(curve, EdgeCurve::Circle(_)))
            })
        };
        let (still, turned) = if turns(end) {
            (start, end)
        } else if turns(start) {
            (end, start)
        } else {
            continue;
        };
        let in_line = wall
            .project_point(points[&still.index()])
            .zip(wall.project_point(points[&turned.index()]))
            .and_then(|((u, _), (_, v))| wall.evaluate(u, v));
        if let Some(point) = in_line {
            points.insert(turned.index(), point);
            edges.insert(seam, (start, end, EdgeCurve::Line));
        }
    }
}

/// A point's size, for tolerances relative to its coordinates.
fn scale_of(p: Point3) -> f64 {
    1.0 + (p - Point3::new(0.0, 0.0, 0.0)).length()
}

/// A point's signed distance from a surface along the surface's normal at
/// its foot, and that normal.
fn residual(surface: &FaceSurface, p: Point3) -> Option<(f64, Vec3)> {
    if let FaceSurface::Plane { normal, d } = surface {
        return Some((normal.dot(p - Point3::new(0.0, 0.0, 0.0)) - d, *normal));
    }
    let (u, v) = surface.project_point(p)?;
    let foot = surface.evaluate(u, v)?;
    let n = surface.normal(u, v);
    Some(((p - foot).dot(n), n))
}

/// The point nearest `start` on every one of `surfaces`, by Gauss-Newton
/// steps of least length. `None` if the surfaces do not meet there.
fn place(start: Point3, surfaces: &[&FaceSurface]) -> Option<Point3> {
    let scale = scale_of(start);
    let mut p = start;
    for _ in 0..64 {
        let rows: Vec<(f64, Vec3)> = surfaces
            .iter()
            .map(|s| residual(s, p))
            .collect::<Option<_>>()?;
        if rows.iter().all(|(r, _)| r.abs() <= 1e-14 * scale) {
            return Some(p);
        }
        // Tangent faces share a normal: step along an independent subset.
        let mut basis: Vec<Vec3> = Vec::with_capacity(3);
        let mut kept: Vec<(f64, Vec3)> = Vec::with_capacity(3);
        for &(r, n) in &rows {
            let w = basis.iter().fold(n, |w, q| w - *q * w.dot(*q));
            let len = w.length();
            if len > 1e-6 {
                basis.push(w * (1.0 / len));
                kept.push((r, n));
            }
        }
        p = p + least_step(&kept)?;
    }
    let settled = surfaces
        .iter()
        .all(|s| residual(s, p).is_some_and(|(r, _)| r.abs() <= 1e-9 * scale));
    settled.then_some(p)
}

/// The shortest step `s` with `n_i · s = -r_i` for independent rows.
fn least_step(rows: &[(f64, Vec3)]) -> Option<Vec3> {
    let k = rows.len();
    let mut a = [[0.0_f64; 4]; 3];
    for i in 0..k {
        for j in 0..k {
            a[i][j] = rows[i].1.dot(rows[j].1);
        }
        a[i][3] = rows[i].0;
    }
    // The Gram matrix of independent rows is positive definite.
    for col in 0..k {
        let pivot = a[col][col];
        if pivot.abs() < 1e-14 {
            return None;
        }
        for row in 0..k {
            if row != col {
                let f = a[row][col] / pivot;
                for c in col..4 {
                    a[row][c] -= f * a[col][c];
                }
            }
        }
    }
    Some(
        rows.iter()
            .enumerate()
            .fold(Vec3::new(0.0, 0.0, 0.0), |s, (i, &(_, n))| {
                s - n * (a[i][3] / a[i][i])
            }),
    )
}

/// The circle of `c`'s axis through the moved start `q0`, or `None` if the
/// start crossed the axis or the moved end `q1` is off it.
fn image_circle(c: &Circle3D, p0: Point3, q0: Point3, q1: Point3, tol: f64) -> Option<Circle3D> {
    let n = c.normal();
    let center = c.center() + n * (q0 - c.center()).dot(n);
    let radius = (q0 - center).length();
    if radius <= tol || (q0 - center).dot(p0 - c.center()) <= 0.0 {
        return None;
    }
    let to_end = q1 - center;
    let slack = 1e-8 * scale_of(q1);
    if to_end.dot(n).abs() > slack || (to_end.length() - radius).abs() > slack {
        return None;
    }
    Circle3D::with_axes(center, n, radius, c.u_axis(), c.v_axis()).ok()
}

/// A point of a cylinder's or a cone's axis, and the axis's direction.
fn wall_axis(surface: &FaceSurface) -> Option<(Point3, Vec3)> {
    match surface {
        FaceSurface::Cylinder(c) => Some((c.origin(), c.axis())),
        FaceSurface::Cone(c) => Some((c.apex(), c.axis())),
        FaceSurface::Plane { .. }
        | FaceSurface::Sphere(_)
        | FaceSurface::Torus(_)
        | FaceSurface::Nurbs(_) => None,
    }
}

/// The plane through a cylinder's or a cone's axis and the point `p` of it,
/// where every one of `surfaces` has the same tangent plane at `p`. `None`
/// where they cross at an angle, or none of them is a cylinder or a cone.
fn angle_kept(surfaces: &[&FaceSurface], p: Point3) -> Option<FaceSurface> {
    let (on_axis, axis) = surfaces.iter().find_map(|s| wall_axis(s))?;
    let normals: Vec<Vec3> = surfaces
        .iter()
        .map(|s| residual(s, p).map(|(_, n)| n))
        .collect::<Option<_>>()?;
    if normals.iter().any(|n| n.cross(normals[0]).length() > 1e-6) {
        return None;
    }
    let normal = axis.cross(p - on_axis).normalize().ok()?;
    Some(FaceSurface::Plane {
        normal,
        d: normal.dot(p - Point3::new(0.0, 0.0, 0.0)),
    })
}

/// The ellipse in which the offset of a plane cuts the offset of a cylinder
/// or a cone, where `e` is the section of the two before, given as `sides`:
/// each surface with its offset. The sections are alike, set about the axis
/// of a cylinder or the apex of a cone. `None` for any other pair, or where
/// the image does not pass through the moved `ends`.
fn image_ellipse(
    e: &Ellipse3D,
    sides: &[(&FaceSurface, &FaceSurface)],
    ends: [Point3; 2],
) -> Option<Ellipse3D> {
    let origin = Point3::new(0.0, 0.0, 0.0);
    let (n, was, now) = sides.iter().find_map(|side| {
        if let (FaceSurface::Plane { normal, d: was }, FaceSurface::Plane { d: now, .. }) = side {
            Some((*normal, *was, *now))
        } else {
            None
        }
    })?;
    let (center, scale) = sides.iter().find_map(|side| match side {
        (FaceSurface::Cylinder(before), FaceSurface::Cylinder(after)) => {
            let across = n.dot(after.axis());
            let along = (now - n.dot(after.origin() - origin)) / across;
            let scale = after.radius() / before.radius();
            (across.abs() > 1e-9).then(|| (after.origin() + after.axis() * along, scale))
        }
        (FaceSurface::Cone(before), FaceSurface::Cone(after)) => {
            let from = was - n.dot(before.apex() - origin);
            let to = now - n.dot(after.apex() - origin);
            let scale = to / from;
            (scale > 0.0).then(|| (after.apex() + (e.center() - before.apex()) * scale, scale))
        }
        (
            FaceSurface::Plane { .. }
            | FaceSurface::Cylinder(_)
            | FaceSurface::Cone(_)
            | FaceSurface::Sphere(_)
            | FaceSurface::Torus(_)
            | FaceSurface::Nurbs(_),
            _,
        ) => None,
    })?;
    let image = Ellipse3D::new_with_ref(
        center,
        e.normal(),
        e.semi_major() * scale,
        e.semi_minor() * scale,
        e.u_axis(),
    )
    .ok()?;
    ends.iter()
        .all(|&q| (image.evaluate(image.project(q)) - q).length() <= 1e-8 * scale_of(q))
        .then_some(image)
}

/// Whether a planar face's loops keep clear of one another and of
/// themselves, each hole inside its outer loop and outside the other holes.
/// Walls passing through each other far apart cross on the planar faces
/// between them, as a prism's neck does on its caps.
///
/// A curved face with holes is declined. One without is taken as it is,
/// save a wall with an elliptic rim, which is read rolled out flat: the
/// rim's low side can pass the wall's other end though no line between the
/// two turns round.
fn loops_stay_apart(topo: &Topology, face_id: FaceId, tol: f64) -> bool {
    let Ok(face) = topo.face(face_id) else {
        return false;
    };
    let flat = if let FaceSurface::Plane { normal, .. } = face.surface() {
        flat_loops(topo, face, *normal)
    } else if !face.inner_wires().is_empty() {
        return false;
    } else if has_ellipse(topo, face.outer_wire()) {
        rolled_out(topo, face).map(|rolled| vec![rolled])
    } else {
        return true;
    };
    let Some(flat) = flat else {
        return false;
    };
    let loops: Vec<Vec<Segment>> = flat
        .iter()
        .map(|points| {
            let n = points.len();
            (0..n)
                .map(|i| Segment {
                    a: points[i].0,
                    b: points[(i + 1) % n].0,
                    sag: points[i].1,
                })
                .collect()
        })
        .collect();
    let near =
        |s: &Segment, t: &Segment| segment_distance(s.a, s.b, t.a, t.b) <= tol + s.sag + t.sag;
    for (i, lp) in loops.iter().enumerate() {
        let n = lp.len();
        for a in 0..n {
            for b in (a + 2)..n {
                if !(a == 0 && b == n - 1) && near(&lp[a], &lp[b]) {
                    return false;
                }
            }
        }
        for other in &loops[i + 1..] {
            if lp.iter().any(|s| other.iter().any(|t| near(s, t))) {
                return false;
            }
        }
    }
    let polygon = |lp: &[Segment]| lp.iter().map(|s| s.a).collect::<Vec<_>>();
    let outer = polygon(&loops[0]);
    let holes: Vec<Vec<(f64, f64)>> = loops[1..].iter().map(|lp| polygon(lp)).collect();
    holes.iter().enumerate().all(|(i, hole)| {
        inside(hole[0], &outer)
            && !inside(outer[0], hole)
            && holes
                .iter()
                .enumerate()
                .all(|(j, other)| j == i || !inside(hole[0], other))
    })
}

/// A flattened loop's points, each with the sagitta of the chord to the next.
type FlatLoop = Vec<((f64, f64), f64)>;

/// A planar face's loops in its plane, the outer one first.
fn flat_loops(topo: &Topology, face: &Face, normal: Vec3) -> Option<Vec<FlatLoop>> {
    let origin = Point3::new(0.0, 0.0, 0.0);
    let frame = Frame3::from_normal(origin, normal).ok()?;
    std::iter::once(face.outer_wire())
        .chain(face.inner_wires().iter().copied())
        .map(|wire| {
            let points = wire_points(topo, wire)?;
            let flat = points
                .into_iter()
                .map(|(p, sag)| (((p - origin).dot(frame.x), (p - origin).dot(frame.y)), sag));
            Some(flat.collect())
        })
        .collect()
}

/// Whether an ellipse is among a wire's edges.
fn has_ellipse(topo: &Topology, wire: WireId) -> bool {
    topo.wire(wire).is_ok_and(|w| {
        w.edges().iter().any(|oe| {
            topo.edge(oe.edge())
                .is_ok_and(|e| matches!(e.curve(), EdgeCurve::Ellipse(_)))
        })
    })
}

/// The outer loop of a cylinder's or a cone's wall rolled out flat: the way
/// round, at the loop's narrowest, against the way along the wall. A chord of
/// an ellipse bows up to a fifth more on a rolled cone than in its plane.
///
/// `None` where a chord of an ellipse bows by as much as the ellipse's nearest
/// distance to the axis: it can turn half round the axis or more, and its ends
/// do not tell which way.
fn rolled_out(topo: &Topology, face: &Face) -> Option<FlatLoop> {
    let (on_axis, axis) = wall_axis(face.surface())?;
    for oe in topo.wire(face.outer_wire()).ok()?.edges() {
        if let EdgeCurve::Ellipse(e) = topo.edge(oe.edge()).ok()?.curve() {
            // The plane through the axis and square to the ellipse's holds its
            // long axis, and so its nearest point.
            let nearest = [0.0, PI]
                .map(|t| axis.cross(e.evaluate(t) - on_axis).length())
                .into_iter()
                .fold(f64::INFINITY, f64::min);
            if e.semi_major() * (1.0 - (PI / ARC_STEPS).cos()) >= nearest {
                return None;
            }
        }
    }
    let points = wire_points(topo, face.outer_wire())?;
    let narrowest = points
        .iter()
        .map(|(p, _)| axis.cross(*p - on_axis).length())
        .fold(f64::INFINITY, f64::min);
    let mut last: Option<f64> = None;
    points
        .into_iter()
        .map(|(p, sag)| {
            let (u, v) = face.surface().project_point(p)?;
            let u = last.map_or(u, |last| last + (u - last + PI).rem_euclid(TAU) - PI);
            last = Some(u);
            Some(((u * narrowest, v), 1.25 * sag))
        })
        .collect()
}

/// A chord of a flattened loop, and how far the curve it stands for may bow
/// away from it.
struct Segment {
    a: (f64, f64),
    b: (f64, f64),
    sag: f64,
}

/// Steps along a spline seam: enough that each turns less than half round the
/// axis on a seam that winds round it seven times.
const SEAM_STEPS: usize = 16;

/// Steps a turn along a circle or an ellipse.
const ARC_STEPS: f64 = 128.0;

/// A wire's points in traversal order, each with the sagitta of the chord
/// to the next: each edge's start, and [`ARC_STEPS`] a turn along a circle or
/// an ellipse. A spline is the image of a wall's seam, which runs straight when
/// the wall is rolled out flat ([`seam_image`]), so its chords have no
/// sagitta.
fn wire_points(topo: &Topology, wire: WireId) -> Option<Vec<(Point3, f64)>> {
    let mut points = Vec::new();
    for oe in topo.wire(wire).ok()?.edges() {
        let edge = topo.edge(oe.edge()).ok()?;
        let (a, b) = (
            topo.vertex(edge.start()).ok()?.point(),
            topo.vertex(edge.end()).ok()?.point(),
        );
        let curve = edge.curve();
        // A whole circle's own domain starts at its frame, not at its vertex.
        let (t0, t1) = match curve {
            EdgeCurve::Circle(c) if edge.start() == edge.end() => {
                let at = c.project(a);
                (at, at + TAU)
            }
            EdgeCurve::Line
            | EdgeCurve::Circle(_)
            | EdgeCurve::Ellipse(_)
            | EdgeCurve::NurbsCurve(_) => curve.domain_with_endpoints(a, b),
        };
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let arc = |radius: f64| {
            let steps = ((t1 - t0).abs() / TAU * ARC_STEPS).ceil().max(1.0) as usize;
            #[allow(clippy::cast_precision_loss)]
            let half = (t1 - t0).abs() / (2.0 * steps as f64);
            (steps, radius * (1.0 - half.cos()))
        };
        let (steps, sag) = match curve {
            EdgeCurve::Circle(c) => arc(c.radius()),
            EdgeCurve::Ellipse(e) => arc(e.semi_major()),
            EdgeCurve::Line => (1, 0.0),
            EdgeCurve::NurbsCurve(_) => (SEAM_STEPS, 0.0),
        };
        for k in 0..steps {
            #[allow(clippy::cast_precision_loss)]
            let f = k as f64 / steps as f64;
            let f = if oe.is_forward() { f } else { 1.0 - f };
            points.push((
                curve.evaluate_with_endpoints((t1 - t0).madd(f, t0), a, b),
                sag,
            ));
        }
    }
    Some(points)
}

/// The distance between two 2D segments.
fn segment_distance(p: (f64, f64), q: (f64, f64), r: (f64, f64), s: (f64, f64)) -> f64 {
    let cross = |o: (f64, f64), a: (f64, f64), b: (f64, f64)| {
        (a.0 - o.0).madd(b.1 - o.1, -((a.1 - o.1) * (b.0 - o.0)))
    };
    let (d1, d2) = (cross(p, q, r), cross(p, q, s));
    let (d3, d4) = (cross(r, s, p), cross(r, s, q));
    if d1 * d2 < 0.0 && d3 * d4 < 0.0 {
        return 0.0;
    }
    let to_segment = |x: (f64, f64), a: (f64, f64), b: (f64, f64)| {
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let len2 = dx.madd(dx, dy * dy);
        let t = if len2 > 0.0 {
            ((x.0 - a.0).madd(dx, (x.1 - a.1) * dy) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (x.0 - t.madd(dx, a.0)).hypot(x.1 - t.madd(dy, a.1))
    };
    to_segment(p, r, s)
        .min(to_segment(q, r, s))
        .min(to_segment(r, p, q))
        .min(to_segment(s, p, q))
}

/// Whether a point is inside a closed polyline, by crossings of a ray.
fn inside(x: (f64, f64), poly: &[(f64, f64)]) -> bool {
    let mut odd = false;
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
        if (a.1 > x.1) != (b.1 > x.1) {
            let at = (b.0 - a.0).madd((x.1 - a.1) / (b.1 - a.1), a.0);
            if x.0 < at {
                odd = !odd;
            }
        }
    }
    odd
}

/// The image from `q0` to `q1` of a `seam` from `p0` to `p1` that only one
/// face runs along, a cylinder, a cone or a torus: it turns about the axis
/// and runs along the wall as far as the seam does, both evenly, within `tol`
/// of the face's offset. `None` if the seam is not such a face's own, or no
/// spline comes that near.
fn seam_image(
    data: &[FaceData],
    faces: &BTreeSet<usize>,
    seam: &EdgeCurve,
    (p0, p1): (Point3, Point3),
    (q0, q1): (Point3, Point3),
    tol: f64,
) -> Option<EdgeCurve> {
    const SAMPLES: u32 = 128;
    const MOST_SPANS: u32 = 256;
    let face = faces.first().filter(|_| faces.len() == 1)?;
    let (was, now) = (&data[*face].surface, &data[*face].offset);
    let round = match was {
        FaceSurface::Torus(_) => true,
        FaceSurface::Cylinder(_) | FaceSurface::Cone(_) => false,
        FaceSurface::Plane { .. } | FaceSurface::Sphere(_) | FaceSurface::Nurbs(_) => return None,
    };
    let turn = |from: f64, to: f64| (to - from + PI).rem_euclid(TAU) - PI;
    let run = |from: f64, to: f64| if round { turn(from, to) } else { to - from };
    let start = was.project_point(p0)?;
    let (t0, t1) = seam.domain_with_endpoints(p0, p1);
    let (mut at, mut by) = (start, (0.0, 0.0));
    for k in 1..=SAMPLES {
        let t = (t1 - t0).madd(f64::from(k) / f64::from(SAMPLES), t0);
        let next = was.project_point(seam.evaluate_with_endpoints(t, p0, p1))?;
        by.0 += turn(at.0, next.0);
        by.1 += run(at.1, next.1);
        at = next;
    }
    let (from, to) = (now.project_point(q0)?, now.project_point(q1)?);
    by.0 += turn(at.0, to.0) - turn(start.0, from.0);
    by.1 += run(at.1, to.1) - run(start.1, from.1);

    let mut spans = 16;
    while spans <= MOST_SPANS {
        let points: Vec<Point3> = (0..=spans)
            .map(|k| {
                let share = f64::from(k) / f64::from(spans);
                now.evaluate(by.0.madd(share, from.0), by.1.madd(share, from.1))
            })
            .collect::<Option<_>>()?;
        let curve = interpolate(&points, 3).ok()?;
        let (t0, t1) = curve.domain();
        let lies_on_it = (0..4 * spans).all(|k| {
            let share = (f64::from(k) + 0.5) / f64::from(4 * spans);
            let p = curve.evaluate((t1 - t0).madd(share, t0));
            now.project_point(p)
                .and_then(|(u, v)| now.evaluate(u, v))
                .is_some_and(|on| (on - p).length() <= tol)
        });
        if lies_on_it {
            return Some(EdgeCurve::NurbsCurve(curve));
        }
        spans *= 2;
    }
    None
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use brepkit_math::mat::Mat4;
    use brepkit_math::surfaces::ConicalSurface;
    use brepkit_operations::boolean::{BooleanOp, boolean};
    use brepkit_operations::extrude::extrude;
    use brepkit_operations::primitives::{make_box, make_cylinder, make_sphere};
    use brepkit_operations::transform::transform_solid;

    /// Two 4 x 4 blocks joined by a neck 1 wide, 2 tall.
    fn necked_prism(topo: &mut Topology) -> SolidId {
        let corners = [
            (0.0, 0.0),
            (4.0, 0.0),
            (4.0, 1.5),
            (6.0, 1.5),
            (6.0, 0.0),
            (10.0, 0.0),
            (10.0, 4.0),
            (6.0, 4.0),
            (6.0, 2.5),
            (4.0, 2.5),
            (4.0, 4.0),
            (0.0, 4.0),
        ];
        let ids: Vec<VertexId> = corners
            .iter()
            .map(|&(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), 1e-7)))
            .collect();
        let n = ids.len();
        let edges = (0..n)
            .map(|i| {
                let e = topo.add_edge(Edge::new(ids[i], ids[(i + 1) % n], EdgeCurve::Line));
                OrientedEdge::new(e, true)
            })
            .collect();
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        let face = topo.add_face(Face::new(
            wire,
            vec![],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ));
        extrude(topo, face, Vec3::new(0.0, 0.0, 1.0), 2.0).unwrap()
    }

    /// Offset in by 0.75 the neck's walls pass each other, though no edge
    /// turns round: the image is declined. By 0.2 it is taken.
    #[test]
    fn a_neck_offset_past_its_width_is_declined() {
        let mut topo = Topology::new();
        let solid = necked_prism(&mut topo);
        assert!(
            offset_solid(&mut topo, solid, -0.75, 1e-7)
                .unwrap()
                .is_none()
        );
        assert!(
            offset_solid(&mut topo, solid, -0.2, 1e-7)
                .unwrap()
                .is_some()
        );
    }

    /// A 10 x 10 x 4 plate bored by a radius-2 hole turned a 64th of a turn
    /// about its axis, offset in by 1.505: the hole's image reaches past the
    /// plate's sides by 0.01, less than a 32-chord polygon of it bows, and is
    /// declined. By 1.49 it stays 0.02 clear and is taken.
    #[test]
    fn a_hole_reaching_a_side_by_less_than_a_chord_is_declined() {
        let mut topo = Topology::new();
        let plate = make_box(&mut topo, 10.0, 10.0, 4.0).unwrap();
        let rod = make_cylinder(&mut topo, 2.0, 10.0).unwrap();
        let place =
            Mat4::translation(5.0, 5.0, -3.0) * Mat4::rotation_z(std::f64::consts::PI / 32.0);
        transform_solid(&mut topo, rod, &place).unwrap();
        let bored = boolean(&mut topo, BooleanOp::Cut, plate, rod).unwrap();
        assert!(
            offset_solid(&mut topo, bored, -1.505, 1e-7)
                .unwrap()
                .is_none()
        );
        assert!(
            offset_solid(&mut topo, bored, -1.49, 1e-7)
                .unwrap()
                .is_some()
        );
    }

    /// A cylinder of 3 cut by a plane 0.23 above its base at the lowest, away
    /// from its seam: offset in by 0.1 the cut's rim stays 0.06 above the
    /// base, and by 0.2 it passes the base, though the seam keeps its way.
    #[test]
    fn an_oblique_rim_that_passes_the_base_is_declined() {
        for turn in [-1.0, 1.0] {
            let mut topo = Topology::new();
            let rod = make_cylinder(&mut topo, 3.0, 9.0).unwrap();
            let block = make_box(&mut topo, 60.0, 60.0, 60.0).unwrap();
            let place = Mat4::translation(0.0, 0.0, 1.5)
                * Mat4::rotation_x(0.4 * turn)
                * Mat4::translation(-30.0, -30.0, 0.0);
            transform_solid(&mut topo, block, &place).unwrap();
            let cut = boolean(&mut topo, BooleanOp::Cut, rod, block).unwrap();
            let mut taken = |d: f64| offset_solid(&mut topo, cut, d, 1e-7).unwrap().is_some();
            assert!(taken(-0.1), "turned {turn}");
            assert!(!taken(-0.2), "turned {turn}");
        }
    }

    /// A ball hollowed to a wall 1 thick offset in by 0.6 would put its
    /// cavity's image outside its outer wall's: a solid with a cavity is
    /// declined inward. Outward by 0.6 it is taken, cavity and all.
    #[test]
    fn a_solid_with_a_cavity_is_offset_outward_alone() {
        let mut topo = Topology::new();
        let ball = make_sphere(&mut topo, 5.0, 32).unwrap();
        let hollow = thick_solid(&mut topo, ball, -1.0, &[], 1e-7)
            .unwrap()
            .unwrap();
        assert_eq!(topo.solid(hollow).unwrap().inner_shells().len(), 1);
        assert!(
            offset_solid(&mut topo, hollow, -0.6, 1e-7)
                .unwrap()
                .is_none()
        );
        let grown = offset_solid(&mut topo, hollow, 0.6, 1e-7).unwrap().unwrap();
        assert_eq!(topo.solid(grown).unwrap().inner_shells().len(), 1);
    }

    /// A cone of `slope` about +z from the origin, bounded by `rim` alone.
    fn cone_by_its_rim(topo: &mut Topology, slope: f64, rim: EdgeCurve, at: Point3) -> FaceId {
        let up = Vec3::new(0.0, 0.0, 1.0);
        let cone = ConicalSurface::new(Point3::new(0.0, 0.0, 0.0), up, slope).unwrap();
        let v = topo.add_vertex(Vertex::new(at, 1e-7));
        let e = topo.add_edge(Edge::new(v, v, rim));
        let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(e, true)], true).unwrap());
        topo.add_face(Face::new(wire, vec![], FaceSurface::Cone(cone)))
    }

    /// A pointed cone of radius 2 and height 4 held by its base rim alone, its
    /// tip on no edge. A ball of radius 1.236 fits in it, so a cavity of that
    /// shape stays when its walls move in by 0.1.
    #[test]
    fn a_pointed_cavity_with_no_seam_does_not_close_up() {
        let mut topo = Topology::new();
        let up = Vec3::new(0.0, 0.0, 1.0);
        let rim = Circle3D::new(Point3::new(0.0, 0.0, 4.0), up, 2.0).unwrap();
        let wall = cone_by_its_rim(
            &mut topo,
            2.0_f64.atan(),
            EdgeCurve::Circle(rim.clone()),
            rim.evaluate(0.0),
        );
        let base = topo.add_face(Face::new(
            topo.face(wall).unwrap().outer_wire(),
            vec![],
            FaceSurface::Plane { normal: up, d: 4.0 },
        ));
        assert!(!closes_up(&topo, &[wall, base], 0.1, 1e-7).unwrap());
    }

    /// A cone cut by a plane that all but runs along its side: the cut is
    /// 87 km long and passes 4.9 from the axis, so one step in 128 along it
    /// turns more than half round the axis. A steeper cut of the same cone is
    /// read.
    #[test]
    fn a_rim_that_turns_half_round_its_wall_in_a_step_is_declined() {
        let slope = 0.8_f64;
        for (tilt, read) in [(0.79992_f64, false), (0.4, true)] {
            let ends = [1.0, -1.0].map(|side: f64| {
                let x = side * 10.0 / (slope.tan() + side * tilt.tan());
                Point3::new(x, 0.0, 10.0 - x * tilt.tan())
            });
            let centre = Point3::new(
                f64::midpoint(ends[0].x(), ends[1].x()),
                0.0,
                f64::midpoint(ends[0].z(), ends[1].z()),
            );
            let long = ends[0] - centre;
            let across = ((centre.z() / slope.tan()).powi(2) - centre.x().powi(2)).sqrt();
            let rim = Ellipse3D::with_axes(
                centre,
                Vec3::new(tilt.sin(), 0.0, tilt.cos()),
                long.length(),
                across,
                long.normalize().unwrap(),
                Vec3::new(0.0, 1.0, 0.0),
            )
            .unwrap();
            let start = rim.evaluate(PI / 128.0);
            let mut topo = Topology::new();
            let wall = cone_by_its_rim(&mut topo, slope, EdgeCurve::Ellipse(rim), start);
            let rolled = rolled_out(&topo, topo.face(wall).unwrap());
            assert_eq!(rolled.is_some(), read, "cut at {tilt}");
        }
    }

    /// A ball of 3 inside a hollow of 4 in a block, the hollow's wall a
    /// cavity and the ball a second piece of the outer shell: offset out by
    /// 0.6 the ball would pass the hollow's wall, and is declined.
    #[test]
    fn a_lump_inside_a_cavity_is_declined() {
        let mut topo = Topology::new();
        let block = make_box(&mut topo, 12.0, 12.0, 12.0).unwrap();
        let place = Mat4::translation(6.0, 6.0, 6.0);
        let [void, lump] = [4.0, 3.0].map(|r| {
            let ball = make_sphere(&mut topo, r, 32).unwrap();
            transform_solid(&mut topo, ball, &place).unwrap();
            ball
        });
        let hollow = boolean(&mut topo, BooleanOp::Cut, block, void).unwrap();
        let cavity = topo.solid(hollow).unwrap().inner_shells().to_vec();
        assert_eq!(cavity.len(), 1);
        let shell = |topo: &Topology, solid: SolidId| {
            let shell = topo.solid(solid).unwrap().outer_shell();
            topo.shell(shell).unwrap().faces().to_vec()
        };
        let mut faces = shell(&topo, hollow);
        faces.extend(shell(&topo, lump));
        let outer = topo.add_shell(Shell::new(faces).unwrap());
        let nested = topo.add_solid(Solid::new(outer, cavity));
        assert!(
            offset_solid(&mut topo, nested, 0.6, 1e-7)
                .unwrap()
                .is_none()
        );
    }
}
