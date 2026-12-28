//! What an offset does to the walls of a solid: the cavities that it closes
//! up, and the walls that it moves past each other.

use std::collections::BTreeSet;
use std::f64::consts::{FRAC_PI_2, TAU};

use brepkit_check::distance::point_to_face;
use brepkit_geometry::extrema::{
    point_to_cone, point_to_curve, point_to_cylinder, point_to_sphere, point_to_torus,
};
use brepkit_math::bvh::Bvh;
use brepkit_math::madd::Madd;
use brepkit_math::tolerance::Tolerance;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeCurve;
use brepkit_topology::explorer::{face_edges, solid_faces};
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::shell::ShellId;
use brepkit_topology::solid::SolidId;

use crate::OperationsError;
use crate::boolean::assembly::edge_connected_faces;
use crate::measure::face_set_outer_bounds;
use crate::tessellate::tessellate;

/// The points `x` with `n · x <= m`, as `(n, m)`.
type HalfSpace = (Vec3, f64);

/// Directions along which a cavity's reach is read.
const MOST_DIRECTIONS: usize = 64;

/// The cavities of `solid` that are not proved to close up when each wall
/// moves `distance` into them, sharp edges staying sharp: all of them where its
/// outer shell may put a lump in one.
pub fn cavities_left(
    topo: &Topology,
    solid: SolidId,
    distance: f64,
) -> Result<Vec<ShellId>, OperationsError> {
    let data = topo.solid(solid)?;
    let outer = topo.shell(data.outer_shell())?.faces();
    let cavities = data.inner_shells();
    if cavities.is_empty() || distance <= 0.0 || edge_connected_faces(topo, outer).len() > 1 {
        return Ok(cavities.to_vec());
    }
    let mut left = Vec::new();
    for &cavity in cavities {
        if !closes_up(topo, topo.shell(cavity)?.faces(), distance)? {
            left.push(cavity);
        }
    }
    Ok(left)
}

/// Whether it is proved that the cavity bounded by `faces` has no point left
/// once they move `distance` into it.
///
/// A point that is left has a ball of that radius about it inside the cavity,
/// and so inside the half-space of each direction that holds the cavity.
fn closes_up(topo: &Topology, faces: &[FaceId], distance: f64) -> Result<bool, OperationsError> {
    let Some(hull) = Hull::of(topo, faces)? else {
        return Ok(false);
    };
    let clear = distance + Tolerance::new().linear;
    let mut held: Vec<HalfSpace> = Vec::new();
    for n in hull.across.iter().flat_map(|&n| [n, -n]) {
        if held.len() < MOST_DIRECTIONS && held.iter().all(|(k, _)| (*k - n).length() > 1e-9) {
            held.push((n, hull.reach(n) - clear));
        }
    }
    Ok(no_common_point(&held, hull.size))
}

/// Balls of one radius about the points of an arc of an ellipse: its centre,
/// its two half axes and the radius, each nought where the part has none, and
/// the angles that the arc runs between.
type Part = (Vec3, [Vec3; 2], f64, (f64, f64));

/// What bounds a cavity from outside, measured from the middle of its box.
struct Hull {
    /// No point of the cavity is farther than this from that middle.
    size: f64,
    /// Directions that the walls face.
    across: Vec<Vec3>,
    parts: Vec<Part>,
}

impl Hull {
    /// `None` where a wall is NURBS.
    fn of(topo: &Topology, faces: &[FaceId]) -> Result<Option<Self>, OperationsError> {
        let bounds = face_set_outer_bounds(topo, faces)?;
        let origin = bounds.center();
        let (none, whole) = ([Vec3::new(0.0, 0.0, 0.0); 2], (0.0, TAU));
        let (mut across, mut parts) = (Vec::new(), Vec::new());
        for &id in faces {
            let face = topo.face(id)?;
            let edges = face_edges(topo, id)?;
            let mut uses = topo.wire(face.outer_wire())?.edges().len();
            for &hole in face.inner_wires() {
                uses += topo.wire(hole)?.edges().len();
            }
            // A plane, a cylinder or a cone reaches farthest on its boundary,
            // or at the tip of a cone, which a seam puts on the boundary.
            match face.surface() {
                FaceSurface::Plane { normal, .. } => across.push(*normal),
                FaceSurface::Cylinder(c) => across.extend([c.x_axis(), c.y_axis()]),
                FaceSurface::Cone(c) => {
                    across.extend((0..4).map(|k| c.normal(f64::from(k) * FRAC_PI_2, 1.0)));
                    if uses == edges.len() {
                        parts.push((c.apex() - origin, none, 0.0, whole));
                    }
                }
                FaceSurface::Sphere(s) => {
                    across.extend([s.x_axis(), s.y_axis(), s.z_axis()]);
                    parts.push((s.center() - origin, none, s.radius(), whole));
                }
                FaceSurface::Torus(t) => {
                    across.extend([t.x_axis(), t.y_axis(), t.z_axis()]);
                    let ring = [t.x_axis(), t.y_axis()].map(|a| a * t.major_radius());
                    parts.push((t.center() - origin, ring, t.minor_radius(), whole));
                }
                FaceSurface::Nurbs(_) => return Ok(None),
            }
            for edge in edges {
                let edge = topo.edge(edge)?;
                let ends = [
                    topo.vertex(edge.start())?.point(),
                    topo.vertex(edge.end())?.point(),
                ];
                parts.extend(ends.map(|p| (p - origin, none, 0.0, whole)));
                let span = edge.curve().domain_with_endpoints(ends[0], ends[1]);
                match edge.curve() {
                    EdgeCurve::Line => {}
                    EdgeCurve::Circle(c) => {
                        let ring = [c.u_axis(), c.v_axis()].map(|a| a * c.radius());
                        parts.push((c.center() - origin, ring, 0.0, span));
                    }
                    EdgeCurve::Ellipse(e) => {
                        let ring = [e.u_axis() * e.semi_major(), e.v_axis() * e.semi_minor()];
                        parts.push((e.center() - origin, ring, 0.0, span));
                    }
                    EdgeCurve::NurbsCurve(c) => {
                        let points = c.control_points().iter();
                        parts.extend(points.map(|&p| (p - origin, none, 0.0, whole)));
                    }
                }
            }
        }
        Ok(Some(Self {
            size: (bounds.max - bounds.min).length(),
            across,
            parts,
        }))
    }

    /// How far the cavity reaches along `n`, at most.
    fn reach(&self, n: Vec3) -> f64 {
        let ends = self.parts.iter().map(|(center, [a, b], radius, span)| {
            let (a, b) = (n.dot(*a), n.dot(*b));
            // The ends of an arc are parts of their own.
            if (b.atan2(a) - span.0).rem_euclid(TAU) > span.1 - span.0 + 1e-9 {
                return f64::NEG_INFINITY;
            }
            n.dot(*center) + radius + a.hypot(b)
        });
        ends.fold(f64::NEG_INFINITY, f64::max)
    }
}

/// Whether four of `held` have no point in common within `size` of the origin:
/// weights of nought or more take their normals to nought and their bounds
/// below it. Half-spaces with no common point have four such.
fn no_common_point(held: &[HalfSpace], size: f64) -> bool {
    let four = |i: usize, j: usize, k: usize, l: usize, [jk, jl, kl]: [Vec3; 3]| {
        let (ni, nj) = (held[i].0, held[j].0);
        let weights = [nj.dot(kl), -ni.dot(kl), ni.dot(jl), -ni.dot(jk)];
        let sign = 1.0_f64.copysign(weights.iter().sum());
        if weights.iter().any(|w| w * sign < -1e-12) {
            return false;
        }
        let (mut normal, mut bound, mut total) = (Vec3::new(0.0, 0.0, 0.0), 0.0, 0.0);
        for (w, at) in weights.iter().zip([i, j, k, l]) {
            let w = (w * sign).max(0.0);
            normal += held[at].0 * w;
            bound += held[at].1 * w;
            total += w;
        }
        total > 1e-6 && normal.length() * size + bound < 0.0
    };
    (3..held.len()).any(|l| {
        (2..l).any(|k| {
            let kl = held[k].0.cross(held[l].0);
            (1..k).any(|j| {
                let nj = held[j].0;
                let crossed = [nj.cross(held[k].0), nj.cross(held[l].0), kl];
                (0..j).any(|i| four(i, j, k, l, crossed))
            })
        })
    })
}

/// Whether the distance to a face is read off its own rims. A NURBS face is not
/// measured, and past the spline edge of a curved one its reading has no bound.
fn is_measured(topo: &Topology, face: FaceId) -> Result<bool, OperationsError> {
    match topo.face(face)?.surface() {
        FaceSurface::Plane { .. } => return Ok(true),
        FaceSurface::Nurbs(_) => return Ok(false),
        FaceSurface::Cylinder(_)
        | FaceSurface::Cone(_)
        | FaceSurface::Sphere(_)
        | FaceSurface::Torus(_) => {}
    }
    for edge in face_edges(topo, face)? {
        if let EdgeCurve::NurbsCurve(_) = topo.edge(edge)?.curve() {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The most that `p` can be away from a face, without end where the face has no
/// edge to measure to.
///
/// An ellipse round a curved face is read as 32 chords, which leave it by up to
/// 0.0067 of its longer half axis. A point that close to it may lie past it.
fn at_most_from(topo: &Topology, p: Point3, face: FaceId) -> Result<f64, OperationsError> {
    let Some((gap, foot)) = point_to_face(topo, p, face)? else {
        return Ok(f64::INFINITY);
    };
    let mut past = 0.0_f64;
    for edge in face_edges(topo, face)? {
        if let EdgeCurve::Ellipse(e) = topo.edge(edge)?.curve() {
            let chord = 0.01 * e.semi_major();
            if point_to_curve(foot, e, 0.0, TAU).distance < chord {
                past = past.max(chord);
            }
        }
    }
    Ok(gap + past)
}

/// Whether a wall of `offset` is found nearer to a wall of `solid` than
/// `distance`, where no point of an offset is: the walls that moved toward each
/// other passed.
///
/// A moved wall is not held against the neighbours of the wall it moved from:
/// it meets their images at just `distance` from them, all along an edge. Walls
/// that pass by less than a fiftieth of `distance` are not told from walls that
/// touch, nor are those that pass between the points read, half of `distance`
/// apart or a 64th of the wall where that is more.
pub fn walls_passed(
    topo: &Topology,
    solid: SolidId,
    offset: SolidId,
    distance: f64,
) -> Result<bool, OperationsError> {
    let distance = distance.abs();
    let (mut walls, mut boxes) = (Vec::new(), Vec::new());
    for (k, id) in solid_faces(topo, solid)?.into_iter().enumerate() {
        let edges: BTreeSet<usize> = face_edges(topo, id)?.iter().map(|e| e.index()).collect();
        walls.push((id, topo.face(id)?.surface(), is_measured(topo, id)?, edges));
        boxes.push((k, face_set_outer_bounds(topo, &[id])?));
    }
    let tree = Bvh::build(&boxes);
    for moved in solid_faces(topo, offset)? {
        let bounds = face_set_outer_bounds(topo, &[moved])?;
        let extent = (bounds.max - bounds.min).length();
        let sag = (distance / 200.0).max(1e-4 * extent);
        let step = (0.5 * distance).max(extent / 64.0);
        let Ok(mesh) = tessellate(topo, moved, sag) else {
            continue;
        };
        let surface = topo.face(moved)?.surface();
        // A point of the mesh, put onto the wall where that is beside it, and
        // how far its distances may be off: a wall that runs past the tip of
        // its cone is not beside it there.
        let measured = is_measured(topo, moved)?;
        let seen = |p| {
            let on = onto(surface, p);
            if measured && (on - p).length() < 2.0 * sag {
                (on, distance / 50.0, true)
            } else {
                (p, 4.0 * sag, false)
            }
        };
        let middle_of = |[a, b, c]: [Point3; 3]| a + ((b - a) + (c - a)) * (1.0 / 3.0);
        // The mesh of a wall with an aslant seam can leave its surface, and that
        // of a cone with no seam to its tip its face. It tells nothing there.
        let held = bounds.expanded(2.0 * sag);
        let mut open: Vec<[Point3; 3]> = mesh
            .indices
            .chunks_exact(3)
            .map(|t| [t[0], t[1], t[2]].map(|i| mesh.positions[i as usize]))
            .filter(|&t| {
                let middle = middle_of(t);
                held.contains_point(middle) && to_surface(surface, middle) < 2.0 * sag
            })
            .collect();
        let around = tree.query_overlap(&bounds.expanded(4.0_f64.madd(sag, distance)));
        let from = |k: &&usize| {
            let along = |p| {
                let (p, slack, _) = seen(p);
                (to_surface(walls[**k].1, p) - distance).abs() < slack
            };
            open.iter()
                .all(|&t| t.into_iter().chain([middle_of(t)]).all(along))
        };
        let own: Vec<usize> = around.iter().filter(from).copied().collect();
        let near: Vec<_> = around
            .iter()
            .filter(|&k| {
                !own.contains(k) && own.iter().all(|&o| walls[o].3.is_disjoint(&walls[*k].3))
            })
            .filter(|&&k| walls[k].2)
            .map(|&k| (walls[k].0, walls[k].1))
            .collect();
        while let Some([a, b, c]) = open.pop() {
            if near.is_empty() {
                break;
            }
            let middle = middle_of([a, b, c]);
            let wide = [a, b, c].map(|p| (p - middle).length());
            let wide = wide.into_iter().fold(0.0, f64::max);
            let (point, slack, on) = seen(middle);
            let (least, mut unsure) = (distance - slack, false);
            for &(wall, surface) in &near {
                let mut gap = to_surface(surface, point);
                if gap < least {
                    gap = at_most_from(topo, point, wall)?;
                }
                if gap < least {
                    // Between two of its points on a rim the mesh may leave the
                    // wall.
                    let past = if on {
                        at_most_from(topo, point, moved)?
                    } else {
                        0.0
                    };
                    if gap + past < least {
                        return Ok(true);
                    }
                }
                unsure |= gap < least + wide;
            }
            let long = |s: &[Point3; 3]| (s[1] - s[0]).length();
            let [a, b, c] = [[a, b, c], [b, c, a], [c, a, b]]
                .into_iter()
                .fold([a, b, c], |x, y| if long(&y) > long(&x) { y } else { x });
            if unsure && (b - a).length() > step {
                let split = a + (b - a) * 0.5;
                open.extend([[a, split, c], [split, b, c]]);
            }
        }
    }
    Ok(false)
}

/// The point nearest to `p` of a surface that runs on without end, `p` itself
/// for a NURBS one.
fn onto(surface: &FaceSurface, p: Point3) -> Point3 {
    match surface {
        FaceSurface::Plane { normal, d } => {
            p - *normal * (normal.dot(p - Point3::new(0.0, 0.0, 0.0)) - d)
        }
        FaceSurface::Cylinder(c) => point_to_cylinder(p, c).point,
        FaceSurface::Cone(c) => point_to_cone(p, c).point,
        FaceSurface::Sphere(s) => point_to_sphere(p, s).point,
        FaceSurface::Torus(t) => point_to_torus(p, t).point,
        FaceSurface::Nurbs(_) => p,
    }
}

fn to_surface(surface: &FaceSurface, p: Point3) -> f64 {
    (p - onto(surface, p)).length()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use brepkit_math::curves::Circle3D;
    use brepkit_math::surfaces::ConicalSurface;
    use brepkit_topology::edge::Edge;
    use brepkit_topology::face::Face;
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    /// A pointed cone of radius 2 and height 4 held by its base rim alone, its
    /// tip on no edge. A ball of radius 1.236 fits in it, so a cavity of that
    /// shape stays when its walls move in by less, and closes up by more.
    #[test]
    fn a_pointed_cavity_with_no_seam_closes_up_past_its_ball() {
        let mut topo = Topology::new();
        let up = Vec3::new(0.0, 0.0, 1.0);
        let rim = Circle3D::new(Point3::new(0.0, 0.0, 4.0), up, 2.0).unwrap();
        let v = topo.add_vertex(Vertex::new(rim.evaluate(0.0), 1e-7));
        let e = topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(rim)));
        let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(e, true)], true).unwrap());
        let cone = ConicalSurface::new(Point3::new(0.0, 0.0, 0.0), up, 2.0_f64.atan()).unwrap();
        let faces = [
            FaceSurface::Cone(cone),
            FaceSurface::Plane { normal: up, d: 4.0 },
        ]
        .map(|surface| topo.add_face(Face::new(wire, vec![], surface)));
        for (distance, closed) in [(0.1, false), (1.23, false), (1.24, true)] {
            assert_eq!(closes_up(&topo, &faces, distance).unwrap(), closed);
        }
    }
}
