//! What an offset does to the walls of a solid: the cavities that it closes
//! up, and the walls that it moves past each other.

use std::collections::BTreeSet;
use std::f64::consts::{FRAC_PI_2, TAU};

use brepkit_check::distance::point_to_face;
use brepkit_geometry::extrema::{
    point_to_cone, point_to_cylinder, point_to_sphere, point_to_torus,
};
use brepkit_math::bvh::Bvh;
use brepkit_math::madd::Madd;
use brepkit_math::tolerance::Tolerance;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeCurve;
use brepkit_topology::explorer::{face_edges, solid_faces};
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::solid::{Solid, SolidId};

use crate::OperationsError;
use crate::boolean::assembly::edge_connected_faces;
use crate::measure::face_set_outer_bounds;
use crate::tessellate::tessellate;

/// The points `x` with `n · x <= m`, as `(n, m)`.
type HalfSpace = (Vec3, f64);

/// Directions along which a cavity's reach is read.
const MOST_DIRECTIONS: usize = 64;

/// `solid` without the cavities that are proved to close up when each wall
/// moves `distance` into them, sharp edges staying sharp: `solid` itself where
/// there is none, or where its outer shell may put a lump in one.
pub fn fill_closing_cavities(
    topo: &mut Topology,
    solid: SolidId,
    distance: f64,
) -> Result<SolidId, OperationsError> {
    let data = topo.solid(solid)?;
    let (outer, cavities) = (data.outer_shell(), data.inner_shells().to_vec());
    if cavities.is_empty()
        || distance <= 0.0
        || edge_connected_faces(topo, topo.shell(outer)?.faces()).len() > 1
    {
        return Ok(solid);
    }
    let mut left = Vec::new();
    for &cavity in &cavities {
        if !closes_up(topo, topo.shell(cavity)?.faces(), distance)? {
            left.push(cavity);
        }
    }
    if left.len() == cavities.len() {
        return Ok(solid);
    }
    Ok(topo.add_solid(Solid::new(outer, left)))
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

/// How far past its rims a face may be read to run, an ellipse round a curved
/// one being read as 32 chords, or `None` where its reading has no such bound:
/// a NURBS face, or a curved one with a spline edge.
fn trim_slack(topo: &Topology, face: FaceId) -> Result<Option<f64>, OperationsError> {
    let mut chords = false;
    match topo.face(face)?.surface() {
        FaceSurface::Plane { .. } => return Ok(Some(0.0)),
        FaceSurface::Nurbs(_) => return Ok(None),
        FaceSurface::Cylinder(_)
        | FaceSurface::Cone(_)
        | FaceSurface::Sphere(_)
        | FaceSurface::Torus(_) => {}
    }
    for edge in face_edges(topo, face)? {
        match topo.edge(edge)?.curve() {
            EdgeCurve::NurbsCurve(_) => return Ok(None),
            EdgeCurve::Ellipse(_) => chords = true,
            EdgeCurve::Line | EdgeCurve::Circle(_) => {}
        }
    }
    if !chords {
        return Ok(Some(0.0));
    }
    let bounds = face_set_outer_bounds(topo, &[face])?;
    Ok(Some(0.005 * (bounds.max - bounds.min).length()))
}

/// Whether a wall of `offset` is found nearer to a wall of `solid` than
/// `distance`, where no point of an offset is: the walls that moved toward each
/// other passed.
///
/// A moved wall is not held against the neighbours of the wall it moved from:
/// it meets their images at just `distance` from them, all along an edge.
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
        walls.push((id, topo.face(id)?.surface(), trim_slack(topo, id)?, edges));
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
            let along = |p| (to_surface(walls[**k].1, p) - distance).abs() < 4.0 * sag;
            open.iter()
                .all(|&t| t.into_iter().chain([middle_of(t)]).all(along))
        };
        let own: Vec<usize> = around.iter().filter(from).copied().collect();
        let near: Vec<_> = around
            .iter()
            .filter(|&k| {
                !own.contains(k) && own.iter().all(|&o| walls[o].3.is_disjoint(&walls[*k].3))
            })
            .filter_map(|&k| Some((walls[k].0, walls[k].1, distance - 4.0 * sag - walls[k].2?)))
            .collect();
        while let Some([a, b, c]) = open.pop() {
            if near.is_empty() {
                break;
            }
            let middle = middle_of([a, b, c]);
            let wide = [a, b, c].map(|p| (p - middle).length());
            let wide = wide.into_iter().fold(0.0, f64::max);
            let mut unsure = false;
            for &(wall, surface, least) in &near {
                let mut gap = to_surface(surface, middle);
                if gap < least {
                    gap = point_to_face(topo, middle, wall)?.map_or(distance, |(gap, _)| gap);
                    if gap < least {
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

/// The distance from `p` to a surface that runs on without end.
fn to_surface(surface: &FaceSurface, p: Point3) -> f64 {
    match surface {
        FaceSurface::Plane { normal, d } => (normal.dot(p - Point3::new(0.0, 0.0, 0.0)) - d).abs(),
        FaceSurface::Cylinder(c) => point_to_cylinder(p, c).distance,
        FaceSurface::Cone(c) => point_to_cone(p, c).distance,
        FaceSurface::Sphere(s) => point_to_sphere(p, s).distance,
        FaceSurface::Torus(t) => point_to_torus(p, t).distance,
        FaceSurface::Nurbs(_) => 0.0,
    }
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
