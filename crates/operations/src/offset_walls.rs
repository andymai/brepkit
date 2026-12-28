//! What an offset does to the walls of a solid: the cavities that it closes
//! up, and the walls that it moves past each other.

use std::collections::BTreeSet;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

use brepkit_check::classify::face_contains_each;
use brepkit_check::distance::point_to_face;
use brepkit_geometry::extrema::{
    point_to_cone, point_to_curve, point_to_cylinder, point_to_sphere, point_to_torus,
};
use brepkit_math::aabb::Aabb3;
use brepkit_math::bvh::Bvh;
use brepkit_math::nurbs::knot_ops::curve_knot_refine;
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
            held.push((n, hull.reach(topo, n)? - clear));
        }
    }
    Ok(no_common_point(&held, hull.size))
}

/// An arc of an ellipse: its centre, its two half axes, and the angles that it
/// runs between. A point has no axes.
type Arc = (Vec3, [Vec3; 2], (f64, f64));

/// What bounds some walls from outside, measured from the middle of their box.
struct Hull {
    origin: Point3,
    /// No point of the walls is farther than this from that middle.
    size: f64,
    /// Directions that the walls face.
    across: Vec<Vec3>,
    arcs: Vec<Arc>,
    /// The balls and rings that walls run on: the wall, the centre, the half
    /// axes of the circle that the middle of the ring's tube runs on, and the
    /// radius.
    rounds: Vec<(FaceId, Vec3, [Vec3; 2], f64)>,
}

impl Hull {
    /// `None` where a wall is NURBS.
    fn of(topo: &Topology, faces: &[FaceId]) -> Result<Option<Self>, OperationsError> {
        let bounds = face_set_outer_bounds(topo, faces)?;
        let (origin, size) = (bounds.center(), (bounds.max - bounds.min).length());
        let (none, whole) = ([Vec3::new(0.0, 0.0, 0.0); 2], (0.0, TAU));
        let mut flats = Vec::new();
        for &id in faces {
            if let FaceSurface::Plane { normal, .. } = topo.face(id)?.surface() {
                flats.push(*normal);
            }
        }
        // The angles at which a round wall faces the way that a flat one does.
        let toward = |x: Vec3, y: Vec3| -> Vec<f64> {
            let turns = flats.iter().map(|n| n.dot(y).atan2(n.dot(x)));
            turns.flat_map(|u| [u, u + PI]).collect()
        };
        let quarters = [0.0, FRAC_PI_2, PI, 3.0 * FRAC_PI_2];
        let (mut across, mut oblique) = (flats.clone(), Vec::new());
        let (mut arcs, mut rounds) = (Vec::new(), Vec::new());
        for &id in faces {
            let face = topo.face(id)?;
            let edges = face_edges(topo, id)?;
            let mut uses = topo.wire(face.outer_wire())?.edges().len();
            for &hole in face.inner_wires() {
                uses += topo.wire(hole)?.edges().len();
            }
            // A plane, a cylinder or a cone reaches farthest on its boundary,
            // or at the tip of a cone that holds it: a seam puts that on the
            // boundary.
            match face.surface() {
                FaceSurface::Plane { .. } => {}
                FaceSurface::Cylinder(c) => {
                    across.extend(quarters.map(|u| c.normal(u, 0.0)));
                    let turns = toward(c.x_axis(), c.y_axis());
                    oblique.extend(turns.into_iter().map(|u| c.normal(u, 0.0)));
                }
                FaceSurface::Cone(c) => {
                    across.extend(quarters.map(|u| c.normal(u, 1.0)));
                    let turns = toward(c.x_axis(), c.y_axis());
                    oblique.extend(turns.into_iter().map(|u| c.normal(u, 1.0)));
                    let below = quarters.map(|u| c.evaluate(u, 1e-6 * size));
                    if uses == edges.len() && face_contains_each(topo, id, &below)?.contains(&true)
                    {
                        arcs.push((c.apex() - origin, none, whole));
                    }
                }
                FaceSurface::Sphere(s) => {
                    across.extend([s.x_axis(), s.y_axis(), s.z_axis()]);
                    rounds.push((id, s.center() - origin, none, s.radius()));
                }
                FaceSurface::Torus(t) => {
                    across.extend([t.x_axis(), t.y_axis(), t.z_axis()]);
                    let ring = [t.x_axis(), t.y_axis()].map(|a| a * t.major_radius());
                    rounds.push((id, t.center() - origin, ring, t.minor_radius()));
                }
                FaceSurface::Nurbs(_) => return Ok(None),
            }
            for edge in edges {
                let edge = topo.edge(edge)?;
                let ends = [
                    topo.vertex(edge.start())?.point(),
                    topo.vertex(edge.end())?.point(),
                ];
                arcs.extend(ends.map(|p| (p - origin, none, whole)));
                let span = edge.curve().domain_with_endpoints(ends[0], ends[1]);
                match edge.curve() {
                    EdgeCurve::Line => {}
                    EdgeCurve::Circle(c) => {
                        let ring = [c.u_axis(), c.v_axis()].map(|a| a * c.radius());
                        arcs.push((c.center() - origin, ring, span));
                    }
                    EdgeCurve::Ellipse(e) => {
                        let ring = [e.u_axis() * e.semi_major(), e.v_axis() * e.semi_minor()];
                        arcs.push((e.center() - origin, ring, span));
                    }
                    EdgeCurve::NurbsCurve(c) => {
                        // Control points near the curve hold it closely.
                        let (from, to) = c.domain();
                        let step = (to - from) / 32.0;
                        let knots: Vec<f64> = (1..32).map(|k| from + step * f64::from(k)).collect();
                        let fine = curve_knot_refine(c, &knots)?;
                        let points = fine.control_points().iter();
                        arcs.extend(points.map(|&p| (p - origin, none, whole)));
                    }
                }
            }
        }
        across.extend(oblique);
        Ok(Some(Self {
            origin,
            size,
            across,
            arcs,
            rounds,
        }))
    }

    /// How far the walls reach along `n`, at most.
    fn reach(&self, topo: &Topology, n: Vec3) -> Result<f64, OperationsError> {
        let mut most = f64::NEG_INFINITY;
        for (center, [a, b], span) in &self.arcs {
            let (x, y) = (n.dot(*a), n.dot(*b));
            // The ends of an arc are arcs of their own.
            if (y.atan2(x) - span.0).rem_euclid(TAU) <= span.1 - span.0 + 1e-9 {
                most = most.max(n.dot(*center) + x.hypot(y));
            }
        }
        // A ball or a ring reaches farthest where it faces along `n`. A wall
        // that does not hold that point reaches farthest on its boundary. That is
        // read as 32 chords to a turn, so a point close to it counts as held.
        for (wall, center, [a, b], radius) in &self.rounds {
            let (x, y) = (n.dot(*a), n.dot(*b));
            let turn = x.hypot(y);
            let ring = if turn > 0.0 {
                (*a * x + *b * y) * (1.0 / turn)
            } else {
                *a
            };
            let far = *center + ring + n * *radius;
            let close = 0.1 * radius + 0.01 * a.length();
            if n.dot(far) > most
                && point_to_face(topo, self.origin + far, *wall)?.is_none_or(|(off, _)| off < close)
            {
                most = n.dot(far);
            }
        }
        Ok(most)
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

/// A wall of a solid, or one that an offset moved.
struct Wall<'a> {
    id: FaceId,
    surface: &'a FaceSurface,
    edges: BTreeSet<usize>,
    bounds: Aabb3,
    hull: Option<Hull>,
    /// The side of an opening that no moved wall may be on.
    barred: Option<Vec3>,
}

impl<'a> Wall<'a> {
    fn of(topo: &'a Topology, id: FaceId) -> Result<Self, OperationsError> {
        Ok(Self {
            id,
            surface: topo.face(id)?.surface(),
            edges: face_edges(topo, id)?.iter().map(|e| e.index()).collect(),
            bounds: face_set_outer_bounds(topo, &[id])?,
            hull: Hull::of(topo, &[id])?,
            barred: None,
        })
    }

    /// Whether the surface of one of two walls is `distance` from that of the
    /// other all along, read below the corners and the middle of its box.
    fn runs_beside(&self, other: &Self, distance: f64, slack: f64) -> bool {
        let along = |a: &Self, b: &Self| {
            let ends = [a.bounds.min, a.bounds.max];
            let corner = |k: usize| {
                let [x, y, z] = [k & 1, k >> 1 & 1, k >> 2].map(|i| ends[i]);
                Point3::new(x.x(), y.y(), z.z())
            };
            let mut below = (0..8).map(corner).chain([a.bounds.center()]);
            below.all(|p| (to_surface(b.surface, onto(a.surface, p)) - distance).abs() < slack)
        };
        along(self, other) || along(other, self)
    }

    /// Whether the two walls are shown to be `gap` apart by a direction that one
    /// of them faces, or by the line between them.
    fn is_clear_of(
        &self,
        topo: &Topology,
        other: &Self,
        gap: f64,
    ) -> Result<bool, OperationsError> {
        let (Some(a), Some(b)) = (&self.hull, &other.hull) else {
            return Ok(false);
        };
        let between = a.origin - b.origin;
        let faced = a.across.iter().chain(&b.across).copied();
        for n in faced.chain(between.normalize()).flat_map(|n| [n, -n]) {
            if a.reach(topo, -n)? + b.reach(topo, n)? <= n.dot(between) - gap {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

/// Whether a wall of `result` is found nearer to a wall of `solid` than
/// `distance`, where no point of an offset is: the walls that moved toward each
/// other passed. `openings` are the faces that a shell leaves out, `None` for an
/// offset, whose walls all move.
///
/// A moved wall is not held against the neighbours of the wall it moved from:
/// it meets their images at just `distance` from them, all along an edge. Walls
/// that pass by less than a fiftieth of `distance` are not told from walls that
/// touch, nor are those that pass between the points read, half of `distance`
/// apart or a 64th of the wall where that is more.
pub fn walls_passed(
    topo: &Topology,
    solid: SolidId,
    result: SolidId,
    distance: f64,
    openings: Option<&[FaceId]>,
) -> Result<bool, OperationsError> {
    let walls = walls_of(topo, solid, distance, openings)?;
    let open: Vec<_> = walls.iter().filter(|w| w.barred.is_some()).collect();
    for (moved, near) in walls_in_question(topo, &walls, result, distance.abs(), openings)? {
        if turns_inside_out(topo, &moved, distance.abs())?
            || comes_too_near(topo, &moved, near, &open, distance)?
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The walls of `solid` that a moved wall is held against.
fn walls_of<'a>(
    topo: &'a Topology,
    solid: SolidId,
    distance: f64,
    openings: Option<&[FaceId]>,
) -> Result<Vec<Wall<'a>>, OperationsError> {
    // A shell is that of the outer walls alone.
    let outer = topo.shell(topo.solid(solid)?.outer_shell())?;
    let ids = match openings {
        Some(_) => outer.faces().to_vec(),
        None => solid_faces(topo, solid)?,
    };
    let mut walls = Vec::with_capacity(ids.len());
    for &id in &ids {
        let mut wall = Wall::of(topo, id)?;
        if openings.is_some_and(|open| open.contains(&id))
            && let FaceSurface::Plane { normal, .. } = wall.surface
        {
            let along = topo.face(id)?.is_reversed() == (distance > 0.0);
            wall.barred = Some(if along { *normal } else { -*normal });
        }
        walls.push(wall);
    }
    Ok(walls)
}

/// The walls of `result` that moved, each with those of `walls` that no
/// direction shows to be clear of it.
fn walls_in_question<'w, 'a>(
    topo: &'a Topology,
    walls: &'w [Wall<'a>],
    result: SolidId,
    distance: f64,
    openings: Option<&[FaceId]>,
) -> Result<Vec<(Wall<'a>, Vec<&'w Wall<'a>>)>, OperationsError> {
    let boxes: Vec<_> = walls.iter().map(|w| w.bounds).enumerate().collect();
    let tree = Bvh::build(&boxes);
    let same = distance / 1000.0;
    let mut found = Vec::new();
    for id in solid_faces(topo, result)? {
        let moved = Wall::of(topo, id)?;
        let around = tree.query_overlap(&moved.bounds.expanded(1.01 * distance));
        let around = around.into_iter().map(|k| &walls[k]);
        // A shell has a copy of each wall where it was, and a rim in the plane
        // of each opening.
        let stays = |w: &Wall| {
            let (a, b) = (w.bounds, moved.bounds);
            let shift = (a.min - b.min).length().max((a.max - b.max).length());
            (w.barred.is_some() || shift < same) && moved.runs_beside(w, 0.0, same)
        };
        if openings.is_some() && around.clone().any(stays) {
            continue;
        }
        let (own, others): (Vec<_>, Vec<_>) =
            around.partition(|w| w.barred.is_none() && moved.runs_beside(w, distance, same));
        let mut near = Vec::new();
        for wall in others {
            if own.iter().all(|w| w.edges.is_disjoint(&wall.edges))
                && is_measured(topo, wall.id)?
                && !moved.is_clear_of(topo, wall, 0.98 * distance)?
            {
                near.push(wall);
            }
        }
        found.push((moved, near));
    }
    Ok(found)
}

/// Whether the wall runs on past the tip of its cone.
fn turns_inside_out(topo: &Topology, wall: &Wall, distance: f64) -> Result<bool, OperationsError> {
    if let FaceSurface::Cone(_) = wall.surface {
        for edge in face_edges(topo, wall.id)? {
            let end = topo.vertex(topo.edge(edge)?.start())?.point();
            if to_surface(wall.surface, end) > distance / 1000.0 {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Whether the line from `p` on a moved wall to its foot on `wall` goes through
/// one of `openings`. A moved wall ends at the plane of an opening, so what is on
/// its other side is not in its way: for a shell to the inside a wall across a
/// gap, and for one to the outside a wall that ends at the opening.
fn is_past_an_opening(
    topo: &Topology,
    p: Point3,
    wall: &Wall,
    openings: &[&Wall],
    (outward, slack): (bool, f64),
) -> Result<bool, OperationsError> {
    let Some((_, foot)) = point_to_face(topo, p, wall.id)? else {
        return Ok(false);
    };
    let least = Tolerance::new().linear;
    let (before, behind) = if outward {
        (-least, -least)
    } else {
        (slack, least)
    };
    for open in openings.iter().filter(|open| open.id != wall.id) {
        let Some(side) = open.barred else { continue };
        let [from, to] = [p, foot].map(|q| (q - onto(open.surface, q)).dot(side));
        if from <= before && to >= behind && to > from + least {
            let through = p + (foot - p) * (-from / (to - from)).max(0.0);
            if point_to_face(topo, through, open.id)?.is_some_and(|(off, _)| off < slack) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Whether a point of `moved` is found nearer to one of `near` than `distance`,
/// or on the barred side of an opening. A wall past one of `openings` is not near.
fn comes_too_near(
    topo: &Topology,
    moved: &Wall,
    near: Vec<&Wall>,
    openings: &[&Wall],
    distance: f64,
) -> Result<bool, OperationsError> {
    if near.is_empty() {
        return Ok(false);
    }
    let (outward, distance) = (distance > 0.0, distance.abs());
    let extent = (moved.bounds.max - moved.bounds.min).length();
    let sag = (distance / 200.0).max(1e-4 * extent);
    let step = (0.5 * distance).max(extent / 64.0);
    let Ok(mesh) = tessellate(topo, moved.id, sag) else {
        return Ok(false);
    };
    let measured = is_measured(topo, moved.id)?;
    let middle_of = |[a, b, c]: [Point3; 3]| a + ((b - a) + (c - a)) * (1.0 / 3.0);
    // The mesh of a wall with an aslant seam can leave its surface, and that of a
    // cone with no seam to its tip its face. It tells nothing there.
    let held = moved.bounds.expanded(2.0 * sag);
    let mut open: Vec<([Point3; 3], Vec<&Wall>)> = mesh
        .indices
        .chunks_exact(3)
        .map(|t| [t[0], t[1], t[2]].map(|i| mesh.positions[i as usize]))
        .filter(|&t| {
            let middle = middle_of(t);
            held.contains_point(middle) && to_surface(moved.surface, middle) < 2.0 * sag
        })
        .map(|t| (t, near.clone()))
        .collect();
    while let Some(([a, b, c], near)) = open.pop() {
        let middle = middle_of([a, b, c]);
        let wide = [a, b, c].map(|p| (p - middle).length());
        let wide = wide.into_iter().fold(0.0, f64::max);
        // The point is put onto the wall where that is beside it. How far its
        // distances may be off depends on that.
        let on = onto(moved.surface, middle);
        let put = measured && (on - middle).length() < 2.0 * sag;
        let (point, slack) = if put {
            (on, distance / 50.0)
        } else {
            (middle, 4.0 * sag)
        };
        let least = distance - slack;
        let (mut unsure, mut room) = (Vec::new(), f64::INFINITY);
        for wall in near {
            if stays_off(wall.surface, middle, [a, b, c], least + sag) {
                continue;
            }
            let to_box = wall.bounds.distance_squared_to_point(point).sqrt();
            let mut gap = to_surface(wall.surface, point).max(to_box);
            if gap < least {
                gap = at_most_from(topo, point, wall.id)?;
            }
            let past = wall.barred.is_none_or(|side| {
                let beyond = (point - onto(wall.surface, point)).dot(side);
                beyond > slack && gap < beyond + 0.1 * slack
            });
            // Between two of its points on a rim the mesh may leave the wall.
            if gap < least
                && past
                && (!put || gap + at_most_from(topo, point, moved.id)? < least)
                && !is_past_an_opening(topo, point, wall, openings, (outward, slack))?
            {
                return Ok(true);
            }
            if gap < least + wide {
                unsure.push(wall);
                room = room.min(gap - least);
            }
        }
        let long = |t: &[Point3; 3]| (t[1] - t[0]).length();
        let sides = [[a, b, c], [b, c, a], [c, a, b]].into_iter();
        let longest = sides.max_by(|s, t| long(s).total_cmp(&long(t)));
        let [mut a, mut b, c] = longest.unwrap_or([a, b, c]);
        if (c - b).length() < (c - a).length() {
            std::mem::swap(&mut a, &mut b);
        }
        let length = (b - a).length();
        if !unsure.is_empty() && length > step {
            // A thin triangle cut at its middle only gets thinner. The piece
            // that is cut off its short side is as long as can be clear here.
            let end = (c - a).length().max(room).max(0.7 * step);
            let split = a + (b - a) * (end / length).min(0.5);
            open.push(([a, split, c], unsure.clone()));
            open.push(([split, b, c], unsure));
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

/// Whether no point of a triangle about `middle` is nearer than `gap` to a
/// surface. Inside a round wall the corners of the triangle are nearest to it.
/// Outside, none of its points is nearer than the plane that touches the wall
/// below `middle`.
fn stays_off(surface: &FaceSurface, middle: Point3, corners: [Point3; 3], gap: f64) -> bool {
    let outward = |foot: Point3| match surface {
        FaceSurface::Plane { normal, .. } => Some(*normal),
        FaceSurface::Cylinder(c) => Some(foot - c.origin()),
        FaceSurface::Cone(c) => Some(-c.axis()),
        FaceSurface::Sphere(s) => Some(foot - s.center()),
        FaceSurface::Torus(_) | FaceSurface::Nurbs(_) => None,
    };
    let outside = |p: Point3, foot| outward(foot).map(|n| n.dot(p - foot) > 0.0);
    let foot = onto(surface, middle);
    match (outside(middle, foot), (middle - foot).normalize()) {
        (Some(true), Ok(away)) => corners.iter().all(|&p| away.dot(p - foot) >= gap),
        (Some(false), Ok(_)) => corners.iter().all(|&p| {
            let foot = onto(surface, p);
            outside(p, foot) == Some(false) && (p - foot).length() >= gap
        }),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use brepkit_math::curves::Circle3D;
    use brepkit_math::mat::Mat4;
    use brepkit_math::surfaces::ConicalSurface;
    use brepkit_topology::edge::Edge;
    use brepkit_topology::face::Face;
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    use crate::boolean::{BooleanOp, boolean};
    use crate::offset_v2::offset_solid_v2;
    use crate::primitives::{make_box, make_cone, make_cylinder, make_sphere, make_torus};
    use crate::transform::transform_solid;

    type Make<'a> = &'a dyn Fn(&mut Topology) -> SolidId;

    fn turned() -> Mat4 {
        Mat4::rotation_x(0.7) * Mat4::rotation_y(-0.4) * Mat4::rotation_z(1.1)
    }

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

    /// A rod with round fins, and two balls side by side. A direction that one of
    /// two walls faces shows them to be apart, so few are left to be read point
    /// by point, however the solid is turned: the rim of each fin, which runs
    /// round the rod, with the rod's walls on both of its sides.
    #[test]
    fn walls_that_stay_apart_are_told_by_their_directions() {
        let fins = |t: &mut Topology| {
            let mut rod = make_cylinder(t, 1.0, 8.5).unwrap();
            for k in 0..8 {
                let fin = make_cylinder(t, 6.0, 0.5).unwrap();
                let up = Mat4::translation(0.0, 0.0, f64::from(k) + 0.5);
                transform_solid(t, fin, &up).unwrap();
                rod = boolean(t, BooleanOp::Fuse, rod, fin).unwrap();
            }
            rod
        };
        let balls = |t: &mut Topology| {
            let balls = [0.0, 7.0].map(|x| {
                let ball = make_sphere(t, 3.0, 32).unwrap();
                transform_solid(t, ball, &Mat4::translation(x, 0.0, 0.0)).unwrap();
                ball
            });
            boolean(t, BooleanOp::Fuse, balls[0], balls[1]).unwrap()
        };
        let cases: [(Make, f64, usize); 3] =
            [(&fins, 0.2, 16), (&balls, 0.1, 0), (&balls, 0.45, 0)];
        for (make, distance, pairs) in cases {
            for place in [Mat4::identity(), turned()] {
                let mut topo = Topology::new();
                let solid = make(&mut topo);
                transform_solid(&mut topo, solid, &place).unwrap();
                let offset = offset_solid_v2(&mut topo, solid, distance).unwrap();
                let walls = walls_of(&topo, solid, distance, None).unwrap();
                let moved = walls_in_question(&topo, &walls, offset, distance, None).unwrap();
                assert_eq!(moved.len(), walls.len());
                let left: usize = moved.iter().map(|(_, near)| near.len()).sum();
                assert_eq!(left, pairs);
            }
        }
    }

    /// The reach of a ball, a ring and cones, whole and cut by a plane, is that
    /// of their meshes in every direction. A reach that falls short would fill
    /// a cavity that stays.
    #[test]
    fn a_cut_wall_reaches_as_far_as_its_mesh() {
        let shapes: [Make; 4] = [
            &|t| make_sphere(t, 2.0, 32).unwrap(),
            &|t| make_torus(t, 2.5, 0.8, 32).unwrap(),
            &|t| make_cone(t, 2.0, 0.0, 5.0).unwrap(),
            &|t| make_cone(t, 2.0, 0.7, 5.0).unwrap(),
        ];
        let cuts = [(0.0, -9.0), (0.0, 0.0), (0.4, 0.3), (0.4, 1.2), (1.2, -0.2)];
        for (shape, make) in shapes.into_iter().enumerate() {
            for (tilt, height) in cuts {
                let mut topo = Topology::new();
                let solid = make(&mut topo);
                let half = make_box(&mut topo, 20.0, 20.0, 20.0).unwrap();
                let place = Mat4::translation(0.0, 0.0, height)
                    * Mat4::rotation_x(tilt)
                    * Mat4::translation(-10.0, -10.0, 0.0);
                transform_solid(&mut topo, half, &place).unwrap();
                let solid = boolean(&mut topo, BooleanOp::Intersect, solid, half).unwrap();
                let faces = solid_faces(&topo, solid).unwrap();
                let hull = Hull::of(&topo, &faces).unwrap().unwrap();
                // Between its points on a rim the mesh runs a little past it.
                let (across, up) = tilt.sin_cos();
                let kept = |p: &Point3| (p.z() - height) * up - p.y() * across > -1e-9;
                let mesh = faces.iter().map(|&f| tessellate(&topo, f, 1e-3).unwrap());
                let points: Vec<_> = mesh.flat_map(|m| m.positions).filter(kept).collect();
                for k in 0..200 {
                    let (z, turn) = (f64::from(k) / 100.0 - 0.995, 2.4 * f64::from(k));
                    let flat = (1.0 - z * z).sqrt();
                    let n = Vec3::new(flat * turn.cos(), flat * turn.sin(), z);
                    let far = points.iter().map(|&p| n.dot(p - hull.origin));
                    let far = far.fold(f64::NEG_INFINITY, f64::max);
                    let past = hull.reach(&topo, n).unwrap() - far;
                    assert!(
                        (-1e-7..0.025).contains(&past),
                        "{shape} {tilt} {height} {n:?}: {past}"
                    );
                }
            }
        }
    }
}
