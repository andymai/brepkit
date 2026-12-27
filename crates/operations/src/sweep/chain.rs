//! A solid built of one profile's sections, with walls from each to the next.
//!
//! A section is the profile carried by an affine map, so it keeps every
//! profile edge as that edge's own curve: the image of a rational curve is
//! the curve on its control points' images with the same weights. A wall
//! runs each of an edge's control points along a trajectory from one section
//! to the next, and so starts and ends on the two sections' own edges.

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use brepkit_math::madd::Madd;
use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::tolerance::Tolerance;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::face::{Face, FaceId, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::vertex::{Vertex, VertexId};
use brepkit_topology::wire::{OrientedEdge, Wire};

use super::exact::travel_against;
use super::{orthogonalize, pick_reference_axis};
use crate::OperationsError;
use crate::dot_normal_point;

/// A boundary within this fraction of its size of one plane lies in it.
const IN_PLANE_REL_TOL: f64 = 1e-6;

/// How far an edge's vertices may stand off the ends of its curve, and what part
/// of the way between them, as [`EdgeCurve::domain_with_endpoints`] reads them.
const VERTEX_OFF: f64 = 1e-4;
const VERTEX_OFF_REL: f64 = 1e-2;

/// How far a vertex may stand off an edge's curve and still be read on it, as
/// `validate_solid` reads a vertex with no tolerance of its own.
const VERTEX_ON: f64 = 1e-5;

/// The cosine below which a surface's normal lies in the plane of its boundary.
const SQUARE_TO: f64 = 1e-3;

/// One edge of a profile loop, in the order the loop runs it.
struct LoopEdge {
    edge: EdgeId,
    forward: bool,
    start: VertexId,
    end: VertexId,
    /// The edge's own curve from its start to its end along the loop.
    span: NurbsCurve,
    is_line: bool,
    /// Whether the edge's own curve ends off its vertices, which `span` is run
    /// onto.
    is_moved: bool,
}

struct ProfileLoop {
    edges: Vec<LoopEdge>,
    /// Newell area vector of the loop's samples, dotted with the profile
    /// normal: positive when the loop runs anticlockwise about it.
    winding: f64,
}

/// A face's boundary as the sections of a sweep carry it.
pub struct Profile {
    face: FaceId,
    /// The outline, then each hole.
    loops: Vec<ProfileLoop>,
    /// The boundary's own normal, on the side the sweep leaves it.
    pub normal: Vec3,
    /// The normal of the outline's corners alone, on either side. `None` where
    /// they bound no area.
    corners_normal: Option<Vec3>,
    /// A point of the boundary.
    pub anchor: Point3,
    /// The boundary's diagonal.
    pub extent: f64,
    /// The mean of the outline's samples.
    pub mean: Point3,
}

impl Profile {
    /// Read `face`'s wires, closed edges cut into pieces along their own
    /// curves, for a sweep that leaves it toward `toward`.
    ///
    /// # Errors
    ///
    /// Returns an error if a wire has no edges, a curve cannot be cut or
    /// clamped, or the outline bounds no area.
    pub fn read(topo: &mut Topology, face: FaceId, toward: Vec3) -> Result<Self, OperationsError> {
        let tol = Tolerance::new();
        let face = crate::extrude::recognized_profile(topo, face, tol.linear)?;
        let data = topo.face(face)?;
        let wires: Vec<_> = std::iter::once(data.outer_wire())
            .chain(data.inner_wires().iter().copied())
            .collect();
        let mut loops = Vec::with_capacity(wires.len());
        for wire in wires {
            let oriented = topo.wire(wire)?.edges().to_vec();
            let pieces = crate::extrude::split_closed_wire_exact(topo, &oriented, tol.linear)?;
            let mut edges = Vec::with_capacity(pieces.len());
            for oe in pieces {
                let e = topo.edge(oe.edge())?;
                let (start, end) = if oe.is_forward() {
                    (e.start(), e.end())
                } else {
                    (e.end(), e.start())
                };
                let ends = (topo.vertex(start)?.point(), topo.vertex(end)?.point());
                edges.push(LoopEdge {
                    forward: oe.is_forward(),
                    edge: oe.edge(),
                    start,
                    end: start,
                    span: clamped_edge_span(e.curve(), oe.is_forward(), ends)?,
                    is_line: matches!(e.curve(), EdgeCurve::Line),
                    is_moved: ends_off(e.curve(), oe.is_forward(), ends)? > VERTEX_ON,
                });
            }
            if edges.is_empty() {
                return Err(OperationsError::InvalidInput {
                    reason: "sweep profile has no edges".into(),
                });
            }
            // Each edge ends where the next starts, on one vertex whether or not
            // the wire's edges share it.
            let starts: Vec<VertexId> = edges.iter().map(|le| le.start).collect();
            for (le, &next) in edges.iter_mut().zip(starts.iter().cycle().skip(1)) {
                le.end = next;
            }
            loops.push(ProfileLoop {
                edges,
                winding: 0.0,
            });
        }

        let samples: Vec<Vec<Point3>> = loops.iter().map(loop_samples).collect();
        let mut normal = crate::winding::newell_normal(&samples[0]).normalize()?;
        if normal.dot(toward) < 0.0 {
            normal = -normal;
        }
        let corners: Vec<Point3> = loops[0]
            .edges
            .iter()
            .map(|le| le.span.control_points()[0])
            .collect();
        let corners_normal = crate::winding::newell_normal(&corners).normalize().ok();
        let all: Vec<Point3> = samples.iter().flatten().copied().collect();
        let anchor = samples[0][0];
        let extent = diagonal(&all);
        for (lp, pts) in loops.iter_mut().zip(&samples) {
            lp.winding = crate::winding::newell_normal(pts).dot(normal);
        }
        Ok(Self {
            face,
            loops,
            normal,
            corners_normal,
            anchor,
            extent,
            mean: crate::winding::polygon_centroid(&samples[0]),
        })
    }

    /// The boundary's normal or its corners', whichever is nearer `way`. Edges
    /// that bow out of their corners' plane tilt the first, though the profile
    /// stands square to the path.
    pub fn facing(&self, way: Vec3) -> Vec3 {
        self.corners_normal
            .filter(|n| n.dot(way).abs() > self.normal.dot(way).abs())
            .unwrap_or(self.normal)
    }

    /// Take the boundary's normal on its other side, for a sweep that leaves
    /// the profile against the path.
    pub fn turn_about(&mut self) {
        self.normal = -self.normal;
        for lp in &mut self.loops {
            lp.winding = -lp.winding;
        }
    }

    /// Every edge's control points, in the order [`Chain`]'s walls take them.
    pub fn control_points(&self) -> Vec<Point3> {
        self.loops
            .iter()
            .flat_map(|lp| lp.edges.iter())
            .flat_map(|le| le.span.control_points().iter().copied())
            .collect()
    }

    /// Points whose hull holds the boundary as that of its control points
    /// does, but hugs it: the control points of short pieces of each edge.
    pub fn points_about(&self) -> Result<Vec<Point3>, OperationsError> {
        const HALVINGS: usize = 4;
        let mut points = Vec::new();
        for edge in self.loops.iter().flat_map(|lp| &lp.edges) {
            let mut pieces = vec![edge.span.clone()];
            for _ in 0..if edge.span.degree() > 1 { HALVINGS } else { 0 } {
                let mut halves = Vec::with_capacity(2 * pieces.len());
                for piece in &pieces {
                    let (from, to) = piece.domain();
                    let middle = f64::midpoint(from, to);
                    let (a, b) = brepkit_math::nurbs::knot_ops::curve_split(piece, middle)?;
                    halves.extend([a, b]);
                }
                pieces = halves;
            }
            points.extend(pieces.iter().flat_map(NurbsCurve::control_points));
        }
        Ok(points)
    }
}

/// Sections of a profile and the walls between them.
pub struct Chain {
    /// The map from the profile to each section.
    pub sections: Vec<Mat4>,
    /// For each wall, a trajectory for every profile control point, from
    /// its image in one section to its image in the next.
    pub walls: Vec<Vec<NurbsCurve>>,
    /// Whether the last wall ends on the first section, with no caps.
    pub closed: bool,
    /// Whether a wall that lies in a plane is built as one.
    pub plane_walls: bool,
}

/// One section's vertices and edges in the arena.
struct Ring {
    vertices: HashMap<VertexId, VertexId>,
    /// Each loop's edges in the loop's order.
    loops: Vec<Vec<OrientedEdge>>,
}

impl Chain {
    /// Build the solid: a ring of edges at each section, a wall for each
    /// profile edge from each section to the next, and a cap at each end of
    /// an open chain. A vertex or an edge the path turns about stays where it
    /// is: the sections share it, and it sweeps no edge or wall.
    ///
    /// # Errors
    ///
    /// Returns an error if a curve or surface cannot be built, or a boundary
    /// off any plane belongs to a profile with no surface to cap it.
    pub fn build(
        &self,
        topo: &mut Topology,
        profile: &Profile,
    ) -> Result<SolidId, OperationsError> {
        let rings = self.rings(topo, profile)?;
        let mut faces = Vec::new();
        for (k, rails) in self.walls.iter().enumerate() {
            let next = (k + 1) % rings.len();
            self.wall(topo, profile, rails, [&rings[k], &rings[next]], &mut faces)?;
        }
        if !self.closed {
            let last = self.sections.len() - 1;
            for (k, side) in [(0, -1.0), (last, 1.0)] {
                faces.push(cap(topo, profile, &self.sections[k], &rings[k], side)?);
            }
        }
        let shell = topo.add_shell(Shell::new(faces)?);
        Ok(topo.add_solid(Solid::new(shell, vec![])))
    }

    /// The first section of those that the walls into section `k` keep in one
    /// place, for a vertex or an edge that wall `i` moves where `moves(i)`.
    fn home(&self, k: usize, moves: impl Fn(usize) -> bool) -> usize {
        let count = self.sections.len();
        let mut at = k;
        for _ in 0..count {
            let into = match at.checked_sub(1) {
                Some(i) => i,
                None if self.closed => count - 1,
                None => return 0,
            };
            if moves(into) {
                return at;
            }
            at = into;
        }
        0
    }

    /// The vertices and edges of each section. The sections that a wall leaves
    /// a vertex or an edge in place between share it, over a closed chain's
    /// last wall too.
    fn rings(&self, topo: &mut Topology, profile: &Profile) -> Result<Vec<Ring>, OperationsError> {
        let tol = Tolerance::new().linear;
        let moves = |rail: &NurbsCurve| {
            let points = rail.control_points();
            points.iter().any(|&p| (p - points[0]).length() > tol)
        };
        let count = self.sections.len();
        let edges: Vec<&LoopEdge> = profile.loops.iter().flat_map(|lp| &lp.edges).collect();
        let mut vertices: Vec<HashMap<VertexId, VertexId>> = vec![HashMap::new(); count];
        let mut made: Vec<Vec<OrientedEdge>> = vec![Vec::with_capacity(edges.len()); count];
        let mut cursor = 0;
        for le in &edges {
            if !vertices[0].contains_key(&le.start) {
                let homes: Vec<usize> = (0..count)
                    .map(|k| self.home(k, |wall| moves(&self.walls[wall][cursor])))
                    .collect();
                let point = topo.vertex(le.start)?.point();
                let mut own = HashMap::new();
                for (k, &home) in homes.iter().enumerate() {
                    let vertex = *own.entry(home).or_insert_with(|| {
                        let image = self.sections[home].mul_point(point);
                        topo.add_vertex(Vertex::new(image, tol))
                    });
                    vertices[k].insert(le.start, vertex);
                }
            }
            cursor += le.span.control_points().len();
        }
        let mut cursor = 0;
        for le in &edges {
            let on = cursor..cursor + le.span.control_points().len();
            cursor = on.end;
            let homes: Vec<usize> = (0..count)
                .map(|k| self.home(k, |wall| self.walls[wall][on.clone()].iter().any(moves)))
                .collect();
            let mut own: HashMap<usize, OrientedEdge> = HashMap::new();
            for (k, &home) in homes.iter().enumerate() {
                let edge = match own.entry(home) {
                    Entry::Occupied(slot) => *slot.get(),
                    Entry::Vacant(slot) => {
                        let ends = (vertices[home][&le.start], vertices[home][&le.end]);
                        *slot.insert(section_edge(topo, le, &self.sections[home], ends)?)
                    }
                };
                made[k].push(edge);
            }
        }
        Ok(vertices
            .into_iter()
            .zip(made)
            .map(|(vertices, made)| {
                let mut made = made.into_iter();
                let loops = profile
                    .loops
                    .iter()
                    .map(|lp| made.by_ref().take(lp.edges.len()).collect())
                    .collect();
                Ring { vertices, loops }
            })
            .collect())
    }

    /// One face per profile edge between two rings.
    fn wall(
        &self,
        topo: &mut Topology,
        profile: &Profile,
        rails: &[NurbsCurve],
        rings: [&Ring; 2],
        faces: &mut Vec<FaceId>,
    ) -> Result<(), OperationsError> {
        let straight = rails.iter().all(|r| r.degree() == 1);
        let mut rail_edges: HashMap<VertexId, Option<EdgeId>> = HashMap::new();
        let mut cursor = 0;
        for le in profile.loops.iter().flat_map(|lp| lp.edges.iter()) {
            if let Entry::Vacant(slot) = rail_edges.entry(le.start) {
                let curve = if straight {
                    EdgeCurve::Line
                } else {
                    EdgeCurve::NurbsCurve(rails[cursor].clone())
                };
                let ends = rings.map(|r| r.vertices[&le.start]);
                slot.insert(
                    (ends[0] != ends[1]).then(|| topo.add_edge(Edge::new(ends[0], ends[1], curve))),
                );
            }
            cursor += le.span.control_points().len();
        }

        let mut cursor = 0;
        for (li, lp) in profile.loops.iter().enumerate() {
            // The material lies inside the outline and outside each hole, so
            // edge x path points out of it for an anticlockwise outline.
            let reversed = (li == 0) != (lp.winding > 0.0);
            for (i, le) in lp.edges.iter().enumerate() {
                let count = le.span.control_points().len();
                let rows = &rails[cursor..cursor + count];
                cursor += count;
                let flat = (self.plane_walls && straight)
                    .then(|| plane_of(rows))
                    .flatten();
                let (rail_a, rail_b) = (rail_edges[&le.start], rail_edges[&le.end]);
                let (from, to) = (rings[0].loops[li][i], rings[1].loops[li][i]);
                if from.edge() == to.edge() {
                    continue;
                }
                // A wire runs anticlockwise about its surface's own normal: a
                // plane is built facing out, and a reversed wall keeps its
                // surface.
                let rail = |edge: Option<EdgeId>, on| edge.map(|e| OrientedEdge::new(e, on));
                let edges = if reversed && flat.is_some() {
                    [
                        rail(rail_a, true),
                        Some(to),
                        rail(rail_b, false),
                        Some(flip(from)),
                    ]
                } else {
                    [
                        Some(from),
                        rail(rail_b, true),
                        Some(flip(to)),
                        rail(rail_a, false),
                    ]
                };
                let edges = edges.into_iter().flatten().collect();
                let wire = topo.add_wire(Wire::new(edges, true)?);
                let face = if let Some(normal) = flat {
                    let normal = if reversed { -normal } else { normal };
                    let d = dot_normal_point(normal, rows[0].control_points()[0]);
                    Face::new(wire, vec![], FaceSurface::Plane { normal, d })
                } else {
                    let surface = NurbsSurface::new(
                        le.span.degree(),
                        rows[0].degree(),
                        le.span.knots().to_vec(),
                        rows[0].knots().to_vec(),
                        rows.iter().map(|r| r.control_points().to_vec()).collect(),
                        le.span
                            .weights()
                            .iter()
                            .map(|&w| vec![w; rows[0].control_points().len()])
                            .collect(),
                    )?;
                    let mut face = Face::new(wire, vec![], FaceSurface::Nurbs(surface));
                    face.set_reversed(reversed);
                    face
                };
                faces.push(topo.add_face(face));
            }
        }
        Ok(())
    }
}

/// The edge `map` carries `le` to, between the section's vertices `(start,
/// end)`.
fn section_edge(
    topo: &mut Topology,
    le: &LoopEdge,
    map: &Mat4,
    (start, end): (VertexId, VertexId),
) -> Result<OrientedEdge, OperationsError> {
    let forward = le.forward || le.is_moved;
    let curve = if is_flattened(&le.span, map)? {
        EdgeCurve::Line
    } else if le.is_moved {
        crate::transform::curve_image(&EdgeCurve::NurbsCurve(le.span.clone()), map)?.0
    } else {
        crate::transform::curve_image(topo.edge(le.edge)?.curve(), map)?.0
    };
    let ends = if forward { (start, end) } else { (end, start) };
    let edge = topo.add_edge(Edge::new(ends.0, ends.1, curve));
    Ok(OrientedEdge::new(edge, forward))
}

/// Whether `map` carries a curve that bends onto the straight segment between
/// its ends, as a mitre does an edge whose plane holds the path.
///
/// # Errors
///
/// Returns an error where it runs back along the segment: its walls would
/// cover part of their plane twice.
fn is_flattened(span: &NurbsCurve, map: &Mat4) -> Result<bool, OperationsError> {
    let tol = Tolerance::new().linear;
    let along = |points: &[Point3]| -> Option<Vec<f64>> {
        let chord = points[points.len() - 1] - points[0];
        let unit = chord.normalize().ok()?;
        points
            .iter()
            .map(|&p| {
                let v = p - points[0];
                let t = v.dot(unit);
                ((v - unit * t).length() <= tol).then_some(t)
            })
            .collect()
    };
    let points = span.control_points();
    if along(points).is_some() {
        return Ok(false);
    }
    let image: Vec<Point3> = points.iter().map(|&p| map.mul_point(p)).collect();
    let Some(at) = along(&image) else {
        return Ok(false);
    };
    // Control points in order prove that it does not; the curve can run on past
    // others that are not.
    if at.windows(2).any(|w| w[1] < w[0] - tol) {
        let way = (image[image.len() - 1] - image[0]).normalize()?;
        let (degree, knots) = (span.degree(), span.knots().to_vec());
        let image = NurbsCurve::new(degree, knots, image, span.weights().to_vec())?;
        if travel_against(&image, way)? > tol {
            return Err(OperationsError::InvalidInput {
                reason: "a profile edge runs back over itself seen along the sweep path, so \
                         its walls cannot be mitred at a corner"
                    .into(),
            });
        }
    }
    Ok(true)
}

/// The face closing a chain at one end: a plane for a flat profile, else the
/// profile's own surface where the boundary goes with it. `side` is 1 for
/// the end the path leaves the solid by and -1 for the one it enters by.
fn cap(
    topo: &mut Topology,
    profile: &Profile,
    map: &Mat4,
    ring: &Ring,
    side: f64,
) -> Result<FaceId, OperationsError> {
    let outward = section_normal(map, profile.normal)? * side;
    // `along` is 1 where the surface's own normal faces out of the solid.
    let d = dot_normal_point(outward, map.mul_point(profile.anchor));
    let tol = Tolerance::new().linear;
    let stays = |points: &[Point3], slack: f64| {
        let off = |p: Point3| (dot_normal_point(outward, map.mul_point(p)) - d).abs();
        points.iter().all(|&p| off(p) <= slack)
    };
    // Every control point, which bound each edge, not samples between them: a
    // span can leave the plane between any samples. A plane profile's own edges
    // can stray from its plane a little. A curved profile can have its boundary
    // in a plane: a hemisphere does.
    let in_plane = match topo.face(profile.face)?.surface() {
        FaceSurface::Plane { .. } => stays(
            &profile.control_points(),
            10.0f64.madd(tol, IN_PLANE_REL_TOL * profile.extent),
        ),
        FaceSurface::Nurbs(surface) => {
            stays(&profile.control_points(), tol)
                && surface.control_points().iter().all(|row| stays(row, tol))
        }
        FaceSurface::Cylinder(_)
        | FaceSurface::Cone(_)
        | FaceSurface::Sphere(_)
        | FaceSurface::Torus(_) => false,
    };
    let (surface, along) = if in_plane {
        (FaceSurface::Plane { normal: outward, d }, 1.0)
    } else {
        let (surface, own) = curved_cap(topo, profile, map)?;
        (surface, own * side)
    };
    let mut wires = Vec::with_capacity(profile.loops.len());
    for (li, (lp, edges)) in profile.loops.iter().zip(&ring.loops).enumerate() {
        // About its surface's own normal the outline runs anticlockwise and
        // every hole clockwise.
        let anticlockwise = lp.winding * side * along > 0.0;
        let edges = if anticlockwise == (li == 0) {
            edges.clone()
        } else {
            edges.iter().rev().map(|&oe| flip(oe)).collect()
        };
        wires.push(topo.add_wire(Wire::new(edges, true)?));
    }
    let outer = wires.remove(0);
    let mut face = Face::new(outer, wires, surface);
    face.set_reversed(along < 0.0);
    Ok(topo.add_face(face))
}

/// The surface that closes a section of a profile that is not flat, and 1
/// where its own normal goes with the profile's, -1 where it goes against it:
/// the image of the profile's surface, or between four straight edges of a
/// profile with no curved surface, the bilinear patch on their corners.
fn curved_cap(
    topo: &Topology,
    profile: &Profile,
    map: &Mat4,
) -> Result<(FaceSurface, f64), OperationsError> {
    let face = topo.face(profile.face)?;
    if !face.surface().is_planar() {
        let inverse = crate::transform::checked_inverse(map)?;
        let image = crate::transform::surface_image(topo, profile.face, map, &inverse)?;
        // The mean over the outline: a surface can turn its back on the
        // boundary's plane near one point of it. One that stands square to that
        // plane all round, as a hemisphere does, tells its side by its outline,
        // which runs anticlockwise about its normal.
        let normals: Vec<f64> = loop_samples(&profile.loops[0])
            .iter()
            .filter_map(|&p| {
                let (u, v) = face.surface().project_point(p)?;
                Some(face.surface().normal(u, v).dot(profile.normal))
            })
            .collect();
        #[allow(clippy::cast_precision_loss)]
        let mean = normals.iter().sum::<f64>() / normals.len().max(1) as f64;
        let winding = profile.loops[0].winding;
        let along = if mean.abs() > SQUARE_TO {
            mean
        } else {
            winding
        };
        // An outline parts a ball or a torus in two, and runs anticlockwise
        // about the normal of the part it bounds.
        let has_two_sides = match face.surface() {
            FaceSurface::Sphere(_) | FaceSurface::Torus(_) => true,
            FaceSurface::Plane { .. }
            | FaceSurface::Cylinder(_)
            | FaceSurface::Cone(_)
            | FaceSurface::Nurbs(_) => false,
        };
        if has_two_sides && along * winding < 0.0 {
            return Err(OperationsError::InvalidInput {
                reason: "a profile that bulges out past its own outline, as more than half a ball \
                         does, sweeps through itself"
                    .into(),
            });
        }
        let along = if image.flips_face { -along } else { along };
        return Ok((image.surface, along.signum()));
    }
    let outline = &profile.loops[0].edges;
    if profile.loops.len() > 1 || outline.len() != 4 || outline.iter().any(|le| !le.is_line) {
        return Err(OperationsError::InvalidInput {
            reason: "a planar profile's boundary leaves its plane: only four straight edges \
                     with no holes can be capped"
                .into(),
        });
    }
    let corner = |i: usize| map.mul_point(outline[i].span.control_points()[0]);
    let patch = NurbsSurface::new(
        1,
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![vec![corner(0), corner(1)], vec![corner(3), corner(2)]],
        vec![vec![1.0; 2]; 2],
    )?;
    let along = patch
        .normal(0.5, 0.5)?
        .dot(section_normal(map, profile.normal)?)
        .signum();
    Ok((FaceSurface::Nurbs(patch), along))
}

/// The unit normal of the plane `map` carries the profile's own plane to, on
/// the side the path leaves it by.
fn section_normal(map: &Mat4, normal: Vec3) -> Result<Vec3, OperationsError> {
    Ok(section_area(map, normal).normalize()?)
}

/// The area vector `map` carries a unit of the profile's own plane to. A mitre
/// slides the section along the path into one plane, which can carry the
/// normal itself to nothing.
pub fn section_area(map: &Mat4, normal: Vec3) -> Vec3 {
    let a = orthogonalize(pick_reference_axis(normal), normal);
    let b = normal.cross(a);
    linear_image(map, a).cross(linear_image(map, b))
}

/// The unit normal, on the side of edge x path, of the plane a wall of
/// straight rails lies in. `None` where it lies in none, or where its edge
/// turns back on itself in the plane and the wall would cover part of it
/// twice.
fn plane_of(rails: &[NurbsCurve]) -> Option<Vec3> {
    let tol = 10.0 * Tolerance::new().linear;
    let ends = |r: &NurbsCurve| (r.control_points()[0], r.control_points()[1]);
    let (a0, a1) = ends(&rails[0]);
    let (b0, b1) = ends(&rails[rails.len() - 1]);
    let along = (b0 - a0) + (b1 - a1);
    let path = (a1 - a0) + (b1 - b0);
    let normal = along.cross(path).normalize().ok()?;
    let within = |p: Point3| (p - a0).dot(normal).abs() <= tol;
    let across = path.cross(normal);
    let on_one_way = rails.windows(2).all(|w| {
        let ((p0, p1), (q0, q1)) = (ends(&w[0]), ends(&w[1]));
        (q0 - p0).dot(across) > 0.0 && (q1 - p1).dot(across) > 0.0
    });
    (rails.iter().all(|r| {
        let (p, q) = ends(r);
        within(p) && within(q)
    }) && (rails.len() == 2 || on_one_way))
        .then_some(normal)
}

/// An edge's own curve from `from` to `to` as a NURBS with its end control
/// points on them, a line as the degree-one curve between them.
pub fn clamped_edge_span(
    curve: &EdgeCurve,
    forward: bool,
    (from, to): (Point3, Point3),
) -> Result<NurbsCurve, OperationsError> {
    match crate::revolve::edge_span_nurbs(curve, forward, (from, to))? {
        Some(span) => with_ends(&span, from, to),
        None => Ok(NurbsCurve::new(
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![from, to],
            vec![1.0; 2],
        )?),
    }
}

/// How far the ends of an edge's own curve lie from its vertices.
fn ends_off(
    curve: &EdgeCurve,
    forward: bool,
    (from, to): (Point3, Point3),
) -> Result<f64, OperationsError> {
    let span = crate::revolve::edge_span_nurbs(curve, forward, (from, to))?;
    Ok(span.map_or(0.0, |span| miss(&span, from, to)))
}

fn miss(span: &NurbsCurve, from: Point3, to: Point3) -> f64 {
    let points = span.control_points();
    let (first, last) = (points[0], points[points.len() - 1]);
    (first - from).length().max((last - to).length())
}

/// Whether an edge of `face` has a curve that ends off its vertices.
pub fn stands_off_its_curves(topo: &Topology, face: FaceId) -> Result<bool, OperationsError> {
    let data = topo.face(face)?;
    for wire in std::iter::once(data.outer_wire()).chain(data.inner_wires().iter().copied()) {
        for oe in topo.wire(wire)?.edges() {
            let edge = topo.edge(oe.edge())?;
            let from = topo.vertex(edge.start())?.point();
            let to = topo.vertex(edge.end())?.point();
            if ends_off(edge.curve(), true, (from, to))? > VERTEX_ON {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// The edge's own curve with its first and last control points on its
/// vertices: a clamped curve's ends are those points, off them only as far as
/// a file's vertices stand off its curves.
///
/// # Errors
///
/// Returns an error where the vertices bound no piece of the curve: an edge
/// that runs on past the ends of a closed spline reads as the whole spline.
fn with_ends(span: &NurbsCurve, from: Point3, to: Point3) -> Result<NurbsCurve, OperationsError> {
    let mut points = span.control_points().to_vec();
    let last = points.len() - 1;
    let miss = miss(span, from, to);
    if miss > VERTEX_OFF.max(VERTEX_OFF_REL * (to - from).length()) {
        return Err(OperationsError::InvalidInput {
            reason: format!("an edge's curve ends {miss:.1e} from the edge's vertices"),
        });
    }
    points[0] = from;
    points[last] = to;
    Ok(NurbsCurve::new(
        span.degree(),
        span.knots().to_vec(),
        points,
        span.weights().to_vec(),
    )?)
}

/// Points along a loop in its order, each edge read along its own curve in
/// each of its knot spans, however narrow.
fn loop_samples(lp: &ProfileLoop) -> Vec<Point3> {
    let mut out = Vec::new();
    for le in &lp.edges {
        out.push(le.span.evaluate(le.span.domain().0));
        if !le.is_line {
            out.extend(crate::revolve::span_samples(&le.span));
        }
    }
    out
}

/// The diagonal of the points' bounding box.
pub fn diagonal(points: &[Point3]) -> f64 {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in points {
        for (i, c) in [p.x(), p.y(), p.z()].into_iter().enumerate() {
            lo[i] = lo[i].min(c);
            hi[i] = hi[i].max(c);
        }
    }
    Vec3::new(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]).length()
}

pub fn linear_image(map: &Mat4, v: Vec3) -> Vec3 {
    map.mul_point(Point3::new(v.x(), v.y(), v.z())) - map.mul_point(Point3::new(0.0, 0.0, 0.0))
}

const fn flip(oe: OrientedEdge) -> OrientedEdge {
    OrientedEdge::new(oe.edge(), !oe.is_forward())
}
