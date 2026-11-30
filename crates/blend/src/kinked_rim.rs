//! A closed rim whose curve meets itself at an angle.
//!
//! A closed B-spline rim whose ends meet at an angle (an outline drawn as one
//! curve, its start and end tangents apart) has no smooth closed round: the
//! sections at its start and its end, square to two different tangents, are
//! not the same arc, so a band walked once round closes on neither. The wall
//! beside such a rim is one face whose seam runs down from the rim's vertex,
//! on both sides of the corner there.
//!
//! [`split_kinked_rims`] cuts the rim in two halves and the wall along its
//! ruling from the halfway point, so the rim is two edges between different
//! faces: two rounds, which meet at the rim's vertex as rounds of any two
//! edges at a corner beside a sharp edge do (mitred at a tip, pivoted through
//! a horn torus at a dimple), and meet halfway round at a tangent joint
//! across the ruling, where they share a section.

use brepkit_math::madd::Madd;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::knot_ops::curve_split;
use brepkit_math::nurbs::projection::project_point_to_curve;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::Point3;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::face::{Face, FaceId, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::{Vertex, VertexId};
use brepkit_topology::wire::{OrientedEdge, Wire};

use crate::radius_law::RadiusLaw;
use crate::trimmer::{self, SplitScope};
use crate::{BlendError, BlendResult};

/// Angle between two tangents, in radians, past which the curves meet in a
/// corner rather than running on: a closed walk across a kink of `a` misses
/// its start by about `r a`, past any closing tolerance long before this.
pub const KINK: f64 = 1e-3;

/// How far, relative to the part's size, a point may stand off a curve, or a
/// ruling off its chord, and still be on it.
pub const ON: f64 = 1e-7;

/// The rounding error of a point, relative to its largest coordinate: a
/// point far from the origin is known to fewer places.
const ROUNDING: f64 = 64.0 * f64::EPSILON;

/// The angle between the end and start tangents of a closed B-spline edge.
pub fn closure_kink(topo: &Topology, edge: EdgeId) -> Option<f64> {
    // An edge the topology does not hold fails on its own later.
    let Ok(data) = topo.edge(edge) else {
        return None;
    };
    if data.start() != data.end() {
        return None;
    }
    let EdgeCurve::NurbsCurve(nurbs) = data.curve() else {
        return None;
    };
    let (u0, u1) = nurbs.domain();
    let (Ok(start), Ok(end)) = (
        nurbs.derivatives(u0, 1)[1].normalize(),
        nurbs.derivatives(u1, 1)[1].normalize(),
    ) else {
        return None;
    };
    Some(start.dot(end).clamp(-1.0, 1.0).acos())
}

/// The faces of `solid`'s outer shell whose outer wire uses `edge`.
pub fn faces_using(
    topo: &Topology,
    solid: SolidId,
    edge: EdgeId,
) -> Result<Vec<FaceId>, BlendError> {
    let shell = topo.shell(topo.solid(solid)?.outer_shell())?;
    let mut found = Vec::new();
    for &face_id in shell.faces() {
        let wire = topo.wire(topo.face(face_id)?.outer_wire())?;
        if wire.edges().iter().any(|oe| oe.edge() == edge) {
            found.push(face_id);
        }
    }
    Ok(found)
}

/// The straight ruling of a wall across its rim at a point.
pub struct Ruling {
    /// Where it ends across the face.
    pub far: Point3,
    /// Whether the rim runs along the surface's u (the ruling along v).
    rim_along_u: bool,
    /// The rim's parameter of the ruling.
    at: f64,
}

/// The ruling of `surface` through `point`, on the rim that also runs
/// through `along`: the parameter line across the rim's, which must be
/// straight.
pub fn ruling(surface: &FaceSurface, point: Point3, along: Point3) -> Option<Ruling> {
    let FaceSurface::Nurbs(nurbs) = surface else {
        return None;
    };
    let (u, v) = surface.project_point(point)?;
    let (u2, v2) = surface.project_point(along)?;
    let ((u0, u1), (v0, v1)) = (nurbs.domain_u(), nurbs.domain_v());
    // The rim runs along whichever parameter moves more between its two
    // points, as a share of its domain; the ruling runs along the other.
    let rim_along_u = (u2 - u).abs() / (u1 - u0) > (v2 - v).abs() / (v1 - v0);
    let at = |t: f64| {
        if rim_along_u {
            surface.evaluate(u, (v1 - v0).madd(t, v0))
        } else {
            surface.evaluate((u1 - u0).madd(t, u0), v)
        }
    };
    let (first, last) = (at(0.0)?, at(1.0)?);
    let far = if (first - point).length() > (last - point).length() {
        first
    } else {
        last
    };
    let chord = far - point;
    let length = chord.length();
    let direction = chord.normalize().ok()?;
    for k in 1..8 {
        let q = at(f64::from(k) / 8.0)?;
        let off = (q - point) - direction * (q - point).dot(direction);
        if off.length() > ON * length.max(1.0) {
            return None;
        }
    }
    Some(Ruling {
        far,
        rim_along_u,
        at: if rim_along_u { u } else { v },
    })
}

/// `surface` cut in two at `at` along the rim's parameter: the part before
/// and the part after.
fn split_surface(
    surface: &NurbsSurface,
    rim_along_u: bool,
    at: f64,
) -> Result<(NurbsSurface, NurbsSurface), BlendError> {
    let points = surface.control_points();
    let weights = surface.weights();
    let (rows, columns) = (points.len(), points.first().map_or(0, Vec::len));
    // The surface's lines along the rim's parameter, each cut at `at`.
    let lines = if rim_along_u { columns } else { rows };
    let mut halves = Vec::with_capacity(lines);
    for line in 0..lines {
        let (line_points, line_weights): (Vec<Point3>, Vec<f64>) = if rim_along_u {
            (0..rows)
                .map(|i| (points[i][line], weights[i][line]))
                .unzip()
        } else {
            (points[line].clone(), weights[line].clone())
        };
        let (degree, knots) = if rim_along_u {
            (surface.degree_u(), surface.knots_u().to_vec())
        } else {
            (surface.degree_v(), surface.knots_v().to_vec())
        };
        let curve = NurbsCurve::new(degree, knots, line_points, line_weights)?;
        halves.push(curve_split(&curve, at)?);
    }
    let part =
        |pick: fn(&(NurbsCurve, NurbsCurve)) -> &NurbsCurve| -> Result<NurbsSurface, BlendError> {
            let first = pick(&halves[0]);
            let count = first.control_points().len();
            let (grid, grid_weights): (Vec<Vec<Point3>>, Vec<Vec<f64>>) = if rim_along_u {
                (0..count)
                    .map(|i| {
                        halves
                            .iter()
                            .map(|h| (pick(h).control_points()[i], pick(h).weights()[i]))
                            .unzip()
                    })
                    .unzip()
            } else {
                halves
                    .iter()
                    .map(|h| {
                        (
                            pick(h).control_points().to_vec(),
                            pick(h).weights().to_vec(),
                        )
                    })
                    .unzip()
            };
            let surface = if rim_along_u {
                NurbsSurface::new(
                    surface.degree_u(),
                    surface.degree_v(),
                    first.knots().to_vec(),
                    surface.knots_v().to_vec(),
                    grid,
                    grid_weights,
                )
            } else {
                NurbsSurface::new(
                    surface.degree_u(),
                    surface.degree_v(),
                    surface.knots_u().to_vec(),
                    first.knots().to_vec(),
                    grid,
                    grid_weights,
                )
            };
            Ok(surface?)
        };
    Ok((part(|h| &h.0)?, part(|h| &h.1)?))
}

/// An edge cut in two, and its two pieces.
pub type Cut = (EdgeId, [EdgeId; 2]);

/// Where a point lies on a face's outer wire.
enum Foot {
    /// At a vertex of the wire.
    Vertex(VertexId),
    /// Inside a line edge of the wire.
    Line(EdgeId),
    /// Inside a B-spline edge of the wire, at a parameter of its curve, and
    /// the curve's point there.
    Spline(EdgeId, f64, Point3),
}

impl Foot {
    /// The edge the point lies inside, if it is at no vertex.
    const fn edge(&self) -> Option<EdgeId> {
        match self {
            Self::Vertex(_) => None,
            Self::Line(edge) | Self::Spline(edge, _, _) => Some(*edge),
        }
    }
}

/// Where `point` lies on `face`'s outer wire: at a vertex, or inside a line
/// or B-spline edge. `None` when it is on neither.
fn foot_on_wire(topo: &Topology, face: FaceId, point: Point3) -> Result<Option<Foot>, BlendError> {
    let edges = topo.wire(topo.face(face)?.outer_wire())?.edges().to_vec();
    let tol = on_wire_tolerance(topo, &edges, point)?;
    for oe in &edges {
        let edge = topo.edge(oe.edge())?;
        for vertex in [edge.start(), edge.end()] {
            if (topo.vertex(vertex)?.point() - point).length() <= tol {
                return Ok(Some(Foot::Vertex(vertex)));
            }
        }
    }
    for oe in &edges {
        let edge = topo.edge(oe.edge())?;
        let (a, b) = (
            topo.vertex(edge.start())?.point(),
            topo.vertex(edge.end())?.point(),
        );
        match edge.curve() {
            EdgeCurve::Line => {
                let chord = b - a;
                let t = (point - a).dot(chord) / chord.dot(chord);
                if t > 0.0 && t < 1.0 && (a + chord * t - point).length() <= tol {
                    return Ok(Some(Foot::Line(oe.edge())));
                }
            }
            EdgeCurve::NurbsCurve(nurbs) => {
                let hit = project_point_to_curve(nurbs, point, ON)?;
                // The edge's own span of its curve, which may run against
                // the curve or use a part of it only.
                let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
                let (lo, hi) = (t0.min(t1), t0.max(t1));
                let margin = 1e-9 * (hi - lo);
                if hit.distance <= tol && hit.parameter > lo + margin && hit.parameter < hi - margin
                {
                    return Ok(Some(Foot::Spline(oe.edge(), hit.parameter, hit.point)));
                }
            }
            EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => {}
        }
    }
    Ok(None)
}

/// The vertex at `foot`, `point` on a wire, splitting the edge it lies
/// inside (the edge cut is returned too).
fn vertex_at_foot(
    topo: &mut Topology,
    scope: &SplitScope,
    foot: Foot,
    point: Point3,
) -> Result<(VertexId, Option<Cut>), BlendError> {
    let (edge, vertex, (one, two)) = match foot {
        Foot::Vertex(vertex) => return Ok((vertex, None)),
        Foot::Line(edge) => {
            let vertex = topo.add_vertex(Vertex::new(point, ON));
            let pieces =
                trimmer::split_edge_at(topo, scope, &OrientedEdge::new(edge, true), vertex)?;
            (edge, vertex, pieces)
        }
        Foot::Spline(edge, parameter, at) => {
            let data = topo.edge(edge)?;
            let (a, b) = (
                topo.vertex(data.start())?.point(),
                topo.vertex(data.end())?.point(),
            );
            let curve = data.curve().clone();
            let (t0, t1) = curve.domain_with_endpoints(a, b);
            let (EdgeCurve::NurbsCurve(left), EdgeCurve::NurbsCurve(right)) = (
                trimmer::edge_curve_for_span(&curve, t0, parameter)?,
                trimmer::edge_curve_for_span(&curve, parameter, t1)?,
            ) else {
                return Err(BlendError::PlanningFailure {
                    reason: format!("edge {edge:?} is no longer a B-spline"),
                });
            };
            let vertex = topo.add_vertex(Vertex::new(at, ON));
            let pieces = trimmer::split_edge_at_with_curves(
                topo,
                scope,
                &OrientedEdge::new(edge, true),
                vertex,
                left,
                right,
            )?;
            (edge, vertex, pieces)
        }
    };
    Ok((vertex, Some((edge, [one.edge(), two.edge()]))))
}

/// The vertex of `face`'s outer wire at `point`, splitting the line or
/// B-spline edge of the wire it lies on there when it is no vertex yet (the
/// edge cut is returned too).
pub fn vertex_on_wire(
    topo: &mut Topology,
    scope: &SplitScope,
    face: FaceId,
    point: Point3,
) -> Result<Option<(VertexId, Option<Cut>)>, BlendError> {
    let Some(foot) = foot_on_wire(topo, face, point)? else {
        return Ok(None);
    };
    vertex_at_foot(topo, scope, foot, point).map(Some)
}

/// How far `point` may lie from a vertex or an edge of a wire and still be
/// on it: a share of the wire's size, which does not change where the part
/// lies, and the rounding error of a point as far from the origin.
fn on_wire_tolerance(
    topo: &Topology,
    edges: &[OrientedEdge],
    point: Point3,
) -> Result<f64, BlendError> {
    let mut along = Vec::with_capacity(5 * edges.len());
    for oe in edges {
        let edge = topo.edge(oe.edge())?;
        let (a, b) = (
            topo.vertex(edge.start())?.point(),
            topo.vertex(edge.end())?.point(),
        );
        let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
        along.extend((0..=4).map(|k| {
            edge.curve()
                .evaluate_with_endpoints((t1 - t0).madd(f64::from(k) / 4.0, t0), a, b)
        }));
    }
    let size = brepkit_math::aabb::Aabb3::try_from_points(along)
        .map_or(0.0, |aabb| (aabb.max - aabb.min).length());
    Ok(tolerance(size, point))
}

/// How far a point at `point` on a part of size `size` may lie from another
/// and be at it: ten times [`ON`] of one more than the size, which does not
/// change where the part lies, and the rounding error of a point as far
/// from the origin.
#[must_use]
pub fn tolerance(size: f64, point: Point3) -> f64 {
    let far = point.x().abs().max(point.y().abs()).max(point.z().abs());
    (10.0 * ON).madd(1.0 + size, ROUNDING * far)
}

/// Cut `face` in two along a straight edge between `from` and `to`, two
/// vertices its outer wire passes once each. The face keeps the run from
/// `from` to `to`, a new face on the same surface takes the run back, and the
/// solid's outer shell takes both.
fn cut_face(
    topo: &mut Topology,
    solid: SolidId,
    face: FaceId,
    from: VertexId,
    to: VertexId,
    (whole, rim_along_u, at): (&NurbsSurface, bool, f64),
    (before, after): (NurbsSurface, NurbsSurface),
) -> Result<bool, BlendError> {
    let data = topo.face(face)?.clone();
    let edges = topo.wire(data.outer_wire())?.edges().to_vec();
    let mut ends = Vec::with_capacity(edges.len());
    for oe in &edges {
        let edge = topo.edge(oe.edge())?;
        ends.push(if oe.is_forward() {
            edge.end()
        } else {
            edge.start()
        });
    }
    if ends.iter().filter(|&&v| v == from).count() != 1
        || ends.iter().filter(|&&v| v == to).count() != 1
    {
        return Ok(false);
    }
    let (Some(p), Some(q)) = (
        ends.iter().position(|&v| v == from),
        ends.iter().position(|&v| v == to),
    ) else {
        return Ok(false);
    };
    let count = edges.len();
    // The wire's edges after the one ending at `after`, up to the one ending
    // at `until`.
    let run = |after: usize, until: usize| {
        let mut run = Vec::new();
        let mut i = (after + 1) % count;
        loop {
            run.push(edges[i]);
            if i == until {
                break;
            }
            i = (i + 1) % count;
        }
        run
    };
    let cut = topo.add_edge(Edge::new(from, to, EdgeCurve::Line));
    let mut kept = run(p, q);
    kept.push(OrientedEdge::new(cut, false));
    let mut other = run(q, p);
    other.push(OrientedEdge::new(cut, true));
    // The kept run starts along the rim from `from`: the middle of its first
    // edge tells which side of the ruling it lies on.
    let first = topo.edge(edges[(p + 1) % count].edge())?;
    let (a, b) = (
        topo.vertex(first.start())?.point(),
        topo.vertex(first.end())?.point(),
    );
    let (t0, t1) = first.curve().domain_with_endpoints(a, b);
    let middle = first
        .curve()
        .evaluate_with_endpoints((t1 - t0).madd(0.5, t0), a, b);
    let Some((u, v)) = FaceSurface::Nurbs(whole.clone()).project_point(middle) else {
        return Ok(false);
    };
    let kept_before = (if rim_along_u { u } else { v }) < at;
    let (kept_surface, other_surface) = if kept_before {
        (before, after)
    } else {
        (after, before)
    };
    let kept_wire = topo.add_wire(Wire::new(kept, true)?);
    let other_wire = topo.add_wire(Wire::new(other, true)?);
    topo.face_mut(face)?.set_outer_wire(kept_wire);
    topo.face_mut(face)?
        .set_surface(FaceSurface::Nurbs(kept_surface));
    // Its pcurves were read on the whole wall, and one on its half need not
    // lie on it (a seam's, on the side the half does not reach).
    topo.pcurves_mut()
        .remove_faces(&std::iter::once(face).collect());
    let other_surface = FaceSurface::Nurbs(other_surface);
    let new_face = if data.is_reversed() {
        Face::new_reversed(other_wire, Vec::new(), other_surface)
    } else {
        Face::new(other_wire, Vec::new(), other_surface)
    };
    let new_face = topo.add_face(new_face);
    let shell_id = topo.solid(solid)?.outer_shell();
    let mut faces = topo.shell(shell_id)?.faces().to_vec();
    faces.push(new_face);
    *topo.shell_mut(shell_id)? = Shell::new(faces)?;
    Ok(true)
}

/// Cut each picked closed B-spline rim whose ends meet at an angle past
/// [`KINK`] in two halves at its middle, and its B-spline wall (a face
/// without holes, ruled straight across the rim) along the ruling from
/// there; the halves are picked in the rim's place. A rim with no such wall
/// is left whole, and so is a rim under a radius law that is not constant
/// (each half takes the whole law, so the law would start again halfway
/// round), or whose ruling would cut such a rim.
///
/// Returns each pick it cut, with the pieces picked in its place.
///
/// # Errors
///
/// Returns [`BlendError`] if a topology lookup or a curve's split fails.
#[allow(clippy::redundant_pub_crate)]
pub(crate) fn split_kinked_rims(
    topo: &mut Topology,
    scope: &SplitScope,
    solid: SolidId,
    edge_sets: &mut [(Vec<EdgeId>, RadiusLaw)],
) -> Result<Pieces, BlendError> {
    let picks: Vec<EdgeId> = edge_sets
        .iter()
        .flat_map(|(e, _)| e.iter().copied())
        .collect();
    let varied: std::collections::HashSet<EdgeId> = edge_sets
        .iter()
        .filter(|(_, law)| !matches!(law, RadiusLaw::Constant(_)))
        .flat_map(|(e, _)| e.iter().copied())
        .collect();
    // Each edge cut, by its pieces; a ruling cut across a wall from one rim
    // may cut another picked rim.
    let mut cuts = std::collections::HashMap::<EdgeId, [EdgeId; 2]>::new();
    for edge in picks {
        if cuts.contains_key(&edge) || varied.contains(&edge) {
            continue;
        }
        let made = split_kinked_rim(topo, scope, solid, edge, &varied)?;
        if !made.is_empty() {
            log::debug!("kinked closed rim {edge:?} rounded as two halves");
        }
        cuts.extend(made);
    }
    let pieces_of = |edge: EdgeId| {
        let mut pieces = Vec::new();
        let mut stack = vec![edge];
        while let Some(edge) = stack.pop() {
            match cuts.get(&edge) {
                Some(&[first, second]) => {
                    stack.push(second);
                    stack.push(first);
                }
                None => pieces.push(edge),
            }
        }
        pieces
    };
    let mut pieces: Pieces = Vec::new();
    for (edges, _) in edge_sets.iter_mut() {
        let mut picked = Vec::with_capacity(edges.len() + 2);
        for &edge in edges.iter() {
            let parts = pieces_of(edge);
            if parts != [edge] && !pieces.iter().any(|(pick, _)| *pick == edge) {
                pieces.push((edge, parts.clone()));
            }
            picked.extend(parts);
        }
        *edges = picked;
    }
    Ok(pieces)
}

/// Each pick a pre-pass cut, and the pieces picked in its place.
pub type Pieces = Vec<(EdgeId, Vec<EdgeId>)>;

/// The pick that `edge` is a piece of in `pieces`, or `edge` where it is no
/// piece.
fn pick_of(edge: EdgeId, pieces: &[(EdgeId, Vec<EdgeId>)]) -> EdgeId {
    pieces
        .iter()
        .find(|(_, parts)| parts.contains(&edge))
        .map_or(edge, |(pick, _)| *pick)
}

/// `error` with the edge it names told as the pick that edge is a piece of
/// in `pieces`: the pieces are gone once the input is put back.
#[must_use]
pub fn error_by_pick(error: BlendError, pieces: &[(EdgeId, Vec<EdgeId>)]) -> BlendError {
    match error {
        BlendError::StartSolutionFailure { edge, t } => BlendError::StartSolutionFailure {
            edge: pick_of(edge, pieces),
            t,
        },
        BlendError::WalkingFailure { edge, t, residual } => BlendError::WalkingFailure {
            edge: pick_of(edge, pieces),
            t,
            residual,
        },
        BlendError::RadiusTooLarge { edge, max_radius } => BlendError::RadiusTooLarge {
            edge: pick_of(edge, pieces),
            max_radius,
        },
        other => other,
    }
}

/// `result`, built from the pieces of the picks in `pieces`, told in the
/// picks: a pick is rounded when each of its pieces is, and fails with the
/// first of its pieces that fails, its error told in the picks too.
#[must_use]
pub fn report_by_pick(result: BlendResult, pieces: &[(EdgeId, Vec<EdgeId>)]) -> BlendResult {
    if pieces.is_empty() {
        return result;
    }
    let BlendResult {
        solid,
        succeeded,
        failed,
        mut is_partial,
    } = result;
    let mut failed_picks: Vec<(EdgeId, BlendError)> = Vec::with_capacity(failed.len());
    for (edge, error) in failed {
        let pick = pick_of(edge, pieces);
        if !failed_picks.iter().any(|(e, _)| *e == pick) {
            failed_picks.push((pick, error_by_pick(error, pieces)));
        }
    }
    let mut succeeded_picks = Vec::with_capacity(succeeded.len());
    for &edge in &succeeded {
        let pick = pick_of(edge, pieces);
        if succeeded_picks.contains(&pick) || failed_picks.iter().any(|(e, _)| *e == pick) {
            continue;
        }
        let whole = pieces
            .iter()
            .find(|(p, _)| *p == pick)
            .is_none_or(|(_, parts)| parts.iter().all(|part| succeeded.contains(part)));
        if whole {
            succeeded_picks.push(pick);
        } else {
            is_partial = true;
            failed_picks.push((
                pick,
                BlendError::PlanningFailure {
                    reason: format!("edge {pick:?} was rounded in part only"),
                },
            ));
        }
    }
    BlendResult {
        solid,
        succeeded: succeeded_picks,
        failed: failed_picks,
        is_partial,
    }
}

/// [`split_kinked_rims`] for one edge: the edges it cut (the rim, and the
/// edge across the wall the ruling ends on, if that was no vertex yet). A
/// ruling that ends inside an edge of `varied` leaves the rim whole.
fn split_kinked_rim(
    topo: &mut Topology,
    scope: &SplitScope,
    solid: SolidId,
    edge: EdgeId,
    varied: &std::collections::HashSet<EdgeId>,
) -> Result<Vec<Cut>, BlendError> {
    if !closure_kink(topo, edge).is_some_and(|kink| kink > KINK) {
        return Ok(Vec::new());
    }
    let EdgeCurve::NurbsCurve(nurbs) = topo.edge(edge)?.curve().clone() else {
        return Ok(Vec::new());
    };
    let walls: Vec<FaceId> = faces_using(topo, solid, edge)?
        .into_iter()
        .filter(|&f| {
            topo.face(f).is_ok_and(|f| {
                matches!(f.surface(), FaceSurface::Nurbs(_)) && f.inner_wires().is_empty()
            })
        })
        .collect();
    let [wall] = walls[..] else {
        return Ok(Vec::new());
    };
    let (u0, u1) = nurbs.domain();
    let middle = (u1 - u0).madd(0.5, u0);
    let point = nurbs.evaluate(middle);
    let along = nurbs.evaluate((u1 - u0).madd(0.25, u0));
    let Some(Ruling {
        far,
        rim_along_u,
        at,
    }) = ruling(topo.face(wall)?.surface(), point, along)
    else {
        return Ok(Vec::new());
    };
    if (far - point).length() <= ON {
        return Ok(Vec::new());
    }
    let FaceSurface::Nurbs(surface) = topo.face(wall)?.surface().clone() else {
        return Ok(Vec::new());
    };
    let Ok((before, after)) = split_surface(&surface, rim_along_u, at) else {
        return Ok(Vec::new());
    };
    // The ruling must end at a vertex the wall's wire passes once, as the
    // cut below needs, or inside an edge the cut can split there.
    let Some(foot) = foot_on_wire(topo, wall, far)? else {
        log::debug!("the ruling across the wall of kinked rim {edge:?} ends off its wire");
        return Ok(Vec::new());
    };
    match foot {
        Foot::Vertex(vertex) if wire_passes(topo, wall, vertex)? != 1 => return Ok(Vec::new()),
        _ if foot
            .edge()
            .is_some_and(|across| across == edge || varied.contains(&across)) =>
        {
            return Ok(Vec::new());
        }
        _ => {}
    }
    let made = topo.transaction(|topo| -> Result<Vec<Cut>, BlendError> {
        let (left, right) = curve_split(&nurbs, middle)?;
        let vertex = topo.add_vertex(Vertex::new(point, ON));
        let (first, second) = trimmer::split_edge_at_with_curves(
            topo,
            scope,
            &OrientedEdge::new(edge, true),
            vertex,
            left,
            right,
        )?;
        let (far_vertex, far_cut) = vertex_at_foot(topo, scope, foot, far)?;
        if !cut_face(
            topo,
            solid,
            wall,
            vertex,
            far_vertex,
            (&surface, rim_along_u, at),
            (before, after),
        )? {
            return Err(BlendError::PlanningFailure {
                reason: format!("the wall of kinked rim {edge:?} cannot be cut along its ruling"),
            });
        }
        Ok(std::iter::once((edge, [first.edge(), second.edge()]))
            .chain(far_cut)
            .collect())
    });
    match made {
        Err(BlendError::PlanningFailure { reason }) => {
            log::debug!("{reason}: the rim is left whole");
            Ok(Vec::new())
        }
        made => made,
    }
}

/// How many times `face`'s outer wire passes `vertex`.
fn wire_passes(topo: &Topology, face: FaceId, vertex: VertexId) -> Result<usize, BlendError> {
    let mut passes = 0;
    for oe in topo.wire(topo.face(face)?.outer_wire())?.edges() {
        let edge = topo.edge(oe.edge())?;
        let end = if oe.is_forward() {
            edge.end()
        } else {
            edge.start()
        };
        passes += usize::from(end == vertex);
    }
    Ok(passes)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use std::f64::consts::FRAC_1_SQRT_2;

    use brepkit_math::curves::Circle3D;
    use brepkit_math::vec::Vec3;
    use brepkit_topology::solid::Solid;

    use super::*;

    const HEIGHT: f64 = 4.0;

    /// The B-spline of the ellipse at height `z` with semi-axes `a` along x
    /// and `b` along y, its end control point moved `push` along x.
    fn ellipse(a: f64, b: f64, push: f64, z: f64) -> NurbsCurve {
        let corners = [
            (1.0, 0.0),
            (1.0, 1.0),
            (0.0, 1.0),
            (-1.0, 1.0),
            (-1.0, 0.0),
            (-1.0, -1.0),
            (0.0, -1.0),
            (1.0, -1.0),
            (1.0, 0.0),
        ];
        let mut points: Vec<Point3> = corners
            .iter()
            .map(|&(x, y)| Point3::new(a * x, b * y, z))
            .collect();
        for index in [0, 8] {
            points[index] = Point3::new(a + push, 0.0, z);
        }
        let weights = (0..9)
            .map(|k| if k % 2 == 0 { 1.0 } else { FRAC_1_SQRT_2 })
            .collect();
        let knots = vec![
            0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
        ];
        NurbsCurve::new(2, knots, points, weights).unwrap()
    }

    /// The slab between the closed curve `floor` at z = 0 and `lid` at
    /// `HEIGHT`, its wall ruled between them; `lid_edge` is the lid's rim.
    /// The slab, and its floor's and its lid's rims.
    fn slab(
        topo: &mut Topology,
        floor: &NurbsCurve,
        lid: &NurbsCurve,
        lid_edge: EdgeCurve,
    ) -> (SolidId, EdgeId, EdgeId) {
        let wall_surface = NurbsSurface::new(
            2,
            1,
            floor.knots().to_vec(),
            vec![0.0, 0.0, 1.0, 1.0],
            floor
                .control_points()
                .iter()
                .zip(lid.control_points())
                .map(|(&p, &q)| vec![p, q])
                .collect(),
            floor.weights().iter().map(|&w| vec![w, w]).collect(),
        )
        .unwrap();
        let vb = topo.add_vertex(Vertex::new(floor.control_points()[0], 1e-7));
        let vt = topo.add_vertex(Vertex::new(lid.control_points()[0], 1e-7));
        let bottom = topo.add_edge(Edge::new(vb, vb, EdgeCurve::NurbsCurve(floor.clone())));
        let top = topo.add_edge(Edge::new(vt, vt, lid_edge));
        let seam = topo.add_edge(Edge::new(vb, vt, EdgeCurve::Line));
        let mut wire = |edges: &[(EdgeId, bool)]| {
            let edges = edges
                .iter()
                .map(|&(e, forward)| OrientedEdge::new(e, forward))
                .collect();
            topo.add_wire(Wire::new(edges, true).unwrap())
        };
        let wall_wire = wire(&[(bottom, true), (seam, true), (top, false), (seam, false)]);
        let floor_wire = wire(&[(bottom, false)]);
        let lid_wire = wire(&[(top, true)]);
        let wall = topo.add_face(Face::new(
            wall_wire,
            Vec::new(),
            FaceSurface::Nurbs(wall_surface),
        ));
        let floor_face = topo.add_face(Face::new(
            floor_wire,
            Vec::new(),
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, -1.0),
                d: 0.0,
            },
        ));
        let lid_face = topo.add_face(Face::new(
            lid_wire,
            Vec::new(),
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: HEIGHT,
            },
        ));
        let shell = topo.add_shell(Shell::new(vec![wall, floor_face, lid_face]).unwrap());
        (topo.add_solid(Solid::new(shell, Vec::new())), bottom, top)
    }

    /// An 8 by 5 slab whose outline meets itself at a tip, its wall ruled
    /// straight up.
    fn upright_slab(topo: &mut Topology) -> (SolidId, EdgeId, EdgeId) {
        let lid = ellipse(8.0, 5.0, 0.4, HEIGHT);
        slab(
            topo,
            &ellipse(8.0, 5.0, 0.4, 0.0),
            &lid,
            EdgeCurve::NurbsCurve(lid.clone()),
        )
    }

    fn face_count(topo: &Topology, solid: SolidId) -> usize {
        let shell = topo.solid(solid).unwrap().outer_shell();
        topo.shell(shell).unwrap().faces().len()
    }

    /// The ruling from the middle of the floor's rim ends on the lid's circle,
    /// an edge the wall cannot be cut at: the rim is left whole and nothing
    /// is changed.
    #[test]
    fn a_ruling_that_ends_on_a_circle_leaves_the_rim_whole() {
        let mut topo = Topology::new();
        let circle = Circle3D::new_with_ref(
            Point3::new(0.0, 0.0, HEIGHT),
            Vec3::new(0.0, 0.0, 1.0),
            5.0,
            Vec3::new(1.0, 0.0, 0.0),
        )
        .unwrap();
        let (solid, bottom, _) = slab(
            &mut topo,
            &ellipse(8.0, 5.0, 0.4, 0.0),
            &ellipse(5.0, 5.0, 0.0, HEIGHT),
            EdgeCurve::Circle(circle),
        );
        let (edges, faces) = (topo.num_edges(), face_count(&topo, solid));
        let scope = SplitScope::of_solid(&topo, solid).unwrap();
        let mut sets = vec![(vec![bottom], RadiusLaw::Constant(0.5))];
        let pieces = split_kinked_rims(&mut topo, &scope, solid, &mut sets).unwrap();
        assert!(pieces.is_empty());
        assert_eq!(sets[0].0, vec![bottom]);
        assert_eq!((topo.num_edges(), face_count(&topo, solid)), (edges, faces));
    }

    /// Each half of a cut rim takes the whole law, so a ramp would start
    /// again halfway round. A rim under a law that is not constant is left
    /// whole, and so is a rim whose ruling would cut such a rim.
    #[test]
    fn a_rim_under_a_law_that_is_not_constant_is_left_whole() {
        let ramp = || RadiusLaw::Linear {
            start: 0.5,
            end: 1.0,
        };
        for both in [false, true] {
            let mut topo = Topology::new();
            let (solid, bottom, top) = upright_slab(&mut topo);
            let scope = SplitScope::of_solid(&topo, solid).unwrap();
            let mut sets = vec![(vec![top], ramp())];
            if both {
                sets.insert(0, (vec![bottom], RadiusLaw::Constant(0.5)));
            }
            let pieces = split_kinked_rims(&mut topo, &scope, solid, &mut sets).unwrap();
            assert!(pieces.is_empty(), "both rims {both}: {pieces:?}");
            assert_eq!(sets.last().unwrap().0, vec![top], "both rims {both}");
            assert_eq!(face_count(&topo, solid), 3, "both rims {both}");
        }
        let mut topo = Topology::new();
        let (solid, _, top) = upright_slab(&mut topo);
        let scope = SplitScope::of_solid(&topo, solid).unwrap();
        let mut sets = vec![(vec![top], RadiusLaw::Constant(0.5))];
        let pieces = split_kinked_rims(&mut topo, &scope, solid, &mut sets).unwrap();
        assert_eq!(pieces.len(), 1);
        assert_eq!(sets[0].0.len(), 2);
        assert_eq!(face_count(&topo, solid), 4);
    }

    /// How the lid's second edge holds its piece of the lid's curve.
    #[derive(Clone, Copy)]
    enum Carrier {
        /// Its own piece, run against the curve: the edge starts where the
        /// piece ends.
        Reversed,
        /// The curve from `from` on, of which it uses the part past its
        /// start.
        Longer(f64),
    }

    /// The upright slab with its lid's rim in two edges cut `cut` of the way
    /// round: the first from the seam to the cut, the second from the cut on
    /// round to the seam, held as `carrier` says. The slab, its floor's rim,
    /// and the lid's two edges.
    fn slab_with_lid_in_two(
        topo: &mut Topology,
        cut: f64,
        carrier: Carrier,
    ) -> (SolidId, EdgeId, EdgeId, EdgeId) {
        let floor = ellipse(8.0, 5.0, 0.4, 0.0);
        let lid = ellipse(8.0, 5.0, 0.4, HEIGHT);
        let wall_surface = NurbsSurface::new(
            2,
            1,
            floor.knots().to_vec(),
            vec![0.0, 0.0, 1.0, 1.0],
            floor
                .control_points()
                .iter()
                .zip(lid.control_points())
                .map(|(&p, &q)| vec![p, q])
                .collect(),
            floor.weights().iter().map(|&w| vec![w, w]).collect(),
        )
        .unwrap();
        let (first, second) = curve_split(&lid, cut).unwrap();
        let vb = topo.add_vertex(Vertex::new(floor.control_points()[0], 1e-7));
        let vt = topo.add_vertex(Vertex::new(lid.control_points()[0], 1e-7));
        let vc = topo.add_vertex(Vertex::new(lid.evaluate(cut), 1e-7));
        let bottom = topo.add_edge(Edge::new(vb, vb, EdgeCurve::NurbsCurve(floor)));
        let seam = topo.add_edge(Edge::new(vb, vt, EdgeCurve::Line));
        let top_a = topo.add_edge(Edge::new(vt, vc, EdgeCurve::NurbsCurve(first)));
        let (top_b, forward) = match carrier {
            Carrier::Reversed => (
                topo.add_edge(Edge::new(vt, vc, EdgeCurve::NurbsCurve(second))),
                false,
            ),
            Carrier::Longer(from) => (
                topo.add_edge(Edge::new(
                    vc,
                    vt,
                    EdgeCurve::NurbsCurve(curve_split(&lid, from).unwrap().1),
                )),
                true,
            ),
        };
        let mut wire = |edges: &[(EdgeId, bool)]| {
            let edges = edges
                .iter()
                .map(|&(e, forward)| OrientedEdge::new(e, forward))
                .collect();
            topo.add_wire(Wire::new(edges, true).unwrap())
        };
        let wall_wire = wire(&[
            (bottom, true),
            (seam, true),
            (top_b, !forward),
            (top_a, false),
            (seam, false),
        ]);
        let floor_wire = wire(&[(bottom, false)]);
        let lid_wire = wire(&[(top_a, true), (top_b, forward)]);
        let wall = topo.add_face(Face::new(
            wall_wire,
            Vec::new(),
            FaceSurface::Nurbs(wall_surface),
        ));
        let floor_face = topo.add_face(Face::new(
            floor_wire,
            Vec::new(),
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, -1.0),
                d: 0.0,
            },
        ));
        let lid_face = topo.add_face(Face::new(
            lid_wire,
            Vec::new(),
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: HEIGHT,
            },
        ));
        let shell = topo.add_shell(Shell::new(vec![wall, floor_face, lid_face]).unwrap());
        (
            topo.add_solid(Solid::new(shell, Vec::new())),
            bottom,
            top_a,
            top_b,
        )
    }

    /// Each edge of `solid`'s faces reads its curve from its start vertex to
    /// its end vertex, and bounds two of its faces.
    fn assert_edges_hold(topo: &Topology, solid: SolidId) {
        let mut uses = std::collections::HashMap::<EdgeId, usize>::new();
        let shell = topo.solid(solid).unwrap().outer_shell();
        for &face in topo.shell(shell).unwrap().faces() {
            let wire = topo.wire(topo.face(face).unwrap().outer_wire()).unwrap();
            for oe in wire.edges() {
                *uses.entry(oe.edge()).or_default() += 1;
                let edge = topo.edge(oe.edge()).unwrap();
                let (a, b) = (
                    topo.vertex(edge.start()).unwrap().point(),
                    topo.vertex(edge.end()).unwrap().point(),
                );
                let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
                for (t, end) in [(t0, a), (t1, b)] {
                    let at = edge.curve().evaluate_with_endpoints(t, a, b);
                    assert!(
                        (at - end).length() < 1e-6,
                        "edge {:?} reads its curve from {at:?}, not its vertex {end:?}",
                        oe.edge()
                    );
                }
            }
        }
        assert!(uses.values().all(|&n| n == 2), "{uses:?}");
    }

    /// The lid's second edge uses its curve from the cut on, and the curve
    /// runs back past the cut to where the ruling from the floor's middle
    /// ends: that end is on the first edge, which is cut there.
    #[test]
    fn a_ruling_ending_on_a_part_of_a_curve_its_edge_does_not_use_cuts_the_edge_that_uses_it() {
        let mut topo = Topology::new();
        let (solid, bottom, top_a, top_b) =
            slab_with_lid_in_two(&mut topo, 0.6, Carrier::Longer(0.4));
        assert_edges_hold(&topo, solid);
        let scope = SplitScope::of_solid(&topo, solid).unwrap();
        let mut sets = vec![(vec![bottom], RadiusLaw::Constant(0.5))];
        let pieces = split_kinked_rims(&mut topo, &scope, solid, &mut sets).unwrap();
        assert_eq!(pieces.len(), 1);
        assert_eq!(sets[0].0.len(), 2);
        assert_eq!(face_count(&topo, solid), 4);
        assert_edges_hold(&topo, solid);
        let shell = topo.solid(solid).unwrap().outer_shell();
        let lid_uses = |edge: EdgeId| {
            topo.shell(shell).unwrap().faces().iter().any(|&f| {
                let face = topo.face(f).unwrap();
                matches!(face.surface(), FaceSurface::Plane { normal, .. } if normal.z() > 0.5)
                    && topo
                        .wire(face.outer_wire())
                        .unwrap()
                        .edges()
                        .iter()
                        .any(|oe| oe.edge() == edge)
            })
        };
        assert!(lid_uses(top_b), "the second edge was cut");
        assert!(!lid_uses(top_a), "the first edge was not cut");
    }

    /// The lid's second edge runs against its curve, and the ruling from the
    /// floor's middle ends inside it: its two pieces each run from their
    /// start vertex to their end vertex.
    #[test]
    fn a_ruling_ending_on_an_edge_run_against_its_curve_cuts_it_its_own_way() {
        let mut topo = Topology::new();
        let (solid, bottom, _, _) = slab_with_lid_in_two(&mut topo, 0.3, Carrier::Reversed);
        assert_edges_hold(&topo, solid);
        let scope = SplitScope::of_solid(&topo, solid).unwrap();
        let mut sets = vec![(vec![bottom], RadiusLaw::Constant(0.5))];
        let pieces = split_kinked_rims(&mut topo, &scope, solid, &mut sets).unwrap();
        assert_eq!(pieces.len(), 1);
        assert_eq!(face_count(&topo, solid), 4);
        assert_edges_hold(&topo, solid);
    }

    /// A result built from a pick's pieces names the pick, in its lists and
    /// in the errors they hold, and so does an error out of the build; an
    /// edge that is no piece keeps its name.
    #[test]
    fn a_result_and_its_errors_name_the_pick_not_its_pieces() {
        let mut topo = Topology::new();
        let (solid, _, _) = upright_slab(&mut topo);
        let v = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 0.0), 1e-7));
        let w = topo.add_vertex(Vertex::new(Point3::new(1.0, 0.0, 0.0), 1e-7));
        let [pick, first, second, other] =
            [(); 4].map(|()| topo.add_edge(Edge::new(v, w, EdgeCurve::Line)));
        let pieces = vec![(pick, vec![first, second])];
        let result = BlendResult {
            solid,
            succeeded: vec![other, second],
            failed: vec![(
                first,
                BlendError::StartSolutionFailure {
                    edge: first,
                    t: 0.25,
                },
            )],
            is_partial: true,
        };
        let told = report_by_pick(result, &pieces);
        assert_eq!(told.succeeded, vec![other]);
        let [(edge, error)] = &told.failed[..] else {
            panic!("{:?}", told.failed);
        };
        assert_eq!(*edge, pick);
        assert!(
            matches!(error, BlendError::StartSolutionFailure { edge, .. } if *edge == pick),
            "{error:?}"
        );
        let built = |edge| BlendError::WalkingFailure {
            edge,
            t: 0.5,
            residual: 1.0,
        };
        assert!(matches!(
            error_by_pick(built(second), &pieces),
            BlendError::WalkingFailure { edge, .. } if edge == pick
        ));
        assert!(matches!(
            error_by_pick(built(other), &pieces),
            BlendError::WalkingFailure { edge, .. } if edge == other
        ));
    }

    /// Each pcurve on a face of `solid`, of an edge of that face, reads
    /// through the face's surface to its edge's ends.
    fn assert_pcurves_follow_their_edges(topo: &Topology, solid: SolidId) {
        let shell = topo.solid(solid).unwrap().outer_shell();
        for &face in topo.shell(shell).unwrap().faces() {
            let data = topo.face(face).unwrap();
            let edges: Vec<EdgeId> = topo
                .wire(data.outer_wire())
                .unwrap()
                .edges()
                .iter()
                .map(OrientedEdge::edge)
                .collect();
            for (edge, pcurve) in topo.pcurves().pcurves_for_face(face) {
                if !edges.contains(&edge) {
                    continue;
                }
                let ends = topo.edge(edge).unwrap();
                let ends = [ends.start(), ends.end()].map(|v| topo.vertex(v).unwrap().point());
                for t in [pcurve.t_start(), pcurve.t_end()] {
                    let uv = pcurve.evaluate(t);
                    let Some(at) = data.surface().evaluate(uv.x(), uv.y()) else {
                        panic!(
                            "the pcurve of edge {edge:?} on face {face:?} reads off its surface"
                        );
                    };
                    assert!(
                        ends.iter().any(|&end| (at - end).length() < 1e-6),
                        "the pcurve of edge {edge:?} on face {face:?} reads to {at:?}, off its ends {ends:?}"
                    );
                }
            }
        }
    }

    /// The wall holds pcurves of its rims and of its seam, the seam's at
    /// u = 0, before the cut. The half of the wall that keeps the face runs
    /// from the middle round to u = 1, where it meets the seam: a pcurve
    /// read on the whole wall is no pcurve of the half.
    #[test]
    fn a_cut_wall_keeps_no_pcurve_read_on_the_whole_wall() {
        use brepkit_math::curves2d::{Curve2D, Line2D};
        use brepkit_math::vec::{Point2, Vec2};
        use brepkit_topology::pcurve::PCurve;
        let mut topo = Topology::new();
        let (solid, bottom, top) = upright_slab(&mut topo);
        let shell = topo.solid(solid).unwrap().outer_shell();
        let wall = topo.shell(shell).unwrap().faces()[0];
        let seam = topo
            .wire(topo.face(wall).unwrap().outer_wire())
            .unwrap()
            .edges()
            .iter()
            .map(OrientedEdge::edge)
            .find(|&e| matches!(topo.edge(e).unwrap().curve(), EdgeCurve::Line))
            .unwrap();
        let line = |from: (f64, f64), to: (f64, f64)| {
            let chord = Vec2::new(to.0 - from.0, to.1 - from.1);
            PCurve::new(
                Curve2D::Line(Line2D::new(Point2::new(from.0, from.1), chord).unwrap()),
                0.0,
                chord.length(),
            )
        };
        for (edge, pcurve) in [
            (bottom, line((0.0, 0.0), (1.0, 0.0))),
            (top, line((0.0, 1.0), (1.0, 1.0))),
            (seam, line((0.0, 0.0), (0.0, 1.0))),
        ] {
            topo.pcurves_mut().set(edge, wall, pcurve);
        }
        assert_pcurves_follow_their_edges(&topo, solid);
        let scope = SplitScope::of_solid(&topo, solid).unwrap();
        let mut sets = vec![(vec![bottom], RadiusLaw::Constant(0.5))];
        let pieces = split_kinked_rims(&mut topo, &scope, solid, &mut sets).unwrap();
        assert_eq!(pieces.len(), 1);
        assert_eq!(face_count(&topo, solid), 4);
        assert_pcurves_follow_their_edges(&topo, solid);
    }
}
