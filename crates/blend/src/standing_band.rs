//! Bands with a side that stands still, cut into faces along their joins.
//!
//! Where a round passes a tip tighter than its radius, its contact on the
//! plane face crosses itself and the crossing is cut out: across the cut one
//! side of the band stands still at the crossing point while the other runs
//! on along the wall. As one face, a stretch of that band's side is a single
//! point. The face's loop then jumps along the side with no edge to follow,
//! which a reader of the exported solid cannot mend: it takes the stretch for
//! a fault of the curve, or leaves part of the band out.
//!
//! Here such a band becomes three faces: up to the cut, across it, and on
//! from it. They meet in the two arcs that bound the cut. The middle one has
//! three sides, the whole side opposite its arc's far run being the crossing
//! point, as a cone's wall has at its apex.

use brepkit_math::curves2d::{Curve2D, Line2D};
use brepkit_math::madd::Madd;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::{Point2, Point3, Vec2};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::{Face, FaceId, FaceSurface};
use brepkit_topology::pcurve::PCurve;
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::{Vertex, VertexId};
use brepkit_topology::wire::{OrientedEdge, Wire};

use crate::BlendError;

/// How far apart the control points of a side that stands still may lie.
const STILL: f64 = 1e-9;

/// How far off a band's side an edge drawn along it may run.
const ON_SIDE: f64 = 1e-7;

/// Steps an edge is compared with a band's side in.
const ALONG: u32 = 32;

/// An edge and the edges that take its place, each with the stretch of the
/// edge's curve it holds.
type CutEdge = (EdgeId, Pieces);

/// Pieces of an edge, in order along its curve, each with its stretch of it.
type Pieces = Vec<(EdgeId, [f64; 2])>;

/// The stretch of a band across which one of its sides stands still.
#[derive(Debug, Clone, Copy)]
struct Still {
    /// The parameters along the band that bound it.
    from: f64,
    to: f64,
    /// The row of control points that stands still: the first or the last.
    row: usize,
}

/// Cut each band of `solid` with a side that stands still over part of its
/// length into the faces that stretch bounds. Returns how many were cut.
///
/// A band whose sides are not two edges of its loop, each on the band's own
/// boundary row and running past the stretch at both ends, is left whole.
///
/// # Errors
///
/// Returns a [`BlendError`] when the topology cannot be read, or a piece of a
/// band is no valid surface.
pub fn split_standing_bands(topo: &mut Topology, solid: SolidId) -> Result<usize, BlendError> {
    let mut cut = 0;
    for face in solid_faces(topo, solid)? {
        let FaceSurface::Nurbs(surface) = topo.face(face)?.surface() else {
            continue;
        };
        let Some(still) = standing_stretch(surface) else {
            continue;
        };
        if split_band(topo, solid, face, still)? {
            cut += 1;
        }
    }
    Ok(cut)
}

/// The bands of `solid` with a side that stands still over part of them.
///
/// The loop of such a face jumps along that side with no edge to
/// follow: it reads as valid, and its mesh and volume can come out wrong.
///
/// # Errors
///
/// Returns a [`BlendError`] when the topology cannot be read.
pub fn standing_bands(topo: &Topology, solid: SolidId) -> Result<Vec<NurbsSurface>, BlendError> {
    let mut found = Vec::new();
    for face in solid_faces(topo, solid)? {
        if let FaceSurface::Nurbs(surface) = topo.face(face)?.surface()
            && standing_stretch(surface).is_some()
        {
            found.push(surface.clone());
        }
    }
    Ok(found)
}

/// Whether two bands are one surface: the same knots, weights and poles.
#[must_use]
pub fn same(a: &NurbsSurface, b: &NurbsSurface) -> bool {
    a.degree_u() == b.degree_u()
        && a.degree_v() == b.degree_v()
        && a.knots_u() == b.knots_u()
        && a.knots_v() == b.knots_v()
        && a.weights() == b.weights()
        && a.control_points() == b.control_points()
}

/// The places along a clamped knot vector where every curve on it is only
/// continuous, each with the control point it runs through there.
fn joins(knots: &[f64], degree: usize) -> Vec<(f64, usize)> {
    let mut found = Vec::new();
    let Some((&first, &last)) = knots.first().zip(knots.last()) else {
        return found;
    };
    let mut at = 0;
    while at < knots.len() {
        let value = knots[at];
        let end = at + knots[at..].iter().take_while(|&&k| k <= value).count();
        if value > first && value < last && end - at >= degree && end > degree {
            found.push((value, end - 1 - degree));
        }
        at = end;
    }
    found
}

/// The first stretch between two joins across which one side of `surface`
/// stands still and the other does not.
fn standing_stretch(surface: &NurbsSurface) -> Option<Still> {
    let joins = joins(surface.knots_v(), surface.degree_v());
    let rows = surface.control_points();
    let last = rows.len().checked_sub(1)?;
    let stands = |row: usize, a: usize, b: usize| {
        rows[row][a..=b]
            .iter()
            .all(|p| (*p - rows[row][a]).length() <= STILL)
    };
    for pair in joins.windows(2) {
        let [(from, a), (to, b)] = *pair else {
            continue;
        };
        for (row, other) in [(0, last), (last, 0)] {
            if stands(row, a, b) && !stands(other, a, b) {
                return Some(Still { from, to, row });
            }
        }
    }
    None
}

/// The knots and the run of control points of the piece of a clamped spline
/// from `from` to `to`, each its end or one of its joins.
fn piece(
    knots: &[f64],
    degree: usize,
    from: f64,
    to: f64,
) -> Option<(Vec<f64>, std::ops::RangeInclusive<usize>)> {
    let joins = joins(knots, degree);
    let pole = |t: f64, end: usize| {
        joins
            .iter()
            .find(|(value, _)| value.to_bits() == t.to_bits())
            .map_or(end, |&(_, pole)| pole)
    };
    let poles = pole(from, 0)..=pole(to, knots.len().checked_sub(degree + 2)?);
    let mut piece = vec![from; degree + 1];
    piece.extend(knots.iter().copied().filter(|&k| k > from && k < to));
    piece.extend(std::iter::repeat_n(to, degree + 1));
    (piece.len() == poles.clone().count() + degree + 1).then_some((piece, poles))
}

/// The piece of `surface` along its length from `from` to `to`.
fn surface_piece(
    surface: &NurbsSurface,
    from: f64,
    to: f64,
) -> Result<Option<NurbsSurface>, BlendError> {
    let Some((knots, poles)) = piece(surface.knots_v(), surface.degree_v(), from, to) else {
        return Ok(None);
    };
    Ok(Some(NurbsSurface::new(
        surface.degree_u(),
        surface.degree_v(),
        surface.knots_u().to_vec(),
        knots,
        surface
            .control_points()
            .iter()
            .map(|row| row[poles.clone()].to_vec())
            .collect(),
        surface
            .weights()
            .iter()
            .map(|row| row[poles.clone()].to_vec())
            .collect(),
    )?))
}

/// The piece of `curve` from `from` to `to`.
fn curve_piece(curve: &NurbsCurve, from: f64, to: f64) -> Result<Option<NurbsCurve>, BlendError> {
    let Some((knots, poles)) = piece(curve.knots(), curve.degree(), from, to) else {
        return Ok(None);
    };
    Ok(Some(NurbsCurve::new(
        curve.degree(),
        knots,
        curve.control_points()[poles.clone()].to_vec(),
        curve.weights()[poles].to_vec(),
    )?))
}

/// The arc across `surface` at the join at `at`.
fn arc_across(surface: &NurbsSurface, at: f64) -> Result<Option<NurbsCurve>, BlendError> {
    let Some(&(_, pole)) = joins(surface.knots_v(), surface.degree_v())
        .iter()
        .find(|(value, _)| value.to_bits() == at.to_bits())
    else {
        return Ok(None);
    };
    Ok(Some(NurbsCurve::new(
        surface.degree_u(),
        surface.knots_u().to_vec(),
        surface.control_points().iter().map(|r| r[pole]).collect(),
        surface.weights().iter().map(|r| r[pole]).collect(),
    )?))
}

/// The edge of `wire` along `surface`'s boundary row `row`, with its curve,
/// where it is the row's only edge and runs past `still` at both ends. The
/// edge may be cut short of the row's ends; it keeps the row's parameters.
fn side_edge(
    topo: &Topology,
    wire: &[OrientedEdge],
    surface: &NurbsSurface,
    row: usize,
    still: Still,
) -> Result<Option<(EdgeId, NurbsCurve)>, BlendError> {
    let (low, high) = surface.domain_u();
    let u = if row == 0 { low } else { high };
    let (first, last) = surface.domain_v();
    let mut found = None;
    for oe in wire {
        let edge = topo.edge(oe.edge())?;
        let EdgeCurve::NurbsCurve(curve) = edge.curve() else {
            continue;
        };
        let (from, to) = curve.domain();
        let along = from >= first
            && to <= last
            && (0..=ALONG).all(|k| {
                let t = (to - from).madd(f64::from(k) / f64::from(ALONG), from);
                (curve.evaluate(t) - surface.evaluate(u, t)).length() <= ON_SIDE
            });
        if !along {
            continue;
        }
        let (start, end) = (
            topo.vertex(edge.start())?.point(),
            topo.vertex(edge.end())?.point(),
        );
        // Each side is one edge, running the way its curve does.
        let (from, to) = edge.curve().domain_with_endpoints(start, end);
        if found.is_some() || from >= still.from || to <= still.to {
            return Ok(None);
        }
        found = Some((oe.edge(), curve.clone()));
    }
    Ok(found)
}

/// Add the edges that take the place of `edge` cut at `cuts`, each a
/// parameter of its `curve` and the vertex there; the piece between two cuts
/// at one vertex is left out.
fn cut_edge(
    topo: &mut Topology,
    edge: EdgeId,
    curve: &NurbsCurve,
    cuts: [(f64, VertexId); 2],
) -> Result<Option<Pieces>, BlendError> {
    let (start, end, tolerance) = {
        let data = topo.edge(edge)?;
        (data.start(), data.end(), data.tolerance())
    };
    let (first, last) = curve.domain();
    let stops = [(first, start), cuts[0], cuts[1], (last, end)];
    let mut pieces = Vec::with_capacity(3);
    for (k, pair) in stops.windows(2).enumerate() {
        let [(from, a), (to, b)] = *pair else {
            continue;
        };
        if k == 1 && a == b {
            continue;
        }
        let Some(part) = curve_piece(curve, from, to)? else {
            return Ok(None);
        };
        let new = topo.add_edge(Edge::with_tolerance(
            a,
            b,
            EdgeCurve::NurbsCurve(part),
            tolerance,
        ));
        pieces.push((new, [from, to]));
    }
    Ok(Some(pieces))
}

/// `wire` with each edge in `cut` replaced by its pieces.
fn with_pieces(wire: &[OrientedEdge], cut: &[CutEdge]) -> Vec<OrientedEdge> {
    let mut edges = Vec::with_capacity(wire.len() + 4);
    for oe in wire {
        match cut.iter().find(|(edge, _)| *edge == oe.edge()) {
            None => edges.push(*oe),
            Some((_, pieces)) if oe.is_forward() => {
                edges.extend(pieces.iter().map(|&(e, _)| OrientedEdge::new(e, true)));
            }
            Some((_, pieces)) => {
                edges.extend(
                    pieces
                        .iter()
                        .rev()
                        .map(|&(e, _)| OrientedEdge::new(e, false)),
                );
            }
        }
    }
    edges
}

/// Cut the band `face` along the two arcs that bound `still`. Returns whether
/// it was cut.
#[allow(clippy::too_many_lines)]
fn split_band(
    topo: &mut Topology,
    solid: SolidId,
    face: FaceId,
    still: Still,
) -> Result<bool, BlendError> {
    let (surface, reversed, outer) = {
        let data = topo.face(face)?;
        let FaceSurface::Nurbs(surface) = data.surface() else {
            return Ok(false);
        };
        if !data.inner_wires().is_empty() {
            return Ok(false);
        }
        (surface.clone(), data.is_reversed(), data.outer_wire())
    };
    let wire = topo.wire(outer)?.edges().to_vec();
    let other = if still.row == 0 {
        surface.control_points().len() - 1
    } else {
        0
    };
    let Some((near, near_curve)) = side_edge(topo, &wire, &surface, still.row, still)? else {
        return Ok(false);
    };
    let Some((far, far_curve)) = side_edge(topo, &wire, &surface, other, still)? else {
        return Ok(false);
    };
    let (first, last) = surface.domain_v();
    let (Some(before), Some(across), Some(after), Some(arc_from), Some(arc_to)) = (
        surface_piece(&surface, first, still.from)?,
        surface_piece(&surface, still.from, still.to)?,
        surface_piece(&surface, still.to, last)?,
        arc_across(&surface, still.from)?,
        arc_across(&surface, still.to)?,
    ) else {
        return Ok(false);
    };

    let tolerance = topo.vertex(topo.edge(near)?.start())?.tolerance();
    let mut vertex = |point: Point3| -> VertexId { topo.add_vertex(Vertex::new(point, tolerance)) };
    let point = vertex(near_curve.evaluate(still.from));
    let from = vertex(far_curve.evaluate(still.from));
    let to = vertex(far_curve.evaluate(still.to));
    let Some(near_pieces) = cut_edge(
        topo,
        near,
        &near_curve,
        [(still.from, point), (still.to, point)],
    )?
    else {
        return Ok(false);
    };
    let Some(far_pieces) = cut_edge(topo, far, &far_curve, [(still.from, from), (still.to, to)])?
    else {
        return Ok(false);
    };
    // Each arc runs from the surface's first row to its last.
    let mut arc = |curve: NurbsCurve, far: VertexId| {
        let (a, b) = if still.row == 0 {
            (point, far)
        } else {
            (far, point)
        };
        topo.add_edge(Edge::new(a, b, EdgeCurve::NurbsCurve(curve)))
    };
    let (arc_from, arc_to) = (arc(arc_from, from), arc(arc_to, to));
    // An arc walked from the crossing point out to the wall.
    let out = |arc: EdgeId| OrientedEdge::new(arc, still.row == 0);
    let back = |arc: EdgeId| OrientedEdge::new(arc, still.row != 0);
    let middle = far_pieces[1].0;
    let cut = [(near, near_pieces), (far, far_pieces)];

    // The loop from the crossing point round to it again, which the two arcs
    // close off into three.
    let mut ring = with_pieces(&wire, &cut);
    let Some(start) = position_from(topo, &ring, point)? else {
        return Ok(false);
    };
    ring.rotate_left(start);
    let Some(at) = ring.iter().position(|oe| oe.edge() == middle) else {
        return Ok(false);
    };
    // Walked with the far side's curve, the loop reaches the cut's start
    // first, having come round the piece before it.
    let along = ring[at].is_forward();
    let (reached, left) = if along {
        (arc_from, arc_to)
    } else {
        (arc_to, arc_from)
    };
    let mut head = ring[..at].to_vec();
    head.push(back(reached));
    let between = vec![out(reached), ring[at], back(left)];
    let mut tail = vec![out(left)];
    tail.extend_from_slice(&ring[at + 1..]);
    let (head_surface, tail_surface) = if along {
        (before, after)
    } else {
        (after, before)
    };

    let old = topo.pcurves().pcurves_for_face(face);
    let old: Vec<(EdgeId, PCurve)> = old.into_iter().map(|(e, c)| (e, c.clone())).collect();
    let mut faces = Vec::with_capacity(3);
    let (low, high) = surface.domain_u();
    for (edges, piece) in [
        (head, head_surface),
        (between, across),
        (tail, tail_surface),
    ] {
        let own: Vec<EdgeId> = edges.iter().map(OrientedEdge::edge).collect();
        let wire = topo.add_wire(Wire::new(edges, true)?);
        let mut new = Face::new(wire, Vec::new(), FaceSurface::Nurbs(piece));
        new.set_reversed(reversed);
        let new = topo.add_face(new);
        for (edge, pcurve) in &old {
            if own.contains(edge) {
                topo.pcurves_mut().set(*edge, new, pcurve.clone());
            }
        }
        for (arc, at) in [(arc_from, still.from), (arc_to, still.to)] {
            if own.contains(&arc) {
                let line = Line2D::new(Point2::new(0.0, at), Vec2::new(1.0, 0.0))?;
                topo.pcurves_mut()
                    .set(arc, new, PCurve::new(Curve2D::Line(line), low, high));
            }
        }
        for ((_, pieces), row) in cut.iter().zip([still.row, other]) {
            let u = if row == 0 { low } else { high };
            for &(edge, [a, b]) in pieces {
                if own.contains(&edge) {
                    let line = Line2D::new(Point2::new(u, 0.0), Vec2::new(0.0, 1.0))?;
                    topo.pcurves_mut()
                        .set(edge, new, PCurve::new(Curve2D::Line(line), a, b));
                }
            }
        }
        faces.push(new);
    }
    replace_in_solid(topo, solid, face, &faces, &cut)?;
    Ok(true)
}

/// Where in `ring` the edge leaving `vertex` is, if only one does.
fn position_from(
    topo: &Topology,
    ring: &[OrientedEdge],
    vertex: VertexId,
) -> Result<Option<usize>, BlendError> {
    let mut found = None;
    for (k, oe) in ring.iter().enumerate() {
        if oe.oriented_start(topo.edge(oe.edge())?) == vertex {
            if found.is_some() {
                return Ok(None);
            }
            found = Some(k);
        }
    }
    Ok(found)
}

/// Put `faces` in the place of `face` in `solid`, and the pieces of each edge
/// in `cut` in the place of that edge on the other faces that hold it.
fn replace_in_solid(
    topo: &mut Topology,
    solid: SolidId,
    face: FaceId,
    faces: &[FaceId],
    cut: &[CutEdge],
) -> Result<(), BlendError> {
    for beside in solid_faces(topo, solid)? {
        if beside == face {
            continue;
        }
        let (outer, inner) = {
            let data = topo.face(beside)?;
            (data.outer_wire(), data.inner_wires().to_vec())
        };
        for wire in std::iter::once(outer).chain(inner) {
            let edges = topo.wire(wire)?.edges().to_vec();
            if !edges
                .iter()
                .any(|oe| cut.iter().any(|(edge, _)| *edge == oe.edge()))
            {
                continue;
            }
            let closed = topo.wire(wire)?.is_closed();
            *topo.wire_mut(wire)? = Wire::new(with_pieces(&edges, cut), closed)?;
        }
        for (edge, pieces) in cut {
            let Some(old) = topo.pcurves_mut().remove(*edge, beside) else {
                continue;
            };
            // A contact's own curve on its face runs with the contact. One
            // that does not is left to be worked out again.
            let (first, last) = (pieces[0].1[0], pieces[pieces.len() - 1].1[1]);
            if old.t_start().to_bits() != first.to_bits() || old.t_end().to_bits() != last.to_bits()
            {
                continue;
            }
            for &(piece, [from, to]) in pieces {
                topo.pcurves_mut()
                    .set(piece, beside, PCurve::new(old.curve().clone(), from, to));
            }
        }
    }
    let shells = {
        let data = topo.solid(solid)?;
        let mut shells = vec![data.outer_shell()];
        shells.extend_from_slice(data.inner_shells());
        shells
    };
    for shell in shells {
        let old = topo.shell(shell)?.faces().to_vec();
        if old.contains(&face) {
            let new = old
                .iter()
                .flat_map(|&f| if f == face { faces.to_vec() } else { vec![f] })
                .collect();
            *topo.shell_mut(shell)? = Shell::new(new)?;
        }
    }
    Ok(())
}
