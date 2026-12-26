//! Linear extrusion of faces along a direction vector.
//!
//! Supports both planar and NURBS profile faces. For NURBS faces, the
//! extrusion translates all control points, preserving the exact surface
//! representation for both caps.

use brepkit_math::madd::Madd;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::tolerance::Tolerance;

/// Default tessellation deflection for splitting closed edges.
///
/// Used when the operation's public API does not expose a deflection parameter.
/// Matches `DEFAULT_BOOLEAN_DEFLECTION` in `boolean/types.rs`.
pub const DEFAULT_DEFLECTION: f64 = 0.1;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::face::{Face, FaceId, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::vertex::{Vertex, VertexId};
use brepkit_topology::wire::WireId;
use brepkit_topology::wire::{OrientedEdge, Wire};

use crate::dot_normal_point;

/// Data from extruding a single inner wire, needed for creating side faces.
struct InnerWireData {
    positions: Vec<Point3>,
    oriented: Vec<OrientedEdge>,
    edge_ids: Vec<EdgeId>,
    top_edge_ids: Vec<EdgeId>,
    vertical_edge_ids: Vec<EdgeId>,
}

/// Split closed single-edge wires (e.g. a full circle represented as one
/// NURBS edge with start==end) into multiple edges so that downstream
/// extrusion logic can create proper side faces.
///
/// The `deflection` parameter controls the maximum chord-height deviation
/// for circular/elliptical edges. For NURBS curves, the control polygon
/// bounding box is used to estimate the characteristic radius.
///
/// If no splitting is needed, returns the original edges unchanged.
///
/// # Errors
///
/// Returns an error if edge lookup fails.
pub fn maybe_split_closed_wire(
    topo: &mut Topology,
    oriented: &[OrientedEdge],
    tol: f64,
    deflection: f64,
) -> Result<Vec<OrientedEdge>, crate::OperationsError> {
    maybe_split_closed_wire_with(
        topo, oriented, tol, deflection, /*exact_closed=*/ false,
    )
}

/// Internal variant for the basic extrude path, whose side faces are exact
/// sweeps of the edges: a closed circle (or a NURBS recognized as one) passes
/// through whole, for one true cylinder matching the exact π·r²·h, and any
/// other closed curve is cut into [`EXACT_CLOSED_PIECES`] exact pieces, each
/// sweeping a ruled face between distinct edges (one face closed on itself
/// along a seam would have to be meshed and cut as such). Sweep /
/// complexExtrude / twist still split into chords — they apply per-edge
/// profiles that don't work on a single closed-curve edge.
pub(crate) fn maybe_split_closed_wire_with(
    topo: &mut Topology,
    oriented: &[OrientedEdge],
    tol: f64,
    deflection: f64,
    exact_closed: bool,
) -> Result<Vec<OrientedEdge>, crate::OperationsError> {
    let mut result = Vec::with_capacity(oriented.len() * 4);
    for oe in oriented {
        let edge = topo.edge(oe.edge())?;
        if edge.start() == edge.end() && exact_closed {
            if curve_is_circle(edge.curve()) {
                result.push(*oe);
            } else {
                let mut pieces = split_closed_edge_exact(topo, oe.edge(), tol)?;
                if !oe.is_forward() {
                    pieces.reverse();
                }
                result.extend(
                    pieces
                        .into_iter()
                        .map(|piece| OrientedEdge::new(piece, oe.is_forward())),
                );
            }
        } else if edge.start() == edge.end() {
            let n = closed_edge_segments(edge.curve(), deflection);
            crate::tessellate::check_count("a closed edge's chords", n, deflection)?;
            let mut split_edges = split_closed_edge(topo, oe.edge(), n, tol)?;
            if !oe.is_forward() {
                split_edges.reverse();
            }
            for se in split_edges {
                result.push(OrientedEdge::new(se, oe.is_forward()));
            }
        } else {
            result.push(*oe);
        }
    }
    Ok(result)
}

/// Cut every closed edge of a wire into exact pieces along its own curve
/// (see [`split_closed_edge_exact`]), in traversal order: revolve sweeps each
/// piece into an exact band, where a chord would sweep a cone.
///
/// # Errors
///
/// Returns an error if an edge lookup or a NURBS split fails.
pub(crate) fn split_closed_wire_exact(
    topo: &mut Topology,
    oriented: &[OrientedEdge],
    tol: f64,
) -> Result<Vec<OrientedEdge>, crate::OperationsError> {
    let mut result = Vec::with_capacity(oriented.len() + EXACT_CLOSED_PIECES);
    for oe in oriented {
        let edge = topo.edge(oe.edge())?;
        if edge.start() == edge.end() {
            let mut pieces = split_closed_edge_exact(topo, oe.edge(), tol)?;
            if !oe.is_forward() {
                pieces.reverse();
            }
            result.extend(
                pieces
                    .into_iter()
                    .map(|piece| OrientedEdge::new(piece, oe.is_forward())),
            );
        } else {
            result.push(*oe);
        }
    }
    Ok(result)
}

/// Pieces a closed non-circular curve is cut into for extrusion: three is the
/// fewest with no two sharing both endpoints (the edge merge would weld those).
const EXACT_CLOSED_PIECES: usize = 4;

/// Whether a closed edge's curve is a circle, or a rational NURBS recognized
/// as one, which extrudes to one exact cylinder.
fn curve_is_circle(curve: &EdgeCurve) -> bool {
    let tol = Tolerance::new().linear;
    match curve {
        EdgeCurve::Circle(_) => true,
        EdgeCurve::Line | EdgeCurve::Ellipse(_) => false,
        EdgeCurve::NurbsCurve(nc) => matches!(
            brepkit_geometry::convert::recognize_curve(nc, tol * 100.0),
            brepkit_geometry::convert::RecognizedCurve::Circle { .. }
        ),
    }
}

/// Cut a closed edge into [`EXACT_CLOSED_PIECES`] edges along its own curve,
/// evenly in its parameter: a NURBS into its sub-curves, a conic into arcs.
/// The first piece starts and the last ends on the edge's vertex.
///
/// # Errors
///
/// Returns an error if the edge lookup or a NURBS split fails.
fn split_closed_edge_exact(
    topo: &mut Topology,
    edge_id: EdgeId,
    tol: f64,
) -> Result<Vec<EdgeId>, crate::OperationsError> {
    let edge = topo.edge(edge_id)?;
    let vertex = edge.start();
    let curve = edge.curve().clone();
    let start = topo.vertex(vertex)?.point();
    let (u0, u1) = match &curve {
        EdgeCurve::NurbsCurve(nc) => nc.domain(),
        EdgeCurve::Circle(c) => {
            let t = c.project(start);
            (t, t + std::f64::consts::TAU)
        }
        EdgeCurve::Ellipse(e) => {
            let t = e.project(start);
            (t, t + std::f64::consts::TAU)
        }
        EdgeCurve::Line => return Ok(vec![edge_id]),
    };
    #[allow(clippy::cast_precision_loss)]
    let at = |i: usize| u0 + (u1 - u0) * i as f64 / EXACT_CLOSED_PIECES as f64;
    let mut vertices = vec![vertex];
    for i in 1..EXACT_CLOSED_PIECES {
        let point = match &curve {
            EdgeCurve::NurbsCurve(nc) => nc.evaluate(at(i)),
            EdgeCurve::Circle(c) => c.evaluate(at(i)),
            EdgeCurve::Ellipse(e) => e.evaluate(at(i)),
            EdgeCurve::Line => start,
        };
        vertices.push(topo.add_vertex(Vertex::new(point, tol)));
    }
    vertices.push(vertex);
    let mut rest = curve;
    let mut pieces = Vec::with_capacity(EXACT_CLOSED_PIECES);
    for i in 0..EXACT_CLOSED_PIECES {
        let piece = match &rest {
            EdgeCurve::NurbsCurve(nc) if i + 1 < EXACT_CLOSED_PIECES => {
                let (head, tail) = brepkit_math::nurbs::knot_ops::curve_split(nc, at(i + 1))
                    .map_err(crate::OperationsError::Math)?;
                rest = EdgeCurve::NurbsCurve(tail);
                EdgeCurve::NurbsCurve(head)
            }
            other => other.clone(),
        };
        pieces.push(topo.add_edge(Edge::new(vertices[i], vertices[i + 1], piece)));
    }
    Ok(pieces)
}

/// Whether an inner (hole) wire is one closed edge, which the extrude path
/// keeps exact like the outer wire's: a circle (or a rational NURBS recognized
/// as one) as one cylinder wall, any other curve as exact pieces, each wall
/// oriented by its own distinct ends.
fn inner_wire_is_single_closed_edge(topo: &Topology, wire_id: WireId) -> bool {
    let Ok(wire) = topo.wire(wire_id) else {
        return false;
    };
    let [only] = wire.edges() else {
        return false;
    };
    topo.edge(only.edge())
        .is_ok_and(|edge| edge.start() == edge.end())
}

/// Compute the number of segments for splitting a closed edge based on
/// the chord-height deviation bound.
///
/// For circles, uses the exact radius. For ellipses, uses the semi-major
/// axis (conservative — highest curvature). For NURBS curves, estimates
/// a characteristic radius from the control polygon bounding box diagonal.
fn closed_edge_segments(curve: &EdgeCurve, deflection: f64) -> usize {
    use std::f64::consts::TAU;
    match curve {
        EdgeCurve::Circle(c) => {
            // Constant curvature: the chord formula is exact, so skip the
            // curvature floor that the convenience wrapper applies.
            brepkit_math::chord::segments_for_chord_deviation_with_angle(
                c.radius(),
                TAU,
                deflection,
                brepkit_math::chord::DEFAULT_ANGULAR_TOL,
                0.0,
                false,
            )
        }
        EdgeCurve::Ellipse(e) => brepkit_math::chord::segments_for_chord_deviation(
            e.semi_major().max(e.semi_minor()),
            TAU,
            deflection,
        ),
        EdgeCurve::NurbsCurve(nc) => {
            // Estimate characteristic radius from control polygon bounding box.
            let pts = nc.control_points();
            if pts.len() < 2 {
                return 8;
            }
            let (mut min_x, mut min_y, mut min_z) = (f64::MAX, f64::MAX, f64::MAX);
            let (mut max_x, mut max_y, mut max_z) = (f64::MIN, f64::MIN, f64::MIN);
            for p in pts {
                min_x = min_x.min(p.x());
                min_y = min_y.min(p.y());
                min_z = min_z.min(p.z());
                max_x = max_x.max(p.x());
                max_y = max_y.max(p.y());
                max_z = max_z.max(p.z());
            }
            let dx = max_x - min_x;
            let dy = max_y - min_y;
            let dz = max_z - min_z;
            let diag = (dx * dx + dy * dy + dz * dz).sqrt();
            // Use half the diagonal as a conservative radius estimate.
            let radius_est = diag / 2.0;
            brepkit_math::chord::segments_for_chord_deviation(radius_est, TAU, deflection)
        }
        // Lines can't be closed with start==end in a meaningful way;
        // split_closed_edge already returns early for them.
        EdgeCurve::Line => 8,
    }
}

/// Split a closed edge (start==end) into `n` sub-edges by evaluating the
/// curve at evenly-spaced parameter values and creating new vertices/edges.
///
/// # Errors
///
/// Returns an error if edge lookup fails.
pub fn split_closed_edge(
    topo: &mut Topology,
    edge_id: EdgeId,
    n: usize,
    tol: f64,
) -> Result<Vec<EdgeId>, crate::OperationsError> {
    let edge = topo.edge(edge_id)?;
    let start_vid = edge.start();
    let curve = edge.curve().clone();
    let start = topo.vertex(start_vid)?.point();

    // A conic's vertex need not sit at its frame's origin (a plane section
    // starts where it meets its wall's seam), so the turn runs from it.
    let turn_from = |t: f64| (t, t + std::f64::consts::TAU);
    let (u0, u1) = match &curve {
        EdgeCurve::NurbsCurve(nc) => nc.domain(),
        EdgeCurve::Circle(c) => turn_from(c.project(start)),
        EdgeCurve::Ellipse(e) => turn_from(e.project(start)),
        EdgeCurve::Line => {
            // Lines can't be closed with start==end in a meaningful way.
            return Ok(vec![edge_id]);
        }
    };

    let evaluate = |u: f64| -> Point3 {
        match &curve {
            EdgeCurve::NurbsCurve(nc) => nc.evaluate(u),
            EdgeCurve::Circle(c) => c.evaluate(u),
            EdgeCurve::Ellipse(e) => e.evaluate(u),
            // Line was handled above (early return).
            EdgeCurve::Line => Point3::new(0.0, 0.0, 0.0),
        }
    };

    let mut new_vids = Vec::with_capacity(n);
    new_vids.push(start_vid);
    for i in 1..n {
        #[allow(clippy::cast_precision_loss)]
        let u = u0 + (u1 - u0) * (i as f64) / (n as f64);
        let pt = evaluate(u);
        let vid = topo.add_vertex(Vertex::new(pt, tol));
        new_vids.push(vid);
    }

    // Create sub-edges, each as a Line between adjacent split vertices.
    // (The extrusion side faces only need vertex positions; the curve
    // representation for the side quad doesn't need to be exact.)
    let mut edge_ids = Vec::with_capacity(n);
    for i in 0..n {
        let v_start = new_vids[i];
        let v_end = new_vids[(i + 1) % n];
        // For the first segment start vertex, reuse the original.
        // For the last segment end vertex, wrap to the original start.
        let v_end_actual = if i == n - 1 { start_vid } else { v_end };
        let eid = topo.add_edge(Edge::new(v_start, v_end_actual, EdgeCurve::Line));
        edge_ids.push(eid);
    }

    Ok(edge_ids)
}

/// Sample points along a wire's oriented edges for winding detection.
///
/// Walking only the wire vertices is unreliable for wires with fewer than
/// three distinct vertices — notably a two-edge loop of one curved arc plus
/// one closing line (a half-ellipse or half-circle), whose two endpoints are
/// collinear and give the Newell normal zero signed area. Sampling the
/// interior of each curved edge (via its trimmed domain) yields a
/// non-degenerate polygon that captures the true winding, so the side-face
/// outward-normal heuristic in [`side_face_surface`] orients correctly. A
/// spline is sampled in each of its knot spans, however narrow.
fn winding_sample_points(
    topo: &Topology,
    oriented: &[OrientedEdge],
) -> Result<Vec<Point3>, crate::OperationsError> {
    let mut pts = Vec::with_capacity(oriented.len() * 3);
    for oe in oriented {
        let edge = topo.edge(oe.edge())?;
        let p_start = topo.vertex(edge.start())?.point();
        let p_end = topo.vertex(edge.end())?.point();
        let curve = edge.curve();
        if let EdgeCurve::NurbsCurve(_) = curve {
            let ends = if oe.is_forward() {
                (p_start, p_end)
            } else {
                (p_end, p_start)
            };
            if let Some(along) = crate::revolve::edge_span_nurbs(curve, oe.is_forward(), ends)? {
                pts.push(along.evaluate(along.domain().0));
                pts.extend(crate::revolve::span_samples(&along));
            }
            continue;
        }
        // Sample fractions along the natural edge direction. Reverse them
        // when the edge is traversed backward so the polygon is walked in
        // wire order. Lines add only their endpoint; curved edges add
        // interior samples so the arc's bulge contributes signed area.
        let fracs: &[f64] = match curve {
            EdgeCurve::Line => &[0.0],
            _ => &[0.0, 0.25, 0.5, 0.75],
        };
        let (d0, d1) = curve.domain_with_endpoints(p_start, p_end);
        for &f in fracs {
            let f = if oe.is_forward() { f } else { 1.0 - f };
            let t = d0 + (d1 - d0) * f;
            pts.push(curve.evaluate_with_endpoints(t, p_start, p_end));
        }
    }
    Ok(pts)
}

/// Extract vertices, create offset (top) vertices and edges for a wire.
///
/// Returns: `(input_verts, input_positions, input_oriented, input_edge_ids,
///            top_verts, top_edge_ids, vertical_edge_ids)`
#[allow(clippy::type_complexity)]
fn extrude_wire_vertices_with(
    topo: &mut Topology,
    wire_id: WireId,
    offset: Vec3,
    exact_closed: bool,
) -> Result<
    (
        Vec<VertexId>,
        Vec<Point3>,
        Vec<OrientedEdge>,
        Vec<EdgeId>,
        Vec<VertexId>,
        Vec<EdgeId>,
        Vec<EdgeId>,
    ),
    crate::OperationsError,
> {
    let tol = Tolerance::new();
    let wire = topo.wire(wire_id)?;
    let original_oriented: Vec<_> = wire.edges().to_vec();

    // Check for closed single-edge wires (e.g. a full circle) and split them
    // into multiple edges so that the extrusion can create proper side faces.
    // The outer wire's closed edges, and an inner (hole) wire of one closed
    // edge, stay exact: a circle passes through whole for one cylinder wall,
    // any other closed curve is cut into exact pieces (see
    // `maybe_split_closed_wire_with` and `inner_wire_is_single_closed_edge`).
    // A closed circle swept off its normal has no cylinder to stay whole for.
    let oblique_circle = exact_closed
        && original_oriented.iter().any(|oe| {
            topo.edge(oe.edge()).is_ok_and(|edge| {
                let normal = match edge.curve() {
                    EdgeCurve::Circle(circle) => Some(circle.normal()),
                    EdgeCurve::NurbsCurve(spline) => {
                        match brepkit_geometry::convert::recognize_curve(spline, tol.linear * 100.0)
                        {
                            brepkit_geometry::convert::RecognizedCurve::Circle {
                                normal, ..
                            } => Some(normal),
                            _ => None,
                        }
                    }
                    EdgeCurve::Line | EdgeCurve::Ellipse(_) => None,
                };
                edge.start() == edge.end()
                    && normal.is_some_and(|normal| !swept_along_normal(normal, offset))
            })
        });
    let oriented = if oblique_circle {
        let as_circles = original_oriented
            .iter()
            .map(|&oe| closed_spline_as_circle(topo, oe, tol.linear))
            .collect::<Result<Vec<_>, _>>()?;
        split_closed_wire_exact(topo, &as_circles, tol.linear)?
    } else {
        maybe_split_closed_wire_with(
            topo,
            &original_oriented,
            tol.linear,
            DEFAULT_DEFLECTION,
            exact_closed,
        )?
    };

    let mut verts: Vec<VertexId> = Vec::with_capacity(oriented.len());
    for oe in &oriented {
        let edge = topo.edge(oe.edge())?;
        let vid = oe.oriented_start(edge);
        verts.push(vid);
    }

    let n = verts.len();

    let positions: Vec<Point3> = verts
        .iter()
        .map(|&vid| {
            topo.vertex(vid)
                .map(brepkit_topology::vertex::Vertex::point)
        })
        .collect::<Result<_, _>>()?;

    let top_verts: Vec<VertexId> = positions
        .iter()
        .map(|p| {
            let top_point = *p + offset;
            topo.add_vertex(Vertex::new(top_point, tol.linear))
        })
        .collect();

    let edge_ids: Vec<EdgeId> = oriented
        .iter()
        .map(brepkit_topology::wire::OrientedEdge::edge)
        .collect();

    let mut top_edge_ids = Vec::with_capacity(n);
    for i in 0..n {
        let next = (i + 1) % n;
        let bottom_curve = topo.edge(edge_ids[i])?.curve().clone();
        let mut top_curve = translate_edge_curve(&bottom_curve, offset)?;
        // The top edge's stored vertices (top_verts[i], top_verts[next]) follow
        // wire-traversal order. For a reversed edge those are swapped relative
        // to the curve's parameterization, so a periodic curve (ellipse/circle)
        // would resolve to the complementary sub-arc — and a NURBS curve's
        // endpoints would not match the stored vertices. Reverse the
        // translated curve's parameterization so it stays consistent.
        if !oriented[i].is_forward() {
            top_curve = top_curve.reversed().map_err(crate::OperationsError::Math)?;
        }
        let top_edge = topo.add_edge(Edge::new(top_verts[i], top_verts[next], top_curve));
        top_edge_ids.push(top_edge);
    }

    let mut vertical_edge_ids = Vec::with_capacity(n);
    for i in 0..n {
        let vert_edge = topo.add_edge(Edge::new(verts[i], top_verts[i], EdgeCurve::Line));
        vertical_edge_ids.push(vert_edge);
    }

    Ok((
        verts,
        positions,
        oriented,
        edge_ids,
        top_verts,
        top_edge_ids,
        vertical_edge_ids,
    ))
}

/// Whether the cylinder swept from a circular arc (`p0` to `p1` in wire
/// order) must flip its radial normal to face out. The arc lies wholly on one
/// side of its chord, the side the radial at its middle points to, so any
/// point inside its span tells that side, past half a turn too. A closed
/// circle has no chord and keeps the radial normal.
fn arc_wall_reversed(
    curve: &EdgeCurve,
    p0: Point3,
    p1: Point3,
    curve_start: Point3,
    curve_end: Point3,
    offset: Vec3,
    outer_is_cw: bool,
) -> bool {
    let edge_dir = p1 - p0;
    let expected = if outer_is_cw {
        offset.cross(edge_dir)
    } else {
        edge_dir.cross(offset)
    };
    let (t0, t1) = curve.domain_with_endpoints(curve_start, curve_end);
    let inside = curve.evaluate_with_endpoints(f64::midpoint(t0, t1), curve_start, curve_end);
    let chord_mid = p0 + edge_dir * 0.5;
    (inside - chord_mid).dot(expected) < 0.0
}

/// A closed spline recognized as a circle, as an edge on that circle from the
/// same vertex, running the same way round. Its vertex need not lie on the
/// spline's own seam, where cutting the spline by its parameter would start.
fn closed_spline_as_circle(
    topo: &mut Topology,
    oe: OrientedEdge,
    tol: f64,
) -> Result<OrientedEdge, crate::OperationsError> {
    let edge = topo.edge(oe.edge())?;
    let vertex = edge.start();
    let EdgeCurve::NurbsCurve(spline) = edge.curve() else {
        return Ok(oe);
    };
    if vertex != edge.end() {
        return Ok(oe);
    }
    let brepkit_geometry::convert::RecognizedCurve::Circle {
        center,
        normal,
        radius,
    } = brepkit_geometry::convert::recognize_curve(spline, tol * 100.0)
    else {
        return Ok(oe);
    };
    let (d0, _) = spline.domain();
    let radial = spline.evaluate(d0) - center;
    let normal = if radial.cross(spline.tangent(d0)?).dot(normal) < 0.0 {
        -normal
    } else {
        normal
    };
    let circle = brepkit_math::curves::Circle3D::new(center, normal, radius)
        .map_err(crate::OperationsError::Math)?;
    let edge = topo.add_edge(Edge::new(vertex, vertex, EdgeCurve::Circle(circle)));
    Ok(OrientedEdge::new(edge, oe.is_forward()))
}

/// Whether a circle with this normal sweeps a circular cylinder along `offset`.
/// Off its normal it sweeps an oblique one, whose square section is an ellipse:
/// a `Cylinder` about the sweep would leave the circle off its own surface.
fn swept_along_normal(normal: Vec3, offset: Vec3) -> bool {
    offset
        .normalize()
        .is_ok_and(|along| normal.cross(along).length() <= 1e-9)
}

/// Build the appropriate `FaceSurface` for a side face created by extruding
/// the given edge curve along the offset direction.
///
/// - `Line` edges produce planar faces.
/// - `Circle` edges swept along their normal produce cylindrical faces (the
///   cylinder axis is the extrusion direction, passing through the circle
///   center).
/// - Other `Circle` edges, and `NurbsCurve` and `Ellipse` edges, produce ruled
///   NURBS surfaces interpolating between the bottom and translated-top curves.
///
/// Returns `(surface, is_reversed)` — `is_reversed` is `true` when the
/// surface's native normal points inward and the face needs flipping.
pub(crate) fn side_face_surface(
    curve: &EdgeCurve,
    p0: Point3,
    p1: Point3,
    // The edge's STORED start/end (its natural orientation), used to pick the
    // arc span. `p0`/`p1` are wire-traversal order and may be swapped (reversed
    // edge), which would select the complementary arc for ellipses/circles.
    curve_start: Point3,
    curve_end: Point3,
    offset: Vec3,
    outer_is_cw: bool,
) -> Result<(FaceSurface, bool), crate::OperationsError> {
    match curve {
        EdgeCurve::Line => {
            let edge_dir = p1 - p0;
            let normal = if outer_is_cw {
                offset.cross(edge_dir)
            } else {
                edge_dir.cross(offset)
            }
            .normalize()
            .unwrap_or(Vec3::new(1.0, 0.0, 0.0));
            let d = dot_normal_point(normal, p0);
            Ok((FaceSurface::Plane { normal, d }, false))
        }
        EdgeCurve::Circle(circle) => {
            if !swept_along_normal(circle.normal(), offset) {
                let (t_start, t_end) = curve.domain_with_endpoints(curve_start, curve_end);
                let nc = brepkit_geometry::convert::circle_to_nurbs(circle, t_start, t_end)
                    .map_err(|e| crate::OperationsError::InvalidInput {
                        reason: format!("circle_to_nurbs failed: {e}"),
                    })?;
                let surface = ruled_nurbs_surface(&nc, offset)?;
                let lowest = nc.evaluate(nc.domain().0);
                let reversed = ruled_wall_reversed(lowest, p0, p1, outer_is_cw);
                return Ok((FaceSurface::Nurbs(surface), reversed));
            }
            // The extruded circle sweeps out a cylinder whose axis is the
            // extrusion direction, passing through the circle center.
            let cyl = brepkit_math::surfaces::CylindricalSurface::new(
                circle.center(),
                offset.normalize().unwrap_or(Vec3::new(0.0, 0.0, 1.0)),
                circle.radius(),
            )
            .map_err(crate::OperationsError::Math)?;
            let reversed =
                arc_wall_reversed(curve, p0, p1, curve_start, curve_end, offset, outer_is_cw);
            Ok((FaceSurface::Cylinder(cyl), reversed))
        }
        EdgeCurve::NurbsCurve(nc) => {
            // brepjs (and other callers) often construct circles as rational
            // quadratic NURBS via `makeCircleEdge`. Extruding those as ruled
            // NURBS surfaces leaves a ~0.12% volume deficit vs the exact
            // π·r²·h answer. Recognize the NURBS as a
            // circle and use a true `Cylinder` surface for the side face
            // when possible — the recognition is geometrically exact for
            // the rational-quadratic circle construction.
            let tol = brepkit_math::tolerance::Tolerance::new().linear;
            if let brepkit_geometry::convert::RecognizedCurve::Circle {
                center,
                normal,
                radius,
            } = brepkit_geometry::convert::recognize_curve(nc, tol * 100.0)
            {
                // Off its normal, as a circle, whose arm reads the edge's own
                // span: its vertices can trim this spline to part of the circle.
                // The arc runs counterclockwise about the circle's normal, and
                // recognition leaves that normal's sign to the spline's points.
                if !swept_along_normal(normal, offset) {
                    let (t0, t1) = curve.domain_with_endpoints(curve_start, curve_end);
                    let middle = curve.evaluate_with_endpoints(
                        f64::midpoint(t0, t1),
                        curve_start,
                        curve_end,
                    );
                    let as_circle = |normal: Vec3| -> Result<EdgeCurve, crate::OperationsError> {
                        Ok(EdgeCurve::Circle(
                            brepkit_math::curves::Circle3D::new(center, normal, radius)
                                .map_err(crate::OperationsError::Math)?,
                        ))
                    };
                    let forward = as_circle(normal)?;
                    let (c0, c1) = forward.domain_with_endpoints(curve_start, curve_end);
                    let along_it = brepkit_math::curves::Circle3D::new(center, normal, radius)
                        .map_err(crate::OperationsError::Math)?
                        .project(middle);
                    let turn = (along_it - c0).rem_euclid(std::f64::consts::TAU);
                    let circle = if turn <= c1 - c0 {
                        forward
                    } else {
                        as_circle(-normal)?
                    };
                    return side_face_surface(
                        &circle,
                        p0,
                        p1,
                        curve_start,
                        curve_end,
                        offset,
                        outer_is_cw,
                    );
                }
                let cyl = brepkit_math::surfaces::CylindricalSurface::new(
                    center,
                    offset.normalize().unwrap_or(Vec3::new(0.0, 0.0, 1.0)),
                    radius,
                )
                .map_err(crate::OperationsError::Math)?;
                let reversed =
                    arc_wall_reversed(curve, p0, p1, curve_start, curve_end, offset, outer_is_cw);
                return Ok((FaceSurface::Cylinder(cyl), reversed));
            }
            let surface = ruled_nurbs_surface(nc, offset)?;
            let (t0, t1) = curve.domain_with_endpoints(curve_start, curve_end);
            let reversed = ruled_wall_reversed(nc.evaluate(t0.min(t1)), p0, p1, outer_is_cw);
            Ok((FaceSurface::Nurbs(surface), reversed))
        }
        EdgeCurve::Ellipse(ell) => {
            // Build the swept side from the edge's TRIMMED arc, not the full
            // ellipse. `ellipse_to_nurbs(full)` ignores the edge's start/end
            // trim, so a ruled surface over it sweeps the whole ellipse and
            // over-counts volume (#869). Recover the arc's angular domain from
            // the edge endpoints and build the rational-quadratic NURBS over
            // just that span (geometry's arc converter is exact at the arc
            // endpoints, so the side and planar cap share the boundary).
            let (t_start, t_end) = curve.domain_with_endpoints(curve_start, curve_end);
            let nc =
                brepkit_geometry::convert::ellipse_to_nurbs(ell, t_start, t_end).map_err(|e| {
                    crate::OperationsError::InvalidInput {
                        reason: format!("ellipse_to_nurbs failed: {e}"),
                    }
                })?;
            let surface = ruled_nurbs_surface(&nc, offset)?;
            let lowest = nc.evaluate(nc.domain().0);
            let reversed = ruled_wall_reversed(lowest, p0, p1, outer_is_cw);
            Ok((FaceSurface::Nurbs(surface), reversed))
        }
    }
}

/// Whether the ruled wall swept from a curve has its native normal pointing
/// into the solid.
///
/// The wall's normal is `offset x tangent`, the tangent taken up the curve's
/// parameter, and outward is `tangent x offset`, the tangent taken the way
/// the wire runs: the two face apart just where the wire runs up the
/// parameter, and a clockwise wire turns that over. `lowest` is the edge's
/// point of least parameter, and `p0` and `p1` its ends in the wire's order;
/// a closed edge runs up its parameter.
fn ruled_wall_reversed(lowest: Point3, p0: Point3, p1: Point3, outer_is_cw: bool) -> bool {
    let up = (lowest - p0).length_squared() <= (lowest - p1).length_squared();
    up != outer_is_cw
}

/// Build a ruled NURBS surface by linearly interpolating between a bottom
/// NURBS curve and its translated copy (top curve).
///
/// The result is a degree `(curve_degree, 1)` surface with two rows of
/// control points: the original curve at `v=0` and the translated curve
/// at `v=1`.
pub(crate) fn ruled_nurbs_surface(
    nc: &brepkit_math::nurbs::curve::NurbsCurve,
    offset: Vec3,
) -> Result<NurbsSurface, crate::OperationsError> {
    let bottom_cps: Vec<Point3> = nc.control_points().to_vec();
    let top_cps: Vec<Point3> = bottom_cps.iter().map(|&p| p + offset).collect();
    let weights_row: Vec<f64> = nc.weights().to_vec();

    // Surface rows = u-direction (extrusion: 2 rows, degree 1)
    // Surface cols = v-direction (curve: n control points, original degree)
    NurbsSurface::new(
        1,                        // linear in extrusion direction (u = rows)
        nc.degree(),              // curve degree (v = columns)
        vec![0.0, 0.0, 1.0, 1.0], // clamped linear knot vector for 2 rows
        nc.knots().to_vec(),      // curve knot vector for columns
        vec![bottom_cps, top_cps],
        vec![weights_row.clone(), weights_row],
    )
    .map_err(crate::OperationsError::Math)
}

/// Recognize spline-encoded profile edges back to their analytic form,
/// in place.
///
/// 2D drawing pipelines ship corner-treated profiles as B-splines: a chamfer
/// segment and the corner-trimmed remainders of straight runs arrive as
/// degree-N NURBS even though they are exact lines, and fillet arcs can
/// arrive as rational splines. Extruding those emits ruled-NURBS side walls
/// for geometry that is exactly planar/cylindrical, and every downstream
/// boolean against the prism degrades (the snap-clip relief cut fell to a
/// mesh fallback purely because its clip walls were spline-encoded). The
/// caps' wires and the wall builder all read the same edges, so rewriting
/// the curve in place fixes every consumer at once.
pub(crate) fn normalize_profile_curves(
    topo: &mut Topology,
    profile: FaceId,
    tol: f64,
) -> Result<(), crate::OperationsError> {
    for eid in profile_edges(topo, profile)? {
        normalize_edge_curve(topo, eid, tol)?;
    }
    Ok(())
}

fn profile_edges(topo: &Topology, profile: FaceId) -> Result<Vec<EdgeId>, crate::OperationsError> {
    let data = topo.face(profile)?;
    let mut edges = Vec::new();
    for wire in std::iter::once(data.outer_wire()).chain(data.inner_wires().iter().copied()) {
        edges.extend(topo.wire(wire)?.edges().iter().map(OrientedEdge::edge));
    }
    Ok(edges)
}

/// `profile`, or where any of its splines runs within `tol` of a line or a
/// circle, a copy whose edge is that line or circle. The profile itself stays
/// as it is: its edges can belong to a solid, whose pcurves follow them.
pub(crate) fn recognized_profile(
    topo: &mut Topology,
    profile: FaceId,
    tol: f64,
) -> Result<FaceId, crate::OperationsError> {
    let found = profile_edges(topo, profile)?
        .into_iter()
        .map(|eid| recognized_edge_curve(topo, eid, tol, tol))
        .collect::<Result<Vec<_>, _>>()?;
    if found.iter().all(Option::is_none) {
        return Ok(profile);
    }
    let copy = crate::copy::copy_face(topo, profile)?;
    for (eid, curve) in profile_edges(topo, copy)?.into_iter().zip(found) {
        if let Some(curve) = curve {
            topo.edge_mut(eid)?.set_curve(curve);
        }
    }
    Ok(copy)
}

/// Whether [`extrude`] would sweep some spline of `profile` as the line or
/// circle it runs near, though it leaves it by over `tol`.
pub(crate) fn flattens_a_spline(
    topo: &Topology,
    profile: FaceId,
    tol: f64,
) -> Result<bool, crate::OperationsError> {
    use brepkit_geometry::convert::{RecognizedCurve, recognize_curve};
    let is_read = |nc: &brepkit_math::nurbs::curve::NurbsCurve, within: f64| {
        matches!(
            recognize_curve(nc, within),
            RecognizedCurve::Line { .. } | RecognizedCurve::Circle { .. }
        )
    };
    for eid in profile_edges(topo, profile)? {
        if let EdgeCurve::NurbsCurve(nc) = topo.edge(eid)?.curve()
            && is_read(nc, tol * 100.0)
            && !is_read(nc, tol)
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Recognize one spline-encoded edge back to its analytic form, in place (see
/// [`normalize_profile_curves`]).
pub(crate) fn normalize_edge_curve(
    topo: &mut Topology,
    eid: EdgeId,
    tol: f64,
) -> Result<(), crate::OperationsError> {
    if let Some(curve) = recognized_edge_curve(topo, eid, tol, tol * 100.0)? {
        topo.edge_mut(eid)?.set_curve(curve);
    }
    Ok(())
}

/// The line or circle that a spline edge runs within `within` of. `None` for
/// any other edge, and for one whose curve misses its vertices by over `tol`.
fn recognized_edge_curve(
    topo: &Topology,
    eid: EdgeId,
    tol: f64,
    within: f64,
) -> Result<Option<EdgeCurve>, crate::OperationsError> {
    let edge = topo.edge(eid)?;
    let EdgeCurve::NurbsCurve(nc) = edge.curve() else {
        return Ok(None);
    };
    let s3 = topo.vertex(edge.start())?.point();
    let e3 = topo.vertex(edge.end())?.point();
    let (d0, d1) = nc.domain();
    let a3 = nc.evaluate(d0);
    let b3 = nc.evaluate(d1);
    let mid3 = nc.evaluate(f64::midpoint(d0, d1));
    // Only convert when the spline's own endpoints coincide with the edge
    // vertices (either order) — anything else is a malformed profile this
    // pass must not reinterpret.
    let fwd = (a3 - s3).length() <= tol && (b3 - e3).length() <= tol;
    let rev = (a3 - e3).length() <= tol && (b3 - s3).length() <= tol;
    if !fwd && !rev {
        return Ok(None);
    }
    Ok(
        match brepkit_geometry::convert::recognize_curve(nc, within) {
            brepkit_geometry::convert::RecognizedCurve::Line { .. } if (s3 - e3).length() > tol => {
                Some(EdgeCurve::Line)
            }
            brepkit_geometry::convert::RecognizedCurve::Circle {
                center,
                normal,
                radius,
            } => {
                // Edges store arcs in the CCW convention: the span from the
                // START vertex to the END vertex runs counter-clockwise about
                // the curve normal. Pick the normal sign that puts the spline's
                // own midpoint on the CCW span from the start VERTEX (using the
                // curve-ordered endpoints, which lie exactly on the curve), or
                // an open arc would flip to its complement.
                let is_closed = (s3 - e3).length() <= tol;
                let n = if is_closed {
                    normal
                } else {
                    let (from, to) = if fwd { (a3, b3) } else { (b3, a3) };
                    let u = from - center;
                    let v = to - center;
                    let m = mid3 - center;
                    let ang = |w: Vec3| -> f64 {
                        u.cross(w)
                            .dot(normal)
                            .atan2(u.dot(w))
                            .rem_euclid(std::f64::consts::TAU)
                    };
                    let span = ang(v);
                    let mid_a = ang(m);
                    // Small buffer: for a near-full arc the midpoint's angle
                    // approaches the span itself and must not flip on rounding.
                    if span > 1e-12 && mid_a <= span + 1e-9 {
                        normal
                    } else {
                        -normal
                    }
                };
                brepkit_math::curves::Circle3D::new(center, n, radius)
                    .ok()
                    .map(EdgeCurve::Circle)
            }
            _ => None,
        },
    )
}

/// An extrusion's cap on `surface`, facing `outward`. A plane cap is built
/// facing it; a NURBS cap keeps its surface, so where its normal runs
/// against `outward` the cap is reversed, its wires rewound with it so its
/// edges still pair with the sides'. Which way the normal runs is read off
/// the wires: the normal's flux along the sweep is the signed area of the
/// face's shadow across it, the outer wire's taken counterclockwise in the
/// surface's parameters less each hole's. No point inside is read, which
/// could fall in a hole or off a concave trim, and no normal, which could
/// stand edge-on. The parameters are unwrapped across a closed surface's
/// seam, and the shadows refined until the flux settles.
fn cap_face(
    topo: &mut Topology,
    outer: WireId,
    inner: Vec<WireId>,
    surface: FaceSurface,
    outward: Vec3,
) -> Result<FaceId, crate::OperationsError> {
    let against = if let FaceSurface::Nurbs(nurbs) = &surface {
        let along = outward.normalize()?;
        // A wire's points, `per_edge` along each edge, in the order it runs.
        let samples = |wid: WireId, per_edge: u32| -> Result<Vec<Point3>, crate::OperationsError> {
            let mut points = Vec::new();
            for oe in topo.wire(wid)?.edges() {
                let edge = topo.edge(oe.edge())?;
                let (sp, ep) = (
                    topo.vertex(edge.start())?.point(),
                    topo.vertex(edge.end())?.point(),
                );
                let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
                let (from, to) = if oe.is_forward() { (t0, t1) } else { (t1, t0) };
                points.extend((0..per_edge).map(|k| {
                    edge.curve().evaluate_with_endpoints(
                        (to - from).madd(f64::from(k) / f64::from(per_edge), from),
                        sp,
                        ep,
                    )
                }));
            }
            Ok(points)
        };
        // The signed area of a wire's shadow across the sweep, the way it runs.
        let shadow = |points: &[Point3]| -> f64 {
            let p0 = points[0];
            (0..points.len())
                .map(|i| {
                    (points[i] - p0)
                        .cross(points[(i + 1) % points.len()] - p0)
                        .dot(along)
                })
                .sum()
        };
        // Which way a wire runs round the surface's parameters: its area
        // there, read along its points with each closed direction unwrapped
        // so a trim across the seam stays in one piece.
        let ((u0, u1), (v0, v1)) = (nurbs.domain_u(), nurbs.domain_v());
        let closes = |a: (f64, f64), b: (f64, f64)| {
            (nurbs.evaluate(a.0, a.1) - nurbs.evaluate(b.0, b.1)).length() <= tol_close(nurbs)
        };
        let u_closed = [v0, f64::midpoint(v0, v1), v1]
            .iter()
            .all(|&v| closes((u0, v), (u1, v)));
        let v_closed = [u0, f64::midpoint(u0, u1), u1]
            .iter()
            .all(|&u| closes((u, v0), (u, v1)));
        let winding = |wid: WireId| -> Result<f64, crate::OperationsError> {
            let points = samples(wid, 16)?;
            let mut uv = Vec::with_capacity(points.len());
            for &p in &points {
                let (mut u, mut v) = surface.project_point(p).ok_or_else(|| {
                    crate::OperationsError::InvalidInput {
                        reason: "the face to extrude has a boundary point off its surface".into(),
                    }
                })?;
                if let Some(&(pu, pv)) = uv.last() {
                    let unwrap = |x: f64, prev: f64, (lo, hi): (f64, f64), closed: bool| {
                        let period = hi - lo;
                        if closed {
                            x - ((x - prev) / period).round() * period
                        } else {
                            x
                        }
                    };
                    u = unwrap(u, pu, (u0, u1), u_closed);
                    v = unwrap(v, pv, (v0, v1), v_closed);
                }
                uv.push((u, v));
            }
            let (first, last) = (uv[0], uv[uv.len() - 1]);
            let area: f64 = (0..uv.len())
                .map(|i| {
                    let (a, b) = (uv[i], uv[(i + 1) % uv.len()]);
                    (a.0 - first.0).madd(b.1 - first.1, -((b.0 - first.0) * (a.1 - first.1)))
                })
                .sum();
            if area == 0.0
                || (u_closed && (last.0 - first.0).abs() > 0.5 * (u1 - u0))
                || (v_closed && (last.1 - first.1).abs() > 0.5 * (v1 - v0))
            {
                return Err(crate::OperationsError::InvalidInput {
                    reason: "the face to extrude has a wire bounding no region of its surface"
                        .into(),
                });
            }
            Ok(area.signum())
        };
        let turns: Vec<f64> = std::iter::once(outer)
            .chain(inner.iter().copied())
            .map(&winding)
            .collect::<Result<_, _>>()?;
        // The flux of the normal along the sweep: the outer wire's shadow
        // taken counterclockwise in the parameters, less each hole's. The
        // shadows are refined until the flux settles, as a coarse polygon
        // of a long curved edge can lose more than a thin face holds.
        let flux = |per_edge: u32| -> Result<(f64, f64), crate::OperationsError> {
            let mut total = 0.0;
            let mut reach = 0.0_f64;
            for (k, wid) in std::iter::once(outer)
                .chain(inner.iter().copied())
                .enumerate()
            {
                let points = samples(wid, per_edge)?;
                reach = points
                    .iter()
                    .fold(reach, |r, &p| r.max((p - points[0]).length()));
                let signed = shadow(&points) * turns[k];
                total += if k == 0 { signed } else { -signed };
            }
            Ok((total, reach))
        };
        let (mut flux_now, _) = flux(16)?;
        let mut per_edge = 16;
        let reach = loop {
            per_edge *= 2;
            let (next, next_reach) = flux(per_edge)?;
            let settled =
                next.signum() == flux_now.signum() && (next - flux_now).abs() <= 0.25 * next.abs();
            flux_now = next;
            if settled || per_edge >= 4096 {
                break next_reach;
            }
        };
        if flux_now.abs() <= 1e-12 * reach * reach {
            return Err(crate::OperationsError::InvalidInput {
                reason: "the face to extrude casts no shadow across the extrusion".into(),
            });
        }
        flux_now < 0.0
    } else {
        false
    };
    if !against {
        return Ok(topo.add_face(Face::new(outer, inner, surface)));
    }
    let outer = rewound_wire(topo, outer)?;
    let inner = inner
        .into_iter()
        .map(|w| rewound_wire(topo, w))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(topo.add_face(Face::new_reversed(outer, inner, surface)))
}

/// Rebuild a wire traversing the same edges in reverse order with flipped
/// senses.
/// How near a NURBS surface's two ends of a parameter must come to meet:
/// a millionth of its control net's extent.
fn tol_close(nurbs: &NurbsSurface) -> f64 {
    let points: Vec<Point3> = nurbs.control_points().iter().flatten().copied().collect();
    let extent = points
        .iter()
        .fold(0.0_f64, |m, &p| m.max((p - points[0]).length()));
    1e-6 * extent.max(1e-9)
}

fn rewound_wire(topo: &mut Topology, wid: WireId) -> Result<WireId, crate::OperationsError> {
    let oes: Vec<OrientedEdge> = topo
        .wire(wid)?
        .edges()
        .iter()
        .rev()
        .map(|oe| OrientedEdge::new(oe.edge(), !oe.is_forward()))
        .collect();
    let w = Wire::new(oes, true).map_err(crate::OperationsError::Topology)?;
    Ok(topo.add_wire(w))
}

/// Extrude a planar face along a direction to produce a solid.
///
/// The extrusion creates a prism-like solid from the face. A reversed copy of
/// the original face becomes the bottom (outward normal pointing opposite to
/// the extrusion direction), an offset copy becomes the top, and rectangular
/// side faces connect them.
///
/// When the input face has inner wires (holes), they are propagated:
/// - Both bottom and top cap faces include the inner wires as holes.
/// - Additional inward-facing side faces are created for each inner wire
///   edge, forming the interior walls of the hollow extrusion.
///
/// # Errors
///
/// Returns an error if the direction is zero-length, the face is not found,
/// or the face surface is not a plane.
#[allow(clippy::too_many_lines)]
pub fn extrude(
    topo: &mut Topology,
    face: FaceId,
    direction: Vec3,
    distance: f64,
) -> Result<SolidId, crate::OperationsError> {
    let tol = Tolerance::new();

    if tol.approx_eq(direction.length_squared(), 0.0) {
        return Err(crate::OperationsError::InvalidInput {
            reason: "extrusion direction is zero-length".into(),
        });
    }

    if tol.approx_eq(distance, 0.0) {
        return Err(crate::OperationsError::InvalidInput {
            reason: "extrusion distance is zero".into(),
        });
    }

    let face_data = topo.face(face)?;
    let mut input_surface = face_data.surface().clone();
    let input_wire_id = face_data.outer_wire();
    let inner_wire_ids: Vec<WireId> = face_data.inner_wires().to_vec();

    normalize_profile_curves(topo, face, tol.linear)?;

    let offset = Vec3::new(
        direction.x() * distance,
        direction.y() * distance,
        direction.z() * distance,
    );

    // Rewind mis-wound profile wires (outer CCW around the extrusion, holes
    // CW) before building anything. The winding compensation further down
    // orients the SURFACES of a CW-wound profile correctly but emits the
    // mirrored wires as-is, producing a solid whose every wire winds against
    // its face flags. Such a solid passes validation (pairwise edge opposition
    // survives a global mirror) but breaks the face splitter in downstream
    // booleans, which trusts effective wire winding (the #1538 circle-insert
    // pocket rim).
    let input_wire_id = {
        let oes = topo.wire(input_wire_id)?.edges().to_vec();
        let pts = winding_sample_points(topo, &oes)?;
        if crate::winding::is_cw_winding(&pts, &offset) {
            rewound_wire(topo, input_wire_id)?
        } else {
            input_wire_id
        }
    };
    let inner_wire_ids = {
        let mut normalized = Vec::with_capacity(inner_wire_ids.len());
        for iw in inner_wire_ids {
            let oes = topo.wire(iw)?.edges().to_vec();
            let pts = winding_sample_points(topo, &oes)?;
            if crate::winding::inner_wire_is_cw(&pts, &offset) {
                normalized.push(iw);
            } else {
                normalized.push(rewound_wire(topo, iw)?);
            }
        }
        normalized
    };

    let (
        input_verts,
        input_positions,
        input_oriented,
        input_edge_ids,
        _top_verts,
        top_edge_ids,
        vertical_edge_ids,
    ) = extrude_wire_vertices_with(topo, input_wire_id, offset, /*exact_closed=*/ true)?;
    let n = input_verts.len();

    // Detect CW-wound outer wire (e.g. from brepjs polygon approximations).
    // CW winding makes `edge_dir.cross(offset)` point inward instead of outward;
    // the side-face surface builder uses this to flip side normals. Sample
    // along the edges (not just vertices) so a two-edge arc+line loop, whose
    // two endpoints alone give zero signed area, still winds correctly.
    let outer_winding_pts = winding_sample_points(topo, &input_oriented)?;
    let outer_is_cw = crate::winding::is_cw_winding(&outer_winding_pts, &offset);

    // Orient the cap-deriving normal by the extrusion direction, NOT the wire
    // winding. The two caps are at the input plane F and the swept plane F+offset;
    // the cap at F must face away from the sweep (−offset side) and the cap at
    // F+offset must face along it, regardless of how the profile wire was wound.
    // `bottom_surface`/`top_surface` below build the F-cap as −normal and the
    // F+offset-cap as +normal, so set `normal` to −normal whenever the extrusion
    // runs opposite the face normal (`normal·offset < 0`). This makes both cap
    // normals point outward for any winding (a CW profile extruded down — common
    // for brepjs dovetail tongues — previously got inside-out caps that broke the
    // downstream fuse). The cap wires stay consistent with the chosen normals
    // because the F-cap wire is the reversed profile and the F+offset-cap wire
    // keeps the profile winding.
    if let FaceSurface::Plane {
        ref mut normal,
        ref mut d,
    } = input_surface
        && normal.dot(offset) < 0.0
    {
        *normal = -*normal;
        *d = -*d;
    }

    let mut all_faces = Vec::with_capacity(n + 2 + inner_wire_ids.len() * 4);

    // Use the (possibly-split) edges so the bottom cap shares vertices
    // with the side faces, keeping the shell manifold.
    let reversed_bottom_edges: Vec<OrientedEdge> = input_oriented
        .iter()
        .rev()
        .map(|oe| OrientedEdge::new(oe.edge(), !oe.is_forward()))
        .collect();
    let bottom_wire =
        Wire::new(reversed_bottom_edges, true).map_err(crate::OperationsError::Topology)?;
    let bottom_wire_id = topo.add_wire(bottom_wire);

    let mut bottom_inner_wire_ids = Vec::with_capacity(inner_wire_ids.len());
    let mut top_inner_wire_ids = Vec::with_capacity(inner_wire_ids.len());

    let mut inner_wire_data: Vec<InnerWireData> = Vec::new();

    for &iw_id in &inner_wire_ids {
        let (
            _iw_verts,
            iw_positions,
            iw_oriented,
            iw_edge_ids,
            _iw_top_verts,
            iw_top_edge_ids,
            iw_vert_edge_ids,
        ) = extrude_wire_vertices_with(
            topo,
            iw_id,
            offset,
            inner_wire_is_single_closed_edge(topo, iw_id),
        )?;

        // Bottom inner wire: reversed winding (same as outer wire reversal).
        let reversed_inner_edges: Vec<OrientedEdge> = iw_oriented
            .iter()
            .rev()
            .map(|oe| OrientedEdge::new(oe.edge(), !oe.is_forward()))
            .collect();
        let bottom_inner_wire =
            Wire::new(reversed_inner_edges, true).map_err(crate::OperationsError::Topology)?;
        bottom_inner_wire_ids.push(topo.add_wire(bottom_inner_wire));

        // Top inner wire: same winding as bottom inner (reversed from original).
        let top_inner_edges: Vec<OrientedEdge> = iw_top_edge_ids
            .iter()
            .map(|&eid| OrientedEdge::new(eid, true))
            .collect();
        let top_inner_wire =
            Wire::new(top_inner_edges, true).map_err(crate::OperationsError::Topology)?;
        top_inner_wire_ids.push(topo.add_wire(top_inner_wire));

        inner_wire_data.push(InnerWireData {
            positions: iw_positions,
            oriented: iw_oriented,
            edge_ids: iw_edge_ids,
            top_edge_ids: iw_top_edge_ids,
            vertical_edge_ids: iw_vert_edge_ids,
        });
    }

    let bottom_surface = match &input_surface {
        FaceSurface::Plane { normal, .. } => {
            let bottom_normal = -*normal;
            let bottom_d = dot_normal_point(bottom_normal, input_positions[0]);
            FaceSurface::Plane {
                normal: bottom_normal,
                d: bottom_d,
            }
        }
        FaceSurface::Nurbs(nurbs) => FaceSurface::Nurbs(nurbs.clone()),
        other => other.clone(),
    };
    let bottom_face = cap_face(
        topo,
        bottom_wire_id,
        bottom_inner_wire_ids,
        bottom_surface,
        -offset,
    )?;
    all_faces.push(bottom_face);

    for i in 0..n {
        let next = (i + 1) % n;

        let p0 = input_positions[i];
        let p1 = input_positions[next];
        let (edge_curve, e_start, e_end) = {
            let e = topo.edge(input_edge_ids[i])?;
            (e.curve().clone(), e.start(), e.end())
        };
        let cs = topo.vertex(e_start)?.point();
        let ce = topo.vertex(e_end)?.point();
        let (surface, reversed) =
            side_face_surface(&edge_curve, p0, p1, cs, ce, offset, outer_is_cw)?;

        // A reversed face flips every edge's effective traversal, so the wire
        // must be built with reversed winding too, or the face traverses its
        // shared edges in the same effective sense as its neighbours.
        let side_wire = if reversed {
            Wire::new(
                vec![
                    OrientedEdge::new(vertical_edge_ids[i], true),
                    OrientedEdge::new(top_edge_ids[i], true),
                    OrientedEdge::new(vertical_edge_ids[next], false),
                    OrientedEdge::new(input_edge_ids[i], !input_oriented[i].is_forward()),
                ],
                true,
            )
        } else {
            Wire::new(
                vec![
                    OrientedEdge::new(input_edge_ids[i], input_oriented[i].is_forward()),
                    OrientedEdge::new(vertical_edge_ids[next], true),
                    OrientedEdge::new(top_edge_ids[i], false),
                    OrientedEdge::new(vertical_edge_ids[i], false),
                ],
                true,
            )
        }
        .map_err(crate::OperationsError::Topology)?;

        let side_wire_id = topo.add_wire(side_wire);

        let side_face = if reversed {
            topo.add_face(Face::new_reversed(side_wire_id, vec![], surface))
        } else {
            topo.add_face(Face::new(side_wire_id, vec![], surface))
        };
        all_faces.push(side_face);
    }

    // --- Inner wire side faces ---
    for iwd in &inner_wire_data {
        let iw_n = iwd.positions.len();

        // Detect inner wire winding direction relative to the face normal.
        // CW (negative signed area) is the standard B-Rep hole convention;
        // CCW (positive signed area) occurs when callers use math-convention
        // circle generation.  We support both.
        let is_cw =
            crate::winding::inner_wire_is_cw(&winding_sample_points(topo, &iwd.oriented)?, &offset);

        for i in 0..iw_n {
            let next = (i + 1) % iw_n;

            let p0 = iwd.positions[i];
            let p1 = iwd.positions[next];
            let (edge_curve, e_start, e_end) = {
                let e = topo.edge(iwd.edge_ids[i])?;
                (e.curve().clone(), e.start(), e.end())
            };
            let cs = topo.vertex(e_start)?.point();
            let ce = topo.vertex(e_end)?.point();
            // Inner wires have flipped winding relative to outer
            let inner_is_cw = !is_cw;
            let (surface, reversed) =
                side_face_surface(&edge_curve, p0, p1, cs, ce, offset, inner_is_cw)?;

            // A full closed circle passed through unsplit becomes one exact
            // cylinder wall, but its start==end vertex makes `edge_dir` zero, so
            // `side_face_surface` cannot derive the outward direction. A hole
            // wall always faces into the hole (toward the axis), i.e. opposite
            // the cylinder's natural outward radial normal, so force the flip.
            let reversed =
                reversed || (e_start == e_end && matches!(surface, FaceSurface::Cylinder(_)));

            // The two quad patterns below are each other's exact reversals.
            // The caps hold the input wires REVERSED (bottom) and forward
            // (top), so consistency requires the wall's EFFECTIVE bottom-edge
            // sense to equal the input orientation: pattern = CW exactly when
            // the face is reversed (effective = stored XOR is_reversed),
            // independent of the hole winding. The measured truth table: the
            // hollow box (rev=false) needs CCW where the old is_cw choice
            // gave CW (8 same-sense pairs), while the closed-circle wall
            // (forced rev=true) needs and had CW.
            let side_edges = if reversed {
                // "CW" pattern: traverse the quad up, across, down, back so a
                // rev=false face's normal points into the hole.
                vec![
                    OrientedEdge::new(iwd.vertical_edge_ids[i], true),
                    OrientedEdge::new(iwd.top_edge_ids[i], true),
                    OrientedEdge::new(iwd.vertical_edge_ids[next], false),
                    OrientedEdge::new(iwd.edge_ids[i], !iwd.oriented[i].is_forward()),
                ]
            } else {
                // "CCW" pattern: same winding as the outer side faces
                // (bottom-edge forward, right up, top back, left down).
                vec![
                    OrientedEdge::new(iwd.edge_ids[i], iwd.oriented[i].is_forward()),
                    OrientedEdge::new(iwd.vertical_edge_ids[next], true),
                    OrientedEdge::new(iwd.top_edge_ids[i], false),
                    OrientedEdge::new(iwd.vertical_edge_ids[i], false),
                ]
            };

            let side_wire =
                Wire::new(side_edges, true).map_err(crate::OperationsError::Topology)?;
            let side_wire_id = topo.add_wire(side_wire);

            let side_face = if reversed {
                topo.add_face(Face::new_reversed(side_wire_id, vec![], surface))
            } else {
                topo.add_face(Face::new(side_wire_id, vec![], surface))
            };
            all_faces.push(side_face);
        }
    }

    // --- Top face ---
    // Always use the split top_edge_ids so that the top cap shares vertices
    // and edges with the side faces, ensuring a closed (manifold) shell.
    let top_wire = Wire::new(
        top_edge_ids
            .iter()
            .map(|&eid| OrientedEdge::new(eid, true))
            .collect(),
        true,
    )
    .map_err(crate::OperationsError::Topology)?;
    let top_wire_id = topo.add_wire(top_wire);

    let top_surface = match &input_surface {
        FaceSurface::Plane { normal, .. } => {
            let top_d = dot_normal_point(*normal, input_positions[0] + offset);
            FaceSurface::Plane {
                normal: *normal,
                d: top_d,
            }
        }
        FaceSurface::Nurbs(nurbs) => {
            let translated_cps: Vec<Vec<Point3>> = nurbs
                .control_points()
                .iter()
                .map(|row| row.iter().map(|&p| p + offset).collect())
                .collect();
            let translated_surface = brepkit_math::nurbs::surface::NurbsSurface::new(
                nurbs.degree_u(),
                nurbs.degree_v(),
                nurbs.knots_u().to_vec(),
                nurbs.knots_v().to_vec(),
                translated_cps,
                nurbs.weights().to_vec(),
            )
            .map_err(crate::OperationsError::Math)?;
            FaceSurface::Nurbs(translated_surface)
        }
        FaceSurface::Cylinder(cyl) => FaceSurface::Cylinder(cyl.translated(offset)),
        FaceSurface::Cone(cone) => FaceSurface::Cone(cone.translated(offset)),
        FaceSurface::Sphere(sph) => FaceSurface::Sphere(sph.translated(offset)),
        FaceSurface::Torus(tor) => FaceSurface::Torus(tor.translated(offset)),
    };
    let top_face = cap_face(topo, top_wire_id, top_inner_wire_ids, top_surface, offset)?;
    all_faces.push(top_face);

    // Assemble shell and solid.
    let shell = Shell::new(all_faces).map_err(crate::OperationsError::Topology)?;
    let shell_id = topo.add_shell(shell);
    let solid = topo.add_solid(Solid::new(shell_id, vec![]));

    Ok(solid)
}

/// Translate an `EdgeCurve` by an offset vector.
///
/// # Errors
///
/// Returns an error if constructing the translated curve fails (should
/// never happen when translating a valid curve).
pub(crate) fn translate_edge_curve(
    curve: &EdgeCurve,
    offset: Vec3,
) -> Result<EdgeCurve, crate::OperationsError> {
    Ok(match curve {
        EdgeCurve::Line => EdgeCurve::Line,
        EdgeCurve::Circle(c) => {
            let new_center = c.center() + offset;
            EdgeCurve::Circle(
                brepkit_math::curves::Circle3D::with_axes(
                    new_center,
                    c.normal(),
                    c.radius(),
                    c.u_axis(),
                    c.v_axis(),
                )
                .map_err(crate::OperationsError::Math)?,
            )
        }
        EdgeCurve::Ellipse(e) => {
            let new_center = e.center() + offset;
            EdgeCurve::Ellipse(
                brepkit_math::curves::Ellipse3D::with_axes(
                    new_center,
                    e.normal(),
                    e.semi_major(),
                    e.semi_minor(),
                    e.u_axis(),
                    e.v_axis(),
                )
                .map_err(crate::OperationsError::Math)?,
            )
        }
        EdgeCurve::NurbsCurve(nc) => {
            let translated_cps: Vec<Point3> =
                nc.control_points().iter().map(|&p| p + offset).collect();
            EdgeCurve::NurbsCurve(
                brepkit_math::nurbs::curve::NurbsCurve::new(
                    nc.degree(),
                    nc.knots().to_vec(),
                    translated_cps,
                    nc.weights().to_vec(),
                )
                .map_err(crate::OperationsError::Math)?,
            )
        }
    })
}

#[cfg(test)]
mod tests;
