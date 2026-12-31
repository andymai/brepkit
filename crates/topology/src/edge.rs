//! Edge — a curve bounded by two vertices.

use brepkit_math::curves::{Circle3D, Ellipse3D, SIZE_LIMIT};
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::traits::ParametricCurve;
use brepkit_math::vec::{Point3, Vec3};

use crate::arena;
use crate::vertex::VertexId;

/// Typed handle for an [`Edge`] stored in an [`Arena`](crate::Arena).
pub type EdgeId = arena::Id<Edge>;

/// The geometric curve associated with an edge.
#[derive(Debug, Clone)]
pub enum EdgeCurve {
    /// A straight line segment (geometry is fully determined by the vertices).
    Line,
    /// A NURBS curve defining the edge geometry.
    NurbsCurve(NurbsCurve),
    /// A circular arc (or full circle when the edge is closed).
    Circle(Circle3D),
    /// An elliptical arc (or full ellipse when the edge is closed).
    Ellipse(Ellipse3D),
}

/// How far from 1 the length of a frame's axis may be, and how far from 0
/// the dot product of two of its axes. The frames of every primitive, in
/// every pose, and of every fixture are within 5e-15.
const FRAME_SLACK: f64 = 1e-6;

/// Whether `v` is finite and of unit length.
pub(crate) fn is_unit(v: Vec3) -> bool {
    [v.x(), v.y(), v.z()].iter().all(|c| c.is_finite()) && (v.length() - 1.0).abs() <= FRAME_SLACK
}

/// Whether `a`, `b` and `c` are unit axes at right angles that turn right
/// handed, `c` along `a` cross `b`. A conic runs counter-clockwise about
/// its normal, and a surface of revolution's parameters turn its normal
/// outward, only on such a frame; with two axes alike, a circle is a
/// segment.
pub(crate) fn is_frame(a: Vec3, b: Vec3, c: Vec3) -> bool {
    [a, b, c].into_iter().all(is_unit)
        && [a.dot(b), a.dot(c), b.dot(c)]
            .iter()
            .all(|d| d.abs() <= FRAME_SLACK)
        && a.cross(b).dot(c) > 0.0
}

/// Whether each coordinate of `p` is finite and at most
/// [`SIZE_LIMIT`] in magnitude.
pub(crate) fn is_bounded_point(p: Point3) -> bool {
    [p.x(), p.y(), p.z()].iter().all(|c| c.abs() <= SIZE_LIMIT)
}

/// Whether `r` is a positive length of at most [`SIZE_LIMIT`].
pub(crate) fn is_length(r: f64) -> bool {
    r > 0.0 && r <= SIZE_LIMIT
}

impl EdgeCurve {
    /// Whether the curve gives a finite point at each parameter of its
    /// domain, on the shape its type names. A curve read from data, and not
    /// built by a constructor, can hold any values.
    ///
    /// A NURBS curve passes [`NurbsCurve::is_well_formed`]. A circle's
    /// radius and an ellipse's semi-axes are positive, they and the centre's
    /// coordinates are at most [`SIZE_LIMIT`] in magnitude, and the two axes
    /// and the normal make a right-handed frame of unit axes at right
    /// angles. An ellipse's `semi_major` is at least its `semi_minor`, as its
    /// constructors give it: code that reads its size from `semi_major` alone
    /// needs that.
    #[must_use]
    pub fn is_well_formed(&self) -> bool {
        match self {
            Self::Line => true,
            Self::NurbsCurve(n) => n.is_well_formed(),
            Self::Circle(c) => {
                is_bounded_point(c.center())
                    && is_length(c.radius())
                    && is_frame(c.u_axis(), c.v_axis(), c.normal())
            }
            Self::Ellipse(e) => {
                is_bounded_point(e.center())
                    && is_length(e.semi_major())
                    && is_length(e.semi_minor())
                    && e.semi_minor() <= e.semi_major()
                    && is_frame(e.u_axis(), e.v_axis(), e.normal())
            }
        }
    }

    /// The same point set traversed the opposite way.
    ///
    /// A circle or ellipse runs counter-clockwise about its normal, so
    /// negating the normal and `v_axis` reverses it; a NURBS curve reverses
    /// its control net and weights and mirrors its knot vector about its
    /// domain.
    ///
    /// # Errors
    ///
    /// Returns a [`brepkit_math::MathError`] if the reversed curve cannot be
    /// rebuilt.
    pub fn reversed(&self) -> Result<Self, brepkit_math::MathError> {
        Ok(match self {
            Self::Line => Self::Line,
            Self::Circle(c) => Self::Circle(Circle3D::with_axes(
                c.center(),
                -c.normal(),
                c.radius(),
                c.u_axis(),
                -c.v_axis(),
            )?),
            Self::Ellipse(e) => Self::Ellipse(Ellipse3D::with_axes(
                e.center(),
                -e.normal(),
                e.semi_major(),
                e.semi_minor(),
                e.u_axis(),
                -e.v_axis(),
            )?),
            Self::NurbsCurve(nc) => {
                // Mirror about the valid domain, which an unclamped knot
                // vector's end knots overhang, so the domain maps onto itself.
                let (d0, d1) = ParametricCurve::domain(nc);
                let span = d0 + d1;
                let knots = nc.knots();
                Self::NurbsCurve(NurbsCurve::new(
                    nc.degree(),
                    knots.iter().rev().map(|&k| span - k).collect(),
                    nc.control_points().iter().rev().copied().collect(),
                    nc.weights().iter().rev().copied().collect(),
                )?)
            }
        })
    }

    /// Evaluate the curve at parameter `t`.
    ///
    /// `Line` has no stored geometry, so it linearly interpolates between
    /// `start` and `end` with `t` in `[0, 1]`. Circle, Ellipse, and NURBS
    /// dispatch to their [`ParametricCurve`] implementations.
    #[must_use]
    pub fn evaluate_with_endpoints(&self, t: f64, start: Point3, end: Point3) -> Point3 {
        match self {
            Self::Line => start + (end - start) * t,
            Self::Circle(c) => ParametricCurve::evaluate(c, t),
            Self::Ellipse(e) => ParametricCurve::evaluate(e, t),
            Self::NurbsCurve(n) => ParametricCurve::evaluate(n, t),
        }
    }

    /// Tangent vector at parameter `t`.
    ///
    /// For `Line`, returns the normalized `start → end` direction. For curves
    /// with stored geometry, dispatches to [`ParametricCurve::tangent`].
    #[must_use]
    pub fn tangent_with_endpoints(&self, t: f64, start: Point3, end: Point3) -> Vec3 {
        match self {
            Self::Line => {
                let dir = end - start;
                dir.normalize().unwrap_or(Vec3::new(1.0, 0.0, 0.0))
            }
            Self::Circle(c) => ParametricCurve::tangent(c, t),
            Self::Ellipse(e) => ParametricCurve::tangent(e, t),
            Self::NurbsCurve(n) => ParametricCurve::tangent(n, t),
        }
    }

    /// Parameter domain of this curve.
    ///
    /// `Line` uses `[0, 1]`. A closed Circle edge (`start ≈ end`) uses the
    /// full `[0, 2π]` domain from its frame's origin, and a closed Ellipse
    /// edge a full turn from its vertex. Open arcs project both endpoints onto
    /// the curve and return the CCW angular range `[a₀, a₁]` with `a₁ > a₀`,
    /// so sampling the domain traces exactly the trimmed arc rather than the
    /// full curve. A NURBS edge whose endpoints sit at the curve's natural
    /// ends uses the full knot span from its start vertex's end, so an edge
    /// stored against its curve gets `(d₁, d₀)` and `t₀` evaluates at its
    /// start; one whose endpoint projections fail to validate as a sub-span
    /// uses the full span. A validated open sub-span returns the projected
    /// `[t₀, t₁]` (descending when reversed) so the edge samples only its own
    /// piece of a shared curve. A descending domain traverses the curve
    /// against its derivative, so a directional tangent there is the
    /// opposite of [`Self::tangent_with_endpoints`].
    #[must_use]
    pub fn domain_with_endpoints(&self, start: Point3, end: Point3) -> (f64, f64) {
        const TAU: f64 = std::f64::consts::TAU;
        // Below this chord the endpoints are considered coincident and the
        // edge is treated as a closed (full) curve.
        const CLOSED_EPS: f64 = 1e-9;
        // NURBS whole-edge match band: split vertices on marched/fit curves sit
        // up to the fit error (~1e-6) off the exact curve, well above vertex
        // tolerance.
        const END_EPS: f64 = 1e-6;
        // NURBS sub-span on-curve band (the weld scale).
        const WELD_EPS: f64 = 1e-5;
        // How far a file's vertex may stand off its edge's curve and still
        // bound a piece of it: a file's edge tolerance.
        const FILE_EPS: f64 = 1e-4;
        // A piece of a much longer curve this short can have both its vertices
        // further off than that, by as much as the second.
        const SHORT_PIECE: f64 = 1.0;
        const SHORT_PIECE_EPS: f64 = 1e-2;
        // Two ends at one angle bound the whole curve, unless the sweep between
        // them, on a curve this wide, is what sets them apart. Far from the
        // origin, their coordinates' own rounding can look like such a sweep.
        let turn = |delta: f64, radius: f64| {
            let rounding = [start, end]
                .iter()
                .flat_map(|p| [p.x(), p.y(), p.z()])
                .fold(0.0_f64, |most, x| most.max(x.abs()))
                * (4.0 * f64::EPSILON);
            let set_apart = (0.5 * (start - end).length()).max(rounding);
            if delta < 1e-12 && radius * delta < set_apart {
                TAU
            } else {
                delta
            }
        };
        match self {
            Self::Line => (0.0, 1.0),
            Self::Circle(c) => {
                if (start - end).length() < CLOSED_EPS {
                    ParametricCurve::domain(c)
                } else {
                    let a0 = c.project(start);
                    let delta = (c.project(end) - a0).rem_euclid(TAU);
                    (a0, a0 + turn(delta, c.radius()))
                }
            }
            Self::Ellipse(e) => {
                if (start - end).length() < CLOSED_EPS {
                    // A closed ellipse runs a full turn from its vertex, which
                    // need not be its frame's origin (a plane section is
                    // anchored where it meets its wall's seam).
                    let a0 = e.project(start);
                    (a0, a0 + TAU)
                } else {
                    let a0 = e.project(start);
                    let delta = (e.project(end) - a0).rem_euclid(TAU);
                    (a0, a0 + turn(delta, e.semi_major().max(e.semi_minor())))
                }
            }
            Self::NurbsCurve(n) => {
                let (d0, d1) = ParametricCurve::domain(n);
                if (start - end).length() < CLOSED_EPS {
                    return (d0, d1);
                }
                let p0 = ParametricCurve::evaluate(n, d0);
                let p1 = ParametricCurve::evaluate(n, d1);
                if (p0 - start).length() < END_EPS && (p1 - end).length() < END_EPS {
                    return (d0, d1);
                }
                // An edge stored against its curve's direction runs the
                // whole curve backward, as a reversed sub-span does below.
                if (p0 - end).length() < END_EPS && (p1 - start).length() < END_EPS {
                    return (d1, d0);
                }
                let proj = |p| brepkit_math::nurbs::projection::project_point_to_curve(n, p, 1e-9);
                if let (Ok(pa), Ok(pb)) = (proj(start), proj(end)) {
                    // Accept a non-degenerate on-curve span. A reversed pair
                    // (`t₀ > t₁`, interpolation still traces start→end) is
                    // trusted only on a clearly OPEN curve: on a (nearly)
                    // closed curve a reversed projection pair is usually a
                    // seam-crossing forward sub-arc, and interpolating
                    // backward would trace the complement arc. Degenerate
                    // spans and off-curve endpoints keep the historical
                    // full-domain behaviour.
                    let dt = pb.parameter - pa.parameter;
                    let curve_open = (p0 - p1).length() >= WELD_EPS;
                    // On a closed curve a reversed pair is either that
                    // forward sub-arc across the seam or the sub-arc between
                    // the two run backward. Only the backward one has a
                    // `(t0, t1)` form; take it when it is the shorter way
                    // round (a piece of a closed intersection loop stored
                    // against the loop: read as the whole loop, every other
                    // point of the loop lay "on" it).
                    let backward_shorter = -dt <= 0.5 * (d1 - d0);
                    if pa.distance < WELD_EPS
                        && pb.distance < WELD_EPS
                        && dt.abs() > 1e-6 * (d1 - d0)
                        && (dt > 0.0 || curve_open || backward_shorter)
                    {
                        return (pa.parameter, pb.parameter);
                    }
                    // A file's vertices stand off its edge's curve by up to
                    // the edge's tolerance, past the weld band (4e-5 on a
                    // degree-7 piece of a longer section). On an open curve
                    // both ends within that read at their projections: read
                    // whole, the edge ran on to the curve's own ends, and the
                    // faces it bounds took in area past their vertices.
                    // That is taken only where the curve runs on past the
                    // vertices by more than a hundredth of the edge: a curve
                    // ending just past them reads whole, as it does in any
                    // scale, and its vertices take the gap as tolerance. The
                    // run-on is measured from the vertices' projections, so
                    // their offsets off the curve do not count toward it.
                    let chord = (end - start).length();
                    let runs_on = ((p0 - pa.point).length().max((p1 - pb.point).length()))
                        .min((p1 - pa.point).length().max((p0 - pb.point).length()));
                    if curve_open
                        && runs_on > 1e-2 * chord
                        && pa.distance < FILE_EPS
                        && pb.distance < FILE_EPS
                        && dt.abs() > 1e-6 * (d1 - d0)
                    {
                        return (pa.parameter, pb.parameter);
                    }
                    // A short piece of a longer curve can have both its
                    // vertices further off than that (2e-3 on a piece 0.07
                    // long, whose file gives the vertices the tolerance). It
                    // still reads at their projections where they lie within
                    // a twentieth of the edge's length of the curve, and the
                    // whole curve, run either way, misses one of them by a
                    // hundred times as far. A longer piece whose vertices
                    // both stand off is no file's edge but one a boolean is
                    // still splitting, which reads as it always has.
                    let off = pa.distance.max(pb.distance);
                    if curve_open
                        && chord < SHORT_PIECE
                        && off < (0.05 * chord).min(SHORT_PIECE_EPS)
                        && runs_on > 100.0 * off
                        && runs_on > chord
                        && dt.abs() > 1e-6 * (d1 - d0)
                        && ((pb.point - pa.point).length() - chord).abs() < 0.1 * chord
                    {
                        return (pa.parameter, pb.parameter);
                    }
                    // On an open curve, a piece from a point inside the curve
                    // to a vertex that stands off it past that band, beside
                    // one of the curve's own ends, runs to that end: a piece
                    // of a file's edge that a boolean split, whose vertex
                    // stands off the end of the edge's curve by the file's
                    // tolerance (5e-3, say). Read whole, the piece ran through
                    // the other pieces. The vertex lies within a hundredth of
                    // the piece's chord of that end, nearer it than the other
                    // end by more than the weld band, and its own projection
                    // lies on the piece. The curve runs on past the piece's
                    // other end by more than a file's tolerance, so the piece
                    // is not the whole curve run either way; a piece ending
                    // just short of the curve's other end still runs that
                    // way, and read whole it ran backwards. Any other such
                    // piece reads whole.
                    let snap = FILE_EPS.max(1e-2 * chord);
                    let to_end = |on: f64, on_point: Point3, off: Point3, foot: f64| {
                        let (to0, to1) = ((off - p0).length(), (off - p1).length());
                        if to0.min(to1) >= snap || (to0 - to1).abs() <= WELD_EPS {
                            return None;
                        }
                        let (t, other) = if to0 < to1 { (d0, p1) } else { (d1, p0) };
                        let runs_on = (other - on_point).length() > FILE_EPS;
                        let foot_on_piece = (foot - on) * (foot - t) <= 0.0;
                        (runs_on && foot_on_piece && (t - on).abs() > 1e-6 * (d1 - d0)).then_some(t)
                    };
                    let snapped = match (pa.distance < WELD_EPS, pb.distance < WELD_EPS) {
                        (true, false) => to_end(pa.parameter, pa.point, end, pb.parameter)
                            .map(|t| (pa.parameter, t)),
                        (false, true) => to_end(pb.parameter, pb.point, start, pa.parameter)
                            .map(|t| (t, pb.parameter)),
                        _ => None,
                    };
                    if curve_open && let Some(span) = snapped {
                        return span;
                    }
                    // The forward sub-arc across the seam has a `(t0, t1)`
                    // form too when it ends or starts on the closure point,
                    // which projects to the domain's start: it runs to the
                    // domain's end, or from its start (the last piece of a
                    // closed intersection loop split along it).
                    if !curve_open && pa.distance < WELD_EPS && pb.distance < WELD_EPS && dt < 0.0 {
                        if (end - p1).length() < WELD_EPS && d1 - pa.parameter > 1e-6 * (d1 - d0) {
                            return (pa.parameter, d1);
                        }
                        if (start - p0).length() < WELD_EPS && pb.parameter - d0 > 1e-6 * (d1 - d0)
                        {
                            return (d0, pb.parameter);
                        }
                    }
                }
                (d0, d1)
            }
        }
    }

    /// Whether the edge from `start` to `end` on this curve is the straight
    /// segment between them: a line, or a NURBS curve whose control points
    /// all lie within `tol` of that segment. With every weight positive the
    /// curve lies in its control points' hull, so it lies on the segment.
    #[must_use]
    pub fn is_straight_between(&self, start: Point3, end: Point3, tol: f64) -> bool {
        match self {
            Self::Line => true,
            Self::NurbsCurve(curve) => {
                let chord = end - start;
                let length2 = chord.dot(chord);
                if length2 <= tol * tol
                    || !curve.weights().iter().all(|w| w.is_finite() && *w > 0.0)
                {
                    return false;
                }
                curve.control_points().iter().all(|&p| {
                    let along = ((p - start).dot(chord) / length2).clamp(0.0, 1.0);
                    (start + chord * along - p).length() <= tol
                })
            }
            Self::Circle(_) | Self::Ellipse(_) => false,
        }
    }

    /// Type tag string for debugging and serialization.
    #[must_use]
    pub const fn type_tag(&self) -> &'static str {
        match self {
            Self::Line => "line",
            Self::Circle(_) => "circle",
            Self::Ellipse(_) => "ellipse",
            Self::NurbsCurve(_) => "nurbs_curve",
        }
    }
}

/// A topological edge: a curve bounded by a start and end vertex.
///
/// An edge where `start == end` is a closed (degenerate) edge such as
/// a full circle.
#[derive(Debug, Clone)]
pub struct Edge {
    /// The vertex at the start of the edge.
    start: VertexId,
    /// The vertex at the end of the edge.
    end: VertexId,
    /// The geometric curve of the edge.
    curve: EdgeCurve,
    /// Optional edge-specific tolerance. When `None`, the edge inherits the
    /// tolerance from its bounding vertices.
    tolerance: Option<f64>,
}

impl Edge {
    /// Creates a new edge between two vertices with the given curve.
    ///
    /// The edge tolerance defaults to `None`, meaning the edge inherits
    /// tolerance from its bounding vertices.
    #[must_use]
    pub const fn new(start: VertexId, end: VertexId, curve: EdgeCurve) -> Self {
        Self {
            start,
            end,
            curve,
            tolerance: None,
        }
    }

    /// Creates a new edge with an explicit tolerance.
    ///
    /// Pass `None` to inherit the vertex tolerance, or `Some(tol)` to set
    /// an edge-specific tolerance.
    #[must_use]
    pub const fn with_tolerance(
        start: VertexId,
        end: VertexId,
        curve: EdgeCurve,
        tol: Option<f64>,
    ) -> Self {
        Self {
            start,
            end,
            curve,
            tolerance: tol,
        }
    }

    /// Returns the start vertex of this edge.
    #[must_use]
    pub const fn start(&self) -> VertexId {
        self.start
    }

    /// Returns the end vertex of this edge.
    #[must_use]
    pub const fn end(&self) -> VertexId {
        self.end
    }

    /// Returns a reference to the curve geometry of this edge.
    #[must_use]
    pub const fn curve(&self) -> &EdgeCurve {
        &self.curve
    }

    /// Returns `true` if the edge is closed (start equals end).
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.start == self.end
    }

    /// Sets the start vertex of this edge.
    pub fn set_start(&mut self, start: VertexId) {
        self.start = start;
    }

    /// Sets the end vertex of this edge.
    pub fn set_end(&mut self, end: VertexId) {
        self.end = end;
    }

    /// Sets the curve geometry of this edge.
    pub fn set_curve(&mut self, curve: EdgeCurve) {
        self.curve = curve;
    }

    /// Returns the edge-specific tolerance, or `None` if the edge inherits
    /// tolerance from its bounding vertices.
    #[must_use]
    pub const fn tolerance(&self) -> Option<f64> {
        self.tolerance
    }

    /// Sets the edge-specific tolerance.
    ///
    /// Pass `None` to revert to inheriting the vertex tolerance.
    pub fn set_tolerance(&mut self, tol: Option<f64>) {
        self.tolerance = tol;
    }

    /// Returns the effective tolerance for this edge.
    ///
    /// If the edge has its own tolerance, that value is returned. Otherwise
    /// the provided `vertex_tol` (typically the maximum of the two bounding
    /// vertex tolerances) is used as a fallback.
    #[must_use]
    pub fn effective_tolerance(&self, vertex_tol: f64) -> f64 {
        self.tolerance.unwrap_or(vertex_tol)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use crate::arena::Arena;
    use crate::vertex::Vertex;
    use brepkit_math::vec::Point3;

    /// A piece of an open B-spline section from a point on it to a vertex
    /// standing 5e-3 off the curve's end (a file's vertex, off its face's
    /// surface by its tolerance) runs from that point to the curve's end:
    /// read whole, it would be the whole curve, through the other piece.
    #[test]
    fn a_piece_to_a_vertex_off_the_curve_s_end_ends_there() {
        let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let curve = EdgeCurve::NurbsCurve(
            brepkit_math::nurbs::curve::NurbsCurve::new(
                2,
                knots,
                vec![
                    Point3::new(0.0, 0.0, 0.0),
                    Point3::new(5.0, 10.0, 0.0),
                    Point3::new(10.0, 0.0, 0.0),
                ],
                vec![1.0; 3],
            )
            .unwrap(),
        );
        let middle = curve.evaluate_with_endpoints(
            0.5,
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(10.0, 0.0, 0.0),
        );
        let off = Point3::new(10.0, 0.0, 5e-3);
        let (t0, t1) = curve.domain_with_endpoints(middle, off);
        assert!(
            (t0 - 0.5).abs() < 1e-9 && (t1 - 1.0).abs() < 1e-12,
            "{t0} {t1}"
        );
        let (t0, t1) = curve.domain_with_endpoints(Point3::new(0.0, 0.0, -5e-3), middle);
        assert!(t0.abs() < 1e-12 && (t1 - 0.5).abs() < 1e-9, "{t0} {t1}");
        // Both ends off the curve: nothing to read the piece from.
        assert_eq!(
            curve.domain_with_endpoints(Point3::new(0.0, 0.0, -5e-3), off),
            (0.0, 1.0)
        );
    }

    /// A curve whose two ends lie 1e-3 apart, both within a hundredth of the
    /// piece's chord of a vertex 5e-3 off them: the piece runs to the nearer
    /// end, either way along the curve. With the vertex as near one end as
    /// the other, the piece reads whole.
    #[test]
    fn a_piece_runs_to_the_nearer_of_two_close_curve_ends() {
        let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let curve = EdgeCurve::NurbsCurve(
            NurbsCurve::new(
                3,
                knots,
                vec![
                    Point3::new(0.0, 0.0, 0.0),
                    Point3::new(10.0, 0.0, 0.0),
                    Point3::new(0.0, 10.0, 0.0),
                    Point3::new(0.0, 1e-3, 0.0),
                ],
                vec![1.0; 4],
            )
            .unwrap(),
        );
        let EdgeCurve::NurbsCurve(n) = &curve else {
            unreachable!()
        };
        let inside = n.evaluate(0.75);
        let off = Point3::new(0.0, 1e-3, 5e-3);
        let (t0, t1) = curve.domain_with_endpoints(inside, off);
        assert!(
            (t0 - 0.75).abs() < 1e-9 && (t1 - 1.0).abs() < 1e-12,
            "{t0} {t1}"
        );
        let (t0, t1) = curve.domain_with_endpoints(off, inside);
        assert!(
            (t0 - 1.0).abs() < 1e-12 && (t1 - 0.75).abs() < 1e-9,
            "{t0} {t1}"
        );
        let midway = Point3::new(0.0, 5e-4, 5e-3);
        assert_eq!(curve.domain_with_endpoints(inside, midway), (0.0, 1.0));
    }

    /// A whole curve run against its edge, one vertex on its end and the
    /// other 2e-5 off its other end, reads whole and forward: it has no
    /// point inside it to run a piece from.
    #[test]
    fn a_whole_curve_run_backward_past_the_band_reads_whole() {
        let curve = EdgeCurve::NurbsCurve(
            NurbsCurve::new(
                1,
                vec![0.0, 0.0, 1.0, 1.0],
                vec![Point3::new(2.0, 0.0, 0.0), Point3::new(0.0, 0.0, 2e-5)],
                vec![1.0; 2],
            )
            .unwrap(),
        );
        let (o, x) = (Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0));
        assert_eq!(curve.domain_with_endpoints(o, x), (0.0, 1.0));
        assert_eq!(curve.domain_with_endpoints(x, o), (0.0, 1.0));
    }

    /// A vertex within a hundredth of the piece's chord of the curve's end,
    /// which lies nearer a point of the curve off the piece that would run
    /// to that end, is not read as the end: the piece reads whole.
    #[test]
    fn a_piece_whose_vertex_projects_off_it_reads_whole() {
        let curve = EdgeCurve::NurbsCurve(
            NurbsCurve::new(
                1,
                vec![0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0],
                vec![
                    Point3::new(0.0, 0.0, 0.0),
                    Point3::new(10.0, 0.0, 0.0),
                    Point3::new(10.0, 10.0, 0.0),
                    Point3::new(0.0, 10.0, 0.0),
                    Point3::new(5.0, 0.05, 0.0),
                ],
                vec![1.0; 5],
            )
            .unwrap(),
        );
        let corner = Point3::new(10.0, 10.0, 0.0);
        let off = Point3::new(5.0, 0.01, 0.0);
        assert_eq!(curve.domain_with_endpoints(corner, off), (0.0, 1.0));
    }

    /// A line, and a NURBS curve whose control points lie on the segment
    /// between its ends, are straight; a NURBS curve with a control point
    /// off the segment, or past its end, is not, and neither is an arc.
    #[test]
    fn is_straight_between_reads_the_control_points() {
        let (a, b) = (Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0));
        let nurbs = |points: Vec<Point3>| {
            let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
            EdgeCurve::NurbsCurve(NurbsCurve::new(2, knots, points, vec![1.0; 3]).unwrap())
        };
        assert!(EdgeCurve::Line.is_straight_between(a, b, 1e-9));
        let on = nurbs(vec![a, Point3::new(0.5, 0.0, 0.0), b]);
        assert!(on.is_straight_between(a, b, 1e-9));
        let off = nurbs(vec![a, Point3::new(1.0, 1e-6, 0.0), b]);
        assert!(!off.is_straight_between(a, b, 1e-9));
        let past = nurbs(vec![a, Point3::new(3.0, 0.0, 0.0), b]);
        assert!(!past.is_straight_between(a, b, 1e-9));
        let arc = EdgeCurve::Circle(
            Circle3D::new(Point3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0).unwrap(),
        );
        assert!(!arc.is_straight_between(a, b, 1e-9));
    }

    /// A circle or ellipse is well formed only on a right-handed frame of
    /// unit axes at right angles: with its two axes alike it is a segment,
    /// and with its normal turned round it runs the other way about it.
    #[test]
    fn a_conic_needs_a_right_handed_unit_frame() {
        let o = Point3::new(1.0, 2.0, 3.0);
        let (x, y, z) = (
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        );
        let circle = |n, u, v| EdgeCurve::Circle(Circle3D::with_axes(o, n, 2.0, u, v).unwrap());
        let ellipse =
            |n, u, v| EdgeCurve::Ellipse(Ellipse3D::with_axes(o, n, 2.0, 1.0, u, v).unwrap());
        let tilted = Vec3::new(1.0, 1e-3, 0.0).normalize().unwrap();
        for (n, u, v, good) in [
            (z, x, y, true),
            (x, y, z, true),
            (z, x, x, false),
            (-z, x, y, false),
            (z, tilted, y, false),
            (z * 2.0, x, y, false),
        ] {
            assert_eq!(circle(n, u, v).is_well_formed(), good, "{n:?} {u:?} {v:?}");
            assert_eq!(ellipse(n, u, v).is_well_formed(), good, "{n:?} {u:?} {v:?}");
        }
        assert!(
            EdgeCurve::Circle(Circle3D::new(o, Vec3::new(1.0, -2.0, 0.5), 3.0).unwrap())
                .is_well_formed()
        );
    }

    /// The constructors put an ellipse's larger semi-axis on `u_axis`, and
    /// code that reads its size from `semi_major` alone relies on that
    /// order. An ellipse read from data with the smaller one first is not
    /// well formed.
    #[test]
    fn an_ellipse_with_its_smaller_axis_first_is_not_well_formed() {
        let o = Point3::new(1.0, 2.0, 3.0);
        let (x, y, z) = (
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        );
        let ellipse = |a, b| EdgeCurve::Ellipse(Ellipse3D::with_axes(o, z, a, b, x, y).unwrap());
        assert!(!ellipse(1.0, 4.0).is_well_formed());
        assert!(ellipse(4.0, 1.0).is_well_formed());
        assert!(ellipse(4.0, 4.0).is_well_formed());
    }

    /// A conic is well formed only while each point it gives is finite: its
    /// centre's coordinates and its radii are at most
    /// [`brepkit_math::curves::SIZE_LIMIT`]. With both at the largest float,
    /// a point is not finite.
    #[test]
    fn a_conic_past_the_size_limit_is_not_well_formed() {
        use brepkit_math::curves::SIZE_LIMIT;
        let (x, y, z) = (
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        );
        let circle = |c: f64, r| Circle3D::with_axes(Point3::new(c, 0.0, 0.0), z, r, x, y).unwrap();
        let ellipse =
            |c: f64, a| Ellipse3D::with_axes(Point3::new(c, 0.0, 0.0), z, a, 1.0, x, y).unwrap();
        let far = circle(f64::MAX, f64::MAX).evaluate(0.0);
        assert!(!far.x().is_finite(), "{far:?}");
        for (c, r, good) in [
            (SIZE_LIMIT, SIZE_LIMIT, true),
            (-SIZE_LIMIT, 1.0, true),
            (SIZE_LIMIT * 2.0, 1.0, false),
            (-SIZE_LIMIT * 2.0, 1.0, false),
            (0.0, SIZE_LIMIT * 2.0, false),
            (f64::MAX, f64::MAX, false),
        ] {
            assert_eq!(
                EdgeCurve::Circle(circle(c, r)).is_well_formed(),
                good,
                "{c} {r}"
            );
            assert_eq!(
                EdgeCurve::Ellipse(ellipse(c, r)).is_well_formed(),
                good,
                "{c} {r}"
            );
        }
    }

    fn make_test_vertices() -> (VertexId, VertexId) {
        let mut arena: Arena<Vertex> = Arena::new();
        let v0 = arena.alloc(Vertex::new(Point3::new(0.0, 0.0, 0.0), 1e-7));
        let v1 = arena.alloc(Vertex::new(Point3::new(1.0, 0.0, 0.0), 1e-7));
        (v0, v1)
    }

    #[test]
    fn new_defaults_tolerance_to_none() {
        let (v0, v1) = make_test_vertices();
        let edge = Edge::new(v0, v1, EdgeCurve::Line);
        assert!(edge.tolerance().is_none());
    }

    #[test]
    fn with_tolerance_stores_value() {
        let (v0, v1) = make_test_vertices();
        let edge = Edge::with_tolerance(v0, v1, EdgeCurve::Line, Some(1e-5));
        assert_eq!(edge.tolerance(), Some(1e-5));
    }

    #[test]
    fn with_tolerance_none() {
        let (v0, v1) = make_test_vertices();
        let edge = Edge::with_tolerance(v0, v1, EdgeCurve::Line, None);
        assert!(edge.tolerance().is_none());
    }

    #[test]
    fn set_tolerance_round_trip() {
        let (v0, v1) = make_test_vertices();
        let mut edge = Edge::new(v0, v1, EdgeCurve::Line);

        edge.set_tolerance(Some(0.001));
        assert_eq!(edge.tolerance(), Some(0.001));

        edge.set_tolerance(None);
        assert!(edge.tolerance().is_none());
    }

    #[test]
    fn effective_tolerance_uses_own_when_set() {
        let (v0, v1) = make_test_vertices();
        let edge = Edge::with_tolerance(v0, v1, EdgeCurve::Line, Some(1e-5));
        assert!((edge.effective_tolerance(1e-7) - 1e-5).abs() < f64::EPSILON);
    }

    #[test]
    fn effective_tolerance_falls_back_to_vertex_tol() {
        let (v0, v1) = make_test_vertices();
        let edge = Edge::new(v0, v1, EdgeCurve::Line);
        assert!((edge.effective_tolerance(1e-7) - 1e-7).abs() < f64::EPSILON);
    }

    fn open_nurbs() -> EdgeCurve {
        let pts = [
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 1.0, 0.0),
            Point3::new(2.0, 1.5, 0.0),
            Point3::new(3.0, 1.0, 0.0),
            Point3::new(4.0, 0.0, 0.0),
        ];
        EdgeCurve::NurbsCurve(brepkit_math::nurbs::fitting::interpolate(&pts, 3).unwrap())
    }

    fn assert_full_domain(got: (f64, f64), d0: f64, d1: f64) {
        assert!(
            (got.0 - d0).abs() < f64::EPSILON,
            "t0={} expected {d0}",
            got.0
        );
        assert!(
            (got.1 - d1).abs() < f64::EPSILON,
            "t1={} expected {d1}",
            got.1
        );
    }

    /// A whole edge spans the full domain in its own direction: stored
    /// against its curve (a boolean's section edge reused backward), it runs
    /// the domain backward, so a consumer sampling from `t0` starts at the
    /// edge's start vertex.
    #[test]
    fn nurbs_domain_whole_edge_runs_the_full_span_its_own_way() {
        let curve = open_nurbs();
        let EdgeCurve::NurbsCurve(n) = &curve else {
            unreachable!()
        };
        let (d0, d1) = brepkit_math::traits::ParametricCurve::domain(n);
        let p0 = brepkit_math::traits::ParametricCurve::evaluate(n, d0);
        let p1 = brepkit_math::traits::ParametricCurve::evaluate(n, d1);
        assert_full_domain(curve.domain_with_endpoints(p0, p1), d0, d1);
        let (t0, t1) = curve.domain_with_endpoints(p1, p0);
        assert_full_domain((t0, t1), d1, d0);
        assert!((curve.evaluate_with_endpoints(t0, p1, p0) - p1).length() < 1e-12);
    }

    #[test]
    fn nurbs_domain_forward_sub_span_is_trimmed() {
        let curve = open_nurbs();
        let EdgeCurve::NurbsCurve(n) = &curve else {
            unreachable!()
        };
        let (d0, d1) = brepkit_math::traits::ParametricCurve::domain(n);
        let ta = d0 + 0.25 * (d1 - d0);
        let tb = d0 + 0.7 * (d1 - d0);
        let pa = brepkit_math::traits::ParametricCurve::evaluate(n, ta);
        let pb = brepkit_math::traits::ParametricCurve::evaluate(n, tb);
        let (t0, t1) = curve.domain_with_endpoints(pa, pb);
        assert!((t0 - ta).abs() < 1e-6, "t0={t0} expected {ta}");
        assert!((t1 - tb).abs() < 1e-6, "t1={t1} expected {tb}");
        // The trimmed domain evaluates back to the endpoints, so a consumer
        // sampling it traces only the edge's own piece of the shared curve.
        let s = curve.evaluate_with_endpoints(t0, pa, pb);
        let e = curve.evaluate_with_endpoints(t1, pa, pb);
        assert!((s - pa).length() < 1e-6);
        assert!((e - pb).length() < 1e-6);
    }

    #[test]
    fn nurbs_domain_reversed_sub_span_on_open_curve_trims_backward() {
        let curve = open_nurbs();
        let EdgeCurve::NurbsCurve(n) = &curve else {
            unreachable!()
        };
        let (d0, d1) = brepkit_math::traits::ParametricCurve::domain(n);
        let ta = d0 + 0.25 * (d1 - d0);
        let tb = d0 + 0.7 * (d1 - d0);
        let pa = brepkit_math::traits::ParametricCurve::evaluate(n, ta);
        let pb = brepkit_math::traits::ParametricCurve::evaluate(n, tb);
        // Edge runs pb -> pa (reversed relative to curve parameterization):
        // the trimmed domain keeps t0 > t1 so t0->t1 interpolation still
        // traces start -> end.
        let (t0, t1) = curve.domain_with_endpoints(pb, pa);
        assert!(t0 > t1, "expected reversed span, got ({t0}, {t1})");
        assert!((curve.evaluate_with_endpoints(t0, pb, pa) - pb).length() < 1e-6);
        assert!((curve.evaluate_with_endpoints(t1, pb, pa) - pa).length() < 1e-6);
    }

    #[test]
    fn nurbs_domain_reversed_pair_on_closed_curve_reads_the_shorter_way() {
        // A closed fitted loop: a reversed projection pair is the backward
        // sub-arc between them or the forward one across the seam. The
        // backward one, when it is the shorter way round, is the edge's span
        // (a piece of a closed intersection loop stored against the loop);
        // the forward one has no (t0, t1) form, so the full domain stands.
        let pts: Vec<Point3> = (0..=12)
            .map(|k| {
                let a = std::f64::consts::TAU * f64::from(k) / 12.0;
                Point3::new(a.cos(), a.sin(), 0.0)
            })
            .collect();
        let n = brepkit_math::nurbs::fitting::interpolate(&pts, 3).unwrap();
        let (d0, d1) = brepkit_math::traits::ParametricCurve::domain(&n);
        let ta = d0 + 0.6 * (d1 - d0);
        let tb = d0 + 0.2 * (d1 - d0);
        let pa = brepkit_math::traits::ParametricCurve::evaluate(&n, ta);
        let pb = brepkit_math::traits::ParametricCurve::evaluate(&n, tb);
        let curve = EdgeCurve::NurbsCurve(n.clone());
        let (t0, t1) = curve.domain_with_endpoints(pa, pb);
        assert!(
            (t0 - ta).abs() < 1e-6 && (t1 - tb).abs() < 1e-6,
            "got ({t0}, {t1})"
        );
        // Across the seam the forward way is the shorter one.
        let tc = d0 + 0.9 * (d1 - d0);
        let pc = brepkit_math::traits::ParametricCurve::evaluate(&n, tc);
        assert_full_domain(curve.domain_with_endpoints(pc, pb), d0, d1);
    }

    /// A file's vertices stand off their edge's curve by up to the edge's
    /// tolerance, past the weld band: the edge is still the piece between
    /// them, not the whole curve.
    #[test]
    fn nurbs_domain_ends_a_file_s_tolerance_off_the_curve_are_trimmed() {
        let curve = open_nurbs();
        let EdgeCurve::NurbsCurve(n) = &curve else {
            unreachable!()
        };
        let (d0, d1) = brepkit_math::traits::ParametricCurve::domain(n);
        let ta = d0 + 0.25 * (d1 - d0);
        let tb = d0 + 0.7 * (d1 - d0);
        let off = Vec3::new(0.0, 0.0, 4e-5);
        let pa = brepkit_math::traits::ParametricCurve::evaluate(n, ta);
        let pb = brepkit_math::traits::ParametricCurve::evaluate(n, tb) + off;
        for (start, end, want) in [(pa, pb, (ta, tb)), (pb, pa, (tb, ta))] {
            let (t0, t1) = curve.domain_with_endpoints(start, end);
            assert!(
                (t0 - want.0).abs() < 1e-6 && (t1 - want.1).abs() < 1e-6,
                "got ({t0}, {t1}), expected {want:?}"
            );
        }
    }

    /// A curve that ends just past its vertices reads whole, however far the
    /// vertices stand off it, so a scaled copy of the edge reads the same.
    #[test]
    fn nurbs_domain_ignores_the_vertex_offsets_when_the_curve_barely_runs_on() {
        for s in [1.0, 25.4] {
            let curve = EdgeCurve::NurbsCurve(
                brepkit_math::nurbs::curve::NurbsCurve::new(
                    1,
                    vec![0.0, 0.0, 1.0, 1.0],
                    vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.002 * s, 0.0, 0.0)],
                    vec![1.0; 2],
                )
                .unwrap(),
            );
            let a = Point3::new(0.000_01 * s, 0.0, 4e-5 * s);
            let b = Point3::new(0.001_99 * s, 0.0, 4e-5 * s);
            assert_eq!(curve.domain_with_endpoints(a, b), (0.0, 1.0), "scale {s}");
            assert_eq!(curve.domain_with_endpoints(b, a), (0.0, 1.0), "scale {s}");
        }
    }

    /// A file keeps a piece 0.07 long of a curve 10 long, its vertices up to
    /// 2e-3 off the curve, their own tolerance in the file. Read whole, the
    /// edge ran millimetres past both of them.
    #[test]
    fn a_short_piece_with_both_vertices_off_the_curve_reads_as_the_piece() {
        // A gentle cubic arc, about 10 long, turned and mirrored.
        let poles = [
            [0.0, 0.0, 0.0],
            [3.0, 1.0, 0.2],
            [7.0, 1.0, -0.2],
            [10.0, 0.0, 0.0],
        ];
        let poses: [fn([f64; 3]) -> Point3; 3] = [
            |p| Point3::new(p[0], p[1], p[2]),
            |p| {
                let (s, c) = 0.7_f64.sin_cos();
                Point3::new(p[0] * c - p[1] * s - 80.0, p[0] * s + p[1] * c, p[2] + 40.0)
            },
            |p| Point3::new(-p[2], p[0], p[1]),
        ];
        for (k, pose) in poses.iter().enumerate() {
            let nurbs = brepkit_math::nurbs::curve::NurbsCurve::new(
                3,
                vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                poles.iter().map(|&p| pose(p)).collect(),
                vec![1.0; 4],
            )
            .unwrap();
            let curve = EdgeCurve::NurbsCurve(nurbs.clone());
            let (t0, t1) = (0.4, 0.407);
            // Off the curve square to it.
            let off = |t: f64, by: f64| {
                let along = nurbs.derivatives(t, 1)[1];
                let side = along
                    .cross(Vec3::new(0.3, 0.4, 0.5))
                    .normalize()
                    .unwrap_or(Vec3::new(0.0, 0.0, 1.0));
                nurbs.evaluate(t) + side * by
            };
            let (a, b) = (off(t0, 1.2e-4), off(t1, 2.2e-3));
            for (start, end, want) in [(a, b, (t0, t1)), (b, a, (t1, t0))] {
                let got = curve.domain_with_endpoints(start, end);
                assert!(
                    (got.0 - want.0).abs() < 1e-5 && (got.1 - want.1).abs() < 1e-5,
                    "pose {k}: read {got:?} for {want:?}"
                );
            }
            // As far off as a third of its own length, it is no such piece.
            let far = curve.domain_with_endpoints(off(t0, 0.024), off(t1, 0.024));
            assert_eq!(far, (0.0, 1.0), "pose {k}");
            // Nor is a longer one: a boolean's own pieces stand off so.
            let long = curve.domain_with_endpoints(off(t0, 4e-4), off(0.6, 2.2e-3));
            assert_eq!(long, (0.0, 1.0), "pose {k}");
        }
    }

    /// Half a micron along a circle a kilometre wide is a turn of 5e-13: a
    /// short arc, where a vertex as far off the curve bounds the whole of it.
    #[test]
    fn a_tiny_turn_of_a_wide_conic_is_no_whole_one() {
        const TAU: f64 = std::f64::consts::TAU;
        let (o, z) = (Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0));
        let circle = EdgeCurve::Circle(Circle3D::new(o, z, 1e6).unwrap());
        let ellipse = EdgeCurve::Ellipse(Ellipse3D::new(o, z, 1e6, 9e5).unwrap());
        for curve in [circle, ellipse] {
            let at = |t: f64| curve.evaluate_with_endpoints(t, o, o);
            let start = at(0.0);
            let (t0, t1) = curve.domain_with_endpoints(start, at(5e-13));
            assert!(t1 - t0 < 1e-12, "{}: {}", curve.type_tag(), t1 - t0);
            let off = start + (start - o) * 5e-13;
            let (t0, t1) = curve.domain_with_endpoints(start, off);
            assert!(
                (t1 - t0 - TAU).abs() < 1e-9,
                "{}: {}",
                curve.type_tag(),
                t1 - t0
            );
        }
    }

    /// Far from the origin, two vertices at one angle can project a rounding
    /// apart: they still bound the whole circle.
    #[test]
    fn rounding_far_from_the_origin_is_no_tiny_turn() {
        const TAU: f64 = std::f64::consts::TAU;
        let (o, z) = (Point3::new(1e9, 1e9, 0.0), Vec3::new(0.0, 0.0, 1.0));
        let circle = EdgeCurve::Circle(Circle3D::new(o, z, 1e6).unwrap());
        let ellipse = EdgeCurve::Ellipse(Ellipse3D::new(o, z, 1e6, 9e5).unwrap());
        for k in 0..1000 {
            let angle = TAU * f64::from(k) / 1000.0;
            for (curve, minor) in [(&circle, 1e6), (&ellipse, 9e5)] {
                let out = Vec3::new(1e6 * angle.cos(), minor * angle.sin(), 0.0);
                let (outer, inner) = (o + out * (1.0 + 5e-14), o + out * (1.0 - 5e-14));
                let (t0, t1) = curve.domain_with_endpoints(outer, inner);
                let turn = t1 - t0;
                assert!(turn > 1.0, "{} at {angle}: {turn:e}", curve.type_tag());
            }
        }
    }

    /// A piece from a point on the curve just past its start to a vertex
    /// standing off the curve's end past the weld band runs to that end: it
    /// is not the whole curve, which would run back through the start.
    #[test]
    fn nurbs_piece_from_near_its_start_to_a_vertex_off_its_end() {
        let curve = open_nurbs();
        let EdgeCurve::NurbsCurve(n) = &curve else {
            unreachable!()
        };
        let (d0, d1) = n.domain();
        let t = d0 + 0.002 * (d1 - d0);
        let start = n.evaluate(t);
        let end = n.evaluate(d1) + Vec3::new(0.0, 0.0, 1e-3);
        let (t0, t1) = curve.domain_with_endpoints(start, end);
        assert!(
            (t0 - t).abs() < 1e-9 && (t1 - d1).abs() < 1e-12,
            "({t0}, {t1})"
        );
        let (t0, t1) = curve.domain_with_endpoints(end, start);
        assert!(
            (t0 - d1).abs() < 1e-12 && (t1 - t).abs() < 1e-9,
            "({t0}, {t1})"
        );
    }

    #[test]
    fn nurbs_domain_off_curve_endpoints_fall_back_to_full_domain() {
        let curve = open_nurbs();
        let EdgeCurve::NurbsCurve(n) = &curve else {
            unreachable!()
        };
        let (d0, d1) = brepkit_math::traits::ParametricCurve::domain(n);
        let ta = d0 + 0.25 * (d1 - d0);
        let tb = d0 + 0.7 * (d1 - d0);
        let off = Vec3::new(0.0, 0.0, 1.0) * 0.5;
        let pa = brepkit_math::traits::ParametricCurve::evaluate(n, ta) + off;
        let pb = brepkit_math::traits::ParametricCurve::evaluate(n, tb) + off;
        assert_full_domain(curve.domain_with_endpoints(pa, pb), d0, d1);
    }

    #[test]
    fn reversed_curves_trace_the_same_points_backwards() {
        use brepkit_math::traits::ParametricCurve;
        let center = Point3::new(1.0, -2.0, 0.5);
        let normal = Vec3::new(0.2, 0.3, 1.0);
        let circle = EdgeCurve::Circle(Circle3D::new(center, normal, 1.5).unwrap());
        let ellipse = EdgeCurve::Ellipse(Ellipse3D::new(center, normal, 2.0, 0.7).unwrap());
        for curve in [circle, ellipse] {
            let back = curve.reversed().unwrap();
            let (p, q) = match (&curve, &back) {
                (EdgeCurve::Circle(a), EdgeCurve::Circle(b)) => (
                    [0.3, 1.9, 4.4].map(|t| a.evaluate(t)),
                    [0.3, 1.9, 4.4].map(|t| b.evaluate(-t)),
                ),
                (EdgeCurve::Ellipse(a), EdgeCurve::Ellipse(b)) => (
                    [0.3, 1.9, 4.4].map(|t| a.evaluate(t)),
                    [0.3, 1.9, 4.4].map(|t| b.evaluate(-t)),
                ),
                _ => unreachable!(),
            };
            for (a, b) in p.iter().zip(&q) {
                assert!((*a - *b).length() < 1e-12, "{a:?} vs {b:?}");
            }
        }

        let EdgeCurve::NurbsCurve(n) = open_nurbs() else {
            unreachable!()
        };
        let unclamped = NurbsCurve::new(
            2,
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.0, 2.0, 0.0),
                Point3::new(3.0, 2.0, 1.0),
                Point3::new(4.0, 0.0, 0.0),
            ],
            vec![1.0, 0.8, 1.2, 1.0],
        )
        .unwrap();
        for n in [n, unclamped] {
            let EdgeCurve::NurbsCurve(r) = EdgeCurve::NurbsCurve(n.clone()).reversed().unwrap()
            else {
                unreachable!()
            };
            let (d0, d1) = ParametricCurve::domain(&n);
            assert_eq!(ParametricCurve::domain(&r), (d0, d1));
            for f in [0.0, 0.3, 0.8, 1.0] {
                let t = d0 + f * (d1 - d0);
                let (a, b) = (
                    ParametricCurve::evaluate(&n, t),
                    ParametricCurve::evaluate(&r, d0 + d1 - t),
                );
                assert!((a - b).length() < 1e-12, "{a:?} vs {b:?}");
            }
        }
    }
}
