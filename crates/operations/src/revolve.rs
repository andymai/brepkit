//! Revolution of a planar profile around an axis to create solids of revolution.
//!
//! Revolve rotates a planar face around an arbitrary axis to produce cylinders,
//! cones, torus-like shapes, and other bodies of revolution. The swept side
//! surfaces are represented as rational NURBS (degree-2 in the circular
//! direction), which exactly represent circular arcs.

use brepkit_math::madd::Madd;
use std::f64::consts::{FRAC_PI_2, PI};

use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::tolerance::Tolerance;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::face::{Face, FaceId, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::vertex::{Vertex, VertexId};
use brepkit_topology::wire::{OrientedEdge, Wire};

use crate::dot_normal_point;

/// Minimum radial distance threshold for non-degenerate arcs.
const MIN_RADIAL_LEN: f64 = 1e-12;

/// A partial-revolve profile boundary is treated as planar when its deviation
/// from the best-fit plane is below this fraction of the boundary's size.
const PLANARITY_REL_TOL: f64 = 1e-6;

/// Rotate a point around an axis (origin + unit direction) by angle θ.
///
/// Uses Rodrigues' rotation formula:
///   P' = P·cos θ + (k × P)·sin θ + k·(k · P)·(1 − cos θ)
/// where P is the vector from origin to point, k is the unit axis.
pub(crate) fn rotate_point(point: Point3, origin: Point3, axis: Vec3, angle: f64) -> Point3 {
    let v = point - origin;
    let cos_a = angle.cos();
    let sin_a = angle.sin();
    let k_dot_v = axis.dot(v);
    let k_cross_v = axis.cross(v);
    let rotated = v * cos_a + k_cross_v * sin_a + axis * (k_dot_v * (1.0 - cos_a));
    origin + rotated
}

/// The rigid turn by `angle` about the line through `origin` along `axis`.
pub(crate) fn rotation_about(origin: Point3, axis: Vec3, angle: f64) -> brepkit_math::mat::Mat4 {
    let [x, y, z] = [
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
    ]
    .map(|e| rotate_vec(e, axis, angle));
    let t = rotate_point(Point3::new(0.0, 0.0, 0.0), origin, axis, angle);
    brepkit_math::mat::Mat4([
        [x.x(), y.x(), z.x(), t.x()],
        [x.y(), y.y(), z.y(), t.y()],
        [x.z(), y.z(), z.z(), t.z()],
        [0.0, 0.0, 0.0, 1.0],
    ])
}

/// Rotate a direction vector around an axis by angle θ (no translation).
pub(crate) fn rotate_vec(dir: Vec3, axis: Vec3, angle: f64) -> Vec3 {
    let cos_a = angle.cos();
    let sin_a = angle.sin();
    let k_dot_v = axis.dot(dir);
    let k_cross_v = axis.cross(dir);
    dir * cos_a + k_cross_v * sin_a + axis * (k_dot_v * (1.0 - cos_a))
}

/// Compute the number of arc segments needed and the angle per segment.
///
/// Each segment spans at most π/2 (90°). Returns `(num_segments, segment_angle)`.
pub(crate) fn arc_segmentation(total_angle: f64) -> (usize, f64) {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let num_segs = ((total_angle / FRAC_PI_2).ceil() as usize).max(1);
    #[allow(clippy::cast_precision_loss)]
    let seg_angle = total_angle / (num_segs as f64);
    (num_segs, seg_angle)
}

/// Compute the middle NURBS control point for a circular arc segment.
///
/// For a degree-2 rational Bézier arc with half-angle `half` and weight
/// `cos(half)`, the middle control point sits at distance `r / cos(half)`
/// from the axis, along the half-angle radial direction. If the point lies
/// on the axis (zero radius), the degenerate midpoint is returned as-is.
fn arc_mid_control_point(
    start: Point3,
    origin: Point3,
    axis: Vec3,
    half: f64,
    w_mid: f64,
) -> Point3 {
    let mid_on_arc = rotate_point(start, origin, axis, half);
    let r_vec = mid_on_arc - origin;
    let proj = axis * axis.dot(r_vec);
    let radial = r_vec - proj;
    if radial.length() > MIN_RADIAL_LEN {
        origin + proj + radial * (1.0 / w_mid)
    } else {
        mid_on_arc
    }
}

/// Create a degree-2 rational NURBS curve representing a circular arc.
///
/// Control points: `[start, mid, end]` with weights `[1, cos(θ/2), 1]`.
pub(crate) fn make_arc_curve(
    start: Point3,
    end: Point3,
    origin: Point3,
    axis: Vec3,
    angle: f64,
) -> Result<NurbsCurve, brepkit_math::MathError> {
    let half = angle / 2.0;
    let w_mid = half.cos();
    let mid_ctrl = arc_mid_control_point(start, origin, axis, half, w_mid);

    NurbsCurve::new(
        2,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![start, mid_ctrl, end],
        vec![1.0, w_mid, 1.0],
    )
}

/// Build a NURBS surface of revolution for one profile edge and one arc segment.
///
/// - u-direction: profile edge (degree 1, 2 control points)
/// - v-direction: circular arc (degree 2, 3 control points)
///
/// The result is a 2×3 tensor-product surface.
pub(crate) fn make_revolution_surface(
    p0_start: Point3,
    p0_end: Point3,
    p1_start: Point3,
    p1_end: Point3,
    origin: Point3,
    axis: Vec3,
    seg_angle: f64,
) -> Result<NurbsSurface, brepkit_math::MathError> {
    let half = seg_angle / 2.0;
    let w_mid = half.cos();

    let mid0 = arc_mid_control_point(p0_start, origin, axis, half, w_mid);
    let mid1 = arc_mid_control_point(p1_start, origin, axis, half, w_mid);

    NurbsSurface::new(
        1,                                  // degree_u (profile — linear)
        2,                                  // degree_v (arc — quadratic rational)
        vec![0.0, 0.0, 1.0, 1.0],           // knots_u
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0], // knots_v
        vec![vec![p0_start, mid0, p0_end], vec![p1_start, mid1, p1_end]],
        vec![vec![1.0, w_mid, 1.0], vec![1.0, w_mid, 1.0]],
    )
}

/// The NURBS surface of revolution of `profile` over one arc segment: each
/// control point sweeps the segment's rational quadratic arc, so the band
/// holds the profile curve itself at every angle (the chord band above holds
/// only its ends).
///
/// - u-direction: the profile curve (its own degree and knots)
/// - v-direction: circular arc (degree 2, 3 control points)
pub(crate) fn curve_revolution_surface(
    profile: &NurbsCurve,
    origin: Point3,
    axis: Vec3,
    seg_angle: f64,
) -> Result<NurbsSurface, brepkit_math::MathError> {
    curve_revolution_spans(profile, origin, axis, seg_angle, 1)
}

/// The surface `profile` sweeps through `spans` turns of `seg_angle` each,
/// one rational arc span per turn: across `v` in `[0, 1]`, span `k` holds
/// `[k / spans, (k + 1) / spans]`, so the first span is the band
/// [`curve_revolution_surface`] builds, its normals the same way round.
pub(crate) fn curve_revolution_spans(
    profile: &NurbsCurve,
    origin: Point3,
    axis: Vec3,
    seg_angle: f64,
    spans: usize,
) -> Result<NurbsSurface, brepkit_math::MathError> {
    let half = seg_angle / 2.0;
    let w_mid = half.cos();
    let rows = profile
        .control_points()
        .iter()
        .map(|&p| {
            let mut row = vec![p];
            for k in 0..spans {
                #[allow(clippy::cast_precision_loss)]
                let start = rotate_point(p, origin, axis, seg_angle * k as f64);
                row.push(arc_mid_control_point(start, origin, axis, half, w_mid));
                row.push(rotate_point(start, origin, axis, seg_angle));
            }
            row
        })
        .collect();
    let weights = profile
        .weights()
        .iter()
        .map(|&w| {
            let mut row = vec![w];
            for _ in 0..spans {
                row.extend([w * w_mid, w]);
            }
            row
        })
        .collect();
    let mut knots_v = vec![0.0; 3];
    for k in 1..spans {
        #[allow(clippy::cast_precision_loss)]
        let t = k as f64 / spans as f64;
        knots_v.extend([t, t]);
    }
    knots_v.extend([1.0; 3]);
    NurbsSurface::new(
        profile.degree(),
        2,
        profile.knots().to_vec(),
        knots_v,
        rows,
        weights,
    )
}

/// `curve` between parameters `t0 < t1`, its knots clamped at both ends.
fn nurbs_span(curve: &NurbsCurve, t0: f64, t1: f64) -> Result<NurbsCurve, brepkit_math::MathError> {
    let (d0, d1) = curve.domain();
    let eps = 1e-12 * (d1 - d0);
    let mut span = clamped(curve)?;
    if t0 > d0 + eps {
        span = brepkit_math::nurbs::knot_ops::curve_split(&span, t0)?.1;
    }
    if t1 < d1 - eps {
        span = brepkit_math::nurbs::knot_ops::curve_split(&span, t1)?.0;
    }
    Ok(span)
}

/// `curve` with its knots clamped at the ends of its domain: the same curve
/// over its domain, which starts and ends at its first and last control
/// points. An unclamped spline's knots run on past its domain, and a
/// surface swept from it would too: the ray cast reads such a surface by a
/// coarse grid of samples.
///
/// An end whose knot repeats `p` times or more is clamped without a cut: the
/// knots and control points past the last `p` of that run do not shape the
/// curve over its domain. Any other end is cut there. A knot inside the
/// domain is none of that run, however near its end.
fn clamped(curve: &NurbsCurve) -> Result<NurbsCurve, brepkit_math::MathError> {
    // As `curve_split` counts knots as one.
    const SAME_KNOT: f64 = 1e-15;
    let p = curve.degree();
    let (d0, d1) = curve.domain();
    let mut curve = curve.clone();

    let at_start = |k: &f64| *k <= d0 && d0 - k < SAME_KNOT;
    curve = match curve.knots().iter().rposition(at_start) {
        Some(last) if curve.knots().iter().filter(|k| at_start(k)).count() >= p => {
            let mut knots = vec![d0; p + 1];
            knots.extend_from_slice(&curve.knots()[last + 1..]);
            NurbsCurve::new(
                p,
                knots,
                curve.control_points()[last - p..].to_vec(),
                curve.weights()[last - p..].to_vec(),
            )?
        }
        _ => brepkit_math::nurbs::knot_ops::curve_split(&curve, d0)?.1,
    };

    let at_end = |k: &f64| *k >= d1 && k - d1 < SAME_KNOT;
    curve = match curve.knots().iter().position(at_end) {
        Some(first) if curve.knots().iter().filter(|k| at_end(k)).count() >= p => {
            let mut knots = curve.knots()[..first].to_vec();
            knots.extend(std::iter::repeat_n(d1, p + 1));
            NurbsCurve::new(
                p,
                knots,
                curve.control_points()[..first].to_vec(),
                curve.weights()[..first].to_vec(),
            )?
        }
        _ => brepkit_math::nurbs::knot_ops::curve_split(&curve, d1)?.0,
    };
    Ok(curve)
}

/// Points along `curve` in its own order, at its [`span_cuts`]. A few samples
/// across the whole curve can give a profile the wrong winding where narrow
/// spans hold most of its shape.
pub(crate) fn span_samples(curve: &NurbsCurve) -> Vec<Point3> {
    let cuts = span_cuts(curve, curve.domain());
    cuts.into_iter().map(|t| curve.evaluate(t)).collect()
}

/// The parameters that cut `curve` from `d0` to `d1` into eight pieces to each
/// knot span, in order, the two ends left out. Weights can crowd a span's
/// shape towards one end, where even pieces miss it: a rational span is cut on
/// until each piece bends little against the whole span, or against the
/// rounding of its coordinates, in at most [`MOST_PIECES`] pieces.
pub(crate) fn span_cuts(curve: &NurbsCurve, (d0, d1): (f64, f64)) -> Vec<f64> {
    const HALVINGS: u32 = 3;
    let rational = has_uneven_weights(curve);
    let mut params = Vec::new();
    for w in curve.knots().windows(2) {
        let (a, b) = (w[0].max(d0), w[1].min(d1));
        if b <= a {
            continue;
        }
        let limit = if rational {
            let from = curve.evaluate(a);
            let reach = from.x().abs().max(from.y().abs()).max(from.z().abs());
            (piece_bend(curve, a, b) / 64.0).max(1e3 * f64::EPSILON * (1.0 + reach))
        } else {
            f64::INFINITY
        };
        let mut pieces = vec![(a, b, 0)];
        let mut cuts = 0;
        while let Some((a, b, halvings)) = pieces.pop() {
            let bent = || rational && cuts < MOST_PIECES && piece_bend(curve, a, b) > limit;
            if halvings < HALVINGS || bent() {
                cuts += 1;
                let mid = 0.5 * (a + b);
                pieces.push((mid, b, halvings + 1));
                pieces.push((a, mid, halvings + 1));
            } else if a > d0 {
                params.push(a);
            }
        }
    }
    params
}

/// Whether the weights of `curve` shape it: ones all alike cancel out.
pub(crate) fn has_uneven_weights(curve: &NurbsCurve) -> bool {
    let (tol, weights) = (Tolerance::new(), curve.weights());
    let alike = |&w: &f64| tol.approx_eq(w / weights[0], 1.0);
    !weights.iter().all(alike)
}

/// The most pieces [`span_cuts`] cuts one knot span into.
const MOST_PIECES: usize = 1024;

/// How far the Bezier points of `curve` from `a` to `b` reach from the chord.
fn piece_bend(curve: &NurbsCurve, a: f64, b: f64) -> f64 {
    let Ok(piece) = brepkit_math::nurbs::decompose::curve_bezier_between(curve, a, b) else {
        return 0.0;
    };
    let points: Vec<Point3> = piece
        .iter()
        .map(|[x, y, z, w]| Point3::new(x / w, y / w, z / w))
        .collect();
    let (from, to) = (points[0], points[points.len() - 1]);
    let chord = to - from;
    let square = chord.dot(chord);
    points.iter().fold(0.0_f64, |bend, &point| {
        let v = point - from;
        let along = if square > 0.0 {
            (v.dot(chord) / square).clamp(0.0, 1.0)
        } else {
            0.0
        };
        bend.max((v - chord * along).length())
    })
}

/// `curve` traced the other way.
pub(crate) fn reversed_nurbs(curve: &NurbsCurve) -> Result<NurbsCurve, brepkit_math::MathError> {
    let knots = curve.knots();
    let (lo, hi) = (knots[0], knots[knots.len() - 1]);
    let mut points = curve.control_points().to_vec();
    points.reverse();
    let mut weights = curve.weights().to_vec();
    weights.reverse();
    NurbsCurve::new(
        curve.degree(),
        knots.iter().rev().map(|k| lo + hi - k).collect(),
        points,
        weights,
    )
}

/// The profile edge's own curve over the stretch one band sweeps, as a NURBS
/// running `from` to `to` (the band's ring vertices, the profile turned
/// `turn` about the axis). `None` for a line, whose chord is itself.
pub(crate) fn profile_band_curve(
    curve: &EdgeCurve,
    forward: bool,
    (from, to): (Point3, Point3),
    axis_origin: Point3,
    axis: Vec3,
    turn: f64,
) -> Result<Option<NurbsCurve>, crate::OperationsError> {
    let (a, b) = (
        rotate_point(from, axis_origin, axis, -turn),
        rotate_point(to, axis_origin, axis, -turn),
    );
    let Some(along) = edge_span_nurbs(curve, forward, (a, b))? else {
        return Ok(None);
    };
    let points = along
        .control_points()
        .iter()
        .map(|&p| rotate_point(p, axis_origin, axis, turn))
        .collect();
    Ok(Some(NurbsCurve::new(
        along.degree(),
        along.knots().to_vec(),
        points,
        along.weights().to_vec(),
    )?))
}

/// An edge's own curve as a NURBS running from `from` to `to`, its ends in
/// the order the edge is used (`forward` against its stored direction).
/// `None` for a line, whose chord is itself.
pub(crate) fn edge_span_nurbs(
    curve: &EdgeCurve,
    forward: bool,
    (from, to): (Point3, Point3),
) -> Result<Option<NurbsCurve>, crate::OperationsError> {
    let (start, end) = if forward { (from, to) } else { (to, from) };
    let (t0, t1) = curve.domain_with_endpoints(start, end);
    let natural = match curve {
        EdgeCurve::Line => return Ok(None),
        EdgeCurve::Circle(c) => {
            // A closed circle's domain starts at its reference direction, which
            // its vertex need not lie on.
            let off = (c.evaluate(t0) - start).length() > Tolerance::new().linear;
            let from = if off { c.project(start) } else { t0 };
            brepkit_geometry::convert::circle_to_nurbs(c, from, from + (t1 - t0))?
        }
        EdgeCurve::Ellipse(e) => brepkit_geometry::convert::ellipse_to_nurbs(e, t0, t1)?,
        EdgeCurve::NurbsCurve(n) => nurbs_span(n, t0.min(t1), t0.max(t1))?,
    };
    // A NURBS edge may run its curve backward: from its stored end, whether
    // the domain comes back reversed (a sub-span) or whole and increasing.
    let first = natural.evaluate(natural.domain().0);
    let natural = if (first - start).length() > (first - end).length() {
        reversed_nurbs(&natural)?
    } else {
        natural
    };
    Ok(Some(if forward {
        natural
    } else {
        reversed_nurbs(&natural)?
    }))
}

/// Decompose a point into `(radial_distance, axial_coordinate)` relative to the
/// revolution axis (a line through `axis_origin` with unit direction `axis`).
pub(crate) fn radial_axial(p: Point3, axis_origin: Point3, axis: Vec3) -> (f64, f64) {
    let v = p - axis_origin;
    let z = v.dot(axis);
    ((v - axis * z).length(), z)
}

/// Build the surface for one revolution band.
///
/// Returns the **exact** analytic surface of revolution so the band integrates
/// exactly instead of inscribing the swept arc as a NURBS band (~2% / ~0.04%
/// deficit, gh #968):
/// - axis-parallel line edge → `Cylinder`
/// - oblique line edge → `Cone` (the line, extended, meets the axis at the apex)
/// - perpendicular line edge → `Plane` (a flat annular disk normal to the axis)
/// - circular-arc edge clearing the axis → `Torus` band
///
/// The returned `reversed` flag orients the analytic surface to agree with the
/// correctly-wound NURBS band normal.
///
/// - circular-arc edge centred on the axis → `Sphere` band
///
/// A general spline profile edge, a spindle/self-intersecting torus arc (arc
/// radius ≥ its centre's axis distance), and degenerate on-axis bands keep the
/// NURBS band. `seg_start` is the angle this segment's ring is turned from
/// the profile.
#[allow(clippy::too_many_arguments)]
pub(crate) fn revolution_band_surface(
    profile_curve: &EdgeCurve,
    profile_forward: bool,
    p0_start: Point3,
    p0_end: Point3,
    p1_start: Point3,
    p1_end: Point3,
    axis_origin: Point3,
    axis: Vec3,
    seg_angle: f64,
    seg_start: f64,
) -> Result<(FaceSurface, bool), crate::OperationsError> {
    // The band of the profile curve itself, for every edge but a line.
    let exact = |curve: &EdgeCurve| -> Result<FaceSurface, crate::OperationsError> {
        let profile = profile_band_curve(
            curve,
            profile_forward,
            (p0_start, p1_start),
            axis_origin,
            axis,
            seg_start,
        )?
        .ok_or_else(|| crate::OperationsError::InvalidInput {
            reason: "a line band has no curve to revolve".into(),
        })?;
        Ok(FaceSurface::Nurbs(curve_revolution_surface(
            &profile,
            axis_origin,
            axis,
            seg_angle,
        )?))
    };
    let nurbs = make_revolution_surface(
        p0_start,
        p0_end,
        p1_start,
        p1_end,
        axis_origin,
        axis,
        seg_angle,
    )?;

    // A circular-arc profile edge sweeps an exact torus band. (`p0_start` and
    // `p1_start` are the arc's endpoints on this segment's ring.)
    if let Some((center, radius)) =
        profile_arc_center_radius(profile_curve, p0_start, p1_start, axis_origin, axis)
    {
        let (from, to) = if profile_forward {
            (p0_start, p1_start)
        } else {
            (p1_start, p0_start)
        };
        let arc_mid = profile_arc_midpoint(
            profile_curve,
            from,
            to,
            axis_origin,
            axis,
            seg_start,
            seg_angle,
        );
        if let Some(result) = revolution_sphere_band(
            center,
            radius,
            (p0_start, p1_start),
            axis_origin,
            axis,
            seg_angle,
            arc_mid,
        )? {
            return Ok(result);
        }
        if let Some(result) =
            revolution_torus_band(center, radius, axis_origin, axis, &nurbs, arc_mid)?
        {
            return Ok(result);
        }
        return Ok((exact(profile_curve)?, false));
    }

    if !matches!(profile_curve, EdgeCurve::Line) {
        return Ok((exact(profile_curve)?, false));
    }

    let tol = 1e-9;
    // A line askew of the axis sweeps a hyperboloid, which the NURBS band is
    // exactly; the radial and axial readings below would make it a cone. One
    // square to the axis, to the reading's own `tol`, sweeps its plane whatever
    // its reach.
    let along = p1_start - p0_start;
    let askew = along.cross(axis).dot(p0_start - axis_origin).abs();
    let linear = Tolerance::new().linear * along.length().max(1.0);
    if askew > linear && along.dot(axis).abs() >= tol {
        return Ok((FaceSurface::Nurbs(nurbs), false));
    }
    // The profile edge runs `p0_start → p1_start` (vertex i to vertex i+1 on the
    // SAME segment ring); `p0_start → p0_end` is the swept-arc direction. Decompose
    // both edge endpoints into (radial, axial) coordinates about the axis.
    let (r0, z0) = radial_axial(p0_start, axis_origin, axis);
    let (r1, z1) = radial_axial(p1_start, axis_origin, axis);
    let dr = r1 - r0;
    let dz = z1 - z0;

    // A profile edge on the axis (both endpoints at r ≈ 0) sweeps a degenerate
    // zero-area band; keep the NURBS form (and avoid evaluating its degenerate
    // normal below).
    if r0 < tol && r1 < tol {
        return Ok((FaceSurface::Nurbs(nurbs), false));
    }

    // Orientation reference: match the analytic surface's winding to the NURBS
    // band normal (its du×dv, pointing into the swept material), so every face
    // of the result winds consistently. The volume integrator takes the absolute
    // value of the total, so consistency — not outward-vs-inward per se — matters.
    let band_normal = nurbs.normal(0.5, 0.5)?;

    // The radial-outward direction at the band's mid-arc. Both the cylinder and
    // cone faces have a natural radially-outward normal, so they are reversed
    // exactly when this outward direction opposes the consistent band normal.
    // Read the radial direction at the edge's end off the axis: an apex has
    // none.
    let off_axis = if r0 >= r1 { p0_start } else { p1_start };
    let mid = rotate_point(off_axis, axis_origin, axis, seg_angle / 2.0);
    let mid_radial = mid - (axis_origin + axis * (mid - axis_origin).dot(axis));
    let natural_outward = mid_radial.normalize().unwrap_or(axis);
    let outward_reversed = natural_outward.dot(band_normal) < 0.0;

    // Axis-parallel edge (Δr ≈ 0, radius > 0) → cylinder wall.
    if dr.abs() < tol {
        let surface = brepkit_math::surfaces::CylindricalSurface::new(axis_origin, axis, r0)?;
        return Ok((FaceSurface::Cylinder(surface), outward_reversed));
    }

    // Perpendicular edge (Δz ≈ 0) → flat annular disk normal to the axis. The
    // analytic volume path integrates a circular-arc-bounded planar cap exactly
    // (`planar_cap_signed_volume`), so the disc no longer suffers the chorded-
    // boundary under-count that previously kept these caps NURBS.
    if dz.abs() < tol {
        let plane_d = dot_normal_point(axis, p0_start);
        // Stored normal is `+axis`; reverse when the consistent band normal
        // points along `−axis`.
        return Ok((
            FaceSurface::Plane {
                normal: axis,
                d: plane_d,
            },
            band_normal.dot(axis) < 0.0,
        ));
    }

    // Oblique edge (both Δr and Δz non-negligible) → cone. The line, extended to
    // r = 0, meets the axis at the apex; the half-angle is the angle from the
    // radial plane to the generator (matching `make_cone`).
    let half_angle = dz.abs().atan2(dr.abs());
    if half_angle <= tol || half_angle >= FRAC_PI_2 - tol {
        // Numerically parallel/perpendicular despite the guards above — keep the
        // exact NURBS band rather than build an invalid cone.
        return Ok((FaceSurface::Nurbs(nurbs), false));
    }
    let apex = revolution_cone_apex(axis_origin, axis, r0, z0, dr, dz);
    // The cone axis points apex → widening end (radius grows from the apex). Pick
    // the axial direction from the apex toward the larger-radius endpoint.
    let wide_z = if r1 >= r0 { z1 } else { z0 };
    let apex_z = axis.dot(apex - axis_origin);
    let cone_axis = if wide_z >= apex_z { axis } else { -axis };
    let surface = brepkit_math::surfaces::ConicalSurface::new(apex, cone_axis, half_angle)?;
    Ok((FaceSurface::Cone(surface), outward_reversed))
}

/// Axial position (along the revolution axis) where the profile line, extended,
/// crosses the axis (r = 0) — the cone apex. Built from one endpoint and the
/// (Δr, Δz) slope so it is exact for the infinite line through the edge.
fn revolution_cone_apex(
    axis_origin: Point3,
    axis: Vec3,
    r_ref: f64,
    z_ref: f64,
    dr: f64,
    dz: f64,
) -> Point3 {
    // Parametrize the line in (r, z): at r = 0, the axial coordinate is
    // z_apex = z_ref - r_ref * (dz / dr). Place the apex on the axis at z_apex.
    let z_apex = z_ref - r_ref * (dz / dr);
    axis_origin + axis * z_apex
}

/// Recognise a profile edge as a circular arc whose plane holds the
/// revolution axis, returning its `(center, radius)`: such an arc sweeps a
/// torus band, or a sphere band when centred on the axis. An arc in a plane
/// beside the axis or tilted across it sweeps neither.
///
/// A `Circle` edge reports them directly; a rational-quadratic `NurbsCurve`
/// (how circles are often constructed) is run through curve recognition. Returns
/// `None` for lines, ellipses, and unrecognised splines. `p_start`/`p_end` are
/// the arc endpoints, used only as the recognition tolerance scale.
pub(crate) fn profile_arc_center_radius(
    curve: &EdgeCurve,
    p_start: Point3,
    p_end: Point3,
    axis_origin: Point3,
    axis: Vec3,
) -> Option<(Point3, f64)> {
    profile_arc(curve, p_start, p_end, axis_origin, axis)
        .map(|(center, _, radius)| (center, radius))
}

/// [`profile_arc_center_radius`], with the normal of the arc's plane.
fn profile_arc(
    curve: &EdgeCurve,
    p_start: Point3,
    p_end: Point3,
    axis_origin: Point3,
    axis: Vec3,
) -> Option<(Point3, Vec3, f64)> {
    let (center, normal, radius) = match curve {
        EdgeCurve::Circle(c) => (c.center(), c.normal(), c.radius()),
        EdgeCurve::NurbsCurve(nc) => {
            let scale = (p_end - p_start).length().max(1.0);
            let tol = Tolerance::new().linear * 100.0 * scale;
            match brepkit_geometry::convert::recognize_curve(nc, tol) {
                brepkit_geometry::convert::RecognizedCurve::Circle {
                    center,
                    normal,
                    radius,
                } => (center, normal, radius),
                _ => return None,
            }
        }
        EdgeCurve::Line | EdgeCurve::Ellipse(_) => return None,
    };
    let holds_axis = normal.dot(axis).abs() <= 1e-9
        && normal.dot(axis_origin - center).abs() <= Tolerance::new().linear;
    holds_axis.then_some((center, normal, radius))
}

/// The profile arc's midpoint carried to the centre of the band it sweeps on
/// this segment. The profile curve lies where the profile was drawn, so the
/// arc's ends on this segment's ring (`from`, `to`, in the edge's own order),
/// turned `turn` from it, are turned back to it first.
fn profile_arc_midpoint(
    curve: &EdgeCurve,
    from: Point3,
    to: Point3,
    axis_origin: Point3,
    axis: Vec3,
    turn: f64,
    seg_angle: f64,
) -> Point3 {
    let (a, b) = (
        rotate_point(from, axis_origin, axis, -turn),
        rotate_point(to, axis_origin, axis, -turn),
    );
    let (t0, t1) = curve.domain_with_endpoints(a, b);
    let mid = curve.evaluate_with_endpoints(0.5 * (t0 + t1), a, b);
    rotate_point(mid, axis_origin, axis, turn + seg_angle / 2.0)
}

/// Build the `Torus` band swept by a circular-arc profile edge with the given
/// `(center, radius)` about the revolution axis.
///
/// The torus center is the arc centre projected onto the axis; the major radius
/// is the arc centre's perpendicular distance to the axis; the minor radius is
/// the arc radius. Returns `Ok(None)` (caller keeps the NURBS band) when the arc
/// does not clear the axis (`major ≤ minor`, a spindle/degenerate torus that
/// would self-intersect; a centre on the axis sweeps a sphere band instead).
fn revolution_torus_band(
    arc_center: Point3,
    arc_radius: f64,
    axis_origin: Point3,
    axis: Vec3,
    nurbs: &NurbsSurface,
    arc_mid: Point3,
) -> Result<Option<(FaceSurface, bool)>, brepkit_math::MathError> {
    let tol = 1e-9;
    // Decompose the arc centre into its axial position and radial offset.
    let to_center = arc_center - axis_origin;
    let axial = axis * to_center.dot(axis);
    let radial = to_center - axial;
    let major = radial.length();
    // A spindle or horn torus (major ≤ minor) self-intersects: keep the NURBS
    // band.
    if major <= arc_radius + tol {
        return Ok(None);
    }
    let torus_center = axis_origin + axial;
    let surface =
        brepkit_math::surfaces::ToroidalSurface::with_axis(torus_center, major, arc_radius, axis)?;
    // Match the band's winding to the NURBS band normal (consistent winding
    // across all faces; the volume integrator uses the absolute total). The
    // NURBS band sweeps the arc's chord, whose normal at the band centre is
    // the arc band's at the arc's midpoint (the chord runs parallel to the
    // arc there), so the toroidal normal is read at that midpoint: the chord's
    // own centre can sit on the tube's core circle (a half circle's does),
    // where every tube point is equally near.
    let band_normal = nurbs.normal(0.5, 0.5)?;
    let (tu, tv) = surface.project_point(arc_mid);
    let outward = surface.normal(tu, tv);
    Ok(Some((
        FaceSurface::Torus(surface),
        outward.dot(band_normal) < 0.0,
    )))
}

/// Build the `Sphere` band swept by a circular-arc profile edge centred on
/// the revolution axis, its poles on the axis. Returns `Ok(None)` when the
/// arc's centre is off the axis by more than the linear tolerance: the
/// band's edges would then stand off the sphere. A revolve first moves an
/// arc a little farther off onto the axis (see [`axis_sphere_meridian`]).
///
/// The band winds like the NURBS band (the chord swept about the axis, normal
/// chord × sweep), read at the arc's midpoint half way through the sweep: the
/// chord runs parallel to the arc there, and the sweep direction is defined
/// there even when the chord lies on the axis (a half circle ending on it),
/// where the NURBS band has no normal.
fn revolution_sphere_band(
    arc_center: Point3,
    arc_radius: f64,
    (chord_from, chord_to): (Point3, Point3),
    axis_origin: Point3,
    axis: Vec3,
    seg_angle: f64,
    arc_mid: Point3,
) -> Result<Option<(FaceSurface, bool)>, brepkit_math::MathError> {
    let to_center = arc_center - axis_origin;
    let on_axis = axis_origin + axis * to_center.dot(axis);
    if (arc_center - on_axis).length() > Tolerance::new().linear {
        return Ok(None);
    }
    let surface = brepkit_math::surfaces::SphericalSurface::with_axis(on_axis, arc_radius, axis)?;
    let half = seg_angle / 2.0;
    let chord = rotate_point(chord_to, axis_origin, axis, half)
        - rotate_point(chord_from, axis_origin, axis, half);
    let to_mid = arc_mid - axis_origin;
    let sweep = axis.cross(to_mid - axis * to_mid.dot(axis));
    let band_normal = chord.cross(sweep);
    Ok(Some((
        FaceSurface::Sphere(surface),
        (arc_mid - arc_center).dot(band_normal) < 0.0,
    )))
}

/// The meridian of the sphere about the axis that a circular-arc profile
/// edge from `a` to `b` sweeps, when the arc's centre lies off the axis by
/// more than the linear tolerance and by no more than a millionth of the
/// arc's radius.
///
/// Such an arc sweeps that sphere: a sketch's arc drawn about a point on a
/// tilted axis lands that far off (9.6e-7 on a 16.5 arc, some 500 from the
/// origin). Its NURBS band measured the solid a few parts in a million out,
/// and booleans that take analytic surfaces only stopped on it. The
/// sphere's centre is the point of the axis as far from `a` as from `b`, so
/// both ends lie on the sphere, and the meridian is the circle of the sphere
/// through them in the arc's plane. The band's edges then lie on the
/// sphere. Returns `None` for any other edge, and for an arc whose ends no
/// such sphere holds near the arc.
fn axis_sphere_meridian(
    curve: &EdgeCurve,
    a: Point3,
    b: Point3,
    axis_origin: Point3,
    axis: Vec3,
) -> Option<brepkit_math::curves::Circle3D> {
    let (center, normal, radius) = profile_arc(curve, a, b, axis_origin, axis)?;
    let linear = Tolerance::new().linear;
    let foot = axis_origin + axis * (center - axis_origin).dot(axis);
    let off = (center - foot).length();
    if off <= linear || off > 1e-6 * radius {
        return None;
    }
    // Measured from the foot, so that the point the axis is given by does
    // not change the result. Ends at one height, mirrored across the axis,
    // are equally far from every point of it, so the foot itself serves.
    let (wa, wb) = (a - foot, b - foot);
    let rise = 2.0 * axis.dot(wb - wa);
    let along = if rise.abs() > linear {
        (wb.length_squared() - wa.length_squared()) / rise
    } else {
        0.0
    };
    let sphere_center = foot + axis * along;
    if (sphere_center - foot).length() > 1e-6 * radius {
        return None;
    }
    let lift = (sphere_center - center).dot(normal);
    if lift.abs() > linear {
        return None;
    }
    let meridian_center = sphere_center - normal * lift;
    let (ra, rb) = (
        (a - meridian_center).length(),
        (b - meridian_center).length(),
    );
    // The meridian takes the mean of the two, so each end lies half the
    // difference off it.
    if (ra - rb).abs() > 2.0 * linear {
        return None;
    }
    // The meridian runs from `a` to `b` round the side the arc does.
    let (t0, t1) = curve.domain_with_endpoints(a, b);
    let mid = curve.evaluate_with_endpoints(0.5 * (t0 + t1), a, b);
    let turn = (a - meridian_center)
        .cross(mid - meridian_center)
        .dot(normal);
    let normal = if turn < 0.0 { -normal } else { normal };
    brepkit_math::curves::Circle3D::new_with_ref(
        meridian_center,
        normal,
        0.5 * (ra + rb),
        a - meridian_center,
    )
    .ok()
}

/// Index of the next ring for a given segment, wrapping to 0 for the last
/// segment of a full revolution.
pub(crate) const fn next_ring_index(seg: usize, num_segs: usize, is_full: bool) -> usize {
    if is_full && seg == num_segs - 1 {
        0
    } else {
        seg + 1
    }
}

/// Data produced by revolving a single wire (outer or inner).
struct WireRevolveData {
    ring_verts: Vec<Vec<VertexId>>,
    /// The circle each profile vertex sweeps per segment; none for a vertex
    /// on the axis, which stays put.
    arc_edges: Vec<Vec<Option<brepkit_topology::edge::EdgeId>>>,
    ring_edges: Vec<Vec<brepkit_topology::edge::EdgeId>>,
    /// A profile edge lying along the axis (both ends and its middle on it),
    /// which sweeps nothing.
    along_axis: Vec<bool>,
    input_oriented: Vec<OrientedEdge>,
    n: usize,
}

/// Fast exact path for revolving a single circular profile a full turn: the
/// result is a torus, built as one analytic [`FaceSurface::Torus`] face.
///
/// The general revolve splits the circle into line chords and revolves each
/// into a NURBS band, which inscribes the circle and undershoots the analytic
/// volume by ~2% (gh #968). A `Torus` face is integrated exactly.
///
/// One profile edge classified for the analytic full-revolution fast path.
pub(crate) enum RevEdge {
    /// Axis-parallel line at radius `r`, axial span `[z0, z1]` → cylinder wall.
    Cylinder { r: f64 },
    /// Oblique line → cone wall. `apex` on the axis, `half_angle` from `make_cone`.
    Cone { apex: Point3, half_angle: f64 },
    /// Perpendicular line → flat disc/annulus cap (normal ±axis).
    Plane,
    /// Circular arc clearing the axis → torus band.
    Torus {
        center: Point3,
        major: f64,
        minor: f64,
    },
    /// Degenerate edge on the axis (both endpoints at r≈0) → no face.
    OnAxis,
    /// An ellipse or spline arc clearing the axis → one rational B-spline wall
    /// carrying the curve round a full turn (see [`full_turn_wall`]).
    /// [`classify_profile_edge`] never returns it.
    Spline,
}

/// One profile edge of the analytic full-revolution fast path, in wire
/// traversal order (`sp → ep`).
struct ProfileEdge {
    sp: Point3,
    ep: Point3,
    /// The traversal-start vertex — reused as the rim-circle seam vertex so
    /// walls can reuse the original profile edge as their seam.
    sv: VertexId,
    edge: brepkit_topology::edge::EdgeId,
    forward: bool,
    class: RevEdge,
    /// Traversal-ordered interior samples, for the winding shoelace and a
    /// torus wall's orientation: quarter, mid and three-quarter for a torus
    /// arc, [`span_samples`] for a spline wall's edge.
    interior: Vec<Point3>,
    /// A [`RevEdge::Spline`] edge's wall, as [`full_turn_wall`] builds it.
    spline_wall: Option<(FaceSurface, bool, bool)>,
}

/// Classify one profile edge for the analytic full-revolution path, or `None`
/// when the edge has no unambiguous closed-form revolution face (spline,
/// axis-touching arc, sphere/spindle arc, degenerate cone angle).
pub(crate) fn classify_profile_edge(
    curve: &EdgeCurve,
    sp: Point3,
    ep: Point3,
    axis_origin: Point3,
    axis: Vec3,
    lin: f64,
) -> Option<RevEdge> {
    let (r0, z0) = radial_axial(sp, axis_origin, axis);
    let (r1, z1) = radial_axial(ep, axis_origin, axis);
    let s_on_axis = r0 < lin;
    let e_on_axis = r1 < lin;
    // Arc edge → torus band (both ends must clear the axis; a closed circle
    // inside a multi-edge wire has no seam-able span).
    if let Some((center, radius)) = profile_arc_center_radius(curve, sp, ep, axis_origin, axis) {
        if s_on_axis || e_on_axis || (sp - ep).length() < lin {
            return None;
        }
        let to_c = center - axis_origin;
        let major = (to_c - axis * to_c.dot(axis)).length();
        if major <= radius + lin {
            return None; // sphere/spindle — defer
        }
        return Some(RevEdge::Torus {
            center,
            major,
            minor: radius,
        });
    }
    if !matches!(curve, EdgeCurve::Line) {
        return None; // spline — defer
    }
    let dr = r1 - r0;
    let dz = z1 - z0;
    if s_on_axis && e_on_axis {
        Some(RevEdge::OnAxis)
    } else if dr.abs() < lin {
        // Axis-parallel wall: both ends share radius r0 (> lin here).
        Some(RevEdge::Cylinder { r: r0 })
    } else if dz.abs() < lin {
        // Perpendicular cap: a disc (one end on the axis) or an annulus.
        Some(RevEdge::Plane)
    } else {
        // Oblique wall → cone. One endpoint may sit ON the axis (a pointed
        // apex); the wall then gets `make_cone`'s degenerate seam wire.
        let apex = revolution_cone_apex(axis_origin, axis, r0, z0, dr, dz);
        let half_angle = dz.abs().atan2(dr.abs());
        if half_angle <= lin || half_angle >= FRAC_PI_2 - lin {
            return None;
        }
        Some(RevEdge::Cone { apex, half_angle })
    }
}

/// The torus band an arc of a spindle torus sweeps, `start` to `end` as the
/// edge stores it: an arc on the tube's outer half, on its centre's side of
/// the axis and as far off as that centre or farther, which the tube never
/// crosses back over. `None` for any other arc, and for a centre within a
/// thousandth of the radius of the axis (its arc sweeps a sphere).
fn outer_spindle_arc(
    curve: &EdgeCurve,
    start: Point3,
    end: Point3,
    axis_origin: Point3,
    axis: Vec3,
    lin: f64,
) -> Option<RevEdge> {
    let (center, minor) = profile_arc_center_radius(curve, start, end, axis_origin, axis)?;
    let across = |p: Point3| (p - axis_origin) - axis * (p - axis_origin).dot(axis);
    let major = across(center).length();
    if major <= lin.max(1e-3 * minor) || major > minor + lin {
        return None;
    }
    let out = across(center) * (1.0 / major);
    let (t0, t1) = curve.domain_with_endpoints(start, end);
    (0..=16)
        .all(|k| {
            let t = t0 + (t1 - t0) * f64::from(k) / 16.0;
            across(curve.evaluate_with_endpoints(t, start, end)).dot(out) >= major - lin
        })
        .then_some(RevEdge::Torus {
            center,
            major,
            minor,
        })
}

/// `face` turned whole about the axis as [`revolve`] turns it, but an arc on
/// the outer half of a spindle torus sweeps one torus face. The boolean
/// engine cuts such a part by few others exactly, where the rational bands
/// that [`revolve`] sweeps cut by any.
pub(crate) fn revolve_with_spindle_bands(
    topo: &mut Topology,
    face: FaceId,
    axis_origin: Point3,
    axis: Vec3,
) -> Result<SolidId, crate::OperationsError> {
    if let Some(solid) = try_analytic_full_revolution(topo, face, axis_origin, axis, true, true)? {
        return Ok(solid);
    }
    revolve(topo, face, axis_origin, axis, std::f64::consts::TAU)
}

/// The ball a half disc sweeps turned whole about its diameter, built as
/// [`crate::primitives::make_sphere`] builds one, or `None` for any other
/// profile. Its arc may be cut into pieces of one circle, all on one side of
/// the axis, and every other edge lies along the axis.
fn try_ball_revolution(
    topo: &mut Topology,
    face: FaceId,
    axis_origin: Point3,
    axis: Vec3,
    is_full: bool,
) -> Result<Option<SolidId>, crate::OperationsError> {
    /// A segment count `make_sphere` accepts. It has no effect on the ball.
    const EQUATOR_SEGMENTS: usize = 32;

    if !is_full {
        return Ok(None);
    }
    let face_data = topo.face(face)?;
    match face_data.surface() {
        FaceSurface::Plane { .. } => {}
        FaceSurface::Cylinder(_)
        | FaceSurface::Cone(_)
        | FaceSurface::Sphere(_)
        | FaceSurface::Torus(_)
        | FaceSurface::Nurbs(_) => return Ok(None),
    }
    if !face_data.inner_wires().is_empty() {
        return Ok(None);
    }
    let lin = Tolerance::new().linear;
    let mut ball: Option<(Point3, f64)> = None;
    let mut side: Option<Vec3> = None;
    let mut swept = 0.0;
    for oe in topo.wire(face_data.outer_wire())?.edges() {
        let edge = topo.edge(oe.edge())?;
        let start = topo.vertex(edge.start())?.point();
        let end = topo.vertex(edge.end())?.point();
        match edge.curve() {
            EdgeCurve::Line => {
                if radial_axial(start, axis_origin, axis).0 > lin
                    || radial_axial(end, axis_origin, axis).0 > lin
                {
                    return Ok(None);
                }
            }
            EdgeCurve::Circle(circle) => {
                if edge.start() == edge.end()
                    || circle.normal().dot(axis).abs() > 1e-9
                    || radial_axial(circle.center(), axis_origin, axis).0 > lin
                {
                    return Ok(None);
                }
                match ball {
                    None => ball = Some((circle.center(), circle.radius())),
                    Some((center, radius)) => {
                        if (center - circle.center()).length() > lin
                            || (radius - circle.radius()).abs() > lin
                        {
                            return Ok(None);
                        }
                    }
                }
                let (t0, t1) = edge.curve().domain_with_endpoints(start, end);
                swept += t1 - t0;
                let middle = edge
                    .curve()
                    .evaluate_with_endpoints(0.5 * (t0 + t1), start, end)
                    - circle.center();
                let radial = middle - axis * middle.dot(axis);
                match side {
                    None => side = Some(radial),
                    Some(first) => {
                        if first.dot(radial) <= 0.0 {
                            return Ok(None);
                        }
                    }
                }
            }
            EdgeCurve::Ellipse(_) | EdgeCurve::NurbsCurve(_) => return Ok(None),
        }
    }
    let Some((center, radius)) = ball else {
        return Ok(None);
    };
    if (swept - PI).abs() > 1e-9 {
        return Ok(None);
    }

    let solid = crate::primitives::make_sphere(topo, radius, EQUATOR_SEGMENTS)?;
    // The primitive's poles run along z: turn them onto the axis.
    let origin = Point3::new(0.0, 0.0, 0.0);
    let up = Vec3::new(0.0, 0.0, 1.0);
    let across = up.cross(axis);
    let turn = if across.length() > 1e-12 {
        rotation_about(origin, across.normalize()?, across.length().atan2(axis.z()))
    } else if axis.z() > 0.0 {
        rotation_about(origin, up, 0.0)
    } else {
        rotation_about(origin, Vec3::new(1.0, 0.0, 0.0), PI)
    };
    let place = brepkit_math::mat::Mat4::translation(center.x(), center.y(), center.z()) * turn;
    crate::transform::transform_solid(topo, solid, &place)?;
    Ok(Some(solid))
}

/// Fast exact path: a FULL revolution of a fully-analytic planar profile (every
/// edge a line or circular arc) built as ONE periodic face per profile edge —
/// matching `make_cylinder`/`make_cone`/`make_torus` — instead of the segmented
/// NURBS path's 4×90° bands.
///
/// Each profile vertex off the axis becomes a shared rim `Circle3D` edge (on
/// the ORIGINAL wire vertex); each non-degenerate profile edge becomes one
/// periodic wall (cylinder/cone/torus, closed by reusing the profile edge
/// itself as the seam) or one planar disc/annulus cap (bounded by its rim
/// circle(s), an annulus keeping the smaller rim as a hole). Adjacent faces
/// reuse the same rim circle, so the shell is watertight with no segment seams.
///
/// Face orientation comes from the profile's traversal winding in the
/// (radial, axial) chart, so inward-facing walls (a washer's bore) and cap
/// normals are exact for both CCW- and CW-wound profiles.
///
/// Returns `Ok(None)` (fall back to the segmented revolve) unless the
/// revolution is full, the profile is planar with the axis in its plane, has no
/// inner wires, and every edge classifies analytically (no spline, no
/// axis-touching arc). The closed-circle→torus and degenerate cases defer too.
fn try_analytic_full_revolution(
    topo: &mut Topology,
    face: FaceId,
    axis_origin: Point3,
    axis: Vec3,
    is_full: bool,
    spindle_bands: bool,
) -> Result<Option<SolidId>, crate::OperationsError> {
    if !is_full {
        return Ok(None);
    }
    let face_data = topo.face(face)?;
    if !face_data.inner_wires().is_empty() {
        return Ok(None);
    }
    // Planar profile with the axis lying in its plane (else not a clean
    // surface of revolution about this axis).
    let (normal, offset) = match face_data.surface() {
        FaceSurface::Plane { normal, d } => (*normal, *d),
        _ => return Ok(None),
    };
    let across = normal.length();
    if normal.dot(axis).abs() > 1e-9 * across
        || (dot_normal_point(normal, axis_origin) - offset).abs() > Tolerance::new().linear * across
    {
        return Ok(None);
    }

    let tol = Tolerance::new();
    let lin = tol.linear;

    let wire = topo.wire(face_data.outer_wire())?;
    let oriented: Vec<OrientedEdge> = wire.edges().to_vec();
    if oriented.len() < 2 {
        // A single closed circle is the torus fast path's job; a single open
        // edge cannot bound a face. Defer.
        return Ok(None);
    }

    let mut profile: Vec<ProfileEdge> = Vec::with_capacity(oriented.len());
    for oe in &oriented {
        let edge = topo.edge(oe.edge())?;
        let (svid, evid) = if oe.is_forward() {
            (edge.start(), edge.end())
        } else {
            (edge.end(), edge.start())
        };
        let sp = topo.vertex(svid)?.point();
        let ep = topo.vertex(evid)?.point();
        let curve = edge.curve().clone();
        let ns = topo.vertex(edge.start())?.point();
        let ne = topo.vertex(edge.end())?.point();
        let class = classify_profile_edge(&curve, sp, ep, axis_origin, axis, lin).or_else(|| {
            spindle_bands
                .then(|| outer_spindle_arc(&curve, ns, ne, axis_origin, axis, lin))
                .flatten()
        });
        let class = match class {
            Some(class) => class,
            // An ellipse or spline arc clear of the axis sweeps one wall of
            // its own; the lines and arcs beside it keep their exact faces.
            // So does one with an end on the axis, its wall closing to a
            // point there (a dome), or both (an egg), so long as it is shown
            // to meet the axis nowhere else. A circle arc stored as a spline
            // keeps the segmented path, which sweeps its sphere exactly.
            None if matches!(curve, EdgeCurve::Ellipse(_) | EdgeCurve::NurbsCurve(_))
                && edge.start() != edge.end()
                && profile_arc_center_radius(&curve, sp, ep, axis_origin, axis).is_none()
                && edge_clears_axis(topo, oe.edge(), normal, axis_origin, axis)? =>
            {
                RevEdge::Spline
            }
            None => return Ok(None),
        };
        // Interior samples for arcs, taken in the curve's NATURAL start→end
        // direction (the stored arc span) and then reversed to traversal order
        // — sampling with traversal endpoints directly would pick the CCW
        // complement of a reversed arc.
        let interior = if matches!(class, RevEdge::Spline) {
            let Some(along) = edge_span_nurbs(&curve, oe.is_forward(), (sp, ep))? else {
                return Ok(None);
            };
            span_samples(&along)
        } else if matches!(class, RevEdge::Torus { .. }) {
            let (t0, t1) = curve.domain_with_endpoints(ns, ne);
            let mut pts: Vec<Point3> = [0.25, 0.5, 0.75]
                .iter()
                .map(|f| curve.evaluate_with_endpoints((t1 - t0).madd(*f, t0), ns, ne))
                .collect();
            if !oe.is_forward() {
                pts.reverse();
            }
            pts
        } else {
            Vec::new()
        };
        profile.push(ProfileEdge {
            sp,
            ep,
            sv: svid,
            edge: oe.edge(),
            forward: oe.is_forward(),
            class,
            interior,
            spline_wall: None,
        });
    }

    // The (radial, axial) chart: an isometric 2D coordinate system of the
    // profile plane, with the radial basis taken from the farthest-off-axis
    // profile point. The shoelace sign over the chart polygon (vertices plus
    // arc interior samples, so arc-dominated profiles don't degenerate) gives
    // the traversal winding, which fixes every face's material-outward side.
    let mut e_r: Option<Vec3> = None;
    let mut best_r = 0.0_f64;
    for pe in &profile {
        for &p in std::iter::once(&pe.sp).chain(pe.interior.iter()) {
            let v = p - axis_origin;
            let radial = v - axis * v.dot(axis);
            let r = radial.length();
            if r > best_r {
                best_r = r;
                e_r = radial.normalize().ok();
            }
        }
    }
    let Some(e_r) = e_r else {
        return Ok(None); // whole profile on the axis — degenerate
    };
    let chart = |p: Point3| {
        let v = p - axis_origin;
        (v.dot(e_r), v.dot(axis))
    };
    let mut pts2: Vec<(f64, f64)> = Vec::new();
    for pe in &profile {
        pts2.push(chart(pe.sp));
        for &q in &pe.interior {
            pts2.push(chart(q));
        }
    }
    // One-sided invariant: `e_r` comes from the profile's own farthest point,
    // so a valid (non-self-overlapping) profile has x = radial distance ≥ 0
    // everywhere. A negative x means the wire reaches across the axis; the
    // winding/orientation logic and outer/inner rim selection below assume
    // one-sidedness, so defer such profiles to the segmented path.
    if pts2.iter().any(|&(x, _)| x < -lin) {
        return Ok(None);
    }
    let mut area2 = 0.0_f64;
    let mut scale = 0.0_f64;
    for i in 0..pts2.len() {
        let (x0, y0) = pts2[i];
        let (x1, y1) = pts2[(i + 1) % pts2.len()];
        area2 += x0.madd(y1, -(x1 * y0));
        scale = scale.max(x0.abs()).max(y0.abs());
    }
    if area2.abs() <= scale * scale * 1e-9 {
        return Ok(None); // degenerate (zero-area) profile — defer
    }
    let ccw = area2 > 0.0;
    let s = if ccw { 1.0 } else { -1.0 };
    for pe in &mut profile {
        if matches!(pe.class, RevEdge::Spline) {
            let Some(wall) = full_turn_wall(topo, pe, axis_origin, axis, e_r, s)? else {
                return Ok(None);
            };
            pe.spline_wall = Some(wall);
        }
    }

    Some(build_analytic_revolution(
        topo,
        axis_origin,
        axis,
        e_r,
        ccw,
        &profile,
    ))
    .transpose()
}

/// Build the periodic faces for a classified analytic full revolution (see
/// [`try_analytic_full_revolution`]). Returns the assembled solid.
#[allow(clippy::too_many_lines)]
fn build_analytic_revolution(
    topo: &mut Topology,
    axis_origin: Point3,
    axis: Vec3,
    e_r: Vec3,
    ccw: bool,
    profile: &[ProfileEdge],
) -> Result<SolidId, crate::OperationsError> {
    use brepkit_topology::edge::EdgeId;
    let lin = Tolerance::new().linear;
    let n = profile.len();
    let s = if ccw { 1.0 } else { -1.0 };
    let chart = |p: Point3| {
        let v = p - axis_origin;
        (v.dot(e_r), v.dot(axis))
    };

    // One shared rim per off-axis profile vertex: the ORIGINAL wire vertex plus
    // a full `Circle3D` edge (v→v). Reusing the input vertices lets every wall
    // reuse its original profile edge as the seam — the only orientation-safe
    // way to seam a torus band with the exact profile arc. On-axis vertices
    // have no rim (radius 0); an apex-touching cone wall uses `make_cone`'s
    // degenerate seam wire instead.
    let mut rim_circle: Vec<Option<EdgeId>> = vec![None; n];
    for (i, pe) in profile.iter().enumerate() {
        let (r, z) = radial_axial(pe.sp, axis_origin, axis);
        if r < lin {
            continue;
        }
        let center = axis_origin + axis * z;
        let circle = brepkit_math::curves::Circle3D::new(center, axis, r)
            .map_err(crate::OperationsError::Math)?;
        rim_circle[i] = Some(topo.add_edge(Edge::new(pe.sv, pe.sv, EdgeCurve::Circle(circle))));
    }

    let mut faces: Vec<FaceId> = Vec::with_capacity(n);

    for (idx, pe) in profile.iter().enumerate() {
        let next = (idx + 1) % n;
        let (x0, y0) = chart(pe.sp);
        let (x1, y1) = chart(pe.ep);
        // Material-outward direction of this edge's revolved face, from the
        // profile winding: the interior lies left of travel for a CCW chart
        // traversal, so outward is the right-hand perpendicular of the chord
        // (sign-flipped for CW).
        let (dx, dy) = (x1 - x0, y1 - y0);
        let out2 = (s * dy, -(s * dx));

        match pe.class {
            RevEdge::OnAxis => {} // no face
            RevEdge::Plane => {
                // A disc (one end on the axis) or an annulus (both ends off the
                // axis, the smaller rim kept as a hole wound opposite the outer).
                let (outer_i, inner_i) = if x0 >= x1 { (idx, next) } else { (next, idx) };
                let Some(outer_e) = rim_circle[outer_i] else {
                    continue; // no rim (degenerate) — skip
                };
                let cap_normal = if out2.1 >= 0.0 { axis } else { -axis };
                let d = dot_normal_point(cap_normal, pe.sp);
                // The rim circles are CCW about +axis, bounding a disc whose
                // outward normal is +axis when wound forward.
                let outer_fwd = cap_normal.dot(axis) > 0.0;
                let cap_wire = Wire::new(vec![OrientedEdge::new(outer_e, outer_fwd)], true)
                    .map_err(crate::OperationsError::Topology)?;
                let cap_wid = topo.add_wire(cap_wire);
                let mut inner_wids = Vec::new();
                if let Some(inner_e) = rim_circle[inner_i] {
                    let hole_wire = Wire::new(vec![OrientedEdge::new(inner_e, !outer_fwd)], true)
                        .map_err(crate::OperationsError::Topology)?;
                    inner_wids.push(topo.add_wire(hole_wire));
                }
                faces.push(topo.add_face(Face::new(
                    cap_wid,
                    inner_wids,
                    FaceSurface::Plane {
                        normal: cap_normal,
                        d,
                    },
                )));
            }
            RevEdge::Cylinder { .. }
            | RevEdge::Cone { .. }
            | RevEdge::Torus { .. }
            | RevEdge::Spline => {
                // A periodic wall seamed by the ORIGINAL profile edge. The
                // orientation probe is a point ON the wall surface mid-edge plus
                // the material-outward direction there (for an arc, the local
                // tangent from the interior samples replaces the chord).
                let (probe, outm) = if let RevEdge::Torus { .. } = pe.class {
                    let m = pe.interior[1];
                    let a = chart(pe.interior[0]);
                    let b = chart(pe.interior[2]);
                    let (tx, ty) = (b.0 - a.0, b.1 - a.1);
                    (m, (s * ty, -(s * tx)))
                } else {
                    let m = Point3::new(
                        f64::midpoint(pe.sp.x(), pe.ep.x()),
                        f64::midpoint(pe.sp.y(), pe.ep.y()),
                        f64::midpoint(pe.sp.z(), pe.ep.z()),
                    );
                    (m, out2)
                };
                let outward = e_r * outm.0 + axis * outm.1;
                let (surface, reversed, rim_fwd) = if let Some(wall) = &pe.spline_wall {
                    wall.clone()
                } else {
                    let (surface, reversed) =
                        revolution_wall_surface(&pe.class, axis_origin, axis, probe, outward)?;
                    (surface, reversed, reversed != ccw)
                };
                // Rim senses account for the face reversal below: a reversed
                // face flips every edge's EFFECTIVE traversal (is_forward XOR
                // is_reversed), so a reversed wall built with the unreversed
                // rim senses traverses its rims in the SAME effective sense as
                // the neighbouring caps (the washer's inner wall measured
                // exactly this). Rim circles are closed edges (start == end),
                // so flipping their stored sense preserves wire connectivity
                // and the rim+seam+rim+seam pattern. The seam pair needs no
                // flip: reversal flips both of its uses together, keeping them
                // opposed. A profile wound clockwise in the chart meets each
                // edge's rims the other way round, so they flip once more.
                let wall_wire = match (rim_circle[idx], rim_circle[next]) {
                    (Some(bot_e), Some(top_e)) => Wire::new(
                        vec![
                            OrientedEdge::new(bot_e, rim_fwd),
                            OrientedEdge::new(pe.edge, pe.forward),
                            OrientedEdge::new(top_e, !rim_fwd),
                            OrientedEdge::new(pe.edge, !pe.forward),
                        ],
                        true,
                    ),
                    // Pointed-cone apex: the on-axis end has no rim; the wire
                    // follows `make_cone`'s degenerate pattern (rim + seam +
                    // seam⁻¹), the seam running rim → apex.
                    (Some(rim_e), None) => Wire::new(
                        vec![
                            OrientedEdge::new(rim_e, rim_fwd),
                            OrientedEdge::new(pe.edge, pe.forward),
                            OrientedEdge::new(pe.edge, !pe.forward),
                        ],
                        true,
                    ),
                    (None, Some(rim_e)) => Wire::new(
                        vec![
                            OrientedEdge::new(rim_e, !rim_fwd),
                            OrientedEdge::new(pe.edge, !pe.forward),
                            OrientedEdge::new(pe.edge, pe.forward),
                        ],
                        true,
                    ),
                    // An egg's wall, pole to pole: the seam both ways.
                    (None, None) if matches!(pe.class, RevEdge::Spline) => Wire::new(
                        vec![
                            OrientedEdge::new(pe.edge, pe.forward),
                            OrientedEdge::new(pe.edge, !pe.forward),
                        ],
                        true,
                    ),
                    (None, None) => {
                        return Err(crate::OperationsError::InvalidInput {
                            reason: "analytic revolution wall has no rim circle".into(),
                        });
                    }
                }
                .map_err(crate::OperationsError::Topology)?;
                let wall_wid = topo.add_wire(wall_wire);
                faces.push(if reversed {
                    topo.add_face(Face::new_reversed(wall_wid, vec![], surface))
                } else {
                    topo.add_face(Face::new(wall_wid, vec![], surface))
                });
            }
        }
    }

    if faces.is_empty() {
        return Err(crate::OperationsError::InvalidInput {
            reason: "analytic revolution produced no faces".into(),
        });
    }
    let shell = Shell::new(faces).map_err(crate::OperationsError::Topology)?;
    let shell_id = topo.add_shell(shell);
    Ok(topo.add_solid(Solid::new(shell_id, vec![])))
}

/// The wall a full turn of an ellipse or spline profile edge sweeps: the
/// rational B-spline surface carrying each of the edge's control points round
/// the nine-point circle about the axis, round the turn in `u` and along the
/// edge's curve in `v`, so it holds the edge at `u = 0` and every turn of it.
/// Returns the surface, whether the face is reversed on it to face
/// `s`-wound material out (see [`build_analytic_revolution`]), and the sense
/// its rims take in its wire, as `revolution_wall_surface`'s walls have them:
/// forward when the surface's normal runs with the turn's direction crossed
/// with the edge's traversal. `None` when the edge's tangent vanishes at the
/// middle of each of its knot spans, where these senses are read.
fn full_turn_wall(
    topo: &Topology,
    pe: &ProfileEdge,
    axis_origin: Point3,
    axis: Vec3,
    e_r: Vec3,
    s: f64,
) -> Result<Option<(FaceSurface, bool, bool)>, crate::OperationsError> {
    use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4, SQRT_2};
    const CIRCLE_KNOTS: [f64; 12] = [
        0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
    ];
    let edge = topo.edge(pe.edge)?;
    let (a, b) = (
        topo.vertex(edge.start())?.point(),
        topo.vertex(edge.end())?.point(),
    );
    let Some(curve) = edge_span_nurbs(edge.curve(), true, (a, b))? else {
        return Err(crate::OperationsError::InvalidInput {
            reason: "a full-turn spline wall needs a curved profile edge".into(),
        });
    };
    let around = |p: Point3| -> Vec<Point3> {
        (0..9)
            .map(|k| {
                let on_circle = rotate_point(p, axis_origin, axis, f64::from(k) * FRAC_PI_4);
                if k % 2 == 0 {
                    on_circle
                } else {
                    let foot = axis_origin + axis * (on_circle - axis_origin).dot(axis);
                    foot + (on_circle - foot) * SQRT_2
                }
            })
            .collect()
    };
    let rows: Vec<Vec<Point3>> = curve.control_points().iter().map(|&p| around(p)).collect();
    let surface = NurbsSurface::new(
        2,
        curve.degree(),
        CIRCLE_KNOTS.to_vec(),
        curve.knots().to_vec(),
        (0..9)
            .map(|i| rows.iter().map(|row| row[i]).collect())
            .collect(),
        (0..9)
            .map(|i| {
                let r = if i % 2 == 0 { 1.0 } else { FRAC_1_SQRT_2 };
                curve.weights().iter().map(|&w| w * r).collect()
            })
            .collect(),
    )?;
    // Read the senses where the wall holds the edge, at the middle of a knot
    // span: the wall's normal and the edge's tangent there come from the same
    // piece of the curve. At a knot, the normal reads the span after it,
    // which can run against the span before it, and a secant across a
    // narrow span can run against the span itself.
    let size = curve
        .control_points()
        .iter()
        .fold(0.0_f64, |m, p| m.max((*p - a).length()));
    // Only spans of the curve's domain: an unclamped spline's knots run on
    // past it, where the span's polynomial is read off the curve.
    let (d0, d1) = curve.domain();
    let mut spans: Vec<(f64, f64)> = curve
        .knots()
        .windows(2)
        .filter(|w| w[1] > w[0] && w[0] >= d0 && w[1] <= d1)
        .map(|w| (w[0], w[1]))
        .collect();
    spans.sort_by(|x, y| (y.1 - y.0).total_cmp(&(x.1 - x.0)));
    let Some((v, along)) = spans.iter().find_map(|&(lo, hi)| {
        let v = f64::midpoint(lo, hi);
        let tangent = curve.derivatives(v, 1)[1];
        (tangent.length() * (hi - lo) > 1e-9 * size).then_some((v, tangent))
    }) else {
        return Ok(None);
    };
    let probe = curve.evaluate(v);
    let natural = surface.normal(0.0, v)?;
    let along = if pe.forward { along } else { -along };
    let radial = {
        let off = probe - axis_origin;
        off - axis * off.dot(axis)
    };
    let turning = axis.cross(radial);
    let (tx, ty) = (along.dot(e_r), along.dot(axis));
    let outward = e_r * (s * ty) + axis * (-(s * tx));
    let reversed = natural.dot(outward) < 0.0;
    let rim_fwd = natural.dot(turning.cross(along)) > 0.0;
    Ok(Some((FaceSurface::Nurbs(surface), reversed, rim_fwd)))
}

/// Build the analytic wall surface (cylinder/cone/torus) for one classified
/// profile edge, plus the `reversed` flag that aligns its natural normal with
/// `outward` (the material-outward direction) at `probe`, a point ON the wall.
pub(crate) fn revolution_wall_surface(
    class: &RevEdge,
    axis_origin: Point3,
    axis: Vec3,
    probe: Point3,
    outward: Vec3,
) -> Result<(FaceSurface, bool), crate::OperationsError> {
    match class {
        RevEdge::Cylinder { r } => {
            let sfc = brepkit_math::surfaces::CylindricalSurface::new(axis_origin, axis, *r)
                .map_err(crate::OperationsError::Math)?;
            let (u, v) = sfc.project_point(probe);
            let nat = sfc.normal(u, v);
            Ok((FaceSurface::Cylinder(sfc), nat.dot(outward) < 0.0))
        }
        RevEdge::Cone { apex, half_angle } => {
            // The cone axis points apex → widening end; the probe sits on the
            // widening side, so its axial offset from the apex gives the sign.
            let apex_z = axis.dot(*apex - axis_origin);
            let probe_z = axis.dot(probe - axis_origin);
            let cone_axis = if probe_z >= apex_z { axis } else { -axis };
            let sfc = brepkit_math::surfaces::ConicalSurface::new(*apex, cone_axis, *half_angle)
                .map_err(crate::OperationsError::Math)?;
            let (u, v) = sfc.project_point(probe);
            let nat = sfc.normal(u, v);
            Ok((FaceSurface::Cone(sfc), nat.dot(outward) < 0.0))
        }
        RevEdge::Torus {
            center,
            major,
            minor,
        } => {
            let to_c = *center - axis_origin;
            let torus_center = axis_origin + axis * to_c.dot(axis);
            let sfc = brepkit_math::surfaces::ToroidalSurface::with_axis(
                torus_center,
                *major,
                *minor,
                axis,
            )
            .map_err(crate::OperationsError::Math)?;
            let (u, v) = sfc.project_point(probe);
            let nat = sfc.normal(u, v);
            Ok((FaceSurface::Torus(sfc), nat.dot(outward) < 0.0))
        }
        RevEdge::Plane | RevEdge::OnAxis | RevEdge::Spline => {
            Err(crate::OperationsError::InvalidInput {
                reason: "revolution_wall_surface called on a non-wall edge".into(),
            })
        }
    }
}

/// Returns `Ok(None)` — fall back to the general revolve — unless the profile
/// is a closed circle, with any holes closed circles too, the axis lies in the
/// profile plane, and every circle clears the axis (`major > minor`, so no
/// torus self-intersects; the sphere and spindle cases fall back) or, for a
/// full turn, touches it (`major == minor`, a horn torus pinched on the axis).
///
/// A full revolution builds one doubly-periodic `Torus` face per circle like
/// `primitives::make_torus`, each hole's facing into it as a cavity. A
/// partial revolution builds one `Torus` band per circle trimmed to the swept
/// angle — bounded by the circle and its rotated copy, seamed by the arc its
/// vertex sweeps — plus two planar caps holding the holes, instead of
/// chord-splitting the circles into segmented bands.
#[allow(clippy::too_many_lines)]
fn try_circle_revolution_torus(
    topo: &mut Topology,
    face: FaceId,
    axis_origin: Point3,
    axis: Vec3,
    angle: f64,
    is_full: bool,
) -> Result<Option<SolidId>, crate::OperationsError> {
    /// One boundary circle of the profile and the torus it sweeps.
    struct Ring {
        edge: brepkit_topology::edge::EdgeId,
        vertex: VertexId,
        center: Point3,
        radius: f64,
        normal: Vec3,
        torus_center: Point3,
        surface: brepkit_math::surfaces::ToroidalSurface,
    }

    let face_data = topo.face(face)?;
    let (normal, offset) = match face_data.surface() {
        FaceSurface::Plane { normal, d } => (*normal, *d),
        _ => return Ok(None),
    };
    // The axis must lie in the profile plane, running across its normal and
    // through it, else the swept surface is not a torus of revolution.
    let across = normal.length();
    if normal.dot(axis).abs() > 1e-9 * across
        || (dot_normal_point(normal, axis_origin) - offset).abs() > Tolerance::new().linear * across
    {
        return Ok(None);
    }
    let wire_ids: Vec<brepkit_topology::wire::WireId> = std::iter::once(face_data.outer_wire())
        .chain(face_data.inner_wires().iter().copied())
        .collect();

    let tol = Tolerance::new();
    let mut rings: Vec<Ring> = Vec::with_capacity(wire_ids.len());
    for wid in wire_ids {
        let wire = topo.wire(wid)?;
        let [oe] = wire.edges() else {
            return Ok(None);
        };
        let edge = topo.edge(oe.edge())?;
        if edge.start() != edge.end() {
            return Ok(None);
        }
        let (center, radius, circ_normal) = match edge.curve() {
            EdgeCurve::Circle(c) => (c.center(), c.radius(), c.normal()),
            _ => return Ok(None),
        };
        // Major radius = perpendicular distance from the circle center to the
        // axis. The circle must clear the axis; otherwise the revolution is a
        // sphere (center on axis) or a self-intersecting spindle, and both
        // fall back. A circle touching the axis sweeps a horn torus, whole
        // only for a full turn: a partial turn's two caps would meet at the
        // pinch.
        let to_center = center - axis_origin;
        let along = to_center.dot(axis);
        let major_radius = (to_center - axis * along).length();
        let horn = (major_radius - radius).abs() <= tol.linear;
        if major_radius < radius - tol.linear || (horn && !is_full) {
            return Ok(None);
        }
        let torus_center = axis_origin + axis * along;
        let surface = brepkit_math::surfaces::ToroidalSurface::with_axis(
            torus_center,
            major_radius,
            if horn { major_radius } else { radius },
            axis,
        )
        .map_err(crate::OperationsError::Math)?;
        rings.push(Ring {
            edge: oe.edge(),
            vertex: edge.start(),
            center,
            radius,
            normal: circ_normal,
            torus_center,
            surface,
        });
    }

    if is_full {
        // One doubly-periodic torus face per circle, like
        // `primitives::make_torus`: a single seam vertex with two degenerate
        // seam edges forming the fundamental polygon a → b → a⁻¹ → b⁻¹. A
        // hole's torus faces into the hole and bounds a cavity of its own.
        let mut shells = Vec::with_capacity(rings.len());
        for (i, ring) in rings.iter().enumerate() {
            let seam = ring.surface.evaluate(0.0, 0.0);
            let v0 = topo.add_vertex(Vertex::new(seam, tol.linear));
            let ea = topo.add_edge(Edge::new(v0, v0, EdgeCurve::Line));
            let eb = topo.add_edge(Edge::new(v0, v0, EdgeCurve::Line));
            let wid = topo.add_wire(
                Wire::new(
                    vec![
                        OrientedEdge::new(ea, true),
                        OrientedEdge::new(eb, true),
                        OrientedEdge::new(ea, false),
                        OrientedEdge::new(eb, false),
                    ],
                    true,
                )
                .map_err(crate::OperationsError::Topology)?,
            );
            let surface = FaceSurface::Torus(ring.surface.clone());
            let face_id = if i == 0 {
                topo.add_face(Face::new(wid, vec![], surface))
            } else {
                topo.add_face(Face::new_reversed(wid, vec![], surface))
            };
            shells.push(
                topo.add_shell(
                    Shell::new(vec![face_id]).map_err(crate::OperationsError::Topology)?,
                ),
            );
        }
        let outer = shells.remove(0);
        return Ok(Some(topo.add_solid(Solid::new(outer, shells))));
    }

    // Partial turn: each circle bounds the start; its rotated copy bounds the
    // end; the seam is the arc its vertex sweeps (an axis-centred `Circle3D`
    // arc whose CCW start→end span is exactly `angle`).
    let sweep0 = axis
        .cross(rings[0].center - rings[0].torus_center)
        .normalize()
        .map_err(crate::OperationsError::Math)?;
    let start_normal = -sweep0;
    let final_normal = rotate_vec(sweep0, axis, angle);
    let p_start = topo.vertex(rings[0].vertex)?.point();
    let p_end = rotate_point(p_start, axis_origin, axis, angle);

    // End caps: planar faces whose outward normals oppose (start) and follow
    // (end) the sweep direction; the profile's circle bounds each, wound CCW
    // about the cap normal, and each hole's circle is wound the other way,
    // whichever way the circle's own normal faces.
    let mut faces = Vec::with_capacity(rings.len() + 2);
    let mut start_cap: Vec<OrientedEdge> = Vec::with_capacity(rings.len());
    let mut end_cap: Vec<OrientedEdge> = Vec::with_capacity(rings.len());
    for (i, ring) in rings.iter().enumerate() {
        let hole = i > 0;
        let p0 = topo.vertex(ring.vertex)?.point();
        let (seam_r, seam_z) = radial_axial(p0, axis_origin, axis);
        if seam_r < tol.linear {
            return Ok(None); // a circle's vertex on the axis — cannot seam
        }
        let p1 = rotate_point(p0, axis_origin, axis, angle);
        let v1 = topo.add_vertex(Vertex::new(p1, tol.linear));
        let end_center = rotate_point(ring.center, axis_origin, axis, angle);
        let end_normal = rotate_vec(ring.normal, axis, angle);
        let end_circle = brepkit_math::curves::Circle3D::new(end_center, end_normal, ring.radius)
            .map_err(crate::OperationsError::Math)?;
        let end_eid = topo.add_edge(Edge::new(v1, v1, EdgeCurve::Circle(end_circle)));
        let seam_circle =
            brepkit_math::curves::Circle3D::new(axis_origin + axis * seam_z, axis, seam_r)
                .map_err(crate::OperationsError::Math)?;
        let seam_eid = topo.add_edge(Edge::new(ring.vertex, v1, EdgeCurve::Circle(seam_circle)));

        let start_fwd = (ring.normal.dot(start_normal) > 0.0) != hole;
        let end_fwd = (end_normal.dot(final_normal) > 0.0) != hole;
        start_cap.push(OrientedEdge::new(ring.edge, start_fwd));
        end_cap.push(OrientedEdge::new(end_eid, end_fwd));

        // Orient the band out of the material at the tube's outer equator,
        // mid-sweep: away from the axis for the profile's circle, toward it
        // for a hole's.
        let radial_c = (ring.center - ring.torus_center)
            .normalize()
            .map_err(crate::OperationsError::Math)?;
        let outer0 = ring.center + radial_c * ring.radius;
        let probe = rotate_point(outer0, axis_origin, axis, angle / 2.0);
        let (pu, pv) = ring.surface.project_point(probe);
        let nat = ring.surface.normal(pu, pv);
        let out_probe = probe - (axis_origin + axis * axis.dot(probe - axis_origin));
        let wall_reversed = (nat.dot(out_probe) < 0.0) != hole;
        // The band runs each circle it shares with a cap the other way round,
        // a reversed face's edges counting backward.
        let wall_wid = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(ring.edge, start_fwd == wall_reversed),
                    OrientedEdge::new(seam_eid, true),
                    OrientedEdge::new(end_eid, end_fwd == wall_reversed),
                    OrientedEdge::new(seam_eid, false),
                ],
                true,
            )
            .map_err(crate::OperationsError::Topology)?,
        );
        let surface = FaceSurface::Torus(ring.surface.clone());
        faces.push(if wall_reversed {
            topo.add_face(Face::new_reversed(wall_wid, vec![], surface))
        } else {
            topo.add_face(Face::new(wall_wid, vec![], surface))
        });
    }

    let mut cap = |edges: Vec<OrientedEdge>, normal: Vec3, at: Point3| {
        let mut wires = Vec::with_capacity(edges.len());
        for oe in edges {
            wires.push(
                topo.add_wire(Wire::new(vec![oe], true).map_err(crate::OperationsError::Topology)?),
            );
        }
        let outer = wires.remove(0);
        Ok::<_, crate::OperationsError>(topo.add_face(Face::new(
            outer,
            wires,
            FaceSurface::Plane {
                normal,
                d: dot_normal_point(normal, at),
            },
        )))
    };
    faces.push(cap(start_cap, start_normal, p_start)?);
    faces.push(cap(end_cap, final_normal, p_end)?);

    let shell_id = topo.add_shell(Shell::new(faces).map_err(crate::OperationsError::Topology)?);
    Ok(Some(topo.add_solid(Solid::new(shell_id, vec![]))))
}

/// A wire's vertices in traversal order, each curved edge adding samples
/// between its ends, so a boundary of arcs (a half ring, whose four vertices
/// lie on one line) keeps its shape: three for a conic, and for a spline
/// [`span_samples`] over each knot span, however narrow.
fn traversal_samples(
    topo: &Topology,
    oriented: &[OrientedEdge],
) -> Result<Vec<Point3>, crate::OperationsError> {
    let mut pts: Vec<Point3> = Vec::with_capacity(oriented.len() * 4);
    for oe in oriented {
        let edge = topo.edge(oe.edge())?;
        let ns = topo.vertex(edge.start())?.point();
        let ne = topo.vertex(edge.end())?.point();
        let (from, to) = if oe.is_forward() { (ns, ne) } else { (ne, ns) };
        pts.push(from);
        let curve = edge.curve();
        match curve {
            EdgeCurve::Line => {}
            EdgeCurve::NurbsCurve(_) => {
                if let Some(along) = edge_span_nurbs(curve, oe.is_forward(), (from, to))? {
                    pts.extend(span_samples(&along));
                }
            }
            // Sampled in the curve's NATURAL direction, then reversed to
            // traversal order: sampling from traversal endpoints picks the CCW
            // complement of a reversed arc.
            EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => {
                let (t0, t1) = curve.domain_with_endpoints(ns, ne);
                let mut interior: Vec<Point3> = [0.25, 0.5, 0.75]
                    .iter()
                    .map(|f| curve.evaluate_with_endpoints((t1 - t0).madd(*f, t0), ns, ne))
                    .collect();
                if !oe.is_forward() {
                    interior.reverse();
                }
                pts.extend(interior);
            }
        }
    }
    Ok(pts)
}

/// Traversal winding of a profile wire in the (radial, axial) chart about
/// `axis`, or `None` when the chart polygon is degenerate.
///
/// The chart's radial basis is the direction of the profile's own
/// farthest-off-axis sample, matching [`try_analytic_full_revolution`], so the
/// shoelace sign is comparable between the two paths. Curved edges contribute
/// interior samples in traversal order, so an arc-dominated profile (a single
/// closed circle) does not degenerate to its vertex count.
fn profile_chart_is_ccw(
    topo: &Topology,
    oriented: &[OrientedEdge],
    axis_origin: Point3,
    axis: Vec3,
) -> Result<Option<bool>, crate::OperationsError> {
    let pts = traversal_samples(topo, oriented)?;

    let mut e_r: Option<Vec3> = None;
    let mut best_r = 0.0_f64;
    for &p in &pts {
        let v = p - axis_origin;
        let radial = v - axis * v.dot(axis);
        let r = radial.length();
        if r > best_r {
            best_r = r;
            e_r = radial.normalize().ok();
        }
    }
    let Some(e_r) = e_r else {
        return Ok(None); // whole profile on the axis
    };

    // Measured from the profile, not the axis origin: the winding of a loop
    // has nothing to do with how far along the axis that origin was placed.
    let anchor = pts[0];
    let chart: Vec<(f64, f64)> = pts
        .iter()
        .map(|p| {
            let v = *p - anchor;
            (v.dot(e_r), v.dot(axis))
        })
        .collect();
    let mut area2 = 0.0_f64;
    let mut scale = 0.0_f64;
    for i in 0..chart.len() {
        let (x0, y0) = chart[i];
        let (x1, y1) = chart[(i + 1) % chart.len()];
        area2 += x0.madd(y1, -(x1 * y0));
        scale = scale.max(x0.abs()).max(y0.abs());
    }
    if area2.abs() <= scale * scale * 1e-9 {
        return Ok(None);
    }
    Ok(Some(area2 > 0.0))
}

/// Revolve a face around an axis to produce a solid of revolution.
///
/// The profile surface may be planar or curved — only its boundary is used. A
/// full revolution (2π) has no caps, so it accepts any boundary; a partial
/// revolution closes its ends with planar caps and therefore requires a planar
/// profile boundary.
///
/// # Parameters
///
/// - `face` — a face whose outer wire defines the profile
/// - `axis_origin` — a point on the rotation axis
/// - `axis_direction` — direction of the rotation axis (will be normalized)
/// - `angle_radians` — rotation angle in radians, in (0, 2π]; an angle in
///   [-2π, 0) turns the other way, as about the reversed axis
///
/// When the input face has inner wires (holes), they are propagated:
/// inner wire edges generate revolution surfaces facing into the passage,
/// whichever way each hole is wound, and start/end cap faces include the inner
/// wires as holes.
///
/// # Errors
///
/// Returns an error if the axis is zero-length, the angle is out of range, the
/// profile's sweep is shown to pass through itself (a planar profile across
/// the axis's shadow on its plane, or a boundary in no one plane whose
/// drawing in distance from the axis and height along it crosses itself),
/// or a partial revolution is requested for a non-planar profile boundary.
#[allow(clippy::too_many_lines)]
pub fn revolve(
    topo: &mut Topology,
    face: FaceId,
    axis_origin: Point3,
    axis_direction: Vec3,
    angle_radians: f64,
) -> Result<SolidId, crate::OperationsError> {
    let tol = Tolerance::new();

    if tol.approx_eq(axis_direction.length_squared(), 0.0) {
        return Err(crate::OperationsError::InvalidInput {
            reason: "revolve axis direction is zero-length".into(),
        });
    }
    let axis = axis_direction.normalize()?;

    let size = angle_radians.abs();
    let in_range = size > 0.0 && size <= 2.0f64.madd(PI, tol.angular);
    if !in_range {
        return Err(crate::OperationsError::InvalidInput {
            reason: format!("revolve angle must be in [-2π, 0) or (0, 2π], got {angle_radians}"),
        });
    }
    let axis = if angle_radians < 0.0 { -axis } else { axis };

    let is_full = size >= 2.0f64.madd(PI, -tol.angular);
    let angle = if is_full { 2.0 * PI } else { size };

    let face_data = topo.face(face)?;
    // A planar profile keeps its stored plane normal; a non-planar surface has
    // its profile normal derived from the boundary below. The gate that rejected
    // every non-planar face is gone.
    let stored_plane_normal = match face_data.surface() {
        FaceSurface::Plane { normal, .. } => Some(*normal),
        FaceSurface::Cylinder(_)
        | FaceSurface::Cone(_)
        | FaceSurface::Sphere(_)
        | FaceSurface::Torus(_)
        | FaceSurface::Nurbs(_) => None,
    };
    // A plane normal to the axis only turns within itself: it sweeps an annulus
    // with no volume, and every face built from it lies in that one plane.
    if let Some(normal) = stored_plane_normal
        && normal.normalize()?.cross(axis).length() < 1e-9
    {
        return Err(crate::OperationsError::InvalidInput {
            reason: "revolve profile's plane is perpendicular to the axis: it sweeps no volume"
                .into(),
        });
    }
    let input_wire_id = face_data.outer_wire();
    let inner_wire_ids: Vec<brepkit_topology::wire::WireId> = face_data.inner_wires().to_vec();
    if let Some(normal) = stored_plane_normal
        && profile_reaches_across_axis(
            topo,
            topo.wire(input_wire_id)?.edges(),
            normal,
            axis_origin,
            axis,
        )?
    {
        return Err(crate::OperationsError::InvalidInput {
            reason: "the revolve profile reaches across the axis, so its sweep would pass \
                     through itself: keep the profile on one side of the axis"
                .into(),
        });
    }

    // A profile on a curved surface sweeps its boundary alone. A boundary
    // shown to lie in one plane sweeps that plane's region, which is read as
    // above; any other is read in a full turn by the drawing of its points'
    // distance from the axis and height along it. A few samples in one
    // plane do not show that: a spline can leave it between them.
    if stored_plane_normal.is_none() {
        let oriented = topo.wire(input_wire_id)?.edges().to_vec();
        let samples = traversal_samples(topo, &oriented)?;
        let mut flat = None;
        if let (Ok(normal), Some(&origin)) = (
            crate::winding::newell_normal(&samples).normalize(),
            samples.first(),
        ) {
            let scale = samples
                .iter()
                .fold(0.0_f64, |m, p| m.max((*p - origin).length()));
            if boundary_in_plane(topo, &oriented, (origin, normal), PLANARITY_REL_TOL * scale)? {
                flat = Some(normal);
            }
        }
        let crosses = match flat {
            Some(normal) => {
                normal.cross(axis).length() >= 1e-9
                    && profile_reaches_across_axis(topo, &oriented, normal, axis_origin, axis)?
            }
            None => is_full && boundary_sweep_meets_itself(topo, &oriented, axis_origin, axis)?,
        };
        if crosses {
            return Err(crate::OperationsError::InvalidInput {
                reason: "the revolve profile reaches across the axis, so its sweep would pass \
                         through itself: keep the profile on one side of the axis"
                    .into(),
            });
        }
    }

    // Fast exact path: a revolution of a single circular profile that clears
    // the axis is a torus (full turn: one doubly-periodic face; partial turn:
    // one trimmed band + two disc caps). Build it analytically instead of
    // faceting the circle into chords, which undershoots the analytic volume
    // by ~2% (gh #968).
    if let Some(solid) = try_circle_revolution_torus(topo, face, axis_origin, axis, angle, is_full)?
    {
        return Ok(solid);
    }

    // A half disc turned whole about its diameter is the ball `make_sphere`
    // builds, whose two hemispheres the boolean engine reads exactly.
    if let Some(solid) = try_ball_revolution(topo, face, axis_origin, axis, is_full)? {
        return Ok(solid);
    }

    // Fast exact path: a full revolution of a fully-analytic profile builds one
    // periodic face per profile edge (cylinder/cone/torus walls + planar disc
    // caps), matching the primitives — instead of the segmented NURBS bands.
    if let Some(solid) =
        try_analytic_full_revolution(topo, face, axis_origin, axis, is_full, false)?
    {
        return Ok(solid);
    }

    // Profile-plane normal for cap orientation and side-face winding. A planar
    // profile keeps its stored normal, corrected to the CCW convention (the
    // outer wire may be CW-wound, e.g. from brepjs). A non-planar surface
    // derives the normal from the boundary's Newell normal. Partial revolutions
    // close the ends with planar caps, so a non-planar boundary is only allowed
    // for a full revolution.
    let input_normal = {
        let wire = topo.wire(input_wire_id)?;
        let oes: Vec<_> = wire.edges().to_vec();
        let wire_positions: Vec<Point3> = oes
            .iter()
            .map(|oe| -> Result<Point3, crate::OperationsError> {
                let edge = topo.edge(oe.edge())?;
                let vid = if oe.is_forward() {
                    edge.start()
                } else {
                    edge.end()
                };
                Ok(topo.vertex(vid)?.point())
            })
            .collect::<Result<_, _>>()?;
        if let Some(normal) = stored_plane_normal {
            // Planar profile: keep the stored normal, corrected to CCW.
            if crate::winding::is_cw_winding(&traversal_samples(topo, &oes)?, &normal) {
                -normal
            } else {
                normal
            }
        } else if is_full {
            // A full revolution has no caps, so the profile normal is unused;
            // accept any boundary (including a single closed edge). Derive a
            // best-effort normal, falling back to the axis when degenerate.
            crate::winding::newell_normal(&wire_positions)
                .normalize()
                .unwrap_or(axis)
        } else {
            // A partial revolution closes its ends with planar caps, so the
            // boundary must be a planar polygon.
            if wire_positions.len() < 3 {
                return Err(crate::OperationsError::InvalidInput {
                    reason: "partial revolve of a non-planar profile requires a polygonal boundary"
                        .into(),
                });
            }
            let normal = crate::winding::newell_normal(&wire_positions).normalize()?;
            let plane_pt = wire_positions[0];
            let max_dev = wire_positions
                .iter()
                .map(|p| (*p - plane_pt).dot(normal).abs())
                .fold(0.0, f64::max);
            let scale = wire_positions
                .iter()
                .map(|p| (*p - plane_pt).length())
                .fold(0.0, f64::max);
            if max_dev > PLANARITY_REL_TOL * scale {
                return Err(crate::OperationsError::InvalidInput {
                    reason: "partial revolve of a non-planar profile boundary is not supported"
                        .into(),
                });
            }
            normal
        }
    };

    // The sweep runs in +θ = axis × e_r, so a profile whose traversal is CCW in
    // the (radial, axial) chart faces AGAINST it and revolves into an inward
    // solid — consistently wound, but with every normal inverted, which every
    // downstream orientation test then rejects (the shell classifies as a hole).
    // `try_analytic_full_revolution` derives each face's material-outward side
    // from this same shoelace sign; the segmented path builds faces straight
    // from traversal order, so normalize the traversal itself instead. A
    // degenerate chart leaves the traversal alone.
    let flip_traversal = {
        let oes = topo.wire(input_wire_id)?.edges().to_vec();
        profile_chart_is_ccw(topo, &oes, axis_origin, axis)?.unwrap_or(false)
    };
    let input_normal = if flip_traversal {
        -input_normal
    } else {
        input_normal
    };

    let (num_segs, seg_angle) = arc_segmentation(angle);
    let num_boundaries = if is_full { num_segs } else { num_segs + 1 };

    let revolve_wire = |topo: &mut Topology,
                        wire_id: brepkit_topology::wire::WireId,
                        flip: bool|
     -> Result<WireRevolveData, crate::OperationsError> {
        let wire = topo.wire(wire_id)?;
        let original_oriented: Vec<_> = wire.edges().to_vec();

        // Cut closed edges (a full circle, an ellipse, a closed spline) into
        // exact pieces, each sweeping its own band.
        let split_oriented =
            crate::extrude::split_closed_wire_exact(topo, &original_oriented, tol.linear)?;
        let input_oriented: Vec<OrientedEdge> = if flip {
            split_oriented
                .iter()
                .rev()
                .map(|oe| OrientedEdge::new(oe.edge(), !oe.is_forward()))
                .collect()
        } else {
            split_oriented
        };
        // An arc about a point a hair off the axis takes the meridian of the
        // sphere about the axis, so its band's edges lie on the sphere. The
        // later rings turn the meridian, and a partial revolve's start cap
        // takes it too.
        let input_oriented = input_oriented
            .into_iter()
            .map(|oe| -> Result<OrientedEdge, crate::OperationsError> {
                let edge = topo.edge(oe.edge())?;
                let (start, end) = (edge.start(), edge.end());
                let (a, b) = (topo.vertex(start)?.point(), topo.vertex(end)?.point());
                let Some(meridian) = axis_sphere_meridian(edge.curve(), a, b, axis_origin, axis)
                else {
                    return Ok(oe);
                };
                let edge = topo.add_edge(Edge::new(start, end, EdgeCurve::Circle(meridian)));
                Ok(OrientedEdge::new(edge, oe.is_forward()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let n = input_oriented.len();

        let mut input_verts: Vec<VertexId> = Vec::with_capacity(n);
        for oe in &input_oriented {
            let edge = topo.edge(oe.edge())?;
            let vid = if oe.is_forward() {
                edge.start()
            } else {
                edge.end()
            };
            input_verts.push(vid);
        }

        let input_positions: Vec<Point3> = input_verts
            .iter()
            .map(|&vid| {
                topo.vertex(vid)
                    .map(brepkit_topology::vertex::Vertex::point)
            })
            .collect::<Result<_, _>>()?;

        // A vertex on the axis stays put: one vertex for every ring, and no
        // circle swept from it.
        let on_axis: Vec<bool> = input_positions
            .iter()
            .map(|&p| radial_axial(p, axis_origin, axis).0 <= tol.linear)
            .collect();

        let mut ring_verts: Vec<Vec<VertexId>> = Vec::with_capacity(num_boundaries);
        ring_verts.push(input_verts.clone());

        for k in 1..num_boundaries {
            #[allow(clippy::cast_precision_loss)]
            let theta = seg_angle * (k as f64);
            let ring: Vec<VertexId> = input_positions
                .iter()
                .zip(&input_verts)
                .zip(&on_axis)
                .map(|((&pos, &vid), &fixed)| {
                    if fixed {
                        vid
                    } else {
                        let rotated = rotate_point(pos, axis_origin, axis, theta);
                        topo.add_vertex(Vertex::new(rotated, tol.linear))
                    }
                })
                .collect();
            ring_verts.push(ring);
        }

        let mut arc_edges: Vec<Vec<Option<brepkit_topology::edge::EdgeId>>> =
            Vec::with_capacity(num_segs);

        for seg in 0..num_segs {
            let next = next_ring_index(seg, num_segs, is_full);
            let mut seg_edges = Vec::with_capacity(n);
            for (i, (&start_vid, &end_vid)) in
                ring_verts[seg].iter().zip(&ring_verts[next]).enumerate()
            {
                if on_axis[i] {
                    seg_edges.push(None);
                    continue;
                }
                let start_pos = topo.vertex(start_vid)?.point();
                let end_pos = topo.vertex(end_vid)?.point();
                let curve = make_arc_curve(start_pos, end_pos, axis_origin, axis, seg_angle)?;
                seg_edges.push(Some(topo.add_edge(Edge::new(
                    start_vid,
                    end_vid,
                    EdgeCurve::NurbsCurve(curve),
                ))));
            }
            arc_edges.push(seg_edges);
        }

        let input_edge_ids: Vec<_> = input_oriented
            .iter()
            .map(brepkit_topology::wire::OrientedEdge::edge)
            .collect();

        let mut ring_edges: Vec<Vec<brepkit_topology::edge::EdgeId>> =
            Vec::with_capacity(num_boundaries);
        ring_edges.push(input_edge_ids);

        // Each later ring carries the profile's own curves turned about the
        // axis, run the way the input edges run (a chord in place of an arc
        // would bound the end cap and the next band by its secant).
        let input_curves: Vec<EdgeCurve> = input_oriented
            .iter()
            .map(|oe| topo.edge(oe.edge()).map(|e| e.curve().clone()))
            .collect::<Result<_, _>>()?;
        let along_axis: Vec<bool> = (0..n)
            .map(|i| {
                let next = (i + 1) % n;
                if !(on_axis[i] && on_axis[next]) {
                    return false;
                }
                let (a, b) = if input_oriented[i].is_forward() {
                    (input_positions[i], input_positions[next])
                } else {
                    (input_positions[next], input_positions[i])
                };
                let (t0, t1) = input_curves[i].domain_with_endpoints(a, b);
                let mid = input_curves[i].evaluate_with_endpoints(0.5 * (t0 + t1), a, b);
                radial_axial(mid, axis_origin, axis).0 <= tol.linear
            })
            .collect();
        for (k, ring) in ring_verts.iter().enumerate().skip(1) {
            #[allow(clippy::cast_precision_loss)]
            let turn = rotation_about(axis_origin, axis, seg_angle * (k as f64));
            let mut edges = Vec::with_capacity(n);
            for i in 0..n {
                let next_i = (i + 1) % n;
                // An edge along the axis is the same edge at every angle.
                if along_axis[i] {
                    edges.push(input_oriented[i].edge());
                    continue;
                }
                let (curve, _) = crate::transform::curve_image(&input_curves[i], &turn)?;
                let (start, end) = if input_oriented[i].is_forward() {
                    (ring[i], ring[next_i])
                } else {
                    (ring[next_i], ring[i])
                };
                edges.push(topo.add_edge(Edge::new(start, end, curve)));
            }
            ring_edges.push(edges);
        }

        Ok(WireRevolveData {
            ring_verts,
            arc_edges,
            ring_edges,
            along_axis,
            input_oriented,
            n,
        })
    };

    let outer = revolve_wire(topo, input_wire_id, flip_traversal)?;

    // A hole runs against the normalized outer wire, whichever way the caller
    // wound it: one running with it would sweep as material, not as a passage.
    let mut inner_data: Vec<WireRevolveData> = Vec::new();
    for &iw_id in &inner_wire_ids {
        let oes = topo.wire(iw_id)?.edges().to_vec();
        let flip = profile_chart_is_ccw(topo, &oes, axis_origin, axis)? == Some(false);
        inner_data.push(revolve_wire(topo, iw_id, flip)?);
    }

    // Collect input positions for outer wire (needed for cap face normals).
    let input_positions: Vec<Point3> = outer.ring_verts[0]
        .iter()
        .map(|&vid| {
            topo.vertex(vid)
                .map(brepkit_topology::vertex::Vertex::point)
        })
        .collect::<Result<_, _>>()?;

    let mut all_faces = Vec::new();
    let mut caps = Vec::new();

    // Start cap (bottom): reversed copy of input face for partial revolution.
    if !is_full {
        let reversed_edges: Vec<OrientedEdge> = outer
            .input_oriented
            .iter()
            .rev()
            .map(|oe| OrientedEdge::new(oe.edge(), !oe.is_forward()))
            .collect();
        let wire = Wire::new(reversed_edges, true).map_err(crate::OperationsError::Topology)?;
        let wid = topo.add_wire(wire);

        // Create inner wire holes for the bottom cap.
        let mut bottom_inner_wires = Vec::new();
        for iwd in &inner_data {
            let inner_reversed: Vec<OrientedEdge> = iwd
                .input_oriented
                .iter()
                .rev()
                .map(|oe| OrientedEdge::new(oe.edge(), !oe.is_forward()))
                .collect();
            let iw = Wire::new(inner_reversed, true).map_err(crate::OperationsError::Topology)?;
            bottom_inner_wires.push(topo.add_wire(iw));
        }

        let bottom_normal = -input_normal;
        let bottom_d = dot_normal_point(bottom_normal, input_positions[0]);
        let fid = topo.add_face(Face::new(
            wid,
            bottom_inner_wires,
            FaceSurface::Plane {
                normal: bottom_normal,
                d: bottom_d,
            },
        ));
        all_faces.push(fid);
        caps.push(fid);
    }

    // The side faces, a wire at a time. Each reads which way it faces off its
    // wire's traversal, so a hole's bands face into the passage.
    for wire_data in std::iter::once(&outer).chain(&inner_data) {
        for seg in 0..num_segs {
            let next = next_ring_index(seg, num_segs, is_full);

            for i in 0..wire_data.n {
                let next_i = (i + 1) % wire_data.n;

                let fwd_seg = wire_data.input_oriented[i].is_forward();
                let fwd_next = fwd_seg;
                // An edge along the axis sweeps nothing.
                if wire_data.along_axis[i] {
                    continue;
                }

                let p0_start = topo.vertex(wire_data.ring_verts[seg][i])?.point();
                let p0_end = topo.vertex(wire_data.ring_verts[next][i])?.point();
                let p1_start = topo.vertex(wire_data.ring_verts[seg][next_i])?.point();
                let p1_end = topo.vertex(wire_data.ring_verts[next][next_i])?.point();

                let profile_curve = topo
                    .edge(wire_data.input_oriented[i].edge())?
                    .curve()
                    .clone();
                // A spline or ellipse edge sweeps one wall however many quarter
                // turns a part turn takes, one rational span a quarter, as its
                // line and circle neighbours' bands merge into one face below.
                // The wall is built whole with the first quarter. An end on
                // the axis sweeps no arc, so the wall closes there (a dome),
                // at both ends a lune (an egg); an edge not shown to keep
                // clear of the axis between its ends keeps its wedges.
                let whole_wall = !is_full
                    && num_segs > 1
                    && sweeps_whole_wall(
                        topo,
                        wire_data.input_oriented[i].edge(),
                        (p0_start, p1_start),
                        input_normal,
                        axis_origin,
                        axis,
                    )?;
                if whole_wall {
                    if seg > 0 {
                        continue;
                    }
                    let profile = profile_band_curve(
                        &profile_curve,
                        fwd_seg,
                        (p0_start, p1_start),
                        axis_origin,
                        axis,
                        0.0,
                    )?
                    .ok_or_else(|| crate::OperationsError::InvalidInput {
                        reason: "a spline wall needs a curved profile edge".into(),
                    })?;
                    let surface = FaceSurface::Nurbs(curve_revolution_spans(
                        &profile,
                        axis_origin,
                        axis,
                        seg_angle,
                        num_segs,
                    )?);
                    let last = num_segs;
                    let mut loop_edges =
                        vec![OrientedEdge::new(wire_data.ring_edges[0][i], fwd_seg)];
                    for arcs in wire_data.arc_edges.iter().take(num_segs) {
                        loop_edges.extend(arcs[next_i].map(|e| OrientedEdge::new(e, true)));
                    }
                    loop_edges.push(OrientedEdge::new(wire_data.ring_edges[last][i], !fwd_seg));
                    for arcs in wire_data.arc_edges.iter().take(num_segs).rev() {
                        loop_edges.extend(arcs[i].map(|e| OrientedEdge::new(e, false)));
                    }
                    let wire =
                        Wire::new(loop_edges, true).map_err(crate::OperationsError::Topology)?;
                    let wire_id = topo.add_wire(wire);
                    all_faces.push(topo.add_face(Face::new(wire_id, vec![], surface)));
                    continue;
                }
                #[allow(clippy::cast_precision_loss)]
                let seg_start = seg_angle * seg as f64;
                let (surface, reversed) = revolution_band_surface(
                    &profile_curve,
                    wire_data.input_oriented[i].is_forward(),
                    p0_start,
                    p0_end,
                    p1_start,
                    p1_end,
                    axis_origin,
                    axis,
                    seg_angle,
                    seg_start,
                )?;

                // A reversed face flips every edge's effective traversal, so the
                // wire must be built reversed too or the face traverses its
                // shared edges in the same effective sense as its neighbours.
                // A vertex on the axis sweeps no circle, so the band closes at
                // it: a wedge of three edges.
                let arc = |k: usize, forward: bool| {
                    wire_data.arc_edges[seg][k].map(|e| OrientedEdge::new(e, forward))
                };
                let loop_edges: Vec<OrientedEdge> = if reversed {
                    [
                        arc(i, true),
                        Some(OrientedEdge::new(wire_data.ring_edges[next][i], fwd_next)),
                        arc(next_i, false),
                        Some(OrientedEdge::new(wire_data.ring_edges[seg][i], !fwd_seg)),
                    ]
                } else {
                    [
                        Some(OrientedEdge::new(wire_data.ring_edges[seg][i], fwd_seg)),
                        arc(next_i, true),
                        Some(OrientedEdge::new(wire_data.ring_edges[next][i], !fwd_next)),
                        arc(i, false),
                    ]
                }
                .into_iter()
                .flatten()
                .collect();
                let side_wire =
                    Wire::new(loop_edges, true).map_err(crate::OperationsError::Topology)?;

                let side_wire_id = topo.add_wire(side_wire);

                let fid = if reversed {
                    topo.add_face(Face::new_reversed(side_wire_id, vec![], surface))
                } else {
                    topo.add_face(Face::new(side_wire_id, vec![], surface))
                };
                all_faces.push(fid);
            }
        }
    }

    // End cap (top): rotated copy of the profile for partial revolution.
    if !is_full {
        let last_ring = num_boundaries - 1;
        let top_wire = Wire::new(
            outer.ring_edges[last_ring]
                .iter()
                .zip(&outer.input_oriented)
                .map(|(&eid, input)| OrientedEdge::new(eid, input.is_forward()))
                .collect(),
            true,
        )
        .map_err(crate::OperationsError::Topology)?;
        let top_wire_id = topo.add_wire(top_wire);

        // Create inner wire holes for the top cap.
        let mut top_inner_wires = Vec::new();
        for iwd in &inner_data {
            let inner_top_edges: Vec<OrientedEdge> = iwd.ring_edges[last_ring]
                .iter()
                .zip(&iwd.input_oriented)
                .map(|(&eid, input)| OrientedEdge::new(eid, input.is_forward()))
                .collect();
            let iw = Wire::new(inner_top_edges, true).map_err(crate::OperationsError::Topology)?;
            top_inner_wires.push(topo.add_wire(iw));
        }

        let rotated_normal = rotate_vec(input_normal, axis, angle);
        let top_pos = topo.vertex(outer.ring_verts[last_ring][0])?.point();
        let top_d = dot_normal_point(rotated_normal, top_pos);

        let fid = topo.add_face(Face::new(
            top_wire_id,
            top_inner_wires,
            FaceSurface::Plane {
                normal: rotated_normal,
                d: top_d,
            },
        ));
        all_faces.push(fid);
        caps.push(fid);
    }

    let shell = Shell::new(all_faces).map_err(crate::OperationsError::Topology)?;
    let shell_id = topo.add_shell(shell);
    let solid = topo.add_solid(Solid::new(shell_id, vec![]));

    // Each quarter turn built its own faces. A band of one surface is one
    // face, as the primitives have it. A band reaching the axis stays in its
    // quarters: merged past half a turn, a cone or ball face around its apex
    // meshes open. So do the bands beside a cap all but square to the axis:
    // `unify_faces` reads planes within a fraction of a degree as one, and
    // would join the cap to the flat bands it stands off.
    // A line square to the axis from a vertex on it sweeps a disc about its
    // centre, which meshes whole however far round it goes: only a band that
    // leans to its point on the axis keeps its quarters.
    let mut touches_axis = false;
    for wire_data in std::iter::once(&outer).chain(&inner_data) {
        let n = wire_data.n;
        let ring: Vec<Point3> = wire_data.ring_verts[0]
            .iter()
            .map(|&v| topo.vertex(v).map(brepkit_topology::vertex::Vertex::point))
            .collect::<Result<_, _>>()?;
        for (i, &p) in ring.iter().enumerate() {
            if radial_axial(p, axis_origin, axis).0 > tol.linear {
                continue;
            }
            for (e, q) in [
                ((i + n - 1) % n, ring[(i + n - 1) % n]),
                (i, ring[(i + 1) % n]),
            ] {
                if wire_data.along_axis[e] {
                    continue;
                }
                let square = matches!(
                    topo.edge(wire_data.input_oriented[e].edge())?.curve(),
                    EdgeCurve::Line
                ) && (radial_axial(q, axis_origin, axis).1
                    - radial_axial(p, axis_origin, axis).1)
                    .abs()
                    <= tol.linear;
                // A spline wall is one face already, closing at the axis.
                let whole = num_segs > 1
                    && sweeps_whole_wall(
                        topo,
                        wire_data.input_oriented[e].edge(),
                        if e == i { (p, q) } else { (q, p) },
                        input_normal,
                        axis_origin,
                        axis,
                    )?;
                touches_axis |= !square && !whole;
            }
        }
        for oe in &wire_data.input_oriented {
            let edge = topo.edge(oe.edge())?;
            let ends = (
                topo.vertex(edge.start())?.point(),
                topo.vertex(edge.end())?.point(),
            );
            let ends = if oe.is_forward() {
                ends
            } else {
                (ends.1, ends.0)
            };
            touches_axis |= !(num_segs > 1
                && sweeps_whole_wall(topo, oe.edge(), ends, input_normal, axis_origin, axis)?)
                && curved_edge_reaches_axis(topo, oe.edge(), axis_origin, axis)?;
        }
    }
    let cap_across_axis = (input_normal.dot(axis).abs() - 1.0).abs() < CAP_ACROSS_AXIS;
    // The caps stay faces of their own: a half turn sets them in one plane,
    // either side of the axis.
    if !is_full && num_segs > 1 && !touches_axis && !cap_across_axis {
        crate::heal::unify_faces_keeping(topo, solid, &caps)?;
    }

    Ok(solid)
}

/// Whether a planar profile has points of its outline on both sides of the
/// axis's shadow on its plane, the line of the plane's points nearest the
/// axis (the axis itself in a plane that holds it).
///
/// The plane meets each plane square to the axis in a line square to the
/// shadow, whose two points at one distance from the shadow lie at one
/// distance from the axis: the turn carries one onto the other. A profile
/// across the shadow holds such pairs as near each other as may be, and its
/// sweep passes through itself for any angle: a full turn of an arc over
/// both poles covers its sphere twice. A profile on one side holds no such
/// pair, and its sweep is clear. A point on the shadow, or off it by a
/// millionth of the profile's size (an arc drawn about a point a hair off
/// the axis), lies on neither side. Each edge is read at its extremes across
/// the shadow, not at samples, which an arc can pass the shadow between.
/// A point's distance from the shadow across the plane is its distance
/// along `normal × axis` from the axis's origin, as that direction is square
/// to both the axis and the plane.
fn profile_reaches_across_axis(
    topo: &Topology,
    oriented: &[OrientedEdge],
    plane_normal: Vec3,
    axis_origin: Point3,
    axis: Vec3,
) -> Result<bool, crate::OperationsError> {
    const SAMPLES: u32 = 64;
    let normal = plane_normal.normalize()?;
    let across = normal.cross(axis).normalize()?;
    let mut lo = Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut hi = Point3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    let mut edges = Vec::with_capacity(oriented.len());
    for oe in oriented {
        let edge = topo.edge(oe.edge())?;
        let (a, b) = (
            topo.vertex(edge.start())?.point(),
            topo.vertex(edge.end())?.point(),
        );
        let curve = edge.curve();
        let (t0, t1) = curve.domain_with_endpoints(a, b);
        // The samples give the profile's size, which only scales the
        // allowance.
        for k in 0..=SAMPLES {
            let p = curve.evaluate_with_endpoints(
                (t1 - t0).madd(f64::from(k) / f64::from(SAMPLES), t0),
                a,
                b,
            );
            lo = Point3::new(lo.x().min(p.x()), lo.y().min(p.y()), lo.z().min(p.z()));
            hi = Point3::new(hi.x().max(p.x()), hi.y().max(p.y()), hi.z().max(p.z()));
        }
        edges.push((curve.clone(), a, b, (t0, t1)));
    }
    let reach = 1e-6f64.madd((hi - lo).length(), Tolerance::new().linear);
    // Whether some point of the outline lies farther than `reach` on the
    // side of the axis that `sign` picks.
    let past = |sign: f64| -> Result<bool, crate::OperationsError> {
        let depth = |p: Point3| -sign * (p - axis_origin).dot(across);
        for (curve, a, b, (t0, t1)) in &edges {
            let below = match curve {
                EdgeCurve::Line => depth(*a).min(depth(*b)) < -reach,
                EdgeCurve::Circle(circle) => {
                    conic_least(|t| circle.evaluate(t), &depth, (*t0, *t1)) < -reach
                }
                EdgeCurve::Ellipse(ellipse) => {
                    conic_least(|t| ellipse.evaluate(t), &depth, (*t0, *t1)) < -reach
                }
                // An edge stored against its spline's direction reads its
                // span backward.
                EdgeCurve::NurbsCurve(nurbs) => spline_dips_below(
                    &nurbs_span(nurbs, t0.min(*t1), t0.max(*t1))?,
                    &depth,
                    -reach,
                )?,
            };
            if below {
                return Ok(true);
            }
        }
        Ok(false)
    };
    Ok(past(1.0)? && past(-1.0)?)
}

/// Whether each edge of a boundary lies within `slack` of the plane through
/// `origin` square to `normal`: a line by its ends, a circle or an ellipse
/// by its own plane, and a B-spline whose weights are all of one sign by its
/// control points, whose hull holds it. Any other edge is not shown to.
fn boundary_in_plane(
    topo: &Topology,
    oriented: &[OrientedEdge],
    (origin, normal): (Point3, Vec3),
    slack: f64,
) -> Result<bool, crate::OperationsError> {
    let off = |p: Point3| (p - origin).dot(normal).abs();
    for oe in oriented {
        let edge = topo.edge(oe.edge())?;
        let (a, b) = (
            topo.vertex(edge.start())?.point(),
            topo.vertex(edge.end())?.point(),
        );
        let held = match edge.curve() {
            EdgeCurve::Line => off(a) <= slack && off(b) <= slack,
            EdgeCurve::Circle(c) => {
                off(c.center()) <= slack && c.normal().cross(normal).length() * c.radius() <= slack
            }
            EdgeCurve::Ellipse(e) => {
                off(e.center()) <= slack
                    && e.normal().cross(normal).length() * e.semi_major().max(e.semi_minor())
                        <= slack
            }
            EdgeCurve::NurbsCurve(spline) => {
                let weights = spline.weights();
                (weights.iter().all(|&w| w > 0.0) || weights.iter().all(|&w| w < 0.0))
                    && spline.control_points().iter().all(|&p| off(p) <= slack)
            }
        };
        if !held {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether a profile boundary in no one plane sweeps through itself in a
/// full turn, where that can be shown.
///
/// The boundary is cut into pieces, each with a bound on how far it strays
/// from its chord: nothing for a line, the sag of a conic's arc (an
/// ellipse's no more than its major circle's), and the farthest control
/// point from the chord for a B-spline piece whose weights are all of one
/// sign (the same curve as with each weight turned). The
/// drawing of a point in the half-plane of distance from the axis and height
/// along it moves no two points farther apart than they are, and the drawing
/// of a chord strays from the chord drawn straight by no more than its
/// sideways length squared over eight times its least distance from the
/// axis, as the distance from the axis along it is convex and bends no more
/// than that. A piece's drawing lies within the sum of the two of its
/// straight chord.
///
/// The sweep meets itself where two pieces not next to each other cross in
/// the drawing: the ends of each straight chord lie on the two sides of the
/// other's line, beyond the other piece's bound. Two points of the boundary
/// then lie at one distance from the axis and at one height, and the turn
/// carries one onto the other. A boundary that winds round the axis with a
/// simple drawing sweeps a ring once and is kept.
///
/// What cannot be shown is kept: a boundary with a B-spline piece whose
/// weights differ in sign, one whose pieces come within their bounds of
/// each other in the drawing without such a crossing, or one whose drawing
/// takes more than [`MOST_CHORD_PAIRS`] pairs of chords to read.
#[allow(clippy::too_many_lines)]
fn boundary_sweep_meets_itself(
    topo: &Topology,
    oriented: &[OrientedEdge],
    axis_origin: Point3,
    axis: Vec3,
) -> Result<bool, crate::OperationsError> {
    const MOST_PIECES: f64 = 512.0;
    const NURBS_HALVINGS: u32 = 10;
    let samples = traversal_samples(topo, oriented)?;
    let Some(&first) = samples.first() else {
        return Ok(false);
    };
    let (lo, hi) = samples.iter().fold((first, first), |(lo, hi), p| {
        (
            Point3::new(lo.x().min(p.x()), lo.y().min(p.y()), lo.z().min(p.z())),
            Point3::new(hi.x().max(p.x()), hi.y().max(p.y()), hi.z().max(p.z())),
        )
    });
    let size = (hi - lo).length();
    let (step, sag) = (1e-2 * size, 1e-4 * size);
    // Each piece's start, in the wire's order, and how far it strays from
    // its chord.
    let mut pieces: Vec<(Point3, f64)> = Vec::new();
    for oe in oriented {
        let edge = topo.edge(oe.edge())?;
        let (ns, ne) = (
            topo.vertex(edge.start())?.point(),
            topo.vertex(edge.end())?.point(),
        );
        let curve = edge.curve();
        let (mut a, mut b) = curve.domain_with_endpoints(ns, ne);
        let head = curve.evaluate_with_endpoints(a, ns, ne);
        if (head - ns).length() > (head - ne).length() {
            std::mem::swap(&mut a, &mut b);
        }
        if !oe.is_forward() {
            std::mem::swap(&mut a, &mut b);
        }
        let at = |t: f64| curve.evaluate_with_endpoints(t, ns, ne);
        // The length along the curve and the radius whose arcs bound its
        // sag, for a line or a conic.
        let conic = match curve {
            EdgeCurve::Line => Some(((ne - ns).length(), 0.0)),
            EdgeCurve::Circle(c) => Some((c.radius() * (b - a).abs(), c.radius())),
            EdgeCurve::Ellipse(e) => {
                let longer = e.semi_major().max(e.semi_minor());
                Some((longer * (b - a).abs(), longer))
            }
            EdgeCurve::NurbsCurve(_) => None,
        };
        if let Some((length, radius)) = conic {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let count = (length / step).ceil().clamp(1.0, MOST_PIECES) as u32;
            let half_turn = 0.5 * (b - a).abs() / f64::from(count);
            let strays = radius * (1.0 - half_turn.cos());
            for k in 0..count {
                let t = (b - a).madd(f64::from(k) / f64::from(count), a);
                pieces.push((at(t), strays));
            }
            continue;
        }
        let EdgeCurve::NurbsCurve(spline) = curve else {
            continue;
        };
        let (lo, hi) = (a.min(b), a.max(b));
        let mut ends = vec![lo];
        ends.extend(spline.knots().iter().copied().filter(|&k| k > lo && k < hi));
        ends.push(hi);
        ends.dedup();
        let mut spans: Vec<(f64, f64)> = ends.windows(2).map(|w| (w[0], w[1])).collect();
        if a > b {
            spans = spans.into_iter().rev().map(|(x, y)| (y, x)).collect();
        }
        let strays = |from: f64, to: f64| {
            let (p, q) = (at(from), at(to));
            brepkit_math::nurbs::decompose::curve_bezier_between(spline, from, to)
                .ok()
                .filter(|hull| hull.iter().all(|c| c[3] > 0.0) || hull.iter().all(|c| c[3] < 0.0))
                .map_or(f64::INFINITY, |hull| {
                    hull.iter()
                        .map(|&[x, y, z, w]| off_segment(Point3::new(x / w, y / w, z / w), p, q))
                        .fold(0.0, f64::max)
                })
        };
        for (from, to) in spans {
            let mut pending = vec![(from, to, 0_u32)];
            while let Some((p, q, depth)) = pending.pop() {
                let e = strays(p, q);
                // No hull bounds the piece, and halving it gives none.
                if !e.is_finite() {
                    return Ok(false);
                }
                if e > sag && depth < NURBS_HALVINGS {
                    let mid = f64::midpoint(p, q);
                    pending.push((mid, q, depth + 1));
                    pending.push((p, mid, depth + 1));
                    continue;
                }
                pieces.push((at(p), e));
            }
        }
    }
    let n = pieces.len();
    if n < 3 {
        return Ok(false);
    }
    let radial = |p: Point3| {
        let v = p - axis_origin;
        v - axis * v.dot(axis)
    };
    // Each chord's least distance from the axis.
    let nearest = |p: Point3, q: Point3| {
        let (rp, rq) = (radial(p), radial(q));
        let d = rq - rp;
        let d2 = d.dot(d);
        let s = if d2 > 0.0 {
            (-rp.dot(d) / d2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (rp + d * s).length()
    };
    let drawn: Vec<(f64, f64)> = pieces
        .iter()
        .map(|&(p, _)| (radial(p).length(), (p - axis_origin).dot(axis)))
        .collect();
    // How far `x` lies to the left of the line from `a` to `b`.
    let side = |a: (f64, f64), b: (f64, f64), x: (f64, f64)| {
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let length = dx.hypot(dy);
        (length > 0.0).then(|| dx.madd(x.1 - a.1, -(dy * (x.0 - a.0))) / length)
    };
    // Each straight chord in the drawing and how far the piece's drawing
    // strays from it.
    let single: Vec<f64> = (0..n)
        .map(|i| {
            let ((p, e), (q, _)) = (pieces[i], pieces[(i + 1) % n]);
            let least = nearest(p, q);
            let sideways = (radial(q) - radial(p)).length();
            let bend = if least > 0.0 {
                sideways * sideways / (8.0 * least)
            } else {
                f64::INFINITY
            };
            e + bend
        })
        .collect();
    // The chords of single pieces, and of each two pieces in a row, which
    // hold within them a crossing at the point between the two: each its
    // first piece, how many pieces, its ends in the drawing and its bound.
    // A chord with no bound (one through the axis) shows nothing.
    let mut chords: Vec<Chord> = Vec::with_capacity(2 * n);
    for i in 0..n {
        chords.push((i, 1, drawn[i], drawn[(i + 1) % n], single[i]));
        let (a, m, b) = (drawn[i], drawn[(i + 1) % n], drawn[(i + 2) % n]);
        let middle = side(a, b, m).map_or(f64::INFINITY, f64::abs);
        chords.push((i, 2, a, b, single[i].max(single[(i + 1) % n]) + middle));
    }
    chords.retain(|chord| chord.4.is_finite());
    // The side of the line `x` lies on, where it lies beyond `bound` of it.
    let beyond = |d: Option<f64>, bound: f64| {
        d.map_or(0.0, |d| if d.abs() > bound { d.signum() } else { 0.0 })
    };
    let crosses = |x: usize, y: usize| {
        let ((i, li, a, b, ei), (j, lj, c, d, ej)) = (chords[x], chords[y]);
        // Pieces that touch share a point of the boundary.
        if (j + 2 * n - i - li).is_multiple_of(n) || (i + 2 * n - j - lj).is_multiple_of(n) {
            return false;
        }
        if (j + n - i) % n < li || (i + n - j) % n < lj {
            return false;
        }
        let (sc, sd) = (beyond(side(a, b, c), ei), beyond(side(a, b, d), ei));
        let (sa, sb) = (beyond(side(c, d, a), ej), beyond(side(c, d, b), ej));
        sc * sd < 0.0 && sa * sb < 0.0
    };
    // The chords by their least distance from the axis in the drawing, each
    // read against those whose spans of that distance meet its own.
    let span = |x: usize| {
        let (_, _, a, b, e) = chords[x];
        (a.0.min(b.0) - e, a.0.max(b.0) + e)
    };
    let mut order: Vec<usize> = (0..chords.len()).collect();
    order.sort_by(|&x, &y| span(x).0.total_cmp(&span(y).0));
    let mut read = 0_usize;
    for (k, &x) in order.iter().enumerate() {
        let top = span(x).1;
        for &y in &order[k + 1..] {
            if span(y).0 > top {
                break;
            }
            read += 1;
            if read > MOST_CHORD_PAIRS {
                return Ok(false);
            }
            if crosses(x, y) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// The most pairs of chords [`boundary_sweep_meets_itself`] reads.
const MOST_CHORD_PAIRS: usize = 2_000_000;

/// A chord of pieces of a profile's boundary in its drawing: its first
/// piece, how many pieces, its ends and how far the pieces' drawing strays
/// from it.
type Chord = (usize, usize, (f64, f64), (f64, f64), f64);

/// How far `x` lies from the segment from `p` to `q`.
fn off_segment(x: Point3, p: Point3, q: Point3) -> f64 {
    let d = q - p;
    let d2 = d.dot(d);
    let s = if d2 > 0.0 {
        ((x - p).dot(d) / d2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (x - (p + d * s)).length()
}

/// The least that `f`, an affine function of the point, takes on the conic
/// `at(t) = c + p cos t + q sin t` between `t0` and `t1 >= t0`.
///
/// On the conic `f` reads `f(c) + alpha cos t + beta sin t`, least at the
/// angle opposite `atan2(beta, alpha)`. It counts where the span holds that
/// angle, a whole turn on or back.
fn conic_least(
    at: impl Fn(f64) -> Point3,
    f: &impl Fn(Point3) -> f64,
    (t0, t1): (f64, f64),
) -> f64 {
    let (start, quarter, half) = (at(0.0), at(FRAC_PI_2), at(PI));
    let centre = Point3::new(
        0.5 * (start.x() + half.x()),
        0.5 * (start.y() + half.y()),
        0.5 * (start.z() + half.z()),
    );
    let at_centre = f(centre);
    let (alpha, beta) = (f(start) - at_centre, f(quarter) - at_centre);
    let ends = f(at(t0)).min(f(at(t1)));
    let turn = 2.0 * PI;
    let least = beta.atan2(alpha) + PI;
    let first = least + ((t0 - least) / turn).ceil() * turn;
    if first <= t1 {
        ends.min(at_centre - alpha.hypot(beta))
    } else {
        ends
    }
}

/// Whether `f`, an affine function of the point, falls below `floor`
/// somewhere on `curve`.
///
/// Each Bezier piece of the spline is read on its own. A piece whose
/// weights are all positive lies in the hull of its control points, where
/// `f` is least at a control point; one whose weights are all negative is
/// the same curve with every weight turned positive. A piece whose control
/// points all read `floor` or more stays there, and a piece read below
/// `floor` at a point of the curve is past it. A piece between is halved,
/// which keeps its weights positive. Each span has its own cap on halvings,
/// so spans that only come near `floor` do not use up the halvings of a span
/// that dips past it.
///
/// # Errors
///
/// A piece with a zero weight, or weights of both signs, has no such hull,
/// and samples of it prove nothing: the revolve is refused. So is a span
/// whose cap on halvings runs out while a piece of it is still between: a
/// hull not settled is not clear of `floor`.
fn spline_dips_below(
    curve: &NurbsCurve,
    f: &impl Fn(Point3) -> f64,
    floor: f64,
) -> Result<bool, crate::OperationsError> {
    const MAX_HALVINGS: usize = 4096;
    let unbounded = || crate::OperationsError::InvalidInput {
        reason: "the revolve profile has a rational span with a zero weight or weights of \
                 both signs, which the test against the axis cannot bound"
            .into(),
    };
    let unsettled = || crate::OperationsError::InvalidInput {
        reason: "the revolve profile has a span whose hull still reaches across the axis after \
                 the test against the axis has halved it as far as it may"
            .into(),
    };
    let segments =
        brepkit_math::nurbs::decompose::curve_to_bezier_segments(curve).map_err(|e| match e {
            brepkit_math::MathError::PoleAtInfinity { .. } => unbounded(),
            other => other.into(),
        })?;
    let mut pieces = Vec::with_capacity(segments.len());
    for segment in segments {
        let weights = segment.weights();
        if weights.iter().all(|&w| w > 0.0) {
            pieces.push(segment);
        } else if weights.iter().all(|&w| w < 0.0) {
            pieces.push(NurbsCurve::new(
                segment.degree(),
                segment.knots().to_vec(),
                segment.control_points().to_vec(),
                weights.iter().map(|w| -w).collect(),
            )?);
        } else {
            return Err(unbounded());
        }
    }
    for span in pieces {
        let mut open = vec![span];
        let mut halvings = 0;
        while let Some(piece) = open.pop() {
            if piece.control_points().iter().all(|&p| f(p) >= floor) {
                continue;
            }
            let (d0, d1) = piece.domain();
            let middle = 0.5 * (d0 + d1);
            if [d0, middle, d1]
                .iter()
                .any(|&t| f(piece.evaluate(t)) < floor)
            {
                return Ok(true);
            }
            if halvings >= MAX_HALVINGS {
                return Err(unsettled());
            }
            halvings += 1;
            let (left, right) = brepkit_math::nurbs::knot_ops::curve_split(&piece, middle)?;
            open.push(left);
            open.push(right);
        }
    }
    Ok(false)
}

/// How near 1 a cap's normal may read along the axis before its plane could
/// pass for the flat bands beside it, past the 1e-4 `unify_faces` allows.
const CAP_ACROSS_AXIS: f64 = 1e-3;

/// Whether a curved profile edge comes to the axis along its own span, its
/// samples read with the chord between them to spare. A straight edge whose
/// ends clear the axis, on one side of it, cannot.
fn curved_edge_reaches_axis(
    topo: &Topology,
    edge_id: brepkit_topology::edge::EdgeId,
    axis_origin: Point3,
    axis: Vec3,
) -> Result<bool, crate::OperationsError> {
    const SAMPLES: u32 = 256;
    let edge = topo.edge(edge_id)?;
    let curve = edge.curve();
    if matches!(curve, EdgeCurve::Line) {
        return Ok(false);
    }
    let (a, b) = (
        topo.vertex(edge.start())?.point(),
        topo.vertex(edge.end())?.point(),
    );
    let (t0, t1) = curve.domain_with_endpoints(a, b);
    let at = |k: u32| {
        curve.evaluate_with_endpoints(t0 + (t1 - t0) * f64::from(k) / f64::from(SAMPLES), a, b)
    };
    Ok((0..SAMPLES).any(|k| {
        let (p, q) = (at(k), at(k + 1));
        radial_axial(p, axis_origin, axis).0 <= (q - p).length() + Tolerance::new().linear
    }))
}

/// Whether a part turn sweeps `edge` as one wall: an ellipse or spline edge,
/// no circle arc or line, shown to meet the axis nowhere but at an end (see
/// [`edge_clears_axis`]). `ends` are its first and last points as the
/// profile runs, in the plane square to `plane_normal`.
fn sweeps_whole_wall(
    topo: &Topology,
    edge: brepkit_topology::edge::EdgeId,
    ends: (Point3, Point3),
    plane_normal: Vec3,
    axis_origin: Point3,
    axis: Vec3,
) -> Result<bool, crate::OperationsError> {
    let curve = topo.edge(edge)?.curve();
    Ok(!matches!(curve, EdgeCurve::Line)
        && profile_arc_center_radius(curve, ends.0, ends.1, axis_origin, axis).is_none()
        && edge_clears_axis(topo, edge, plane_normal, axis_origin, axis)?)
}

/// Whether a curved profile edge keeps clear of the axis everywhere but at
/// an end that lies on it, as the hull of each Bezier piece of its curve
/// shows (see [`hull_clears_axis`]): samples miss a narrow span that comes
/// to the axis between them. A point lies at least as far from the axis as
/// from the plane through the axis square to `plane_normal × axis`, which
/// is affine in the point, and as far for a profile in a plane that holds
/// the axis. `false` where the hull cannot show it: a plane square to the
/// axis, a curve with weights of both signs, or one whose hull does not
/// settle.
fn edge_clears_axis(
    topo: &Topology,
    edge_id: brepkit_topology::edge::EdgeId,
    plane_normal: Vec3,
    axis_origin: Point3,
    axis: Vec3,
) -> Result<bool, crate::OperationsError> {
    let edge = topo.edge(edge_id)?;
    let ends = (
        topo.vertex(edge.start())?.point(),
        topo.vertex(edge.end())?.point(),
    );
    let Ok(Some(curve)) = edge_span_nurbs(edge.curve(), true, ends) else {
        return Ok(false);
    };
    let Ok(across) = plane_normal.cross(axis).normalize() else {
        return Ok(false);
    };
    let lin = Tolerance::new().linear;
    let off = |p: Point3| (p - axis_origin).dot(across);
    // The curve's side of the plane, read at its control point farthest
    // from it: an end may lie on the axis.
    let far = curve
        .control_points()
        .iter()
        .map(|&p| off(p))
        .fold(0.0_f64, |m, x| if x.abs() > m.abs() { x } else { m });
    let side = if far < 0.0 { -1.0 } else { 1.0 };
    let on_axis = |p: Point3| radial_axial(p, axis_origin, axis).0 <= lin;
    let clear = hull_clears_axis(
        &curve,
        &|p| side * off(p),
        lin,
        (on_axis(ends.0), on_axis(ends.1)),
    );
    Ok(matches!(clear, Ok(true)))
}

/// Whether `depth`, an affine function of the point, reads `floor` or more
/// along `curve` but near an end that `on_axis` marks (its start, its end),
/// as the hull of each Bezier piece shows.
///
/// A piece whose control points all read `floor` or more stays there. A
/// piece from a marked end `p0` leaves it: when each of its other control
/// points `p` reads at least `LEAVE * |p - p0|`, each point `c` of the
/// piece, a mean of its control points with weights of one sign, reads at
/// least `LEAVE * |c - p0| - floor`, so below `floor` only within
/// `2 floor / LEAVE` of `p0`. A piece read below `floor` at a point farther
/// than that from each marked end comes to the axis. Any other piece is
/// halved, each span with its own cap on halvings, as in
/// [`spline_dips_below`].
///
/// # Errors
///
/// A piece with a zero weight or weights of both signs, which has no such
/// hull, or a span whose cap on halvings runs out.
fn hull_clears_axis(
    curve: &NurbsCurve,
    depth: &impl Fn(Point3) -> f64,
    floor: f64,
    on_axis: (bool, bool),
) -> Result<bool, crate::OperationsError> {
    /// How steeply the curve must leave an end on the axis: about six
    /// degrees from the axis or more.
    const LEAVE: f64 = 0.1;
    const MAX_HALVINGS: usize = 4096;
    /// Which end of a piece, if either, is a marked end of the curve.
    #[derive(Clone, Copy)]
    enum Pole {
        Start,
        End,
    }
    let unsure = || crate::OperationsError::InvalidInput {
        reason: "the hull of the revolve profile's span cannot show it clear of the axis".into(),
    };
    let segments = brepkit_math::nurbs::decompose::curve_to_bezier_segments(curve)?;
    let poles: Vec<Point3> = [
        (on_axis.0, curve.control_points().first()),
        (on_axis.1, curve.control_points().last()),
    ]
    .iter()
    .filter_map(|&(marked, p)| p.copied().filter(|_| marked))
    .collect();
    let near = 2.0 * floor / LEAVE;
    let count = segments.len();
    for (k, segment) in segments.into_iter().enumerate() {
        let weights = segment.weights();
        let piece = if weights.iter().all(|&w| w > 0.0) {
            segment
        } else if weights.iter().all(|&w| w < 0.0) {
            NurbsCurve::new(
                segment.degree(),
                segment.knots().to_vec(),
                segment.control_points().to_vec(),
                weights.iter().map(|w| -w).collect(),
            )?
        } else {
            return Err(unsure());
        };
        let (first, last) = (k == 0 && on_axis.0, k + 1 == count && on_axis.1);
        let mut open: Vec<(NurbsCurve, Option<Pole>)> = Vec::new();
        if first && last {
            let (d0, d1) = piece.domain();
            let (left, right) =
                brepkit_math::nurbs::knot_ops::curve_split(&piece, f64::midpoint(d0, d1))?;
            open.push((left, Some(Pole::Start)));
            open.push((right, Some(Pole::End)));
        } else if first {
            open.push((piece, Some(Pole::Start)));
        } else if last {
            open.push((piece, Some(Pole::End)));
        } else {
            open.push((piece, None));
        }
        let mut halvings = 0;
        while let Some((piece, pole)) = open.pop() {
            let points = piece.control_points();
            let settled = match pole {
                None => points.iter().all(|&p| depth(p) >= floor),
                Some(at) => {
                    let (p0, rest) = match at {
                        Pole::Start => (points[0], &points[1..]),
                        Pole::End => (points[points.len() - 1], &points[..points.len() - 1]),
                    };
                    rest.iter().all(|&p| depth(p) >= LEAVE * (p - p0).length())
                }
            };
            if settled {
                continue;
            }
            let (d0, d1) = piece.domain();
            let middle = f64::midpoint(d0, d1);
            if [d0, middle, d1].iter().any(|&t| {
                let c = piece.evaluate(t);
                depth(c) < floor && poles.iter().all(|&p0| (c - p0).length() > near)
            }) {
                return Ok(false);
            }
            if halvings >= MAX_HALVINGS {
                return Err(unsure());
            }
            halvings += 1;
            let (left, right) = brepkit_math::nurbs::knot_ops::curve_split(&piece, middle)?;
            let (to_left, to_right) = match pole {
                None => (None, None),
                Some(Pole::Start) => (Some(Pole::Start), None),
                Some(Pole::End) => (None, Some(Pole::End)),
            };
            open.push((left, to_left));
            open.push((right, to_right));
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use std::f64::consts::PI;

    use brepkit_math::tolerance::Tolerance;
    use brepkit_topology::Topology;
    use brepkit_topology::face::FaceSurface;
    use brepkit_topology::test_utils::make_unit_square_face;

    use crate::test_helpers::{assert_euler_genus0, euler_characteristic};

    use super::*;

    /// A drum about z between two caps, its wall an arc of radius `radius`
    /// about (`center`, 0) that ends at `half` radians either way, the arc's
    /// edge stored up or (`down`) from its top end; and the drum's volume.
    fn drum(
        topo: &mut Topology,
        (center, radius, half): (f64, f64, f64),
        down: bool,
    ) -> (FaceId, f64) {
        let (r, z) = (center + radius * half.cos(), radius * half.sin());
        let v = [(0.0, -z), (r, -z), (r, z), (0.0, z)]
            .map(|(x, z)| topo.add_vertex(Vertex::new(Point3::new(x, 0.0, z), 1e-7)));
        let up = Vec3::new(0.0, if down { 1.0 } else { -1.0 }, 0.0);
        let circle = brepkit_math::curves::Circle3D::new(Point3::new(center, 0.0, 0.0), up, radius);
        let arc = EdgeCurve::Circle(circle.unwrap());
        let (from, to) = if down { (v[2], v[1]) } else { (v[1], v[2]) };
        let edges = [
            (topo.add_edge(Edge::new(v[0], v[1], EdgeCurve::Line)), true),
            (topo.add_edge(Edge::new(from, to, arc)), !down),
            (topo.add_edge(Edge::new(v[2], v[3], EdgeCurve::Line)), true),
            (topo.add_edge(Edge::new(v[3], v[0], EdgeCurve::Line)), true),
        ];
        let edges = edges.map(|(e, forward)| OrientedEdge::new(e, forward));
        let wire = topo.add_wire(Wire::new(edges.to_vec(), true).unwrap());
        let face = brepkit_topology::builder::make_planar_face_from_wire(topo, wire).unwrap();
        // Discs of radius c + sqrt(r^2 - z^2), summed over the height.
        let under = radius * radius * (half + half.sin() * half.cos());
        let squares = center * center + radius * radius - z * z / 3.0;
        (face, PI * (2.0 * z * squares + 2.0 * center * under))
    }

    /// An arc on a spindle torus's outer half sweeps one torus band, whichever
    /// end its edge starts at. A barrel's arc, its centre past the axis, is as
    /// far off the axis but on the tube's far sheet: it sweeps rational bands.
    #[test]
    fn only_an_arc_on_its_centres_side_of_the_axis_sweeps_a_spindle_band() {
        let (o, z) = (Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0));
        for (arc, bands) in [((1.0, 3.0, 0.8), 1), ((-1.0, 6.0, PI / 6.0), 0)] {
            for down in [false, true] {
                let mut topo = Topology::new();
                let (face, exact) = drum(&mut topo, arc, down);
                let solid = revolve_with_spindle_bands(&mut topo, face, o, z).unwrap();
                let faces = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap();
                let torus = |f: &&FaceId| {
                    matches!(topo.face(**f).unwrap().surface(), FaceSurface::Torus(_))
                };
                assert_eq!(faces.iter().filter(torus).count(), bands, "{arc:?} {down}");
                let volume = crate::measure::solid_volume(&topo, solid, 1e-3).unwrap();
                assert!(
                    (volume - exact).abs() < 1e-8 * exact,
                    "{arc:?} {down}: {volume} for {exact}"
                );
            }
        }
    }

    /// A clamped spline whose first and last spans are 1e-13 wide: those
    /// spans hold two of its legs, and clamping keeps each knot and point.
    #[test]
    fn clamping_keeps_spans_next_to_the_ends() {
        let knots = vec![0.0, 0.0, 1e-13, 1.0 - 1e-13, 1.0, 1.0];
        let points =
            [(5.0, 0.0), (10.0, 1.0), (10.0, 2.0), (5.0, 3.0)].map(|(r, z)| Point3::new(r, 0.0, z));
        let curve = NurbsCurve::new(1, knots.clone(), points.to_vec(), vec![1.0; 4]).unwrap();
        let got = clamped(&curve).unwrap();
        assert_eq!(got.knots(), knots);
        assert_eq!(got.control_points().len(), 4);
    }

    /// Count mesh edges used by exactly one triangle (open boundary edges); 0 ⇒
    /// watertight.
    fn mesh_boundary_edges(mesh: &crate::tessellate::TriangleMesh) -> usize {
        use std::collections::HashMap;
        let mut ec: HashMap<(u32, u32), i32> = HashMap::new();
        for t in mesh.indices.chunks(3) {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                let key = if a < b { (a, b) } else { (b, a) };
                *ec.entry(key).or_insert(0) += 1;
            }
        }
        ec.values().filter(|&&c| c == 1).count()
    }

    #[test]
    fn revolve_square_full_circle() {
        let mut topo = Topology::new();
        let face = make_unit_square_face(&mut topo);

        // Unit square at (0,0,0)→(1,1,0), revolved 360° around the Y axis.
        let solid = revolve(
            &mut topo,
            face,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            2.0 * PI,
        )
        .unwrap();

        let solid_data = topo.solid(solid).unwrap();
        let shell = topo.shell(solid_data.outer_shell()).unwrap();

        // The unit square revolved about its x=0 edge is a unit cylinder. The
        // periodic merge yields 3 faces (1 `Cylinder` wall + 2 `Plane` disc caps)
        // like `make_cylinder`; the on-axis edge contributes no face.
        assert_eq!(
            shell.faces().len(),
            3,
            "merges to 3 faces like make_cylinder"
        );
        let cyl_count = shell
            .faces()
            .iter()
            .filter(|&&fid| matches!(topo.face(fid).unwrap().surface(), FaceSurface::Cylinder(_)))
            .count();
        assert_eq!(cyl_count, 1, "one periodic cylinder wall");
        let plane_count = shell
            .faces()
            .iter()
            .filter(|&&fid| matches!(topo.face(fid).unwrap().surface(), FaceSurface::Plane { .. }))
            .count();
        assert_eq!(plane_count, 2, "two planar disc caps");

        // The periodic cylinder seam must tessellate watertight (gh #696).
        for defl in [0.1_f64, 0.05, 0.02] {
            let mesh = crate::tessellate::tessellate_solid(&topo, solid, defl).unwrap();
            assert_eq!(
                mesh_boundary_edges(&mesh),
                0,
                "watertight at deflection {defl}"
            );
        }

        // Exact unit-cylinder volume V = π (analytic walls + analytic disc caps).
        let vol = crate::measure::solid_volume(&topo, solid, 0.01).unwrap();
        assert!(
            (vol - PI).abs() / PI < 1e-9,
            "expected exact unit cylinder volume π, got {vol}"
        );

        // A solid cylinder (the profile touches the axis) is genus-0 (χ=2). The
        // segmented path's degenerate on-axis bands previously faked a genus-1
        // χ=0; the periodic merge drops them, giving the correct genus-0.
        let chi = euler_characteristic(&topo, solid);
        assert_eq!(chi, 2, "solid cylinder is genus-0 (χ=2), got {chi}");
    }

    #[test]
    fn revolve_circle_full_turn_is_exact_torus() {
        // gh #968: revolving a circle (r=2, center x=10) a full turn around the
        // Y axis is a torus (R=10, r=2). It must be one analytic Torus face with
        // the exact analytic volume 2π²Rr², not a faceted ~2%-low approximation.
        use brepkit_topology::builder::make_circle_edge;

        let mut topo = Topology::new();
        let circle = make_circle_edge(
            &mut topo,
            Point3::new(10.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            2.0,
            1e-7,
        )
        .unwrap();
        let wid = topo.add_wire(Wire::new(vec![OrientedEdge::new(circle, true)], true).unwrap());
        let profile = topo.add_face(Face::new(
            wid,
            vec![],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ));

        let solid = revolve(
            &mut topo,
            profile,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            2.0 * PI,
        )
        .unwrap();

        let shell = topo
            .shell(topo.solid(solid).unwrap().outer_shell())
            .unwrap();
        assert_eq!(
            shell.faces().len(),
            1,
            "torus is a single doubly-periodic face"
        );
        assert!(matches!(
            topo.face(shell.faces()[0]).unwrap().surface(),
            FaceSurface::Torus(_)
        ));

        let vol = crate::measure::solid_volume(&topo, solid, 0.01).unwrap();
        let expected = 2.0 * PI * PI * 10.0 * 4.0;
        assert!(
            (vol - expected).abs() / expected < 1e-6,
            "expected exact torus volume {expected}, got {vol}"
        );
        assert!(
            crate::validate::validate_solid(&topo, solid)
                .unwrap()
                .is_valid()
        );
    }

    #[test]
    fn revolve_washer_walls_are_exact_cylinders() {
        // gh #968: a rectangular cross-section revolved a full turn (a washer)
        // has axis-parallel inner/outer walls that become exact analytic
        // cylinders (the inner wall reversed, facing the hole) and perpendicular
        // top/bottom edges that become annular `Plane` discs. With the analytic
        // disc-area volume the whole washer is exact (no disc-cap chording).
        use brepkit_topology::builder::make_polygon_wire;

        let mut topo = Topology::new();
        let wire = make_polygon_wire(
            &mut topo,
            &[
                Point3::new(5.0, 0.0, 0.0),
                Point3::new(7.0, 0.0, 0.0),
                Point3::new(7.0, 0.0, 5.0),
                Point3::new(5.0, 0.0, 5.0),
            ],
            1e-7,
        )
        .unwrap();
        let face = topo.add_face(Face::new(
            wire,
            vec![],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 1.0, 0.0),
                d: 0.0,
            },
        ));
        let solid = revolve(
            &mut topo,
            face,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            2.0 * PI,
        )
        .unwrap();

        let shell = topo
            .shell(topo.solid(solid).unwrap().outer_shell())
            .unwrap();
        assert_eq!(
            shell.faces().len(),
            4,
            "washer merges to 2 periodic cylinder walls + 2 annulus caps"
        );
        let cyl_count = shell
            .faces()
            .iter()
            .filter(|&&fid| matches!(topo.face(fid).unwrap().surface(), FaceSurface::Cylinder(_)))
            .count();
        assert_eq!(cyl_count, 2, "inner+outer walls are periodic cylinders");
        let plane_count = shell
            .faces()
            .iter()
            .filter(|&&fid| matches!(topo.face(fid).unwrap().surface(), FaceSurface::Plane { .. }))
            .count();
        assert_eq!(plane_count, 2, "top+bottom annulus caps are planar");
        // Each annulus cap keeps its smaller rim as a hole wire.
        let holed_caps = shell
            .faces()
            .iter()
            .filter(|&&fid| {
                let f = topo.face(fid).unwrap();
                matches!(f.surface(), FaceSurface::Plane { .. }) && f.inner_wires().len() == 1
            })
            .count();
        assert_eq!(holed_caps, 2, "both annulus caps carry an inner rim hole");

        // The merged shell must tessellate watertight.
        for defl in [0.1_f64, 0.02] {
            let mesh = crate::tessellate::tessellate_solid(&topo, solid, defl).unwrap();
            assert_eq!(
                mesh_boundary_edges(&mesh),
                0,
                "washer mesh must be watertight at deflection {defl}"
            );
        }

        // Cylinder walls + analytic annular-sector disc caps ⇒ EXACT volume,
        // independent of deflection (the annular sectors must SUBTRACT their inner
        // arc segment — a reversed-inner-rim orientation bug would inflate it).
        let expected = PI * (49.0 - 25.0) * 5.0;
        let vol = crate::measure::solid_volume(&topo, solid, 0.01).unwrap();
        let vol_fine = crate::measure::solid_volume(&topo, solid, 0.0001).unwrap();
        assert!(
            (vol - expected).abs() / expected < 1e-6,
            "washer volume {expected}, got {vol}"
        );
        assert!(
            (vol - vol_fine).abs() < 1e-9,
            "washer volume must be analytic (deflection-independent): {vol} vs {vol_fine}"
        );
        assert!(
            crate::validate::validate_solid(&topo, solid)
                .unwrap()
                .is_valid()
        );
    }

    #[test]
    fn revolve_frustum_walls_are_exact_cones() {
        // A full revolution of a fully-analytic frustum profile builds ONE
        // periodic cone wall + two planar disc caps — exactly matching
        // `make_cone` — instead of the segmented NURBS bands. Volume is exact.
        use brepkit_topology::builder::make_polygon_wire;
        use brepkit_topology::explorer::solid_faces;

        let mut topo = Topology::new();
        let (r_bot, r_top, h) = (6.0_f64, 2.0_f64, 12.0_f64);
        let wire = make_polygon_wire(
            &mut topo,
            &[
                Point3::new(r_bot, 0.0, 0.0),
                Point3::new(r_top, 0.0, h),
                Point3::new(0.0, 0.0, h),
                Point3::new(0.0, 0.0, 0.0),
            ],
            1e-7,
        )
        .unwrap();
        let face = topo.add_face(Face::new(
            wire,
            vec![],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 1.0, 0.0),
                d: 0.0,
            },
        ));
        let solid = revolve(
            &mut topo,
            face,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            2.0 * PI,
        )
        .unwrap();

        // Periodic merge → 3 faces (1 Cone + 2 Plane), matching make_cone(6,2,12).
        let faces = solid_faces(&topo, solid).unwrap();
        let count = |pred: fn(&FaceSurface) -> bool| {
            faces
                .iter()
                .filter(|&&fid| pred(topo.face(fid).unwrap().surface()))
                .count()
        };
        assert_eq!(faces.len(), 3, "frustum merges to 3 faces like make_cone");
        assert_eq!(
            count(|s| matches!(s, FaceSurface::Cone(_))),
            1,
            "one cone wall"
        );
        assert_eq!(
            count(|s| matches!(s, FaceSurface::Plane { .. })),
            2,
            "two planar disc caps"
        );
        assert_eq!(
            count(|s| matches!(s, FaceSurface::Nurbs(_))),
            0,
            "no NURBS bands"
        );

        // The periodic cone face's seam must tessellate watertight (gh #696).
        for defl in [0.1_f64, 0.05, 0.02] {
            let mesh = crate::tessellate::tessellate_solid(&topo, solid, defl).unwrap();
            assert_eq!(
                mesh_boundary_edges(&mesh),
                0,
                "frustum mesh must be watertight at deflection {defl}"
            );
        }

        // One periodic cone wall + analytic planar disc caps ⇒ exact volume.
        let vol = crate::measure::solid_volume(&topo, solid, 0.01).unwrap();
        let expected = PI * h / 3.0 * r_bot.madd(r_bot, r_bot.madd(r_top, r_top * r_top));
        assert!(
            (vol - expected).abs() / expected < 1e-9,
            "frustum volume {expected}, got {vol}"
        );
    }

    #[test]
    fn revolve_arc_profile_edge_is_torus_band() {
        // A circular-ARC profile edge revolved a full turn sweeps an exact torus
        // band. A half-disc profile (semicircle arc bulging away from the axis,
        // closed by its diameter on an axis-parallel line) makes the arc bands
        // `Torus`; Pappus gives the exact revolved volume.
        use brepkit_math::curves::Circle3D;
        use std::f64::consts::PI;

        let mut topo = Topology::new();
        // Semicircle centre at radius D on the axis-parallel line x = D, radius ρ,
        // in the XZ plane (axis = Z). Arc from (D,0,−ρ) up through (D+ρ,0,0) to
        // (D,0,ρ); diameter line closes it along x = D.
        let (d, rho) = (10.0_f64, 3.0_f64);
        let circ = Circle3D::new(Point3::new(d, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), rho).unwrap();
        // Circle3D in XZ plane (normal +Y): param 0 → +x, so endpoints at the
        // bottom/top of the bulge are at angles −π/2 and +π/2.
        let p_bot = circ.evaluate(-std::f64::consts::FRAC_PI_2); // (D,0,−ρ)
        let p_top = circ.evaluate(std::f64::consts::FRAC_PI_2); // (D,0,+ρ)
        let v_bot = topo.add_vertex(Vertex::new(p_bot, 1e-7));
        let v_top = topo.add_vertex(Vertex::new(p_top, 1e-7));
        // Arc edge (bulging, the +x half) and the closing diameter line.
        let e_arc = topo.add_edge(Edge::new(v_bot, v_top, EdgeCurve::Circle(circ)));
        let e_dia = topo.add_edge(Edge::new(v_top, v_bot, EdgeCurve::Line));
        let wire = Wire::new(
            vec![
                OrientedEdge::new(e_arc, true),
                OrientedEdge::new(e_dia, true),
            ],
            true,
        )
        .unwrap();
        let wid = topo.add_wire(wire);
        let face = topo.add_face(Face::new(
            wid,
            vec![],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 1.0, 0.0),
                d: 0.0,
            },
        ));
        let solid = revolve(
            &mut topo,
            face,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            2.0 * PI,
        )
        .unwrap();

        let shell = topo
            .shell(topo.solid(solid).unwrap().outer_shell())
            .unwrap();
        assert_eq!(
            shell.faces().len(),
            2,
            "half-disc merges to 1 periodic torus band + 1 annulus cap"
        );
        let torus_count = shell
            .faces()
            .iter()
            .filter(|&&fid| matches!(topo.face(fid).unwrap().surface(), FaceSurface::Torus(_)))
            .count();
        assert_eq!(torus_count, 1, "the arc edge is ONE periodic torus band");
        assert_eq!(
            shell
                .faces()
                .iter()
                .filter(|&&fid| matches!(topo.face(fid).unwrap().surface(), FaceSurface::Cone(_)))
                .count(),
            0,
            "an arc edge must not be chorded into cone bands"
        );

        // The torus band's seam is the profile arc itself; the whole shell must
        // tessellate watertight.
        for defl in [0.1_f64, 0.02] {
            let mesh = crate::tessellate::tessellate_solid(&topo, solid, defl).unwrap();
            assert_eq!(
                mesh_boundary_edges(&mesh),
                0,
                "half-disc mesh must be watertight at deflection {defl}"
            );
        }

        // The revolved solid is the +z half of the torus tube, with the exact
        // closed-form volume `π²·R·ρ²` (R = D, the arc centroid's radial
        // distance). Because the solid is fully analytic (torus walls + planar
        // disc caps, no NURBS), the volume is integrated analytically — exact and
        // deflection-independent, not the inscribed-mesh approximation.
        let vol = crate::measure::solid_volume(&topo, solid, 0.01).unwrap();
        let expected = PI * PI * d * rho * rho;
        assert!(
            (vol - expected).abs() / expected < 1e-9,
            "half-torus tube volume {expected}, got {vol}"
        );
    }

    #[test]
    fn revolve_axis_straddling_profile_defers_analytic_path() {
        // A rectangle profile crossing the revolution axis (x ∈ [−1, 3]): its
        // sweep self-overlaps, so the analytic path's one-sided chart invariant
        // (x = radial distance ≥ 0) does not hold — the cap edges' endpoints
        // land on opposite chart sides and outer/inner rim selection would be
        // meaningless. The analytic path must DEFER, not build wrong topology.
        let mut topo = Topology::new();
        let corners = [
            Point3::new(-1.0, 0.0, 0.0),
            Point3::new(3.0, 0.0, 0.0),
            Point3::new(3.0, 0.0, 2.0),
            Point3::new(-1.0, 0.0, 2.0),
        ];
        let vids: Vec<_> = corners
            .iter()
            .map(|&p| topo.add_vertex(Vertex::new(p, 1e-7)))
            .collect();
        let eids: Vec<_> = (0..4)
            .map(|i| topo.add_edge(Edge::new(vids[i], vids[(i + 1) % 4], EdgeCurve::Line)))
            .collect();
        let wire = Wire::new(
            eids.iter().map(|&e| OrientedEdge::new(e, true)).collect(),
            true,
        )
        .unwrap();
        let wid = topo.add_wire(wire);
        let face = topo.add_face(Face::new(
            wid,
            vec![],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 1.0, 0.0),
                d: 0.0,
            },
        ));
        let result = try_analytic_full_revolution(
            &mut topo,
            face,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            true,
            false,
        )
        .unwrap();
        assert!(
            result.is_none(),
            "axis-straddling profile must defer to the segmented path"
        );
    }

    #[test]
    fn revolve_nurbs_circle_arc_profile_torus_band_watertight() {
        // Same half-disc profile as `revolve_arc_profile_edge_is_torus_band`,
        // but the arc edge is a rational-quadratic NURBS circle (how imported
        // profiles usually carry arcs). `profile_arc_center_radius` recognises
        // it, so the torus band's doubled SEAM edge is a `NurbsCurve` — the
        // two-rim band tessellator must accept that seam instead of falling
        // back to the crack-prone CDT/snap path.
        use brepkit_math::curves::Circle3D;
        use std::f64::consts::FRAC_PI_2;

        let mut topo = Topology::new();
        let (d, rho) = (10.0_f64, 3.0_f64);
        let circ = Circle3D::new(Point3::new(d, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), rho).unwrap();
        let nurbs =
            brepkit_geometry::convert::circle_to_nurbs(&circ, -FRAC_PI_2, FRAC_PI_2).unwrap();
        let p_bot = circ.evaluate(-FRAC_PI_2);
        let p_top = circ.evaluate(FRAC_PI_2);
        let v_bot = topo.add_vertex(Vertex::new(p_bot, 1e-7));
        let v_top = topo.add_vertex(Vertex::new(p_top, 1e-7));
        let e_arc = topo.add_edge(Edge::new(v_bot, v_top, EdgeCurve::NurbsCurve(nurbs)));
        let e_dia = topo.add_edge(Edge::new(v_top, v_bot, EdgeCurve::Line));
        let wire = Wire::new(
            vec![
                OrientedEdge::new(e_arc, true),
                OrientedEdge::new(e_dia, true),
            ],
            true,
        )
        .unwrap();
        let wid = topo.add_wire(wire);
        let face = topo.add_face(Face::new(
            wid,
            vec![],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 1.0, 0.0),
                d: 0.0,
            },
        ));
        let solid = revolve(
            &mut topo,
            face,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            2.0 * PI,
        )
        .unwrap();

        let shell = topo
            .shell(topo.solid(solid).unwrap().outer_shell())
            .unwrap();
        assert_eq!(
            shell.faces().len(),
            2,
            "NURBS-arc half-disc takes the analytic path"
        );
        assert_eq!(
            shell
                .faces()
                .iter()
                .filter(|&&fid| matches!(topo.face(fid).unwrap().surface(), FaceSurface::Torus(_)))
                .count(),
            1,
            "the recognised NURBS arc is ONE periodic torus band"
        );

        for defl in [0.1_f64, 0.02] {
            let mesh = crate::tessellate::tessellate_solid(&topo, solid, defl).unwrap();
            assert_eq!(
                mesh_boundary_edges(&mesh),
                0,
                "NURBS-arc half-disc mesh must be watertight at deflection {defl}"
            );
        }

        let vol = crate::measure::solid_volume(&topo, solid, 0.01).unwrap();
        let expected = PI * PI * d * rho * rho;
        assert!(
            (vol - expected).abs() / expected < 1e-9,
            "half-torus tube volume {expected}, got {vol}"
        );
    }

    #[test]
    fn revolve_arc_profile_reversed_edge_torus_band() {
        // Same half-disc class as `revolve_arc_profile_edge_is_torus_band`, but
        // the arc edge is stored top→bottom and traversed REVERSED in the wire:
        // the analytic path's arc interior samples come from the curve's
        // natural direction and are flipped to traversal order — sampling with
        // traversal endpoints directly would pick the complementary arc and
        // invert the winding.
        use brepkit_math::curves::Circle3D;
        use std::f64::consts::PI;

        let mut topo = Topology::new();
        let (d, rho) = (10.0_f64, 3.0_f64);
        let circ = Circle3D::new(Point3::new(d, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), rho).unwrap();
        let p_bot = circ.evaluate(-std::f64::consts::FRAC_PI_2); // (13,0,0)
        let p_top = circ.evaluate(std::f64::consts::FRAC_PI_2); // (7,0,0)
        let v_bot = topo.add_vertex(Vertex::new(p_bot, 1e-7));
        let v_top = topo.add_vertex(Vertex::new(p_top, 1e-7));
        // Stored top→bottom (the natural arc bulging through z > 0); the wire
        // walks it bottom→top via a reversed OrientedEdge, then closes with the
        // radial diameter at z = 0. The profile is the UPPER half-disc.
        let e_arc = topo.add_edge(Edge::new(v_top, v_bot, EdgeCurve::Circle(circ)));
        let e_dia = topo.add_edge(Edge::new(v_top, v_bot, EdgeCurve::Line));
        let wire = Wire::new(
            vec![
                OrientedEdge::new(e_arc, false),
                OrientedEdge::new(e_dia, true),
            ],
            true,
        )
        .unwrap();
        let wid = topo.add_wire(wire);
        let face = topo.add_face(Face::new(
            wid,
            vec![],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 1.0, 0.0),
                d: 0.0,
            },
        ));
        let solid = revolve(
            &mut topo,
            face,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            2.0 * PI,
        )
        .unwrap();

        let shell = topo
            .shell(topo.solid(solid).unwrap().outer_shell())
            .unwrap();
        assert_eq!(
            shell.faces().len(),
            2,
            "reversed-arc half-disc merges to 1 torus band + 1 annulus cap"
        );
        for defl in [0.1_f64, 0.02] {
            let mesh = crate::tessellate::tessellate_solid(&topo, solid, defl).unwrap();
            assert_eq!(
                mesh_boundary_edges(&mesh),
                0,
                "reversed-arc mesh must be watertight at deflection {defl}"
            );
        }
        let vol = crate::measure::solid_volume(&topo, solid, 0.01).unwrap();
        let expected = PI * PI * d * rho * rho;
        assert!(
            (vol - expected).abs() / expected < 1e-9,
            "reversed-arc half-torus volume {expected}, got {vol}"
        );
    }

    #[test]
    fn revolve_pointed_cone_apex_band_volume_is_exact() {
        // A pointed cone (apex on the axis) exercises the apex-singularity guard
        // in `analytic_cone_signed_volume`: the apex vertex has no defined angular
        // parameter, so a per-segment band touching it must not corrupt the
        // band's angular range (which would 2× the lateral integral, +50% volume).
        use brepkit_topology::builder::make_polygon_wire;

        let mut topo = Topology::new();
        let (r, h) = (5.0_f64, 12.0_f64);
        // Triangle profile: base (r,0) → apex (0,h) → axis (0,0).
        let wire = make_polygon_wire(
            &mut topo,
            &[
                Point3::new(r, 0.0, 0.0),
                Point3::new(0.0, 0.0, h),
                Point3::new(0.0, 0.0, 0.0),
            ],
            1e-7,
        )
        .unwrap();
        let face = topo.add_face(Face::new(
            wire,
            vec![],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 1.0, 0.0),
                d: 0.0,
            },
        ));
        let solid = revolve(
            &mut topo,
            face,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            2.0 * PI,
        )
        .unwrap();

        // The apex-touching wall merges to ONE periodic cone (with `make_cone`'s
        // degenerate seam wire) + one disc cap — no 4×90° segmentation.
        let shell = topo
            .shell(topo.solid(solid).unwrap().outer_shell())
            .unwrap();
        assert_eq!(
            shell.faces().len(),
            2,
            "pointed cone merges to 1 periodic cone wall + 1 disc cap"
        );
        assert_eq!(
            shell
                .faces()
                .iter()
                .filter(|&&fid| matches!(topo.face(fid).unwrap().surface(), FaceSurface::Cone(_)))
                .count(),
            1,
            "the apex wall is ONE periodic cone"
        );
        for defl in [0.1_f64, 0.02] {
            let mesh = crate::tessellate::tessellate_solid(&topo, solid, defl).unwrap();
            assert_eq!(
                mesh_boundary_edges(&mesh),
                0,
                "pointed cone mesh must be watertight at deflection {defl}"
            );
        }

        let vol = crate::measure::solid_volume(&topo, solid, 0.01).unwrap();
        let expected = PI * r * r * h / 3.0;
        assert!(
            (vol - expected).abs() / expected < 1e-9,
            "pointed cone volume {expected}, got {vol}"
        );
    }

    /// A ring whose plane runs beside the axis without holding it sweeps no
    /// torus: the ring in `y = 8`, centred at `(10, 8, 0)`, revolved about
    /// the z axis through the origin, keeps every point of its rim on the
    /// solid's boundary instead of a torus missing them.
    #[test]
    fn revolve_ring_beside_its_axis_sweeps_no_torus() {
        use brepkit_math::curves::Circle3D;

        let mut topo = Topology::new();
        let mut ring = |radius: f64| {
            let circ = Circle3D::new(
                Point3::new(10.0, 8.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                radius,
            )
            .unwrap();
            let v = topo.add_vertex(Vertex::new(circ.evaluate(0.0), 1e-7));
            let e = topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(circ)));
            topo.add_wire(Wire::new(vec![OrientedEdge::new(e, true)], true).unwrap())
        };
        let (outer, hole) = (ring(5.0), ring(4.0));
        let face = topo.add_face(Face::new(
            outer,
            vec![hole],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 1.0, 0.0),
                d: 8.0,
            },
        ));
        let solid = revolve(
            &mut topo,
            face,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            FRAC_PI_2,
        )
        .unwrap();
        let faces = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap();
        assert!(
            faces
                .iter()
                .all(|&f| !matches!(topo.face(f).unwrap().surface(), FaceSurface::Torus(_))),
            "a ring beside its axis swept a torus"
        );
    }

    /// The ring split along its diameter into two half rings, each two arcs
    /// and two lines whose four vertices lie on that diameter, revolves to two
    /// equal halves of `9π · 20 · π/2`, whichever way round each half's
    /// boundary winds about the face's normal.
    #[test]
    fn revolve_half_rings_sweep_equal_halves() {
        use brepkit_math::curves::Circle3D;

        for side in [1.0, -1.0] {
            let mut topo = Topology::new();
            let at = |y: f64| Point3::new(30.0, y, 0.0);
            let [a, b, c, d] =
                [5.0, -5.0, -4.0, 4.0].map(|y| topo.add_vertex(Vertex::new(at(y), 1e-7)));
            let arc = |radius: f64, normal: f64| {
                EdgeCurve::Circle(
                    Circle3D::new(at(0.0), Vec3::new(normal, 0.0, 0.0), radius).unwrap(),
                )
            };
            let edges = [
                topo.add_edge(Edge::new(a, b, arc(5.0, side))),
                topo.add_edge(Edge::new(b, c, EdgeCurve::Line)),
                topo.add_edge(Edge::new(c, d, arc(4.0, -side))),
                topo.add_edge(Edge::new(d, a, EdgeCurve::Line)),
            ];
            let wire = topo.add_wire(
                Wire::new(edges.map(|e| OrientedEdge::new(e, true)).to_vec(), true).unwrap(),
            );
            let face = topo.add_face(Face::new(
                wire,
                vec![],
                FaceSurface::Plane {
                    normal: Vec3::new(1.0, 0.0, 0.0),
                    d: 30.0,
                },
            ));
            let solid = revolve(
                &mut topo,
                face,
                Point3::new(30.0, 20.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
                FRAC_PI_2,
            )
            .unwrap();
            let volume = crate::measure::solid_volume(&topo, solid, 1e-3).unwrap();
            let exact = 4.5 * PI * 20.0 * FRAC_PI_2;
            assert!(
                (volume - exact).abs() < 1e-3 * exact,
                "half on side {side}: volume {volume}, exact {exact}"
            );
        }
    }

    /// A ring (a disc with a smaller disc taken out) revolved about an axis
    /// in its plane sweeps two tori: the hole's faces into the hole. A
    /// quarter turn closes with two annular caps; a whole turn leaves the
    /// hole's torus a cavity. By Pappus, a ring of radii 5 and 4 twenty from
    /// the axis holds `9π · 20 · angle`.
    #[test]
    fn revolve_ring_sweeps_a_torus_for_its_hole() {
        use brepkit_math::curves::Circle3D;

        for (angle, faces, shells) in [(FRAC_PI_2, 4, 1), (2.0 * PI, 1, 2)] {
            let mut topo = Topology::new();
            let mut ring = |radius: f64| {
                let circ = Circle3D::new(
                    Point3::new(30.0, 0.0, 0.0),
                    Vec3::new(1.0, 0.0, 0.0),
                    radius,
                )
                .unwrap();
                let v = topo.add_vertex(Vertex::new(circ.evaluate(0.0), 1e-7));
                let e = topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(circ)));
                topo.add_wire(Wire::new(vec![OrientedEdge::new(e, true)], true).unwrap())
            };
            let (outer, hole) = (ring(5.0), ring(4.0));
            let face = topo.add_face(Face::new(
                outer,
                vec![hole],
                FaceSurface::Plane {
                    normal: Vec3::new(1.0, 0.0, 0.0),
                    d: 30.0,
                },
            ));
            let solid = revolve(
                &mut topo,
                face,
                Point3::new(30.0, 20.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
                angle,
            )
            .unwrap();

            let data = topo.solid(solid).unwrap();
            assert_eq!(1 + data.inner_shells().len(), shells, "turn {angle}");
            assert_eq!(
                topo.shell(data.outer_shell()).unwrap().faces().len(),
                faces,
                "turn {angle}"
            );
            let all = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap();
            assert!(all.iter().all(|&f| matches!(
                topo.face(f).unwrap().surface(),
                FaceSurface::Torus(_) | FaceSurface::Plane { .. }
            )));
            let report = crate::validate::validate_solid(&topo, solid).unwrap();
            assert!(report.is_valid(), "turn {angle}: {report:?}");
            let volume = crate::measure::solid_volume(&topo, solid, 1e-3).unwrap();
            let exact = 9.0 * PI * 20.0 * angle;
            assert!(
                (volume - exact).abs() < 1e-3 * exact,
                "turn {angle}: volume {volume}, exact {exact}"
            );
            // In the tube's wall, in its hole, and past it, halfway round.
            let half = angle / 2.0;
            let at = |reach: f64| {
                let r = 20.0 + reach;
                Point3::new(30.0 + r * half.sin(), 20.0 - r * half.cos(), 0.0)
            };
            for (p, expect) in [
                (at(4.5), crate::classify::PointClassification::Inside),
                (at(0.0), crate::classify::PointClassification::Outside),
                (at(5.5), crate::classify::PointClassification::Outside),
            ] {
                assert_eq!(
                    crate::classify::classify_point(&topo, solid, p, 0.01, 1e-6).unwrap(),
                    expect,
                    "turn {angle}: {p:?}"
                );
            }
        }
    }

    #[test]
    fn revolve_circle_partial_turn_is_trimmed_torus() {
        // A circle profile clearing the axis, revolved a PARTIAL turn, is one
        // trimmed `Torus` band + two planar disc caps — not segmented patches.
        // Exact sector volume: `V = π·R·ρ²·Δu`.
        use brepkit_math::curves::Circle3D;

        let (big_r, rho, angle) = (6.0_f64, 2.0_f64, 2.0 * PI / 3.0);
        let mut topo = Topology::new();
        let circ =
            Circle3D::new(Point3::new(big_r, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), rho).unwrap();
        let p0 = circ.evaluate(0.0);
        let v0 = topo.add_vertex(Vertex::new(p0, 1e-7));
        let eid = topo.add_edge(Edge::new(v0, v0, EdgeCurve::Circle(circ)));
        let wire = Wire::new(vec![OrientedEdge::new(eid, true)], true).unwrap();
        let wid = topo.add_wire(wire);
        let face = topo.add_face(Face::new(
            wid,
            vec![],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 1.0, 0.0),
                d: 0.0,
            },
        ));
        let solid = revolve(
            &mut topo,
            face,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            angle,
        )
        .unwrap();

        let shell = topo
            .shell(topo.solid(solid).unwrap().outer_shell())
            .unwrap();
        assert_eq!(
            shell.faces().len(),
            3,
            "partial-turn circle revolve is 1 torus band + 2 disc caps"
        );
        assert_eq!(
            shell
                .faces()
                .iter()
                .filter(|&&fid| matches!(topo.face(fid).unwrap().surface(), FaceSurface::Torus(_)))
                .count(),
            1,
            "the swept band is ONE trimmed torus face"
        );
        assert_eq!(
            shell
                .faces()
                .iter()
                .filter(|&&fid| matches!(
                    topo.face(fid).unwrap().surface(),
                    FaceSurface::Plane { .. }
                ))
                .count(),
            2,
            "the sweep ends are planar disc caps"
        );

        let report = crate::validate::validate_solid(&topo, solid).unwrap();
        assert!(report.is_valid(), "partial torus invalid: {report:?}");

        // Material check: ray-cast classification at intent-encoding probes.
        let mid = angle / 2.0;
        for (p, expect) in [
            (
                Point3::new(big_r * mid.cos(), big_r * mid.sin(), 0.0),
                crate::classify::PointClassification::Inside,
            ),
            (
                Point3::new(big_r * mid.cos(), big_r * mid.sin(), 2.5),
                crate::classify::PointClassification::Outside,
            ),
            (
                Point3::new(-big_r, 0.0, 0.0),
                crate::classify::PointClassification::Outside,
            ),
        ] {
            let got = crate::classify::classify_point(&topo, solid, p, 0.05, 1e-6).unwrap();
            assert_eq!(got, expect, "probe {p:?}");
        }

        // The watertight mesh's SIGNED volume (positive ⇒ outward-wound) must
        // approach the closed form from below — a band swept on the wrong
        // side of the tube, or an inside-out shell, lands nowhere near it.
        let expected = PI * big_r * rho * rho * angle;
        for defl in [0.1_f64, 0.02] {
            let mesh = crate::tessellate::tessellate_solid(&topo, solid, defl).unwrap();
            assert_eq!(
                mesh_boundary_edges(&mesh),
                0,
                "partial torus mesh must be watertight at deflection {defl}"
            );
            let mut vol6 = 0.0_f64;
            for t in mesh.indices.chunks(3) {
                let a = mesh.positions[t[0] as usize];
                let b = mesh.positions[t[1] as usize];
                let c = mesh.positions[t[2] as usize];
                let av = Vec3::new(a.x(), a.y(), a.z());
                let bv = Vec3::new(b.x(), b.y(), b.z());
                let cv = Vec3::new(c.x(), c.y(), c.z());
                vol6 += av.dot(bv.cross(cv));
            }
            let mesh_vol = vol6 / 6.0;
            assert!(
                mesh_vol > 0.0 && (expected - mesh_vol) / expected < 0.02 && mesh_vol < expected,
                "inscribed mesh volume {mesh_vol} must approach {expected} from below \
                 at deflection {defl}"
            );
        }

        let vol = crate::measure::solid_volume(&topo, solid, 0.01).unwrap();
        assert!(
            (vol - expected).abs() / expected < 1e-9,
            "torus sector volume {expected}, got {vol}"
        );
    }

    #[test]
    fn revolve_square_half_circle() {
        let mut topo = Topology::new();
        let face = make_unit_square_face(&mut topo);

        let solid = revolve(
            &mut topo,
            face,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            PI,
        )
        .unwrap();

        let solid_data = topo.solid(solid).unwrap();
        let shell = topo.shell(solid_data.outer_shell()).unwrap();

        // 180° = 3 swept profile edges + 2 planar end caps = 5 faces. The
        // unit square revolved about the Y axis has an axis-parallel edge
        // (x=1 wall → one Cylinder face), two perpendicular edges (half discs
        // about the axis, each one Plane face across both quarters), and an
        // on-axis edge (x=0) that sweeps nothing.
        assert_eq!(shell.faces().len(), 5);

        let mut plane_count = 0;
        let mut cyl_count = 0;
        let mut nurbs_count = 0;
        for &fid in shell.faces() {
            match topo.face(fid).unwrap().surface() {
                FaceSurface::Plane { .. } => plane_count += 1,
                FaceSurface::Cylinder(_) => cyl_count += 1,
                FaceSurface::Nurbs(_) => nurbs_count += 1,
                _ => {}
            }
        }
        // 2 half discs + 2 end caps.
        assert_eq!(plane_count, 4, "half discs + end caps are planar");
        assert_eq!(cyl_count, 1, "the axis-parallel wall is one cylinder");
        assert_eq!(nurbs_count, 0, "the on-axis edge sweeps no band");

        // Half revolution of a rectangle → genus-0 solid (χ=2).
        assert_euler_genus0(&topo, solid);
        let report = crate::validate::validate_solid(&topo, solid).unwrap();
        assert!(report.is_valid(), "{:?}", report.issues);
        let volume = crate::measure::solid_volume(&topo, solid, 0.001).unwrap();
        assert!((volume - PI / 2.0).abs() < 1e-9, "{volume}");
    }

    #[test]
    fn revolve_zero_angle_error() {
        let mut topo = Topology::new();
        let face = make_unit_square_face(&mut topo);

        let result = revolve(
            &mut topo,
            face,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            0.0,
        );
        assert!(result.is_err());
    }

    #[test]
    fn revolve_profile_normal_to_axis_error() {
        let mut topo = Topology::new();
        let face = make_unit_square_face(&mut topo);

        // The square lies in z = 0 and the axis is parallel to Z: it only turns
        // within its own plane, an annulus with no volume, not a solid.
        for angle in [PI, 2.0 * PI] {
            let result = revolve(
                &mut topo,
                face,
                Point3::new(-5.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
                angle,
            );
            assert!(
                matches!(result, Err(crate::OperationsError::InvalidInput { .. })),
                "angle {angle}: {result:?}"
            );
        }
    }

    #[test]
    fn revolve_zero_axis_error() {
        let mut topo = Topology::new();
        let face = make_unit_square_face(&mut topo);

        let result = revolve(
            &mut topo,
            face,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
            PI,
        );
        assert!(result.is_err());
    }

    /// Verify that revolving a square and then tessellating produces valid meshes.
    #[test]
    fn revolve_and_tessellate_roundtrip() {
        use crate::tessellate::tessellate;

        let mut topo = Topology::new();
        let face = make_unit_square_face(&mut topo);

        let solid = revolve(
            &mut topo,
            face,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            PI,
        )
        .unwrap();

        let solid_data = topo.solid(solid).unwrap();
        let shell = topo.shell(solid_data.outer_shell()).unwrap();
        let tol = Tolerance::new();

        for &fid in shell.faces() {
            let mesh = tessellate(&topo, fid, 0.25).unwrap();
            assert!(!mesh.positions.is_empty());
            assert!(!mesh.indices.is_empty());
            assert_eq!(mesh.positions.len(), mesh.normals.len());

            for normal in &mesh.normals {
                let len = normal.length();
                assert!(
                    tol.approx_eq(len, 1.0) || tol.approx_eq(len, 0.0),
                    "normal length should be ~1.0, got {len}"
                );
            }
        }
    }

    /// Helper: create a square face with a smaller square hole.
    fn make_face_with_hole(topo: &mut Topology) -> FaceId {
        // Outer: 2×1 rectangle at x=1..3, y=0..1 (offset from Y axis).
        let outer_pts = vec![
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(3.0, 0.0, 0.0),
            Point3::new(3.0, 1.0, 0.0),
            Point3::new(1.0, 1.0, 0.0),
        ];
        let outer_wire =
            brepkit_topology::builder::make_polygon_wire(topo, &outer_pts, 1e-7).unwrap();

        // Inner: small 0.5×0.5 hole (CW winding).
        let inner_pts = vec![
            Point3::new(1.5, 0.25, 0.0),
            Point3::new(1.5, 0.75, 0.0),
            Point3::new(2.5, 0.75, 0.0),
            Point3::new(2.5, 0.25, 0.0),
        ];
        let inner_wire =
            brepkit_topology::builder::make_polygon_wire(topo, &inner_pts, 1e-7).unwrap();

        let normal = Vec3::new(0.0, 0.0, 1.0);
        let d = 0.0;
        let face = Face::new(
            outer_wire,
            vec![inner_wire],
            FaceSurface::Plane { normal, d },
        );
        topo.add_face(face)
    }

    #[test]
    fn revolve_face_with_hole_full_circle() {
        let mut topo = Topology::new();
        let face = make_face_with_hole(&mut topo);

        let solid = revolve(
            &mut topo,
            face,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            2.0 * PI,
        )
        .unwrap();

        let solid_data = topo.solid(solid).unwrap();
        let shell = topo.shell(solid_data.outer_shell()).unwrap();

        // Outer: 4 edges × 4 segments = 16 faces.
        // Inner: 4 edges × 4 segments = 16 faces.
        // No caps for full revolution. Total = 32.
        assert_eq!(
            shell.faces().len(),
            32,
            "full revolve with hole: 16 outer + 16 inner = 32 faces"
        );

        // Full revolution of a face with a hole creates a genus-1 solid
        // (torus-like, outer + inner passage). χ = 0.
        let chi = euler_characteristic(&topo, solid);
        assert_eq!(chi, 0, "genus-1 revolve should have χ=0, got {chi}");
    }

    #[test]
    fn revolve_face_with_hole_partial() {
        let mut topo = Topology::new();
        let face = make_face_with_hole(&mut topo);

        let solid = revolve(
            &mut topo,
            face,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            PI, // half revolution
        )
        .unwrap();

        let solid_data = topo.solid(solid).unwrap();
        let shell = topo.shell(solid_data.outer_shell()).unwrap();

        // One side face per edge, however many quarter turns it spans.
        // Outer: 4 edges, inner: 4 edges, and 2 planar caps (start + end).
        assert_eq!(
            shell.faces().len(),
            10,
            "half revolve with hole: 4 outer + 4 inner + 2 caps = 10 faces"
        );

        // Caps should have inner wires (holes).
        let faces_with_holes = shell
            .faces()
            .iter()
            .filter(|&&fid| !topo.face(fid).unwrap().inner_wires().is_empty())
            .count();
        assert_eq!(
            faces_with_holes, 2,
            "start and end caps should both have inner wire holes"
        );
    }

    #[test]
    fn revolve_face_with_hole_positive_volume() {
        let mut topo = Topology::new();
        let face = make_face_with_hole(&mut topo);

        let solid = revolve(
            &mut topo,
            face,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            2.0 * PI,
        )
        .unwrap();

        // By Pappus' centroid theorem: V = 2π × centroid_distance × area.
        // Outer: 2×1 rect at x=1..3, y=0..1. Centroid_x = 2.0, area = 2.0.
        // Inner: 1×0.5 rect at x=1.5..2.5, y=0.25..0.75. Centroid_x = 2.0, area = 0.5.
        // Net: V = 2π × (2.0×2.0 - 2.0×0.5) = 2π × 3.0 = 6π ≈ 18.85.
        let vol = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();
        let expected = 6.0 * PI;
        let rel_err = (vol - expected).abs() / expected;
        assert!(
            rel_err < 0.05,
            "revolved hollow annular volume should be ~{expected:.2}, got {vol:.2} (rel_err={rel_err:.2e})"
        );
    }

    /// Revolve a unit square 360° around Y-axis → annular solid.
    ///
    /// By Pappus' centroid theorem:
    ///   V = 2π × centroid_distance_from_axis × area
    ///
    /// Unit square at (0,0)-(1,1) on XY plane, revolved around Y-axis.
    /// Centroid distance from Y-axis (x-axis distance) = 0.5.
    /// Area = 1.0.
    /// V = 2π × 0.5 × 1.0 = π ≈ 3.1416.
    #[test]
    fn revolve_square_full_volume() {
        let mut topo = Topology::new();
        let face = make_unit_square_face(&mut topo);

        let solid = revolve(
            &mut topo,
            face,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            2.0 * PI,
        )
        .unwrap();

        let vol = crate::measure::solid_volume(&topo, solid, 0.05).unwrap();
        // V = 2π × 0.5 × 1.0 = π ≈ 3.1416
        let expected = PI;
        let rel_err = (vol - expected).abs() / expected;
        assert!(
            rel_err < 0.05,
            "full revolution of unit square should have volume π ≈ {expected:.4}, \
             got {vol:.4} (rel_err={rel_err:.2e})"
        );
    }

    /// Revolve a unit square 180° → half-annular solid.
    /// V = π × centroid_distance × area = π × 0.5 × 1.0 = π/2 ≈ 1.5708.
    #[test]
    fn revolve_square_half_volume() {
        let mut topo = Topology::new();
        let face = make_unit_square_face(&mut topo);

        let solid = revolve(
            &mut topo,
            face,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            PI,
        )
        .unwrap();

        let vol = crate::measure::solid_volume(&topo, solid, 0.05).unwrap();
        // Half revolution: V = (angle/2π) × 2π × centroid × area
        //                    = π × 0.5 × 1.0 = π/2 ≈ 1.5708
        let expected = PI / 2.0;
        let rel_err = (vol - expected).abs() / expected;
        assert!(
            rel_err < 0.05,
            "half revolution of unit square should have volume π/2 ≈ {expected:.4}, \
             got {vol:.4} (rel_err={rel_err:.2e})"
        );
    }

    /// Revolve a rectangle with offset from axis → larger annulus.
    ///
    /// Rectangle at x=2..4, y=0..3 (offset 2 units from Y-axis).
    /// Centroid_x = 3.0, area = 6.0.
    /// V = 2π × 3.0 × 6.0 = 36π ≈ 113.097.
    #[test]
    fn revolve_offset_rectangle_volume() {
        let mut topo = Topology::new();
        // Build manually: 2×3 rectangle at x=2..4, y=0..3.
        let pts = vec![
            Point3::new(2.0, 0.0, 0.0),
            Point3::new(4.0, 0.0, 0.0),
            Point3::new(4.0, 3.0, 0.0),
            Point3::new(2.0, 3.0, 0.0),
        ];
        let wire = brepkit_topology::builder::make_polygon_wire(&mut topo, &pts, 1e-7).unwrap();
        let face = topo.add_face(brepkit_topology::face::Face::new(
            wire,
            vec![],
            brepkit_topology::face::FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ));

        let solid = revolve(
            &mut topo,
            face,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            2.0 * PI,
        )
        .unwrap();

        let vol = crate::measure::solid_volume(&topo, solid, 0.05).unwrap();
        // V = 2π × centroid_x × area = 2π × 3.0 × 6.0 = 36π ≈ 113.097
        let expected = 36.0 * PI;
        let rel_err = (vol - expected).abs() / expected;
        assert!(
            rel_err < 0.05,
            "revolved offset rectangle volume should be 36π ≈ {expected:.2}, \
             got {vol:.2} (rel_err={rel_err:.2e})"
        );
    }

    /// Revolve a CW-wound profile and verify the result has correct volume.
    #[test]
    fn revolve_cw_profile_produces_correct_solid() {
        use brepkit_math::vec::Vec3;
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::Face;
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};

        let mut topo = Topology::new();
        let tol_val = 1e-7;

        // CW-wound rectangle at x=2..3, y=0..1, z=0 (offset from Y axis).
        // CW order when viewed from +Z: (2,0)→(2,1)→(3,1)→(3,0)
        let v0 = topo.add_vertex(Vertex::new(Point3::new(2.0, 0.0, 0.0), tol_val));
        let v1 = topo.add_vertex(Vertex::new(Point3::new(2.0, 1.0, 0.0), tol_val));
        let v2 = topo.add_vertex(Vertex::new(Point3::new(3.0, 1.0, 0.0), tol_val));
        let v3 = topo.add_vertex(Vertex::new(Point3::new(3.0, 0.0, 0.0), tol_val));

        let e0 = topo.add_edge(Edge::new(v0, v1, EdgeCurve::Line));
        let e1 = topo.add_edge(Edge::new(v1, v2, EdgeCurve::Line));
        let e2 = topo.add_edge(Edge::new(v2, v3, EdgeCurve::Line));
        let e3 = topo.add_edge(Edge::new(v3, v0, EdgeCurve::Line));

        let wire = Wire::new(
            vec![
                OrientedEdge::new(e0, true),
                OrientedEdge::new(e1, true),
                OrientedEdge::new(e2, true),
                OrientedEdge::new(e3, true),
            ],
            true,
        )
        .unwrap();
        let wid = topo.add_wire(wire);

        // CW winding → Newell normal is -Z
        let face = topo.add_face(Face::new(
            wid,
            vec![],
            brepkit_topology::face::FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, -1.0),
                d: 0.0,
            },
        ));

        // Revolve 360° around Y axis
        let solid = revolve(
            &mut topo,
            face,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            2.0 * PI,
        )
        .unwrap();

        let vol = crate::measure::solid_volume(&topo, solid, 0.05).unwrap();
        // Pappus: V = 2π × centroid_x × area = 2π × 2.5 × 1.0 = 5π ≈ 15.708
        let expected = 5.0 * PI;
        let rel_err = (vol - expected).abs() / expected;
        assert!(
            rel_err < 0.05,
            "CW profile revolve volume should be 5π ≈ {expected:.2}, \
             got {vol:.2} (rel_err={rel_err:.2e})"
        );
    }

    /// A 2×3 rectangle at x=2..4, y=0..3 (planar boundary) whose *surface* is a
    /// cylinder — previously rejected by the planar-only gate. The revolve uses
    /// only the boundary, so the result matches the planar-profile case.
    fn cylinder_surface_rect(topo: &mut Topology) -> FaceId {
        let pts = vec![
            Point3::new(2.0, 0.0, 0.0),
            Point3::new(4.0, 0.0, 0.0),
            Point3::new(4.0, 3.0, 0.0),
            Point3::new(2.0, 3.0, 0.0),
        ];
        let wire = brepkit_topology::builder::make_polygon_wire(topo, &pts, 1e-7).unwrap();
        let cyl = brepkit_math::surfaces::CylindricalSurface::new(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            1.0,
        )
        .unwrap();
        topo.add_face(brepkit_topology::face::Face::new(
            wire,
            vec![],
            FaceSurface::Cylinder(cyl),
        ))
    }

    #[test]
    fn revolve_nonplanar_surface_full_turn_volume() {
        let mut topo = Topology::new();
        let face = cylinder_surface_rect(&mut topo);
        assert!(
            !topo.face(face).unwrap().surface().is_planar(),
            "profile surface is non-planar (a cylinder)"
        );
        let solid = revolve(
            &mut topo,
            face,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            2.0 * PI,
        )
        .unwrap();
        // Pappus: V = 2π × centroid_x × area = 2π × 3 × 6 = 36π.
        let vol = crate::measure::solid_volume(&topo, solid, 0.05).unwrap();
        let expected = 36.0 * PI;
        assert!(
            (vol - expected).abs() / expected < 0.05,
            "non-planar-surface revolve volume should be 36π, got {vol}"
        );
    }

    #[test]
    fn revolve_nonplanar_surface_partial_volume() {
        // Partial revolve closes the ends with planar caps; the planar boundary
        // makes that exact.
        let mut topo = Topology::new();
        let face = cylinder_surface_rect(&mut topo);
        let solid = revolve(
            &mut topo,
            face,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            PI,
        )
        .unwrap();
        // Half revolution: V = π × centroid_x × area = π × 3 × 6 = 18π.
        let vol = crate::measure::solid_volume(&topo, solid, 0.05).unwrap();
        let expected = 18.0 * PI;
        assert!(
            (vol - expected).abs() / expected < 0.05,
            "non-planar-surface partial revolve volume should be 18π, got {vol}"
        );
    }

    #[test]
    fn revolve_partial_nonplanar_boundary_is_rejected() {
        // A genuinely non-planar boundary (corners lifted off z=0) can't be
        // closed by a planar cap, so a partial revolve is rejected.
        let mut topo = Topology::new();
        let pts = vec![
            Point3::new(2.0, 0.0, 0.0),
            Point3::new(4.0, 0.0, 0.6),
            Point3::new(4.0, 3.0, 0.0),
            Point3::new(2.0, 3.0, 0.6),
        ];
        let wire = brepkit_topology::builder::make_polygon_wire(&mut topo, &pts, 1e-7).unwrap();
        let cyl = brepkit_math::surfaces::CylindricalSurface::new(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            1.0,
        )
        .unwrap();
        let face = topo.add_face(brepkit_topology::face::Face::new(
            wire,
            vec![],
            FaceSurface::Cylinder(cyl),
        ));
        let result = revolve(
            &mut topo,
            face,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            PI,
        );
        assert!(
            result.is_err(),
            "partial revolve of a non-planar boundary must be rejected"
        );
    }

    #[test]
    fn revolve_full_nonplanar_boundary_is_accepted() {
        // A full revolution has no caps, so a genuinely non-planar boundary is
        // accepted (each boundary point traces a circle); the profile normal is
        // unused, so the boundary-vertex-count guard must not reject it.
        let mut topo = Topology::new();
        let pts = vec![
            Point3::new(2.0, 0.0, 0.0),
            Point3::new(4.0, 0.0, 0.6),
            Point3::new(4.0, 3.0, 0.0),
            Point3::new(2.0, 3.0, 0.6),
        ];
        let wire = brepkit_topology::builder::make_polygon_wire(&mut topo, &pts, 1e-7).unwrap();
        let cyl = brepkit_math::surfaces::CylindricalSurface::new(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            1.0,
        )
        .unwrap();
        let face = topo.add_face(brepkit_topology::face::Face::new(
            wire,
            vec![],
            FaceSurface::Cylinder(cyl),
        ));
        let solid = revolve(
            &mut topo,
            face,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            2.0 * PI,
        )
        .unwrap();
        let vol = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();
        assert!(
            vol > 0.0,
            "full revolve of a non-planar boundary should have positive volume, got {vol}"
        );
    }

    /// The segmented revolve must emit an OUTWARD solid for either profile
    /// winding, like the analytic full-revolution path already does.
    ///
    /// Wound the inward way it used to emit a consistently-wound but globally
    /// inverted shell: every downstream orientation test classified it as a hole,
    /// so GFA found no outer shell and every boolean against it dropped to the
    /// mesh fallback (48 planar faces for a 6-face wedge). No existing test could
    /// see it — `solid_volume` reports a magnitude.
    #[test]
    fn revolve_segmented_is_outward_for_either_winding() {
        // The kumiko corner wedge: radius 1.55..4.75, height 2.7..20.8, in the XZ
        // plane (which contains the Z axis), revolved 45°.
        let (r0, r1, z0, z1) = (1.55, 4.75, 2.7, 20.8);
        let angle = FRAC_PI_2 / 2.0;

        for ccw in [true, false] {
            for normal_y in [-1.0, 1.0] {
                let mut topo = Topology::new();
                let mut pts = vec![
                    Point3::new(r0, 0.0, z0),
                    Point3::new(r1, 0.0, z0),
                    Point3::new(r1, 0.0, z1),
                    Point3::new(r0, 0.0, z1),
                ];
                if !ccw {
                    pts.reverse();
                }
                let wire =
                    brepkit_topology::builder::make_polygon_wire(&mut topo, &pts, 1e-7).unwrap();
                let face = topo.add_face(brepkit_topology::face::Face::new(
                    wire,
                    vec![],
                    FaceSurface::Plane {
                        normal: Vec3::new(0.0, normal_y, 0.0),
                        d: 0.0,
                    },
                ));
                let solid = revolve(
                    &mut topo,
                    face,
                    Point3::new(0.0, 0.0, 0.0),
                    Vec3::new(0.0, 0.0, 1.0),
                    angle,
                )
                .unwrap();

                // Pappus: V = Δθ × centroid_radius × area.
                let expected = angle * (0.5 * (r0 + r1)) * ((r1 - r0) * (z1 - z0));
                let vol = crate::measure::oriented_solid_volume(&topo, solid, 0.02).unwrap();
                assert!(
                    vol > 0.0,
                    "wedge (ccw={ccw} normal_y={normal_y}) must be outward-oriented, \
                     got signed volume {vol:.3}"
                );
                let rel_err = (vol - expected).abs() / expected;
                assert!(
                    rel_err < 0.05,
                    "wedge (ccw={ccw} normal_y={normal_y}) volume should be ~{expected:.2}, \
                     got {vol:.2} (rel_err={rel_err:.2e})"
                );
            }
        }
    }

    /// The segmented path also owns FULL revolutions whose profile surface is
    /// non-planar (the analytic path takes planar profiles only), so the winding
    /// normalization must cover them too.
    #[test]
    fn revolve_segmented_full_turn_is_outward_for_either_winding() {
        for ccw in [true, false] {
            let mut topo = Topology::new();
            let mut pts = vec![
                Point3::new(2.0, 0.0, 0.0),
                Point3::new(4.0, 0.0, 0.0),
                Point3::new(4.0, 3.0, 0.0),
                Point3::new(2.0, 3.0, 0.0),
            ];
            if !ccw {
                pts.reverse();
            }
            let wire = brepkit_topology::builder::make_polygon_wire(&mut topo, &pts, 1e-7).unwrap();
            let cyl = brepkit_math::surfaces::CylindricalSurface::new(
                Point3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
                1.0,
            )
            .unwrap();
            let face = topo.add_face(brepkit_topology::face::Face::new(
                wire,
                vec![],
                FaceSurface::Cylinder(cyl),
            ));
            let solid = revolve(
                &mut topo,
                face,
                Point3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                2.0 * PI,
            )
            .unwrap();

            let expected = 2.0 * PI * 3.0 * 6.0;
            let vol = crate::measure::oriented_solid_volume(&topo, solid, 0.02).unwrap();
            assert!(
                vol > 0.0,
                "full segmented revolve (ccw={ccw}) must be outward-oriented, \
                 got signed volume {vol:.3}"
            );
            let rel_err = (vol - expected).abs() / expected;
            assert!(
                rel_err < 0.05,
                "full segmented revolve (ccw={ccw}) volume should be ~{expected:.2}, \
                 got {vol:.2} (rel_err={rel_err:.2e})"
            );
        }
    }

    /// An arc of radius 1e6 about a centre 0.75 off the axis, within a
    /// millionth of its radius, with both ends at one height on one side of
    /// the axis, 0.25 and 1.25 out. No sphere about the axis holds both ends:
    /// on the one through their mean, each stands 3.75e-7 off. The arc keeps
    /// its own edge and sweeps no sphere.
    #[test]
    fn a_large_arc_whose_ends_no_sphere_about_the_axis_holds_sweeps_no_sphere() {
        use brepkit_math::curves::Circle3D;
        let axis = Vec3::new(0.0, 0.0, 1.0);
        let origin = Point3::new(0.0, 0.0, 0.0);
        let r = 1e6;
        let z = (r * r - 0.25_f64).sqrt();
        let (a, b) = (Point3::new(0.25, 0.0, z), Point3::new(1.25, 0.0, z));
        for normal in [Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, -1.0, 0.0)] {
            let centre = Point3::new(0.75, 0.0, 0.0);
            let arc =
                EdgeCurve::Circle(Circle3D::new_with_ref(centre, normal, r, a - centre).unwrap());
            for origin in [origin, origin + axis * 1e6] {
                assert!(axis_sphere_meridian(&arc, a, b, origin, axis).is_none());
            }
            let band =
                revolution_sphere_band(centre, r, (a, b), origin, axis, PI / 2.0, a).unwrap();
            assert!(band.is_none());
        }
    }

    /// An arc of radius 100 about a centre 5e-7 off the axis takes the same
    /// meridian whichever point gives the axis, near the arc or 1e6 along.
    #[test]
    fn an_arc_a_hair_off_the_axis_takes_one_meridian_from_any_axis_point() {
        use brepkit_math::curves::Circle3D;
        let axis = Vec3::new(0.0, 0.0, 1.0);
        let (r, off) = (100.0, 5e-7);
        let h = r * std::f64::consts::FRAC_PI_3.sin();
        let w = r * std::f64::consts::FRAC_PI_3.cos();
        let centre = Point3::new(off, 0.0, 0.0);
        let (a, b) = (Point3::new(off + w, 0.0, -h), Point3::new(off + w, 0.0, h));
        let arc = EdgeCurve::Circle(
            Circle3D::new_with_ref(centre, Vec3::new(0.0, -1.0, 0.0), r, a - centre).unwrap(),
        );
        let meridians: Vec<Circle3D> = [0.0, 1e6, -1e6]
            .into_iter()
            .map(|along| {
                axis_sphere_meridian(&arc, a, b, Point3::new(0.0, 0.0, along), axis).unwrap()
            })
            .collect();
        for m in &meridians {
            assert!(
                (m.center() - Point3::new(0.0, 0.0, 0.0)).length() < 1e-9,
                "{:?}",
                m.center()
            );
            assert!(((a - m.center()).length() - m.radius()).abs() < 1e-9);
            assert!(((b - m.center()).length() - m.radius()).abs() < 1e-9);
            assert!((m.center() - meridians[0].center()).length() < 1e-9);
        }
    }

    /// A quarter arc of radius 0.01 about a centre 8e-7 off the axis, 8e-5
    /// of its radius, sweeps no sphere; 5e-9 off, under a millionth of its
    /// radius, it does.
    #[test]
    fn a_small_arc_off_the_axis_by_more_than_a_millionth_of_its_radius_sweeps_no_sphere() {
        let axis = Vec3::new(0.0, 0.0, 1.0);
        let origin = Point3::new(0.0, 0.0, 0.0);
        let r = 0.01;
        let h = r * std::f64::consts::FRAC_1_SQRT_2;
        for (off, sphere) in [(8e-7, false), (5e-9, true)] {
            let centre = Point3::new(off, 0.0, 0.0);
            let chord = (Point3::new(off + r, 0.0, 0.0), Point3::new(off, 0.0, r));
            let mid = Point3::new(off + h, 0.0, h);
            let band =
                revolution_sphere_band(centre, r, chord, origin, axis, PI / 2.0, mid).unwrap();
            assert_eq!(band.is_some(), sphere, "{off} off the axis");
        }
    }

    /// A knot span at an end of the domain is the curve's own however narrow.
    /// Both a span of only rounding, far from the origin, and one through a
    /// weight of 0, whose pieces never run straight, take a bounded count.
    #[test]
    fn a_span_that_never_runs_straight_is_cut_a_bounded_number_of_times() {
        let arc = |centre: f64, size: f64, weights: [f64; 3]| {
            let at = |x: f64, y: f64| Point3::new(centre + x * size, centre + y * size, 0.0);
            NurbsCurve::new(
                2,
                vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                vec![at(1.0, 0.0), at(1.0, 1.0), at(0.0, 1.0)],
                weights.to_vec(),
            )
            .unwrap()
        };
        let w = std::f64::consts::FRAC_1_SQRT_2;
        assert_eq!(span_samples(&arc(0.0, 1.0, [1.0, w, 1.0])).len(), 7);
        assert_eq!(span_samples(&arc(1e6, 1e-9, [1.0, w, 1.0])).len(), 7);
        assert!(span_samples(&arc(0.0, 1.0, [1.0, -5.0, 1.0])).len() <= 2 * MOST_PIECES);
    }

    /// A shallow arch, drawn close to one end of its span by its weights, over
    /// a floor that rises to half its height: the samples still turn the way
    /// the outline does, since pieces are cut by the arch's own bend.
    #[test]
    fn a_shallow_arch_crowded_by_its_weights_keeps_its_winding() {
        let at = |x: f64, y: f64| Point3::new(x, y, 0.0);
        let arch = NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![at(0.0, 0.0), at(0.5, 0.01), at(1.0, 0.0)],
            vec![1.0, 1e6, 1e12],
        )
        .unwrap();
        let mut outline = vec![at(0.0, 0.0)];
        outline.extend(span_samples(&arch));
        outline.extend(
            [(1.0, 0.0), (0.75, 0.003), (0.5, 0.0045), (0.25, 0.003)].map(|p| at(p.0, p.1)),
        );
        let twice: f64 = (0..outline.len())
            .map(|i| (outline[i], outline[(i + 1) % outline.len()]))
            .map(|(a, b)| a.x() * b.y() - b.x() * a.y())
            .sum();
        assert!(twice < 0.0, "{twice}");
    }

    #[test]
    fn clamping_keeps_the_narrowest_end_spans() {
        let corners = [(0.0, 0.0), (4.0, 0.0), (1.0, 1.0), (0.0, 4.0)];
        let points: Vec<Point3> = corners
            .iter()
            .map(|&(x, y)| Point3::new(x, y, 0.0))
            .collect();
        for inner in [[5e-16, 0.5], [0.5, 1.0 - 5e-16]] {
            let mut knots = vec![0.0, 0.0];
            knots.extend(inner);
            knots.extend([1.0, 1.0]);
            let curve = NurbsCurve::new(1, knots, points.clone(), vec![1.0; 4]).unwrap();
            let got = clamped(&curve).unwrap();
            assert_eq!(got.knots(), curve.knots());
            assert_eq!(got.control_points().len(), 4);
        }
    }
}
