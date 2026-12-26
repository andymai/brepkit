//! Path sweep: sweep a profile along a NURBS curve.
//!
//! Creates a solid by moving a planar profile along an arbitrary NURBS curve
//! path, keeping the profile perpendicular to the path tangent at each sample
//! point. Uses rotation-minimizing frames (double-reflection method) to avoid
//! Frenet-frame singularities on straight segments and inflection points.

use brepkit_math::madd::Madd;
use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::tolerance::Tolerance;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeCurve;
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;

/// A coordinate frame at a point along the path.
struct Frame {
    origin: Point3,
    tangent: Vec3,
    up: Vec3,
    right: Vec3,
}

/// Compute rotation-minimizing frames along a NURBS path.
///
/// Samples the path at evenly-spaced parameters across its own domain
/// `[u_min, u_max]` and propagates the initial up-vector using the
/// double-reflection method to produce smooth, twist-free frames, from the
/// domain's start to its end.
fn compute_frames(
    path: &NurbsCurve,
    num_segments: usize,
    initial_up: Vec3,
) -> Result<Vec<Frame>, crate::OperationsError> {
    // Sample within the curve's own domain: split sub-curves keep their
    // parent's sub-range, and a clamped NURBS evaluated outside its domain
    // extrapolates the end spans linearly.
    let (u0, u1) = path.domain();
    #[allow(clippy::cast_precision_loss)]
    let params: Vec<f64> = (0..=num_segments)
        .map(|k| u0 + (u1 - u0) * (k as f64) / (num_segments as f64))
        .collect();
    frames_at(path, &params, initial_up)
}

/// The path's parameters for `num_segments` even steps across its domain,
/// with each knot span narrower than a step read at its knots and three
/// points between: a bend inside such a span lies between even steps.
/// Samples at one point merge, and the domain's two ends stay.
fn frame_params(path: &NurbsCurve, num_segments: usize) -> Vec<f64> {
    let (u0, u1) = path.domain();
    #[allow(clippy::cast_precision_loss)]
    let step = (u1 - u0) / num_segments as f64;
    #[allow(clippy::cast_precision_loss)]
    let mut params: Vec<f64> = (0..=num_segments)
        .map(|k| u0 + (u1 - u0) * (k as f64) / (num_segments as f64))
        .collect();
    let mut knots: Vec<f64> = path.knots().iter().map(|&k| k.clamp(u0, u1)).collect();
    knots.dedup();
    for w in knots.windows(2) {
        let width = w[1] - w[0];
        if width > 0.0 && width < step {
            params.extend((0..=4).map(|j| width.madd(f64::from(j) / 4.0, w[0])));
        }
    }
    // Only samples at one point merge: a span narrow in parameter can still
    // carry a bend, but a frame at a point already sampled adds nothing.
    let tol = Tolerance::new().linear;
    params.sort_by(f64::total_cmp);
    params.dedup_by(|a, b| (path.evaluate(*a) - path.evaluate(*b)).length() <= tol);
    if let Some(last) = params.last_mut() {
        *last = u1;
    }
    params
}

/// Rotation-minimizing frames along `path` at `params`, ascending from its
/// start, the first frame's up-vector seeded from `initial_up`.
fn frames_at(
    path: &NurbsCurve,
    params: &[f64],
    initial_up: Vec3,
) -> Result<Vec<Frame>, crate::OperationsError> {
    let mut frames = Vec::with_capacity(params.len());
    let Some((&u0, rest)) = params.split_first() else {
        return Ok(frames);
    };

    let t0 = path.tangent(u0)?;
    let up0 = orthogonalize(initial_up, t0);
    let right0 = t0.cross(up0);
    frames.push(Frame {
        origin: path.evaluate(u0),
        tangent: t0,
        up: up0,
        right: right0,
    });

    // Propagate frames using the double-reflection method (Wang et al. 2008).
    //
    // Two reflections per step:
    //   1. Reflect across the plane bisecting consecutive origins (position change).
    //   2. Reflect across the plane bisecting the reflected tangent and new tangent.
    for &t_param in rest {
        let origin = path.evaluate(t_param);
        let tangent = path.tangent(t_param)?;

        let Some(prev) = frames.last() else {
            break;
        };

        // Reflection 1: across the plane bisecting the two consecutive origins.
        let v1 = origin - prev.origin;
        let c1 = v1.dot(v1);
        let (up_l, tangent_l) = if c1 < 1e-30 {
            (prev.up, prev.tangent)
        } else {
            let up_r = prev.up - v1 * (2.0 * v1.dot(prev.up) / c1);
            let t_r = prev.tangent - v1 * (2.0 * v1.dot(prev.tangent) / c1);
            (up_r, t_r)
        };

        // Reflection 2: across the plane bisecting the reflected tangent
        // and the actual tangent at the new sample.
        let v2 = tangent - tangent_l;
        let c2 = v2.dot(v2);
        let up = if c2 < 1e-30 {
            orthogonalize(up_l, tangent)
        } else {
            let reflected = up_l - v2 * (2.0 * v2.dot(up_l) / c2);
            orthogonalize(reflected, tangent)
        };

        let right = tangent.cross(up);
        frames.push(Frame {
            origin,
            tangent,
            up,
            right,
        });
    }

    Ok(frames)
}

/// The centroid of the region `profile` bounds, in the plane of `r` and `u`
/// through `origin`, by Green's theorem along its wires' own curves: the
/// outer wire's region adds and each hole's takes away, whichever way it
/// runs. No mean of points along the boundary would do: samples or cuts
/// crowd where a curve's parameter runs slow, and an edge held as a NURBS
/// would pull the centre its way.
///
/// A line is taken in closed form. A curve is cut into the Bezier pieces of
/// its knot spans, each given end weights alike: weights `w_i` and `w_i l^i` with
/// `l = (w_0 / w_n)^(1 / n)` draw the same curve, and the even ends spread
/// its parameter, which weights far apart crowd into one end where a Gauss
/// rule can pass over it whole. Each piece is halved until its area and
/// moments settle to the region's size squared and cubed, never to what a
/// span reads, which a crowded one can inflate. `None` for a region of no
/// area, a curve of degree zero, a piece that does not settle, a weight not
/// positive, or a boundary that leaves the plane, whose centre off it would
/// hang on the point the plane was taken through.
pub(crate) fn region_centroid(
    topo: &Topology,
    profile: FaceId,
    origin: Point3,
    (r, u): (Vec3, Vec3),
) -> Result<Option<Point3>, crate::OperationsError> {
    enum Piece {
        Line(Point3, Point3),
        /// A curve over `[a, b]`, Bezier pieces over `[0, 1]`.
        Curve(NurbsCurve, f64, f64),
    }
    let face = topo.face(profile)?;
    let wires: Vec<brepkit_topology::wire::WireId> = std::iter::once(face.outer_wire())
        .chain(face.inner_wires().iter().copied())
        .collect();
    let mut loops: Vec<Vec<Piece>> = Vec::with_capacity(wires.len());
    for &wid in &wires {
        let mut pieces = Vec::new();
        for oe in topo.wire(wid)?.edges() {
            let edge = topo.edge(oe.edge())?;
            let (from, to) = (
                topo.vertex(oe.oriented_start(edge))?.point(),
                topo.vertex(oe.oriented_end(edge))?.point(),
            );
            let Some(curve) =
                crate::revolve::edge_span_nurbs(edge.curve(), oe.is_forward(), (from, to))?
            else {
                pieces.push(Piece::Line(from, to));
                continue;
            };
            // Each knot span's Bezier form, read off its de Boor points with
            // nothing inserted: any knot vector, clamped or not, its knots
            // repeated however often.
            let p = curve.degree();
            if p == 0 {
                return Ok(None);
            }
            let (t0, t1) = curve.domain();
            let mut cuts: Vec<f64> = std::iter::once(t0)
                .chain(curve.knots().iter().copied().filter(|&k| k > t0 && k < t1))
                .chain(std::iter::once(t1))
                .collect();
            // By value: -0 and 0 are one knot.
            cuts.dedup_by(|a, b| (*a - *b).abs() <= 0.0);
            for w in cuts.windows(2) {
                let h = brepkit_math::nurbs::decompose::curve_bezier_between(&curve, w[0], w[1])?;
                if !h.iter().all(|q| q[3].is_finite() && q[3] > 0.0) {
                    return Ok(None);
                }
                #[allow(clippy::cast_precision_loss)]
                let l = (h[0][3] / h[p][3]).powf(1.0 / p as f64);
                let points: Vec<Point3> = h
                    .iter()
                    .map(|q| Point3::new(q[0] / q[3], q[1] / q[3], q[2] / q[3]))
                    .collect();
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let even: Vec<f64> = h
                    .iter()
                    .enumerate()
                    .map(|(i, q)| q[3] * l.powi(i as i32))
                    .collect();
                let knots: Vec<f64> = std::iter::repeat_n(0.0, p + 1)
                    .chain(std::iter::repeat_n(1.0, p + 1))
                    .collect();
                pieces.push(Piece::Curve(
                    NurbsCurve::new(p, knots, points, even)?,
                    0.0,
                    1.0,
                ));
            }
        }
        loops.push(pieces);
    }
    // The region's reach from `origin`, read on its curves themselves: a
    // curve's control points can stand far off it.
    let mut size = 0.0_f64;
    for piece in loops.iter().flatten() {
        match piece {
            Piece::Line(a, b) => {
                size = size.max((*a - origin).length()).max((*b - origin).length());
            }
            Piece::Curve(c, a, b) => {
                for k in 0..=16 {
                    let t = (b - a).madd(f64::from(k) / 16.0, *a);
                    size = size.max((c.evaluate(t) - origin).length());
                }
            }
        }
    }
    let size = size.max(f64::MIN_POSITIVE);
    let budget = [size * size, size * size * size, size * size * size].map(|s| 1e-12 * s);
    let rule = brepkit_math::quadrature::gauss_legendre_points(8);
    let normal = r.cross(u);
    let stray = std::cell::Cell::new(0.0_f64);
    let plane = |p: Point3| {
        let d = p - origin;
        stray.set(stray.get().max(d.dot(normal).abs()));
        (d.dot(r), d.dot(u))
    };
    // `x dy`, `x^2 dy / 2` and `-y^2 dx / 2` along a curve over `[a, b]`.
    let over = |curve: &NurbsCurve, a: f64, b: f64| {
        let (half, mid) = (0.5 * (b - a), 0.5 * (a + b));
        let mut acc = [0.0_f64; 3];
        for gp in rule {
            let d = curve.derivatives(half.madd(gp.x, mid), 1);
            let (x, y) = plane(Point3::new(d[0].x(), d[0].y(), d[0].z()));
            let (dx, dy) = (d[1].dot(r), d[1].dot(u));
            let w = half * gp.w;
            acc[0] += w * x * dy;
            acc[1] += w * 0.5 * x * x * dy;
            acc[2] -= w * 0.5 * y * y * dx;
        }
        acc
    };
    let mut total = [0.0_f64; 3];
    for (li, pieces) in loops.iter().enumerate() {
        let mut acc = [0.0_f64; 3];
        for piece in pieces {
            match piece {
                Piece::Line(from, to) => {
                    let ((ax, ay), (bx, by)) = (plane(*from), plane(*to));
                    acc[0] += 0.5 * (ax + bx) * (by - ay);
                    acc[1] += (by - ay) * ax.madd(ax, ax.madd(bx, bx * bx)) / 6.0;
                    acc[2] -= (bx - ax) * ay.madd(ay, ay.madd(by, by * by)) / 6.0;
                }
                Piece::Curve(curve, a0, b0) => {
                    let mut stack = vec![(*a0, *b0, over(curve, *a0, *b0), 0_u32)];
                    while let Some((a, b, whole, depth)) = stack.pop() {
                        let m = f64::midpoint(a, b);
                        let (left, right) = (over(curve, a, m), over(curve, m, b));
                        if (0..3).all(|k| (left[k] + right[k] - whole[k]).abs() <= budget[k]) {
                            for k in 0..3 {
                                acc[k] += left[k] + right[k];
                            }
                        } else if depth >= 30 {
                            return Ok(None);
                        } else {
                            stack.push((a, m, left, depth + 1));
                            stack.push((m, b, right, depth + 1));
                        }
                    }
                }
            }
        }
        let sign = if li == 0 {
            acc[0].signum()
        } else {
            -acc[0].signum()
        };
        for (t, a) in total.iter_mut().zip(acc) {
            *t += sign * a;
        }
    }
    // The plane the exact sweep reads a profile in: within ten linear
    // tolerances and 1e-9 of its reach.
    if stray.get() > 10.0f64.madd(Tolerance::new().linear, 1e-9 * size)
        || !(total[0].abs() > 0.0 && total.iter().all(|x| x.is_finite()))
    {
        return Ok(None);
    }
    Ok(Some(
        origin + r * (total[1] / total[0]) + u * (total[2] / total[0]),
    ))
}

/// The profile's own orthonormal basis `(right, up, tangent)` for mapping its 2D
/// shape onto the path's perpendicular plane.
///
/// `tangent` is the profile normal, so a planar profile has ~zero tangent
/// component and is mapped entirely into `right`/`up`; the profile is then swept
/// perpendicular to the path regardless of how its plane was oriented relative
/// to the path (an edge-on profile no longer collapses to a flat ribbon). For a
/// profile already perpendicular to the path this equals the path frame's basis,
/// leaving such sweeps unchanged.
fn profile_basis(input_normal: Vec3) -> (Vec3, Vec3, Vec3) {
    let tangent = input_normal
        .normalize()
        .unwrap_or_else(|_| Vec3::new(0.0, 0.0, 1.0));
    let up = orthogonalize(pick_reference_axis(tangent), tangent);
    let right = tangent.cross(up);
    (right, up, tangent)
}

/// Project `v` to be perpendicular to `tangent`, then normalize.
///
/// Falls back to a world-axis-based vector if the projection is degenerate:
/// `v` along `tangent` leaves only rounding, which would normalize to a
/// direction off the perpendicular plane.
fn orthogonalize(v: Vec3, tangent: Vec3) -> Vec3 {
    let projected = v - tangent * tangent.dot(v);
    let degenerate = projected.length() <= 1e-9 * v.length();
    let projected = if degenerate {
        Vec3::new(0.0, 0.0, 0.0)
    } else {
        projected
    };
    projected.normalize().unwrap_or_else(|_| {
        // Fallback: pick a world axis that isn't parallel to the tangent.
        let candidate = if tangent.x().abs() < 0.9 {
            Vec3::new(1.0, 0.0, 0.0)
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        };
        let proj2 = candidate - tangent * tangent.dot(candidate);
        // This should always succeed since candidate is chosen to not be
        // parallel to tangent.
        proj2.normalize().unwrap_or(Vec3::new(0.0, 0.0, 1.0))
    })
}

/// How the profile is positioned relative to the path before sweeping.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ProfilePlacement {
    /// Sweep the profile from where it lies: the first ring reproduces the
    /// profile exactly, and later rings are its rotation-minimizing-frame
    /// transports along the path (the reference-kernel pipe semantic).
    AsPositioned,
    /// Translate the profile so its centroid lands on the path start and its
    /// plane is re-oriented perpendicular to the path. Used by operations
    /// whose API positions the profile itself (e.g. helical sweep).
    CentroidOnPath,
}

/// Minimum |cos| between the profile normal and the path start tangent for the
/// profile to count as deliberately placed perpendicular to the path.
///
/// An edge-on or oblique profile has no meaningful as-positioned sweep (its
/// plane contains the path direction and the result collapses), so those fall
/// back to the auto-orienting centroid placement.
const PROFILE_PERP_MIN_COS: f64 = 0.99;

/// Resolve `AsPositioned` to `CentroidOnPath` when the profile is not
/// perpendicular to the path start tangent (see [`PROFILE_PERP_MIN_COS`]).
pub(crate) fn resolve_placement(
    placement: ProfilePlacement,
    input_normal: Vec3,
    path_tangent_0: Vec3,
) -> ProfilePlacement {
    match placement {
        ProfilePlacement::AsPositioned
            if input_normal.dot(path_tangent_0).abs() < PROFILE_PERP_MIN_COS =>
        {
            ProfilePlacement::CentroidOnPath
        }
        other => other,
    }
}

/// Insert interior points into a polyline so no gap exceeds a small multiple
/// of the typical (median) sample spacing.
///
/// A single global interpolating NURBS fit through unevenly-spaced points
/// overshoots wildly where a long, sparsely-sampled span (e.g. a long straight
/// spine edge sampled only at its endpoints) sits between densely-sampled
/// high-curvature corners — chord-length parameterization does not prevent this
/// when one span is orders of magnitude longer than its neighbours. Bounding
/// the max gap keeps the fit well-conditioned. The threshold is derived from
/// the median gap, so it is scale-invariant; interior insertion per segment is
/// capped to avoid blow-up on pathological inputs.
#[must_use]
pub fn densify_path_points(points: &[Point3]) -> Vec<Point3> {
    const GAP_RATIO: f64 = 4.0;
    const MAX_INSERT_PER_SEGMENT: usize = 256;

    if points.len() < 3 {
        return points.to_vec();
    }

    let mut gaps: Vec<f64> = points
        .windows(2)
        .map(|w| (w[1] - w[0]).length())
        .filter(|d| *d > 1e-12)
        .collect();
    if gaps.is_empty() {
        return points.to_vec();
    }
    gaps.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = gaps[gaps.len() / 2];
    let max_gap = median * GAP_RATIO;
    if max_gap <= 0.0 {
        return points.to_vec();
    }

    let mut out: Vec<Point3> = Vec::with_capacity(points.len());
    for w in points.windows(2) {
        let (a, b) = (w[0], w[1]);
        out.push(a);
        let seg = (b - a).length();
        if seg > max_gap {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let steps = ((seg / max_gap).ceil() as usize).min(MAX_INSERT_PER_SEGMENT);
            for s in 1..steps {
                #[allow(clippy::cast_precision_loss)]
                let f = (s as f64) / (steps as f64);
                out.push(a + (b - a) * f);
            }
        }
    }
    if let Some(&last) = points.last() {
        out.push(last);
    }
    out
}

/// Interior samples used to confirm a path is a straight segment.
const STRAIGHT_SAMPLES: usize = 8;

/// Approximate the centroid of a planar profile's outer boundary by sampling
/// its edges.
///
/// Sampling (rather than averaging stored vertices) is needed for a single
/// closed circle, whose start and end vertex coincide at the seam — the seam
/// point is not the center.
fn profile_outer_centroid(
    topo: &Topology,
    profile: FaceId,
) -> Result<Point3, crate::OperationsError> {
    let face = topo.face(profile)?;
    let wire = topo.wire(face.outer_wire())?;
    let (mut sx, mut sy, mut sz) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut count = 0_usize;
    for oe in wire.edges() {
        let edge = topo.edge(oe.edge())?;
        let start = topo.vertex(edge.start())?.point();
        let end = topo.vertex(edge.end())?.point();
        let (t0, t1) = edge.curve().domain_with_endpoints(start, end);
        // Four samples per edge span a closed circle's full sweep.
        for k in 0..4 {
            let t = t0 + (t1 - t0) * (f64::from(k) / 4.0);
            let p = edge.curve().evaluate_with_endpoints(t, start, end);
            sx += p.x();
            sy += p.y();
            sz += p.z();
            count += 1;
        }
    }
    if count == 0 {
        return Err(crate::OperationsError::InvalidInput {
            reason: "sweep profile has no outer-wire edges".into(),
        });
    }
    #[allow(clippy::cast_precision_loss)]
    let n = count as f64;
    Ok(Point3::new(sx / n, sy / n, sz / n))
}

/// Fast exact path for a straight, perpendicular sweep: it is a prism, so
/// delegate to [`crate::extrude::extrude`], which builds exact analytic side
/// faces (a circular profile becomes a true cylinder matching π·r²·L). The
/// general sweep inscribes a curved profile as a polygon and undercounts its
/// volume by ~2% (gh #965).
///
/// Returns `Ok(None)` — fall back to the general sweep — when the path is not
/// straight, the profile plane is not perpendicular to it (an oblique sweep
/// is not a prism and has different semantics), or the extrusion would flatten
/// a spline of the profile.
fn try_straight_extrude(
    topo: &mut Topology,
    profile: FaceId,
    path: &NurbsCurve,
    placement: ProfilePlacement,
) -> Result<Option<SolidId>, crate::OperationsError> {
    let tol = Tolerance::new();

    let normal = match topo.face(profile)?.surface() {
        FaceSurface::Plane { normal, .. } => *normal,
        _ => return Ok(None),
    };

    let (d0, d1) = path.domain();
    let start = path.evaluate(d0);
    let end = path.evaluate(d1);
    let chord = end - start;
    let length = chord.length();
    if length < tol.linear {
        return Ok(None); // closed or degenerate path
    }
    let Ok(dir) = chord.normalize() else {
        return Ok(None);
    };

    // A curve lies on a line exactly when its control points do; a bend
    // inside a narrow knot span lies between any even samples.
    for &p in path.control_points() {
        let v = p - start;
        if (v - dir * v.dot(dir)).length() > tol.linear * 100.0 {
            return Ok(None);
        }
    }

    // Confirm straightness: every interior sample stays on the start→end line
    // and advances monotonically along it.
    for k in 1..STRAIGHT_SAMPLES {
        #[allow(clippy::cast_precision_loss)]
        let t = k as f64 / STRAIGHT_SAMPLES as f64;
        let v = path.evaluate((d1 - d0).madd(t, d0)) - start;
        let along = v.dot(dir);
        let perp = (v - dir * along).length();
        if perp > tol.linear * 100.0 || along < -tol.linear || along > length + tol.linear {
            return Ok(None);
        }
    }

    // The profile must be perpendicular to the path (normal parallel to the
    // direction); an oblique profile is not a prism.
    if normal.dot(dir).abs() < 1.0 - 1e-6 {
        return Ok(None);
    }

    if crate::extrude::flattens_a_spline(topo, profile, tol.linear)?
        || chain::stands_off_its_curves(topo, profile)?
    {
        return Ok(None);
    }

    // Match the general sweep's frame[0] placement, then extrude: as-positioned
    // sweeps extrude the profile in place; centroid placement first translates
    // the profile's centroid onto the path start.
    let moved = crate::copy::copy_face(topo, profile)?;
    if placement == ProfilePlacement::CentroidOnPath {
        let centroid = profile_outer_centroid(topo, profile)?;
        let shift = start - centroid;
        crate::transform::transform_face(
            topo,
            moved,
            &Mat4::translation(shift.x(), shift.y(), shift.z()),
        )?;
    }

    Ok(Some(crate::extrude::extrude(topo, moved, dir, length)?))
}

/// Sweep a face along a path curve to produce a solid.
///
/// The profile is swept from where it lies: the first section reproduces the
/// profile exactly, and later sections are its rotation-minimizing-frame
/// transports along the path, so the profile's position relative to the path
/// is preserved (the reference-kernel pipe semantic). An edge-on or oblique
/// profile (plane not perpendicular to the path) is instead re-oriented onto
/// the path via centroid placement.
///
/// Every profile edge sweeps walls on its own curve: one wall along an open
/// path with no corners, and several along one that ends where it starts or
/// near it. The last section of a closed path is its first. A path with corners
/// is swept through sections a few steps apart, each corner cut.
///
/// The profile surface may be planar or curved: only its boundary is swept.
/// Each end is closed by the profile's own surface, or, where the four straight
/// edges of a plane face leave its plane, by a bilinear patch between them.
///
/// # Errors
///
/// Returns an error if the path has fewer than 2 control points, a degenerate
/// tangent is encountered, an edge's curve does not end at its vertices, the
/// face is more than half a ball, or a plane face's boundary leaves its plane
/// and is not four straight edges without holes.
pub fn sweep(
    topo: &mut Topology,
    profile: FaceId,
    path: &NurbsCurve,
) -> Result<SolidId, crate::OperationsError> {
    sweep_placed(topo, profile, path, ProfilePlacement::AsPositioned)
}

pub(crate) fn sweep_placed(
    topo: &mut Topology,
    profile: FaceId,
    path: &NurbsCurve,
    placement: ProfilePlacement,
) -> Result<SolidId, crate::OperationsError> {
    require_path(path)?;

    // A straight perpendicular sweep is a prism — build it exactly via extrude.
    if let Some(solid) = try_straight_extrude(topo, profile, path, placement)? {
        return Ok(solid);
    }
    let options = SweepOptions::default();
    exact::sweep_sections(topo, profile, path, &Manner::new(&options, placement))
}

/// Sweep a face along a path, its section scaled across the path by `law`,
/// which may bend at `breaks`: both over `[0, 1]`.
pub(crate) fn sweep_scaled(
    topo: &mut Topology,
    profile: FaceId,
    path: &NurbsCurve,
    law: impl Fn(f64) -> f64 + Send + Sync + 'static,
    breaks: Vec<f64>,
) -> Result<SolidId, crate::OperationsError> {
    let options = SweepOptions {
        scale_law: Some(Box::new(law)),
        ..Default::default()
    };
    let manner = Manner {
        scales_along: false,
        law_breaks: breaks,
        ..Manner::new(&options, ProfilePlacement::AsPositioned)
    };
    exact::sweep_sections(topo, profile, path, &manner)
}

/// Sweep a face along a path with smooth NURBS side surfaces.
///
/// Like [`sweep`], but every wall is a NURBS surface, and a path with corners
/// is followed by one wall to each profile edge that rounds them off: `n + 2`
/// faces for a profile of `n` edges along an open path.
///
/// # Errors
///
/// As [`sweep`], and if the walls cannot be fitted.
pub fn sweep_smooth(
    topo: &mut Topology,
    profile: FaceId,
    path: &NurbsCurve,
) -> Result<SolidId, crate::OperationsError> {
    require_path(path)?;
    let options = SweepOptions::default();
    let manner = Manner {
        corners: Corners::Smoothed,
        plane_walls: false,
        ..Manner::new(&options, ProfilePlacement::AsPositioned)
    };
    exact::sweep_sections(topo, profile, path, &manner)
}

fn require_path(path: &NurbsCurve) -> Result<(), crate::OperationsError> {
    if path.control_points().len() < 2 {
        return Err(crate::OperationsError::InvalidInput {
            reason: "sweep path must have at least 2 control points".into(),
        });
    }
    Ok(())
}

/// Contact mode for advanced sweep operations.
///
/// Determines how the profile is oriented as it moves along the path.
#[derive(Debug, Clone, Copy, Default)]
pub enum SweepContactMode {
    /// Rotation-minimizing frames (default, twist-free).
    #[default]
    RotationMinimizing,
    /// Fixed orientation: profile does not rotate along the path. The path must
    /// move out of the profile's plane all along it, so it cannot close.
    Fixed,
    /// Profile normal stays aligned to a given direction.
    ConstantNormal(Vec3),
}

/// Corner handling mode for sweep operations.
///
/// When a path has sharp corners (tangent discontinuities), this controls
/// how the swept solid handles the transition between path segments.
#[derive(Debug, Clone, Copy, Default)]
pub enum SweepCornerMode {
    /// Sections a few steps apart, each corner cut between the two beside it
    /// (default behavior). May produce self-intersections at sharp corners.
    #[default]
    Smooth,
    /// Miter joints at sharp corners: the walls on each side of a corner meet
    /// in the plane halving it. Where one corner turns back on itself, or has a
    /// leg too short to hold the joint, every corner is cut as with
    /// [`Smooth`](Self::Smooth).
    Miter,
    /// The same as [`Smooth`](Self::Smooth).
    Round,
}

/// Options for advanced sweep operations.
#[derive(Default)]
pub struct SweepOptions {
    /// Contact mode for profile orientation.
    pub contact_mode: SweepContactMode,
    /// Corner handling mode for path kinks.
    pub corner_mode: SweepCornerMode,
    /// Scale function: maps path parameter `t ∈ [0, 1]` to a scale factor.
    /// `None` means uniform scale (1.0 everywhere).
    pub scale_law: Option<Box<dyn Fn(f64) -> f64 + Send + Sync>>,
    /// Number of path segments (0 = auto from control point count). A closed
    /// path whose corners are cut takes the automatic number.
    pub segments: usize,
    /// Auxiliary spine (guide curve). When set, the profile is oriented so its
    /// up-vector points toward this curve at each path parameter — a guided
    /// (two-rail) sweep — overriding `contact_mode`. Sampled at the same
    /// parameter as the main path.
    pub aux_spine: Option<NurbsCurve>,
}

impl std::fmt::Debug for SweepOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SweepOptions")
            .field("contact_mode", &self.contact_mode)
            .field("corner_mode", &self.corner_mode)
            .field(
                "scale_law",
                &self.scale_law.as_ref().map(|_| "fn(f64)->f64"),
            )
            .field("segments", &self.segments)
            .field("aux_spine", &self.aux_spine.as_ref().map(|_| "NurbsCurve"))
            .finish()
    }
}

/// Sweep a face along a path with advanced options.
///
/// Supports scaling laws (tapered sweep) and multiple contact modes.
///
/// # Errors
///
/// As [`sweep`], and if the scaling law gives a size that is not positive, or
/// the law or the guide of a closed path does not end as it starts.
pub fn sweep_with_options(
    topo: &mut Topology,
    profile: FaceId,
    path: &NurbsCurve,
    options: &SweepOptions,
) -> Result<SolidId, crate::OperationsError> {
    require_path(path)?;

    // A straight perpendicular sweep is a prism — build it exactly via extrude.
    // Only when no scale law or guide spine applies, since either makes the
    // result non-prismatic.
    if options.scale_law.is_none()
        && options.aux_spine.is_none()
        && let Some(solid) =
            try_straight_extrude(topo, profile, path, ProfilePlacement::AsPositioned)?
    {
        return Ok(solid);
    }
    let corners = match options.corner_mode {
        SweepCornerMode::Miter => Corners::Mitred,
        SweepCornerMode::Smooth | SweepCornerMode::Round => Corners::Faceted,
    };
    let manner = Manner {
        corners,
        ..Manner::new(options, ProfilePlacement::AsPositioned)
    };
    exact::sweep_sections(topo, profile, path, &manner)
}

/// A path turns a corner where its direction changes by more than this at one
/// point (~1 degree).
const KINK_ANGLE_RAD: f64 = 0.0175;

/// Detect kink parameters in a NURBS path.
///
/// A kink is an internal knot where the tangent direction changes
/// discontinuously (C0 but not C1 continuity). For a degree-`p` curve,
/// this happens at knots with multiplicity >= `p`. For degree-1 (polyline)
/// paths, every internal knot is a kink where the line direction changes.
///
/// Returns the kink parameter values (not including the path endpoints).
pub(crate) fn detect_kinks(path: &NurbsCurve) -> Vec<f64> {
    corners_over(path, KINK_ANGLE_RAD)
}

/// The path's interior parameters where its direction changes by more than
/// `least` at one point.
fn corners_over(path: &NurbsCurve, least: f64) -> Vec<f64> {
    /// Small epsilon for comparing knot parameter values (dimensionless).
    const KNOT_EPS: f64 = 1e-10;
    let p = path.degree();
    let knots = path.knots();
    let (u_min, u_max) = path.domain();

    let mut kinks = Vec::new();
    let mut i = 0;
    while i < knots.len() {
        let u = knots[i];

        if u <= u_min + KNOT_EPS || u >= u_max - KNOT_EPS {
            i += 1;
            continue;
        }

        let mut mult = 1;
        while i + mult < knots.len() && (knots[i + mult] - u).abs() < KNOT_EPS {
            mult += 1;
        }

        // For a degree-p curve, a knot with multiplicity m gives C^(p-m)
        // continuity. C0 (position only) occurs when m >= p. For degree 1
        // (polyline), every internal knot has multiplicity 1 == degree,
        // so every junction is a kink.
        if mult >= p {
            // The curve passes through a control point here, and leaves it
            // along its polygon's leg on either side. Tangents read a step away
            // would add what a smooth curve turns by over the step.
            let points = path.control_points();
            let (last, next) = (i - 1, i + mult - p - 1);
            let into = (1..=p.min(last))
                .map(|k| points[last] - points[last - k])
                .find(|v| v.length() > 0.0);
            let out = (1..=p.min(points.len() - 1 - next))
                .map(|k| points[next + k] - points[next])
                .find(|v| v.length() > 0.0);
            if let (Some(into), Some(out)) = (into, out)
                && into.cross(out).length().atan2(into.dot(out)) > least
            {
                kinks.push(u);
            }
        }

        i += mult;
    }

    kinks
}

/// Sweep through multiple section profiles along a `spine`, lofting the
/// positioned profiles.
///
/// Each planar profile is placed rigidly at its parameter along the spine: its
/// centroid maps to the spine point, its normal to the spine tangent, and its
/// plane to the frame's right/up plane. Orientation uses a rotation-minimizing
/// frame so profiles stay twist-free on curved spines (unlike a per-section
/// swing rotation). The placed profiles are then lofted — ruled (planar bands)
/// or smooth (NURBS).
///
/// `sections` pairs each profile face with its spine parameter in `[0, 1]`.
///
/// # Errors
///
/// Returns [`crate::OperationsError::InvalidInput`] for fewer than two
/// sections, a parameter outside `[0, 1]`, or a spine with fewer than two
/// control points; propagates loft errors otherwise. Sections may be planar or
/// non-planar (they are joined by [`crate::loft::loft`], which supports both).
pub fn multi_section_sweep(
    topo: &mut Topology,
    spine: &NurbsCurve,
    sections: &[(FaceId, f64)],
    ruled: bool,
) -> Result<SolidId, crate::OperationsError> {
    if sections.len() < 2 {
        return Err(crate::OperationsError::InvalidInput {
            reason: format!(
                "multi-section sweep requires at least 2 sections, got {}",
                sections.len()
            ),
        });
    }
    if spine.control_points().len() < 2 {
        return Err(crate::OperationsError::InvalidInput {
            reason: "multi-section sweep spine must have at least 2 control points".into(),
        });
    }
    for &(_, p) in sections {
        if !(0.0..=1.0).contains(&p) {
            return Err(crate::OperationsError::InvalidInput {
                reason: format!("section parameter {p} is outside [0, 1]"),
            });
        }
    }

    // Dense rotation-minimizing frame for twist-free orientation; the exact
    // origin/tangent per section is taken directly from the spine.
    let dense_segments: usize = 64;
    let t_start = spine.tangent(0.0)?;
    let initial_up = orthogonalize(pick_reference_axis(t_start), t_start);
    let dense = compute_frames(spine, dense_segments, initial_up)?;

    // The loft joins profiles in order along the spine, so place them by
    // ascending parameter regardless of the caller's ordering.
    let mut ordered: Vec<(FaceId, f64)> = sections.to_vec();
    ordered.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

    let mut placed: Vec<FaceId> = Vec::with_capacity(ordered.len());
    for (face_id, p) in ordered {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let idx = ((p * dense_segments as f64).round() as usize).min(dense_segments);
        let tangent = spine.tangent(p)?;
        let up = orthogonalize(dense[idx].up, tangent);
        let frame = Frame {
            origin: spine.evaluate(p),
            tangent,
            up,
            right: tangent.cross(up),
        };
        let mat = profile_to_frame_matrix(topo, face_id, &frame)?;
        let placed_face = crate::copy::copy_face(topo, face_id)?;
        crate::transform::transform_face(topo, placed_face, &mat)?;
        placed.push(placed_face);
    }

    if ruled {
        crate::loft::loft(topo, &placed)
    } else {
        crate::loft::loft_smooth(topo, &placed)
    }
}

/// Pick a world axis not nearly parallel to `dir`, for seeding a frame.
fn pick_reference_axis(dir: Vec3) -> Vec3 {
    if dir.x().abs() < 0.9 {
        Vec3::new(1.0, 0.0, 0.0)
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    }
}

/// Rigid transform placing a profile face into `frame`: centroid →
/// `frame.origin`, normal → tangent, in-plane axes → right/up. A planar profile
/// uses its stored plane normal; a non-planar section uses its boundary's
/// Newell normal.
fn profile_to_frame_matrix(
    topo: &Topology,
    face_id: FaceId,
    frame: &Frame,
) -> Result<Mat4, crate::OperationsError> {
    // Centroid of the sampled boundary — robust for a circle profile whose
    // outer wire is a single closed edge (where averaging start vertices would
    // collapse to the seam point).
    let boundary = crate::boolean::face_polygon(topo, face_id)?;
    if boundary.is_empty() {
        return Err(crate::OperationsError::InvalidInput {
            reason: "multi-section sweep profile has no boundary".into(),
        });
    }
    // A planar profile uses its stored plane normal; a non-planar section's
    // orientation normal is its boundary's Newell normal (the planar-only gate
    // is gone — the placed sections are joined by `loft`, which handles
    // non-planar profiles).
    let normal = match topo.face(face_id)?.surface() {
        FaceSurface::Plane { normal, .. } => normal.normalize().unwrap_or(*normal),
        _ => crate::winding::newell_normal(&boundary)
            .normalize()
            .unwrap_or(Vec3::new(0.0, 0.0, 1.0)),
    };
    let centroid = crate::winding::polygon_centroid(&boundary);

    // Profile in-plane basis from a consistent world reference, so all profiles
    // share an orientation and the RMF alone controls twist along the spine.
    // `p_y = p_x × normal` makes (p_x, p_y, normal) left-handed to match the
    // target frame (right, up, tangent) — so R is a proper rotation (det +1)
    // and asymmetric profiles are not mirrored.
    let p_x = orthogonalize(pick_reference_axis(normal), normal);
    let p_y = p_x.cross(normal);

    // R maps the profile basis (p_x, p_y, normal) onto (right, up, tangent):
    // R = right⊗p_x + up⊗p_y + tangent⊗normal.
    let t_cols = [
        [frame.right.x(), frame.up.x(), frame.tangent.x()],
        [frame.right.y(), frame.up.y(), frame.tangent.y()],
        [frame.right.z(), frame.up.z(), frame.tangent.z()],
    ];
    let l_cols = [
        [p_x.x(), p_y.x(), normal.x()],
        [p_x.y(), p_y.y(), normal.y()],
        [p_x.z(), p_y.z(), normal.z()],
    ];
    let mut rot = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            rot[i][j] = (0..3).map(|k| t_cols[i][k] * l_cols[j][k]).sum();
        }
    }

    // translation = origin − R·centroid
    let c = [centroid.x(), centroid.y(), centroid.z()];
    let o = [frame.origin.x(), frame.origin.y(), frame.origin.z()];
    let trans: [f64; 3] =
        std::array::from_fn(|i| o[i] - (0..3).map(|k| rot[i][k] * c[k]).sum::<f64>());

    Ok(Mat4([
        [rot[0][0], rot[0][1], rot[0][2], trans[0]],
        [rot[1][0], rot[1][1], rot[1][2], trans[1]],
        [rot[2][0], rot[2][1], rot[2][2], trans[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]))
}

/// Guided (two-rail) sweep of `profile` along `spine`, oriented by `aux`.
///
/// At each path parameter the profile's up-vector points toward the auxiliary
/// spine `aux`, so the profile rolls to track the guide curve rather than
/// holding a fixed or rotation-minimizing orientation. Thin wrapper over
/// [`sweep_with_options`] with `aux_spine` set.
///
/// # Errors
///
/// Propagates [`sweep_with_options`] errors (e.g. a degenerate path or an
/// unsupported non-planar cap).
pub fn sweep_guided(
    topo: &mut Topology,
    profile: FaceId,
    spine: &NurbsCurve,
    aux: NurbsCurve,
) -> Result<SolidId, crate::OperationsError> {
    sweep_with_options(
        topo,
        profile,
        spine,
        &SweepOptions {
            aux_spine: Some(aux),
            ..Default::default()
        },
    )
}

mod chain;
mod exact;
mod spine;

pub(crate) use chain::clamped_edge_span;
pub(crate) use exact::path_trajectories;
use exact::{Corners, Manner};

/// `curve` from parameter `t0` to `t1`, traced backward when `t1 < t0`,
/// over `[0, 1]` as `sweep` reads its path. The curve is cut over its domain
/// moved to `[0, 1]`, so a domain of any width is cut alike.
pub(crate) fn curve_between(
    curve: &NurbsCurve,
    t0: f64,
    t1: f64,
) -> Result<NurbsCurve, crate::OperationsError> {
    use brepkit_math::nurbs::knot_ops::curve_split;
    // The knot routines' resolution: within it of an end there is no room
    // to cut, and nothing past it to cut off.
    const AT_END: f64 = 1e-15;
    let (d0, d1) = curve.domain();
    let length = d1 - d0;
    if length.is_nan() || length <= 0.0 {
        return Err(crate::OperationsError::InvalidInput {
            reason: "a curve with no parameter span".into(),
        });
    }
    let unit = |t: f64| (t - d0) / length;
    let rescale = |c: &NurbsCurve, knots: Vec<f64>| {
        NurbsCurve::new(
            c.degree(),
            knots,
            c.control_points().to_vec(),
            c.weights().to_vec(),
        )
    };
    let mut span = rescale(curve, curve.knots().iter().map(|&k| unit(k)).collect())?;
    let (lo, hi) = (unit(t0.min(t1)), unit(t0.max(t1)));
    if hi - lo <= AT_END {
        return Err(crate::OperationsError::InvalidInput {
            reason: "a span too narrow to cut from its curve".into(),
        });
    }
    if hi < 1.0 - AT_END {
        span = curve_split(&span, hi)?.0;
    }
    if lo > AT_END {
        span = curve_split(&span, lo)?.1;
    }
    let (a, b) = span.domain();
    let to_unit = |k: f64| (k - a) / (b - a);
    if t1 >= t0 {
        let knots = span.knots().iter().map(|&k| to_unit(k)).collect();
        return Ok(rescale(&span, knots)?);
    }
    let knots = span
        .knots()
        .iter()
        .rev()
        .map(|&k| 1.0 - to_unit(k))
        .collect();
    let points = span.control_points().iter().rev().copied().collect();
    let weights = span.weights().iter().rev().copied().collect();
    Ok(NurbsCurve::new(span.degree(), knots, points, weights)?)
}

/// Sweep a face profile along a path defined by a chain of edges.
///
/// A closed planar G1 chain of lines and tangent circular arcs (a rounded
/// rectangle) with an all-line perpendicular profile is swept analytically:
/// one exact plane / cylinder / cone face per profile edge per spine segment
/// (the `spine` submodule). Any other chain that turns no corner is swept along
/// its own curves, joined into one path. A chain with a corner falls back to
/// sampling the chain, fitting an interpolating NURBS curve, and sweeping along
/// that.
///
/// # Errors
///
/// Returns an error if the chain has no edges, too few distinct points to fit
/// a path, or the underlying sweep fails.
pub fn sweep_along_edges(
    topo: &mut Topology,
    profile: FaceId,
    edges: &[brepkit_topology::edge::EdgeId],
) -> Result<SolidId, crate::OperationsError> {
    if edges.is_empty() {
        return Err(crate::OperationsError::InvalidInput {
            reason: "sweep_along_edges requires at least one edge".into(),
        });
    }

    let tol = Tolerance::new();
    let profile = crate::extrude::recognized_profile(topo, profile, tol.linear)?;

    if let Some(solid) = spine::try_analytic_spine_sweep(topo, profile, edges)? {
        return Ok(solid);
    }

    // One curved edge is its own path, run from its start to its end.
    if let [eid] = edges {
        let edge = topo.edge(*eid)?;
        if matches!(edge.curve(), EdgeCurve::NurbsCurve(_)) {
            let start = topo.vertex(edge.start())?.point();
            let end = topo.vertex(edge.end())?.point();
            if runs_nowhere(edge.curve(), start, end) {
                return Err(crate::OperationsError::InvalidInput {
                    reason: "sweep_along_edges: the edge has no length along its curve".into(),
                });
            }
            let path = clamped_edge_span(edge.curve(), true, (start, end))?;
            return sweep(topo, profile, &path);
        }
    }

    let backward = chain_directions(topo, edges)?;

    if let Some(path) = smooth_chain(topo, edges, &backward)? {
        return sweep(topo, profile, &path);
    }

    // Collect ordered points from the edge chain, sampling curved edges.
    let mut points: Vec<Point3> = Vec::new();
    for (&eid, &against) in edges.iter().zip(&backward) {
        let edge_data = topo.edge(eid)?;
        let start = topo.vertex(edge_data.start())?.point();
        // Each edge's samples run as it is stored, then as the chain runs it.
        let mut along: Vec<Point3> = vec![start];

        match edge_data.curve() {
            EdgeCurve::NurbsCurve(_)
                if runs_nowhere(
                    edge_data.curve(),
                    start,
                    topo.vertex(edge_data.end())?.point(),
                ) => {}
            EdgeCurve::NurbsCurve(curve) => {
                // Eight samples through each knot span the edge runs over,
                // however narrow, in the order the edge runs.
                let end = topo.vertex(edge_data.end())?.point();
                let (t0, t1) = edge_data.curve().domain_with_endpoints(start, end);
                let (lo, hi) = (t0.min(t1), t0.max(t1));
                let mut breaks: Vec<f64> = std::iter::once(t0)
                    .chain(curve.knots().iter().copied().filter(|&k| k > lo && k < hi))
                    .chain(std::iter::once(t1))
                    .collect();
                if t1 < t0 {
                    breaks[1..].sort_by(|a, b| b.total_cmp(a));
                } else {
                    breaks.sort_by(f64::total_cmp);
                }
                breaks.dedup();
                let last = breaks.len().saturating_sub(2);
                for (k, w) in breaks.windows(2).enumerate() {
                    for i in 1..=8 {
                        if k == last && i == 8 {
                            continue;
                        }
                        along.push(curve.evaluate((w[1] - w[0]).madd(f64::from(i) / 8.0, w[0])));
                    }
                }
            }
            EdgeCurve::Circle(circle) => {
                let t_start = circle.project(start);
                let end_pt = topo.vertex(edge_data.end())?.point();
                let mut t_end = circle.project(end_pt);
                if t_end <= t_start {
                    t_end += std::f64::consts::TAU;
                }
                let n_samples = 8;
                for i in 1..n_samples {
                    #[allow(clippy::cast_precision_loss)]
                    let t = t_start + (t_end - t_start) * (i as f64) / (n_samples as f64);
                    along.push(circle.evaluate(t));
                }
            }
            EdgeCurve::Ellipse(ellipse) => {
                let t_start = ellipse.project(start);
                let end_pt = topo.vertex(edge_data.end())?.point();
                let mut t_end = ellipse.project(end_pt);
                if t_end <= t_start {
                    t_end += std::f64::consts::TAU;
                }
                let n_samples = 8;
                for i in 1..n_samples {
                    #[allow(clippy::cast_precision_loss)]
                    let t = t_start + (t_end - t_start) * (i as f64) / (n_samples as f64);
                    along.push(ellipse.evaluate(t));
                }
            }
            EdgeCurve::Line => {}
        }

        along.push(topo.vertex(edge_data.end())?.point());
        if against {
            along.reverse();
        }
        // An edge's first sample stands for the previous edge's last across a
        // gap the chain accepts: a fit through both would bow the whole path.
        for (k, p) in along.into_iter().enumerate() {
            let apart = if k == 0 { PATH_JOIN } else { tol.linear };
            if points
                .last()
                .is_none_or(|q: &Point3| (*q - p).length() > apart)
            {
                points.push(p);
            }
        }
    }

    if points.len() < 2 {
        return Err(crate::OperationsError::InvalidInput {
            reason: "sweep_along_edges: need at least 2 distinct points".into(),
        });
    }

    // Samples at one point (a knot within rounding of another, or of an
    // edge's end) would give the fit's chord parameters a zero step.
    points.dedup_by(|a, b| (*a - *b).length() <= tol.linear);
    // Densify long, sparsely-sampled spans so the global interpolating fit
    // does not overshoot at adjacent high-curvature corners.
    let points = densify_path_points(&points);
    let degree = std::cmp::min(3, points.len() - 1);
    let path_curve = brepkit_math::nurbs::fitting::interpolate(&points, degree)?;

    sweep(topo, profile, &path_curve)
}

/// The curves of a path chain's edges joined into one path, where the chain
/// turns no corner and walls can be fitted along it. An edge that runs nowhere
/// adds nothing.
fn smooth_chain(
    topo: &Topology,
    edges: &[brepkit_topology::edge::EdgeId],
    backward: &[bool],
) -> Result<Option<NurbsCurve>, crate::OperationsError> {
    let mut spans = Vec::with_capacity(edges.len());
    for (&eid, &against) in edges.iter().zip(backward) {
        let edge = topo.edge(eid)?;
        let start = topo.vertex(edge.start())?.point();
        let end = topo.vertex(edge.end())?.point();
        if runs_nowhere(edge.curve(), start, end) {
            continue;
        }
        let ends = if against { (end, start) } else { (start, end) };
        spans.push(clamped_edge_span(edge.curve(), !against, ends)?);
    }
    if spans.is_empty() {
        return Ok(None);
    }
    let path = crate::sheet::joined_path(&spans)?;
    Ok(exact::runs_smoothly(&path)?.then_some(path))
}

/// Whether an edge whose ends meet covers no part of its curve: it is a line,
/// or an open spline, whose whole domain such an edge would read as.
fn runs_nowhere(curve: &EdgeCurve, start: Point3, end: Point3) -> bool {
    let tol = Tolerance::new().linear;
    (start - end).length() <= tol
        && match curve {
            EdgeCurve::Line => true,
            EdgeCurve::NurbsCurve(curve) => {
                let (d0, d1) = curve.domain();
                (curve.evaluate(d0) - curve.evaluate(d1)).length() > tol
            }
            EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => false,
        }
}

/// How far apart a path chain's edges may end and still join, and a path's own
/// ends and still close it: the analytic spine's own band, so that a gap cannot
/// pass one path and fail the other.
const PATH_JOIN: f64 = 1e-5;

/// Which edges of a path chain are stored against the way it runs. The chain
/// runs edge to edge in the order given, and the first edge runs towards the
/// second.
///
/// # Errors
///
/// Returns [`crate::OperationsError::InvalidInput`] if an edge does not meet the
/// one before it, which a sweep could only cross by a segment nobody asked for.
fn chain_directions(
    topo: &Topology,
    edges: &[brepkit_topology::edge::EdgeId],
) -> Result<Vec<bool>, crate::OperationsError> {
    let mut ends = Vec::with_capacity(edges.len());
    for &eid in edges {
        let edge = topo.edge(eid)?;
        ends.push((
            topo.vertex(edge.start())?.point(),
            topo.vertex(edge.end())?.point(),
        ));
    }
    let meet = |p: Point3, q: Point3| (p - q).length() <= PATH_JOIN;
    let mut backward = Vec::with_capacity(ends.len());
    let mut tail = None;
    for (i, &(start, end)) in ends.iter().enumerate() {
        let against = match tail {
            // Both ends can meet it on an edge shorter than the band: the
            // nearer is the one it continues from.
            Some(at) if meet(start, at) || meet(end, at) => {
                (end - at).length() < (start - at).length()
            }
            Some(_) => {
                return Err(crate::OperationsError::InvalidInput {
                    reason: format!(
                        "sweep_along_edges: path edge {i} does not meet the one before it"
                    ),
                });
            }
            None => ends.get(1).is_some_and(|&(next_start, next_end)| {
                let reaches = |p: Point3| meet(p, next_start) || meet(p, next_end);
                !reaches(end) && reaches(start)
            }),
        };
        tail = Some(if against { start } else { end });
        backward.push(against);
    }
    Ok(backward)
}

#[cfg(test)]
mod tests;
