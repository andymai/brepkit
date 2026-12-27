//! Recognize NURBS curves as elementary analytic forms.
//!
//! Fits a line, circle, ellipse, hyperbola, or parabola to 16 samples of a
//! NURBS curve at even parameters, then proves that the whole curve lies on
//! the fitted form within the given tolerance. Returns a [`RecognizedCurve`]
//! describing the first form that holds.

use brepkit_math::frame::Frame3;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::decompose::curve_bezier_between;
use brepkit_math::vec::{Point3, Vec3};

/// The analytic curve form recognized from a NURBS curve.
#[derive(Debug, Clone, PartialEq)]
pub enum RecognizedCurve {
    /// Recognized as a straight line.
    Line {
        /// A point on the line.
        origin: Point3,
        /// Unit direction vector.
        direction: Vec3,
    },
    /// Recognized as a circle arc (or full circle).
    Circle {
        /// Center of the circle.
        center: Point3,
        /// Circle normal (unit vector perpendicular to the circle plane).
        normal: Vec3,
        /// Circle radius.
        radius: f64,
    },
    /// Recognized as an ellipse (or elliptic arc, or full ellipse).
    Ellipse {
        /// Center of the ellipse.
        center: Point3,
        /// Ellipse normal (unit vector perpendicular to the ellipse plane).
        normal: Vec3,
        /// Direction of the semi-major axis (unit vector in the ellipse plane).
        u_axis: Vec3,
        /// Larger semi-axis length.
        semi_major: f64,
        /// Smaller semi-axis length.
        semi_minor: f64,
    },
    /// Recognized as a hyperbolic arc.
    Hyperbola {
        /// Center of the hyperbola.
        center: Point3,
        /// Hyperbola normal (unit vector perpendicular to the plane).
        normal: Vec3,
        /// Direction of the real (semi-major) axis.
        u_axis: Vec3,
        /// Real semi-axis length (distance from center to vertex).
        semi_major: f64,
        /// Imaginary semi-axis length.
        semi_minor: f64,
    },
    /// Recognized as a parabolic arc.
    Parabola {
        /// Vertex of the parabola (the point of tangency to the
        /// directrix-parallel line).
        vertex: Point3,
        /// Parabola normal (unit vector perpendicular to the plane).
        normal: Vec3,
        /// Direction of the symmetry axis (from vertex into the
        /// interior of the parabola, unit vector).
        axis_dir: Vec3,
        /// Focal length (distance from vertex to focus).
        focal_length: f64,
    },
    /// The curve could not be matched to any elementary form.
    NotRecognized,
}

/// Attempt to recognize a NURBS curve as an elementary analytic curve.
///
/// Fits each form to 16 samples at even parameters and takes the first whose
/// samples pass the test below and that the curve is then proved to follow
/// between them. The samples alone do not show that: a polygon can have each
/// of its vertices at a sample, and narrow knot spans can fall between two.
///
/// 1. **Line**: all points collinear — max perpendicular deviation < `tolerance`.
/// 2. **Circle**: all points equidistant from a best-fit center and coplanar —
///    max radial deviation and max out-of-plane deviation both < `tolerance`.
/// 3. **Ellipse**: all points coplanar and lie on a best-fit ellipse — max
///    residual against `(local_x/a)² + (local_y/b)² = 1` < `tolerance`. Tested
///    after circle so that a true circle is reported as `Circle`, not as
///    `Ellipse` with `a == b`.
/// 4. **Hyperbola**: all points coplanar and lie on a best-fit hyperbola —
///    max residual against `(local_x/a)² − (local_y/b)² = 1` < `tolerance`.
/// 5. **Parabola**: discriminant `B² − 4AC ≈ 0` of the algebraic conic fit —
///    max residual against `A'·x'² + D'·x' + E'·y' = 1` (in the axis-aligned
///    rotated frame) < `tolerance`.
///
/// Returns the first match, or [`RecognizedCurve::NotRecognized`].
#[must_use]
pub fn recognize_curve(curve: &NurbsCurve, tolerance: f64) -> RecognizedCurve {
    const N: usize = 16;
    let (t0, t1) = curve.domain();

    let samples: Vec<Point3> = (0..N)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let t = t0 + (t1 - t0) * (i as f64) / ((N - 1) as f64);
            curve.evaluate(t)
        })
        .collect();

    if let Some((origin, direction)) = try_recognize_line(&samples, tolerance)
        && follows(curve, |piece| on_line(piece, origin, direction, tolerance))
    {
        return RecognizedCurve::Line { origin, direction };
    }
    if let Some((center, normal, radius)) = try_recognize_circle(&samples, tolerance)
        && follows_circle(curve, (center, normal, radius), tolerance)
    {
        return RecognizedCurve::Circle {
            center,
            normal,
            radius,
        };
    }
    if let Some((center, normal, u_axis, semi_major, semi_minor)) =
        try_recognize_ellipse(&samples, tolerance)
        && follows_conic(
            curve,
            &Conic {
                origin: center,
                axes: [u_axis, normal.cross(u_axis), normal],
                xx: 1.0 / (semi_major * semi_major),
                yy: 1.0 / (semi_minor * semi_minor),
                y: 0.0,
                constant: -1.0,
                slack: conic_slack(semi_major, tolerance),
            },
            tolerance,
        )
    {
        return RecognizedCurve::Ellipse {
            center,
            normal,
            u_axis,
            semi_major,
            semi_minor,
        };
    }
    if let Some((center, normal, u_axis, semi_major, semi_minor)) =
        try_recognize_hyperbola(&samples, tolerance)
        && follows_conic(
            curve,
            &Conic {
                origin: center,
                axes: [u_axis, normal.cross(u_axis), normal],
                xx: 1.0 / (semi_major * semi_major),
                yy: -1.0 / (semi_minor * semi_minor),
                y: 0.0,
                constant: -1.0,
                slack: conic_slack(semi_major, tolerance),
            },
            tolerance,
        )
    {
        return RecognizedCurve::Hyperbola {
            center,
            normal,
            u_axis,
            semi_major,
            semi_minor,
        };
    }
    if let Some((vertex, normal, axis_dir, focal_length)) =
        try_recognize_parabola(&samples, tolerance)
        && follows_conic(
            curve,
            &Conic {
                origin: vertex,
                axes: [normal.cross(axis_dir), axis_dir, normal],
                xx: 1.0,
                yy: 0.0,
                y: -4.0 * focal_length,
                constant: 0.0,
                slack: 4.0 * focal_length * tolerance,
            },
            tolerance,
        )
    {
        return RecognizedCurve::Parabola {
            vertex,
            normal,
            axis_dir,
            focal_length,
        };
    }
    RecognizedCurve::NotRecognized
}

// ── Proof along the whole curve ───────────────────────────────────────────────

/// A conic in its own frame: the points `(x, y, 0)` with
/// `xx x² + yy y² + y·y + constant = 0`.
struct Conic {
    origin: Point3,
    /// The x and y directions, and the normal of the conic's plane.
    axes: [Vec3; 3],
    xx: f64,
    yy: f64,
    y: f64,
    constant: f64,
    /// The most the equation may read at a point that counts as on the conic.
    slack: f64,
}

/// The most `(x/a)² ± (y/b)² − 1` may read for a point to be within
/// `tolerance` of the curve where it is zero, an ellipse of major semiaxis
/// `a` or a hyperbola that meets its x axis at `a`: its change over the
/// tolerance inward from the point `(a, 0)`, where it is least.
fn conic_slack(a: f64, tolerance: f64) -> f64 {
    tolerance * (2.0 * a - tolerance) / (a * a)
}

/// Whether the whole of `curve` passes `holds`, a test on a piece's rational
/// Bezier points in homogeneous form, their greatest weight 1, that is true
/// only where every point of the piece passes it.
///
/// A piece that fails while its ends pass is halved: a Bezier form closes on
/// its curve with the square of the piece's length.
fn follows(curve: &NurbsCurve, holds: impl Fn(&[[f64; 4]]) -> bool) -> bool {
    const HALVINGS: u32 = 10;
    let (d0, d1) = curve.domain();
    let mut cuts = vec![d0];
    cuts.extend(curve.knots().iter().copied().filter(|&k| k > d0 && k < d1));
    cuts.push(d1);
    for span in cuts.windows(2).filter(|w| w[0] < w[1]) {
        let mut pieces = vec![(span[0], span[1], 0)];
        while let Some((a, b, halvings)) = pieces.pop() {
            let Ok(mut points) = curve_bezier_between(curve, a, b) else {
                return false;
            };
            // The curve is the same whatever its weights are scaled by, and
            // their products must neither vanish nor overflow.
            let most = points.iter().fold(0.0_f64, |most, q| most.max(q[3].abs()));
            for c in points.iter_mut().flatten() {
                *c /= most;
            }
            let one_sign = points.iter().all(|q| q[3] > 0.0) || points.iter().all(|q| q[3] < 0.0);
            if one_sign && holds(&points) {
                continue;
            }
            let ends_hold = holds(&points[..1]) && holds(&points[points.len() - 1..]);
            if !ends_hold || halvings == HALVINGS {
                return false;
            }
            let mid = 0.5 * (a + b);
            pieces.push((a, mid, halvings + 1));
            pieces.push((mid, b, halvings + 1));
        }
    }
    true
}

/// `q` from `origin`, still times its weight.
fn weighted_offset(q: &[f64; 4], origin: Point3) -> Vec3 {
    Vec3::new(
        q[0] - q[3] * origin.x(),
        q[1] - q[3] * origin.y(),
        q[2] - q[3] * origin.z(),
    )
}

/// Whether each Bezier point lies within `tolerance` of the line, and so the
/// piece in their hull.
fn on_line(piece: &[[f64; 4]], origin: Point3, direction: Vec3, tolerance: f64) -> bool {
    piece.iter().all(|q| {
        let v = weighted_offset(q, origin);
        (v - direction * direction.dot(v)).length() <= tolerance * q[3].abs()
    })
}

/// Whether `curve` stays within `tolerance` of the conic: off its plane, and
/// off its equation by the share of the slack that leaves. The slack grows
/// no faster than the distance it stands for, so that share of it stands for
/// no more than that share of the tolerance.
///
/// Along a piece of degree `p` the equation times the squared weight is a
/// polynomial of degree `2p`. Where each of its Bernstein coefficients is at
/// most `slack` times that of the squared weight, so is the polynomial at
/// every parameter.
fn follows_conic(curve: &NurbsCurve, conic: &Conic, tolerance: f64) -> bool {
    let [x_axis, y_axis, normal] = conic.axes;
    follows(curve, |piece| {
        let local: Vec<[f64; 3]> = piece
            .iter()
            .map(|q| {
                let v = weighted_offset(q, conic.origin);
                [v.dot(x_axis), v.dot(y_axis), q[3]]
            })
            .collect();
        let off_plane = piece
            .iter()
            .map(|q| (weighted_offset(q, conic.origin).dot(normal) / q[3]).abs())
            .fold(0.0, f64::max);
        if off_plane > tolerance {
            return false;
        }
        let slack = if off_plane > 0.0 {
            conic.slack * (1.0 - (off_plane / tolerance).powi(2)).sqrt()
        } else {
            conic.slack
        };
        let row = binomials(piece.len() - 1);
        (0..2 * piece.len() - 1).all(|k| {
            let (mut equation, mut weight) = (0.0, 0.0);
            for i in (k + 1).saturating_sub(piece.len())..=k.min(piece.len() - 1) {
                let ([xi, yi, wi], [xj, yj, wj]) = (local[i], local[k - i]);
                let share = row[i] * row[k - i];
                let y_w = 0.5 * (yi * wj + yj * wi);
                equation += share
                    * (conic.xx * xi * xj
                        + conic.yy * yi * yj
                        + conic.y * y_w
                        + conic.constant * wi * wj);
                weight += share * wi * wj;
            }
            weight > 0.0 && equation.abs() <= slack * weight
        })
    })
}

/// Whether the whole of `curve` lies on the circle within `tolerance`.
fn follows_circle(
    curve: &NurbsCurve,
    (center, normal, radius): (Point3, Vec3, f64),
    tolerance: f64,
) -> bool {
    Frame3::from_normal(center, normal).is_ok_and(|frame| {
        follows_conic(
            curve,
            &Conic {
                origin: center,
                axes: [frame.x, frame.y, normal],
                xx: 1.0,
                yy: 1.0,
                y: 0.0,
                constant: -radius * radius,
                // The least change of the equation for a radius off by the
                // tolerance, which is inward.
                slack: tolerance * (2.0 * radius - tolerance),
            },
            tolerance,
        )
    })
}

/// The binomial coefficients of degree `n`.
fn binomials(n: usize) -> Vec<f64> {
    let mut row = vec![1.0];
    for k in 0..n {
        #[allow(clippy::cast_precision_loss)]
        let next = row[k] * (n - k) as f64 / (k + 1) as f64;
        row.push(next);
    }
    row
}

// ── Line recognition ──────────────────────────────────────────────────────────

/// Check if all sample points are collinear.
///
/// Fits a best-fit line through the first and last sample, then checks that
/// all points' perpendicular distance to that line is within `tolerance`.
fn try_recognize_line(samples: &[Point3], tolerance: f64) -> Option<(Point3, Vec3)> {
    if samples.len() < 2 {
        return None;
    }

    let p0 = samples[0];
    let p_last = *samples.last()?;

    let dir_vec = p_last - p0;
    let len = dir_vec.length();
    if len < 1e-15 {
        return None; // Degenerate — all points at the same location.
    }
    let direction = dir_vec.normalize().ok()?;

    // Check perpendicular distance of every sample from the line.
    for pt in samples {
        let v = *pt - p0;
        let proj = direction * direction.dot(v);
        let perp = (v - proj).length();
        if perp > tolerance {
            return None;
        }
    }

    Some((p0, direction))
}

// ── Circle recognition ────────────────────────────────────────────────────────

/// Check if all sample points lie on a circle.
///
/// Estimates the circle plane from the first three non-collinear samples,
/// projects all samples onto that plane, then finds the center via the
/// algebraic least-squares method. Checks both radial consistency and
/// coplanarity within `tolerance`.
fn try_recognize_circle(samples: &[Point3], tolerance: f64) -> Option<(Point3, Vec3, f64)> {
    if samples.len() < 3 {
        return None;
    }

    // ── Step 1: find a stable plane normal ────────────────────────────────────
    let p0 = samples[0];
    let mut normal: Option<Vec3> = None;
    'outer: for i in 1..samples.len() {
        let v1 = samples[i] - p0;
        for pt in samples.iter().skip(i + 1) {
            let v2 = *pt - p0;
            let n = v1.cross(v2);
            if n.length() > tolerance
                && let Ok(normalized) = n.normalize()
            {
                normal = Some(normalized);
                break 'outer;
            }
        }
    }
    let n = normal?;

    // ── Step 2: check all points are coplanar ─────────────────────────────────
    let d_plane = n.dot(Vec3::new(p0.x(), p0.y(), p0.z()));
    for pt in samples {
        let dist = n.dot(Vec3::new(pt.x(), pt.y(), pt.z())) - d_plane;
        if dist.abs() > tolerance {
            return None;
        }
    }

    // ── Step 3: build an orthonormal 2D basis in the plane ────────────────────
    // Use the first edge direction as u-axis.
    let u_raw = samples[1] - p0;
    let u_len = u_raw.length();
    if u_len < 1e-15 {
        return None;
    }
    let u_axis = (u_raw * (1.0 / u_len)).normalize().ok()?;
    let v_axis = n.cross(u_axis).normalize().ok()?;

    // Project all points to 2D.
    let pts2d: Vec<(f64, f64)> = samples
        .iter()
        .map(|pt| {
            let v = *pt - p0;
            (u_axis.dot(v), v_axis.dot(v))
        })
        .collect();

    // ── Step 4: fit a circle to the 2D points ────────────────────────────────
    // Algebraic method: each pair (p0, pi) eliminates R² giving
    //   2*(xi - x0)*cx + 2*(yi - y0)*cy = xi² + yi² - x0² - y0²
    let sq2 = |(x, y): (f64, f64)| x * x + y * y;
    let (x0, y0) = pts2d[0];
    let sq0 = sq2(pts2d[0]);

    let mut ata = [[0.0_f64; 2]; 2];
    let mut atb = [0.0_f64; 2];

    for &(xi, yi) in pts2d.iter().skip(1) {
        let a = [2.0 * (xi - x0), 2.0 * (yi - y0)];
        let b = sq2((xi, yi)) - sq0;
        for r in 0..2 {
            for c in 0..2 {
                ata[r][c] += a[r] * a[c];
            }
            atb[r] += a[r] * b;
        }
    }

    // Solve 2×2 system.
    let det = ata[0][0] * ata[1][1] - ata[0][1] * ata[1][0];
    if det.abs() < 1e-30 {
        return None; // Degenerate — points might be collinear.
    }
    let inv = 1.0 / det;
    let cx_2d = (atb[0] * ata[1][1] - atb[1] * ata[0][1]) * inv;
    let cy_2d = (ata[0][0] * atb[1] - ata[1][0] * atb[0]) * inv;

    // Convert 2D center back to 3D.
    let center = p0 + u_axis * cx_2d + v_axis * cy_2d;

    // ── Step 5: check all points are equidistant from center ─────────────────
    let radii: Vec<f64> = samples
        .iter()
        .map(|pt| {
            Vec3::new(
                pt.x() - center.x(),
                pt.y() - center.y(),
                pt.z() - center.z(),
            )
            .length()
        })
        .collect();

    let sum: f64 = radii.iter().sum();
    #[allow(clippy::cast_precision_loss)]
    let mean_radius = sum / radii.len() as f64;

    if mean_radius < tolerance {
        return None; // Degenerate — all points at the center.
    }

    let max_dev = radii
        .iter()
        .map(|r| (r - mean_radius).abs())
        .fold(0.0_f64, f64::max);

    if max_dev > tolerance {
        return None;
    }

    // Ensure the normal points in a consistent direction (positive z-component
    // if possible, otherwise leave as-is).
    Some((center, n, mean_radius))
}

// ── Ellipse recognition ──────────────────────────────────────────────────────

/// Check if all sample points lie on an ellipse.
///
/// 1. Find a stable plane normal (same as `try_recognize_circle`).
/// 2. Require coplanarity within `tolerance`.
/// 3. Project to 2D using the plane's `(u_seed, v_seed)` basis.
/// 4. Solve the algebraic conic fit `A·x² + B·xy + C·y² + D·x + E·y = 1`
///    (5 unknowns, ≥5 samples) via least-squares normal equations.
/// 5. Recover canonical `(center, axes, semi_major, semi_minor)` from
///    the conic coefficients.
/// 6. Verify all samples satisfy `(local_x/a)² + (local_y/b)² = 1`
///    within `tolerance`.
///
/// This direct algebraic fit avoids the bias of using the sample
/// centroid as a center estimate — which is incorrect when samples
/// aren't uniformly-in-angle on the ellipse (e.g., NURBS-uniform
/// parameter sampling, which is what `recognize_curve` provides).
fn try_recognize_ellipse(
    samples: &[Point3],
    tolerance: f64,
) -> Option<(Point3, Vec3, Vec3, f64, f64)> {
    if samples.len() < 5 {
        return None;
    }

    // ── Step 1-2: plane + coplanarity ────────────────────────────────────────
    let p0 = samples[0];
    let mut normal: Option<Vec3> = None;
    'outer: for i in 1..samples.len() {
        let v1 = samples[i] - p0;
        for pt in samples.iter().skip(i + 1) {
            let v2 = *pt - p0;
            let n = v1.cross(v2);
            if n.length() > tolerance
                && let Ok(normalized) = n.normalize()
            {
                normal = Some(normalized);
                break 'outer;
            }
        }
    }
    let n = normal?;

    let d_plane = n.dot(Vec3::new(p0.x(), p0.y(), p0.z()));
    for pt in samples {
        let dist = n.dot(Vec3::new(pt.x(), pt.y(), pt.z())) - d_plane;
        if dist.abs() > tolerance {
            return None;
        }
    }

    // ── Step 3: project to 2D, shifting origin to the sample
    //    centroid. This centroid is NOT necessarily the ellipse
    //    center (sampling may be non-uniform-in-angle), but it
    //    moves all samples far from the 2D origin so the F=-1
    //    normalization in step 4 doesn't degenerate. (If we used
    //    p0 as the origin, p0 is on the ellipse so F=0 and the
    //    A·x² + … = 1 fit can't represent the conic.) ──────────────
    let u_seed = (samples[1] - p0).normalize().ok()?;
    let v_seed = n.cross(u_seed).normalize().ok()?;

    let raw_pts2d: Vec<(f64, f64)> = samples
        .iter()
        .map(|pt| {
            let v = *pt - p0;
            (u_seed.dot(v), v_seed.dot(v))
        })
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let n_f = raw_pts2d.len() as f64;
    let shift_x = raw_pts2d.iter().map(|p| p.0).sum::<f64>() / n_f;
    let shift_y = raw_pts2d.iter().map(|p| p.1).sum::<f64>() / n_f;
    let pts2d: Vec<(f64, f64)> = raw_pts2d
        .iter()
        .map(|&(x, y)| (x - shift_x, y - shift_y))
        .collect();

    // ── Step 4: algebraic conic fit (least-squares) ──────────────────────────
    // Solve A·x² + B·xy + C·y² + D·x + E·y = 1 via normal equations.
    // 5×5 symmetric system M·θ = b where θ = [A, B, C, D, E]ᵀ.
    let mut mat = [[0.0_f64; 5]; 5];
    let mut rhs = [0.0_f64; 5];
    for &(x, y) in &pts2d {
        let row = [x * x, x * y, y * y, x, y];
        for i in 0..5 {
            for j in 0..5 {
                mat[i][j] += row[i] * row[j];
            }
            rhs[i] += row[i];
        }
    }
    let theta = solve_5x5(&mat, &rhs)?;
    let (a_c, b_c, c_c, d_c, e_c) = (theta[0], theta[1], theta[2], theta[3], theta[4]);

    // For an ellipse: B² < 4AC.
    if scaled_discriminant([a_c, b_c, c_c], &pts2d) >= -PARABOLIC {
        return None; // Not an ellipse (could be parabola/hyperbola/degenerate).
    }

    // ── Step 5: recover canonical form ───────────────────────────────────────
    // Center: solve [2A B; B 2C] [cx; cy] = -[D; E].
    let m_det = 4.0 * a_c * c_c - b_c * b_c;
    if m_det.abs() < 1e-30 {
        return None;
    }
    let cx_2d = (-2.0 * c_c * d_c + b_c * e_c) / m_det;
    let cy_2d = (b_c * d_c - 2.0 * a_c * e_c) / m_det;

    // Translate to center: A·u² + B·uv + C·v² = K where
    // K = 1 - (A·cx² + B·cx·cy + C·cy² + D·cx + E·cy).
    let k = 1.0
        - (a_c * cx_2d * cx_2d
            + b_c * cx_2d * cy_2d
            + c_c * cy_2d * cy_2d
            + d_c * cx_2d
            + e_c * cy_2d);
    if k <= 0.0 {
        return None;
    }

    // Eigendecompose [A B/2; B/2 C] / K to get principal axes and
    // semi-axis lengths. λ_max = 1/semi_minor², λ_min = 1/semi_major².
    let aa = a_c / k;
    let bb = b_c / k;
    let cc = c_c / k;
    let trace_half = 0.5 * (aa + cc);
    let diff_half = 0.5 * (aa - cc);
    let radical = diff_half.hypot(0.5 * bb);
    let lambda1 = trace_half + radical;
    let lambda2 = trace_half - radical;
    if lambda1 <= 0.0 || lambda2 <= 0.0 {
        return None;
    }
    // Smaller eigenvalue → larger semi-axis (semi_major).
    let semi_major = 1.0 / lambda2.sqrt();
    let semi_minor = 1.0 / lambda1.sqrt();

    // Major axis = eigenvector for the SMALLER eigenvalue (since
    // λ_min = 1/semi_major²). The standard formula
    //   2θ = atan2(B, A − C)
    // gives the eigenvector for the LARGER eigenvalue (semi-minor
    // direction); we add π/2 to rotate to the major-axis direction.
    let theta_axis = 0.5 * bb.atan2(aa - cc) + std::f64::consts::FRAC_PI_2;
    let (sin_t, cos_t) = theta_axis.sin_cos();
    let u_local = (cos_t, sin_t);

    // ── Step 6: verify residual against the implicit equation ────────────────
    for &(x, y) in &pts2d {
        let dx = x - cx_2d;
        let dy = y - cy_2d;
        let lu = dx * u_local.0 + dy * u_local.1;
        let lv = -dx * u_local.1 + dy * u_local.0;
        let resid = (lu / semi_major).hypot(lv / semi_minor) - 1.0;
        if resid.abs() > tolerance {
            return None;
        }
    }

    // ── Convert center + axes back to 3D ─────────────────────────────────────
    // cx_2d/cy_2d are in the SHIFTED coords; add back the shift to
    // get coords in the (u_seed, v_seed) basis with origin p0.
    let center = p0 + u_seed * (cx_2d + shift_x) + v_seed * (cy_2d + shift_y);
    let u_axis_3d = (u_seed * u_local.0 + v_seed * u_local.1).normalize().ok()?;

    Some((center, n, u_axis_3d, semi_major, semi_minor))
}

// ── Hyperbola recognition ────────────────────────────────────────────────────

/// Check if all sample points lie on a hyperbolic arc.
///
/// Same algebraic conic fit as `try_recognize_ellipse`, but with
/// `B² − 4AC > 0` (hyperbolic discriminant) and a different canonical-
/// form recovery: after centering, the 2×2 quadratic form has one
/// positive and one negative eigenvalue. The semi-major (real) axis is
/// along the positive-eigenvalue eigenvector; semi-minor is the
/// imaginary axis along the negative-eigenvalue direction. Verification
/// uses the implicit equation `(local_x/a)² − (local_y/b)² = 1`.
fn try_recognize_hyperbola(
    samples: &[Point3],
    tolerance: f64,
) -> Option<(Point3, Vec3, Vec3, f64, f64)> {
    if samples.len() < 5 {
        return None;
    }

    // ── Step 1-2: plane + coplanarity (same as ellipse) ─────────────────────
    let p0 = samples[0];
    let mut normal: Option<Vec3> = None;
    'outer: for i in 1..samples.len() {
        let v1 = samples[i] - p0;
        for pt in samples.iter().skip(i + 1) {
            let v2 = *pt - p0;
            let n = v1.cross(v2);
            if n.length() > tolerance
                && let Ok(normalized) = n.normalize()
            {
                normal = Some(normalized);
                break 'outer;
            }
        }
    }
    let n = normal?;
    let d_plane = n.dot(Vec3::new(p0.x(), p0.y(), p0.z()));
    for pt in samples {
        let dist = n.dot(Vec3::new(pt.x(), pt.y(), pt.z())) - d_plane;
        if dist.abs() > tolerance {
            return None;
        }
    }

    // ── Step 3: project to 2D, shift origin to centroid ──────────────────────
    let u_seed = (samples[1] - p0).normalize().ok()?;
    let v_seed = n.cross(u_seed).normalize().ok()?;
    let raw_pts2d: Vec<(f64, f64)> = samples
        .iter()
        .map(|pt| {
            let v = *pt - p0;
            (u_seed.dot(v), v_seed.dot(v))
        })
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let n_f = raw_pts2d.len() as f64;
    let shift_x = raw_pts2d.iter().map(|p| p.0).sum::<f64>() / n_f;
    let shift_y = raw_pts2d.iter().map(|p| p.1).sum::<f64>() / n_f;
    let pts2d: Vec<(f64, f64)> = raw_pts2d
        .iter()
        .map(|&(x, y)| (x - shift_x, y - shift_y))
        .collect();

    // ── Step 4: algebraic conic fit ──────────────────────────────────────────
    let mut mat = [[0.0_f64; 5]; 5];
    let mut rhs = [0.0_f64; 5];
    for &(x, y) in &pts2d {
        let row = [x * x, x * y, y * y, x, y];
        for i in 0..5 {
            for j in 0..5 {
                mat[i][j] += row[i] * row[j];
            }
            rhs[i] += row[i];
        }
    }
    let theta = solve_5x5(&mat, &rhs)?;
    let (a_c, b_c, c_c, d_c, e_c) = (theta[0], theta[1], theta[2], theta[3], theta[4]);

    // For a hyperbola: B² − 4AC > 0.
    if scaled_discriminant([a_c, b_c, c_c], &pts2d) <= PARABOLIC {
        return None;
    }

    // ── Step 5: recover center (same formula as ellipse) ─────────────────────
    let m_det = 4.0 * a_c * c_c - b_c * b_c;
    if m_det.abs() < 1e-30 {
        return None;
    }
    let cx_2d = (-2.0 * c_c * d_c + b_c * e_c) / m_det;
    let cy_2d = (b_c * d_c - 2.0 * a_c * e_c) / m_det;

    // K = 1 - (A·cx² + B·cx·cy + C·cy² + D·cx + E·cy).
    let k = 1.0
        - (a_c * cx_2d * cx_2d
            + b_c * cx_2d * cy_2d
            + c_c * cy_2d * cy_2d
            + d_c * cx_2d
            + e_c * cy_2d);
    if k.abs() < 1e-30 {
        return None;
    }

    // ── Step 6: eigendecompose [A B/2; B/2 C] / K. For a hyperbola
    //    the two eigenvalues have OPPOSITE signs. The positive
    //    eigenvalue corresponds to the real (semi-major) axis;
    //    negative corresponds to imaginary (semi-minor). ──────────────────────
    let aa = a_c / k;
    let bb = b_c / k;
    let cc = c_c / k;
    let trace_half = 0.5 * (aa + cc);
    let diff_half = 0.5 * (aa - cc);
    let radical = diff_half.hypot(0.5 * bb);
    let lambda_pos = trace_half + radical;
    let lambda_neg = trace_half - radical;
    if lambda_pos <= 0.0 || lambda_neg >= 0.0 {
        // Both eigenvalues same sign → not a hyperbola in this
        // normalization. Could happen if K has the wrong sign;
        // reject conservatively.
        return None;
    }
    let semi_major = 1.0 / lambda_pos.sqrt();
    let semi_minor = 1.0 / (-lambda_neg).sqrt();

    // Major-axis direction = eigenvector for the LARGER (positive)
    // eigenvalue. The standard formula 2θ = atan2(B, A−C) gives this
    // eigenvector directly (no π/2 rotation needed, unlike ellipse
    // where we wanted the SMALLER eigenvalue's direction).
    let theta_axis = 0.5 * bb.atan2(aa - cc);
    let (sin_t, cos_t) = theta_axis.sin_cos();
    let u_local = (cos_t, sin_t);

    // ── Step 7: verify residual against (lu/a)² − (lv/b)² = 1 ────────────────
    for &(x, y) in &pts2d {
        let dx = x - cx_2d;
        let dy = y - cy_2d;
        let lu = dx * u_local.0 + dy * u_local.1;
        let lv = -dx * u_local.1 + dy * u_local.0;
        let lhs = (lu / semi_major).powi(2) - (lv / semi_minor).powi(2);
        if (lhs - 1.0).abs() > tolerance {
            return None;
        }
    }

    let center = p0 + u_seed * (cx_2d + shift_x) + v_seed * (cy_2d + shift_y);
    let u_axis_3d = (u_seed * u_local.0 + v_seed * u_local.1).normalize().ok()?;

    Some((center, n, u_axis_3d, semi_major, semi_minor))
}

// ── Parabola recognition ─────────────────────────────────────────────────────

/// Check if all sample points lie on a parabolic arc.
///
/// Same algebraic conic-fit pipeline as ellipse/hyperbola, but with
/// `B² − 4AC ≈ 0` (parabolic discriminant). Recovery of the canonical
/// `(vertex, axis_dir, focal_length)` requires more work than for the
/// other conics because a parabola has NO center:
///
/// 1. Fit conic, verify discriminant is near zero.
/// 2. The 2×2 quadratic form `Q = [A B/2; B/2 C]` has rank 1 with
///    eigenvalues `(0, A+C)`. The eigenvector for the zero eigenvalue
///    is the parabola's axis direction.
/// 3. Rotate coords so the axis is aligned with y. The conic becomes
///    `A'·x'² + D'·x' + E'·y' + F' = 0` (the y'² and x'·y' terms vanish).
/// 4. Complete the square in x' to get canonical form
///    `(x' − xv)² = (4f) · (y' − yv)` where the vertex is at
///    `(xv, yv)` and `f = −E' / (4·A')` is the focal length. (Both
///    `A'` and `E'` are post-fit coefficients in the F=−1
///    normalization; the absolute value is taken so `f > 0` and the
///    parabola opening direction is encoded in `axis_dir`'s sign
///    instead.)
fn try_recognize_parabola(samples: &[Point3], tolerance: f64) -> Option<(Point3, Vec3, Vec3, f64)> {
    if samples.len() < 5 {
        return None;
    }

    // Plane + coplanarity check (same as ellipse).
    let p0 = samples[0];
    let mut normal: Option<Vec3> = None;
    'outer: for i in 1..samples.len() {
        let v1 = samples[i] - p0;
        for pt in samples.iter().skip(i + 1) {
            let v2 = *pt - p0;
            let n = v1.cross(v2);
            if n.length() > tolerance
                && let Ok(normalized) = n.normalize()
            {
                normal = Some(normalized);
                break 'outer;
            }
        }
    }
    let n = normal?;
    let d_plane = n.dot(Vec3::new(p0.x(), p0.y(), p0.z()));
    for pt in samples {
        let dist = n.dot(Vec3::new(pt.x(), pt.y(), pt.z())) - d_plane;
        if dist.abs() > tolerance {
            return None;
        }
    }

    let u_seed = (samples[1] - p0).normalize().ok()?;
    let v_seed = n.cross(u_seed).normalize().ok()?;
    let raw_pts2d: Vec<(f64, f64)> = samples
        .iter()
        .map(|pt| {
            let v = *pt - p0;
            (u_seed.dot(v), v_seed.dot(v))
        })
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let n_f = raw_pts2d.len() as f64;
    let shift_x = raw_pts2d.iter().map(|p| p.0).sum::<f64>() / n_f;
    let shift_y = raw_pts2d.iter().map(|p| p.1).sum::<f64>() / n_f;
    let pts2d: Vec<(f64, f64)> = raw_pts2d
        .iter()
        .map(|&(x, y)| (x - shift_x, y - shift_y))
        .collect();

    // Algebraic conic fit.
    let mut mat = [[0.0_f64; 5]; 5];
    let mut rhs = [0.0_f64; 5];
    for &(x, y) in &pts2d {
        let row = [x * x, x * y, y * y, x, y];
        for i in 0..5 {
            for j in 0..5 {
                mat[i][j] += row[i] * row[j];
            }
            rhs[i] += row[i];
        }
    }
    let theta = solve_5x5(&mat, &rhs)?;
    let (a_c, b_c, c_c) = (theta[0], theta[1], theta[2]);
    // d_c, e_c (linear terms) aren't needed once we rotate into the
    // axis-aligned frame and refit there.

    // Parabola: B² − 4AC ≈ 0.
    if scaled_discriminant([a_c, b_c, c_c], &pts2d).abs() > PARABOLIC {
        return None;
    }

    // Eigenvector for the zero eigenvalue of Q = [A B/2; B/2 C].
    // For B²−4AC = 0, the larger eigenvalue is A + C (assuming both
    // A, C have the same sign or one is zero), and the zero
    // eigenvector is perpendicular to the (cos θ, sin θ) where
    // tan(θ) corresponds to the non-zero eigenvalue.
    //
    // Robust computation: the zero-eigenvector direction is
    // proportional to (B, −2A) (orthogonal to (2A, B), which is
    // the row of Q). Equivalently, it's `(−2C, B)` from the second
    // row. Normalize to get the parabola axis direction.
    let axis_2d = {
        let v1 = (b_c, -2.0 * a_c);
        let v2 = (-2.0 * c_c, b_c);
        let len1 = (v1.0 * v1.0 + v1.1 * v1.1).sqrt();
        let len2 = (v2.0 * v2.0 + v2.1 * v2.1).sqrt();
        // Prefer the larger-magnitude vector for numerical stability.
        let (vx, vy, len) = if len1 >= len2 {
            (v1.0, v1.1, len1)
        } else {
            (v2.0, v2.1, len2)
        };
        if len < 1e-30 {
            return None;
        }
        (vx / len, vy / len)
    };
    // Perpendicular (in-plane) direction to axis.
    let perp_2d = (-axis_2d.1, axis_2d.0);

    // Rotate samples so the parabola axis is aligned with the y'
    // direction. In rotated coords the conic should be
    //   A' · x'² + D' · x' + E' · y' = 1  (B' = 0, C' = 0).
    // Refit via 3×3 normal equations to recover A', D', E'.
    let mut mat3 = [[0.0_f64; 3]; 3];
    let mut rhs3 = [0.0_f64; 3];
    for &(x, y) in &pts2d {
        let xp = perp_2d.0 * x + perp_2d.1 * y;
        let yp = axis_2d.0 * x + axis_2d.1 * y;
        let row = [xp * xp, xp, yp];
        for i in 0..3 {
            for j in 0..3 {
                mat3[i][j] += row[i] * row[j];
            }
            rhs3[i] += row[i];
        }
    }
    // Reuse the recognize_surface 3×3 Cramer solver instead of
    // duplicating logic.
    let sol = super::recognize_surface::solve_3x3(mat3, rhs3)?;
    let a_p = sol[0];
    let d_p = sol[1];
    let e_p = sol[2];

    if a_p.abs() < 1e-30 || e_p.abs() < 1e-30 {
        return None;
    }

    // Vertex in rotated/shifted coords: complete the square in xp:
    //   A·(xp + D/(2A))² = 1 + D²/(4A) − E·yp
    //   Let xpv = -D/(2A), ypv = (1 + D²/(4A))/E. Then at vertex:
    //   xp = xpv, yp = ypv.
    let xpv = -d_p / (2.0 * a_p);
    let ypv = (1.0 + d_p * d_p / (4.0 * a_p)) / e_p;

    // Focal length: from canonical (xp − xpv)² = -E/A · (yp − ypv)
    //              = 4f · (yp − ypv) ⇒ f = -E / (4A).
    // Use the absolute value (parabola direction encoded in axis sign).
    let focal_length = (-e_p / (4.0 * a_p)).abs();
    if focal_length < tolerance {
        return None;
    }

    // Verify residuals in rotated coords: each sample should satisfy
    // A·xp² + D·xp + E·yp = 1 within tolerance.
    for &(x, y) in &pts2d {
        let xp = perp_2d.0 * x + perp_2d.1 * y;
        let yp = axis_2d.0 * x + axis_2d.1 * y;
        let lhs = a_p * xp * xp + d_p * xp + e_p * yp;
        if (lhs - 1.0).abs() > tolerance {
            return None;
        }
    }

    // Translate vertex back from rotated/shifted to (u_seed, v_seed)
    // 2D coords. (xpv, ypv) are in the rotated frame whose basis is
    // (perp_2d, axis_2d).
    let vx = perp_2d.0 * xpv + axis_2d.0 * ypv + shift_x;
    let vy = perp_2d.1 * xpv + axis_2d.1 * ypv + shift_y;
    let vertex = p0 + u_seed * vx + v_seed * vy;

    // Axis direction in 3D: project axis_2d through (u_seed, v_seed).
    // Sign: choose so axis_dir points INTO the parabola (toward
    // increasing yp from the vertex). If E > 0 in the canonical
    // x'² = -E/A · y' form, the parabola opens in the −y' direction
    // (negative axis_2d). If E < 0, opens in +y'. Use sign of -e_p/a_p.
    let opening_sign = (-e_p / a_p).signum();
    let axis_dir = (u_seed * axis_2d.0 + v_seed * axis_2d.1).normalize().ok()?;
    let axis_dir = axis_dir * opening_sign;

    Some((vertex, n, axis_dir, focal_length))
}

/// The [`scaled_discriminant`] within which a conic counts as a parabola.
/// Rounding in the fit of a parabola's arc twenty focal lengths out reads a
/// few 1e-5, and an ellipse's or hyperbola's arc about `36 (b/a)²` or more.
const PARABOLIC: f64 = 1e-4;

/// `B² − 4AC` of the conic `A·x² + B·xy + C·y² + D·x + E·y = 1` fitted to
/// `points`, which lie about their centroid, as it reads once they are scaled
/// to lie within 1 of it. Unscaled it falls with the fourth power of the
/// curve's size.
fn scaled_discriminant([a, b, c]: [f64; 3], points: &[(f64, f64)]) -> f64 {
    let reach = points.iter().fold(0.0_f64, |r, &(x, y)| r.max(x.hypot(y)));
    (b * b - 4.0 * a * c) * reach.powi(4)
}

/// Solve a 5×5 linear system via Gaussian elimination with partial
/// pivoting. Returns `None` if the matrix is singular.
fn solve_5x5(mat: &[[f64; 5]; 5], rhs: &[f64; 5]) -> Option<[f64; 5]> {
    let mut m = *mat;
    let mut b = *rhs;
    for i in 0..5 {
        // Partial pivot.
        let mut max_row = i;
        let mut max_val = m[i][i].abs();
        for k in (i + 1)..5 {
            if m[k][i].abs() > max_val {
                max_val = m[k][i].abs();
                max_row = k;
            }
        }
        if max_val < 1e-30 {
            return None;
        }
        if max_row != i {
            m.swap(i, max_row);
            b.swap(i, max_row);
        }
        // Eliminate below.
        for k in (i + 1)..5 {
            let factor = m[k][i] / m[i][i];
            for j in i..5 {
                m[k][j] -= factor * m[i][j];
            }
            b[k] -= factor * b[i];
        }
    }
    // Back substitute.
    let mut x = [0.0_f64; 5];
    for i in (0..5).rev() {
        let mut sum = b[i];
        for j in (i + 1)..5 {
            sum -= m[i][j] * x[j];
        }
        x[i] = sum / m[i][i];
    }
    Some(x)
}

// ── Lightweight detection ────────────────────────────────────────────────────

/// Detected geometric kind of a NURBS curve (without recovering full analytic
/// parameters). Cheaper than [`recognize_curve`] when you only need a type tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectedCurveKind {
    /// A non-rational degree-1 curve whose control points are collinear.
    Line,
    /// A rational curve of degree ≥ 2 that lies on one circle.
    Circle,
    /// Generic B-spline curve.
    BSpline,
}

impl DetectedCurveKind {
    /// Returns the lowercase string tag for this curve kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Line => "line",
            Self::Circle => "circle",
            Self::BSpline => "bspline",
        }
    }
}

/// Detect the geometric kind of a NURBS curve.
///
/// A lightweight classifier: degree/rationality gates, then a least-squares
/// circle fit over 16 samples, proved along the whole curve. It does **not**
/// recover analytic parameters: use [`recognize_curve`] for that.
///
/// The fit recovers the true center from any 3+ samples, so a partial arc is
/// classified as [`DetectedCurveKind::Circle`] just like a full circle. A
/// sample-centroid estimate only lands on the center for a full,
/// uniformly-sampled circle — which is why arcs previously fell through to
/// [`DetectedCurveKind::BSpline`].
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn detect_curve_kind(curve: &NurbsCurve) -> DetectedCurveKind {
    const N_SAMPLES: usize = 16;

    // A polyline lies in the hull of its corners.
    if curve.degree() < 2 && !curve.is_rational() {
        let corners = curve.control_points();
        let straight = corners.len() < 3
            || try_recognize_line(corners, sample_extent(corners) * 1e-4).is_some();
        return if straight {
            DetectedCurveKind::Line
        } else {
            DetectedCurveKind::BSpline
        };
    }

    // Non-rational degree-2+ curves cannot represent conics.
    if !curve.is_rational() {
        return DetectedCurveKind::BSpline;
    }

    let (u_min, u_max) = curve.domain();
    let samples: Vec<Point3> = (0..N_SAMPLES)
        .map(|i| {
            let t = u_min + (u_max - u_min) * (i as f64) / ((N_SAMPLES - 1) as f64);
            curve.evaluate(t)
        })
        .collect();

    // Relative tolerance keyed to the sample extent keeps the test
    // scale-invariant (a 0.01% deviation budget).
    let tol = sample_extent(&samples) * 1e-4;
    if tol < f64::EPSILON {
        return DetectedCurveKind::BSpline;
    }

    if try_recognize_circle(&samples, tol).is_some_and(|circle| follows_circle(curve, circle, tol))
    {
        DetectedCurveKind::Circle
    } else {
        DetectedCurveKind::BSpline
    }
}

/// Largest extent of a point set along any coordinate axis — a scale estimate
/// for relative tolerances.
fn sample_extent(samples: &[Point3]) -> f64 {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in samples {
        for (k, c) in [p.x(), p.y(), p.z()].into_iter().enumerate() {
            lo[k] = lo[k].min(c);
            hi[k] = hi[k].max(c);
        }
    }
    (0..3).map(|k| hi[k] - lo[k]).fold(0.0_f64, f64::max)
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use std::f64::consts::TAU;

    use brepkit_math::curves::{Circle3D, Ellipse3D, Hyperbola3D, Parabola3D};
    use brepkit_math::nurbs::curve::NurbsCurve;
    use brepkit_math::vec::{Point3, Vec3};

    use super::*;
    use crate::convert::curve_to_nurbs::{circle_to_nurbs, ellipse_to_nurbs, line_to_nurbs};
    use brepkit_math::madd::Madd;

    fn origin() -> Point3 {
        Point3::new(0.0, 0.0, 0.0)
    }

    fn z_axis() -> Vec3 {
        Vec3::new(0.0, 0.0, 1.0)
    }

    // ── line round-trip ──────────────────────────────────────────────────────

    #[test]
    fn recognize_line_round_trip() {
        let start = Point3::new(0.0, 0.0, 0.0);
        let end = Point3::new(3.0, 4.0, 0.0);
        let nurbs = line_to_nurbs(start, end).unwrap();

        match recognize_curve(&nurbs, 1e-10) {
            RecognizedCurve::Line { origin, direction } => {
                // Direction should be unit-length.
                assert!((direction.length() - 1.0).abs() < 1e-10);
                // Origin should lie on the original segment.
                let v = origin - start;
                let proj = direction.dot(v);
                let perp = (v - direction * proj).length();
                assert!(perp < 1e-10, "origin not on original line: {perp}");
            }
            other => panic!("expected Line, got {other:?}"),
        }
    }

    // ── circle round-trip ────────────────────────────────────────────────────

    #[test]
    fn recognize_circle_full_round_trip() {
        let circle = Circle3D::new(Point3::new(1.0, 2.0, 3.0), z_axis(), 5.0).unwrap();
        let nurbs = circle_to_nurbs(&circle, 0.0, TAU).unwrap();

        match recognize_curve(&nurbs, 1e-6) {
            RecognizedCurve::Circle {
                center,
                normal,
                radius,
            } => {
                let dist = Vec3::new(center.x() - 1.0, center.y() - 2.0, center.z() - 3.0).length();
                assert!(dist < 1e-5, "center error {dist}");
                assert!(
                    (radius - 5.0).abs() < 1e-5,
                    "radius error {}",
                    (radius - 5.0).abs()
                );
                // Normal should be parallel (or anti-parallel) to z-axis.
                let cos_angle = normal.dot(z_axis()).abs();
                assert!(cos_angle > 0.999, "normal not aligned: {cos_angle}");
            }
            other => panic!("expected Circle, got {other:?}"),
        }
    }

    #[test]
    fn recognize_circle_quarter_arc() {
        let circle = Circle3D::new(origin(), z_axis(), 3.0).unwrap();
        let nurbs = circle_to_nurbs(&circle, 0.0, TAU * 0.25).unwrap();

        match recognize_curve(&nurbs, 1e-6) {
            RecognizedCurve::Circle { center, radius, .. } => {
                let dist = Vec3::new(center.x(), center.y(), center.z()).length();
                assert!(dist < 1e-5, "center not at origin: {dist}");
                assert!((radius - 3.0).abs() < 1e-5, "radius {radius}");
            }
            other => panic!("expected Circle, got {other:?}"),
        }
    }

    // ── detect_curve_kind (coarse classifier behind getEdgeCurveType) ─────────

    #[test]
    fn detect_full_circle_is_circle() {
        let circle = Circle3D::new(Point3::new(1.0, 2.0, 3.0), z_axis(), 5.0).unwrap();
        let nurbs = circle_to_nurbs(&circle, 0.0, TAU).unwrap();
        assert_eq!(detect_curve_kind(&nurbs), DetectedCurveKind::Circle);
    }

    #[test]
    fn detect_quarter_arc_is_circle() {
        // Regression for #816: a partial arc must report CIRCLE, not BSPLINE.
        // The sample centroid sits inside the arc, far from the true center —
        // the case the old equidistant-from-centroid heuristic mis-classified.
        let circle = Circle3D::new(origin(), z_axis(), 3.0).unwrap();
        let nurbs = circle_to_nurbs(&circle, 0.0, TAU * 0.25).unwrap();
        assert_eq!(detect_curve_kind(&nurbs), DetectedCurveKind::Circle);
    }

    #[test]
    fn detect_short_offset_arc_is_circle() {
        // A 30° arc on a large circle far from the origin — maximally adversarial
        // for a centroid-based center estimate.
        let circle = Circle3D::new(Point3::new(100.0, 0.0, 0.0), z_axis(), 50.0).unwrap();
        let nurbs = circle_to_nurbs(&circle, 0.0, TAU / 12.0).unwrap();
        assert_eq!(detect_curve_kind(&nurbs), DetectedCurveKind::Circle);
    }

    #[test]
    fn detect_ellipse_arc_is_bspline() {
        let ellipse = Ellipse3D::new(origin(), z_axis(), 5.0, 2.0).unwrap();
        let nurbs = ellipse_to_nurbs(&ellipse, 0.0, TAU * 0.25).unwrap();
        assert_eq!(detect_curve_kind(&nurbs), DetectedCurveKind::BSpline);
    }

    #[test]
    fn detect_line_is_line() {
        let nurbs = line_to_nurbs(origin(), Point3::new(3.0, 4.0, 0.0)).unwrap();
        assert_eq!(detect_curve_kind(&nurbs), DetectedCurveKind::Line);
    }

    #[test]
    fn detect_polyline_is_line_only_where_its_corners_are_collinear() {
        let polyline = |y: f64| {
            NurbsCurve::new(
                1,
                vec![0.0, 0.0, 0.5, 1.0, 1.0],
                vec![
                    origin(),
                    Point3::new(1.0, y, 0.0),
                    Point3::new(3.0, 0.0, 0.0),
                ],
                vec![1.0; 3],
            )
            .unwrap()
        };
        assert_eq!(detect_curve_kind(&polyline(0.0)), DetectedCurveKind::Line);
        assert_eq!(
            detect_curve_kind(&polyline(1.0)),
            DetectedCurveKind::BSpline
        );
    }

    /// Two quarter arcs whose middle span, in the last 64th of the domain,
    /// leaves their circle.
    #[test]
    fn detect_arcs_with_a_hump_between_two_samples_is_no_circle() {
        let w = std::f64::consts::FRAC_1_SQRT_2;
        let arcs = |hump: f64| {
            let k = 1.0 - 1.0 / 64.0;
            NurbsCurve::new(
                2,
                vec![0.0, 0.0, 0.0, k, k, 1.0, 1.0, 1.0],
                vec![
                    Point3::new(1.0, 0.0, 0.0),
                    Point3::new(1.0, 1.0, 0.0),
                    Point3::new(0.0, 1.0, 0.0),
                    Point3::new(-1.0, 1.0 + hump, 0.0),
                    Point3::new(-1.0, 0.0, 0.0),
                ],
                vec![1.0, w, 1.0, w, 1.0],
            )
            .unwrap()
        };
        assert_eq!(detect_curve_kind(&arcs(0.0)), DetectedCurveKind::Circle);
        assert_eq!(detect_curve_kind(&arcs(0.5)), DetectedCurveKind::BSpline);
    }

    // ── not-recognized ───────────────────────────────────────────────────────

    #[test]
    fn line_is_not_recognized_as_circle() {
        let nurbs = line_to_nurbs(Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)).unwrap();
        // A line should be recognized as a Line, not a Circle.
        assert!(matches!(
            recognize_curve(&nurbs, 1e-6),
            RecognizedCurve::Line { .. }
        ));
    }

    // ── ellipse round-trip ───────────────────────────────────────────────────

    #[test]
    fn recognize_full_ellipse_round_trip() {
        // Build a NURBS for a full ellipse, recognize it, and verify
        // semi-axes / center / normal match within tolerance.
        let center = Point3::new(2.0, -1.0, 5.0);
        let normal = Vec3::new(0.0, 0.0, 1.0);
        let a = 3.0_f64;
        let b = 1.5_f64;
        let ellipse = Ellipse3D::new(center, normal, a, b).unwrap();
        let nurbs = ellipse_to_nurbs(&ellipse, 0.0, TAU).unwrap();

        match recognize_curve(&nurbs, 1e-5) {
            RecognizedCurve::Ellipse {
                center: c,
                normal: n,
                semi_major,
                semi_minor,
                ..
            } => {
                assert!(
                    (c - center).length() < 1e-4,
                    "center mismatch: {c:?} vs {center:?}"
                );
                assert!(
                    (n.dot(normal).abs() - 1.0).abs() < 1e-6,
                    "normal mismatch (cos angle {})",
                    n.dot(normal)
                );
                assert!(
                    (semi_major - a).abs() < 1e-4,
                    "semi_major {semi_major} vs {a}"
                );
                assert!(
                    (semi_minor - b).abs() < 1e-4,
                    "semi_minor {semi_minor} vs {b}"
                );
            }
            other => panic!("expected Ellipse, got {other:?}"),
        }
    }

    #[test]
    fn circle_is_recognized_as_circle_not_ellipse() {
        // True circles should match Circle (which is tested first), not
        // be downgraded to an Ellipse with a == b.
        let circle = Circle3D::new(origin(), z_axis(), 2.5).unwrap();
        let nurbs = circle_to_nurbs(&circle, 0.0, TAU).unwrap();
        assert!(matches!(
            recognize_curve(&nurbs, 1e-6),
            RecognizedCurve::Circle { .. }
        ));
    }

    // ── hyperbola round-trip ──────────────────────────────────────────────────

    /// Build a rational degree-2 NURBS for a hyperbolic arc, mirroring
    /// heal's `hyperbola_to_nurbs` (geometry/curve_to_nurbs doesn't
    /// have one yet).
    fn hyperbola_to_nurbs_inline(hyp: &Hyperbola3D, t_min: f64, t_max: f64) -> NurbsCurve {
        let center = hyp.center();
        let u = hyp.u_axis();
        let v = hyp.v_axis();
        let a = hyp.semi_major();
        let b = hyp.semi_minor();

        let p0 = hyp.evaluate(t_min);
        let p2 = hyp.evaluate(t_max);
        let half = 0.5 * (t_max - t_min);
        let tanh_b = half.tanh();
        let p1_x = a * (t_min.cosh() + tanh_b * t_min.sinh());
        let p1_y = b * (t_min.sinh() + tanh_b * t_min.cosh());
        let p1 = center + u * p1_x + v * p1_y;
        let w1 = half.cosh();

        NurbsCurve::new(
            2,
            vec![t_min, t_min, t_min, t_max, t_max, t_max],
            vec![p0, p1, p2],
            vec![1.0, w1, 1.0],
        )
        .unwrap()
    }

    #[test]
    fn recognize_hyperbola_round_trip() {
        let center = Point3::new(2.0, -1.0, 5.0);
        let normal = Vec3::new(0.0, 0.0, 1.0);
        let a = 3.0_f64;
        let b = 1.5_f64;
        let hyp = Hyperbola3D::new(center, normal, a, b).unwrap();
        let nurbs = hyperbola_to_nurbs_inline(&hyp, -1.5, 1.5);

        match recognize_curve(&nurbs, 1e-5) {
            RecognizedCurve::Hyperbola {
                center: c,
                normal: n,
                semi_major,
                semi_minor,
                ..
            } => {
                assert!(
                    (c - center).length() < 1e-4,
                    "center mismatch: {c:?} vs {center:?}"
                );
                assert!(
                    (n.dot(normal).abs() - 1.0).abs() < 1e-6,
                    "normal mismatch (cos angle {})",
                    n.dot(normal)
                );
                assert!(
                    (semi_major - a).abs() < 1e-4,
                    "semi_major {semi_major} vs {a}"
                );
                assert!(
                    (semi_minor - b).abs() < 1e-4,
                    "semi_minor {semi_minor} vs {b}"
                );
            }
            other => panic!("expected Hyperbola, got {other:?}"),
        }
    }

    #[test]
    fn ellipse_is_not_recognized_as_hyperbola() {
        // Ellipse must hit the Ellipse path (B²−4AC < 0), not fall
        // through to Hyperbola (B²−4AC > 0).
        let ellipse = Ellipse3D::new(origin(), z_axis(), 3.0, 1.5).unwrap();
        let nurbs = ellipse_to_nurbs(&ellipse, 0.0, TAU).unwrap();
        assert!(matches!(
            recognize_curve(&nurbs, 1e-6),
            RecognizedCurve::Ellipse { .. }
        ));
    }

    // ── parabola round-trip ──────────────────────────────────────────────────

    /// Build a non-rational degree-2 NURBS for a parabolic arc,
    /// mirroring heal's `parabola_to_nurbs` (geometry/curve_to_nurbs.rs
    /// doesn't have one).
    fn parabola_to_nurbs_inline(par: &Parabola3D, t_min: f64, t_max: f64) -> NurbsCurve {
        let p0 = par.evaluate(t_min);
        let p2 = par.evaluate(t_max);
        let f = par.focal_length();
        let p1 = par.vertex()
            + par.axis_dir() * (t_min * t_max / (4.0 * f))
            + par.u_axis() * f64::midpoint(t_min, t_max);
        NurbsCurve::new(
            2,
            vec![t_min, t_min, t_min, t_max, t_max, t_max],
            vec![p0, p1, p2],
            vec![1.0, 1.0, 1.0],
        )
        .unwrap()
    }

    #[test]
    fn recognize_parabola_round_trip() {
        // Parabola with vertex at origin, axis +z (in xy-plane normal),
        // focal length 1.0. Sampled over t ∈ [-3, 3].
        let par = Parabola3D::new(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            1.0_f64,
        )
        .unwrap();
        let nurbs = parabola_to_nurbs_inline(&par, -3.0, 3.0);

        match recognize_curve(&nurbs, 1e-5) {
            RecognizedCurve::Parabola {
                vertex,
                axis_dir,
                focal_length,
                ..
            } => {
                assert!(
                    Vec3::new(vertex.x(), vertex.y(), vertex.z()).length() < 1e-3,
                    "vertex {vertex:?} not at origin"
                );
                assert!(
                    axis_dir.dot(Vec3::new(0.0, 0.0, 1.0)).abs() > 1.0 - 1e-3,
                    "axis_dir {axis_dir:?} not aligned with z"
                );
                assert!(
                    (focal_length - 1.0).abs() < 1e-3,
                    "focal_length {focal_length} vs 1.0"
                );
            }
            other => panic!("expected Parabola, got {other:?}"),
        }
    }

    #[test]
    fn ellipse_is_not_recognized_as_parabola() {
        // Ellipses must hit the Ellipse path, not fall through to
        // Parabola (which would happen if my discriminant tolerance
        // is too loose).
        let ellipse = Ellipse3D::new(origin(), z_axis(), 3.0, 1.5).unwrap();
        let nurbs = ellipse_to_nurbs(&ellipse, 0.0, TAU).unwrap();
        assert!(matches!(
            recognize_curve(&nurbs, 1e-6),
            RecognizedCurve::Ellipse { .. }
        ));
    }

    /// A degree-1 spline through `points` in the plane x = 0, at `(0, y, z)`,
    /// with a knot at each of `at` between its ends.
    fn polyline(points: &[(f64, f64)], at: &[f64]) -> NurbsCurve {
        let mut knots = vec![0.0, 0.0];
        knots.extend_from_slice(at);
        knots.extend([1.0, 1.0]);
        let points: Vec<Point3> = points
            .iter()
            .map(|&(y, z)| Point3::new(0.0, y, z))
            .collect();
        let weights = vec![1.0; points.len()];
        NurbsCurve::new(1, knots, points, weights).unwrap()
    }

    #[test]
    fn a_polygon_with_its_vertices_at_the_samples_is_no_circle() {
        let even: Vec<f64> = (1..15).map(|k| f64::from(k) / 15.0).collect();
        for (a, b) in [(2.0, 2.0), (3.0, 2.0)] {
            let points: Vec<(f64, f64)> = (0..=15)
                .map(|k| {
                    let (sin, cos) = (f64::from(k) * TAU / 30.0).sin_cos();
                    (8.0 + a * cos, b * sin)
                })
                .collect();
            let found = recognize_curve(&polyline(&points, &even), 1e-5);
            assert_eq!(found, RecognizedCurve::NotRecognized);
        }
    }

    #[test]
    fn a_line_with_a_hump_between_two_samples_is_no_line() {
        let points = [(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.5, 0.0), (1.0, 0.0)];
        let humped = polyline(&points, &[0.5, 0.501, 0.502]);
        let found = recognize_curve(&humped, 1e-5);
        assert_eq!(found, RecognizedCurve::NotRecognized);
    }

    #[test]
    fn a_shape_run_round_before_the_second_sample_is_not_recognized() {
        let points = [
            (7.0, 2.0),
            (7.0, 0.0),
            (11.0, 0.0),
            (11.0, 4.0),
            (5.0, 4.0),
            (5.0, 2.001),
            (5.0, 2.0),
        ];
        let run = polyline(&points, &[0.0001, 0.0002, 0.0003, 0.0004, 0.0005]);
        let found = recognize_curve(&run, 1e-5);
        assert_eq!(found, RecognizedCurve::NotRecognized);
    }

    /// A cubic Hermite fit of a quarter circle strays from it by 2.7e-4 of
    /// its radius between its ends and middle: a circle within a looser
    /// tolerance, and not within a tighter one.
    #[test]
    fn a_cubic_fit_of_an_arc_is_a_circle_within_its_own_error() {
        let k = 4.0 / 3.0 * (TAU / 16.0).tan();
        let fit = NurbsCurve::new(
            3,
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            vec![
                Point3::new(1.0, 0.0, 0.0),
                Point3::new(1.0, k, 0.0),
                Point3::new(k, 1.0, 0.0),
                Point3::new(0.0, 1.0, 0.0),
            ],
            vec![1.0; 4],
        )
        .unwrap();
        let circle = |tolerance| {
            matches!(
                recognize_curve(&fit, tolerance),
                RecognizedCurve::Circle { .. }
            )
        };
        assert!(circle(3e-4));
        assert!(!circle(5e-5));
    }

    /// `curve` with knots crowded about the middle of its domain, between two
    /// of the samples, and the control point they hold moved by `by`.
    fn bumped(curve: &NurbsCurve, by: Vec3) -> NurbsCurve {
        let (d0, d1) = curve.domain();
        let mut fine = curve.clone();
        for k in [0.48, 0.49, 0.5, 0.51, 0.52] {
            fine = brepkit_math::nurbs::knot_ops::curve_knot_insert(&fine, d0 + (d1 - d0) * k, 1)
                .unwrap();
        }
        let mut points = fine.control_points().to_vec();
        points[3] = points[3] + by;
        NurbsCurve::new(2, fine.knots().to_vec(), points, fine.weights().to_vec()).unwrap()
    }

    #[test]
    fn a_conic_is_followed_within_a_distance() {
        let axes = (30.0, 20.0);
        let ellipse = Ellipse3D::new(origin(), z_axis(), axes.0, axes.1).unwrap();
        let hyperbola = Hyperbola3D::new(origin(), z_axis(), axes.0, axes.1).unwrap();
        let parabola = Parabola3D::new(origin(), z_axis(), 20.0).unwrap();
        let aside = Vec3::new(1e-4, 1e-4, 0.0);
        for (arc, by) in [
            (ellipse_to_nurbs(&ellipse, 0.2, 1.5).unwrap(), aside),
            (hyperbola_to_nurbs_inline(&hyperbola, -0.5, 0.5), aside),
            (
                parabola_to_nurbs_inline(&parabola, -10.0, 30.0),
                z_axis() * 1e-4,
            ),
        ] {
            assert_ne!(recognize_curve(&arc, 1e-5), RecognizedCurve::NotRecognized);
            let bumped = bumped(&arc, by);
            assert_eq!(
                recognize_curve(&bumped, 1e-5),
                RecognizedCurve::NotRecognized
            );
        }
    }

    #[test]
    fn a_distance_off_the_plane_and_one_in_it_count_as_one() {
        let follows = |off_plane: f64, outward: f64| {
            let center = Point3::new(0.0, 0.0, off_plane * 1e-5);
            let circle = Circle3D::new(center, z_axis(), outward.madd(1e-5, 2.0)).unwrap();
            let arc = circle_to_nurbs(&circle, 0.3, 1.4).unwrap();
            follows_circle(&arc, (origin(), z_axis(), 2.0), 1e-5)
        };
        assert!(follows(0.9, 0.0) && follows(0.0, 0.9) && follows(0.6, 0.7));
        assert!(!follows(0.8, 0.8) && !follows(1.1, 0.0) && !follows(0.0, 1.1));
    }

    #[test]
    fn a_curve_is_recognized_whatever_its_weights_are_scaled_by() {
        let circle = Circle3D::new(origin(), z_axis(), 2.0).unwrap();
        let quarter = circle_to_nurbs(&circle, 0.0, TAU / 4.0).unwrap();
        let legs: Vec<f64> = (1..15).map(|k| f64::from(k) / 15.0).collect();
        let points: Vec<(f64, f64)> = (0..=15)
            .map(|k| (f64::from(k) * TAU / 30.0).sin_cos())
            .map(|(sin, cos)| (2.0 * cos, 2.0 * sin))
            .collect();
        let polygon = polyline(&points, &legs);
        for scale in [1e-200, 1e-160, 1.0, 1e150] {
            let scaled = |curve: &NurbsCurve| {
                NurbsCurve::new(
                    curve.degree(),
                    curve.knots().to_vec(),
                    curve.control_points().to_vec(),
                    curve.weights().iter().map(|w| w * scale).collect(),
                )
                .unwrap()
            };
            assert!(
                matches!(
                    recognize_curve(&scaled(&quarter), 1e-5),
                    RecognizedCurve::Circle { .. }
                ),
                "{scale:e}"
            );
            assert_eq!(
                recognize_curve(&scaled(&polygon), 1e-5),
                RecognizedCurve::NotRecognized,
                "{scale:e}"
            );
        }
    }

    #[test]
    fn a_conic_is_recognized_at_any_size() {
        let (at, normal) = (Point3::new(7.0, 3.0, 2.0), Vec3::new(0.3, 0.2, 1.0));
        for size in [0.01, 1.0, 100.0, 1e4] {
            let (a, b) = (size, 0.8 * size);
            let near = |found: f64, truth: f64| (found - truth).abs() < 1e-6 * size;

            let ellipse = Ellipse3D::new(at, normal, a, b).unwrap();
            let found = recognize_curve(&ellipse_to_nurbs(&ellipse, 0.0, TAU).unwrap(), 1e-7);
            assert!(
                matches!(found, RecognizedCurve::Ellipse { semi_major, semi_minor, .. }
                    if near(semi_major, a) && near(semi_minor, b)),
                "{size}: {found:?}"
            );

            let hyperbola = Hyperbola3D::new(at, normal, a, b).unwrap();
            let found = recognize_curve(&hyperbola_to_nurbs_inline(&hyperbola, -1.5, 1.5), 1e-7);
            assert!(
                matches!(found, RecognizedCurve::Hyperbola { semi_major, semi_minor, .. }
                    if near(semi_major, a) && near(semi_minor, b)),
                "{size}: {found:?}"
            );

            let parabola = Parabola3D::new(at, normal, size).unwrap();
            let arc = parabola_to_nurbs_inline(&parabola, size, 2.0 * size);
            let found = recognize_curve(&arc, 1e-7);
            assert!(
                matches!(found, RecognizedCurve::Parabola { focal_length, .. }
                    if near(focal_length, size)),
                "{size}: {found:?}"
            );
        }
    }
}
