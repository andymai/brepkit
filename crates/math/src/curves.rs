//! Analytic 3D curve types: lines, circles, and ellipses.
//!
//! These provide exact evaluation (no NURBS approximation) for the
//! most common curve types in CAD.

use crate::madd::Madd;
use std::f64::consts::PI;

use crate::MathError;
use crate::aabb::Aabb3;
use crate::frame::Frame3;
use crate::vec::{Point3, Vec3};

/// The largest size a well-formed analytic curve or surface holds.
///
/// Each radius, semi-axis, distance and coordinate is at most this. A point
/// of a conic or a surface is its centre plus a few radii along unit axes,
/// so within this limit each point and derivative stays finite, as
/// [`crate::nurbs::basis::WEIGHTED_LIMIT`] keeps a spline's. The largest in
/// any test fixture or test file is 1.3e5.
pub const SIZE_LIMIT: f64 = crate::nurbs::basis::WEIGHTED_LIMIT;

/// The box of `center + a cos(t) u + b sin(t) v` over a full turn: along
/// each axis the offset reaches `sqrt((a u_i)² + (b v_i)²)`.
fn conic_aabb(center: Point3, (a, u): (f64, Vec3), (b, v): (f64, Vec3)) -> Aabb3 {
    let reach = |ui: f64, vi: f64| (a * ui).hypot(b * vi);
    let r = Vec3::new(
        reach(u.x(), v.x()),
        reach(u.y(), v.y()),
        reach(u.z(), v.z()),
    );
    Aabb3 {
        min: center - r,
        max: center + r,
    }
}

/// The box of the same conic from angle `t0` to `t1`: its ends, and along
/// each axis the full turn's extremes whose angles lie on the arc.
fn conic_arc_aabb(
    center: Point3,
    (a, u): (f64, Vec3),
    (b, v): (f64, Vec3),
    (t0, t1): (f64, f64),
) -> Aabb3 {
    use std::f64::consts::TAU;
    if (t1 - t0).abs() >= TAU {
        return conic_aabb(center, (a, u), (b, v));
    }
    let (lo, hi) = if t1 >= t0 { (t0, t1) } else { (t1, t0) };
    let at = |t: f64| center + u * (a * t.cos()) + v * (b * t.sin());
    let mut pts = vec![at(lo), at(hi)];
    for (ui, vi) in [(u.x(), v.x()), (u.y(), v.y()), (u.z(), v.z())] {
        let peak = (b * vi).atan2(a * ui);
        for t in [peak, peak + PI] {
            let t = lo + (t - lo).rem_euclid(TAU);
            if t <= hi {
                pts.push(at(t));
            }
        }
    }
    Aabb3::from_points(pts)
}

// ── Line3D ─────────────────────────────────────────────────────────

/// A 3D line defined by origin and direction.
///
/// Parameterized as `P(t) = origin + t * direction`.
#[derive(Debug, Clone)]
pub struct Line3D {
    origin: Point3,
    direction: Vec3,
}

impl Line3D {
    /// Create a new line.
    ///
    /// # Errors
    ///
    /// Returns an error if `direction` is zero-length or not finite.
    pub fn new(origin: Point3, direction: Vec3) -> Result<Self, MathError> {
        let len = direction.length();
        if !(len >= 1e-15 && len.is_finite()) {
            return Err(MathError::ZeroVector);
        }
        Ok(Self {
            origin,
            direction: Vec3::new(
                direction.x() / len,
                direction.y() / len,
                direction.z() / len,
            ),
        })
    }

    /// Evaluate the line at parameter `t`.
    #[must_use]
    pub fn evaluate(&self, t: f64) -> Point3 {
        self.origin + self.direction * t
    }

    /// The tangent direction (constant for a line).
    #[must_use]
    pub const fn tangent(&self) -> Vec3 {
        self.direction
    }

    /// Project a point onto the line, returning the parameter.
    #[must_use]
    pub fn project(&self, point: Point3) -> f64 {
        let v = point - self.origin;
        self.direction.dot(v)
    }

    /// Distance from a point to the line.
    #[must_use]
    pub fn distance_to_point(&self, point: Point3) -> f64 {
        let v = point - self.origin;
        let proj = self.direction * self.direction.dot(v);
        (v - proj).length()
    }

    /// The line origin.
    #[must_use]
    pub const fn origin(&self) -> Point3 {
        self.origin
    }

    /// The unit direction.
    #[must_use]
    pub const fn direction(&self) -> Vec3 {
        self.direction
    }
}

// ── Circle3D ───────────────────────────────────────────────────────

/// A 3D circle defined by center, normal (axis), and radius.
///
/// Parameterized as `P(t) = center + radius*(cos(t)*u + sin(t)*v)`
/// where `u` and `v` form an orthonormal basis in the circle plane.
/// `t` ranges from 0 to 2π for a full circle.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Circle3D {
    center: Point3,
    normal: Vec3,
    radius: f64,
    u_axis: Vec3,
    v_axis: Vec3,
}

impl Circle3D {
    /// Create a new circle.
    ///
    /// # Errors
    ///
    /// Returns an error if `radius` is not finite and positive or `normal` is zero.
    pub fn new(center: Point3, normal: Vec3, radius: f64) -> Result<Self, MathError> {
        if !(radius > 0.0 && radius.is_finite()) {
            return Err(MathError::ParameterOutOfRange {
                value: radius,
                min: 0.0,
                max: f64::INFINITY,
            });
        }
        let f = Frame3::from_normal(center, normal)?;
        Ok(Self {
            center,
            normal: f.z,
            radius,
            u_axis: f.x,
            v_axis: f.y,
        })
    }

    /// Create a new circle with a caller-supplied reference x-direction.
    ///
    /// `ref_dir` is projected onto the plane perpendicular to `normal` to
    /// produce `u_axis`. Circles are radially symmetric so the choice of
    /// `u_axis` has no geometric effect — but it does fix the seam vertex
    /// at `evaluate(0.0)`, which downstream code (closed-edge construction,
    /// PCurve computation) can depend on.
    ///
    /// # Errors
    ///
    /// Returns an error if `radius` is not finite and positive or `normal` is zero.
    pub fn new_with_ref(
        center: Point3,
        normal: Vec3,
        radius: f64,
        ref_dir: Vec3,
    ) -> Result<Self, MathError> {
        if !(radius > 0.0 && radius.is_finite()) {
            return Err(MathError::ParameterOutOfRange {
                value: radius,
                min: 0.0,
                max: f64::INFINITY,
            });
        }
        let f = Frame3::from_normal_and_ref(center, normal, ref_dir)?;
        Ok(Self {
            center,
            normal: f.z,
            radius,
            u_axis: f.x,
            v_axis: f.y,
        })
    }

    /// Evaluate the circle at angle `t` (radians).
    #[must_use]
    pub fn evaluate(&self, t: f64) -> Point3 {
        let cos_t = t.cos();
        let sin_t = t.sin();
        self.center + self.u_axis * (self.radius * cos_t) + self.v_axis * (self.radius * sin_t)
    }

    /// Tangent at angle `t` (unit-length).
    #[must_use]
    pub fn tangent(&self, t: f64) -> Vec3 {
        let cos_t = t.cos();
        let sin_t = t.sin();
        self.u_axis * (-sin_t) + self.v_axis * cos_t
    }

    /// The circle circumference.
    #[must_use]
    pub fn circumference(&self) -> f64 {
        2.0 * PI * self.radius
    }

    /// The circle center.
    #[must_use]
    pub const fn center(&self) -> Point3 {
        self.center
    }

    /// The circle radius.
    #[must_use]
    pub const fn radius(&self) -> f64 {
        self.radius
    }

    /// The circle normal (axis direction).
    #[must_use]
    pub const fn normal(&self) -> Vec3 {
        self.normal
    }

    /// Project a point onto the circle, returning the angle parameter.
    #[must_use]
    pub fn project(&self, point: Point3) -> f64 {
        let v = point - self.center;
        let u_comp = self.u_axis.dot(v);
        let v_comp = self.v_axis.dot(v);
        v_comp.atan2(u_comp)
    }

    /// The u-axis direction (major axis in the circle plane).
    #[must_use]
    pub const fn u_axis(&self) -> Vec3 {
        self.u_axis
    }

    /// The v-axis direction (minor axis in the circle plane).
    #[must_use]
    pub const fn v_axis(&self) -> Vec3 {
        self.v_axis
    }

    /// The whole circle's axis-aligned bounding box, which also bounds any
    /// arc of it.
    #[must_use]
    pub fn aabb(&self) -> Aabb3 {
        conic_aabb(
            self.center,
            (self.radius, self.u_axis),
            (self.radius, self.v_axis),
        )
    }

    /// The axis-aligned bounding box of the arc from angle `t0` to `t1`.
    #[must_use]
    pub fn arc_aabb(&self, t0: f64, t1: f64) -> Aabb3 {
        conic_arc_aabb(
            self.center,
            (self.radius, self.u_axis),
            (self.radius, self.v_axis),
            (t0, t1),
        )
    }

    /// Create a circle with explicit basis vectors (for transform/copy).
    ///
    /// # Errors
    ///
    /// Returns an error if `radius` is not finite and positive.
    pub fn with_axes(
        center: Point3,
        normal: Vec3,
        radius: f64,
        u_axis: Vec3,
        v_axis: Vec3,
    ) -> Result<Self, MathError> {
        if !(radius > 0.0 && radius.is_finite()) {
            return Err(MathError::ParameterOutOfRange {
                value: radius,
                min: 0.0,
                max: f64::INFINITY,
            });
        }
        Ok(Self {
            center,
            normal,
            radius,
            u_axis,
            v_axis,
        })
    }

    /// Intersect the circle with a 3D line segment.
    ///
    /// Returns up to 2 intersection points along with their angle parameter
    /// `t` on the circle. Points returned are restricted to the segment
    /// `[seg_start, seg_end]` (with `tol` slack on the endpoints).
    ///
    /// Cases:
    /// - Segment crosses the circle's plane at one point: at most 1
    ///   intersection (when that crossing is on the circle, within `tol`).
    /// - Segment lies in the circle's plane: up to 2 intersections.
    /// - Segment is parallel to the plane but offset: 0 intersections.
    ///
    /// `tol` is the absolute linear tolerance for "on the plane" and
    /// "on the circle" tests, and for clamping the segment parameter.
    #[must_use]
    pub fn intersect_segment(
        &self,
        seg_start: Point3,
        seg_end: Point3,
        tol: f64,
    ) -> Vec<(Point3, f64)> {
        let mut out = Vec::new();
        let d = seg_end - seg_start;
        let seg_len_sq = d.length_squared();
        if seg_len_sq < tol * tol {
            return out;
        }

        // Signed distance of each endpoint to the circle's plane.
        let h0 = (seg_start - self.center).dot(self.normal);
        let h1 = (seg_end - self.center).dot(self.normal);

        let on_plane = |p: Point3| -> bool {
            let v = p - self.center;
            let in_plane = v.dot(self.normal).abs() < tol;
            let r = v.length();
            in_plane && (r - self.radius).abs() < tol
        };

        // Helper: append `t_seg` (segment parameter) → intersection point with
        // `tol` slack on the endpoints; drop duplicates within `tol`.
        let mut push_if_unique = |p: Point3| {
            let v = p - self.center;
            // angle in [0, 2π)
            let mut t = v.dot(self.v_axis).atan2(v.dot(self.u_axis));
            if t < 0.0 {
                t += std::f64::consts::TAU;
            }
            if out
                .iter()
                .any(|(q, _): &(Point3, f64)| (*q - p).length() < tol)
            {
                return;
            }
            out.push((p, t));
        };

        if h0.abs() < tol && h1.abs() < tol {
            // Segment lies in the circle's plane: solve 2D line-circle.
            // Project everything into UV coordinates centered at the circle.
            let p0_u = (seg_start - self.center).dot(self.u_axis);
            let p0_v = (seg_start - self.center).dot(self.v_axis);
            let p1_u = (seg_end - self.center).dot(self.u_axis);
            let p1_v = (seg_end - self.center).dot(self.v_axis);
            let du = p1_u - p0_u;
            let dv = p1_v - p0_v;
            // |P0 + s*(P1-P0)|² = r²
            // a*s² + 2*b*s + c = 0 where
            //   a = du² + dv²
            //   b = p0_u*du + p0_v*dv
            //   c = p0_u² + p0_v² - r²
            let a = du * du + dv * dv;
            let b = p0_u * du + p0_v * dv;
            let c = p0_u * p0_u + p0_v * p0_v - self.radius * self.radius;
            let disc = b * b - a * c;
            // `disc` has units of length^4 (it's b² - a·c, both products of
            // squared coordinates). Compare against a scale-aware threshold
            // `(tol² · a)` rather than raw `tol` (which is length).
            // Negative discriminants smaller than this in magnitude are
            // floating-point noise on a tangent intersection — clamp to 0.
            if a < tol * tol || disc < -tol * tol * a {
                return out;
            }
            let disc = disc.max(0.0);
            let s_slack = tol / seg_len_sq.sqrt();
            // Near-tangent collapse. The two roots straddle the foot of the
            // circle center on the line by half_chord = sqrt(disc/a); the
            // line's penetration into the circle is δ ≈ half_chord²/(2r).
            // When δ ≤ tol the configuration is tangent AT TOLERANCE and the
            // separate roots are conditioning noise (position error grows as
            // sqrt(2rδ): a 1e-13 residual at r=4 already shifts each root a
            // full micron, minting near-duplicate vertices next to an exact
            // tangency vertex). Emit the well-conditioned double root — the
            // foot itself — instead of the noise pair.
            let sqrt_disc = disc.sqrt();
            let roots: &[f64] = if disc <= 2.0 * self.radius * tol * a {
                // An end of the segment on the circle within that stretch is
                // the contact itself: the foot beside it is no second one.
                let foot = -b / a;
                let reach = sqrt_disc / a + s_slack;
                let end = [0.0, 1.0].into_iter().find(|&s: &f64| {
                    let (u, v) = (s.madd(du, p0_u), s.madd(dv, p0_v));
                    (s - foot).abs() <= reach && (u.hypot(v) - self.radius).abs() <= tol
                });
                &[end.unwrap_or(foot)]
            } else {
                &[(-b - sqrt_disc) / a, (-b + sqrt_disc) / a]
            };
            for &s in roots {
                if s >= -s_slack && s <= 1.0 + s_slack {
                    let s = s.clamp(0.0, 1.0);
                    let p = Point3::new(
                        seg_start.x() + s * d.x(),
                        seg_start.y() + s * d.y(),
                        seg_start.z() + s * d.z(),
                    );
                    push_if_unique(p);
                }
            }
        } else if h0.min(h1) <= tol && h0.max(h1) >= -tol {
            // Segment crosses the circle's plane (or touches it). Solve
            // for the unique s where signed-distance = 0:
            //   h0 + s*(h1 - h0) = 0  →  s = h0 / (h0 - h1)
            // Each end's own distance decides whether it reaches the plane,
            // not their product: a ruling ending on the circle has `h0 * h1`
            // of order its length times that end's rounding.
            let denom = h0 - h1;
            if denom.abs() < tol {
                return out;
            }
            let s = h0 / denom;
            let s_slack = tol / seg_len_sq.sqrt();
            if s < -s_slack || s > 1.0 + s_slack {
                return out;
            }
            let s = s.clamp(0.0, 1.0);
            let p = Point3::new(
                seg_start.x() + s * d.x(),
                seg_start.y() + s * d.y(),
                seg_start.z() + s * d.z(),
            );
            if on_plane(p) {
                push_if_unique(p);
            }
        }
        // else: segment is on one side of the plane → no crossings.

        out
    }

    /// Intersect the circle with another circle.
    ///
    /// Returns up to 2 intersection points along with their angle parameter
    /// `t` on `self`. Circles in skew planes meet only on the planes' common
    /// line (two circles on one sphere, a latitude and a great circle). Circles
    /// in parallel but offset planes, and coincident or concentric coplanar
    /// pairs, return no points — callers own those configurations separately.
    ///
    /// Near-tangent conditioning: when the circles graze (the chord implied
    /// by the root pair penetrates by less than `tol`), the two roots are
    /// noise straddling the tangency foot — position error grows as
    /// `sqrt(2·r·δ)`, the recurring tangential-contact class. The
    /// well-conditioned double root (the foot on the center line) is emitted
    /// instead of the pair.
    #[must_use]
    pub fn intersect_circle(&self, other: &Self, tol: f64) -> Vec<(Point3, f64)> {
        let mut out = Vec::new();
        if self.normal.cross(other.normal).length() > 1e-9 {
            return self.intersect_skew_circle(other, tol);
        }
        let dvec = other.center - self.center;
        if dvec.dot(self.normal).abs() > tol {
            return out; // Parallel but offset planes.
        }
        let du = dvec.dot(self.u_axis);
        let dv = dvec.dot(self.v_axis);
        let d2 = du * du + dv * dv;
        let d = d2.sqrt();
        if d < tol {
            return out; // Concentric (incl. coincident) — no discrete crossings.
        }
        let (r1, r2) = (self.radius, other.radius);
        let a = (d2 + r1 * r1 - r2 * r2) / (2.0 * d);
        let h2 = r1 * r1 - a * a;
        let r_eff = r1.min(r2);
        if h2 < -2.0 * r_eff * tol {
            return out; // Separated (or nested) beyond the tangency well.
        }
        let ux = Vec3::new(
            (self.u_axis.x() * du + self.v_axis.x() * dv) / d,
            (self.u_axis.y() * du + self.v_axis.y() * dv) / d,
            (self.u_axis.z() * du + self.v_axis.z() * dv) / d,
        );
        let vx = self.normal.cross(ux);
        let foot = self.center + ux * a;
        let mut push = |p: Point3| {
            let v = p - self.center;
            let mut t = v.dot(self.v_axis).atan2(v.dot(self.u_axis));
            if t < 0.0 {
                t += std::f64::consts::TAU;
            }
            if !out
                .iter()
                .any(|(q, _): &(Point3, f64)| (*q - p).length() < tol)
            {
                out.push((p, t));
            }
        };
        if h2 <= 2.0 * r_eff * tol {
            push(foot);
        } else {
            let h = h2.sqrt();
            push(foot + vx * h);
            push(foot - vx * h);
        }
        out
    }

    /// [`Self::intersect_circle`] for a circle whose plane crosses this one's:
    /// the points of the planes' common line at this circle's radius that
    /// also lie on `other`, a grazing pair collapsed to its foot.
    fn intersect_skew_circle(&self, other: &Self, tol: f64) -> Vec<(Point3, f64)> {
        let mut out: Vec<(Point3, f64)> = Vec::new();
        let (n1, n2) = (self.normal, other.normal);
        let Ok(dir) = n1.cross(n2).normalize() else {
            return out;
        };
        // The point of the common line nearest the origin, from the two
        // plane equations `n · x = h`.
        let (h1, h2) = (
            n1.dot(Vec3::new(self.center.x(), self.center.y(), self.center.z())),
            n2.dot(Vec3::new(
                other.center.x(),
                other.center.y(),
                other.center.z(),
            )),
        );
        let (a, b, c) = (n1.dot(n1), n2.dot(n2), n1.dot(n2));
        let det = a.madd(b, -(c * c));
        let base = n1 * ((h1 * b - h2 * c) / det) + n2 * ((h2 * a - h1 * c) / det);
        let base = Point3::new(base.x(), base.y(), base.z());
        let off = base - self.center;
        let half_b = dir.dot(off);
        let disc = half_b.madd(half_b, -(off.dot(off) - self.radius * self.radius));
        let well = 2.0 * self.radius * tol;
        if disc < -well {
            return out;
        }
        let roots: Vec<f64> = if disc <= well {
            vec![-half_b]
        } else {
            let root = disc.sqrt();
            vec![-half_b - root, -half_b + root]
        };
        for s in roots {
            let p = base + dir * s;
            if ((p - other.center).length() - other.radius).abs() > tol {
                continue;
            }
            let v = p - self.center;
            let mut t = v.dot(self.v_axis).atan2(v.dot(self.u_axis));
            if t < 0.0 {
                t += std::f64::consts::TAU;
            }
            if !out.iter().any(|(q, _)| (*q - p).length() < tol) {
                out.push((p, t));
            }
        }
        out
    }

    /// Where an ellipse meets this circle, with this circle's parameter at
    /// each point: the ellipse's crossings of this circle's plane that lie at
    /// its radius, as where a wall's circle meets its oblique ellipse rim. In
    /// this circle's plane, the points where the ellipse crosses the circle
    /// (a touch without a crossing is missed); in a parallel plane, none.
    #[must_use]
    pub fn intersect_ellipse(&self, ellipse: &Ellipse3D, tol: f64) -> Vec<(Point3, f64)> {
        let mut out: Vec<(Point3, f64)> = Vec::new();
        let mut push = |p: Point3| {
            let v = p - self.center;
            let mut t = v.dot(self.v_axis).atan2(v.dot(self.u_axis));
            if t < 0.0 {
                t += std::f64::consts::TAU;
            }
            if !out
                .iter()
                .any(|(q, _): &(Point3, f64)| (*q - p).length() < tol)
            {
                out.push((p, t));
            }
        };
        // The ellipse's height over this plane is h + a cos s + b sin s.
        let n = self.normal;
        let a = ellipse.semi_major() * ellipse.u_axis().dot(n);
        let b = ellipse.semi_minor() * ellipse.v_axis().dot(n);
        let h = (ellipse.center() - self.center).dot(n);
        let amp = a.hypot(b);
        if amp <= tol {
            if h.abs() <= tol {
                // Coplanar: the sign changes of |e(s) - c|^2 - r^2 around the
                // ellipse, each narrowed by bisection.
                const STEPS: u32 = 256;
                let g = |s: f64| {
                    let d = ellipse.evaluate(s) - self.center;
                    self.radius.madd(-self.radius, d.dot(d))
                };
                let mut prev = (0.0, g(0.0));
                for k in 1..=STEPS {
                    let s = std::f64::consts::TAU * f64::from(k) / f64::from(STEPS);
                    let cur = (s, g(s));
                    if (prev.1 <= 0.0) != (cur.1 <= 0.0) {
                        let (mut lo, mut hi) = (prev, cur);
                        for _ in 0..60 {
                            let mid = f64::midpoint(lo.0, hi.0);
                            let gm = g(mid);
                            if (gm <= 0.0) == (lo.1 <= 0.0) {
                                lo = (mid, gm);
                            } else {
                                hi = (mid, gm);
                            }
                        }
                        push(ellipse.evaluate(f64::midpoint(lo.0, hi.0)));
                    }
                    prev = cur;
                }
            }
            return out;
        }
        if h.abs() > amp + tol {
            return out;
        }
        let (phi, spread) = (b.atan2(a), (-h / amp).clamp(-1.0, 1.0).acos());
        for s in [phi - spread, phi + spread] {
            let p = ellipse.evaluate(s);
            if ((p - self.center).length() - self.radius).abs() <= tol {
                push(p);
            }
        }
        out
    }
}

// ── Ellipse3D ──────────────────────────────────────────────────────

/// A 3D ellipse defined by center, normal, and two semi-axis lengths.
///
/// Parameterized as `P(t) = center + a*cos(t)*u + b*sin(t)*v`.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Ellipse3D {
    center: Point3,
    normal: Vec3,
    semi_major: f64,
    semi_minor: f64,
    u_axis: Vec3,
    v_axis: Vec3,
}

impl Ellipse3D {
    /// Create a new ellipse.
    ///
    /// `semi_major` is the larger radius, `semi_minor` the smaller.
    /// The major axis lies along the `u_axis` direction (computed from normal).
    ///
    /// # Errors
    ///
    /// Returns an error if either semi-axis is not finite and positive.
    pub fn new(
        center: Point3,
        normal: Vec3,
        semi_major: f64,
        semi_minor: f64,
    ) -> Result<Self, MathError> {
        if !(semi_major > 0.0
            && semi_major.is_finite()
            && semi_minor > 0.0
            && semi_minor.is_finite())
        {
            return Err(MathError::ParameterOutOfRange {
                value: if semi_major > 0.0 && semi_major.is_finite() {
                    semi_minor
                } else {
                    semi_major
                },
                min: 0.0,
                max: f64::INFINITY,
            });
        }
        if semi_minor > semi_major {
            return Err(MathError::ParameterOutOfRange {
                value: semi_minor,
                min: 0.0,
                max: semi_major,
            });
        }
        let f = Frame3::from_normal(center, normal)?;
        Ok(Self {
            center,
            normal: f.z,
            semi_major,
            semi_minor,
            u_axis: f.x,
            v_axis: f.y,
        })
    }

    /// Create a new ellipse with a caller-supplied reference major-axis direction.
    ///
    /// `ref_dir` is projected onto the plane perpendicular to `normal` to
    /// produce `u_axis` (which carries the `semi_major` extent). If
    /// `ref_dir` is parallel to `normal`, falls back to an arbitrary
    /// perpendicular choice per [`Frame3::from_normal_and_ref`].
    ///
    /// # Errors
    ///
    /// Returns an error if either semi-axis is not finite and positive, `semi_minor`
    /// exceeds `semi_major`, or `normal` is zero.
    pub fn new_with_ref(
        center: Point3,
        normal: Vec3,
        semi_major: f64,
        semi_minor: f64,
        ref_dir: Vec3,
    ) -> Result<Self, MathError> {
        if !(semi_major > 0.0
            && semi_major.is_finite()
            && semi_minor > 0.0
            && semi_minor.is_finite())
        {
            return Err(MathError::ParameterOutOfRange {
                value: if semi_major > 0.0 && semi_major.is_finite() {
                    semi_minor
                } else {
                    semi_major
                },
                min: 0.0,
                max: f64::INFINITY,
            });
        }
        if semi_minor > semi_major {
            return Err(MathError::ParameterOutOfRange {
                value: semi_minor,
                min: 0.0,
                max: semi_major,
            });
        }
        let f = Frame3::from_normal_and_ref(center, normal, ref_dir)?;
        Ok(Self {
            center,
            normal: f.z,
            semi_major,
            semi_minor,
            u_axis: f.x,
            v_axis: f.y,
        })
    }

    /// Evaluate the ellipse at angle `t`.
    #[must_use]
    pub fn evaluate(&self, t: f64) -> Point3 {
        let cos_t = t.cos();
        let sin_t = t.sin();
        self.center
            + self.u_axis * (self.semi_major * cos_t)
            + self.v_axis * (self.semi_minor * sin_t)
    }

    /// Tangent at angle `t` (not unit-length).
    #[must_use]
    pub fn tangent(&self, t: f64) -> Vec3 {
        let cos_t = t.cos();
        let sin_t = t.sin();
        self.u_axis * (-self.semi_major * sin_t) + self.v_axis * (self.semi_minor * cos_t)
    }

    /// The ellipse center.
    #[must_use]
    pub const fn center(&self) -> Point3 {
        self.center
    }

    /// Semi-major axis length.
    #[must_use]
    pub const fn semi_major(&self) -> f64 {
        self.semi_major
    }

    /// Semi-minor axis length.
    #[must_use]
    pub const fn semi_minor(&self) -> f64 {
        self.semi_minor
    }

    /// The ellipse normal (axis direction).
    #[must_use]
    pub const fn normal(&self) -> Vec3 {
        self.normal
    }

    /// Approximate circumference using Ramanujan's formula.
    #[must_use]
    pub fn approximate_circumference(&self) -> f64 {
        let a = self.semi_major;
        let b = self.semi_minor;
        let h = (a - b) * (a - b) / ((a + b) * (a + b));
        PI * (a + b) * (1.0 + 3.0 * h / (10.0 + (3.0f64.madd(-h, 4.0)).sqrt()))
    }

    /// Project a point onto the ellipse, returning the angle parameter of
    /// its nearest point, in `(-π, π]`.
    ///
    /// The point is taken into the ellipse's plane, in units of about the
    /// longer semi-axis, and reflected into the quadrant of its positive
    /// semi-axes, where its nearest point lies too. There the nearest point
    /// is the root of a monotone function of one variable, found by Newton
    /// kept inside a closing bracket. A point more than `1e100` semi-axes off
    /// reads its nearest point from its direction alone, where the normal
    /// runs along it, which is exact to the last digit there; an ellipse
    /// whose shorter semi-axis is below the rounding of its longer is read
    /// as that axis, run along twice. Where more
    /// than one point of the ellipse is nearest, the one with no negative
    /// coordinate along either axis is taken: the centre of a circle gives
    /// `0`, the centre of a longer ellipse the end of its shorter semi-axis,
    /// and a point on the longer axis within its evolute the nearest point
    /// on the positive side of the shorter one.
    #[must_use]
    pub fn project(&self, point: Point3) -> f64 {
        let q = point - self.center;
        let (x, y) = (self.u_axis.dot(q), self.v_axis.dot(q));
        let (a, b) = (self.semi_major, self.semi_minor);
        if !(x.is_finite() && y.is_finite()) {
            return (y / b).atan2(x / a);
        }
        // A shorter semi-axis below the rounding of the longer leaves, to
        // working precision, the longer axis run along twice: the nearest
        // point lies square across from the point, on the point's side. So
        // long as its term in the stationary condition, `b |y|`, is below
        // the rounding of `a max(a, |x|)`: a point far enough off across
        // the axis still turns the nearest point round the end.
        let (b_on_a, a_on_b) = (b / a, a / b);
        if b_on_a < f64::EPSILON && b_on_a * (y.abs() / a) < f64::EPSILON * (x.abs() / a).max(1.0) {
            let t = (x / a).clamp(-1.0, 1.0).acos();
            return if y < 0.0 && t < PI { -t } else { t };
        }
        if a_on_b < f64::EPSILON && a_on_b * (x.abs() / b) < f64::EPSILON * (y.abs() / b).max(1.0) {
            let t = (y / b).clamp(-1.0, 1.0).asin();
            return if x >= 0.0 {
                t
            } else if t >= 0.0 {
                PI - t
            } else {
                -PI - t
            };
        }
        // In units of about the longer semi-axis no square of the steps
        // below leaves the range of a double. The unit is a power of two,
        // which scales without rounding.
        let unit = a.max(b);
        let exponent = (unit.to_bits() >> 52) & 0x7ff;
        let per_unit = f64::from_bits(2046_u64.saturating_sub(exponent).max(1) << 52);
        let (a, b) = (a * per_unit, b * per_unit);
        let reach = x.abs().max(y.abs());
        let t = if reach > 1e100 * unit {
            (b * (y / reach)).atan2(a * (x / reach))
        } else {
            let (x, y) = (x * per_unit, y * per_unit);
            let (nx, ny) = if a >= b {
                nearest_in_quadrant((a, b), (x.abs(), y.abs()))
            } else {
                let (ny, nx) = nearest_in_quadrant((b, a), (y.abs(), x.abs()));
                (nx, ny)
            };
            let nx = if x < 0.0 { -nx } else { nx };
            let ny = if y < 0.0 { -ny } else { ny };
            (ny / b).atan2(nx / a)
        };
        // `atan2` reads a point a hair below the negative axis as `-π`.
        if t <= -PI { t + 2.0 * PI } else { t }
    }

    /// The u-axis direction (major axis direction).
    #[must_use]
    pub const fn u_axis(&self) -> Vec3 {
        self.u_axis
    }

    /// The v-axis direction (minor axis direction).
    #[must_use]
    pub const fn v_axis(&self) -> Vec3 {
        self.v_axis
    }

    /// The whole ellipse's axis-aligned bounding box, which also bounds any
    /// arc of it.
    #[must_use]
    pub fn aabb(&self) -> Aabb3 {
        conic_aabb(
            self.center,
            (self.semi_major, self.u_axis),
            (self.semi_minor, self.v_axis),
        )
    }

    /// The axis-aligned bounding box of the arc from angle `t0` to `t1`.
    #[must_use]
    pub fn arc_aabb(&self, t0: f64, t1: f64) -> Aabb3 {
        conic_arc_aabb(
            self.center,
            (self.semi_major, self.u_axis),
            (self.semi_minor, self.v_axis),
            (t0, t1),
        )
    }

    /// Create an ellipse with explicit basis vectors (for transform/copy).
    ///
    /// # Errors
    ///
    /// Returns an error if either semi-axis is not finite and positive.
    pub fn with_axes(
        center: Point3,
        normal: Vec3,
        semi_major: f64,
        semi_minor: f64,
        u_axis: Vec3,
        v_axis: Vec3,
    ) -> Result<Self, MathError> {
        if !(semi_major > 0.0
            && semi_major.is_finite()
            && semi_minor > 0.0
            && semi_minor.is_finite())
        {
            return Err(MathError::ParameterOutOfRange {
                value: if semi_major > 0.0 && semi_major.is_finite() {
                    semi_minor
                } else {
                    semi_major
                },
                min: 0.0,
                max: f64::INFINITY,
            });
        }
        Ok(Self {
            center,
            normal,
            semi_major,
            semi_minor,
            u_axis,
            v_axis,
        })
    }
}

/// The point of the ellipse `(x / e0)² + (y / e1)² = 1`, `e0 >= e1 > 0`,
/// nearest the point `(y0, y1)` with neither coordinate negative: it lies in
/// the same quadrant.
///
/// Off both axes the nearest point is `(r y0 / (σ + r - 1), y1 / σ)` with
/// `r = (e0 / e1)²` and `σ` the root `lagrange_root` finds. On the shorter
/// axis it is that axis's end. On the longer axis it leaves the axis while
/// the point lies within the evolute, `e0 y0 < e0² - e1²`, and is the
/// axis's end beyond.
fn nearest_in_quadrant((e0, e1): (f64, f64), (y0, y1): (f64, f64)) -> (f64, f64) {
    if y1 > 0.0 {
        if y0 > 0.0 {
            let ratio = e0 / e1;
            let r = ratio * ratio;
            let wider = (e0 - e1) * (e0 + e1) / (e1 * e1);
            let sigma = lagrange_root(r * (y0 / e0), wider, y1 / e1);
            (r * y0 / (sigma + wider), y1 / sigma)
        } else {
            (0.0, e1)
        }
    } else {
        let (reach, span) = (e0 * y0, (e0 - e1) * (e0 + e1));
        if reach < span {
            let c = reach / span;
            (e0 * c, e1 * c.madd(-c, 1.0).sqrt())
        } else {
            (e0, 0.0)
        }
    }
}

/// The root `σ` of `f(σ) = (n0 / (σ + d))² + (z1 / σ)² - 1` for `n0, z1 > 0`
/// and `d >= 0`, where `f` falls and bends up.
///
/// `σ` is one more than the Lagrange multiplier scaled to the shorter
/// semi-axis, so a root near nothing (a point a hair off the longer axis,
/// within the evolute) keeps its digits. The root lies between `z1` (where
/// the second term alone is one) and `1` for a point inside the ellipse,
/// and between `1` and `|(n0, z1)|` (where the two terms together are at
/// most one) for a point outside; both ends are positive. Newton starts at
/// `1`, where a point on the curve has its root, and each step that would
/// leave the bracket halves it instead; the bracket closes round the root
/// at every step, so the search ends on it. A square that underflows is
/// below the rounding of the sum it joins.
fn lagrange_root(n0: f64, d: f64, z1: f64) -> f64 {
    let at = |sigma: f64| {
        let (near, far) = (1.0 / (sigma + d), 1.0 / sigma);
        let (p, q) = (n0 * near, z1 * far);
        let (pp, qq) = (p * p, q * q);
        (pp + qq - 1.0, -2.0 * pp.madd(near, qq * far))
    };
    let mut sigma = 1.0;
    let (mut f, mut slope) = at(sigma);
    let (mut lo, mut hi) = if f < 0.0 {
        (z1, 1.0)
    } else {
        (1.0, n0.hypot(z1))
    };
    // Halving alone ends within the 2100 halvings a double's exponent range
    // allows; Newton ends far sooner.
    for _ in 0..2100 {
        if f > 0.0 {
            lo = sigma;
        } else if f < 0.0 {
            hi = sigma;
        } else {
            return sigma;
        }
        let newton = sigma - f / slope;
        // A bracket across orders of magnitude (a point near the centre or
        // far off) is halved in its exponent.
        let next = if newton > lo && newton < hi {
            newton
        } else if hi > 4.0 * lo {
            lo.sqrt() * hi.sqrt()
        } else {
            f64::midpoint(lo, hi)
        };
        if next <= lo || next >= hi || next.to_bits() == sigma.to_bits() {
            return sigma;
        }
        sigma = next;
        (f, slope) = at(sigma);
    }
    sigma
}

/// A 3D parabola defined by vertex, axis direction, and focal length.
///
/// Parameterized as `P(t) = vertex + (t²/(4f)) * axis_dir + t * u_axis`
/// where `f` is the focal length and `u_axis` is perpendicular to the axis
/// in the parabola plane.
///
/// The parameter `t` ranges over all reals; `t = 0` is the vertex.
#[derive(Debug, Clone)]
pub struct Parabola3D {
    vertex: Point3,
    axis_dir: Vec3,
    focal_length: f64,
    u_axis: Vec3,
}

impl Parabola3D {
    /// Creates a new parabola.
    ///
    /// `axis_dir` is the direction from vertex toward the interior of the
    /// parabola (the axis of symmetry). `focal_length` is the distance
    /// from vertex to focus.
    ///
    /// # Errors
    /// Returns an error if `focal_length` is not finite and positive or `axis_dir` is zero.
    pub fn new(vertex: Point3, axis_dir: Vec3, focal_length: f64) -> Result<Self, MathError> {
        if !(focal_length > 0.0 && focal_length.is_finite()) {
            return Err(MathError::ParameterOutOfRange {
                value: focal_length,
                min: f64::EPSILON,
                max: f64::MAX,
            });
        }
        let f = Frame3::from_normal(vertex, axis_dir)?;
        Ok(Self {
            vertex,
            axis_dir: f.z,
            focal_length,
            u_axis: f.x,
        })
    }

    /// Creates a parabola opening along `axis_dir`, with `t` running from
    /// the vertex along `u_axis`. Both are normalized, and `u_axis` is made
    /// perpendicular to `axis_dir`.
    ///
    /// # Errors
    /// Returns an error if `focal_length` is not finite and positive, or if either
    /// direction is zero or they are parallel.
    pub fn with_axes(
        vertex: Point3,
        axis_dir: Vec3,
        u_axis: Vec3,
        focal_length: f64,
    ) -> Result<Self, MathError> {
        if !(focal_length > 0.0 && focal_length.is_finite()) {
            return Err(MathError::ParameterOutOfRange {
                value: focal_length,
                min: f64::EPSILON,
                max: f64::MAX,
            });
        }
        let axis_dir = axis_dir.normalize()?;
        let u_axis = u_axis.square_part(axis_dir)?;
        Ok(Self {
            vertex,
            axis_dir,
            focal_length,
            u_axis,
        })
    }

    /// Evaluates the parabola at parameter `t`.
    ///
    /// At `t = 0` this returns the vertex.
    #[must_use]
    pub fn evaluate(&self, t: f64) -> Point3 {
        let along_axis = (t * t) / (4.0 * self.focal_length);
        self.vertex + self.axis_dir * along_axis + self.u_axis * t
    }

    /// Returns the tangent vector at parameter `t`.
    #[must_use]
    pub fn tangent(&self, t: f64) -> Vec3 {
        let d_axis = t / (2.0 * self.focal_length);
        self.axis_dir * d_axis + self.u_axis
    }

    /// Returns the curvature at parameter `t`.
    #[must_use]
    pub fn curvature(&self, t: f64) -> f64 {
        let two_f = 2.0 * self.focal_length;
        let ratio = t / two_f;
        let denom = ratio.madd(ratio, 1.0);
        1.0 / (two_f * denom.powf(1.5))
    }

    /// Returns the vertex.
    #[must_use]
    pub const fn vertex(&self) -> Point3 {
        self.vertex
    }

    /// Returns the focal length.
    #[must_use]
    pub const fn focal_length(&self) -> f64 {
        self.focal_length
    }

    /// Returns the axis direction (normalized).
    #[must_use]
    pub const fn axis_dir(&self) -> Vec3 {
        self.axis_dir
    }

    /// Returns the in-plane u-axis (perpendicular to `axis_dir`).
    /// At parameter `t`, the parabola is offset by `t * u_axis` from
    /// the symmetry axis.
    #[must_use]
    pub const fn u_axis(&self) -> Vec3 {
        self.u_axis
    }

    /// Returns the focus point.
    #[must_use]
    pub fn focus(&self) -> Point3 {
        self.vertex + self.axis_dir * self.focal_length
    }
}

/// A 3D hyperbola defined by center, axis, and two semi-axis lengths.
///
/// Parameterized as `P(t) = center + a * cosh(t) * u_axis + b * sinh(t) * v_axis`.
///
/// The parameter `t` ranges over all reals; `t = 0` gives the vertex
/// closest to center on the positive branch.
#[derive(Debug, Clone)]
pub struct Hyperbola3D {
    center: Point3,
    normal: Vec3,
    semi_major: f64,
    semi_minor: f64,
    u_axis: Vec3,
    v_axis: Vec3,
}

impl Hyperbola3D {
    /// Creates a new hyperbola.
    ///
    /// `semi_major` is the real semi-axis (distance from center to vertex),
    /// `semi_minor` is the imaginary semi-axis.
    ///
    /// # Errors
    /// Returns an error if either semi-axis is not finite and positive.
    pub fn new(
        center: Point3,
        normal: Vec3,
        semi_major: f64,
        semi_minor: f64,
    ) -> Result<Self, MathError> {
        if !(semi_major > 0.0
            && semi_major.is_finite()
            && semi_minor > 0.0
            && semi_minor.is_finite())
        {
            return Err(MathError::ParameterOutOfRange {
                value: if semi_major > 0.0 && semi_major.is_finite() {
                    semi_minor
                } else {
                    semi_major
                },
                min: f64::EPSILON,
                max: f64::MAX,
            });
        }
        let f = Frame3::from_normal(center, normal)?;
        Ok(Self {
            center,
            normal: f.z,
            semi_major,
            semi_minor,
            u_axis: f.x,
            v_axis: f.y,
        })
    }

    /// Creates a hyperbola with explicit in-plane axes: `u_axis` along the
    /// real semi-axis toward the branch `t` traces, `v_axis` along the
    /// imaginary one. Both are normalized, `v_axis` is made perpendicular
    /// to `u_axis`, and the normal is `u_axis × v_axis`.
    ///
    /// # Errors
    /// Returns an error if either semi-axis is not finite and positive, or if either
    /// direction is zero or they are parallel.
    pub fn with_axes(
        center: Point3,
        semi_major: f64,
        semi_minor: f64,
        u_axis: Vec3,
        v_axis: Vec3,
    ) -> Result<Self, MathError> {
        if !(semi_major > 0.0
            && semi_major.is_finite()
            && semi_minor > 0.0
            && semi_minor.is_finite())
        {
            return Err(MathError::ParameterOutOfRange {
                value: if semi_major > 0.0 && semi_major.is_finite() {
                    semi_minor
                } else {
                    semi_major
                },
                min: f64::EPSILON,
                max: f64::MAX,
            });
        }
        let u_axis = u_axis.normalize()?;
        let v_axis = v_axis.square_part(u_axis)?;
        Ok(Self {
            center,
            normal: u_axis.cross(v_axis),
            semi_major,
            semi_minor,
            u_axis,
            v_axis,
        })
    }

    /// Evaluates the hyperbola at parameter `t`.
    #[must_use]
    pub fn evaluate(&self, t: f64) -> Point3 {
        self.center
            + self.u_axis * (self.semi_major * t.cosh())
            + self.v_axis * (self.semi_minor * t.sinh())
    }

    /// Returns the tangent vector at parameter `t`.
    #[must_use]
    pub fn tangent(&self, t: f64) -> Vec3 {
        self.u_axis * (self.semi_major * t.sinh()) + self.v_axis * (self.semi_minor * t.cosh())
    }

    /// Returns the center.
    #[must_use]
    pub const fn center(&self) -> Point3 {
        self.center
    }

    /// Returns the semi-major axis (real axis).
    #[must_use]
    pub const fn semi_major(&self) -> f64 {
        self.semi_major
    }

    /// Returns the semi-minor axis (imaginary axis).
    #[must_use]
    pub const fn semi_minor(&self) -> f64 {
        self.semi_minor
    }

    /// Returns the normal (axis perpendicular to the hyperbola plane).
    #[must_use]
    pub const fn normal(&self) -> Vec3 {
        self.normal
    }

    /// Returns the in-plane u-axis (real semi-axis direction).
    /// At parameter `t`, the hyperbola is at offset
    /// `semi_major * cosh(t) * u_axis + semi_minor * sinh(t) * v_axis`
    /// from the center.
    #[must_use]
    pub const fn u_axis(&self) -> Vec3 {
        self.u_axis
    }

    /// Returns the in-plane v-axis (imaginary semi-axis direction).
    #[must_use]
    pub const fn v_axis(&self) -> Vec3 {
        self.v_axis
    }

    /// Returns the eccentricity: `e = sqrt(1 + (b/a)²)`.
    #[must_use]
    pub fn eccentricity(&self) -> f64 {
        let ratio = self.semi_minor / self.semi_major;
        ratio.madd(ratio, 1.0).sqrt()
    }

    /// Returns the two foci.
    #[must_use]
    pub fn foci(&self) -> (Point3, Point3) {
        let c = self.semi_major.hypot(self.semi_minor);
        (
            self.center + self.u_axis * c,
            self.center + self.u_axis * (-c),
        )
    }
}

#[cfg(test)]
mod tests;
