//! Pipe sweep: sweep a profile along a path with optional scaling guide.
//!
//! Extends the basic sweep by allowing a guide curve that controls
//! profile scaling along the path.

use brepkit_math::madd::Madd;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::tolerance::Tolerance;
use brepkit_math::vec::Point3;
use brepkit_topology::Topology;
use brepkit_topology::face::FaceId;
use brepkit_topology::solid::SolidId;

/// Sweep a profile along a path with scaling controlled by a guide curve.
///
/// The guide curve defines how the profile scales at each point along
/// the path. The scale factor at parameter `t` is the distance from
/// the guide curve to the path curve at that parameter, divided by
/// the initial distance (at `t=0`). This means the profile starts at
/// its original size and scales proportionally along the path.
///
/// If no guide is provided, this is [`crate::sweep::sweep`].
///
/// Every profile edge sweeps walls on its own curve. The profile surface may be
/// planar or curved: only its boundary is swept, and each end is closed by the
/// profile's own surface.
///
/// # Errors
///
/// Returns an error if the path is too short, the guide curve starts on the
/// path or meets it, or a section boundary cannot be capped.
pub fn pipe(
    topo: &mut Topology,
    profile: FaceId,
    path: &NurbsCurve,
    guide: Option<&NurbsCurve>,
) -> Result<SolidId, crate::OperationsError> {
    if path.control_points().len() < 2 {
        return Err(crate::OperationsError::InvalidInput {
            reason: "pipe path must have at least 2 control points".into(),
        });
    }
    let Some(guide) = guide else {
        return crate::sweep::sweep(topo, profile, path);
    };

    let (g0, g1) = guide.domain();
    let distance = {
        let (path, guide) = (path.clone(), guide.clone());
        let (p0, p1) = path.domain();
        move |t: f64| {
            (guide.evaluate((g1 - g0).madd(t, g0)) - path.evaluate((p1 - p0).madd(t, p0))).length()
        }
    };
    let first = distance(0.0);
    if first < Tolerance::new().linear {
        return Err(crate::OperationsError::InvalidInput {
            reason: "guide curve coincides with path at t=0 (zero initial distance)".into(),
        });
    }
    if meets(path, guide)? {
        return Err(crate::OperationsError::InvalidInput {
            reason: "guide curve meets the path, which leaves a section without size".into(),
        });
    }
    let bends = guide
        .knots()
        .iter()
        .map(|&k| (k - g0) / (g1 - g0))
        .collect();
    crate::sweep::sweep_scaled(topo, profile, path, move |t| distance(t) / first, bends)
}

/// Whether two curves, each run over the whole of its domain at an even pace,
/// come within the linear tolerance of each other at one time.
///
/// Neither moves faster than its Bezier pieces' control points allow, so a
/// stretch whose middle keeps them farther apart than both can cover in half of
/// it holds no meeting. Each other stretch is halved.
fn meets(a: &NurbsCurve, b: &NurbsCurve) -> Result<bool, crate::OperationsError> {
    // Curves this near for this much of their way are left to the sweep.
    const MOST_STRETCHES: usize = 4096;
    let tol = Tolerance::new().linear;
    let (a, b) = (paced_pieces(a)?, paced_pieces(b)?);
    let mut ends: Vec<f64> = a.iter().chain(&b).map(|piece| piece.to).collect();
    ends.sort_by(f64::total_cmp);
    let mut from = 0.0;
    let mut open = Vec::with_capacity(ends.len());
    for to in ends {
        if to > from {
            open.push((from, to));
            from = to;
        }
    }
    let at = |pieces: &[Paced], t: f64| -> Option<(Point3, f64)> {
        let i = pieces.partition_point(|piece| piece.to < t);
        let piece = pieces.get(i.min(pieces.len().checked_sub(1)?))?;
        let (d0, d1) = piece.curve.domain();
        let f = (t - piece.from) / (piece.to - piece.from);
        Some((piece.curve.evaluate((d1 - d0).madd(f, d0)), piece.fastest))
    };
    while !open.is_empty() && open.len() <= MOST_STRETCHES {
        let mut halves = Vec::with_capacity(2 * open.len());
        for &(from, to) in &open {
            let middle = f64::midpoint(from, to);
            let (Some((p, fast_p)), Some((q, fast_q))) = (at(&a, middle), at(&b, middle)) else {
                continue;
            };
            let apart = (p - q).length();
            if apart <= tol {
                return Ok(true);
            }
            if apart <= (fast_p + fast_q) * (middle - from) {
                halves.extend([(from, middle), (middle, to)]);
            }
        }
        open = halves;
    }
    Ok(false)
}

/// A Bezier piece of a curve that runs over `[0, 1]` at an even pace, and a
/// bound on its speed.
struct Paced {
    curve: NurbsCurve,
    from: f64,
    to: f64,
    fastest: f64,
}

fn paced_pieces(curve: &NurbsCurve) -> Result<Vec<Paced>, crate::OperationsError> {
    let (d0, d1) = curve.domain();
    let pieces = brepkit_math::nurbs::decompose::curve_to_bezier_segments(curve)?;
    Ok(pieces
        .into_iter()
        .map(|curve| {
            let (a, b) = curve.domain();
            let (from, to) = ((a - d0) / (d1 - d0), (b - d0) / (d1 - d0));
            let ends = (f64::INFINITY, 0.0_f64);
            let weights = curve.weights().iter();
            let (least, most) = weights.fold(ends, |(x, y), &w| (x.min(w), y.max(w)));
            let steps = curve.control_points().windows(2);
            let step = steps.map(|w| (w[1] - w[0]).length()).fold(0.0, f64::max);
            #[allow(clippy::cast_precision_loss)]
            let fastest = curve.degree() as f64 * (most / least).powi(2) * step / (to - from);
            Paced {
                curve,
                from,
                to,
                fastest,
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use brepkit_math::nurbs::curve::NurbsCurve;
    use brepkit_math::vec::Point3;
    use brepkit_topology::Topology;
    use brepkit_topology::face::FaceSurface;
    use brepkit_topology::test_utils::make_unit_square_face;

    use super::*;

    fn straight_z_path(length: f64) -> NurbsCurve {
        NurbsCurve::new(
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.0, length)],
            vec![1.0, 1.0],
        )
        .unwrap()
    }

    fn diverging_guide(start_dist: f64, end_dist: f64) -> NurbsCurve {
        NurbsCurve::new(
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![
                Point3::new(start_dist, 0.0, 0.0),
                Point3::new(end_dist, 0.0, 2.0),
            ],
            vec![1.0, 1.0],
        )
        .unwrap()
    }

    /// A curve_split sub-path carries a shifted domain; raw [0,1] sampling
    /// would extrapolate its clamped end spans and sweep the wrong length.
    /// Discriminating: fails with `path.evaluate(k / n)` sampling.
    #[test]
    fn pipe_shifted_domain_path_matches_unit_domain() {
        let mut topo = Topology::new();
        let face = make_unit_square_face(&mut topo);
        let path = straight_z_path(2.0);
        let unit = pipe(&mut topo, face, &path, None).unwrap();
        let unit_vol = crate::measure::solid_volume(&topo, unit, 0.05).unwrap();

        // Same geometry, domain [2, 3].
        let shifted_path = NurbsCurve::new(
            1,
            vec![2.0, 2.0, 3.0, 3.0],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.0, 2.0)],
            vec![1.0, 1.0],
        )
        .unwrap();
        let mut topo2 = Topology::new();
        let face2 = make_unit_square_face(&mut topo2);
        let shifted = pipe(&mut topo2, face2, &shifted_path, None).unwrap();
        let shifted_vol = crate::measure::solid_volume(&topo2, shifted, 0.05).unwrap();

        assert!(
            (unit_vol - shifted_vol).abs() < 1e-6,
            "shifted-domain path must sweep identically: unit={unit_vol} shifted={shifted_vol}"
        );
        // Volume alone cannot catch a TRANSLATED tube (raw sampling
        // extrapolates the clamped end spans into a same-length pipe at the
        // wrong position); the solid must actually start at the path start.
        let mut z_min = f64::INFINITY;
        for fid in brepkit_topology::explorer::solid_faces(&topo2, shifted).unwrap() {
            let face = topo2.face(fid).unwrap();
            for oe in topo2.wire(face.outer_wire()).unwrap().edges() {
                let e = topo2.edge(oe.edge()).unwrap();
                for vid in [e.start(), e.end()] {
                    z_min = z_min.min(topo2.vertex(vid).unwrap().point().z());
                }
            }
        }
        assert!(
            z_min.abs() < 1e-9,
            "shifted-domain pipe must start at the path start (z=0), got z_min={z_min}"
        );
    }

    #[test]
    fn pipe_without_guide_is_like_sweep() {
        let mut topo = Topology::new();
        let face = make_unit_square_face(&mut topo);
        let path = straight_z_path(2.0);

        let solid = pipe(&mut topo, face, &path, None).unwrap();

        let s = topo.solid(solid).unwrap();
        let sh = topo.shell(s.outer_shell()).unwrap();
        assert!(!sh.faces().is_empty(), "pipe should produce faces");

        let vol = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();
        assert!(vol > 0.5, "pipe should have positive volume, got {vol}");
    }

    #[test]
    fn pipe_with_expanding_guide() {
        let mut topo = Topology::new();
        let face = make_unit_square_face(&mut topo);
        let path = straight_z_path(2.0);
        let guide = diverging_guide(1.0, 2.0); // Scale doubles along path.

        let solid = pipe(&mut topo, face, &path, Some(&guide)).unwrap();

        let s = topo.solid(solid).unwrap();
        let sh = topo.shell(s.outer_shell()).unwrap();
        assert!(!sh.faces().is_empty());

        let vol = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();
        assert!(
            vol > 0.5,
            "guided pipe should have positive volume, got {vol}"
        );
    }

    #[test]
    fn pipe_with_contracting_guide() {
        let mut topo = Topology::new();
        let face = make_unit_square_face(&mut topo);
        let path = straight_z_path(2.0);
        let guide = diverging_guide(2.0, 1.0); // Scale halves along path.

        let solid = pipe(&mut topo, face, &path, Some(&guide)).unwrap();

        let vol = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();
        assert!(
            vol > 0.1,
            "contracting pipe should have positive volume, got {vol}"
        );
    }

    #[test]
    fn pipe_guide_at_origin_error() {
        let mut topo = Topology::new();
        let face = make_unit_square_face(&mut topo);
        let path = straight_z_path(2.0);

        // Guide starts at the same point as the path (distance = 0).
        let guide = NurbsCurve::new(
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 2.0)],
            vec![1.0, 1.0],
        )
        .unwrap();

        assert!(pipe(&mut topo, face, &path, Some(&guide)).is_err());
    }

    #[test]
    fn pipe_short_path_error() {
        let mut topo = Topology::new();
        let face = make_unit_square_face(&mut topo);

        let path = NurbsCurve::new(
            0,
            vec![0.0, 1.0],
            vec![Point3::new(0.0, 0.0, 0.0)],
            vec![1.0],
        )
        .unwrap();

        assert!(pipe(&mut topo, face, &path, None).is_err());
    }

    #[test]
    fn pipe_cw_profile_produces_correct_solid() {
        let path = straight_z_path(3.0);
        crate::test_helpers::assert_cw_profile_produces_valid_solid(
            |topo, face| pipe(topo, face, &path, None).unwrap(),
            3.0,
            0.05,
        );
    }

    /// Translation invariance for CW-wound pipe.
    #[test]
    fn pipe_cw_profile_translation_invariant() {
        use brepkit_topology::test_utils::make_cw_unit_square_face;

        let mut topo1 = Topology::new();
        let face1 = make_cw_unit_square_face(&mut topo1);
        let path1 = straight_z_path(3.0);
        let solid1 = pipe(&mut topo1, face1, &path1, None).unwrap();
        let vol1 = crate::measure::solid_volume(&topo1, solid1, 0.1).unwrap();

        let mut topo2 = Topology::new();
        let face2 = make_cw_unit_square_face(&mut topo2);
        let path2 = straight_z_path(3.0);
        let solid2 = pipe(&mut topo2, face2, &path2, None).unwrap();
        crate::transform::transform_solid(
            &mut topo2,
            solid2,
            &brepkit_math::mat::Mat4::translation(1000.0, 1000.0, 1000.0),
        )
        .unwrap();
        let vol2 = crate::measure::solid_volume(&topo2, solid2, 0.1).unwrap();

        let rel_err = (vol1 - vol2).abs() / vol1.max(1e-12);
        assert!(
            rel_err < 0.01,
            "CW pipe volumes should match: origin={vol1}, translated={vol2}, \
             rel_err={rel_err:.2e}"
        );
    }

    #[test]
    fn pipe_planar_profile_caps_are_planar() {
        // Regression: a planar profile must still produce flat `Plane` caps
        // (pipe has no straight-extrude fast path, so this exercises the cap
        // code directly).
        let mut topo = Topology::new();
        let profile = make_unit_square_face(&mut topo);
        let path = straight_z_path(3.0);
        let solid = pipe(&mut topo, profile, &path, None).unwrap();
        let sh = topo
            .shell(topo.solid(solid).unwrap().outer_shell())
            .unwrap();
        let planar = sh
            .faces()
            .iter()
            .filter(|&&fid| topo.face(fid).unwrap().surface().is_planar())
            .count();
        assert_eq!(planar, sh.faces().len(), "planar pipe stays all-planar");
    }

    #[test]
    fn pipe_nonplanar_saddle_profile_is_valid_solid() {
        // A non-planar (saddle) profile piped along a straight path: previously
        // rejected by the planar-only gate, now closed with bilinear caps.
        let mut topo = Topology::new();
        let profile = crate::test_helpers::make_saddle_profile(&mut topo, 2.0);
        assert!(!topo.face(profile).unwrap().surface().is_planar());
        let path = straight_z_path(6.0);

        let solid = pipe(&mut topo, profile, &path, None).unwrap();
        let sh = topo
            .shell(topo.solid(solid).unwrap().outer_shell())
            .unwrap();
        let nurbs_caps = sh
            .faces()
            .iter()
            .filter(|&&fid| matches!(topo.face(fid).unwrap().surface(), FaceSurface::Nurbs(_)))
            .count();
        assert_eq!(
            nurbs_caps, 2,
            "non-planar ring caps are bilinear NURBS fills"
        );

        assert!(
            crate::validate::validate_solid(&topo, solid)
                .unwrap()
                .is_valid(),
            "non-planar pipe must be a valid solid"
        );
        let vol = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();
        assert!(
            vol > 85.0 && vol < 110.0,
            "non-planar pipe volume out of expected range, got {vol}"
        );
    }
}
