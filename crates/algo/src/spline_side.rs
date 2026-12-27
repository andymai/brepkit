//! The crossings of a plane by a B-spline curve that samples of its side of
//! the plane step over.

use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::vec::Point3;

/// Golden-section steps that place the bottom of a dip: they narrow two
/// sample steps to under a millionth of one.
const STEPS: usize = 30;

/// Adds to `samples`, each a parameter and its `side`, in order, a sample
/// inside each dip: a run between two neighbours on one side of the plane in
/// which the curve passes to the other side, more than `depth` past it, and
/// comes back.
///
/// `side` is linear in the point, so the curve crosses the plane at most as
/// often as its control polygon does. Where the samples show all of those
/// crossings but one at most, no dip is left and `at` is not called.
pub fn add_dips(
    curve: &NurbsCurve,
    samples: &mut Vec<(f64, f64)>,
    at: impl Fn(f64) -> Point3,
    side: impl Fn(Point3) -> f64,
    depth: f64,
) {
    let mut last = 0.0_f64;
    let mut allowed = 0_usize;
    for (&p, &w) in curve.control_points().iter().zip(curve.weights()) {
        if w <= 0.0 {
            allowed = usize::MAX;
            break;
        }
        let s = side(p);
        if s != 0.0 {
            allowed += usize::from(last * s < 0.0);
            last = s;
        }
    }
    let below = |s: f64| s < 0.0;
    let shown = samples
        .windows(2)
        .filter(|w| below(w[0].1) != below(w[1].1))
        .count();
    if allowed < shown + 2 {
        return;
    }

    let mut found = Vec::new();
    for run in samples.chunk_by(|a, b| below(a.1) == below(b.1)) {
        if run.len() < 2 {
            continue;
        }
        for (i, &(_, s)) in run.iter().enumerate() {
            let (before, after) = (i.saturating_sub(1), (i + 1).min(run.len() - 1));
            if s.abs() > run[before].1.abs() || s.abs() > run[after].1.abs() {
                continue;
            }
            let height = |t: f64| {
                let s_t = side(at(t));
                (s_t, if below(s) { -s_t } else { s_t })
            };
            let (mut lo, mut hi) = (run[before].0, run[after].0);
            let ratio = 0.5 * (5.0_f64.sqrt() - 1.0);
            let probe = |lo: f64, hi: f64| (hi - ratio * (hi - lo), lo + ratio * (hi - lo));
            let (mut a, mut b) = probe(lo, hi);
            let (mut at_a, mut at_b) = (height(a), height(b));
            for _ in 0..STEPS {
                let (t, (s_t, h)) = if at_a.1 < at_b.1 {
                    (a, at_a)
                } else {
                    (b, at_b)
                };
                if h < -depth {
                    found.push((t, s_t));
                    break;
                }
                if at_a.1 < at_b.1 {
                    hi = b;
                    (b, at_b) = (a, at_a);
                    a = probe(lo, hi).0;
                    at_a = height(a);
                } else {
                    lo = a;
                    (a, at_a) = (b, at_b);
                    b = probe(lo, hi).1;
                    at_b = height(b);
                }
            }
        }
    }
    if found.is_empty() {
        return;
    }
    let descending = samples.first().map(|s| s.0) > samples.last().map(|s| s.0);
    samples.append(&mut found);
    samples.sort_by(|x, y| x.0.total_cmp(&y.0));
    if descending {
        samples.reverse();
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use brepkit_math::madd::Madd;

    fn wave() -> NurbsCurve {
        let heights = [0.0, 3.0, -2.0, 2.5, 0.4, 0.9, -1.5, 1.0];
        NurbsCurve::new(
            3,
            vec![0.0, 0.0, 0.0, 0.0, 0.2, 0.45, 0.6, 0.8, 1.0, 1.0, 1.0, 1.0],
            heights
                .iter()
                .enumerate()
                .map(|(i, &y)| Point3::new(f64::from(i as u32), y, 0.0))
                .collect(),
            vec![1.0, 2.0, 0.7, 1.0, 1.5, 1.0, 0.5, 1.0],
        )
        .unwrap()
    }

    fn sampled(curve: &NurbsCurve, n: u32, (t0, t1): (f64, f64), y: f64) -> Vec<(f64, f64)> {
        (0..=n)
            .map(|i| {
                let t = (t1 - t0).madd(f64::from(i) / f64::from(n), t0);
                (t, curve.evaluate(t).y() - y)
            })
            .collect()
    }

    fn crossings(samples: &[(f64, f64)]) -> usize {
        samples
            .windows(2)
            .filter(|w| (w[0].1 < 0.0) != (w[1].1 < 0.0))
            .count()
    }

    /// Lines at heights all across a wave, four of them within a hair of each
    /// crest and trough, cross it as often read at 16 steps with the dips
    /// added as at 40,000 steps, whichever way its parameter runs.
    #[test]
    fn dips_bring_back_every_crossing_between_samples() {
        let curve = wave();
        let fine = sampled(&curve, 40_000, (0.0, 1.0), 0.0);
        let mut heights: Vec<f64> = (0..200).map(|k| f64::from(k).madd(0.02, -2.0)).collect();
        for w in fine.windows(3) {
            if (w[1].1 - w[0].1) * (w[2].1 - w[1].1) < 0.0 {
                heights.extend([-1e-3, -1e-5, 1e-5, 1e-3].map(|off| w[1].1 + off));
            }
        }
        assert!(heights.len() >= 200 + 4 * 4, "{} heights", heights.len());
        let mut missed = 0;
        for y in heights {
            let above: Vec<_> = fine.iter().map(|&(t, s)| (t, s - y)).collect();
            let expected = crossings(&above);
            for range in [(0.0, 1.0), (1.0, 0.0)] {
                let mut samples = sampled(&curve, 16, range, y);
                missed += usize::from(crossings(&samples) != expected);
                add_dips(
                    &curve,
                    &mut samples,
                    |t| curve.evaluate(t),
                    |p| p.y() - y,
                    1e-7,
                );
                assert_eq!(crossings(&samples), expected, "at {y} over {range:?}");
                assert!(
                    samples
                        .windows(2)
                        .all(|w| (w[0].0 < w[1].0) == (range.0 < range.1)),
                    "at {y} over {range:?}: out of order"
                );
            }
        }
        assert!(missed > 0, "16 steps alone miss no crossing");
    }

    /// A curve whose control polygon crosses the plane once has no dip to
    /// look for, and is not evaluated again.
    #[test]
    fn a_curve_with_no_room_for_a_dip_is_not_searched() {
        let curve = wave();
        let mut samples = sampled(&curve, 16, (0.0, 1.0), 0.0);
        for (p, s) in &mut samples {
            *s = curve.evaluate(*p).x() - 3.3;
        }
        let before = samples.clone();
        let searched = std::cell::Cell::new(false);
        add_dips(
            &curve,
            &mut samples,
            |t| {
                searched.set(true);
                curve.evaluate(t)
            },
            |p| p.x() - 3.3,
            1e-7,
        );
        assert_eq!(samples, before);
        assert!(!searched.get());
    }

    /// A dip no deeper than the tolerance asked for is a touch, not two
    /// crossings.
    #[test]
    fn a_dip_within_the_depth_is_no_crossing() {
        let curve = wave();
        let crest = sampled(&curve, 40_000, (0.0, 0.3), 0.0)
            .into_iter()
            .fold(f64::NEG_INFINITY, |m, (_, y)| m.max(y));
        for (depth, expected) in [(1e-4, 0), (1e-6, 2)] {
            let y = crest - 1e-5;
            let mut samples = sampled(&curve, 16, (0.0, 0.3), y);
            assert_eq!(crossings(&samples), 0);
            add_dips(
                &curve,
                &mut samples,
                |t| curve.evaluate(t),
                |p| p.y() - y,
                depth,
            );
            assert_eq!(crossings(&samples), expected, "depth {depth}");
        }
    }
}
