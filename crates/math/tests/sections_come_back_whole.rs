//! The section of two B-spline surfaces comes back in as many pieces as it
//! has, each run through once.
#![allow(clippy::unwrap_used)]

use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::intersection::intersect_nurbs_nurbs;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::Point3;

/// A curved sheet over `|x| <= half`, `0 <= y <= long`, its parameters over
/// `spans`.
fn wavy_sheet(half: f64, long: f64, spans: (f64, f64)) -> NurbsSurface {
    let along = |x: f64| if x == 0.0 { -1.0 } else { 1.0 };
    let net = [-half, 0.0, half]
        .map(|x| {
            [(0.0, 0.0), (long / 2.0, 0.0), (long, 1.0)]
                .map(|(y, up)| {
                    let z = -0.1 * half * along(x)
                        + 0.1 * half * up
                        + 0.05 * half * x * y / (half * long);
                    Point3::new(x, y, z)
                })
                .to_vec()
        })
        .to_vec();
    let knots = |span: f64| vec![0.0, 0.0, 0.0, span, span, span];
    NurbsSurface::new(
        2,
        2,
        knots(spans.0),
        knots(spans.1),
        net,
        vec![vec![1.0; 3]; 3],
    )
    .unwrap()
}

/// An upright wall over a plan of control points, 40 to either side of z = 0.
fn wall_over(
    degree: usize,
    knots: Vec<f64>,
    plan: &[(f64, f64)],
    weights: &[f64],
    height: f64,
) -> NurbsSurface {
    NurbsSurface::new(
        degree,
        1,
        knots,
        vec![0.0, 0.0, height, height],
        plan.iter()
            .map(|&(x, y)| [-40.0, 40.0].map(|z| Point3::new(x, y, z)).to_vec())
            .collect(),
        weights.iter().map(|&w| vec![w; 2]).collect(),
    )
    .unwrap()
}

/// An upright wall round an ellipse of the two radii, turned by `turn`, its
/// parameter round over `span`.
fn round_wall(
    centre: (f64, f64),
    radii: (f64, f64),
    turn: f64,
    span: f64,
    height: f64,
) -> NurbsSurface {
    let half = std::f64::consts::FRAC_1_SQRT_2;
    let plan: Vec<(f64, f64)> = (0..9)
        .map(|k| {
            let a = std::f64::consts::FRAC_PI_4 * f64::from(k % 8);
            let out = if k % 2 == 0 { 1.0 } else { 1.0 / half };
            let (x, y) = (radii.0 * out * a.cos(), radii.1 * out * a.sin());
            (
                centre.0 + x * turn.cos() - y * turn.sin(),
                centre.1 + x * turn.sin() + y * turn.cos(),
            )
        })
        .collect();
    let weights: Vec<f64> = (0..9)
        .map(|k| if k % 2 == 0 { 1.0 } else { half })
        .collect();
    let knots = [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4]
        .map(|k| f64::from(k) / 4.0 * span)
        .to_vec();
    wall_over(2, knots, &plan, &weights, height)
}

fn length_of(curve: &NurbsCurve) -> f64 {
    let (t0, t1) = curve.domain();
    let at = |k: i32| curve.evaluate(t0 + (t1 - t0) * f64::from(k) / 4000.0);
    (0..4000).map(|k| (at(k + 1) - at(k)).length()).sum()
}

/// A round wall that touches both long edges of a sheet cuts it in one closed
/// section: the marches end on the edge beside the touch, where wall and edge
/// come within the tolerance of each other, and are joined across it. A wall
/// that stands out over both edges leaves two sections.
#[test]
fn a_section_that_touches_a_patch_edge_stays_whole() {
    for r in [20.0, 50.0] {
        for (spans, round, height) in [
            ((2.0 * r, 4.0 * r), std::f64::consts::TAU * r, 80.0),
            ((1.0, 1.0), 1.0, 1.0),
        ] {
            let sheet = wavy_sheet(r, 4.0 * r, spans);
            for (past, count) in [(-1e-7, 1), (0.0, 1), (1e-7, 1), (1e-3, 2)] {
                let wall = round_wall((0.0, 2.0 * r), (r + past, r + past), 0.0, round, height);
                for (a, b, order) in [
                    (&sheet, &wall, "sheet first"),
                    (&wall, &sheet, "wall first"),
                ] {
                    let case = format!("radius {r}, {past} over, spans {spans:?}, {order}");
                    let curves = intersect_nurbs_nurbs(a, b, 32, 0.01).unwrap();
                    assert_eq!(curves.len(), count, "{case}");
                    if count == 1 {
                        let curve = &curves[0].curve;
                        let (t0, t1) = curve.domain();
                        let gap = (curve.evaluate(t1) - curve.evaluate(t0)).length();
                        assert!(gap < 1e-6, "{case}: open by {gap}");
                    }
                }
            }
        }
    }
}

/// A march stops a little short of a sharp fold of a wall and another goes on
/// past it, so the gap between the two runs on along one of them alone.
#[test]
fn a_section_over_a_sharp_fold_stays_whole() {
    let l = 30.0;
    let sheet = wavy_sheet(0.5 * l, l, (1.0, 1.0));
    for turn in [80.0_f64, 100.0, 120.0] {
        let half = (180.0 - turn).to_radians() / 2.0;
        let leg = 0.4 * l;
        let tip = (0.013 * l, 0.2 * l + (leg * half.cos()).max(0.2 * l));
        for at in [0.5, 0.37] {
            let (one, two) = (2.0 * leg * at, 2.0 * leg * (1.0 - at));
            let plan = [
                (tip.0 - one * half.sin(), tip.1 - one * half.cos()),
                tip,
                (tip.0 + two * half.sin(), tip.1 - two * half.cos()),
            ];
            let wall = wall_over(1, vec![0.0, 0.0, at, 1.0, 1.0], &plan, &[1.0; 3], 1.0);
            let curves = intersect_nurbs_nurbs(&wall, &sheet, 32, 0.01).unwrap();
            assert_eq!(curves.len(), 1, "a fold of {turn} degrees at {at}");
        }
    }
}

/// A march of long steps round a narrow loop closes it at its seed, once
/// round, and not on the loop's other side.
#[test]
fn a_march_round_a_narrow_loop_closes_once_round() {
    let sheet = wavy_sheet(30.0, 60.0, (60.0, 60.0));
    for radii in [(0.6, 7.65), (1.0, 12.0)] {
        for turn in [0.0, 0.4, 0.9, 1.3, 2.2] {
            let wall = round_wall((3.0, 28.0), radii, turn, 6.0, 60.0);
            for (a, b, order) in [
                (&sheet, &wall, "sheet first"),
                (&wall, &sheet, "wall first"),
            ] {
                let case = format!("radii {radii:?}, turn {turn}, {order}");
                let curves = intersect_nurbs_nurbs(a, b, 32, 0.01).unwrap();
                assert_eq!(curves.len(), 1, "{case}");
                // Longer than the loop's plan, by no more than the sheet leans.
                let plan: f64 = {
                    let at = |k: i32| {
                        let a = std::f64::consts::TAU * f64::from(k) / 4000.0;
                        (radii.0 * a.cos(), radii.1 * a.sin())
                    };
                    (0..4000)
                        .map(|k| (at(k + 1).0 - at(k).0).hypot(at(k + 1).1 - at(k).1))
                        .sum()
                };
                let long = length_of(&curves[0].curve) / plan;
                assert!((0.999..1.1).contains(&long), "{case}: {long} times round");
            }
        }
    }
}
