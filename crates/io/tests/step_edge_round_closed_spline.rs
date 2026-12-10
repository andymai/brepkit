//! A prism whose outline is one closed B-spline, written as some writers
//! write it: each edge of the outline carries the whole closed curve, one
//! running from the curve's closure to a point on it, the other from that
//! point on round to the closure, the long way. Read from its vertices
//! alone, the long edge's span is ambiguous (a closed curve's closure is
//! both of its ends), and the shorter way was taken: the edge ran back over
//! the first one, the outline lost most of its area and the part read
//! valid but far too light. Each edge is cut to the run its sense gives,
//! and the part reads at its outline's area times its height.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "support/step_text.rs"]
mod step_text;

use brepkit_io::step::reader::read_step;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::vec::Point3;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use step_text::StepText;

const HEIGHT: f64 = 5.0;

/// The outline's control points, its first and last one point (the curve
/// closes there), round counter-clockwise.
const POLE: [[f64; 2]; 9] = [
    [10.0, 0.0],
    [10.0, 6.0],
    [4.0, 10.0],
    [-6.0, 9.0],
    [-10.0, 0.0],
    [-6.0, -9.0],
    [4.0, -10.0],
    [10.0, -6.0],
    [10.0, 0.0],
];
const KNOTS: [f64; 13] = [
    0.0,
    0.0,
    0.0,
    0.0,
    1.0 / 6.0,
    2.0 / 6.0,
    3.0 / 6.0,
    4.0 / 6.0,
    5.0 / 6.0,
    1.0,
    1.0,
    1.0,
    1.0,
];

/// Where the outline is split: a point a third of the way round.
const SPLIT: f64 = 0.3;

fn outline(z: f64) -> NurbsCurve {
    NurbsCurve::new(
        3,
        KNOTS.to_vec(),
        POLE.iter().map(|p| Point3::new(p[0], p[1], z)).collect(),
        vec![1.0; POLE.len()],
    )
    .unwrap()
}

/// The closed curve at height `z` as a STEP record.
fn curve_record(s: &mut StepText, z: f64) -> u64 {
    let points: Vec<String> = POLE
        .iter()
        .map(|p| format!("#{}", s.point([p[0], p[1], z])))
        .collect();
    s.add(format!(
        "B_SPLINE_CURVE_WITH_KNOTS('',3,({}),.UNSPECIFIED.,.F.,.F.,(4,1,1,1,1,1,4),\
         (0.,0.166666666666667,0.333333333333333,0.5,0.666666666666667,0.833333333333333,1.),\
         .UNSPECIFIED.)",
        points.join(",")
    ))
}

fn prism() -> String {
    let mut s = StepText::new();
    let split = outline(0.0).evaluate(SPLIT);
    let a = [POLE[0][0], POLE[0][1]];
    let b = [split.x(), split.y()];
    let (a0, b0) = (s.vertex([a[0], a[1], 0.0]), s.vertex([b[0], b[1], 0.0]));
    let (a1, b1) = (
        s.vertex([a[0], a[1], HEIGHT]),
        s.vertex([b[0], b[1], HEIGHT]),
    );
    let (bottom_c, top_c) = (curve_record(&mut s, 0.0), curve_record(&mut s, HEIGHT));
    // Each edge carries the whole closed curve, run with its sense from its
    // start vertex to its end.
    let near0 = s.edge(a0, b0, bottom_c);
    let far0 = s.edge(b0, a0, bottom_c);
    let near1 = s.edge(a1, b1, top_c);
    let far1 = s.edge(b1, a1, top_c);
    let up_a_line = s.line([a[0], a[1], 0.0], [0.0, 0.0, 1.0]);
    let up_a = s.edge(a0, a1, up_a_line);
    let up_b_line = s.line([b[0], b[1], 0.0], [0.0, 0.0, 1.0]);
    let up_b = s.edge(b0, b1, up_b_line);

    let bottom_plane = s.plane([0.0; 3], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]);
    let bottom_loop = s.edge_loop(&[(far0, false), (near0, false)]);
    let bottom = s.face(&[bottom_loop], bottom_plane, true);
    let top_plane = s.plane([0.0, 0.0, HEIGHT], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
    let top_loop = s.edge_loop(&[(near1, true), (far1, true)]);
    let top = s.face(&[top_loop], top_plane, true);

    // The wall: the closed curve swept up, its normal the curve's tangent
    // crossed with the sweep, outward round a counter-clockwise outline.
    let up = s.direction([0.0, 0.0, 1.0]);
    let sweep = s.add(format!("VECTOR('',#{up},1.)"));
    let wall_surface = s.add(format!(
        "SURFACE_OF_LINEAR_EXTRUSION('',#{bottom_c},#{sweep})"
    ));
    let near_loop = s.edge_loop(&[(near0, true), (up_b, true), (near1, false), (up_a, false)]);
    let near_wall = s.face(&[near_loop], wall_surface, true);
    let far_loop = s.edge_loop(&[(far0, true), (up_a, true), (far1, false), (up_b, false)]);
    let far_wall = s.face(&[far_loop], wall_surface, true);

    let solid = s.solid(&[bottom, top, near_wall, far_wall]);
    let origin = s.placement([0.0; 3], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
    s.representation("ADVANCED_BREP_SHAPE_REPRESENTATION", &[origin, solid]);
    s.finish()
}

/// The outline's area, by the shoelace over a fine sampling of the curve.
fn outline_area() -> f64 {
    let curve = outline(0.0);
    let n = 200_000;
    let mut area = 0.0;
    let mut prev = curve.evaluate(0.0);
    for k in 1..=n {
        let p = curve.evaluate(f64::from(k) / f64::from(n));
        area += prev.x() * p.y() - p.x() * prev.y();
        prev = p;
    }
    0.5 * area
}

#[test]
fn an_edge_running_round_a_closed_spline_the_long_way_keeps_its_span() {
    let mut topo = Topology::new();
    let solid = read_step(&prism(), &mut topo).unwrap()[0];
    let report = validate_solid(&topo, solid).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    let volume = solid_volume(&topo, solid, 1e-3).unwrap();
    let truth = outline_area() * HEIGHT;
    assert!(
        (volume - truth).abs() < 1e-6 * truth,
        "volume {volume}, the outline's area times the height {truth}"
    );
}
