//! A B-spline edge whose curve runs on past its start vertex and passes
//! 4e-3 from it, as a writer leaves a vertex within its own tolerance. The
//! reader cuts the curve at the vertex's foot and runs it onto the vertex,
//! which takes the gap as its tolerance in the millimetres the shape is
//! placed in. A mapped item can scale a shape or mirror it: placed ten
//! times larger, ten times smaller and mirrored, the vertex covers its gap
//! scaled with it, and every other vertex keeps the linear tolerance.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "support/step_text.rs"]
mod step_text;

use brepkit_io::step::reader::read_step;
use brepkit_math::nurbs::NurbsCurve;
use brepkit_math::nurbs::projection::project_point_to_curve;
use brepkit_math::vec::Point3;
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeCurve;
use brepkit_topology::explorer::{solid_edges, solid_vertices};
use step_text::StepText;

/// The start vertex of the spline side, off the spline the file gives.
const OFF: [f64; 3] = [-0.743_857_472_898_142_1, 9.998_792_253_793_04, 0.0];

/// A triangle in `z = 0` whose third side is a B-spline from `OFF` to the
/// origin, as a surface model: the model and the placement it sits on. With
/// `beside`, a second face, read first, has a vertex of its own at `OFF`.
fn triangle(s: &mut StepText, beside: bool) -> (u64, u64) {
    let (a, b, c) = (
        s.vertex([0.0, 0.0, 0.0]),
        s.vertex([10.0, 0.0, 0.0]),
        s.vertex(OFF),
    );
    let ab = s.line([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    let bc = s.line(
        [10.0, 0.0, 0.0],
        [-10.743_857_472_898_142, 9.998_792_253_793_04, 0.0],
    );
    let poles = [
        s.point([0.0, 12.0, 0.0]),
        s.point([-3.0, 5.0, 0.0]),
        s.point([0.0, 0.0, 0.0]),
    ];
    let spline = s.add(format!(
        "B_SPLINE_CURVE_WITH_KNOTS('',2,(#{},#{},#{}),.UNSPECIFIED.,.F.,.F.,(3,3),(0.,1.),\
         .UNSPECIFIED.)",
        poles[0], poles[1], poles[2]
    ));
    let edges = [s.edge(a, b, ab), s.edge(b, c, bc), s.edge(c, a, spline)];
    let outline = s.edge_loop(&edges.map(|e| (e, true)));
    let plane = s.plane([0.0; 3], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
    let face = s.face(&[outline], plane, true);
    let faces = if beside {
        let (high, low) = ([-5.0, 15.0, 0.0], [-10.0, 12.0, 0.0]);
        let (a, b, c) = (s.vertex(OFF), s.vertex(high), s.vertex(low));
        let toward = |from: [f64; 3], to: [f64; 3]| [to[0] - from[0], to[1] - from[1], 0.0];
        let ab = s.line(OFF, toward(OFF, high));
        let bc = s.line(high, toward(high, low));
        let ca = s.line(low, toward(low, OFF));
        let edges = [s.edge(a, b, ab), s.edge(b, c, bc), s.edge(c, a, ca)];
        let outline = s.edge_loop(&edges.map(|e| (e, true)));
        let other = s.face(&[outline], plane, true);
        format!("#{other},#{face}")
    } else {
        format!("#{face}")
    };
    let shell = s.add(format!("OPEN_SHELL('',({faces}))"));
    let model = s.add(format!("SHELL_BASED_SURFACE_MODEL('',(#{shell}))"));
    let origin = s.placement([0.0; 3], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
    (model, origin)
}

/// The gap between `OFF` and the spline the file gives.
fn gap() -> f64 {
    let spline = NurbsCurve::new(
        2,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![
            Point3::new(0.0, 12.0, 0.0),
            Point3::new(-3.0, 5.0, 0.0),
            Point3::new(0.0, 0.0, 0.0),
        ],
        vec![1.0; 3],
    )
    .unwrap();
    let off = Point3::new(OFF[0], OFF[1], OFF[2]);
    project_point_to_curve(&spline, off, 1e-12)
        .unwrap()
        .distance
}

#[test]
fn a_mapped_spline_vertex_covers_its_gap_scaled_with_its_shape() {
    let mut s = StepText::new();
    let (model, origin) = triangle(&mut s, false);
    let rep = s.representation("MANIFOLD_SURFACE_SHAPE_REPRESENTATION", &[origin, model]);
    let map = s.add(format!("REPRESENTATION_MAP(#{origin},#{rep})"));
    let mut items = Vec::new();
    for (scale, across, at) in [
        (10.0, 1.0, [100.0, 0.0, 0.0]),
        (0.1, 1.0, [-100.0, 0.0, 0.0]),
        (1.0, -1.0, [0.0, 100.0, 0.0]),
    ] {
        // `across` of -1 turns the x axis over: a mirrored placement, which
        // runs the face's wire the other way.
        let (x, y, o, z) = (
            s.direction([across, 0.0, 0.0]),
            s.direction([0.0, 1.0, 0.0]),
            s.point(at),
            s.direction([0.0, 0.0, 1.0]),
        );
        let target = s.add(format!(
            "CARTESIAN_TRANSFORMATION_OPERATOR_3D('','',#{x},#{y},#{o},{scale:?},#{z})"
        ));
        items.push(s.add(format!("MAPPED_ITEM('',#{map},#{target})")));
    }
    s.representation("SHAPE_REPRESENTATION", &items);
    let mut topo = Topology::new();
    let solids = read_step(&s.finish(), &mut topo).unwrap();
    assert_eq!(solids.len(), 3);
    let gap = gap();
    assert!(gap > 3e-3 && gap < 5e-3, "gap {gap:e}");
    let mut scales = Vec::new();
    for solid in solids {
        let spline = solid_edges(&topo, solid)
            .unwrap()
            .into_iter()
            .find(|&e| matches!(topo.edge(e).unwrap().curve(), EdgeCurve::NurbsCurve(_)))
            .unwrap();
        let edge = topo.edge(spline).unwrap();
        let (start, end) = (edge.start(), edge.end());
        let length =
            (topo.vertex(start).unwrap().point() - topo.vertex(end).unwrap().point()).length();
        let scale = length / OFF[0].hypot(OFF[1]);
        scales.push(scale);
        for v in solid_vertices(&topo, solid).unwrap() {
            let tolerance = topo.vertex(v).unwrap().tolerance();
            if v == start {
                let want = gap * scale;
                assert!(
                    tolerance >= want && tolerance <= want * (1.0 + 1e-5) + 2e-7,
                    "scale {scale}: tolerance {tolerance:e}, gap {want:e}"
                );
            } else {
                assert!(
                    (tolerance - 1e-7).abs() <= 1e-19,
                    "scale {scale}: an untouched vertex reads {tolerance:e}"
                );
            }
        }
    }
    scales.sort_by(f64::total_cmp);
    assert!(
        scales
            .iter()
            .zip([0.1, 1.0, 10.0])
            .all(|(got, want)| (got - want).abs() < 1e-9),
        "{scales:?}"
    );
}

/// A second face with a vertex of its own at the same point as the one the
/// curve is run onto, read first: only the run-on vertex takes the gap.
#[test]
fn a_vertex_at_the_same_point_as_the_run_on_one_keeps_the_linear_tolerance() {
    let mut s = StepText::new();
    let (model, origin) = triangle(&mut s, true);
    s.representation("MANIFOLD_SURFACE_SHAPE_REPRESENTATION", &[origin, model]);
    let mut topo = Topology::new();
    let solids = read_step(&s.finish(), &mut topo).unwrap();
    assert_eq!(solids.len(), 1);
    let spline = solid_edges(&topo, solids[0])
        .unwrap()
        .into_iter()
        .find(|&e| matches!(topo.edge(e).unwrap().curve(), EdgeCurve::NurbsCurve(_)))
        .unwrap();
    let start = topo.edge(spline).unwrap().start();
    let gap = gap();
    let at = Point3::new(OFF[0], OFF[1], OFF[2]);
    let mut beside = 0;
    for v in solid_vertices(&topo, solids[0]).unwrap() {
        let vertex = topo.vertex(v).unwrap();
        let tolerance = vertex.tolerance();
        if v == start {
            assert!(
                tolerance >= gap && tolerance <= gap * (1.0 + 1e-5) + 2e-7,
                "the run-on vertex: tolerance {tolerance:e}, gap {gap:e}"
            );
        } else {
            assert!(
                (tolerance - 1e-7).abs() <= 1e-19,
                "an untouched vertex reads {tolerance:e}"
            );
            beside += usize::from((vertex.point() - at).length() < 1e-12);
        }
    }
    assert_eq!(beside, 1, "the other vertex at the point");
}
