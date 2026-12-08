//! A file states the length uncertainty its writer works to. A B-spline
//! edge whose vertex stands off its curve within that uncertainty reads as
//! the writer's rounding however short the edge: the curve is cut at the
//! vertex's foot when the vertex lies inside it, and the vertex takes the
//! gap as its tolerance when it lies beside the curve's end. Without the
//! statement, a gap over a thousandth of a short edge leaves it as written.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "support/step_text.rs"]
mod step_text;

use brepkit_io::step::reader::read_step;
use brepkit_math::nurbs::NurbsCurve;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeCurve;
use brepkit_topology::explorer::solid_edges;
use step_text::StepText;

/// The spline side's curve: from `(0, s)` round through `(-s/4, s/2)` to the
/// origin, `s` the triangle's size.
fn spline(s: f64) -> NurbsCurve {
    NurbsCurve::new(
        2,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![
            Point3::new(0.0, s, 0.0),
            Point3::new(-s / 4.0, s / 2.0, 0.0),
            Point3::new(0.0, 0.0, 0.0),
        ],
        vec![1.0; 3],
    )
    .unwrap()
}

/// A triangle of size `s` in `z = 0` whose third side is `spline(s)`, run
/// from `start` to `end` (the spline's own ends but where the caller moves
/// them), in a context stating `uncertainty` if any.
fn triangle(s: f64, start: Point3, end: Point3, uncertainty: Option<f64>) -> String {
    let mut t = StepText::new();
    let context = match uncertainty {
        Some(u) => {
            let measure = t.add(format!(
                "UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE({u:?}),#1,'distance_accuracy_value','')"
            ));
            t.add(format!(
                "( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{measure})) \
                 GLOBAL_UNIT_ASSIGNED_CONTEXT((#1,#2,#3)) REPRESENTATION_CONTEXT('','3D') )"
            ))
        }
        None => StepText::CONTEXT,
    };
    let p = |q: Point3| [q.x(), q.y(), q.z()];
    let (a, b, c) = (
        t.vertex(p(end)),
        t.vertex([s, 0.0, 0.0]),
        t.vertex(p(start)),
    );
    let ab = t.line(p(end), [1.0, 0.0, 0.0]);
    let bc = t.line([s, 0.0, 0.0], [start.x() - s, start.y(), 0.0]);
    let curve = spline(s);
    let poles: Vec<u64> = curve
        .control_points()
        .iter()
        .map(|&q| t.point(p(q)))
        .collect();
    let spline = t.add(format!(
        "B_SPLINE_CURVE_WITH_KNOTS('',2,(#{},#{},#{}),.UNSPECIFIED.,.F.,.F.,(3,3),(0.,1.),\
         .UNSPECIFIED.)",
        poles[0], poles[1], poles[2]
    ));
    let edges = [t.edge(a, b, ab), t.edge(b, c, bc), t.edge(c, a, spline)];
    let outline = t.edge_loop(&edges.map(|e| (e, true)));
    let plane = t.plane([0.0; 3], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
    let face = t.face(&[outline], plane, true);
    let shell = t.add(format!("OPEN_SHELL('',(#{face}))"));
    let model = t.add(format!("SHELL_BASED_SURFACE_MODEL('',(#{shell}))"));
    let origin = t.placement([0.0; 3], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
    t.add(format!(
        "MANIFOLD_SURFACE_SHAPE_REPRESENTATION('',(#{origin},#{model}),#{context})"
    ));
    t.finish()
}

/// The spline edge read from `step`: its curve, its start and end vertices'
/// points and tolerances.
fn spline_edge(step: &str) -> (NurbsCurve, (Point3, f64), (Point3, f64)) {
    let mut topo = Topology::new();
    let solids = read_step(step, &mut topo).unwrap();
    let edge = solid_edges(&topo, solids[0])
        .unwrap()
        .into_iter()
        .map(|e| topo.edge(e).unwrap())
        .find(|e| matches!(e.curve(), EdgeCurve::NurbsCurve(_)))
        .unwrap();
    let EdgeCurve::NurbsCurve(curve) = edge.curve() else {
        unreachable!()
    };
    let read = |v| {
        let vertex = topo.vertex(v).unwrap();
        (vertex.point(), vertex.tolerance())
    };
    (curve.clone(), read(edge.start()), read(edge.end()))
}

/// The point a tenth of the way along `spline(s)`, moved `off` across it.
fn beside_a_tenth(s: f64, off: f64) -> Point3 {
    let curve = spline(s);
    let at = curve.evaluate(0.1);
    let along = curve.derivatives(0.1, 1)[1];
    let across = Vec3::new(0.0, 0.0, 1.0).cross(along).normalize().unwrap();
    at + across * off
}

/// The start vertex a tenth of the way along a 1 mm spline and 3e-3 off it
/// (three thousandths of the edge): cut there in a file stating 5e-3, and
/// left spanning the whole curve in a file stating nothing.
#[test]
fn a_short_spline_edge_is_cut_at_a_vertex_within_the_stated_uncertainty() {
    let off = 3e-3;
    let start = beside_a_tenth(1.0, off);
    let origin = Point3::new(0.0, 0.0, 0.0);

    let (curve, (point, tolerance), _) = spline_edge(&triangle(1.0, start, origin, Some(5e-3)));
    let (d0, _) = curve.domain();
    assert!(
        (curve.evaluate(d0) - point).length() < 1e-9,
        "the cut curve starts at its vertex"
    );
    assert!(
        tolerance >= off * 0.9 && tolerance <= off * 1.1,
        "the vertex covers its gap: tolerance {tolerance:e}"
    );

    let (curve, (point, _), _) = spline_edge(&triangle(1.0, start, origin, None));
    let (d0, _) = curve.domain();
    assert!(
        (curve.evaluate(d0) - point).length() > 0.05,
        "with no stated uncertainty the curve keeps its whole span"
    );
}

/// A spline edge 1e-2 long whose curve ends 4e-3 short of its end vertex,
/// in a file stating 5e-3: the vertex takes the gap as its tolerance. The
/// gap is too large against the edge for any rule read off the edge alone.
#[test]
fn a_tiny_spline_edge_ending_off_its_vertex_within_the_stated_uncertainty_covers_it() {
    let s = 1e-2;
    let gap = 4e-3;
    let end = Point3::new(gap, 0.0, 0.0);
    let start = Point3::new(0.0, s, 0.0);
    let (_, _, (_, tolerance)) = spline_edge(&triangle(s, start, end, Some(5e-3)));
    assert!(
        tolerance >= gap && tolerance <= gap * (1.0 + 1e-5) + 2e-7,
        "tolerance {tolerance:e} for a gap of {gap:e}"
    );
    let (_, _, (_, tolerance)) = spline_edge(&triangle(s, start, end, None));
    assert!(
        tolerance < gap,
        "with no stated uncertainty the gap is not covered: tolerance {tolerance:e}"
    );
}
