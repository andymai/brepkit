//! Prisms whose outline is one closed B-spline, written as some writers
//! write them: each edge of the outline carries the whole closed curve and
//! runs along it, with its sense, from one vertex to the next. Such an edge
//! cannot be read from its vertices' places on the curve alone. It can run
//! from a vertex round to the curve's closure, which is both of its ends, so
//! there are two ways to take. It can run across the closure: its end comes
//! before its start on the curve. And a closed edge can have its vertex away
//! from the closure. Each edge gets the run its sense gives, and the part
//! reads at its outline's area times its height.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "support/step_text.rs"]
mod step_text;

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4, PI, TAU};

use brepkit_io::step::reader::read_step;
use brepkit_io::step::writer::write_step;
use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::knot_ops::{closed_curve_span, curve_split};
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::{chamfer_v2, fillet_v2};
use brepkit_operations::classify::{PointClassification, classify_point};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeCurve;
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;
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

fn outline(z: f64) -> NurbsCurve {
    NurbsCurve::new(
        3,
        KNOTS.to_vec(),
        POLE.iter().map(|p| Point3::new(p[0], p[1], z)).collect(),
        vec![1.0; POLE.len()],
    )
    .unwrap()
}

/// `curve` moved up by `z`.
fn raised(curve: &NurbsCurve, z: f64) -> NurbsCurve {
    let up = Vec3::new(0.0, 0.0, z);
    let points = curve.control_points().iter().map(|&p| p + up).collect();
    NurbsCurve::new(
        curve.degree(),
        curve.knots().to_vec(),
        points,
        curve.weights().to_vec(),
    )
    .unwrap()
}

/// `curve` as a STEP record.
fn curve_record(s: &mut StepText, curve: &NurbsCurve) -> u64 {
    let points: Vec<String> = curve
        .control_points()
        .iter()
        .map(|p| format!("#{}", s.point([p.x(), p.y(), p.z()])))
        .collect();
    let mut knots: Vec<(f64, u32)> = Vec::new();
    for &k in curve.knots() {
        match knots.last_mut() {
            Some((last, times)) if last.to_bits() == k.to_bits() => *times += 1,
            _ => knots.push((k, 1)),
        }
    }
    let times: Vec<String> = knots.iter().map(|(_, n)| n.to_string()).collect();
    let knots: Vec<String> = knots.iter().map(|(k, _)| format!("{k:?}")).collect();
    let (degree, points) = (curve.degree(), points.join(","));
    let knots = format!("({}),({}),.UNSPECIFIED.", times.join(","), knots.join(","));
    if curve
        .weights()
        .iter()
        .all(|w| w.to_bits() == 1.0_f64.to_bits())
    {
        return s.add(format!(
            "B_SPLINE_CURVE_WITH_KNOTS('',{degree},({points}),.UNSPECIFIED.,.F.,.F.,{knots})"
        ));
    }
    let weights: Vec<String> = curve.weights().iter().map(|w| format!("{w:?}")).collect();
    s.add(format!(
        "( BOUNDED_CURVE() B_SPLINE_CURVE({degree},({points}),.UNSPECIFIED.,.F.,.F.) \
         B_SPLINE_CURVE_WITH_KNOTS({knots}) CURVE() GEOMETRIC_REPRESENTATION_ITEM() \
         RATIONAL_B_SPLINE_CURVE(({})) REPRESENTATION_ITEM('') )",
        weights.join(",")
    ))
}

/// The prism of `curve`, its walls swept from `wall`, the same outline, with
/// a vertex at each of the parameters `cuts` of `curve`, in
/// their order round it. With `against`, every other edge of the outline is
/// written from its end back to its start, against the curve. The vertices
/// stand `gap` off the curve, by turns outside and inside it, and the file
/// states an uncertainty of twice that.
fn prism(curve: &NurbsCurve, wall: &NurbsCurve, cuts: &[f64], against: bool, gap: f64) -> String {
    prism_along(curve, wall, cuts, |k| !against || k.is_multiple_of(2), gap)
}

/// The same with the edges on from the cuts that `along` holds for written
/// along the curve, and the others against it.
fn prism_along(
    curve: &NurbsCurve,
    wall: &NurbsCurve,
    cuts: &[f64],
    along: impl Fn(usize) -> bool,
    gap: f64,
) -> String {
    let mut s = StepText::new();
    let n = cuts.len();
    let corners: Vec<[f64; 2]> = cuts
        .iter()
        .zip([gap, -gap].into_iter().cycle())
        .map(|(&t, off)| {
            let (p, along) = (curve.evaluate(t), curve.tangent(t).unwrap());
            [p.x() + off * along.y(), p.y() - off * along.x()]
        })
        .collect();
    let (bottom_c, top_c) = (
        curve_record(&mut s, curve),
        curve_record(&mut s, &raised(curve, HEIGHT)),
    );
    let rim = |s: &mut StepText, z: f64| -> Vec<u64> {
        corners.iter().map(|c| s.vertex([c[0], c[1], z])).collect()
    };
    let (low, high) = (rim(&mut s, 0.0), rim(&mut s, HEIGHT));
    // Each edge carries the whole closed curve, run with its sense from its
    // start vertex to its end.
    let round = |s: &mut StepText, rim: &[u64], curve: u64| -> Vec<u64> {
        (0..n)
            .map(|k| {
                let (from, to) = (rim[k], rim[(k + 1) % n]);
                if along(k) {
                    s.edge(from, to, curve)
                } else {
                    s.add(format!("EDGE_CURVE('',#{to},#{from},#{curve},.F.)"))
                }
            })
            .collect()
    };
    let (bottoms, tops) = (round(&mut s, &low, bottom_c), round(&mut s, &high, top_c));
    let ups: Vec<u64> = (0..n)
        .map(|k| {
            let line = s.line([corners[k][0], corners[k][1], 0.0], [0.0, 0.0, 1.0]);
            s.edge(low[k], high[k], line)
        })
        .collect();

    let bottom_plane = s.plane([0.0; 3], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]);
    let uses: Vec<(u64, bool)> = (0..n).rev().map(|k| (bottoms[k], !along(k))).collect();
    let bottom_loop = s.edge_loop(&uses);
    let bottom = s.face(&[bottom_loop], bottom_plane, true);
    let top_plane = s.plane([0.0, 0.0, HEIGHT], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
    let uses: Vec<(u64, bool)> = (0..n).map(|k| (tops[k], along(k))).collect();
    let top_loop = s.edge_loop(&uses);
    let top = s.face(&[top_loop], top_plane, true);

    // The walls: the closed curve swept up, its normal the curve's tangent
    // crossed with the sweep, outward round a counter-clockwise outline.
    let up = s.direction([0.0, 0.0, 1.0]);
    let sweep = s.add(format!("VECTOR('',#{up},1.)"));
    let wall_c = curve_record(&mut s, wall);
    let wall_surface = s.add(format!(
        "SURFACE_OF_LINEAR_EXTRUSION('',#{wall_c},#{sweep})"
    ));
    let mut faces = vec![bottom, top];
    for k in 0..n {
        let next = (k + 1) % n;
        let wall_loop = s.edge_loop(&[
            (bottoms[k], along(k)),
            (ups[next], true),
            (tops[k], !along(k)),
            (ups[k], false),
        ]);
        faces.push(s.face(&[wall_loop], wall_surface, true));
    }

    let solid = s.solid(&faces);
    let origin = s.placement([0.0; 3], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
    let measure = s.add(format!(
        "UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE({:?}),#1,'distance_accuracy_value','')",
        2.0 * gap
    ));
    let context = s.add(format!(
        "( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{measure})) \
         GLOBAL_UNIT_ASSIGNED_CONTEXT((#1,#2,#3)) REPRESENTATION_CONTEXT('','3D') )"
    ));
    s.add(format!(
        "ADVANCED_BREP_SHAPE_REPRESENTATION('',(#{origin},#{solid}),#{context})"
    ));
    s.finish()
}

/// The prism with one vertex on each rim, at `seam`, and one wall round it.
/// The wall's curve closes there. The rims' curve, the same outline, can
/// close somewhere else, as curves of a plane's cut through a wall can.
fn drum(rim: &NurbsCurve, wall: &NurbsCurve, seam: [f64; 2]) -> String {
    drum_in(&Mat4::identity(), None, HEIGHT, rim, wall, seam)
}

/// The same prism, `height` high and moved by `pose` in the file, which gives
/// each coordinate to `decimals` places.
fn drum_in(
    pose: &Mat4,
    decimals: Option<i32>,
    height: f64,
    rim: &NurbsCurve,
    wall: &NurbsCurve,
    seam: [f64; 2],
) -> String {
    let placed = |p: Point3| {
        let p = pose.mul_point(p);
        let grid = decimals.map(|n| 10_f64.powi(n));
        let put = |x: f64| grid.map_or(x, |g| (x * g).round() / g);
        Point3::new(put(p.x()), put(p.y()), put(p.z()))
    };
    let at = |x: f64, y: f64, z: f64| {
        let p = placed(Point3::new(x, y, z));
        [p.x(), p.y(), p.z()]
    };
    let along = |x: f64, y: f64, z: f64| {
        let d = pose.mul_point(Point3::new(x, y, z)) - pose.mul_point(Point3::new(0.0, 0.0, 0.0));
        [d.x(), d.y(), d.z()]
    };
    let curve_in = |s: &mut StepText, curve: &NurbsCurve| {
        let points = curve.control_points().iter().map(|&p| placed(p)).collect();
        let (knots, weights) = (curve.knots().to_vec(), curve.weights().to_vec());
        let curve = NurbsCurve::new(curve.degree(), knots, points, weights).unwrap();
        curve_record(s, &curve)
    };
    let mut s = StepText::new();
    let wall_c = curve_in(&mut s, wall);
    let rim = |s: &mut StepText, z: f64| {
        let vertex = s.vertex(at(seam[0], seam[1], z));
        let curve = curve_in(s, &raised(rim, z));
        (vertex, s.edge(vertex, vertex, curve))
    };
    let ((low, bottom_e), (high, top_e)) = (rim(&mut s, 0.0), rim(&mut s, height));
    let (up, across) = (along(0.0, 0.0, 1.0), along(1.0, 0.0, 0.0));
    let line = s.line(at(seam[0], seam[1], 0.0), up);
    let side = s.edge(low, high, line);

    let bottom_plane = s.plane(at(0.0, 0.0, 0.0), up.map(|x| -x), across);
    let bottom_loop = s.edge_loop(&[(bottom_e, false)]);
    let bottom = s.face(&[bottom_loop], bottom_plane, true);
    let top_plane = s.plane(at(0.0, 0.0, height), up, across);
    let top_loop = s.edge_loop(&[(top_e, true)]);
    let top = s.face(&[top_loop], top_plane, true);
    let up = s.direction(up);
    let sweep = s.add(format!("VECTOR('',#{up},1.)"));
    let wall_surface = s.add(format!(
        "SURFACE_OF_LINEAR_EXTRUSION('',#{wall_c},#{sweep})"
    ));
    let wall_loop = s.edge_loop(&[
        (bottom_e, true),
        (side, true),
        (top_e, false),
        (side, false),
    ]);
    let wall = s.face(&[wall_loop], wall_surface, true);

    let solid = s.solid(&[bottom, top, wall]);
    let origin = s.placement([0.0; 3], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
    s.representation("ADVANCED_BREP_SHAPE_REPRESENTATION", &[origin, solid]);
    s.finish()
}

/// The ends of `n` chords of `curve`.
fn chords(curve: &NurbsCurve, n: u32) -> Vec<Point3> {
    let (t0, t1) = curve.domain();
    (0..=n)
        .map(|k| curve.evaluate(t0 + (t1 - t0) * f64::from(k) / f64::from(n)))
        .collect()
}

/// The area in `curve`, by the shoelace over a fine sampling of it.
fn area(curve: &NurbsCurve) -> f64 {
    let doubled: f64 = chords(curve, 200_000)
        .windows(2)
        .map(|w| w[0].x() * w[1].y() - w[1].x() * w[0].y())
        .sum();
    0.5 * doubled
}

/// The outline's area.
fn outline_area() -> f64 {
    area(&outline(0.0))
}

#[test]
fn an_edge_running_round_a_closed_spline_the_long_way_keeps_its_span() {
    let curve = outline(0.0);
    let mut topo = Topology::new();
    let solid = read_step(&prism(&curve, &curve, &[0.0, 0.3], false, 0.0), &mut topo).unwrap()[0];
    let report = validate_solid(&topo, solid).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    let volume = solid_volume(&topo, solid, 1e-3).unwrap();
    let truth = outline_area() * HEIGHT;
    assert!(
        (volume - truth).abs() < 1e-6 * truth,
        "volume {volume}, the outline's area times the height {truth}"
    );
}

/// Whether (`x`, `y`) lies inside the outline, and its distance from it, on
/// a fine sampling of the curve.
fn beside_outline(rim: &[Point3], x: f64, y: f64) -> (bool, f64) {
    let (mut inside, mut nearest) = (false, f64::INFINITY);
    for w in rim.windows(2) {
        let ((x0, y0), (x1, y1)) = ((w[0].x(), w[0].y()), (w[1].x(), w[1].y()));
        nearest = nearest.min((x - x0).hypot(y - y0));
        if (y0 > y) != (y1 > y) && x < x0 + (y - y0) / (y1 - y0) * (x1 - x0) {
            inside = !inside;
        }
    }
    (inside, nearest)
}

/// The imported solid of `text`, moved by `pose`.
fn part(topo: &mut Topology, text: &str, pose: &Mat4) -> SolidId {
    let solid = read_step(text, topo).unwrap()[0];
    transform_solid(topo, solid, pose).unwrap();
    solid
}

/// The flat face at the top of a part moved by `pose`.
fn cap(topo: &Topology, solid: SolidId, pose: &Mat4) -> FaceId {
    let on = pose.mul_point(Point3::new(0.0, 0.0, HEIGHT));
    let holds = |&face: &FaceId| match topo.face(face).unwrap().surface() {
        FaceSurface::Plane { normal, d } => {
            (normal.dot(on - Point3::new(0.0, 0.0, 0.0)) - d).abs() < 1e-3
        }
        FaceSurface::Nurbs(_)
        | FaceSurface::Cylinder(_)
        | FaceSurface::Cone(_)
        | FaceSurface::Sphere(_)
        | FaceSurface::Torus(_) => false,
    };
    let faces = solid_faces(topo, solid).unwrap();
    faces.into_iter().find(holds).unwrap()
}

/// What is wrong, in three poses, with the solid that `make` gives: its
/// volume must be `truth`, `within` a share of it, at height `level` it must
/// hold the area in `curve`, and it must come back from a STEP file the same.
fn faults(
    name: &str,
    curve: &NurbsCurve,
    truth: (f64, f64, f64),
    make: impl Fn(&mut Topology, &Mat4) -> SolidId,
) -> Vec<String> {
    faults_in(&Mat4::identity(), name, curve, truth, |topo, pose| {
        Ok(make(topo, pose))
    })
}

/// The same for a part that the file itself holds moved by `placed`, and for
/// a `make` that can fail.
fn faults_in(
    placed: &Mat4,
    name: &str,
    curve: &NurbsCurve,
    (truth, within, level): (f64, f64, f64),
    make: impl Fn(&mut Topology, &Mat4) -> Result<SolidId, String>,
) -> Vec<String> {
    let turned = Mat4::translation(30.0, -20.0, 10.0)
        * Mat4::rotation_y(0.7)
        * Mat4::rotation_x(0.4)
        * Mat4::rotation_z(1.1);
    let poses = [
        ("upright", Mat4::identity()),
        ("turned", turned),
        ("mirrored", Mat4::scale(-1.0, 1.0, 1.0)),
    ];
    let rim = chords(curve, 4000);
    let mut wrong = Vec::new();
    for (pose, m) in poses {
        let mut topo = Topology::new();
        let solid = match make(&mut topo, &m) {
            Ok(solid) => solid,
            Err(error) => {
                wrong.push(format!("{pose}, {name}: {error}"));
                continue;
            }
        };
        let whole = m * *placed;
        let report = validate_solid(&topo, solid).unwrap();
        let volume = solid_volume(&topo, solid, 1e-3).unwrap();
        let tight = is_watertight(&tessellate_solid(&topo, solid, 0.05).unwrap());
        let mut misread = 0;
        for i in -12..=12 {
            for j in -12..=12 {
                let (x, y) = (f64::from(i) + 0.13, f64::from(j) - 0.21);
                let (inside, distance) = beside_outline(&rim, x, y);
                if distance < 0.2 {
                    continue;
                }
                let p = whole.mul_point(Point3::new(x, y, level));
                let read = classify_point(&topo, solid, p, 1e-3, 1e-7).unwrap();
                let right = if inside {
                    PointClassification::Inside
                } else {
                    PointClassification::Outside
                };
                misread += usize::from(read != right);
            }
        }
        let mut again = Topology::new();
        let written = write_step(&topo, &[solid]).unwrap();
        let back = read_step(&written, &mut again)
            .map_err(|e| e.to_string())
            .map(|read| {
                let valid = validate_solid(&again, read[0]).unwrap().is_valid();
                (valid, solid_volume(&again, read[0], 1e-3).unwrap())
            });
        let same = matches!(back, Ok((true, v)) if (v - volume).abs() <= 1e-6 * truth);
        if !report.is_valid()
            || !tight
            || misread > 0
            || (volume - truth).abs() > within * truth
            || !same
        {
            wrong.push(format!(
                "{pose}, {name}: valid {}, closed mesh {tight}, volume {volume} for {truth}, \
                 {misread} points misread, read back {back:?}",
                report.is_valid()
            ));
        }
    }
    wrong
}

#[test]
fn an_edge_across_a_closed_spline_s_start_keeps_its_span() {
    let curve = outline(0.0);
    let truth = (outline_area() * HEIGHT, 1e-6, 0.37 * HEIGHT);
    let mut wrong = Vec::new();
    for cuts in [
        &[0.1, 0.4, 0.7][..],
        &[0.3, 0.8],
        &[0.05, 0.95],
        &[0.25, 0.5, 0.75],
        &[0.1, 0.3, 0.5, 0.7, 0.9],
    ] {
        for against in [false, true] {
            let name = format!("cut at {cuts:?}, edges written backward {against}");
            let text = prism(&curve, &curve, cuts, against, 0.0);
            wrong.extend(faults(&name, &curve, truth, |topo, pose| {
                part(topo, &text, pose)
            }));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Vertices 5e-4 off the outline, in a file that states 1e-3, at the ends of
/// a short edge across the closure, up to it, and on from it. The vertices
/// move the volume by less than their gap times the walls' area.
#[test]
fn a_short_edge_at_the_closure_keeps_its_span_with_vertices_off_the_curve() {
    let curve = outline(0.0);
    let truth = (outline_area() * HEIGHT, 2e-5, 0.37 * HEIGHT);
    let mut wrong = Vec::new();
    for cuts in [
        [0.002, 0.5, 0.998],
        [0.001, 0.5, 0.996],
        [0.0, 0.5, 0.998],
        [0.0, 0.002, 0.5],
    ] {
        for against in [false, true] {
            let name = format!("cut at {cuts:?}, edges written backward {against}");
            let text = prism(&curve, &curve, &cuts, against, 5e-4);
            wrong.extend(faults(&name, &curve, truth, |topo, pose| {
                part(topo, &text, pose)
            }));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Two vertices near each other, so that one edge runs nearly all the way
/// round, and off the curve by less than the band that a vertex welds to its
/// edge in. The file states an uncertainty far below that.
#[test]
fn an_edge_nearly_all_the_way_round_keeps_its_span_with_vertices_off_the_curve() {
    let curve = outline(0.0);
    let truth = (outline_area() * HEIGHT, 1e-6, 0.37 * HEIGHT);
    let mut wrong = Vec::new();
    for (apart, gap) in [(1e-4, 8e-6), (1e-5, 5e-6), (2e-6, 2e-6)] {
        for against in [false, true] {
            let name = format!("{apart} apart, {gap} off, edges written backward {against}");
            let stated = format!("LENGTH_MEASURE({:?})", 2.0 * gap);
            let text = prism(&curve, &curve, &[0.51, 0.51 + apart], against, gap);
            assert_eq!(text.matches(&stated).count(), 1);
            let text = text.replace(&stated, "LENGTH_MEASURE(1.E-7)");
            wrong.extend(faults(&name, &curve, truth, |topo, pose| {
                part(topo, &text, pose)
            }));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A closed outline of straight sides, a corner at each of its knots.
fn straight_sides(corners: &[[f64; 2]], knots: &[f64], weights: Vec<f64>) -> NurbsCurve {
    let mut clamped = vec![knots[0]];
    clamped.extend_from_slice(knots);
    clamped.push(knots[knots.len() - 1]);
    let points = corners.iter().map(|p| Point3::new(p[0], p[1], 0.0));
    NurbsCurve::new(1, clamped, points.collect(), weights).unwrap()
}

/// A side 1 long between two knots nearer than the writer tells apart, and a
/// vertex at the second one.
#[test]
fn an_edge_starts_at_its_vertex_and_not_at_a_knot_beside_it() {
    let corners = [
        [10.0, 0.0],
        [10.0, 10.0],
        [0.0, 10.0],
        [-1.0, 10.0],
        [-10.0, 0.0],
        [0.0, -10.0],
        [10.0, 0.0],
    ];
    for apart in [5e-12, 5e-11, 5e-9] {
        let at = 0.5 + apart;
        let knots = [0.0, 0.2, 0.5, at, 0.7, 0.85, 1.0];
        let curve = straight_sides(&corners, &knots, vec![1.0; 7]);
        let text = prism(&curve, &curve, &[at, 0.3], false, 0.0);
        let mut topo = Topology::new();
        let solid = read_step(&text, &mut topo).unwrap()[0];
        let mut cut = 0;
        for e in solid_edges(&topo, solid).unwrap() {
            let edge = topo.edge(e).unwrap();
            let EdgeCurve::NurbsCurve(c) = edge.curve() else {
                continue;
            };
            let (t0, t1) = c.domain();
            let (first, last) = (c.evaluate(t0), c.evaluate(t1));
            if (first - last).length() < 1e-9 {
                continue;
            }
            cut += 1;
            let start = topo.vertex(edge.start()).unwrap().point();
            let end = topo.vertex(edge.end()).unwrap().point();
            let off = (first - start).length().max((last - end).length());
            assert!(off < 1e-6, "knots {apart} apart: {off} off the vertex");
        }
        assert_eq!(cut, 2, "knots {apart} apart");
    }
}

/// A side of the outline runs over so little of a long domain that the edge
/// across the curve's start would lose it.
#[test]
fn an_edge_that_cannot_be_cut_is_named_in_the_error() {
    let corners = [
        [0.0, 0.0],
        [10.0, 0.0],
        [10.0, 10.0],
        [0.0, 10.0],
        [0.0, 0.0],
    ];
    let curve = straight_sides(&corners, &[0.0, 1e-9, 3e8, 6e8, 1e9], vec![1.0; 5]);
    let text = prism(&curve, &curve, &[2e8, 7e8], false, 0.0);
    let error = read_step(&text, &mut Topology::new()).unwrap_err();
    let error = error.to_string();
    let named = error
        .split("EDGE_CURVE #")
        .nth(1)
        .and_then(|rest| rest.split(':').next())
        .map(|id| text.contains(&format!("#{id}=EDGE_CURVE(")));
    assert_eq!(named, Some(true), "{error}");
}

/// The part's cap extruded on by its height, and its rim rounded. The round
/// takes off its section times the way that the section's centre goes, a
/// whole turn inside the rim.
#[test]
fn a_closed_edge_starts_its_curve_at_its_vertex() {
    let up = |pose: &Mat4| {
        pose.mul_point(Point3::new(0.0, 0.0, 1.0)) - pose.mul_point(Point3::new(0.0, 0.0, 0.0))
    };
    let curve = outline(0.0);
    let around: f64 = chords(&outline(0.0), 4000)
        .windows(2)
        .map(|w| (w[1] - w[0]).length())
        .sum();
    let radius = 0.5;
    let section = radius * radius * (1.0 - FRAC_PI_4);
    let within = radius * (10.0 - 3.0 * PI) / (3.0 * (4.0 - PI));
    let whole = outline_area() * HEIGHT;
    let rounded = whole - section * (around - TAU * within);
    let mut wrong = Vec::new();
    for at in [0.001, 0.2, 0.5, 0.83] {
        let rim = closed_curve_span(&curve, at, at).unwrap();
        let text = drum(&rim, &curve, [POLE[0][0], POLE[0][1]]);
        let name = |what: &str| format!("{what}, rims started at {at}");
        wrong.extend(faults(
            &name("imported"),
            &curve,
            (whole, 1e-6, 0.37 * HEIGHT),
            |topo, pose| part(topo, &text, pose),
        ));
        wrong.extend(faults(
            &name("extruded"),
            &curve,
            (whole, 1e-6, 1.37 * HEIGHT),
            |topo, pose| {
                let solid = part(topo, &text, pose);
                let cap = cap(topo, solid, pose);
                extrude(topo, cap, up(pose), HEIGHT).unwrap()
            },
        ));
        wrong.extend(faults(
            &name("rounded"),
            &curve,
            (rounded, 1e-6, 0.37 * HEIGHT),
            |topo, pose| {
                let solid = part(topo, &text, pose);
                let cap = topo.face(cap(topo, solid, pose)).unwrap().outer_wire();
                let rim = topo.wire(cap).unwrap().edges()[0].edge();
                fillet_v2(topo, solid, &[rim], radius).unwrap().solid
            },
        ));
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// What is wrong with a round, or a chamfer, of 0.3 on a rim whose vertex
/// lies on the seam of its wall, as a closed edge's vertex on a seamed wall
/// does. The file's decimals leave the contact on the wall beside the seam,
/// by 1e-16 to 1e-4, at its start, at its end, on one side of it or on both.
/// The contact starts on the seam all the same, and is not cut again there.
fn blends_from_the_seam(round: bool) -> Vec<String> {
    let turned = Mat4::translation(30.0, -20.0, 10.0)
        * Mat4::rotation_y(0.7)
        * Mat4::rotation_x(0.4)
        * Mat4::rotation_z(1.1);
    let tilted =
        Mat4::translation(-71.3, 12.9, 55.1) * Mat4::rotation_x(2.1) * Mat4::rotation_z(0.6);
    let moved = Mat4::translation(0.123_456_7, 0.765_432_1, 3.333_333_3);
    let blob = outline(0.0);
    let quintic = {
        let mut knots = vec![0.0; 6];
        knots.extend([0.25, 0.5, 0.75]);
        knots.extend([1.0; 6]);
        NurbsCurve::new(5, knots, blob.control_points().to_vec(), vec![1.0; 9]).unwrap()
    };
    let circle = {
        let corners = [
            (1, 0),
            (1, 1),
            (0, 1),
            (-1, 1),
            (-1, 0),
            (-1, -1),
            (0, -1),
            (1, -1),
            (1, 0),
        ];
        let points =
            corners.map(|(x, y)| Point3::new(10.0 * f64::from(x), 10.0 * f64::from(y), 0.0));
        let knots = [
            0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
        ];
        let weights = (0..9)
            .map(|k| if k % 2 == 0 { 1.0 } else { FRAC_1_SQRT_2 })
            .collect();
        NurbsCurve::new(2, knots.to_vec(), points.to_vec(), weights).unwrap()
    };
    let sixth = 1.0 / 6.0;
    let size = 0.3;
    let mut wrong = Vec::new();
    let rounds = [
        ("blob", &blob, sixth, Mat4::identity(), Some(5)),
        ("blob", &blob, sixth, Mat4::identity(), Some(4)),
        ("blob", &blob, sixth, moved, Some(4)),
        ("blob", &blob, sixth, turned, Some(4)),
        ("circle", &circle, 0.25, tilted, Some(4)),
    ];
    let chamfers = [
        ("blob", &blob, sixth - 1e-6, tilted, None),
        ("blob", &blob, sixth, tilted, Some(6)),
        ("quintic", &quintic, 0.5 + 2e-9, tilted, None),
        ("circle", &circle, 0.25, tilted, Some(7)),
        ("circle", &circle, 0.5, tilted, Some(7)),
    ];
    for (what, curve, at, placed, decimals) in if round { rounds } else { chamfers } {
        let around: f64 = chords(curve, 4000)
            .windows(2)
            .map(|w| (w[1] - w[0]).length())
            .sum();
        // The section's area, and how far its centre lies inside the rim.
        let (section, inside) = if round {
            (
                size * size * (1.0 - FRAC_PI_4),
                size * (10.0 - 3.0 * PI) / (3.0 * (4.0 - PI)),
            )
        } else {
            (0.5 * size * size, size / 3.0)
        };
        let cap_area = area(curve);
        let truth = cap_area * HEIGHT - section * (around - TAU * inside);
        // The decimals move each face by less than their grid.
        let grid = decimals.map_or(0.0, |n| 10_f64.powi(-n));
        let within = 1e-6 + grid * (around * HEIGHT + 2.0 * cap_area) / truth;
        let wall = closed_curve_span(curve, at, at).unwrap();
        let vertex = curve.evaluate(at);
        let seam = [vertex.x(), vertex.y()];
        let name = format!("{what}, vertex at {at}, {decimals:?} decimals");
        let text = drum_in(&placed, decimals, HEIGHT, curve, &wall, seam);
        // At 0.37 of the height, one point of the grid reads wrong in the
        // tilted circle's prism, also with no blend.
        let level = 0.61 * HEIGHT;
        wrong.extend(faults_in(
            &placed,
            &name,
            curve,
            (truth, within, level),
            |topo, pose| {
                let solid = part(topo, &text, pose);
                let cap = cap(topo, solid, &(*pose * placed));
                let cap = topo.face(cap).unwrap().outer_wire();
                let rim = topo.wire(cap).unwrap().edges()[0].edge();
                let blend = if round {
                    fillet_v2(topo, solid, &[rim], size)
                } else {
                    chamfer_v2(topo, solid, &[rim], size, size)
                }
                .map_err(|e| e.to_string())?;
                // The wall's seam is straight, and a chamfer's, but not
                // a round's: its seam is an arc.
                let straight = solid_edges(topo, blend.solid)
                    .unwrap()
                    .into_iter()
                    .filter(|&e| matches!(topo.edge(e).unwrap().curve(), EdgeCurve::Line))
                    .count();
                if !blend.failed.is_empty() {
                    Err(format!("{:?}", blend.failed))
                } else if straight != if round { 1 } else { 2 } {
                    Err(format!("{straight} straight edges"))
                } else {
                    Ok(blend.solid)
                }
            },
        ));
    }
    wrong
}

#[test]
fn a_rim_from_its_wall_s_seam_takes_a_round() {
    let wrong = blends_from_the_seam(true);
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn a_rim_from_its_wall_s_seam_takes_a_chamfer() {
    let wrong = blends_from_the_seam(false);
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Rounds on both rims of a plate lower than twice their radius. The ball of
/// the second one rolls on the line where the first one meets the wall, and
/// both start on the wall's seam. At each height, a round takes off the strip
/// between the outline and an inner parallel of it.
#[test]
fn two_rounds_that_cross_on_a_wall_start_on_its_seam() {
    let curve = outline(0.0);
    let around: f64 = chords(&curve, 4000)
        .windows(2)
        .map(|w| (w[1] - w[0]).length())
        .sum();
    let (height, radius, at) = (1.0_f64, 0.6_f64, 1.0 / 6.0);
    let second = (radius * radius - (2.0 * radius - height).powi(2)).sqrt();
    let slices = 20_000;
    let cut: f64 = (0..slices)
        .map(|k| {
            let z = height * (f64::from(k) + 0.5) / f64::from(slices);
            let (middle, up) = if z < radius {
                (radius, radius - z)
            } else {
                (second, z - (height - radius))
            };
            let wide = middle - (radius * radius - up * up).sqrt();
            (around * wide - PI * wide * wide) * height / f64::from(slices)
        })
        .sum();
    let truth = area(&curve) * height - cut;
    let wall = closed_curve_span(&curve, at, at).unwrap();
    let vertex = curve.evaluate(at);
    let seam = [vertex.x(), vertex.y()];
    let mut wrong = Vec::new();
    for decimals in [None, Some(5), Some(4)] {
        let grid = decimals.map_or(0.0, |n| 10_f64.powi(-n));
        let within = 1e-6 + grid * (around * height + 2.0 * area(&curve)) / truth;
        let text = drum_in(&Mat4::identity(), decimals, height, &curve, &wall, seam);
        let name = format!("{decimals:?} decimals");
        // At half the height, the rounds take off 0.01, and no point of the
        // grid lies that near the outline.
        wrong.extend(faults_in(
            &Mat4::identity(),
            &name,
            &curve,
            (truth, within, 0.5 * height),
            |topo, pose| {
                let solid = part(topo, &text, pose);
                let rims: Vec<_> = solid_edges(topo, solid)
                    .unwrap()
                    .into_iter()
                    .filter(|&e| {
                        let edge = topo.edge(e).unwrap();
                        edge.start() == edge.end()
                    })
                    .collect();
                assert_eq!(rims.len(), 2);
                let blend = fillet_v2(topo, solid, &rims, radius).map_err(|e| e.to_string())?;
                if blend.failed.is_empty() {
                    Ok(blend.solid)
                } else {
                    Err(format!("{:?}", blend.failed))
                }
            },
        ));
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The rims' vertex lies at a knot of their curve, but for the decimals that
/// the file gives it.
#[test]
fn a_closed_edge_s_vertex_beside_a_knot_survives_a_round_trip() {
    let curve = outline(0.0);
    let truth = (outline_area() * HEIGHT, 1e-6, 0.37 * HEIGHT);
    let mut wrong = Vec::new();
    for at in [KNOTS[4], KNOTS[5], KNOTS[8]] {
        let wall = closed_curve_span(&curve, at, at).unwrap();
        let vertex = curve.evaluate(at);
        for digits in [6, 8, 9, 10, 11, 13] {
            let grid = 10_f64.powi(digits);
            let seam = [vertex.x(), vertex.y()].map(|x| (x * grid).round() / grid);
            let name = format!("vertex at the knot {at}, {digits} decimals");
            let text = drum(&curve, &wall, seam);
            wrong.extend(faults(&name, &curve, truth, |topo, pose| {
                part(topo, &text, pose)
            }));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Edges on curves that close but not at one control point: with ends as far
/// apart as a file's digits leave them, and on uniform knots that run on past
/// both ends. Their walls' curves close exactly.
#[test]
fn an_edge_across_the_start_of_a_curve_closed_another_way_keeps_its_span() {
    let mut outlines: Vec<(String, NurbsCurve, NurbsCurve)> = [3e-8, 1e-6, 8e-6]
        .into_iter()
        .map(|apart| {
            let mut points = outline(0.0).control_points().to_vec();
            points[8] = Point3::new(10.0, -apart, 0.0);
            let curve = NurbsCurve::new(3, KNOTS.to_vec(), points, vec![1.0; 9]).unwrap();
            (format!("ends {apart:e} apart"), curve, outline(0.0))
        })
        .collect();
    let round = (0..11)
        .map(|k| Point3::new(POLE[k % 8][0], POLE[k % 8][1], 0.0))
        .collect();
    let knots = (0..15).map(|k| (f64::from(k) - 3.0) / 8.0).collect();
    let uniform = NurbsCurve::new(3, knots, round, vec![1.0; 11]).unwrap();
    let (_, clamped) = curve_split(&uniform, 0.0).unwrap();
    let (clamped, _) = curve_split(&clamped, 1.0).unwrap();
    outlines.push(("uniform knots".to_string(), uniform, clamped));
    let mut wrong = Vec::new();
    for (what, curve, wall) in outlines {
        let truth = (area(&curve) * HEIGHT, 1e-6, 0.37 * HEIGHT);
        for cuts in [
            &[0.1, 0.4, 0.7][..],
            &[0.3, 0.8],
            &[0.25, 0.5, 0.75],
            &[0.0, 0.4, 0.7],
            &[0.0, 0.3],
            &[0.0, 0.8],
        ] {
            for against in [false, true] {
                let name = format!("{what}, cut at {cuts:?}, edges written backward {against}");
                let text = prism(&curve, &wall, cuts, against, 0.0);
                wrong.extend(faults(&name, &curve, truth, |topo, pose| {
                    part(topo, &text, pose)
                }));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A brepkit export of `text`, every edge written as running along its curve
/// where it is one of before 4.2.3.
fn brepkit_export(text: &str, old: bool) -> String {
    let forward = |record: &str| {
        if old && record.contains("=EDGE_CURVE(") {
            record.replace(".F.)", ".T.)")
        } else {
            record.to_string()
        }
    };
    text.replace(
        "FILE_DESCRIPTION(('test')",
        "FILE_DESCRIPTION(('brepkit STEP export','face bounds per ISO 10303-42')",
    )
    .lines()
    .map(forward)
    .collect::<Vec<_>>()
    .join("\n")
}

/// Exports before 4.2.3 wrote an edge that runs back along its closed curve
/// as running forward along it.
#[test]
fn an_old_export_s_edge_back_along_its_closed_curve_keeps_its_span() {
    let curve = outline(0.0);
    let text = prism(&curve, &curve, &[0.0, 0.2, 0.4, 0.6, 0.8], true, 0.0);
    let text = brepkit_export(&text, true);
    let truth = (outline_area() * HEIGHT, 1e-6, 0.37 * HEIGHT);
    let wrong = faults("an old export", &curve, truth, |topo, pose| {
        part(topo, &text, pose)
    });
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The same where the edge written back starts or ends where the curve
/// closes. Its vertices leave two ways round, one of which its other edges
/// run along. An export that states the senses is read as it states them,
/// also where such an edge runs the longer way round. Vertices off the curve
/// move the volume by less than their gap times the walls' area.
#[test]
fn an_export_s_edge_back_to_its_closed_curve_s_start_keeps_its_span() {
    let curve = outline(0.0);
    let volume = outline_area() * HEIGHT;
    let mut wrong = Vec::new();
    for cuts in [
        &[0.0, 0.3, 0.65][..],
        &[0.0, 0.7, 0.85],
        &[0.0, 0.1, 0.25],
        &[0.0, 0.2, 0.5, 0.8],
    ] {
        for back in [&[0][..], &[1], &[cuts.len() - 1], &[0, cuts.len() - 1], &[]] {
            for gap in [0.0, 5e-6, 2e-4] {
                let text = prism_along(&curve, &curve, cuts, |k| !back.contains(&k), gap);
                let within = 1e-6 + gap * 400.0 / volume;
                for old in [false, true] {
                    let text = brepkit_export(&text, old);
                    let name = format!(
                        "cut at {cuts:?}, edges {back:?} written backward, {gap} off, old {old}"
                    );
                    let truth = (volume, within, 0.37 * HEIGHT);
                    wrong.extend(faults(&name, &curve, truth, |topo, pose| {
                        part(topo, &text, pose)
                    }));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// `text` with a copy of its curve for each edge on a B-spline, the poles of
/// each copy some 1e-9 off those of the others.
fn on_copies_of_its_curves(text: &str) -> String {
    let record = |id: &str| {
        let start = format!("{id}=");
        text.lines().find_map(|line| line.strip_prefix(&start))
    };
    let (mut lines, mut next, mut off) = (Vec::new(), 800_000, 0.0);
    for line in text.lines() {
        let fields: Vec<&str> = line.split(',').collect();
        let curve = Some(fields[0])
            .filter(|start| start.contains("=EDGE_CURVE("))
            .and_then(|_| record(fields[3]))
            .filter(|curve| curve.starts_with("B_SPLINE_CURVE"));
        let Some(curve) = curve else {
            lines.push(line.to_string());
            continue;
        };
        off += 1e-9;
        let (from, to) = (curve.find("(#").unwrap() + 1, curve.find("),").unwrap());
        let mut points = Vec::new();
        for id in curve[from..to].split(',') {
            let at = record(id).unwrap().split(['(', ')']).nth(2).unwrap();
            let moved = |x: &str| format!("{:?}", x.parse::<f64>().unwrap() + off);
            let at = at.split(',').map(moved).collect::<Vec<_>>().join(",");
            points.push(format!("#{next}"));
            lines.push(format!("#{next}=CARTESIAN_POINT('',({at}));"));
            next += 1;
        }
        let (start, end) = (&curve[..from], &curve[to..]);
        lines.push(format!("#{next}={start}{}{end}", points.join(",")));
        lines.push(line.replace(fields[3], &format!("#{next}")));
        next += 1;
    }
    lines.join("\n")
}

/// The edges of a loop lie on one curve also where each names a record of its
/// own, with other last digits.
#[test]
fn an_old_export_with_a_curve_record_for_each_edge_keeps_its_spans() {
    let curve = outline(0.0);
    let text = prism_along(&curve, &curve, &[0.0, 0.3, 0.65], |k| k != 0, 0.0);
    let text = on_copies_of_its_curves(&brepkit_export(&text, true));
    let truth = (outline_area() * HEIGHT, 1e-6, 0.37 * HEIGHT);
    let wrong = faults("copies", &curve, truth, |topo, pose| {
        part(topo, &text, pose)
    });
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A brepkit export with one edge written against its curve states every
/// sense: the edge on across the curve's start runs that way, also over more
/// than half of the curve.
#[test]
fn an_export_that_states_its_senses_runs_an_edge_far_across_the_start() {
    let curve = outline(0.0);
    let truth = (outline_area() * HEIGHT, 1e-6, 0.37 * HEIGHT);
    let mut wrong = Vec::new();
    for cuts in [&[0.3, 0.45, 0.6][..], &[0.2, 0.3, 0.4], &[0.6, 0.8, 0.95]] {
        let text = prism_along(&curve, &curve, cuts, |k| k != 0, 0.0);
        let text = brepkit_export(&text, false);
        wrong.extend(faults(
            &format!("cut at {cuts:?}"),
            &curve,
            truth,
            |topo, pose| part(topo, &text, pose),
        ));
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The loops of an old export only tell which way an edge runs: one with an
/// edge that cannot be read tells less, and the rest of the file is read.
#[test]
fn a_loop_that_cannot_be_read_does_not_stop_an_old_export() {
    let curve = outline(0.0);
    let text = prism_along(&curve, &curve, &[0.0, 0.3, 0.65], |k| k != 0, 0.0);
    let text = brepkit_export(&text, true);
    let edge = text
        .lines()
        .find(|line| line.contains("=EDGE_CURVE("))
        .and_then(|line| line.split('=').next())
        .unwrap();
    let unread = format!(
        "#900001=EDGE_CURVE('',#1,#1,#900009,.T.);\n\
         #900002=ORIENTED_EDGE('',*,*,#900001,.T.);\n\
         #900003=ORIENTED_EDGE('',*,*,{edge},.T.);\n\
         #900004=EDGE_LOOP('',(#900002,#900003));\nENDSEC;\nEND-ISO"
    );
    let text = text.replace("ENDSEC;\nEND-ISO", &unread);
    assert!(text.contains("#900004"));
    let truth = (outline_area() * HEIGHT, 1e-6, 0.37 * HEIGHT);
    let wrong = faults("a loop not read", &curve, truth, |topo, pose| {
        part(topo, &text, pose)
    });
    assert!(wrong.is_empty(), "{wrong:#?}");
}
