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

use std::f64::consts::{FRAC_PI_4, PI, TAU};

use brepkit_io::step::reader::read_step;
use brepkit_io::step::writer::write_step;
use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::knot_ops::{closed_curve_span, curve_split};
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::classify::{PointClassification, classify_point};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::explorer::solid_faces;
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
    s.add(format!(
        "B_SPLINE_CURVE_WITH_KNOTS('',{},({}),.UNSPECIFIED.,.F.,.F.,({}),({}),.UNSPECIFIED.)",
        curve.degree(),
        points.join(","),
        times.join(","),
        knots.join(",")
    ))
}

/// The prism of `curve`, its walls swept from `wall`, the same outline, with
/// a vertex at each of the parameters `cuts` of `curve`, in
/// their order round it. With `against`, every other edge of the outline is
/// written from its end back to its start, against the curve. The vertices
/// stand `gap` off the curve, by turns outside and inside it, and the file
/// states an uncertainty of twice that.
fn prism(curve: &NurbsCurve, wall: &NurbsCurve, cuts: &[f64], against: bool, gap: f64) -> String {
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
    let along = |k: usize| !against || k.is_multiple_of(2);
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

/// The prism with one vertex on each rim, where the wall closes, and one wall
/// round it. The rims' curves start and end at the outline's parameter `at`,
/// as curves of a plane's cut through a wall can: away from the vertex. Their
/// control points are written to `digits` decimals.
fn drum(at: f64, digits: i32) -> String {
    let mut s = StepText::new();
    let seam = [POLE[0][0], POLE[0][1]];
    let wall_c = curve_record(&mut s, &outline(0.0));
    let rim = |s: &mut StepText, z: f64| {
        let vertex = s.vertex([seam[0], seam[1], z]);
        let curve = closed_curve_span(&outline(z), at, at).unwrap();
        let grid = 10_f64.powi(digits);
        let to_grid = |x: f64| (x * grid).round() / grid;
        let points = curve
            .control_points()
            .iter()
            .map(|p| Point3::new(to_grid(p.x()), to_grid(p.y()), p.z()))
            .collect();
        let curve = NurbsCurve::new(
            curve.degree(),
            curve.knots().to_vec(),
            points,
            curve.weights().to_vec(),
        )
        .unwrap();
        let curve = curve_record(s, &curve);
        (vertex, s.edge(vertex, vertex, curve))
    };
    let ((low, bottom_e), (high, top_e)) = (rim(&mut s, 0.0), rim(&mut s, HEIGHT));
    let line = s.line([seam[0], seam[1], 0.0], [0.0, 0.0, 1.0]);
    let side = s.edge(low, high, line);

    let bottom_plane = s.plane([0.0; 3], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]);
    let bottom_loop = s.edge_loop(&[(bottom_e, false)]);
    let bottom = s.face(&[bottom_loop], bottom_plane, true);
    let top_plane = s.plane([0.0, 0.0, HEIGHT], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
    let top_loop = s.edge_loop(&[(top_e, true)]);
    let top = s.face(&[top_loop], top_plane, true);
    let up = s.direction([0.0, 0.0, 1.0]);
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
            (normal.dot(on - Point3::new(0.0, 0.0, 0.0)) - d).abs() < 1e-9
        }
        _ => false,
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
    (truth, within, level): (f64, f64, f64),
    make: impl Fn(&mut Topology, &Mat4) -> SolidId,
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
        let solid = make(&mut topo, &m);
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
                let p = m.mul_point(Point3::new(x, y, level));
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
        let text = drum(at, 15);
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

/// The rims' vertex lies at a knot of their curve but for the file's
/// rounding.
#[test]
fn a_closed_edge_s_vertex_beside_a_knot_survives_a_round_trip() {
    let curve = outline(0.0);
    let truth = (outline_area() * HEIGHT, 1e-6, 0.37 * HEIGHT);
    let mut wrong = Vec::new();
    for at in [0.2, 0.5, 0.83] {
        for digits in [6, 8, 9, 10, 11, 12, 13, 15] {
            let name = format!("rims started at {at}, {digits} decimals");
            let text = drum(at, digits);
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
        for cuts in [&[0.1, 0.4, 0.7][..], &[0.3, 0.8], &[0.25, 0.5, 0.75]] {
            let name = format!("{what}, cut at {cuts:?}");
            let text = prism(&curve, &wall, cuts, false, 0.0);
            wrong.extend(faults(&name, &curve, truth, |topo, pose| {
                part(topo, &text, pose)
            }));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Exports before 4.2.3 wrote an edge that runs back along its closed curve
/// as running forward along it.
#[test]
fn an_old_export_s_edge_back_along_its_closed_curve_keeps_its_span() {
    let curve = outline(0.0);
    let forward = |record: &str| {
        if record.contains("=EDGE_CURVE(") {
            record.replace(".F.)", ".T.)")
        } else {
            record.to_string()
        }
    };
    let text = prism(&curve, &curve, &[0.0, 0.2, 0.4, 0.6, 0.8], true, 0.0)
        .replace(
            "FILE_DESCRIPTION(('test')",
            "FILE_DESCRIPTION(('brepkit STEP export','face bounds per ISO 10303-42')",
        )
        .lines()
        .map(forward)
        .collect::<Vec<_>>()
        .join("\n");
    let truth = (outline_area() * HEIGHT, 1e-6, 0.37 * HEIGHT);
    let wrong = faults("an old export", &curve, truth, |topo, pose| {
        part(topo, &text, pose)
    });
    assert!(wrong.is_empty(), "{wrong:#?}");
}
