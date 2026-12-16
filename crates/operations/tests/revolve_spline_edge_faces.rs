//! A profile of lines with an ellipse arc among them, the arc given as the
//! rational B-spline a reference kernel writes for it, revolved about an
//! axis its profile touches. Each profile edge off the axis sweeps one face,
//! as the primitives have it: the lines their exact planes and cylinders, the
//! arc one rational B-spline wall.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI, TAU};

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::classify::{PointClassification, classify_point};
use brepkit_operations::measure::{face_area, oriented_solid_volume, solid_volume};
use brepkit_operations::revolve::revolve;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::make_planar_face_from_wire;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const Z: Vec3 = Vec3::new(0.0, 0.0, 1.0);

/// A closed planar face through `points`, each edge a line but the ones
/// `curves` names by their first point's index.
fn profile(topo: &mut Topology, points: &[Point3], curves: &[(usize, NurbsCurve)]) -> FaceId {
    let vertices: Vec<_> = points
        .iter()
        .map(|&p| topo.add_vertex(Vertex::new(p, 1e-7)))
        .collect();
    let edges = (0..points.len())
        .map(|i| {
            let curve = curves
                .iter()
                .find(|(at, _)| *at == i)
                .map_or(EdgeCurve::Line, |(_, c)| EdgeCurve::NurbsCurve(c.clone()));
            let edge = topo.add_edge(Edge::new(
                vertices[i],
                vertices[(i + 1) % points.len()],
                curve,
            ));
            OrientedEdge::new(edge, true)
        })
        .collect();
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    make_planar_face_from_wire(topo, wire).unwrap()
}

/// The ellipse about (0, 0, 30) of radius 30 along -z and 16 along +y, from
/// 30 to 150 degrees: one rational quadratic span.
fn ellipse_arc() -> NurbsCurve {
    let (a, b) = (PI / 6.0, 5.0 * PI / 6.0);
    let z0 = 30.0 - 30.0 * (PI / 6.0).cos();
    NurbsCurve::new(
        2,
        vec![a, a, a, b, b, b],
        vec![
            Point3::new(0.0, 8.0, z0),
            Point3::new(0.0, 32.0, 30.0),
            Point3::new(0.0, 8.0, 60.0 - z0),
        ],
        vec![1.0, 0.5, 1.0],
    )
    .unwrap()
}

/// `curve` carried by `pose`.
fn posed_curve(pose: &Mat4, curve: &NurbsCurve) -> NurbsCurve {
    NurbsCurve::new(
        curve.degree(),
        curve.knots().to_vec(),
        curve
            .control_points()
            .iter()
            .map(|&p| pose.mul_point(p))
            .collect(),
        curve.weights().to_vec(),
    )
    .unwrap()
}

/// The axis `pose` carries the z axis through the origin to, run the way a
/// turn about it carries the posed profile where the pose carries the turn
/// about z: a mirror turns the other way.
fn posed_axis(pose: &Mat4) -> (Point3, Vec3) {
    let origin = pose.mul_point(Point3::new(0.0, 0.0, 0.0));
    let axis = pose.mul_point(Point3::new(0.0, 0.0, 1.0)) - origin;
    let sign = if pose.determinant() < 0.0 { -1.0 } else { 1.0 };
    (origin, axis * sign)
}

fn bulb_profile(topo: &mut Topology, pose: &Mat4) -> FaceId {
    let z0 = 30.0 - 30.0 * (PI / 6.0).cos();
    let z1 = 60.0 - z0;
    let points = [
        Point3::new(0.0, 8.0, z0),
        Point3::new(0.0, 8.0, z1),
        Point3::new(0.0, 5.0, z1),
        Point3::new(0.0, 5.0, 90.0),
        Point3::new(0.0, 0.0, 90.0),
        Point3::new(0.0, 0.0, z0),
    ]
    .map(|p| pose.mul_point(p));
    profile(topo, &points, &[(0, posed_curve(pose, &ellipse_arc()))])
}

/// The bulb's volume turned by `angle`: the ellipse's region past y = 8, the
/// slab between it and the axis, and the stem above.
fn bulb_volume(angle: f64) -> f64 {
    let z0 = 30.0 - 30.0 * (PI / 6.0).cos();
    let z1 = 60.0 - z0;
    // Pappus over the ellipse's segment past y = 8: integrate y^2 / 2 dz.
    let segment = {
        let n = 20_000;
        let h = (z1 - z0) / f64::from(n);
        (0..n)
            .map(|k| {
                let z = z0 + h * (f64::from(k) + 0.5);
                let t = 1.0 - ((z - 30.0) / 30.0).powi(2);
                let y = 16.0 * t.sqrt();
                0.5 * (y * y - 64.0) * h
            })
            .sum::<f64>()
    };
    let slab = 0.5 * 64.0 * (z1 - z0);
    let stem = 0.5 * 25.0 * (90.0 - z1);
    angle * (segment + slab + stem)
}

fn check(
    topo: &Topology,
    solid: brepkit_topology::solid::SolidId,
    angle: f64,
    faces: usize,
    walls: usize,
    pose: &Mat4,
) {
    let label = format!("{angle} {pose:?}");
    let report = validate_solid(topo, solid).unwrap();
    assert!(report.is_valid(), "{label}: {:?}", report.issues);
    assert!(
        is_watertight(&tessellate_solid(topo, solid, 0.01).unwrap()),
        "{label}"
    );
    let all = solid_faces(topo, solid).unwrap();
    assert_eq!(all.len(), faces, "{label}");
    let nurbs = all
        .iter()
        .filter(|&&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Nurbs(_)))
        .count();
    assert_eq!(nurbs, walls, "{label}: the ellipse's walls");
    let volume = bulb_volume(angle);
    let measured = solid_volume(topo, solid, 0.001).unwrap();
    assert!(
        (measured - volume).abs() < 1e-5 * volume,
        "{label}: {measured} against {volume}"
    );
    let oriented = oriented_solid_volume(topo, solid, 0.001).unwrap();
    assert!(
        (oriented - volume).abs() < 1e-3 * volume,
        "{label}: oriented {oriented} against {volume}"
    );
    for (point, inside) in [
        (Point3::new(0.0, 14.0, 30.0), true),
        (Point3::new(0.0, 17.0, 30.0), false),
        (Point3::new(0.0, 3.0, 80.0), true),
        (Point3::new(0.0, 6.0, 80.0), false),
    ] {
        // Half way round the turn, clear of a part turn's caps.
        let (sin, cos) = (0.5 * angle).sin_cos();
        let point = pose.mul_point(Point3::new(-point.y() * sin, point.y() * cos, point.z()));
        let got = classify_point(topo, solid, point, 0.01, 1e-7).unwrap();
        let expected = if inside {
            PointClassification::Inside
        } else {
            PointClassification::Outside
        };
        assert_eq!(got, expected, "{label}: {point:?}");
    }
}

#[test]
fn a_full_turn_of_an_ellipse_arc_among_lines_sweeps_one_face_per_edge() {
    let mut topo = Topology::new();
    let face = bulb_profile(&mut topo, &Mat4::identity());
    let solid = revolve(&mut topo, face, Point3::new(0.0, 0.0, 0.0), Z, TAU).unwrap();
    // The ellipse's wall, the step's annulus, the stem's cylinder and the
    // two discs.
    check(&topo, solid, TAU, 5, 1, &Mat4::identity());
}

#[test]
fn a_part_turn_of_an_ellipse_arc_among_lines_sweeps_one_face_per_edge() {
    // The ellipse's wall is one face however many quarter turns it spans, as
    // are the planes and the cylinder, beside the two caps.
    for angle in [FRAC_PI_2, 0.7 * PI, PI, 1.5 * PI, 1.9 * PI] {
        let mut topo = Topology::new();
        let face = bulb_profile(&mut topo, &Mat4::identity());
        let solid = revolve(&mut topo, face, Point3::new(0.0, 0.0, 0.0), Z, angle).unwrap();
        check(&topo, solid, angle, 7, 1, &Mat4::identity());
    }
}

/// The bulb turned off the z axis, mirrored, and both, turned whole and
/// part way: a mirror winds the profile the other way round its chart.
#[test]
fn a_turn_of_the_bulb_in_other_poses_sweeps_one_face_per_edge() {
    let turned = Mat4::translation(4.0, -3.0, 7.0) * Mat4::rotation_x(0.9) * Mat4::rotation_y(0.35);
    for pose in [
        turned,
        Mat4::scale(1.0, 1.0, -1.0),
        turned * Mat4::scale(-1.0, 1.0, 1.0),
    ] {
        let (origin, axis) = posed_axis(&pose);
        for (angle, faces) in [(TAU, 5), (0.7 * PI, 7), (1.5 * PI, 7)] {
            let mut topo = Topology::new();
            let face = bulb_profile(&mut topo, &pose);
            let solid = revolve(&mut topo, face, origin, axis, angle).unwrap();
            check(&topo, solid, angle, faces, 1, &pose);
        }
    }
}

/// The volume a turn of `angle` sweeps from a polygon `(r, z)` off the
/// axis, by Pappus: the polygon's first moment about the axis, whichever way
/// the polygon is wound.
fn polygon_turn_volume(points: &[(f64, f64)], angle: f64) -> f64 {
    let n = points.len();
    let moment: f64 = (0..n)
        .map(|i| {
            let ((x0, y0), (x1, y1)) = (points[i], points[(i + 1) % n]);
            (x0 * y1 - x1 * y0) * (x0 + x1) / 6.0
        })
        .sum();
    angle * moment.abs()
}

/// A profile in the yz plane, `(r, z)` at `(0, r, z)`, its first edges
/// one degree-1 spline through `spline` and the rest lines.
fn polyline_spline_profile(
    topo: &mut Topology,
    spline: &[(f64, f64)],
    knots: Vec<f64>,
    rest: &[(f64, f64)],
) -> FaceId {
    let at = |&(r, z): &(f64, f64)| Point3::new(0.0, r, z);
    let curve = NurbsCurve::new(
        1,
        knots,
        spline.iter().map(at).collect(),
        vec![1.0; spline.len()],
    )
    .unwrap();
    let points: Vec<Point3> = [&spline[..1], &spline[spline.len() - 1..], rest]
        .concat()
        .iter()
        .map(at)
        .collect();
    profile(topo, &points, &[(0, curve)])
}

/// A turn's checks for a polygon profile whose spline sweeps one wall
/// beside `lines` lines: valid, watertight, one face per edge and the caps,
/// its volume both ways, and points of the chart inside and out half way
/// round.
fn check_polygon(
    topo: &Topology,
    solid: brepkit_topology::solid::SolidId,
    angle: f64,
    lines: usize,
    polygon: &[(f64, f64)],
    probes: &[((f64, f64), bool)],
) {
    let label = format!("{angle}");
    let report = validate_solid(topo, solid).unwrap();
    assert!(report.is_valid(), "{label}: {:?}", report.issues);
    assert!(
        is_watertight(&tessellate_solid(topo, solid, 0.01).unwrap()),
        "{label}"
    );
    let all = solid_faces(topo, solid).unwrap();
    let caps = if angle < TAU { 2 } else { 0 };
    assert_eq!(all.len(), 1 + lines + caps, "{label}");
    let walls = all
        .iter()
        .filter(|&&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Nurbs(_)))
        .count();
    assert_eq!(walls, 1, "{label}: the spline's wall");
    let next = polygon.iter().cycle().skip(1);
    let area = 0.5
        * polygon
            .iter()
            .zip(next)
            .map(|(&(r0, z0), &(r1, z1))| r0 * z1 - r1 * z0)
            .sum::<f64>()
            .abs();
    let is_cap = |f: &brepkit_topology::face::FaceId| {
        matches!(topo.face(*f).unwrap().surface(),
            FaceSurface::Plane { normal, .. } if normal.z().abs() < 0.5)
    };
    for &cap in all.iter().filter(|f| is_cap(f)) {
        let measured = face_area(topo, cap, 0.001).unwrap();
        assert!(
            (measured - area).abs() < 1e-5 * area,
            "{label}: a cap of {measured} against {area}"
        );
    }
    let volume = polygon_turn_volume(polygon, angle);
    let measured = solid_volume(topo, solid, 0.001).unwrap();
    assert!(
        (measured - volume).abs() < 1e-5 * volume,
        "{label}: {measured} against {volume}"
    );
    let oriented = oriented_solid_volume(topo, solid, 0.001).unwrap();
    assert!(
        (oriented - volume).abs() < 1e-3 * volume,
        "{label}: oriented {oriented} against {volume}"
    );
    let (sin, cos) = (0.5 * angle).sin_cos();
    for &((r, z), inside) in probes {
        let point = Point3::new(-r * sin, r * cos, z);
        let got = classify_point(topo, solid, point, 0.01, 1e-7).unwrap();
        let expected = if inside {
            PointClassification::Inside
        } else {
            PointClassification::Outside
        };
        assert_eq!(got, expected, "{label}: {point:?}");
    }
}

/// A degree-1 spline with a knot at the middle of its domain, where it
/// turns back on itself more than a right angle. The wall's normal there is
/// read on the span after the knot, and the wall must face out as that
/// span's tangent has it.
#[test]
fn a_spline_turning_at_its_middle_knot_sweeps_a_wall_facing_out() {
    let spline = [(5.0, 0.0), (9.0, 1.0), (8.5, 1.2)];
    let rest = [(5.0, 3.0)];
    let polygon = [spline[0], spline[1], spline[2], rest[0]];
    let probes = [
        ((6.0, 1.0), true),
        ((8.6, 1.05), true),
        ((7.0, 2.5), false),
        ((4.0, 1.0), false),
        ((9.5, 1.0), false),
    ];
    for angle in [TAU, 0.7 * PI] {
        let mut topo = Topology::new();
        let face =
            polyline_spline_profile(&mut topo, &spline, vec![0.0, 0.0, 0.5, 1.0, 1.0], &rest);
        let solid = revolve(&mut topo, face, Point3::new(0.0, 0.0, 0.0), Z, angle).unwrap();
        check_polygon(&topo, solid, angle, 2, &polygon, &probes);
    }
}

/// A degree-1 spline whose span about the middle of its domain is narrower
/// than any secant across it, where it steps back against its run.
#[test]
fn a_spline_stepping_back_in_a_narrow_middle_span_sweeps_a_wall_facing_out() {
    let spline = [(5.0, 0.0), (9.0, 1.0), (8.9999, 1.0), (8.5, 1.2)];
    let rest = [(5.0, 3.0)];
    let polygon = [spline[0], spline[1], spline[2], spline[3], rest[0]];
    let probes = [((6.0, 1.0), true), ((7.0, 2.5), false), ((4.0, 1.0), false)];
    for angle in [TAU, 0.7 * PI] {
        let mut topo = Topology::new();
        let face = polyline_spline_profile(
            &mut topo,
            &spline,
            vec![0.0, 0.0, 0.5 - 1e-5, 0.5 + 1e-5, 1.0, 1.0],
            &rest,
        );
        let solid = revolve(&mut topo, face, Point3::new(0.0, 0.0, 0.0), Z, angle).unwrap();
        check_polygon(&topo, solid, angle, 2, &polygon, &probes);
    }
}

/// Degree-1 splines whose knots run on past their domains (unclamped), the
/// widest of their knot spans outside it: there the span's line, read on,
/// crosses to the far side of the axis. The wall's senses are read in the
/// domain, and it faces out.
#[test]
fn an_unclamped_spline_sweeps_a_wall_facing_out() {
    for (spline, knots, rest) in [
        (
            vec![(5.0, 0.0), (6.0, 1.0)],
            vec![-20.0, 0.0, 1.0, 2.0],
            vec![(5.0, 3.0)],
        ),
        (
            vec![(5.0, 0.0), (10.0, 1.0), (5.0, 2.0)],
            vec![-10.0, 0.0, 1.0, 2.0, 100.0],
            vec![(4.0, 1.0)],
        ),
    ] {
        let polygon: Vec<(f64, f64)> = spline.iter().chain(&rest).copied().collect();
        let probes = [
            ((polygon[0].0 + 0.2, polygon[0].1 + 0.5), true),
            ((polygon[0].0 - 1.5, polygon[0].1 + 0.5), false),
            ((12.0, 1.0), false),
        ];
        for angle in [TAU, 0.7 * PI] {
            let mut topo = Topology::new();
            let face = polyline_spline_profile(&mut topo, &spline, knots.clone(), &rest);
            let solid = revolve(&mut topo, face, Point3::new(0.0, 0.0, 0.0), Z, angle).unwrap();
            check_polygon(&topo, solid, angle, 2, &polygon, &probes);
        }
    }
}

/// A quadratic spline whose end knots repeat only up to its degree, and one
/// with a `-0.0` among its end knots: each is the curve its clamped form is,
/// and turns into the same solid.
#[test]
fn a_spline_clamped_short_of_its_ends_turns_as_its_clamped_form() {
    let at = |&(r, z): &(f64, f64)| Point3::new(0.0, r, z);
    let bulge = [(7.0, 0.0), (9.0, 0.5), (9.0, 2.5), (7.0, 3.0)];
    let clamped = [0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0];
    let turned = |knots: &[f64], angle: f64| {
        let mut topo = Topology::new();
        let curve = NurbsCurve::new(
            2,
            knots.to_vec(),
            bulge.iter().map(at).collect(),
            vec![1.0; bulge.len()],
        )
        .unwrap();
        let corners = [
            at(&bulge[0]),
            at(&bulge[3]),
            at(&(5.0, 3.0)),
            at(&(5.0, 0.0)),
        ];
        let face = profile(&mut topo, &corners, &[(0, curve)]);
        let solid = revolve(&mut topo, face, Point3::new(0.0, 0.0, 0.0), Z, angle).unwrap();
        let report = validate_solid(&topo, solid).unwrap();
        assert!(report.is_valid(), "{knots:?}: {:?}", report.issues);
        assert!(
            is_watertight(&tessellate_solid(&topo, solid, 0.01).unwrap()),
            "{knots:?}"
        );
        (
            solid_faces(&topo, solid).unwrap().len(),
            oriented_solid_volume(&topo, solid, 0.001).unwrap(),
        )
    };
    for knots in [
        [-1.0, 0.0, 0.0, 1.0, 2.0, 2.0, 3.0],
        [-0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0],
    ] {
        for angle in [TAU, 0.7 * PI] {
            let (faces, volume) = turned(&knots, angle);
            let (same_faces, same_volume) = turned(&clamped, angle);
            assert_eq!(faces, same_faces, "{knots:?} {angle}");
            assert!(
                volume > 0.0 && (volume - same_volume).abs() < 1e-6 * same_volume,
                "{knots:?} {angle}: {volume} against {same_volume}"
            );
        }
    }
}

/// A degree-1 spline whose shape lies in the first five 32nds of its domain,
/// before a small kink that takes the rest: samples at the quarters of the
/// whole domain all fall on the kink, and give the profile the wrong
/// winding.
#[test]
fn a_spline_with_its_shape_in_narrow_spans_sweeps_a_wall_facing_out() {
    let spline = [
        (7.0, 2.0),
        (7.0, 0.0),
        (11.0, 0.0),
        (11.0, 4.0),
        (5.0, 4.0),
        (5.0, 2.001),
        (5.0005, 2.0005),
        (5.0, 2.0),
    ];
    let mut knots = vec![0.0];
    knots.extend([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 18.5, 32.0, 32.0].map(|k| k / 32.0));
    let rest = [(6.0, 3.0)];
    let polygon: Vec<(f64, f64)> = spline.iter().chain(&rest).copied().collect();
    let probes = [
        ((9.0, 1.0), true),
        ((6.0, 1.0), false),
        ((12.0, 1.0), false),
    ];
    for angle in [0.4 * PI, 0.7 * PI, 1.5 * PI, TAU] {
        let mut topo = Topology::new();
        let face = polyline_spline_profile(&mut topo, &spline, knots.clone(), &rest);
        let solid = revolve(&mut topo, face, Point3::new(0.0, 0.0, 0.0), Z, angle).unwrap();
        check_polygon(&topo, solid, angle, 2, &polygon, &probes);
    }
}

/// A degree-1 spline through 16 points of a half circle, its knots even:
/// samples at 16 even parameters are its vertices, which all lie on the
/// circle its legs cut inside of. It sweeps its legs, not a torus.
#[test]
fn a_polygon_inscribed_in_a_half_circle_sweeps_its_own_legs() {
    let legs = 15_u32;
    let spline: Vec<(f64, f64)> = (0..=legs)
        .map(|k| {
            let (sin, cos) = (PI * f64::from(k) / f64::from(legs) - FRAC_PI_2).sin_cos();
            (8.0 + 2.0 * cos, 2.0 * sin)
        })
        .collect();
    let mut knots = vec![0.0, 0.0];
    knots.extend((1..legs).map(|k| f64::from(k) / f64::from(legs)));
    knots.extend([1.0, 1.0]);
    let probes = [
        ((9.0, 0.0), true),
        ((7.5, 0.0), false),
        ((10.5, 0.0), false),
    ];
    for angle in [0.4 * PI, 0.7 * PI, 1.5 * PI, TAU] {
        let mut topo = Topology::new();
        let face = polyline_spline_profile(&mut topo, &spline, knots.clone(), &[]);
        let solid = revolve(&mut topo, face, Point3::new(0.0, 0.0, 0.0), Z, angle).unwrap();
        check_polygon(&topo, solid, angle, 1, &spline, &probes);
    }
}

/// A degree-1 spline that runs round its shape in the first 2000th of its
/// domain and takes the rest over a leg 0.001 long: even samples past the
/// first all fall on that leg, and one circle runs through them all.
#[test]
fn a_spline_sampled_on_one_short_leg_sweeps_its_whole_shape() {
    let spline = [
        (7.0, 2.0),
        (7.0, 0.0),
        (11.0, 0.0),
        (11.0, 4.0),
        (5.0, 4.0),
        (5.0, 2.001),
        (5.0, 2.0),
    ];
    let knots = vec![0.0, 0.0, 0.0001, 0.0002, 0.0003, 0.0004, 0.0005, 1.0, 1.0];
    let rest = [(6.0, 3.0)];
    let polygon: Vec<(f64, f64)> = spline.iter().chain(&rest).copied().collect();
    let probes = [
        ((9.0, 1.0), true),
        ((6.0, 1.0), false),
        ((12.0, 1.0), false),
    ];
    for angle in [0.4 * PI, 0.7 * PI, 1.5 * PI, TAU] {
        let mut topo = Topology::new();
        let face = polyline_spline_profile(&mut topo, &spline, knots.clone(), &rest);
        let solid = revolve(&mut topo, face, Point3::new(0.0, 0.0, 0.0), Z, angle).unwrap();
        check_polygon(&topo, solid, angle, 2, &polygon, &probes);
    }
}

/// The bulb's arc as a spline stored from its far end: the edge runs
/// against its curve's parameters, and the wire takes it reversed.
#[test]
fn a_turn_of_the_bulb_with_its_spline_run_against_its_edge_sweeps_one_face_per_edge() {
    let z0 = 30.0 - 30.0 * (PI / 6.0).cos();
    let z1 = 60.0 - z0;
    let points = [
        Point3::new(0.0, 8.0, z0),
        Point3::new(0.0, 8.0, z1),
        Point3::new(0.0, 5.0, z1),
        Point3::new(0.0, 5.0, 90.0),
        Point3::new(0.0, 0.0, 90.0),
        Point3::new(0.0, 0.0, z0),
    ];
    for (angle, faces) in [(TAU, 5), (0.7 * PI, 7)] {
        let mut topo = Topology::new();
        let vertices: Vec<_> = points
            .iter()
            .map(|&p| topo.add_vertex(Vertex::new(p, 1e-7)))
            .collect();
        let arc = topo.add_edge(Edge::new(
            vertices[1],
            vertices[0],
            EdgeCurve::NurbsCurve(ellipse_arc()),
        ));
        let mut edges = vec![OrientedEdge::new(arc, false)];
        for i in 1..points.len() {
            let next = (i + 1) % points.len();
            let line = topo.add_edge(Edge::new(vertices[i], vertices[next], EdgeCurve::Line));
            edges.push(OrientedEdge::new(line, true));
        }
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        let face = make_planar_face_from_wire(&mut topo, wire).unwrap();
        let solid = revolve(&mut topo, face, Point3::new(0.0, 0.0, 0.0), Z, angle).unwrap();
        check(&topo, solid, angle, faces, 1, &Mat4::identity());
    }
}

/// The bulb's ellipse arc as a native ellipse edge, stored either way: its
/// span comes from the order of its ends, so an edge stored from the top
/// of the arc and run backward in the wire is a case of its own.
#[test]
fn a_turn_of_the_bulb_with_a_native_ellipse_sweeps_one_face_per_edge() {
    let z0 = 30.0 - 30.0 * (PI / 6.0).cos();
    let z1 = 60.0 - z0;
    let points = [
        Point3::new(0.0, 8.0, z0),
        Point3::new(0.0, 8.0, z1),
        Point3::new(0.0, 5.0, z1),
        Point3::new(0.0, 5.0, 90.0),
        Point3::new(0.0, 0.0, 90.0),
        Point3::new(0.0, 0.0, z0),
    ];
    for stored_backward in [false, true] {
        for (angle, faces) in [(TAU, 5), (0.7 * PI, 7), (1.5 * PI, 7)] {
            let mut topo = Topology::new();
            let vertices: Vec<_> = points
                .iter()
                .map(|&p| topo.add_vertex(Vertex::new(p, 1e-7)))
                .collect();
            // Seen from its normal, the ellipse runs from its stored start to
            // its stored end the short way, through (0, 16, 30).
            let (normal, major, from, to) = if stored_backward {
                (Vec3::new(-1.0, 0.0, 0.0), Z, vertices[1], vertices[0])
            } else {
                (Vec3::new(1.0, 0.0, 0.0), -Z, vertices[0], vertices[1])
            };
            let ellipse = brepkit_math::curves::Ellipse3D::new_with_ref(
                Point3::new(0.0, 0.0, 30.0),
                normal,
                30.0,
                16.0,
                major,
            )
            .unwrap();
            let arc = topo.add_edge(Edge::new(from, to, EdgeCurve::Ellipse(ellipse)));
            let mut edges = vec![OrientedEdge::new(arc, !stored_backward)];
            for i in 1..points.len() {
                let next = (i + 1) % points.len();
                let line = topo.add_edge(Edge::new(vertices[i], vertices[next], EdgeCurve::Line));
                edges.push(OrientedEdge::new(line, true));
            }
            let wire = topo.add_wire(Wire::new(edges, true).unwrap());
            let face = make_planar_face_from_wire(&mut topo, wire).unwrap();
            let solid = revolve(&mut topo, face, Point3::new(0.0, 0.0, 0.0), Z, angle).unwrap();
            check(&topo, solid, angle, faces, 1, &Mat4::identity());
        }
    }
}

/// A degree-1 spline whose ends clear the axis but which reaches it in a
/// span too narrow for samples a 256th of its domain apart to see. Its
/// sweep keeps the quarter turns' faces, as an edge reaching the axis does.
#[test]
fn a_spline_reaching_the_axis_between_samples_keeps_its_quarters() {
    let spline = [
        (10.0, 0.0),
        (10.0, 1.0),
        (0.0, 1.5),
        (10.0, 2.0),
        (10.0, 3.0),
    ];
    let rest = [(15.0, 3.0), (15.0, 0.0)];
    for (angle, quarters) in [(TAU, 4), (0.7 * PI, 2)] {
        let mut topo = Topology::new();
        let face = polyline_spline_profile(
            &mut topo,
            &spline,
            vec![0.0, 0.0, 0.5001, 0.5002, 0.5003, 1.0, 1.0],
            &rest,
        );
        let solid = revolve(&mut topo, face, Point3::new(0.0, 0.0, 0.0), Z, angle).unwrap();
        let walls = solid_faces(&topo, solid)
            .unwrap()
            .iter()
            .filter(|&&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Nurbs(_)))
            .count();
        assert_eq!(walls, quarters, "{angle}: a wall a quarter turn");
    }
}

/// An arc of a circle about a point on the axis, from -60 to +60 degrees,
/// closed by the line between its ends: a ball's zone round a bore. Stored
/// as a rational B-spline, it sweeps the sphere as the same arc stored as a
/// circle does, not a B-spline wall.
#[test]
fn a_full_turn_of_a_circle_arc_stored_as_a_spline_keeps_its_sphere() {
    let radius = 10.0;
    let (r, z) = (0.5 * radius, 0.5 * 3.0_f64.sqrt() * radius);
    let (a, b) = (Point3::new(0.0, r, -z), Point3::new(0.0, r, z));
    let kinds = |stored_as_spline: bool| {
        let mut topo = Topology::new();
        let va = topo.add_vertex(Vertex::new(a, 1e-7));
        let vb = topo.add_vertex(Vertex::new(b, 1e-7));
        let curve = if stored_as_spline {
            EdgeCurve::NurbsCurve(
                NurbsCurve::new(
                    2,
                    vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                    vec![a, Point3::new(0.0, 2.0 * radius, 0.0), b],
                    vec![1.0, 0.5, 1.0],
                )
                .unwrap(),
            )
        } else {
            EdgeCurve::Circle(
                brepkit_math::curves::Circle3D::new_with_ref(
                    Point3::new(0.0, 0.0, 0.0),
                    Vec3::new(1.0, 0.0, 0.0),
                    radius,
                    Vec3::new(0.0, 1.0, 0.0),
                )
                .unwrap(),
            )
        };
        let arc = topo.add_edge(Edge::new(va, vb, curve));
        let bore = topo.add_edge(Edge::new(vb, va, EdgeCurve::Line));
        let wire = topo.add_wire(
            Wire::new(
                vec![OrientedEdge::new(arc, true), OrientedEdge::new(bore, true)],
                true,
            )
            .unwrap(),
        );
        let face = make_planar_face_from_wire(&mut topo, wire).unwrap();
        let solid = revolve(&mut topo, face, Point3::new(0.0, 0.0, 0.0), Z, TAU).unwrap();
        let report = validate_solid(&topo, solid).unwrap();
        assert!(report.is_valid(), "{:?}", report.issues);
        // A ball's zone of height h about its bore holds pi h^3 / 6.
        let volume = PI * (2.0 * z).powi(3) / 6.0;
        let measured = solid_volume(&topo, solid, 0.001).unwrap();
        assert!(
            (measured - volume).abs() < 1e-5 * volume,
            "{measured} against {volume}"
        );
        let mut kinds: Vec<&str> = solid_faces(&topo, solid)
            .unwrap()
            .iter()
            .map(|&f| match topo.face(f).unwrap().surface() {
                FaceSurface::Sphere(_) => "sphere",
                FaceSurface::Cylinder(_) => "cylinder",
                FaceSurface::Nurbs(_) => "nurbs",
                FaceSurface::Plane { .. } => "plane",
                FaceSurface::Cone(_) => "cone",
                FaceSurface::Torus(_) => "torus",
            })
            .collect();
        kinds.sort_unstable();
        kinds
    };
    let spline = kinds(true);
    assert!(!spline.contains(&"nurbs"), "{spline:?}");
    assert_eq!(spline, kinds(false));
}

/// A half ellipse in the xz plane closed along the z axis, the arc as the
/// two rational quarter spans a reference kernel writes, makes a flat face.
#[test]
fn a_half_ellipse_closed_along_its_axis_is_flat() {
    let w = FRAC_1_SQRT_2;
    let arc = NurbsCurve::new(
        2,
        vec![
            -FRAC_PI_2, -FRAC_PI_2, -FRAC_PI_2, 0.0, 0.0, FRAC_PI_2, FRAC_PI_2, FRAC_PI_2,
        ],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(10.0, 0.0, 0.0),
            Point3::new(10.0, 0.0, 20.0),
            Point3::new(10.0, 0.0, 40.0),
            Point3::new(0.0, 0.0, 40.0),
        ],
        vec![1.0, w, 1.0, w, 1.0],
    )
    .unwrap();
    let mut topo = Topology::new();
    let face = profile(
        &mut topo,
        &[Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.0, 40.0)],
        &[(0, arc)],
    );
    let solid = revolve(&mut topo, face, Point3::new(0.0, 0.0, 0.0), Z, TAU).unwrap();
    let volume = 4.0 / 3.0 * PI * 10.0 * 10.0 * 20.0;
    let measured = solid_volume(&topo, solid, 0.001).unwrap();
    assert!(
        (measured - volume).abs() < 1e-5 * volume,
        "{measured} against {volume}"
    );
}

/// The ellipse about the origin of radius 10 along x and 20 along z, in the
/// xz plane, as the rational quarter spans a reference kernel writes, from
/// -90 to +90 degrees, or from 0 to +90 for a dome.
fn meridian(half: bool) -> NurbsCurve {
    let w = FRAC_1_SQRT_2;
    if half {
        NurbsCurve::new(
            2,
            vec![
                -FRAC_PI_2, -FRAC_PI_2, -FRAC_PI_2, 0.0, 0.0, FRAC_PI_2, FRAC_PI_2, FRAC_PI_2,
            ],
            vec![
                Point3::new(0.0, 0.0, -20.0),
                Point3::new(10.0, 0.0, -20.0),
                Point3::new(10.0, 0.0, 0.0),
                Point3::new(10.0, 0.0, 20.0),
                Point3::new(0.0, 0.0, 20.0),
            ],
            vec![1.0, w, 1.0, w, 1.0],
        )
        .unwrap()
    } else {
        NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, FRAC_PI_2, FRAC_PI_2, FRAC_PI_2],
            vec![
                Point3::new(10.0, 0.0, 0.0),
                Point3::new(10.0, 0.0, 20.0),
                Point3::new(0.0, 0.0, 20.0),
            ],
            vec![1.0, w, 1.0],
        )
        .unwrap()
    }
}

/// A full turn's checks: valid, watertight, `faces` faces, the volume, and
/// points inside and out, carried by `pose`.
fn check_turn(
    topo: &Topology,
    solid: brepkit_topology::solid::SolidId,
    faces: usize,
    volume: f64,
    pose: &Mat4,
) {
    let report = validate_solid(topo, solid).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    assert!(is_watertight(&tessellate_solid(topo, solid, 0.01).unwrap()));
    assert_eq!(solid_faces(topo, solid).unwrap().len(), faces);
    let measured = solid_volume(topo, solid, 0.001).unwrap();
    assert!(
        (measured - volume).abs() < 1e-5 * volume,
        "{measured} against {volume}"
    );
    let oriented = oriented_solid_volume(topo, solid, 0.001).unwrap();
    assert!(
        (oriented - volume).abs() < 1e-3 * volume,
        "oriented {oriented} against {volume}"
    );
    for (point, inside) in [
        (Point3::new(-3.0, 4.0, 5.0), true),
        (Point3::new(0.0, -9.0, 2.0), true),
        (Point3::new(0.0, 9.5, 18.0), false),
        (Point3::new(-11.0, 0.0, 5.0), false),
    ] {
        let point = pose.mul_point(point);
        let got = classify_point(topo, solid, point, 0.01, 1e-7).unwrap();
        let expected = if inside {
            PointClassification::Inside
        } else {
            PointClassification::Outside
        };
        assert_eq!(got, expected, "{point:?}");
    }
}

/// The egg's meridian stored from the top, against its spline's parameters:
/// it sweeps one face, the same as stored from the bottom.
#[test]
fn a_full_turn_of_a_half_ellipse_stored_against_its_spline_sweeps_one_face() {
    let mut topo = Topology::new();
    let face = profile(
        &mut topo,
        &[Point3::new(0.0, 0.0, 20.0), Point3::new(0.0, 0.0, -20.0)],
        &[(0, meridian(true))],
    );
    let solid = revolve(&mut topo, face, Point3::new(0.0, 0.0, 0.0), Z, TAU).unwrap();
    check_turn(
        &topo,
        solid,
        1,
        4.0 / 3.0 * PI * 10.0 * 10.0 * 20.0,
        &Mat4::identity(),
    );
}

/// A full turn of a half ellipse closed along its axis sweeps one wall, pole
/// to pole, as a reference kernel's does.
#[test]
fn a_full_turn_of_a_half_ellipse_on_its_axis_sweeps_one_face() {
    let mut topo = Topology::new();
    let face = profile(
        &mut topo,
        &[Point3::new(0.0, 0.0, -20.0), Point3::new(0.0, 0.0, 20.0)],
        &[(0, meridian(true))],
    );
    let solid = revolve(&mut topo, face, Point3::new(0.0, 0.0, 0.0), Z, TAU).unwrap();
    check_turn(
        &topo,
        solid,
        1,
        4.0 / 3.0 * PI * 10.0 * 10.0 * 20.0,
        &Mat4::identity(),
    );
}

/// A full turn of a quarter ellipse from a base on to its axis sweeps a dome:
/// one wall closing to a point on the axis, and the base's disc.
#[test]
fn a_full_turn_of_a_quarter_ellipse_to_its_axis_sweeps_a_dome_and_a_disc() {
    let mut topo = Topology::new();
    let face = profile(
        &mut topo,
        &[
            Point3::new(10.0, 0.0, 0.0),
            Point3::new(0.0, 0.0, 20.0),
            Point3::new(0.0, 0.0, 0.0),
        ],
        &[(0, meridian(false))],
    );
    let solid = revolve(&mut topo, face, Point3::new(0.0, 0.0, 0.0), Z, TAU).unwrap();
    check_turn(
        &topo,
        solid,
        2,
        2.0 / 3.0 * PI * 10.0 * 10.0 * 20.0,
        &Mat4::identity(),
    );
}

/// The egg and the dome turned off the z axis, mirrored, and both.
#[test]
fn a_full_turn_of_the_egg_and_the_dome_in_other_poses_sweeps_their_faces() {
    let turned = Mat4::translation(4.0, -3.0, 7.0) * Mat4::rotation_x(0.9) * Mat4::rotation_y(0.35);
    for pose in [
        turned,
        Mat4::scale(1.0, 1.0, -1.0),
        turned * Mat4::scale(-1.0, 1.0, 1.0),
    ] {
        let (origin, axis) = posed_axis(&pose);
        for (half, points, faces, volume) in [
            (
                true,
                vec![Point3::new(0.0, 0.0, -20.0), Point3::new(0.0, 0.0, 20.0)],
                1,
                4.0 / 3.0 * PI * 10.0 * 10.0 * 20.0,
            ),
            (
                false,
                vec![
                    Point3::new(10.0, 0.0, 0.0),
                    Point3::new(0.0, 0.0, 20.0),
                    Point3::new(0.0, 0.0, 0.0),
                ],
                2,
                2.0 / 3.0 * PI * 10.0 * 10.0 * 20.0,
            ),
        ] {
            let mut topo = Topology::new();
            let points: Vec<Point3> = points.iter().map(|&p| pose.mul_point(p)).collect();
            let face = profile(
                &mut topo,
                &points,
                &[(0, posed_curve(&pose, &meridian(half)))],
            );
            let solid = revolve(&mut topo, face, origin, axis, TAU).unwrap();
            check_turn(&topo, solid, faces, volume, &pose);
        }
    }
}

/// A part turn's checks: valid, watertight, `faces` faces, one of them the
/// ellipse's wall, its share of the whole turn's `volume`, and points inside
/// and out half way round.
fn check_part(
    topo: &Topology,
    solid: brepkit_topology::solid::SolidId,
    angle: f64,
    faces: usize,
    volume: f64,
) {
    let label = format!("{angle}");
    let report = validate_solid(topo, solid).unwrap();
    assert!(report.is_valid(), "{label}: {:?}", report.issues);
    assert!(
        is_watertight(&tessellate_solid(topo, solid, 0.01).unwrap()),
        "{label}"
    );
    let all = solid_faces(topo, solid).unwrap();
    assert_eq!(all.len(), faces, "{label}");
    let walls = all
        .iter()
        .filter(|&&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Nurbs(_)))
        .count();
    assert_eq!(walls, 1, "{label}: the ellipse's wall");
    let volume = volume * angle / TAU;
    let measured = solid_volume(topo, solid, 0.001).unwrap();
    assert!(
        (measured - volume).abs() < 1e-5 * volume,
        "{label}: {measured} against {volume}"
    );
    let oriented = oriented_solid_volume(topo, solid, 0.001).unwrap();
    assert!(
        (oriented - volume).abs() < 1e-3 * volume,
        "{label}: oriented {oriented} against {volume}"
    );
    let (sin, cos) = (0.5 * angle).sin_cos();
    for (r, z, inside) in [
        (4.0, 5.0, true),
        (9.0, 2.0, true),
        (9.5, 18.0, false),
        (11.0, 5.0, false),
    ] {
        let point = Point3::new(r * cos, r * sin, z);
        let got = classify_point(topo, solid, point, 0.01, 1e-7).unwrap();
        let expected = if inside {
            PointClassification::Inside
        } else {
            PointClassification::Outside
        };
        assert_eq!(got, expected, "{label}: {point:?}");
    }
}

/// A part turn of a dome's meridian sweeps one wall closing to its point on
/// the axis, one floor, and the two ends, however many quarter turns it
/// takes.
#[test]
fn a_part_turn_of_a_quarter_ellipse_to_its_axis_sweeps_one_wall_and_one_floor() {
    for angle in [FRAC_PI_2, 0.7 * PI, PI, 1.5 * PI, 1.9 * PI] {
        let mut topo = Topology::new();
        let face = profile(
            &mut topo,
            &[
                Point3::new(10.0, 0.0, 0.0),
                Point3::new(0.0, 0.0, 20.0),
                Point3::new(0.0, 0.0, 0.0),
            ],
            &[(0, meridian(false))],
        );
        let solid = revolve(&mut topo, face, Point3::new(0.0, 0.0, 0.0), Z, angle).unwrap();
        check_part(&topo, solid, angle, 4, 2.0 / 3.0 * PI * 10.0 * 10.0 * 20.0);
    }
}

/// A part turn of an egg's meridian sweeps one wall, a lune pole to pole,
/// and the two ends.
#[test]
fn a_part_turn_of_a_half_ellipse_on_its_axis_sweeps_one_lune() {
    for angle in [FRAC_PI_2, 0.7 * PI, PI, 1.5 * PI, 1.9 * PI] {
        let mut topo = Topology::new();
        let face = profile(
            &mut topo,
            &[Point3::new(0.0, 0.0, -20.0), Point3::new(0.0, 0.0, 20.0)],
            &[(0, meridian(true))],
        );
        let solid = revolve(&mut topo, face, Point3::new(0.0, 0.0, 0.0), Z, angle).unwrap();
        check_part(&topo, solid, angle, 3, 4.0 / 3.0 * PI * 10.0 * 10.0 * 20.0);
    }
}

/// A degree-1 spline from a point on the axis that comes back to the axis in
/// a span too narrow for samples a 256th of its domain apart to see. Its
/// sweep keeps the quarter turns' faces, as an edge reaching the axis
/// between its ends does.
#[test]
fn a_spline_from_the_axis_reaching_it_again_between_samples_keeps_its_quarters() {
    let spline = [
        (0.0, 0.0),
        (10.0, 1.0),
        (0.0, 1.5),
        (10.0, 2.0),
        (10.0, 3.0),
    ];
    let rest = [(12.0, 3.0), (12.0, 0.0)];
    for (angle, quarters) in [(TAU, 4), (0.7 * PI, 2)] {
        let mut topo = Topology::new();
        let face = polyline_spline_profile(
            &mut topo,
            &spline,
            vec![0.0, 0.0, 0.5001, 0.5002, 0.5003, 1.0, 1.0],
            &rest,
        );
        let solid = revolve(&mut topo, face, Point3::new(0.0, 0.0, 0.0), Z, angle).unwrap();
        let walls = solid_faces(&topo, solid)
            .unwrap()
            .iter()
            .filter(|&&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Nurbs(_)))
            .count();
        assert_eq!(walls, quarters, "{angle}: a wall a quarter turn");
    }
}

/// A quarter circle from the axis down to a base on it, stored as the
/// rational B-spline a file holds, closed along the axis and the base: a
/// half ball. It sweeps the sphere as the same arc stored as a circle does,
/// not a B-spline wall.
#[test]
fn a_full_turn_of_a_quarter_circle_stored_as_a_spline_keeps_its_sphere() {
    let radius = 10.0;
    let (top, rim, centre) = (
        Point3::new(0.0, 0.0, radius),
        Point3::new(0.0, radius, 0.0),
        Point3::new(0.0, 0.0, 0.0),
    );
    let kinds = |stored_as_spline: bool| {
        let mut topo = Topology::new();
        let [vt, vr, vc] = [top, rim, centre].map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
        let curve = if stored_as_spline {
            EdgeCurve::NurbsCurve(
                NurbsCurve::new(
                    2,
                    vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                    vec![rim, Point3::new(0.0, radius, radius), top],
                    vec![1.0, FRAC_1_SQRT_2, 1.0],
                )
                .unwrap(),
            )
        } else {
            EdgeCurve::Circle(
                brepkit_math::curves::Circle3D::new_with_ref(
                    centre,
                    Vec3::new(1.0, 0.0, 0.0),
                    radius,
                    Vec3::new(0.0, 1.0, 0.0),
                )
                .unwrap(),
            )
        };
        let arc = topo.add_edge(Edge::new(vr, vt, curve));
        let along = topo.add_edge(Edge::new(vt, vc, EdgeCurve::Line));
        let base = topo.add_edge(Edge::new(vc, vr, EdgeCurve::Line));
        let wire = topo.add_wire(
            Wire::new(
                [arc, along, base]
                    .iter()
                    .map(|&e| OrientedEdge::new(e, true))
                    .collect(),
                true,
            )
            .unwrap(),
        );
        let face = make_planar_face_from_wire(&mut topo, wire).unwrap();
        let solid = revolve(&mut topo, face, centre, Z, TAU).unwrap();
        let report = validate_solid(&topo, solid).unwrap();
        assert!(report.is_valid(), "{:?}", report.issues);
        let volume = 2.0 / 3.0 * PI * radius.powi(3);
        let measured = solid_volume(&topo, solid, 0.001).unwrap();
        assert!(
            (measured - volume).abs() < 1e-5 * volume,
            "{measured} against {volume}"
        );
        let mut kinds: Vec<&str> = solid_faces(&topo, solid)
            .unwrap()
            .iter()
            .map(|&f| match topo.face(f).unwrap().surface() {
                FaceSurface::Sphere(_) => "sphere",
                FaceSurface::Cylinder(_) => "cylinder",
                FaceSurface::Nurbs(_) => "nurbs",
                FaceSurface::Plane { .. } => "plane",
                FaceSurface::Cone(_) => "cone",
                FaceSurface::Torus(_) => "torus",
            })
            .collect();
        kinds.sort_unstable();
        kinds
    };
    let spline = kinds(true);
    assert!(!spline.contains(&"nurbs"), "{spline:?}");
    assert_eq!(spline, kinds(false));
}

/// The farthest a mesh vertex of a full turn of `spline`'s meridian, closed
/// along the axis, lies from the axis, off the seam: the seam's own samples
/// hold every vertex of the meridian.
fn meshed_reach(spline: &[(f64, f64)], knots: Vec<f64>) -> f64 {
    let mut topo = Topology::new();
    let face = polyline_spline_profile(&mut topo, spline, knots, &[]);
    let solid = revolve(&mut topo, face, Point3::new(0.0, 0.0, 0.0), Z, TAU).unwrap();
    let mesh = tessellate_solid(&topo, solid, 0.01).unwrap();
    mesh.positions
        .iter()
        .filter(|p| p.x().abs() > 1e-6)
        .map(|p| p.x().hypot(p.y()))
        .fold(0.0, f64::max)
}

/// A degree-1 meridian pole to pole through radius 10 at its middle knot:
/// two divisions pole to pole hold it exactly, and the mesh keeps its
/// middle row, out at radius 10.
#[test]
fn a_full_turn_of_a_two_span_meridian_meshes_its_middle_row() {
    let reach = meshed_reach(
        &[(0.0, -20.0), (10.0, 0.0), (0.0, 20.0)],
        vec![0.0, 0.0, 0.5, 1.0, 1.0],
    );
    assert!(reach >= 10.0 - 0.01, "{reach}");
}

/// A degree-1 meridian pole to pole, at radius 10 but for a spike out to
/// radius 50 in spans a millionth of its domain wide, which no row of an
/// even grid falls in: the mesh reaches the spike.
#[test]
fn a_full_turn_of_a_meridian_with_a_narrow_spike_meshes_the_spike() {
    let reach = meshed_reach(
        &[
            (0.0, -20.0),
            (10.0, -1.0),
            (50.0, 0.0),
            (10.0, 1.0),
            (0.0, 20.0),
        ],
        vec![0.0, 0.0, 0.300_001, 0.300_002, 0.300_003, 1.0, 1.0],
    );
    assert!(reach >= 50.0 - 0.01, "{reach}");
}
