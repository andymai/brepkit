//! Offsets and shells that keep the input's topology are built exact: every
//! face stays on its surface's analytic offset, the solid is valid and
//! meshes watertight, and it measures its closed-form volume, however the
//! input is placed.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::f64::consts::PI;

use brepkit_check::classify::{ClassifyOptions, PointClassification, classify_point};
use brepkit_math::curves::Circle3D;
use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::fitting::interpolate;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::offset_v2::offset_solid_v2;
use brepkit_operations::primitives::{make_box, make_cone, make_cylinder, make_sphere, make_torus};
use brepkit_operations::shell_op::shell;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::OrientedEdge;

type Make = fn(&mut Topology) -> SolidId;
type Build<'a> = &'a dyn Fn(&mut Topology) -> SolidId;

/// Points of the input's frame that must lie in the result's material, and
/// points that must not.
type Probes = (&'static [(f64, f64, f64)], &'static [(f64, f64, f64)]);

/// Ray-cast each probe, carried by `place`, against the result.
fn assert_material(topo: &Topology, solid: SolidId, place: &Mat4, probes: Probes, label: &str) {
    let (inside, outside) = probes;
    for (points, want) in [
        (inside, PointClassification::Inside),
        (outside, PointClassification::Outside),
    ] {
        for &(x, y, z) in points {
            let p = place.mul_point(Point3::new(x, y, z));
            let got = classify_point(topo, solid, p, &ClassifyOptions::default()).unwrap();
            assert_eq!(got, want, "{label}: ({x}, {y}, {z})");
        }
    }
}

/// A frustum's volume from its height and end radii.
fn frustum(h: f64, a: f64, b: f64) -> f64 {
    PI * h / 3.0 * b.mul_add(b, a.mul_add(a, a * b))
}

/// `make_cone(5, 2, 10)`'s wall moves `1 / cos` of its slant per unit of
/// offset, measured across the axis.
fn cone_shift() -> f64 {
    1.09_f64.sqrt()
}

/// Upright, turned and moved, and mirrored.
fn poses() -> [(&'static str, Mat4); 3] {
    [
        ("upright", Mat4::identity()),
        (
            "turned",
            Mat4::translation(1.5, -2.0, 0.7) * Mat4::rotation_x(0.7) * Mat4::rotation_z(0.4),
        ),
        ("mirrored", Mat4::scale(-1.0, 1.0, 1.0)),
    ]
}

/// Every check the tests share: valid, watertight, no face refit as NURBS,
/// and the volume within `1e-9` of `truth`.
fn assert_exact(topo: &Topology, solid: SolidId, truth: f64, label: &str) {
    let report = validate_solid(topo, solid).unwrap();
    assert!(report.is_valid(), "{label}: {:?}", report.issues);
    let mesh = tessellate_solid(topo, solid, 0.01).unwrap();
    assert!(is_watertight(&mesh), "{label}: open or non-manifold mesh");
    for f in solid_faces(topo, solid).unwrap() {
        let surface = topo.face(f).unwrap().surface();
        assert!(
            !matches!(surface, FaceSurface::Nurbs(_)),
            "{label}: a face was refit as NURBS"
        );
    }
    let volume = solid_volume(topo, solid, 0.01).unwrap();
    assert!(
        (volume - truth).abs() < 1e-9 * truth,
        "{label}: volume {volume}, truth {truth}"
    );
}

/// The planar face whose outward normal points along `up` and lies furthest
/// along it.
fn top_face(topo: &Topology, solid: SolidId, up: Vec3) -> FaceId {
    let mut best: Option<(f64, FaceId)> = None;
    for f in solid_faces(topo, solid).unwrap() {
        let face = topo.face(f).unwrap();
        if let FaceSurface::Plane { normal, d } = face.surface() {
            let n = if face.is_reversed() {
                -*normal
            } else {
                *normal
            };
            if n.dot(up) > 0.9 {
                let height = d * normal.dot(up);
                if best.is_none_or(|(h, _)| height > h) {
                    best = Some((height, f));
                }
            }
        }
    }
    best.unwrap().1
}

/// A box, a cylinder, a frustum, a sphere and a torus offset one unit in and
/// out, upright, turned and mirrored: each offset is exact.
#[test]
fn primitives_offset_exactly() {
    let k = cone_shift();
    let cases: [(&str, Make, f64, f64); 5] = [
        (
            "box",
            |t| make_box(t, 10.0, 10.0, 10.0).unwrap(),
            512.0,
            1728.0,
        ),
        (
            "cylinder",
            |t| make_cylinder(t, 5.0, 10.0).unwrap(),
            PI * 16.0 * 8.0,
            PI * 36.0 * 12.0,
        ),
        (
            "frustum",
            |t| make_cone(t, 5.0, 2.0, 10.0).unwrap(),
            frustum(8.0, 4.7 - k, 2.3 - k),
            frustum(12.0, 5.3 + k, 1.7 + k),
        ),
        (
            "sphere",
            |t| make_sphere(t, 5.0, 32).unwrap(),
            4.0 / 3.0 * PI * 64.0,
            4.0 / 3.0 * PI * 216.0,
        ),
        (
            "torus",
            |t| make_torus(t, 6.0, 2.0, 32).unwrap(),
            2.0 * PI * PI * 6.0,
            2.0 * PI * PI * 54.0,
        ),
    ];
    for (name, make, inward, outward) in cases {
        for (pose, place) in poses() {
            for (distance, truth) in [(-1.0, inward), (1.0, outward)] {
                let mut topo = Topology::new();
                let solid = make(&mut topo);
                transform_solid(&mut topo, solid, &place).unwrap();
                let offset = offset_solid_v2(&mut topo, solid, distance).unwrap();
                assert_exact(&topo, offset, truth, &format!("{name} {pose} {distance}"));
            }
        }
    }
}

/// An L of two 10 x 4 x 4 bars (a concave edge along its inner corner) and
/// a 10 x 10 x 4 plate bored through by a radius-2 hole, offset in and out:
/// both keep their topology and are exact, the hole's wall moving the other
/// way to the plate's, and the material lies where the offset puts it (the
/// L's skin gone or its inner corner filled, the bore wider or narrower).
#[test]
fn concave_and_holed_solids_offset_exactly() {
    let ell: Make = |t| {
        let a = make_box(t, 10.0, 4.0, 4.0).unwrap();
        let b = make_box(t, 4.0, 10.0, 4.0).unwrap();
        boolean(t, BooleanOp::Fuse, a, b).unwrap()
    };
    let plate: Make = |t| {
        let b = make_box(t, 10.0, 10.0, 4.0).unwrap();
        let c = make_cylinder(t, 2.0, 10.0).unwrap();
        transform_solid(t, c, &Mat4::translation(5.0, 5.0, -3.0)).unwrap();
        boolean(t, BooleanOp::Cut, b, c).unwrap()
    };
    let cases: [(&str, Make, f64, f64, Probes); 4] = [
        (
            "ell",
            ell,
            -1.0,
            2.0 * 8.0 * 2.0 * 2.0 - 2.0 * 2.0 * 2.0,
            (
                &[(2.0, 2.0, 2.0), (8.0, 2.0, 2.0)],
                &[(0.5, 2.0, 2.0), (5.0, 5.0, 2.0)],
            ),
        ),
        (
            "ell",
            ell,
            1.0,
            2.0 * 12.0 * 6.0 * 6.0 - 6.0 * 6.0 * 6.0,
            (
                &[(-0.5, 2.0, 2.0), (4.5, 4.5, 2.0)],
                &[(6.0, 6.0, 2.0), (-1.5, 2.0, 2.0)],
            ),
        ),
        (
            "plate",
            plate,
            -0.5,
            9.0 * 9.0 * 3.0 - PI * 2.5 * 2.5 * 3.0,
            (&[(5.0, 7.7, 2.0)], &[(5.0, 7.3, 2.0), (0.3, 2.0, 2.0)]),
        ),
        (
            "plate",
            plate,
            0.5,
            11.0 * 11.0 * 5.0 - PI * 1.5 * 1.5 * 5.0,
            (&[(5.0, 6.7, 2.0), (-0.3, 2.0, 4.3)], &[(5.0, 6.3, 2.0)]),
        ),
    ];
    for (name, make, distance, truth, probes) in cases {
        for (pose, place) in poses() {
            let mut topo = Topology::new();
            let solid = make(&mut topo);
            transform_solid(&mut topo, solid, &place).unwrap();
            let offset = offset_solid_v2(&mut topo, solid, distance).unwrap();
            let label = format!("{name} {pose} {distance}");
            assert_exact(&topo, offset, truth, &label);
            assert_material(&topo, offset, &place, probes, &label);
        }
    }
}

/// A cylinder and a frustum shelled one unit thick with their tops open,
/// and a sphere and a torus hollowed one unit thick, upright, turned and
/// mirrored: each wall stays on the input's analytic surfaces and their
/// offsets, the solid is exact, and the wall holds material where the
/// cavity and the outside do not.
#[test]
fn curved_solids_shell_exactly() {
    let k = cone_shift();
    let cases: [(&str, Make, bool, f64, Probes); 4] = [
        (
            "cylinder",
            |t| make_cylinder(t, 5.0, 10.0).unwrap(),
            true,
            PI * 25.0 * 10.0 - PI * 16.0 * 9.0,
            (
                &[(4.5, 0.0, 5.0), (0.0, 0.0, 0.5)],
                &[(0.0, 0.0, 5.0), (5.5, 0.0, 5.0)],
            ),
        ),
        (
            "frustum",
            |t| make_cone(t, 5.0, 2.0, 10.0).unwrap(),
            true,
            frustum(10.0, 5.0, 2.0) - frustum(9.0, 4.7 - k, 2.0 - k),
            (&[(0.0, 0.0, 0.5)], &[(0.0, 0.0, 5.0)]),
        ),
        (
            "sphere",
            |t| make_sphere(t, 5.0, 32).unwrap(),
            false,
            4.0 / 3.0 * PI * 61.0,
            (&[(4.5, 0.0, 0.3)], &[(0.0, 0.0, 0.3), (5.5, 0.0, 0.3)]),
        ),
        (
            "torus",
            |t| make_torus(t, 6.0, 2.0, 32).unwrap(),
            false,
            2.0 * PI * PI * 18.0,
            (&[(7.5, 0.0, 0.0)], &[(6.0, 0.0, 0.0), (0.0, 0.0, 0.0)]),
        ),
    ];
    for (name, make, open_top, truth, probes) in cases {
        for (pose, place) in poses() {
            let mut topo = Topology::new();
            let solid = make(&mut topo);
            transform_solid(&mut topo, solid, &place).unwrap();
            let up = place.mul_point(Point3::new(0.0, 0.0, 1.0))
                - place.mul_point(Point3::new(0.0, 0.0, 0.0));
            let open = if open_top {
                vec![top_face(&topo, solid, up)]
            } else {
                vec![]
            };
            let hollow = shell(&mut topo, solid, 1.0, &open).unwrap();
            let label = format!("{name} {pose}");
            assert_exact(&topo, hollow, truth, &label);
            assert_material(&topo, hollow, &place, probes, &label);
        }
    }
}

/// A post of radius 5 with its rim rounded by 1 at the top, or with a disc
/// at its foot and the corner between them rounded.
fn rounded_post(topo: &mut Topology, foot: bool) -> SolidId {
    let mut solid = make_cylinder(topo, 5.0, 10.0).unwrap();
    if foot {
        let disc = make_cylinder(topo, 12.0, 3.0).unwrap();
        solid = boolean(topo, BooleanOp::Fuse, solid, disc).unwrap();
    }
    let height = if foot { 3.0 } else { 10.0 };
    let rim: Vec<EdgeId> = solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .filter(|&e| {
            matches!(topo.edge(e).unwrap().curve(), EdgeCurve::Circle(c)
                if (c.radius() - 5.0).abs() < 1e-9 && (c.center().z() - height).abs() < 1e-9)
        })
        .collect();
    assert_eq!(rim.len(), 1);
    let rounded = fillet_v2(topo, solid, &rim, 1.0).unwrap();
    assert!(rounded.failed.is_empty(), "{:?}", rounded.failed);
    rounded.solid
}

/// The face of `solid` that is not flat and that `keep` takes.
fn wall(topo: &Topology, solid: SolidId, keep: impl Fn(&FaceSurface) -> bool) -> FaceId {
    solid_faces(topo, solid)
        .unwrap()
        .into_iter()
        .find(|&f| {
            let surface = topo.face(f).unwrap().surface();
            !matches!(surface, FaceSurface::Plane { .. }) && keep(surface)
        })
        .unwrap()
}

/// Turn the vertex of the rim of `wall` that `keep` takes by `by` about the
/// axis. The wall's seam then runs aslant between its rims, or winds round
/// between them where `by` is a whole turn.
fn turn_rim(topo: &mut Topology, wall: FaceId, by: f64, keep: impl Fn(&Circle3D) -> bool) {
    let surface = topo.face(wall).unwrap().surface().clone();
    let wire = topo.wire(topo.face(wall).unwrap().outer_wire()).unwrap();
    let edges: Vec<EdgeId> = wire.edges().iter().map(OrientedEdge::edge).collect();
    let find = |wanted: &dyn Fn(EdgeId) -> bool| edges.iter().copied().find(|&e| wanted(e));
    let rim = find(&|e| {
        matches!(topo.edge(e).unwrap().curve(), EdgeCurve::Circle(c)
            if topo.edge(e).unwrap().start() == topo.edge(e).unwrap().end() && keep(c))
    })
    .unwrap();
    let seam = find(&|e| topo.edge(e).unwrap().start() != topo.edge(e).unwrap().end()).unwrap();

    let old = topo.edge(rim).unwrap().start();
    let (from, to) = (
        topo.edge(seam).unwrap().start(),
        topo.edge(seam).unwrap().end(),
    );
    let at = |v| {
        let point = topo.vertex(v).unwrap().point();
        surface.project_point(point).unwrap()
    };
    let ((u, v), (_, end)) = (at(from), at(to));
    let sweep = if matches!(surface, FaceSurface::Torus(_)) {
        (end - v + PI).rem_euclid(2.0 * PI) - PI
    } else {
        end - v
    };
    let points: Vec<Point3> = (0..=64)
        .map(|k| {
            let share = f64::from(k) / 64.0;
            let turned = if from == old { 1.0 - share } else { share };
            surface
                .evaluate(by.mul_add(turned, u), sweep.mul_add(share, v))
                .unwrap()
        })
        .collect();
    let edge = topo.edge_mut(seam).unwrap();
    edge.set_curve(EdgeCurve::NurbsCurve(interpolate(&points, 3).unwrap()));
    if by.rem_euclid(2.0 * PI) < 1e-9 {
        return;
    }
    let moved = if from == old { points[0] } else { points[64] };
    let vertex = topo.add_vertex(Vertex::new(moved, 1e-7));
    let edge = topo.edge_mut(rim).unwrap();
    edge.set_start(vertex);
    edge.set_end(vertex);
    let edge = topo.edge_mut(seam).unwrap();
    if from == old {
        edge.set_start(vertex);
    } else {
        edge.set_end(vertex);
    }
}

/// What a corner of 90 degrees loses or gains when it is rounded by `r`: the
/// `r` by `r` square less its quarter disc, turned about an axis `big` from
/// the disc's centre. The square lies past the centre where `side` is 1, and
/// short of it where `side` is -1.
fn rounding(big: f64, r: f64, side: f64) -> f64 {
    let square = r * r * (side * r / 2.0 + big);
    let quarter = PI * r * r / 4.0 * (side * 4.0 * r / (3.0 * PI) + big);
    2.0 * PI * (square - quarter)
}

/// A rounded rim whose two edges have their vertices at different angles,
/// offset out and in and shelled: the seam between them is a spline aslant
/// on the torus, and each result is as exact as with the vertices in line.
#[test]
fn a_rounding_with_an_aslant_seam_offsets_and_shells_exactly() {
    let post = |d: f64| PI * (5.0 + d).powi(2) * (10.0 + 2.0 * d) - rounding(4.0, 1.0 + d, 1.0);
    let footed = |d: f64| {
        PI * (12.0 + d).powi(2) * (3.0 + 2.0 * d)
            + PI * (5.0 + d).powi(2) * 7.0
            + rounding(6.0, 1.0 - d, -1.0)
    };
    for by in [0.0, 0.01, 0.5, -2.0, 3.6] {
        for (pose, place) in poses() {
            for foot in [false, true] {
                let make = |topo: &mut Topology| {
                    let solid = rounded_post(topo, foot);
                    if by != 0.0 {
                        let tube = wall(topo, solid, |s| matches!(s, FaceSurface::Torus(_)));
                        let across = if foot { 6.0 } else { 4.0 };
                        turn_rim(topo, tube, by, |rim| (rim.radius() - across).abs() < 1e-9);
                    }
                    transform_solid(topo, solid, &place).unwrap();
                    solid
                };
                let label = format!("foot {foot}, turned by {by}, {pose}");
                let truth = |d: f64| if foot { footed(d) } else { post(d) };
                let mut topo = Topology::new();
                let solid = make(&mut topo);
                let volume = solid_volume(&topo, solid, 0.01).unwrap();
                assert!((volume - truth(0.0)).abs() < 1e-8 * volume, "{label}");
                for distance in [0.5, -0.3] {
                    let label = format!("{label}, offset by {distance}");
                    let offset = offset_solid_v2(&mut topo, solid, distance);
                    assert!(offset.is_ok(), "{label}: {offset:?}");
                    assert_exact(&topo, offset.unwrap(), truth(distance), &label);
                }
                if !foot {
                    let down = place.mul_point(Point3::new(0.0, 0.0, -1.0))
                        - place.mul_point(Point3::new(0.0, 0.0, 0.0));
                    let open = top_face(&topo, solid, down);
                    let hollow = shell(&mut topo, solid, 0.5, &[open]).unwrap();
                    let cavity = PI * 4.5 * 4.5 * 9.5 - rounding(4.0, 0.5, 1.0);
                    assert_exact(
                        &topo,
                        hollow,
                        truth(0.0) - cavity,
                        &format!("{label}, shelled"),
                    );
                }
            }
        }
    }
}

/// A cylinder and a frustum whose two rims have their vertices at different
/// angles, as an imported part can hold, offset in and out and shelled: the
/// seam between them is a spline round the wall, and each result is as exact
/// as with the vertices in line.
#[test]
fn a_wall_with_an_aslant_seam_offsets_and_shells_exactly() {
    let k = cone_shift();
    let cases: [(&str, Make, [f64; 3]); 2] = [
        (
            "cylinder",
            |t| make_cylinder(t, 5.0, 10.0).unwrap(),
            [
                PI * 16.0 * 8.0,
                PI * 36.0 * 12.0,
                PI * 25.0 * 10.0 - PI * 16.0 * 9.0,
            ],
        ),
        (
            "frustum",
            |t| make_cone(t, 5.0, 2.0, 10.0).unwrap(),
            [
                frustum(8.0, 4.7 - k, 2.3 - k),
                frustum(12.0, 5.3 + k, 1.7 + k),
                frustum(10.0, 5.0, 2.0) - frustum(9.0, 4.7 - k, 2.0 - k),
            ],
        ),
    ];
    for (name, make, [inward, outward, hollow]) in cases {
        for by in [1e-3, 0.5, -2.0, 3.6] {
            for (pose, place) in poses() {
                let mut topo = Topology::new();
                let solid = make(&mut topo);
                let side = wall(&topo, solid, |_| true);
                turn_rim(&mut topo, side, by, |rim| rim.center().z() > 5.0);
                transform_solid(&mut topo, solid, &place).unwrap();
                let label = format!("{name}, turned by {by}, {pose}");
                for (distance, truth) in [(-1.0, inward), (1.0, outward)] {
                    let offset = offset_solid_v2(&mut topo, solid, distance).unwrap();
                    assert_exact(&topo, offset, truth, &format!("{label}, by {distance}"));
                }
                let up = place.mul_point(Point3::new(0.0, 0.0, 1.0))
                    - place.mul_point(Point3::new(0.0, 0.0, 0.0));
                let open = top_face(&topo, solid, up);
                let shelled = shell(&mut topo, solid, 1.0, &[open]).unwrap();
                assert_exact(&topo, shelled, hollow, &format!("{label}, shelled"));
            }
        }
    }
}

/// A post rounded by 1 at both rims, the seam of its wall wound once round
/// it. The rounds' seams hold both ends of that seam, so its offset winds
/// round the wall too.
#[test]
fn a_seam_wound_round_a_wall_between_two_rounds_offsets_exactly() {
    let mut topo = Topology::new();
    let post = make_cylinder(&mut topo, 5.0, 10.0).unwrap();
    let rims: Vec<EdgeId> = solid_edges(&topo, post)
        .unwrap()
        .into_iter()
        .filter(|&e| topo.edge(e).unwrap().start() == topo.edge(e).unwrap().end())
        .collect();
    let post = fillet_v2(&mut topo, post, &rims, 1.0).unwrap().solid;
    let side = wall(&topo, post, |s| matches!(s, FaceSurface::Cylinder(_)));
    turn_rim(&mut topo, side, 2.0 * PI, |rim| rim.center().z() > 5.0);
    for d in [0.5_f64, -0.3] {
        let truth = PI * (5.0 + d).powi(2) * (10.0 + 2.0 * d) - 2.0 * rounding(4.0, 1.0 + d, 1.0);
        let offset = offset_solid_v2(&mut topo, post, d).unwrap();
        let report = validate_solid(&topo, offset).unwrap();
        assert!(report.is_valid(), "by {d}: {:?}", report.issues);
        let volume = solid_volume(&topo, offset, 0.01).unwrap();
        assert!((volume - truth).abs() < 1e-9 * truth, "by {d}: {volume}");
        let side = wall(&topo, offset, |s| matches!(s, FaceSurface::Cylinder(_)));
        let wire = topo.wire(topo.face(side).unwrap().outer_wire()).unwrap();
        assert!(wire.edges().iter().any(|oriented| {
            let seam = topo.edge(oriented.edge()).unwrap().curve();
            matches!(seam, EdgeCurve::NurbsCurve(_))
        }));
    }
}

/// A block with a smaller box, or two, or a ball cut from inside it, an L
/// with a cube inside its corner, and a hollow ball, each offset outward:
/// the outer wall grows and each cavity shrinks by the same distance.
#[test]
fn cavities_shrink_as_their_solid_grows() {
    let hollow = |t: &mut Topology, outer: SolidId, side: f64, corners: &[(f64, f64, f64)]| {
        corners.iter().fold(outer, |solid, &(x, y, z)| {
            let void = make_box(t, side, side, side).unwrap();
            transform_solid(t, void, &Mat4::translation(x, y, z)).unwrap();
            boolean(t, BooleanOp::Cut, solid, void).unwrap()
        })
    };
    let ball = |r: f64| 4.0 / 3.0 * PI * r.powi(3);
    let block: Build = &|t| {
        let b = make_box(t, 10.0, 10.0, 10.0).unwrap();
        hollow(t, b, 2.0, &[(4.0, 4.0, 4.0)])
    };
    let two: Build = &|t| {
        let b = make_box(t, 10.0, 10.0, 10.0).unwrap();
        hollow(t, b, 2.0, &[(1.0, 4.0, 4.0), (4.0, 4.0, 4.0)])
    };
    let round: Build = &|t| {
        let b = make_box(t, 10.0, 10.0, 10.0).unwrap();
        let s = make_sphere(t, 2.0, 32).unwrap();
        transform_solid(t, s, &Mat4::translation(5.0, 5.0, 5.0)).unwrap();
        boolean(t, BooleanOp::Cut, b, s).unwrap()
    };
    let ell: Build = &|t| {
        let a = make_box(t, 10.0, 4.0, 4.0).unwrap();
        let b = make_box(t, 4.0, 10.0, 4.0).unwrap();
        let ell = boolean(t, BooleanOp::Fuse, a, b).unwrap();
        hollow(t, ell, 1.0, &[(1.5, 1.5, 1.5)])
    };
    let shell: Build = &|t| {
        let a = make_sphere(t, 5.0, 32).unwrap();
        let b = make_sphere(t, 2.0, 32).unwrap();
        boolean(t, BooleanOp::Cut, a, b).unwrap()
    };
    let cases: [(&str, Build, f64, usize, f64, Probes); 5] = [
        (
            "block",
            block,
            0.5,
            1,
            1331.0 - 1.0,
            (&[(-0.3, 5.0, 5.0), (4.3, 5.0, 5.0)], &[(5.0, 5.0, 5.0)]),
        ),
        (
            "two cavities",
            two,
            0.25,
            2,
            10.5_f64.powi(3) - 2.0 * 1.5_f64.powi(3),
            (
                &[(3.5, 5.0, 5.0), (4.1, 5.0, 5.0)],
                &[(2.0, 5.0, 5.0), (5.0, 5.0, 5.0)],
            ),
        ),
        (
            "round cavity",
            round,
            0.5,
            1,
            1331.0 - ball(1.5),
            (&[(5.2, 5.0, 6.7)], &[(5.2, 5.0, 6.3)]),
        ),
        (
            "ell",
            ell,
            0.25,
            1,
            2.0 * 10.5 * 4.5 * 4.5 - 4.5_f64.powi(3) - 0.125,
            (&[(4.1, 4.1, 2.0), (1.6, 2.0, 2.0)], &[(2.0, 2.0, 2.0)]),
        ),
        (
            "hollow ball",
            shell,
            0.5,
            1,
            ball(5.5) - ball(1.5),
            (&[(1.7, 0.1, 0.2)], &[(0.1, 0.2, 0.3)]),
        ),
    ];
    for (name, make, distance, cavities, truth, probes) in cases {
        for (pose, place) in poses() {
            let mut topo = Topology::new();
            let solid = make(&mut topo);
            assert_eq!(topo.solid(solid).unwrap().inner_shells().len(), cavities);
            transform_solid(&mut topo, solid, &place).unwrap();
            let label = format!("{name} {pose}");
            let offset = offset_solid_v2(&mut topo, solid, distance).expect(&label);
            assert_exact(&topo, offset, truth, &label);
            assert_eq!(
                topo.solid(offset).unwrap().inner_shells().len(),
                cavities,
                "{label}"
            );
            assert_material(&topo, offset, &place, probes, &label);
        }
    }
}

/// Offsets that move a cavity's wall into the outer one, close a cavity up,
/// or move a crossing of two cylinders: each is a valid solid or an error.
#[test]
fn an_offset_that_cannot_be_built_is_an_error() {
    let hollow: Make = |t| {
        let a = make_box(t, 10.0, 10.0, 10.0).unwrap();
        let b = make_box(t, 2.0, 2.0, 2.0).unwrap();
        transform_solid(t, b, &Mat4::translation(4.0, 4.0, 4.0)).unwrap();
        boolean(t, BooleanOp::Cut, a, b).unwrap()
    };
    let shell: Make = |t| {
        let a = make_sphere(t, 5.0, 32).unwrap();
        let b = make_sphere(t, 2.0, 32).unwrap();
        boolean(t, BooleanOp::Cut, a, b).unwrap()
    };
    let cross: Make = |t| {
        let a = make_cylinder(t, 3.0, 20.0).unwrap();
        let b = make_cylinder(t, 2.0, 10.0).unwrap();
        let place = Mat4::translation(0.0, 0.0, 10.0) * Mat4::rotation_y(PI / 2.0);
        transform_solid(t, b, &place).unwrap();
        boolean(t, BooleanOp::Fuse, a, b).unwrap()
    };
    let cases: [(&str, Make, &[f64]); 3] = [
        ("hollow block", hollow, &[-0.5, -3.0, 1.0, 1.5]),
        ("hollow ball", shell, &[-0.5, -1.6, 2.0, 2.5]),
        ("crossed cylinders", cross, &[-0.5, 0.5]),
    ];
    let mut wrong = Vec::new();
    for (name, make, distances) in cases {
        for &distance in distances {
            let mut topo = Topology::new();
            let solid = make(&mut topo);
            if let Ok(offset) = offset_solid_v2(&mut topo, solid, distance) {
                let report = validate_solid(&topo, offset).unwrap();
                if !report.is_valid() {
                    wrong.push(format!("{name} {distance}: {:?}", report.issues));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
