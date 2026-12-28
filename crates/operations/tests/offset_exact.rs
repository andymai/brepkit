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
use brepkit_operations::OperationsError;
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::offset_v2::{offset_solid_v2, shell_v2};
use brepkit_operations::primitives::{
    make_box, make_cone, make_convex_hull, make_cylinder, make_sphere, make_torus,
};
use brepkit_operations::shell_op::shell;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::{make_face_from_wire, make_polygon_wire};
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::face::{Face, FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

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
    let mesh = tessellate_solid(topo, solid, 0.01).unwrap();
    assert!(is_watertight(&mesh), "{label}: open or non-manifold mesh");
    assert_exact_unmeshed(topo, solid, truth, label);
}

/// The checks of [`assert_exact`] that read the solid without its mesh.
fn assert_exact_unmeshed(topo: &Topology, solid: SolidId, truth: f64, label: &str) {
    let report = validate_solid(topo, solid).unwrap();
    assert!(report.is_valid(), "{label}: {:?}", report.issues);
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

/// A block of 10 with cavities, offset outward by at least half the width of
/// one: that one closes up, the others shrink, and just short of half the
/// width each is still there.
#[test]
fn a_cavity_that_closes_up_is_filled() {
    type Voids = fn(&mut Topology) -> Vec<SolidId>;
    fn at(t: &mut Topology, solid: SolidId, x: f64, y: f64, z: f64) -> SolidId {
        transform_solid(t, solid, &Mat4::translation(x, y, z)).unwrap();
        solid
    }
    fn cube(t: &mut Topology, side: f64, x: f64) -> SolidId {
        let cube = make_box(t, side, side, side).unwrap();
        at(t, cube, x, 3.0, 3.0)
    }
    fn ball(t: &mut Topology) -> SolidId {
        let ball = make_sphere(t, 2.0, 32).unwrap();
        at(t, ball, 5.0, 5.0, 5.0)
    }
    fn rod(t: &mut Topology, r: f64, h: f64) -> SolidId {
        let rod = make_cylinder(t, r, h).unwrap();
        at(t, rod, 5.0, 5.0, 2.0)
    }
    fn taper(t: &mut Topology) -> SolidId {
        let taper = make_cone(t, 1.5, 0.5, 6.0).unwrap();
        at(t, taper, 5.0, 5.0, 2.0)
    }
    fn ring(t: &mut Topology) -> SolidId {
        let ring = make_torus(t, 2.5, 0.8, 32).unwrap();
        at(t, ring, 5.0, 5.0, 5.0)
    }
    let cases: [(&str, Voids, f64, &[f64]); 11] = [
        ("cube", |t| vec![cube(t, 2.0, 4.0)], 1.0, &[]),
        ("cube", |t| vec![cube(t, 2.0, 4.0)], 1.5, &[]),
        ("cube", |t| vec![cube(t, 2.0, 4.0)], 0.99, &[0.02]),
        ("ball", |t| vec![ball(t)], 2.0, &[]),
        ("ball", |t| vec![ball(t)], 2.5, &[]),
        ("rod", |t| vec![rod(t, 1.0, 6.0)], 1.0, &[]),
        ("disc", |t| vec![rod(t, 3.0, 1.0)], 0.5, &[]),
        ("frustum", |t| vec![taper(t)], 1.5, &[]),
        ("ring", |t| vec![ring(t)], 0.8, &[]),
        (
            "two cubes",
            |t| vec![cube(t, 1.0, 1.0), cube(t, 3.0, 5.0)],
            0.75,
            &[1.5],
        ),
        (
            "two cubes",
            |t| vec![cube(t, 1.0, 1.0), cube(t, 3.0, 5.0)],
            0.25,
            &[0.5, 2.5],
        ),
    ];
    for (name, voids, distance, sides) in cases {
        for (pose, place) in poses() {
            let label = format!("{name} {pose}, by {distance}");
            let mut topo = Topology::new();
            let mut solid = make_box(&mut topo, 10.0, 10.0, 10.0).unwrap();
            let voids = voids(&mut topo);
            for &void in &voids {
                solid = boolean(&mut topo, BooleanOp::Cut, solid, void).unwrap();
            }
            let cavities = |t: &Topology, s| t.solid(s).unwrap().inner_shells().len();
            assert_eq!(cavities(&topo, solid), voids.len(), "{label}");
            transform_solid(&mut topo, solid, &place).unwrap();
            let solids = topo.num_solids();
            let offset = offset_solid_v2(&mut topo, solid, distance).expect(&label);
            assert_eq!(topo.num_solids(), solids + 1, "{label}: solids");
            assert_eq!(cavities(&topo, solid), voids.len(), "{label}: the input");
            let left: f64 = sides.iter().map(|side: &f64| side.powi(3)).sum();
            let truth = 2.0_f64.mul_add(distance, 10.0).powi(3) - left;
            assert_exact(&topo, offset, truth, &label);
            assert_eq!(cavities(&topo, offset), sides.len(), "{label}");
        }
    }
}

/// A prism of `height` on a base of `corners`.
fn prism(t: &mut Topology, corners: &[(f64, f64)], height: f64) -> SolidId {
    let points: Vec<Point3> = corners
        .iter()
        .map(|&(x, y)| Point3::new(x, y, 0.0))
        .collect();
    let wire = make_polygon_wire(t, &points, 1e-7).unwrap();
    let base = make_face_from_wire(t, wire).unwrap();
    extrude(t, base, Vec3::new(0.0, 0.0, 1.0), height).unwrap()
}

/// A block of 12 with `void` cut from inside it, `at` its place there.
fn block_around(t: &mut Topology, void: SolidId, (x, y, z): (f64, f64, f64)) -> SolidId {
    transform_solid(t, void, &Mat4::translation(x, y, z)).unwrap();
    let block = make_box(t, 12.0, 12.0, 12.0).unwrap();
    let solid = boolean(t, BooleanOp::Cut, block, void).unwrap();
    assert_eq!(cavity_count(t, solid), 1);
    solid
}

fn cavity_count(t: &Topology, solid: SolidId) -> usize {
    t.solid(solid).unwrap().inner_shells().len()
}

/// A pointed cone of radius 4 and height 9 offset inward. Its walls stay clear
/// of each other, so it is no error.
#[test]
fn a_pointed_cone_offsets_inward() {
    let slope = 4.0_f64 / 9.0;
    for distance in [0.1, 0.4, 1.0] {
        let mut topo = Topology::new();
        let solid = make_cone(&mut topo, 4.0, 0.0, 9.0).unwrap();
        let offset = offset_solid_v2(&mut topo, solid, -distance).unwrap();
        let radius = slope.mul_add(-distance, 4.0) - distance * slope.hypot(1.0);
        let truth = PI / 3.0 * radius.powi(3) / slope;
        let volume = solid_volume(&topo, offset, 0.01).unwrap();
        assert!(
            (volume - truth).abs() < 1e-9 * truth,
            "by {distance}: volume {volume}, truth {truth}"
        );
    }
}

/// Cavities cut from a ball, a ring, a rod and a cone by one plane, whose
/// deepest point is `depth` from their walls. Just past it they close up, just
/// before it they do not.
#[test]
fn a_cavity_cut_by_a_plane_closes_up_at_its_depth() {
    // A ball of radius 2 up to a height, and the ring's tube of radius 0.8.
    let (ball, ring): (Make, Make) = (
        |t| make_sphere(t, 2.0, 32).unwrap(),
        |t| make_torus(t, 2.5, 0.8, 32).unwrap(),
    );
    let (rod, cone): (Make, Make) = (
        |t| make_cylinder(t, 1.5, 6.0).unwrap(),
        |t| make_cone(t, 2.0, 0.0, 5.0).unwrap(),
    );
    // In the plane through the axis and across the cut, a ball touches the
    // base, the cut at `2.5 + x tan 0.5`, and the wall on the cut's high side.
    let (rise, slant) = (0.5_f64.tan(), 1.0 / 0.5_f64.cos());
    let in_rod = 1.5_f64.mul_add(rise, 2.5) / (1.0 + rise + slant);
    let side = 1.16_f64.sqrt();
    let in_cone = 2.0_f64.mul_add(rise, 2.5) / (1.0 + slant + rise * (0.4 + side));
    let cases = [
        ("half ball", ball, 0.0, 0.0, 1.0),
        ("ball", ball, 1.0, 0.0, 1.5),
        ("cap", ball, -1.0, 0.0, 0.5),
        ("half ring", ring, 0.0, 0.0, 0.4),
        ("ring", ring, 0.4, 0.0, 0.6),
        ("rod", rod, 2.5, 0.5, in_rod),
        ("cone", cone, 2.5, 0.5, in_cone),
    ];
    for (name, make, height, tilt, depth) in cases {
        for (pose, place) in poses() {
            let mut topo = Topology::new();
            let void = make(&mut topo);
            let above = make_box(&mut topo, 20.0, 20.0, 20.0).unwrap();
            let on = Mat4::translation(0.0, 0.0, height)
                * Mat4::rotation_x(tilt)
                * Mat4::translation(-10.0, -10.0, 0.0);
            transform_solid(&mut topo, above, &on).unwrap();
            let void = boolean(&mut topo, BooleanOp::Cut, void, above).unwrap();
            let solid = block_around(&mut topo, void, (6.0, 6.0, 6.0));
            transform_solid(&mut topo, solid, &place).unwrap();
            for past in [1.001, 1.2] {
                let label = format!("{name} {pose}, by {past} of its depth");
                let offset = offset_solid_v2(&mut topo, solid, past * depth).expect(&label);
                let truth = 2.0_f64.mul_add(past * depth, 12.0).powi(3);
                assert_exact(&topo, offset, truth, &label);
                assert_eq!(cavity_count(&topo, offset), 0, "{label}");
            }
            if let Ok(offset) = offset_solid_v2(&mut topo, solid, 0.999 * depth) {
                assert_eq!(cavity_count(&topo, offset), 1, "{name} {pose}");
            }
        }
    }
}

/// Cavities wider than twice the offset across each of their walls, yet with
/// no point farther than the offset from them all: a pointed cone, a frustum, a
/// tetrahedron, a prism and a rod with a flat along it. Each closes up. By
/// less, the middle three shrink and stay.
#[test]
fn a_convex_cavity_that_closes_up_is_filled() {
    let cone: Build = &|t| {
        let void = make_cone(t, 2.0, 0.0, 5.0).unwrap();
        block_around(t, void, (6.0, 6.0, 3.0))
    };
    let frustum: Build = &|t| {
        let void = make_cone(t, 2.0, 0.5, 5.0).unwrap();
        block_around(t, void, (6.0, 6.0, 3.0))
    };
    let tetrahedron: Build = &|t| {
        let corners = [
            (0.0, 0.0, 0.0),
            (3.0, 0.0, 0.0),
            (0.0, 3.0, 0.0),
            (0.0, 0.0, 3.0),
        ]
        .map(|(x, y, z)| Point3::new(x, y, z));
        let void = make_convex_hull(t, &corners).unwrap();
        block_around(t, void, (4.0, 4.0, 4.0))
    };
    let wedge: Build = &|t| {
        let void = prism(t, &[(0.0, 0.0), (2.0, 0.0), (1.0, 3.0_f64.sqrt())], 6.0);
        block_around(t, void, (5.0, 5.0, 3.0))
    };
    let flatted: Build = &|t| {
        let rod = make_cylinder(t, 2.0, 4.0).unwrap();
        let side = make_box(t, 5.0, 5.0, 5.0).unwrap();
        transform_solid(t, side, &Mat4::translation(0.5, -2.5, -0.5)).unwrap();
        let void = boolean(t, BooleanOp::Cut, rod, side).unwrap();
        block_around(t, void, (6.0, 6.0, 4.0))
    };
    let cases: [(&str, Build, f64); 5] = [
        ("cone", cone, 1.4),
        ("frustum", frustum, 1.5),
        ("tetrahedron", tetrahedron, 0.7),
        ("prism", wedge, 0.6),
        ("flatted rod", flatted, 1.3),
    ];
    for (name, make, distance) in cases {
        for (pose, place) in poses() {
            let label = format!("{name} {pose}, by {distance}");
            let mut topo = Topology::new();
            let solid = make(&mut topo);
            transform_solid(&mut topo, solid, &place).unwrap();
            let offset = offset_solid_v2(&mut topo, solid, distance).expect(&label);
            let truth = 2.0_f64.mul_add(distance, 12.0).powi(3);
            assert_exact(&topo, offset, truth, &label);
            assert_eq!(cavity_count(&topo, offset), 0, "{label}");
        }
    }
    let left = |distance: f64, ball: f64| 1.0 - distance / ball;
    let radius = |z: f64| 0.4_f64.mul_add(-1.09_f64.sqrt(), 0.3_f64.mul_add(-z, 2.0));
    let (low, high) = (radius(0.4), radius(4.6));
    let tetrahedron_ball = 3.0 / (3.0 + 3.0_f64.sqrt());
    let wedge_ball = 1.0 / 3.0_f64.sqrt();
    let stay: [(&str, Build, f64, f64); 3] = [
        (
            "frustum",
            frustum,
            0.4,
            PI * 1.4 * high.mul_add(high, low.mul_add(low, low * high)),
        ),
        (
            "tetrahedron",
            tetrahedron,
            0.5,
            4.5 * left(0.5, tetrahedron_ball).powi(3),
        ),
        (
            "prism",
            wedge,
            0.5,
            3.0_f64.sqrt() * left(0.5, wedge_ball).powi(2) * 5.0,
        ),
    ];
    for (name, make, distance, cavity) in stay {
        let label = format!("{name} by {distance}");
        let mut topo = Topology::new();
        let solid = make(&mut topo);
        let offset = offset_solid_v2(&mut topo, solid, distance).expect(&label);
        let truth = 2.0_f64.mul_add(distance, 12.0).powi(3) - cavity;
        assert_exact(&topo, offset, truth, &label);
        assert_eq!(cavity_count(&topo, offset), 1, "{label}");
    }
}

/// Two round bosses that stand face to face in a room, 1 apart, and a core of
/// radius 1 through a ring with a bore of 2 in a round room. Offset by 0.6 the
/// bosses run into each other and the core fills the bore, and no edge turns
/// round. Offset by 0.4 they stay apart.
#[test]
fn walls_of_a_cavity_that_pass_each_other_are_an_error() {
    let bosses: Build = &|t| {
        let mut void = make_box(t, 10.0, 10.0, 8.0).unwrap();
        for z in [0.0, 4.5] {
            let boss = make_cylinder(t, 1.0, 3.5).unwrap();
            transform_solid(t, boss, &Mat4::translation(5.0, 5.0, z)).unwrap();
            void = boolean(t, BooleanOp::Cut, void, boss).unwrap();
        }
        block_around(t, void, (1.0, 1.0, 2.0))
    };
    let core: Build = &|t| {
        let mut ring = make_cylinder(t, 6.0, 2.0).unwrap();
        let bore = make_cylinder(t, 2.0, 4.0).unwrap();
        transform_solid(t, bore, &Mat4::translation(0.0, 0.0, -1.0)).unwrap();
        ring = boolean(t, BooleanOp::Cut, ring, bore).unwrap();
        transform_solid(t, ring, &Mat4::translation(0.0, 0.0, 3.0)).unwrap();
        let core = make_cylinder(t, 1.0, 8.0).unwrap();
        let mut void = make_cylinder(t, 5.0, 8.0).unwrap();
        for lump in [ring, core] {
            void = boolean(t, BooleanOp::Cut, void, lump).unwrap();
        }
        block_around(t, void, (6.0, 6.0, 2.0))
    };
    let disc = |r: f64| PI * r * r;
    let cases: [(&str, Build, f64); 2] = [
        (
            "bosses",
            bosses,
            2.0_f64.mul_add(-disc(1.4) * 3.5, 9.2 * 9.2 * 7.2),
        ),
        (
            "core",
            core,
            (disc(4.6) - disc(1.4)).mul_add(4.4, (disc(1.6) - disc(1.4)) * 2.8),
        ),
    ];
    for (name, make, room) in cases {
        for (pose, place) in poses() {
            let label = format!("{name} {pose}");
            let mut topo = Topology::new();
            let solid = make(&mut topo);
            transform_solid(&mut topo, solid, &place).unwrap();
            let passed = offset_solid_v2(&mut topo, solid, 0.6);
            assert!(passed.is_err(), "{label}: {passed:?}");
            let apart = offset_solid_v2(&mut topo, solid, 0.4).expect(&label);
            assert_exact(&topo, apart, 12.8_f64.powi(3) - room, &label);
        }
    }
}

/// Bosses of radius 600 that stand face to face, 1 apart, and a core of radius
/// 500 through a bore that is 1 wider. Offset by 0.6 their walls pass each
/// other by 0.2, and by 0.506 just more than a fiftieth of that. Offset by 0.4
/// they stay 0.2 apart.
#[test]
fn wide_walls_that_pass_by_a_little_are_an_error() {
    fn at(t: &mut Topology, solid: SolidId, across: f64, z: f64) -> SolidId {
        transform_solid(t, solid, &Mat4::translation(across, across, z)).unwrap();
        solid
    }
    fn less(t: &mut Topology, solid: SolidId, tools: &[SolidId]) -> SolidId {
        tools.iter().fold(solid, |solid, &tool| {
            boolean(t, BooleanOp::Cut, solid, tool).unwrap()
        })
    }
    let bosses: Build = &|t| {
        let room = make_box(t, 1400.0, 1400.0, 8.0).unwrap();
        let bosses = [0.0, 4.5].map(|z| {
            let boss = make_cylinder(t, 600.0, 3.5).unwrap();
            at(t, boss, 700.0, z)
        });
        let void = less(t, room, &bosses);
        at(t, void, 50.0, 2.0)
    };
    let core: Build = &|t| {
        let room = make_cylinder(t, 700.0, 8.0).unwrap();
        let ring = make_cylinder(t, 720.0, 2.0).unwrap();
        let ring = at(t, ring, 0.0, 3.0);
        let bore = make_cylinder(t, 501.0, 8.0).unwrap();
        let ring = less(t, ring, &[bore]);
        let core = make_cylinder(t, 500.0, 8.0).unwrap();
        let void = less(t, room, &[ring, core]);
        at(t, void, 750.0, 2.0)
    };
    let disc = |r: f64| PI * r * r;
    let cases: [(&str, Build, f64); 2] = [
        (
            "bosses",
            bosses,
            2.0_f64.mul_add(-disc(600.4) * 3.5, 1399.2 * 1399.2 * 7.2),
        ),
        (
            "core",
            core,
            (disc(699.6) - disc(500.4)).mul_add(4.4, (disc(500.6) - disc(500.4)) * 2.8),
        ),
    ];
    for (name, void, room) in cases {
        let mut topo = Topology::new();
        let void = void(&mut topo);
        let block = make_box(&mut topo, 1500.0, 1500.0, 12.0).unwrap();
        let solid = boolean(&mut topo, BooleanOp::Cut, block, void).unwrap();
        assert_eq!(cavity_count(&topo, solid), 1, "{name}");
        for distance in [0.6, 0.506] {
            let passed = offset_solid_v2(&mut topo, solid, distance);
            assert!(passed.is_err(), "{name} by {distance}: {passed:?}");
        }
        let apart = offset_solid_v2(&mut topo, solid, 0.4).expect(name);
        assert_exact(&topo, apart, 1500.8 * 1500.8 * 12.8 - room, name);
    }
}

/// A square plate with two holes, tilted against each other, whose axes pass
/// each other `half` either side of its middle.
fn plate_with_tilted_holes(
    topo: &mut Topology,
    [side, height]: [f64; 2],
    radius: f64,
    tilt: f64,
    half: f64,
) -> SolidId {
    let mut plate = make_box(topo, side, side, height).unwrap();
    for way in [-1.0, 1.0] {
        let rod = make_cylinder(topo, radius, 6.0 * height).unwrap();
        let across = Mat4::translation(half.mul_add(way, 0.5 * side), 0.5 * side, 0.0)
            * Mat4::translation(0.0, 0.0, 0.5 * height)
            * Mat4::rotation_x(tilt * way)
            * Mat4::translation(0.0, 0.0, -3.0 * height);
        transform_solid(topo, rod, &across).unwrap();
        plate = boolean(topo, BooleanOp::Cut, plate, rod).unwrap();
    }
    plate
}

/// Two holes of radius 1 through a plate, tilted one way and the other, that
/// come closest in the middle of the plate. Grown there they cross, far from
/// every rim: by 1.6 in a plate of 10, and by 0.2 in one of 300, a small part
/// of their length. Grown less they stay apart.
#[test]
fn holes_that_grow_into_each_other_are_an_error() {
    let cases = [
        ([30.0, 10.0], 1.0, 0.6_f64, 1.2_f64, [1.0, 0.15]),
        ([60.0, 300.0], 1.0, 0.1, 1.5, [0.6, 0.4]),
        ([100.0, 100.0], 5.0, 0.3, 5.25, [0.3, 0.2]),
    ];
    for ([side, height], radius, tilt, half, [crossed, apart]) in cases {
        for (pose, place) in poses() {
            let label = format!("{pose}, {height} thick");
            let mut topo = Topology::new();
            let plate = plate_with_tilted_holes(&mut topo, [side, height], radius, tilt, half);
            transform_solid(&mut topo, plate, &place).unwrap();
            let passed = offset_solid_v2(&mut topo, plate, -crossed);
            assert!(passed.is_err(), "{label}: {passed:?}");
            let offset = offset_solid_v2(&mut topo, plate, -apart).expect(&label);
            let hole = PI * (radius + apart).powi(2) / tilt.cos();
            let [side, height] = [side, height].map(|l| 2.0_f64.mul_add(-apart, l));
            let truth = height * 2.0_f64.mul_add(-hole, side * side);
            assert_exact(&topo, offset, truth, &label);
        }
    }
}

/// Frustums offset inward until the wall closes to a tip before it is as high
/// as the top, so the offset wall and the offset top do not meet.
#[test]
fn a_frustum_offset_past_its_tip_is_an_error() {
    let cases = [([4.0, 2.0, 9.0], [2.5, 3.0]), ([3.0, 0.3, 8.0], [2.0, 3.5])];
    for ([bottom, top, height], distances) in cases {
        for (pose, place) in poses() {
            let mut topo = Topology::new();
            let solid = make_cone(&mut topo, bottom, top, height).unwrap();
            transform_solid(&mut topo, solid, &place).unwrap();
            for distance in distances {
                let offset = offset_solid_v2(&mut topo, solid, -distance);
                assert!(offset.is_err(), "{pose}, by {distance}: {offset:?}");
            }
        }
    }
}

/// A solid to hollow out: its name, its build, the normal of the face that is
/// left open, its volume from the thickness and the count of walls across that
/// face, and for each of closed and open a thickness that fits and two that do
/// not.
type Hollowed<'a> = (
    &'a str,
    Build<'a>,
    Vec3,
    &'a dyn Fn(f64, f64) -> f64,
    [[f64; 3]; 2],
);

/// The two shells of `solid` with walls of `thickness`, by both operations.
fn shells(
    topo: &mut Topology,
    solid: SolidId,
    thickness: f64,
    open: &[FaceId],
) -> [Result<SolidId, OperationsError>; 2] {
    [
        shell_v2(topo, solid, -thickness, open),
        shell(topo, solid, thickness, open),
    ]
}

/// A solid with a thin web, hollowed out closed and through an opening. Up to
/// the thickness at which the inner walls meet, both shells measure their closed
/// form. Past it both are an error.
#[test]
fn walls_of_a_shell_that_pass_each_other_are_an_error() {
    // Two tilted holes 0.4 apart, open at a side.
    let holes = |t: &mut Topology| plate_with_tilted_holes(t, [30.0, 10.0], 1.0, 0.6, 1.2);
    let holed = |d: f64, ends: f64| {
        let hole = |grown: f64| 2.0 * PI * (1.0 + grown).powi(2) / 0.6_f64.cos();
        let inner = (30.0 - ends * d) * (30.0 - 2.0 * d) - hole(d);
        10.0 * (900.0 - hole(0.0)) - (10.0 - 2.0 * d) * inner
    };
    // A blind hole from below that leaves 1 under the open top.
    let blind = |t: &mut Topology| {
        let block = make_box(t, 20.0, 20.0, 10.0).unwrap();
        let rod = make_cylinder(t, 3.0, 14.0).unwrap();
        transform_solid(t, rod, &Mat4::translation(10.0, 10.0, -5.0)).unwrap();
        boolean(t, BooleanOp::Cut, block, rod).unwrap()
    };
    let bored = |d: f64, ends: f64| {
        let inner = (20.0 - 2.0 * d).powi(2) * (10.0 - ends * d) - 9.0 * PI * (3.0 + d).powi(2);
        4000.0 - 81.0 * PI - inner
    };
    let cube = |t: &mut Topology| make_box(t, 10.0, 8.0, 6.0).unwrap();
    let boxed = |d: f64, ends: f64| 480.0 - (10.0 - 2.0 * d) * (8.0 - 2.0 * d) * (6.0 - ends * d);
    let (side, up) = (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0));
    let cases: [Hollowed; 3] = [
        ("holes", &holes, side, &holed, [[0.15, 0.25, 1.0]; 2]),
        (
            "blind hole",
            &blind,
            up,
            &bored,
            [[0.4, 0.6, 0.9], [0.9, 1.1, 1.5]],
        ),
        ("box", &cube, up, &boxed, [[2.9, 3.1, 3.5], [3.5, 4.1, 4.5]]),
    ];
    for (name, make, out, volume, thicknesses) in cases {
        for (pose, place) in poses() {
            let mut topo = Topology::new();
            let solid = make(&mut topo);
            transform_solid(&mut topo, solid, &place).unwrap();
            let origin = Point3::new(0.0, 0.0, 0.0);
            let turned_out = place.mul_point(origin + out) - place.mul_point(origin);
            let opening = [top_face(&topo, solid, turned_out)];
            for (open, [fits, close, far], ends) in [
                (&opening[..0], thicknesses[0], 2.0),
                (&opening[..], thicknesses[1], 1.0),
            ] {
                let label = format!("{name} {pose}, {} open", open.len());
                for hollow in shells(&mut topo, solid, fits, open) {
                    let hollow = hollow.expect(&label);
                    assert_exact(&topo, hollow, volume(fits, ends), &label);
                }
                for thickness in [close, far] {
                    for hollow in shells(&mut topo, solid, thickness, open) {
                        assert!(hollow.is_err(), "{label}, {thickness}: {hollow:?}");
                    }
                }
            }
        }
    }
}

/// Two jaws of 24 by 6 with a spine of 6 between them, and a ridge of 8 on the
/// lower one that ends `gap` below the upper one, 14 long.
fn jaws(t: &mut Topology, gap: f64) -> SolidId {
    let top = 11.0 - gap;
    let lower = [(0.0, 0.0), (24.0, 0.0), (24.0, 6.0), (20.0, 6.0)];
    let ridge = [(20.0, top), (12.0, top), (12.0, 6.0), (6.0, 6.0)];
    let upper = [(6.0, 11.0), (24.0, 11.0), (24.0, 17.0), (0.0, 17.0)];
    prism(t, &[lower, ridge, upper].concat(), 14.0)
}

/// At rest and turned, `solid` with an opening in the plane that holds `at`.
fn opened(
    solid: &dyn Fn(&mut Topology) -> SolidId,
    at: Point3,
) -> [(Topology, SolidId, FaceId); 2] {
    let turn = Mat4::translation(3.0, -7.0, 2.0) * Mat4::rotation_x(0.7) * Mat4::rotation_z(0.4);
    [Mat4::identity(), turn].map(|place| {
        let mut topo = Topology::new();
        let solid = solid(&mut topo);
        transform_solid(&mut topo, solid, &place).unwrap();
        let at = place.mul_point(at) - Point3::new(0.0, 0.0, 0.0);
        let holds = |f: &FaceId| match topo.face(*f).unwrap().surface() {
            FaceSurface::Plane { normal, d } => (normal.dot(at) - d).abs() < 1e-7,
            _ => false,
        };
        let mut faces = solid_faces(&topo, solid).unwrap().into_iter();
        let open = faces.find(holds).unwrap();
        (topo, solid, open)
    })
}

/// A solid, a point in the plane of its opening, the thickness of its walls, and
/// the volume of its shell.
type Facing<'a> = (&'a dyn Fn(&mut Topology) -> SolidId, Point3, f64, f64);

/// An opening that faces another wall of the solid, nearer than the walls are
/// thick: across the gap between two boxes, and over a ridge between two jaws.
/// The gap is no part of the solid, so both shells measure their closed form,
/// and so does one with its walls outside, whose ridge ends short of the jaw.
#[test]
fn an_opening_across_a_gap_from_another_wall_shells_exactly() {
    let boxes = |t: &mut Topology, gap: f64| {
        let pair = [0.0, 10.0 + gap].map(|x| {
            let cube = make_box(t, 10.0, 10.0, 10.0).unwrap();
            transform_solid(t, cube, &Mat4::translation(x, 0.0, 0.0)).unwrap();
            cube
        });
        boolean(t, BooleanOp::Fuse, pair[0], pair[1]).unwrap()
    };
    let side = Point3::new(10.0, 5.0, 5.0);
    let top = |gap: f64| Point3::new(18.0, 11.0 - gap, 7.0);
    let cases: [Facing; 5] = [
        (&|t| boxes(t, 0.75), side, 1.0, 912.0),
        (&|t| boxes(t, 0.375), side, 0.5, 501.5),
        (&|t| jaws(t, 0.25), top(0.25), 1.0, 2122.0),
        (&|t| jaws(t, 0.45), top(0.45), 0.5, 1122.05),
        (&|t| jaws(t, 1.3), top(1.3), -1.0, 2605.6),
    ];
    for (make, at, thickness, volume) in cases {
        for (mut topo, solid, open) in opened(make, at) {
            let mut hollow = vec![shell_v2(&mut topo, solid, -thickness, &[open])];
            if thickness > 0.0 {
                hollow.push(shell(&mut topo, solid, thickness, &[open]));
            }
            for hollow in hollow {
                let hollow = hollow.unwrap();
                let mesh = tessellate_solid(&topo, hollow, 0.01).unwrap();
                assert!(is_watertight(&mesh), "{volume}");
                assert!(validate_solid(&topo, hollow).unwrap().is_valid());
                // `shell` welds the corners of a turned solid on a grid of 1e-7.
                let got = solid_volume(&topo, hollow, 0.01).unwrap();
                assert!((got - volume).abs() < 1e-8 * volume, "{volume}: {got}");
            }
        }
    }
}

/// The same ridge with a hole in it whose wall meets the ridge's own, up to the
/// opening. They meet inside the solid, so the shells are an error.
#[test]
fn walls_that_meet_under_an_opening_across_a_gap_are_an_error() {
    let bored = |t: &mut Topology| {
        let block = jaws(t, 0.25);
        let rod = make_cylinder(t, 1.0, 10.0).unwrap();
        let place = Mat4::translation(13.8, 9.5, 7.0) * Mat4::rotation_x(PI / 2.0);
        transform_solid(t, rod, &place).unwrap();
        boolean(t, BooleanOp::Cut, block, rod).unwrap()
    };
    for (mut topo, solid, open) in opened(&bored, Point3::new(18.0, 10.75, 7.0)) {
        for hollow in shells(&mut topo, solid, 1.0, &[open]) {
            let volume = hollow.map(|s| solid_volume(&topo, s, 0.01).unwrap());
            assert!(volume.is_err(), "{volume:?}");
        }
    }
}

/// A prism's base set out by a distance: its area, and its centroid along x.
type Base = fn(f64) -> (f64, f64);

/// A plane through `(0, 0, 10)` tilted by `tilt` cuts the top off `solid`.
fn cut_top(topo: &mut Topology, solid: SolidId, tilt: &Mat4) -> SolidId {
    let block = make_box(topo, 60.0, 60.0, 60.0).unwrap();
    let place = Mat4::translation(0.0, 0.0, 10.0) * *tilt * Mat4::translation(-30.0, -30.0, 0.0);
    transform_solid(topo, block, &place).unwrap();
    boolean(topo, BooleanOp::Cut, solid, block).unwrap()
}

/// A slab 20 tall over a rectangle 6 by 4 about the axis, with a half circle
/// on each of its short sides.
fn round_ended_slab(topo: &mut Topology) -> SolidId {
    let up = Vec3::new(0.0, 0.0, 1.0);
    let [a, b, c, d] = [(-3.0, -2.0), (3.0, -2.0), (3.0, 2.0), (-3.0, 2.0)]
        .map(|(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), 1e-7)));
    let end = |x: f64| EdgeCurve::Circle(Circle3D::new(Point3::new(x, 0.0, 0.0), up, 2.0).unwrap());
    let edges = [
        (a, b, EdgeCurve::Line),
        (b, c, end(3.0)),
        (c, d, EdgeCurve::Line),
        (d, a, end(-3.0)),
    ]
    .map(|(from, to, curve)| OrientedEdge::new(topo.add_edge(Edge::new(from, to, curve)), true));
    let wire = topo.add_wire(Wire::new(edges.to_vec(), true).unwrap());
    let plane = FaceSurface::Plane { normal: up, d: 0.0 };
    let base = topo.add_face(Face::new(wire, vec![], plane));
    extrude(topo, base, up, 20.0).unwrap()
}

/// A cylinder, a half cylinder, a slab with round ends and a cone, each cut
/// off by a plane oblique to its axis, offset in and out: the cut's rim stays
/// an ellipse, or arcs of one, on the moved wall.
///
/// A prism cut so holds its base's area by its height over the base's
/// centroid. A cone of slope `k` is `pi k² p³ / 3 (cos² t - k² sin² t)^1.5`
/// from its apex to a plane `p` off tilted by `t`.
#[test]
fn solids_cut_obliquely_offset_exactly() {
    let tilts = [
        ("about x", Mat4::rotation_x(0.4)),
        ("about y", Mat4::rotation_y(-0.3)),
        ("about both", Mat4::rotation_x(0.3) * Mat4::rotation_y(0.35)),
    ];
    let half: Make = |t| {
        let c = make_cylinder(t, 3.0, 20.0).unwrap();
        let b = make_box(t, 10.0, 10.0, 30.0).unwrap();
        transform_solid(t, b, &Mat4::translation(-10.0, -5.0, -5.0)).unwrap();
        boolean(t, BooleanOp::Cut, c, b).unwrap()
    };
    // A half disc of `r` whose flat side stands `d` behind its centre.
    let segment: Base = |d| {
        let r = 3.0 + d;
        let from_flat = (d / r).acos();
        let area = r * r * (PI - from_flat) + d * (r * r - d * d).sqrt();
        (area, 2.0 / 3.0 * (r * r - d * d).powf(1.5) / area)
    };
    let prisms: [(&str, Make, Base); 3] = [
        (
            "cylinder",
            |t| make_cylinder(t, 3.0, 20.0).unwrap(),
            |d| (PI * (3.0 + d).powi(2), 0.0),
        ),
        ("half cylinder", half, segment),
        ("slab", round_ended_slab, |d| {
            let r = 2.0 + d;
            (PI * r * r + 12.0 * r, 0.0)
        }),
    ];
    let check = |make: Make, tilt: &Mat4, distance: f64, truth: f64, name: &str| {
        for (pose, place) in poses() {
            let label = format!("{name} {pose} {distance}");
            let mut topo = Topology::new();
            let whole = make(&mut topo);
            let solid = cut_top(&mut topo, whole, tilt);
            transform_solid(&mut topo, solid, &place).unwrap();
            let offset = offset_solid_v2(&mut topo, solid, distance).expect(&label);
            assert_exact(&topo, offset, truth, &label);
        }
    };
    let origin = Point3::new(0.0, 0.0, 0.0);
    for (way, tilt) in &tilts {
        let n = tilt.mul_point(Point3::new(0.0, 0.0, 1.0)) - origin;
        for d in [-0.5, 0.5, 1.5] {
            for &(name, make, base) in &prisms {
                let (area, x) = base(d);
                let height = 10.0 + (d - n.x() * x) / n.z() + d;
                check(make, tilt, d, area * height, &format!("{name} cut {way}"));
            }
            let slope = 0.3_f64;
            let to_plane = |p: f64| {
                let across = n.z() * n.z() - slope * slope * (1.0 - n.z() * n.z());
                PI / 3.0 * slope * slope * p.powi(3) / across.powf(1.5)
            };
            let rise = d * (1.0 + slope * slope).sqrt() / slope;
            let apex = 6.0 / slope + rise;
            let truth =
                PI / 3.0 * slope * slope * (apex + d).powi(3) - to_plane((apex - 10.0) * n.z() - d);
            let cone: Make = |t| make_cone(t, 6.0, 0.6, 18.0).unwrap();
            check(cone, tilt, d, truth, &format!("cone cut {way}"));
        }
    }
}

/// A cylinder cut off by an oblique plane, shelled half a unit thick with its
/// base open, and with the cut open: the cavity keeps the cut's elliptic rim
/// on the walls' offsets.
#[test]
fn a_cylinder_cut_obliquely_shells_exactly() {
    for tilt in [0.4_f64, -0.3] {
        for (pose, place) in poses() {
            for cut_open in [false, true] {
                let mut topo = Topology::new();
                let rod = make_cylinder(&mut topo, 3.0, 20.0).unwrap();
                let solid = cut_top(&mut topo, rod, &Mat4::rotation_x(tilt));
                transform_solid(&mut topo, solid, &place).unwrap();
                let origin = place.mul_point(Point3::new(0.0, 0.0, 0.0));
                let sign = if cut_open { 1.0 } else { -1.0 };
                let up = place.mul_point(Point3::new(0.0, 0.0, sign)) - origin;
                let open = top_face(&topo, solid, up);
                let hollow = shell(&mut topo, solid, 0.5, &[open]).unwrap();
                let floor = if cut_open { 0.5 } else { 0.5 / tilt.cos() };
                let truth = PI * (90.0 - 6.25 * (10.0 - floor));
                let label = format!("cut at {tilt}, cut open {cut_open}, {pose}");
                assert_exact(&topo, hollow, truth, &label);
            }
        }
    }
}

/// Moves the lower end of a cylinder's straight seam `by` round its rim, a
/// circle or an ellipse, and runs the seam aslant between its ends.
fn turn_foot(topo: &mut Topology, wall: FaceId, by: f64) {
    let surface = topo.face(wall).unwrap().surface().clone();
    let wire = topo.wire(topo.face(wall).unwrap().outer_wire()).unwrap();
    let edges: Vec<EdgeId> = wire.edges().iter().map(OrientedEdge::edge).collect();
    let ends = |e: EdgeId| (topo.edge(e).unwrap().start(), topo.edge(e).unwrap().end());
    let point = |v| topo.vertex(v).unwrap().point();
    let seam = edges.iter().copied().find(|&e| ends(e).0 != ends(e).1);
    let (seam, (start, end)) = seam.map(|e| (e, ends(e))).unwrap();
    let foot_first = point(start).z() < point(end).z();
    let (foot, head) = if foot_first {
        (start, end)
    } else {
        (end, start)
    };
    let rim = edges.iter().copied().find(|&e| ends(e) == (foot, foot));
    let rim = rim.unwrap();
    let (center, normal) = match topo.edge(rim).unwrap().curve() {
        EdgeCurve::Circle(c) => (c.center(), c.normal()),
        EdgeCurve::Ellipse(e) => (e.center(), e.normal()),
        EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => unreachable!("a rim is a conic"),
    };
    let (u, top) = surface.project_point(point(head)).unwrap();
    let at = |u: f64, v: f64| surface.evaluate(u, v).unwrap();
    let along = at(u, 1.0) - at(u, 0.0);
    let low = normal.dot(center - at(u + by, 0.0)) / normal.dot(along);
    let points: Vec<Point3> = (0..=64)
        .map(|k| {
            let share = f64::from(if foot_first { 64 - k } else { k }) / 64.0;
            at(by.mul_add(share, u), (low - top).mul_add(share, top))
        })
        .collect();
    let vertex = topo.add_vertex(Vertex::new(at(u + by, low), 1e-7));
    let edge = topo.edge_mut(rim).unwrap();
    edge.set_start(vertex);
    edge.set_end(vertex);
    let edge = topo.edge_mut(seam).unwrap();
    edge.set_curve(EdgeCurve::NurbsCurve(interpolate(&points, 3).unwrap()));
    if foot_first {
        edge.set_start(vertex);
    } else {
        edge.set_end(vertex);
    }
}

/// A cylinder cut off by an oblique plane at one end and at both, its seam
/// aslant, offset in and out: each is as exact as with the seam straight. The
/// mesher leaves a wall open whose seam turns 2 radians between oblique rims,
/// before the offset as after it, so those are read without their mesh.
#[test]
fn a_wall_with_an_aslant_seam_cut_obliquely_offsets_exactly() {
    for by in [0.5_f64, -2.0, 3.6] {
        for both in [false, true] {
            for (pose, place) in poses() {
                let mut topo = Topology::new();
                let rod = make_cylinder(&mut topo, 3.0, 20.0).unwrap();
                let mut solid = cut_top(&mut topo, rod, &Mat4::rotation_x(0.4));
                if both {
                    let block = make_box(&mut topo, 60.0, 60.0, 60.0).unwrap();
                    let below = Mat4::translation(0.0, 0.0, 3.0)
                        * Mat4::rotation_y(0.3)
                        * Mat4::translation(-30.0, -30.0, -60.0);
                    transform_solid(&mut topo, block, &below).unwrap();
                    solid = boolean(&mut topo, BooleanOp::Cut, solid, block).unwrap();
                }
                let side = wall(&topo, solid, |s| matches!(s, FaceSurface::Cylinder(_)));
                turn_foot(&mut topo, side, by);
                transform_solid(&mut topo, solid, &place).unwrap();
                for d in [-0.5_f64, 0.5] {
                    let label = format!("turned by {by}, both ends {both}, {pose}, by {d}");
                    let foot = if both {
                        7.0 + d / 0.3_f64.cos()
                    } else {
                        10.0 + d
                    };
                    let truth = PI * (3.0 + d).powi(2) * (foot + d / 0.4_f64.cos());
                    let offset = offset_solid_v2(&mut topo, solid, d).expect(&label);
                    if both && by.abs() > 1.0 {
                        assert_exact_unmeshed(&topo, offset, truth, &label);
                    } else {
                        assert_exact(&topo, offset, truth, &label);
                    }
                }
            }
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

/// Offsets that fail once some of their solid is built: a cavity with a sharp
/// tip beside an outer wall that takes the offset, a crossing of two cylinders
/// and a box that turns inside out. Each leaves the topology as it was.
#[test]
fn an_offset_that_fails_leaves_nothing_behind() {
    let tipped: Make = |t| {
        let a = make_box(t, 10.0, 10.0, 10.0).unwrap();
        let b = make_cone(t, 2.0, 0.0, 5.0).unwrap();
        transform_solid(t, b, &Mat4::translation(5.0, 5.0, 2.0)).unwrap();
        boolean(t, BooleanOp::Cut, a, b).unwrap()
    };
    let cross: Make = |t| {
        let a = make_cylinder(t, 3.0, 20.0).unwrap();
        let b = make_cylinder(t, 2.0, 10.0).unwrap();
        let place = Mat4::translation(0.0, 0.0, 10.0) * Mat4::rotation_y(PI / 2.0);
        transform_solid(t, b, &place).unwrap();
        boolean(t, BooleanOp::Fuse, a, b).unwrap()
    };
    let flat: Make = |t| make_box(t, 10.0, 8.0, 6.0).unwrap();
    let cases: [(&str, Make, f64); 3] = [
        ("tipped cavity", tipped, 0.3),
        ("crossed cylinders", cross, 0.5),
        ("box", flat, -3.5),
    ];
    for (name, make, distance) in cases {
        let mut topo = Topology::new();
        let solid = make(&mut topo);
        let counts = |t: &Topology| {
            [
                t.num_vertices(),
                t.num_edges(),
                t.num_wires(),
                t.num_faces(),
                t.num_shells(),
                t.num_solids(),
            ]
        };
        let before = counts(&topo);
        let offset = offset_solid_v2(&mut topo, solid, distance);
        assert!(offset.is_err(), "{name}: {offset:?}");
        assert_eq!(counts(&topo), before, "{name}");
    }
}
