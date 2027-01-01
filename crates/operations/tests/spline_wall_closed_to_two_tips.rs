//! A wall of one B-spline surface closed round to a tip at each end, with an
//! opening cut across its seam. Its outline runs up the seam to one tip and
//! back, down one side of the opening, along the seam to the other tip and
//! back, and up the opening's other side: the face is everything but the
//! opening.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::PI;

use brepkit_math::curves::{Circle3D, Ellipse3D};
use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::knot_ops::curve_split;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::classify::{PointClassification, classify_point};
use brepkit_operations::measure::{face_area, solid_volume};
use brepkit_operations::primitives::make_box;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const R: f64 = 10.0;

/// The ball of radius `R`, stretched by `tall` along `z`, cut off at `x = cut`.
/// Its seam runs in `y = 0` on the cut's side, so the cut crosses it twice.
fn sliced(topo: &mut Topology, tall: f64, cut: f64) -> SolidId {
    let h = std::f64::consts::FRAC_1_SQRT_2;
    let round = [
        (1.0, 0.0),
        (1.0, 1.0),
        (0.0, 1.0),
        (-1.0, 1.0),
        (-1.0, 0.0),
        (-1.0, -1.0),
        (0.0, -1.0),
        (1.0, -1.0),
        (1.0, 0.0),
    ];
    let up = [(0.0, -1.0), (1.0, -1.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
    let weight = |k: usize| if k % 2 == 1 { h } else { 1.0 };
    let poles: Vec<Vec<Point3>> = round
        .iter()
        .map(|&(x, y)| {
            up.iter()
                .map(|&(r, z)| Point3::new(R * r * x, R * r * y, tall * R * z))
                .collect()
        })
        .collect();
    let weights = (0..9)
        .map(|i| (0..5).map(|j| weight(i) * weight(j)).collect())
        .collect();
    let v_knots = vec![0., 0., 0., 1., 1., 2., 2., 2.];
    let meridian = NurbsCurve::new(
        2,
        v_knots.clone(),
        poles[0].clone(),
        (0..5).map(weight).collect(),
    )
    .unwrap();
    let wall = NurbsSurface::new(
        2,
        2,
        vec![0., 0., 0., 1., 1., 2., 2., 3., 3., 4., 4., 4.],
        v_knots,
        poles,
        weights,
    )
    .unwrap();
    let half = (R * R - cut * cut).sqrt();
    let (mut from, mut to) = (0.0, 1.0);
    for _ in 0..60 {
        let middle = 0.5 * (from + to);
        if meridian.evaluate(middle).z() < -tall * half {
            from = middle;
        } else {
            to = middle;
        }
    }
    let (below, rest) = curve_split(&meridian, from).unwrap();
    let (_, above) = curve_split(&rest, 2.0 - from).unwrap();
    let mut at = |x: f64, z: f64| topo.add_vertex(Vertex::new(Point3::new(x, 0.0, z), 1e-7));
    let (bottom, low) = (at(0.0, -tall * R), at(cut, -tall * half));
    let (high, top) = (at(cut, tall * half), at(0.0, tall * R));
    let x = Vec3::new(1.0, 0.0, 0.0);
    let section = |topo: &mut Topology, a, b| {
        let centre = Point3::new(cut, 0.0, 0.0);
        let curve = if tall > 1.0 {
            let z = Vec3::new(0.0, 0.0, 1.0);
            EdgeCurve::Ellipse(Ellipse3D::new_with_ref(centre, x, tall * half, half, z).unwrap())
        } else {
            EdgeCurve::Circle(Circle3D::new(centre, x, half).unwrap())
        };
        topo.add_edge(Edge::new(a, b, curve))
    };
    let behind = section(topo, high, low);
    let front = section(topo, low, high);
    let below = topo.add_edge(Edge::new(bottom, low, EdgeCurve::NurbsCurve(below)));
    let above = topo.add_edge(Edge::new(high, top, EdgeCurve::NurbsCurve(above)));
    let mut face = |edges: &[(EdgeId, bool)], surface| {
        let edges = edges.iter().map(|&(e, way)| OrientedEdge::new(e, way));
        let wire = topo.add_wire(Wire::new(edges.collect(), true).unwrap());
        topo.add_face(Face::new(wire, vec![], surface))
    };
    let faces = vec![
        face(
            &[
                (below, true),
                (behind, false),
                (above, true),
                (above, false),
                (front, false),
                (below, false),
            ],
            FaceSurface::Nurbs(wall),
        ),
        face(
            &[(behind, true), (front, true)],
            FaceSurface::Plane { normal: x, d: cut },
        ),
    ];
    let shell = topo.add_shell(Shell::new(faces).unwrap());
    topo.add_solid(Solid::new(shell, vec![]))
}

#[test]
fn a_seam_run_out_to_each_tip_bounds_all_but_the_opening() {
    let turned = Mat4::translation(31.0, -12.0, 7.0)
        * Mat4::rotation_x(0.7)
        * Mat4::rotation_y(-1.1)
        * Mat4::rotation_z(2.3);
    for (name, pose) in [
        ("as built", Mat4::identity()),
        ("turned", turned),
        ("mirrored", turned * Mat4::scale(-1.0, 1.0, 1.0)),
    ] {
        for tall in [1.0, 1.5] {
            for cut in [2.0, 8.0] {
                let which = format!("{name}, tall {tall}, cut at {cut}");
                let mut topo = Topology::new();
                let solid = sliced(&mut topo, tall, cut);
                transform_solid(&mut topo, solid, &pose).unwrap();
                let deep = R - cut;
                let want = tall * PI * (4.0 * R.powi(3) - deep * deep * (3.0 * R - deep)) / 3.0;
                let volume = solid_volume(&topo, solid, 0.01).unwrap();
                assert!(
                    (volume - want).abs() < 1e-4 * want,
                    "{which}: {volume} for {want}"
                );
                if (tall - 1.0_f64).abs() < 1e-9 {
                    let wall = solid_faces(&topo, solid).unwrap()[0];
                    let want = 2.0 * PI * R * (R + cut);
                    let area = face_area(&topo, wall, 0.01).unwrap();
                    assert!(
                        (area - want).abs() < 2e-3 * want,
                        "{which}: area {area} for {want}"
                    );
                }
                for (x, y, z, place) in [
                    (-9.5, 0.3, 0.2, PointClassification::Inside),
                    (1.5, 9.0, 0.4, PointClassification::Inside),
                    (1.5, -0.1, 9.5 * tall, PointClassification::Inside),
                    (cut + 0.5, 0.1, 0.2, PointClassification::Outside),
                    (-10.5, 0.3, 0.2, PointClassification::Outside),
                    (1.5, 0.1, -10.5 * tall, PointClassification::Outside),
                ] {
                    let at = pose.mul_point(Point3::new(x, y, z));
                    let found = classify_point(&topo, solid, at, 0.05, 1e-7).unwrap();
                    assert_eq!(found, place, "{which}: ({x}, {y}, {z})");
                }
                let mesh = tessellate_solid(&topo, solid, 0.05).unwrap();
                assert!(is_watertight(&mesh), "{which}: open");
                let report = validate_solid(&topo, solid).unwrap();
                assert!(report.is_valid(), "{which}: {:?}", report.issues);
            }
        }
    }
}

#[test]
fn a_block_fused_on_the_opening_keeps_the_seam_at_each_tip() {
    for cut in [2.0, 5.0] {
        let mut topo = Topology::new();
        let solid = sliced(&mut topo, 1.0, cut);
        let block = make_box(&mut topo, 4.0, 2.0, 2.0).unwrap();
        transform_solid(&mut topo, block, &Mat4::translation(cut - 1.0, -1.0, -1.0)).unwrap();
        let fused = boolean(&mut topo, BooleanOp::Fuse, solid, block).unwrap();
        let deep = R - cut;
        let want = PI * (4.0 * R.powi(3) - deep * deep * (3.0 * R - deep)) / 3.0 + 12.0;
        let volume = solid_volume(&topo, fused, 0.05).unwrap();
        assert!(
            (volume - want).abs() < 1e-4 * want,
            "cut at {cut}: {volume} for {want}"
        );
        // The wall, the opening's plane, and five sides of the block.
        assert_eq!(solid_faces(&topo, fused).unwrap().len(), 7, "cut at {cut}");
        assert!(is_watertight(
            &tessellate_solid(&topo, fused, 0.05).unwrap()
        ));
    }
}
