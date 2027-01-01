//! A bar standing across the top rim of a plate whose side is one B-spline
//! wall closed round the outline: the bar's sides cut the wall from the rim
//! down and back up to it, and its lid stands above the plate.
//!
//! The side runs straight along `y = -25` where the bar stands, so the
//! volumes are the plate's with boxes added or taken off.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::measure::solid_volume;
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

const HEIGHT: f64 = 20.0;

/// The plate's outline, closed at the back and straight along the front for
/// 12 either side of `x = 0`.
fn outline(z: f64) -> NurbsCurve {
    let half = [
        (0.0, 25.0),
        (-20.0, 25.0),
        (-45.0, 22.0),
        (-50.0, 0.0),
        (-40.0, -20.0),
        (-24.0, -25.0),
        (-12.0, -25.0),
        (0.0, -25.0),
    ];
    let other = half[..7].iter().rev().map(|&(x, y)| (-x, y));
    let poles: Vec<Point3> = half
        .iter()
        .copied()
        .chain(other)
        .map(|(x, y)| Point3::new(x, y, z))
        .collect();
    let spans = poles.len() - 3;
    let mut knots = vec![0.0; 3];
    knots.extend((0..=spans).map(|k| k as f64));
    knots.extend([spans as f64; 3]);
    let weights = vec![1.0; poles.len()];
    NurbsCurve::new(3, knots, poles, weights).unwrap()
}

fn plate(topo: &mut Topology) -> SolidId {
    let (low, high) = (outline(0.0), outline(HEIGHT));
    let sheet = NurbsSurface::new(
        3,
        1,
        low.knots().to_vec(),
        vec![0.0, 0.0, 1.0, 1.0],
        low.control_points()
            .iter()
            .zip(high.control_points())
            .map(|(&a, &b)| vec![a, b])
            .collect(),
        vec![vec![1.0; 2]; low.control_points().len()],
    )
    .unwrap();
    let start = low.control_points()[0];
    let a = topo.add_vertex(Vertex::new(start, 1e-7));
    let b = topo.add_vertex(Vertex::new(start + Vec3::new(0.0, 0.0, HEIGHT), 1e-7));
    let bottom = topo.add_edge(Edge::new(a, a, EdgeCurve::NurbsCurve(low)));
    let top = topo.add_edge(Edge::new(b, b, EdgeCurve::NurbsCurve(high)));
    let seam = topo.add_edge(Edge::new(a, b, EdgeCurve::Line));
    let mut face = |edges: &[(EdgeId, bool)], surface: FaceSurface| {
        let edges = edges
            .iter()
            .map(|&(e, forward)| OrientedEdge::new(e, forward))
            .collect();
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        topo.add_face(Face::new(wire, vec![], surface))
    };
    let faces = vec![
        face(
            &[(bottom, true), (seam, true), (top, false), (seam, false)],
            FaceSurface::Nurbs(sheet),
        ),
        face(
            &[(bottom, false)],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, -1.0),
                d: 0.0,
            },
        ),
        face(
            &[(top, true)],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: HEIGHT,
            },
        ),
    ];
    let shell = topo.add_shell(Shell::new(faces).unwrap());
    topo.add_solid(Solid::new(shell, vec![]))
}

/// The bar: 10 along the wall, from 8 outside it to 6 inside, from 4 up to
/// `top`.
fn check(top: f64, faces: [usize; 3]) {
    let turned = Mat4::translation(31.0, -12.0, 7.0)
        * Mat4::rotation_x(0.7)
        * Mat4::rotation_y(-1.1)
        * Mat4::rotation_z(2.3);
    let poses = [
        ("as built", Mat4::identity()),
        ("turned", turned),
        ("mirrored", turned * Mat4::scale(-1.0, 1.0, 1.0)),
    ];
    let whole = 10.0 * 14.0 * (top - 4.0);
    let inside = 10.0 * 6.0 * (HEIGHT - 4.0);
    for (name, pose) in poses {
        let mut alone = Topology::new();
        let bare = plate(&mut alone);
        let plain = solid_volume(&alone, bare, 0.01).unwrap();
        let cases = [
            (BooleanOp::Fuse, plain + whole - inside),
            (BooleanOp::Cut, plain - inside),
            (BooleanOp::Intersect, inside),
        ];
        for ((op, expected), faces) in cases.into_iter().zip(faces) {
            let mut topo = Topology::new();
            let part = plate(&mut topo);
            let bar = make_box(&mut topo, 10.0, 14.0, top - 4.0).unwrap();
            transform_solid(&mut topo, bar, &Mat4::translation(-5.0, -33.0, 4.0)).unwrap();
            transform_solid(&mut topo, part, &pose).unwrap();
            transform_solid(&mut topo, bar, &pose).unwrap();
            let exact = BooleanOptions {
                mesh_fallback: false,
                ..BooleanOptions::default()
            };
            let what = format!("{op:?} {name}");
            let result = boolean_with_options(&mut topo, op, part, bar, exact)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            let report = validate_solid(&topo, result).unwrap();
            assert!(report.is_valid(), "{what}: {:?}", report.issues);
            let mesh = tessellate_solid(&topo, result, 0.05).unwrap();
            assert!(is_watertight(&mesh), "{what}: open");
            let volume = solid_volume(&topo, result, 0.01).unwrap();
            assert!(
                (volume - expected).abs() < 1e-3,
                "{what}: volume {volume}, expected {expected}"
            );
            let count = solid_faces(&topo, result).unwrap().len();
            assert_eq!(count, faces, "{what}");
        }
    }
}

#[test]
fn a_bar_standing_above_the_plate() {
    check(26.0, [9, 7, 6]);
}

#[test]
fn a_bar_flush_with_the_plate() {
    check(HEIGHT, [7, 7, 6]);
}
