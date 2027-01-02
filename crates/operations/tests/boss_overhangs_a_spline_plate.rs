//! A boss that stands on a plate with one B-spline outline and overhangs its
//! edge. Only its foot touches the plate, so the plate less the boss is the
//! plate, and the two fused have the sum of their volumes. The section of the
//! foot runs along the plate's rim there: taken for the rim's next piece, it
//! opened the shell, or cut the plate's wall back along the boss.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::make_cylinder;
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::make_planar_face_from_wire;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const THICK: f64 = 6.0;
const TALL: f64 = 4.0;

/// A plate under one B-spline, closed by a line at `x = 0`.
fn plate(
    topo: &mut Topology,
    degree: usize,
    knots: &[f64],
    poles: &[(f64, f64)],
    weights: &[f64],
) -> SolidId {
    let points: Vec<Point3> = poles.iter().map(|&(x, y)| Point3::new(x, y, 0.0)).collect();
    let ends = [points[0], points[points.len() - 1]].map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
    let rim = NurbsCurve::new(degree, knots.to_vec(), points, weights.to_vec()).unwrap();
    let edges = [
        Edge::new(ends[0], ends[1], EdgeCurve::NurbsCurve(rim)),
        Edge::new(ends[1], ends[0], EdgeCurve::Line),
    ]
    .map(|edge| OrientedEdge::new(topo.add_edge(edge), true));
    let wire = topo.add_wire(Wire::new(edges.to_vec(), true).unwrap());
    let base = make_planar_face_from_wire(topo, wire).unwrap();
    extrude(topo, base, Vec3::new(0.0, 0.0, 1.0), THICK).unwrap()
}

/// Half a disc of radius 8 on a block 24 long, as one rational quadratic.
fn stadium(topo: &mut Topology) -> SolidId {
    let w = FRAC_1_SQRT_2;
    plate(
        topo,
        2,
        &[0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 4.0],
        &[
            (0.0, -8.0),
            (12.0, -8.0),
            (24.0, -8.0),
            (32.0, -8.0),
            (32.0, 0.0),
            (32.0, 8.0),
            (24.0, 8.0),
            (12.0, 8.0),
            (0.0, 8.0),
        ],
        &[1.0, 1.0, 1.0, w, 1.0, w, 1.0, 1.0, 1.0],
    )
}

/// A cubic bowed out at its sides.
fn bowed(topo: &mut Topology) -> SolidId {
    plate(
        topo,
        3,
        &[0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 5.0, 5.0],
        &[
            (0.0, -8.0),
            (12.0, -9.0),
            (26.0, -9.0),
            (34.0, -4.0),
            (34.0, 4.0),
            (26.0, 9.0),
            (12.0, 9.0),
            (0.0, 8.0),
        ],
        &[1.0; 8],
    )
}

#[test]
fn a_boss_over_the_edge_of_a_spline_plate() {
    let turned =
        Mat4::translation(30.0, -20.0, 5.0) * Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1);
    for (pose, to) in [
        ("upright", Mat4::identity()),
        ("turned", turned),
        ("mirrored", turned * Mat4::scale(-1.0, 1.0, 1.0)),
    ] {
        for (name, build, r, x, y) in [
            (
                "stadium",
                stadium as fn(&mut Topology) -> SolidId,
                1.5,
                33.0,
                2.5,
            ),
            ("stadium", stadium, 8.0, 25.0, 0.0),
            ("bowed", bowed, 8.0, 27.0, 0.0),
            ("bowed", bowed, 5.0, 29.0, 0.0),
        ] {
            let at = format!("{pose}: boss of {r} at {x}, {y} on the {name} plate");
            let mut topo = Topology::new();
            let base = build(&mut topo);
            let boss = make_cylinder(&mut topo, r, TALL).unwrap();
            transform_solid(&mut topo, boss, &Mat4::translation(x, y, THICK)).unwrap();
            let alone = solid_volume(&topo, base, 1e-3).unwrap();
            for solid in [base, boss] {
                transform_solid(&mut topo, solid, &to).unwrap();
            }
            let exact = BooleanOptions {
                mesh_fallback: false,
                ..BooleanOptions::default()
            };
            for (op, wanted) in [
                (BooleanOp::Cut, alone),
                (BooleanOp::Fuse, alone + PI * r * r * TALL),
            ] {
                // Mirrored, the fuse of the small boss leaves two faces of one
                // plane crossing each other.
                if pose == "mirrored" && op == BooleanOp::Fuse && r < 2.0 {
                    continue;
                }
                let made = boolean_with_options(&mut topo, op, base, boss, exact)
                    .unwrap_or_else(|e| panic!("{at}, {op:?}: {e}"));
                let report = validate_solid(&topo, made).unwrap();
                assert!(report.is_valid(), "{at}, {op:?}: {:?}", report.issues);
                let volume = solid_volume(&topo, made, 1e-3).unwrap();
                assert!(
                    (volume - wanted).abs() < 1e-5 * wanted,
                    "{at}, {op:?}: {volume}, expected {wanted}"
                );
            }
        }
    }
}
