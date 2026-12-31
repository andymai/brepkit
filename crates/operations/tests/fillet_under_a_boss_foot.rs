//! A round under the foot of a boss that reaches over it.
//!
//! The boss stands on the top of a block, its foot nearer the rounded edge
//! than the round's radius but not on the edge. The round takes nothing from
//! under the foot: the boss's wall carries on down to the band.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::primitives::{make_box, make_cone, make_cylinder};
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::{make_planar_face_from_wire, make_polygon_wire};
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const LENGTH: f64 = 40.0;
const DEPTH: f64 = 24.0;
const HEIGHT: f64 = 10.0;
const R: f64 = 2.0;
/// The middle of the boss, along the edge and from it.
const MIDDLE: (f64, f64) = (21.0, 7.5);

#[derive(Clone, Copy, Debug)]
enum Boss {
    /// Round, its foot one closed edge.
    Round,
    /// An ellipse in two halves, as B-splines.
    Oval,
    /// A square turned aslant, one corner hanging over the round.
    Square,
}

/// The foot's half length along the edge and from it.
fn axes(boss: Boss) -> (f64, f64) {
    match boss {
        Boss::Round => (6.4, 6.4),
        Boss::Oval => (9.0, 6.6),
        Boss::Square => (6.7, 6.7),
    }
}

fn make_boss(topo: &mut Topology, boss: Boss) -> SolidId {
    let (long, wide) = axes(boss);
    let solid = match boss {
        // Its seam on the side away from the edge.
        Boss::Round => {
            let rod = make_cylinder(topo, wide, 7.0).unwrap();
            transform_solid(topo, rod, &Mat4::rotation_z(1.7)).unwrap();
            rod
        }
        Boss::Oval => {
            let ends =
                [-long, long].map(|x| topo.add_vertex(Vertex::new(Point3::new(x, 0.0, 0.0), 1e-7)));
            let halves = [(0, 1, 1.0), (1, 0, -1.0)].map(|(from, to, side)| {
                let points: Vec<Point3> = (0..=80)
                    .map(|k| {
                        let turn = std::f64::consts::PI * f64::from(k) / 80.0;
                        Point3::new(-side * long * turn.cos(), -side * wide * turn.sin(), 0.0)
                    })
                    .collect();
                let curve = brepkit_math::nurbs::fitting::interpolate(&points, 5).unwrap();
                topo.add_edge(Edge::new(
                    ends[from],
                    ends[to],
                    EdgeCurve::NurbsCurve(curve),
                ))
            });
            let wire = halves.map(|e| OrientedEdge::new(e, true)).to_vec();
            let wire = topo.add_wire(Wire::new(wire, true).unwrap());
            let face = make_planar_face_from_wire(topo, wire).unwrap();
            extrude(topo, face, Vec3::new(0.0, 0.0, 1.0), 7.0).unwrap()
        }
        Boss::Square => {
            let corners = [(-long, 0.0), (0.0, -wide), (long, 0.0), (0.0, wide)]
                .map(|(x, y)| Point3::new(x, y, 0.0));
            let wire = make_polygon_wire(topo, &corners, 1e-7).unwrap();
            let face = make_planar_face_from_wire(topo, wire).unwrap();
            extrude(topo, face, Vec3::new(0.0, 0.0, 1.0), 7.0).unwrap()
        }
    };
    let place = Mat4::translation(MIDDLE.0, MIDDLE.1, HEIGHT);
    transform_solid(topo, solid, &place).unwrap();
    solid
}

/// The block, its front in two walls that turn by `kink` at the middle of the
/// boss's foot, with the boss on its top.
fn part(topo: &mut Topology, boss: Boss, kink: f64) -> SolidId {
    let mut outline = vec![Point3::new(0.0, 0.0, 0.0)];
    if kink > 0.0 {
        outline.push(Point3::new(MIDDLE.0 + 0.3, 0.0, 0.0));
    }
    outline.push(Point3::new(LENGTH, kink * (LENGTH - MIDDLE.0 - 0.3), 0.0));
    outline.push(Point3::new(LENGTH, DEPTH, 0.0));
    outline.push(Point3::new(0.0, DEPTH, 0.0));
    let wire = make_polygon_wire(topo, &outline, 1e-7).unwrap();
    let face = make_planar_face_from_wire(topo, wire).unwrap();
    let block = extrude(topo, face, Vec3::new(0.0, 0.0, 1.0), HEIGHT).unwrap();
    let boss = make_boss(topo, boss);
    let options = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    boolean_with_options(topo, BooleanOp::Fuse, block, boss, options).unwrap()
}

/// What the round takes off: its section along the edge, less what stands
/// under the boss's foot.
fn taken_off(boss: Boss, kink: f64) -> f64 {
    const FINE: u32 = 2000;
    let (long, wide) = axes(boss);
    let (dx, dy) = (long / f64::from(FINE), R / f64::from(FINE));
    let mut under = 0.0;
    for i in 0..2 * FINE {
        let x = (f64::from(i) + 0.5) * dx - long;
        let reach = match boss {
            Boss::Round | Boss::Oval => (1.0 - (x / long).powi(2)).sqrt(),
            Boss::Square => 1.0 - x.abs() / long,
        };
        let foot = MIDDLE.1 - wide * reach;
        // The front wall stands this far on, past the kink.
        let front = kink * (x - 0.3).max(0.0);
        for j in 0..FINE {
            let y = (f64::from(j) + 0.5) * dy;
            if y + front > foot {
                under += dx * dy * (R - (R * R - (R - y) * (R - y)).sqrt());
            }
        }
    }
    LENGTH * R * R * (1.0 - std::f64::consts::FRAC_PI_4) - under
}

fn check(boss: Boss, kink: f64) {
    for pose in ["as built", "turned", "mirrored"] {
        let case = format!("{boss:?}, kink {kink}, {pose}");
        let mut topo = Topology::new();
        let mut solid = part(&mut topo, boss, kink);
        let edges: Vec<_> = solid_edges(&topo, solid)
            .unwrap()
            .into_iter()
            .filter(|&e| {
                let edge = topo.edge(e).unwrap();
                [edge.start(), edge.end()].iter().all(|&v| {
                    let p = topo.vertex(v).unwrap().point();
                    p.y() < 0.1 && (p.z() - HEIGHT).abs() < 1e-6
                })
            })
            .collect();
        assert_eq!(edges.len(), if kink > 0.0 { 2 } else { 1 }, "{case}");
        let middles: Vec<Point3> = edges
            .iter()
            .map(|&e| {
                let edge = topo.edge(e).unwrap();
                let [a, b] = [edge.start(), edge.end()].map(|v| topo.vertex(v).unwrap().point());
                a + (b - a) * 0.5
            })
            .collect();
        let mut edges = edges;
        if pose == "turned" {
            let turn = Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1);
            transform_solid(&mut topo, solid, &turn).unwrap();
        } else if pose == "mirrored" {
            let (at, normal) = (Point3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
            solid = mirror(&mut topo, solid, at, normal).unwrap();
            edges = solid_edges(&topo, solid)
                .unwrap()
                .into_iter()
                .filter(|&e| {
                    let edge = topo.edge(e).unwrap();
                    let [a, b] =
                        [edge.start(), edge.end()].map(|v| topo.vertex(v).unwrap().point());
                    let m = a + (b - a) * 0.5;
                    middles
                        .iter()
                        .any(|q| (Point3::new(-m.x(), m.y(), m.z()) - *q).length() < 1e-6)
                })
                .collect();
            assert_eq!(edges.len(), middles.len(), "{case}");
        }
        let before = solid_volume(&topo, solid, 0.01).unwrap();
        let faces = solid_faces(&topo, solid).unwrap().len();
        let result = fillet_v2(&mut topo, solid, &edges, R).expect(&case);
        assert!(result.failed.is_empty(), "{case}: {:?}", result.failed);
        let rounded = result.solid;
        let report = validate_solid(&topo, rounded).unwrap();
        assert!(report.is_valid(), "{case}: {:?}", report.issues);
        let mesh = tessellate_solid(&topo, rounded, 0.05).unwrap();
        assert!(is_watertight(&mesh), "{case}");
        let taken = before - solid_volume(&topo, rounded, 0.01).unwrap();
        let expected = taken_off(boss, kink);
        assert!(
            (taken - expected).abs() < 1e-3 * expected,
            "{case}: took off {taken}, expected {expected}"
        );
        // One band to a wall, and the top still one face.
        if kink == 0.0 {
            assert_eq!(
                solid_faces(&topo, rounded).unwrap().len(),
                faces + 1,
                "{case}"
            );
        }
    }
}

#[test]
fn a_round_boss_reaches_down_to_the_round() {
    check(Boss::Round, 0.0);
}

#[test]
fn an_oval_boss_reaches_down_to_the_round() {
    check(Boss::Oval, 0.0);
}

#[test]
fn a_square_boss_s_corner_reaches_down_to_the_round() {
    check(Boss::Square, 0.0);
}

#[test]
fn a_boss_reaches_down_to_the_rounds_of_two_walls() {
    check(Boss::Round, 1e-3);
    check(Boss::Oval, 1e-3);
    check(Boss::Square, 1e-3);
}

#[test]
fn a_foot_that_touches_the_contact_leaves_the_round_as_it_is() {
    // The drafted boss reaches the round's contact at one point, and hangs
    // over nothing: there is no wall to run down.
    for (reach, r) in [(1.5, 2.0), (3.0, 0.5), (2.0, 0.5)] {
        for past in [0.0, 1e-9, -1e-9, 1e-7] {
            let case = format!("reach {reach}, r {r}, past {past}");
            let mut topo = Topology::new();
            let block = make_box(&mut topo, LENGTH, DEPTH, HEIGHT).unwrap();
            let boss = make_cone(&mut topo, reach, 0.7 * reach, 7.0).unwrap();
            let place = Mat4::translation(MIDDLE.0, r + reach + past, HEIGHT);
            transform_solid(&mut topo, boss, &place).unwrap();
            let options = BooleanOptions {
                mesh_fallback: false,
                ..BooleanOptions::default()
            };
            let solid =
                boolean_with_options(&mut topo, BooleanOp::Fuse, block, boss, options).unwrap();
            let edges: Vec<_> = solid_edges(&topo, solid)
                .unwrap()
                .into_iter()
                .filter(|&e| {
                    let edge = topo.edge(e).unwrap();
                    [edge.start(), edge.end()].iter().all(|&v| {
                        let p = topo.vertex(v).unwrap().point();
                        p.y() < 0.1 && (p.z() - HEIGHT).abs() < 1e-6
                    })
                })
                .collect();
            assert_eq!(edges.len(), 1, "{case}");
            let before = solid_volume(&topo, solid, 0.01).unwrap();
            let result = fillet_v2(&mut topo, solid, &edges, r).expect(&case);
            assert!(result.failed.is_empty(), "{case}: {:?}", result.failed);
            let report = validate_solid(&topo, result.solid).unwrap();
            assert!(report.is_valid(), "{case}: {:?}", report.issues);
            let mesh = tessellate_solid(&topo, result.solid, 0.05).unwrap();
            assert!(is_watertight(&mesh), "{case}");
            let taken = before - solid_volume(&topo, result.solid, 0.01).unwrap();
            let expected = LENGTH * r * r * (1.0 - std::f64::consts::FRAC_PI_4);
            assert!(
                (taken - expected).abs() < 1e-6 * expected,
                "{case}: took off {taken}, expected {expected}"
            );
        }
    }
}
