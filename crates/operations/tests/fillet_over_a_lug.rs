//! A plate's top rim rounded where a lug stands on its side, its top nearer
//! the rim than the round reaches: the round runs on under the lug, and the
//! lug ends on the round.
//!
//! The plate's side is one B-spline wall closed round the outline, as files
//! write a plate cut from a spline outline, and runs straight along `y =
//! -25` where the lug stands. At a depth `t` under the top, the round of
//! radius `r` stands `w(t) = r - sqrt(r^2 - (r - t)^2)` in from the wall, so
//! the lug adds to the rounded plate what of it lies outside that line.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::PI;

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cylinder};
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

/// The plate's height, and the round's radius.
const HEIGHT: f64 = 20.0;
const RADIUS: f64 = 3.0;
/// The lug's caps.
const LOW: f64 = 4.0;
const TOP: f64 = 18.0;
/// The round lug's radius, and how far its axis stands off the wall.
const ROD: f64 = 6.0;
const OFF: f64 = 3.0;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Lug {
    Round,
    Square,
}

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

fn with_lug(topo: &mut Topology, lug: Lug) -> SolidId {
    let plate = plate(topo);
    let (tool, at) = match lug {
        Lug::Round => (
            make_cylinder(topo, ROD, TOP - LOW).unwrap(),
            Vec3::new(0.0, -25.0 - OFF, LOW),
        ),
        Lug::Square => (
            make_box(topo, 10.0, 14.0, TOP - LOW).unwrap(),
            Vec3::new(-5.0, -33.0, LOW),
        ),
    };
    transform_solid(topo, tool, &Mat4::translation(at.x(), at.y(), at.z())).unwrap();
    boolean(topo, BooleanOp::Fuse, plate, tool).unwrap()
}

/// The top rim: the B-spline edges that lie at the plate's height.
fn rim(topo: &Topology, solid: SolidId) -> Vec<EdgeId> {
    let edges = solid_edges(topo, solid).unwrap();
    edges
        .into_iter()
        .filter(|&e| {
            let edge = topo.edge(e).unwrap();
            let at = |v| topo.vertex(v).unwrap().point().z();
            matches!(edge.curve(), EdgeCurve::NurbsCurve(_))
                && (at(edge.start()) - HEIGHT).abs() < 1e-6
                && (at(edge.end()) - HEIGHT).abs() < 1e-6
        })
        .collect()
}

/// What of the lug lies outside the rounded plate.
fn lug_outside(lug: Lug) -> f64 {
    let section = |z: f64| {
        let up = (RADIUS - (HEIGHT - z)).max(0.0);
        let inset = RADIUS - (RADIUS * RADIUS - up * up).sqrt();
        match lug {
            Lug::Square => 10.0 * (8.0 + inset),
            Lug::Round => {
                let d = OFF + inset;
                ROD * ROD * (PI - (d / ROD).acos()) + d * (ROD * ROD - d * d).sqrt()
            }
        }
    };
    // Simpson's rule, on either side of where the round starts.
    let over = |lo: f64, hi: f64| {
        let n = 200;
        let h = (hi - lo) / f64::from(n);
        (0..=n)
            .map(|k| {
                let weight = match k {
                    _ if k == 0 || k == n => 1.0,
                    _ if k % 2 == 1 => 4.0,
                    _ => 2.0,
                };
                weight * section(h.mul_add(f64::from(k), lo))
            })
            .sum::<f64>()
            * h
            / 3.0
    };
    over(LOW, HEIGHT - RADIUS) + over(HEIGHT - RADIUS, TOP)
}

fn poses() -> [(&'static str, Mat4); 3] {
    let turned = Mat4::translation(31.0, -12.0, 7.0)
        * Mat4::rotation_x(0.7)
        * Mat4::rotation_y(-1.1)
        * Mat4::rotation_z(2.3);
    [
        ("as built", Mat4::identity()),
        ("turned", turned),
        ("mirrored", turned * Mat4::scale(-1.0, 1.0, 1.0)),
    ]
}

fn check(lug: Lug) {
    for (name, pose) in poses() {
        let mut topo = Topology::new();
        let bare = plate(&mut topo);
        let edges = rim(&topo, bare);
        transform_solid(&mut topo, bare, &pose).unwrap();
        let bare = fillet_v2(&mut topo, bare, &edges, RADIUS).unwrap().solid;
        let expected = solid_volume(&topo, bare, 0.01).unwrap() + lug_outside(lug);

        let part = with_lug(&mut topo, lug);
        let edges = rim(&topo, part);
        assert_eq!(edges.len(), 1, "{lug:?} {name}");
        transform_solid(&mut topo, part, &pose).unwrap();
        let rounded = fillet_v2(&mut topo, part, &edges, RADIUS).unwrap();
        assert!(!rounded.is_partial, "{lug:?} {name}");
        let report = validate_solid(&topo, rounded.solid).unwrap();
        assert!(report.is_valid(), "{lug:?} {name}: {:?}", report.issues);
        let mesh = tessellate_solid(&topo, rounded.solid, 0.05).unwrap();
        assert!(is_watertight(&mesh), "{lug:?} {name}: open");
        let faces = solid_faces(&topo, rounded.solid).unwrap().len();
        // The plate's three and the round, and the lug's caps and sides.
        let own = match lug {
            Lug::Round => 3,
            Lug::Square => 5,
        };
        assert_eq!(faces, 4 + own, "{lug:?} {name}");
        let volume = solid_volume(&topo, rounded.solid, 0.01).unwrap();
        assert!(
            (volume - expected).abs() < 0.01,
            "{lug:?} {name}: volume {volume}, expected {expected}"
        );
    }
}

#[test]
fn a_round_lug() {
    check(Lug::Round);
}

#[test]
fn a_square_lug() {
    check(Lug::Square);
}
