//! A frustum's rim rounded where its wall is in two faces, the one at the rim
//! lower than the round reaches along part of the rim.
//!
//! The two faces lie on one cone, so the round is the one the whole wall
//! takes. The ball rolls off the lower face on to the one past it and back,
//! and the round is a band for each.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI};

use brepkit_math::curves::Circle3D;
use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::fitting::interpolate;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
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

const RIM: f64 = 20.0;
const HEIGHT: f64 = 15.0;
const UP: Vec3 = Vec3::new(0.0, 0.0, 1.0);

/// The frustum's radius at the depth `d` under its top.
fn radius(lean: f64, d: f64) -> f64 {
    lean.mul_add(d, RIM)
}

fn on_wall(lean: f64, angle: f64, d: f64) -> Point3 {
    let r = radius(lean, d);
    Point3::new(r * angle.cos(), r * angle.sin(), HEIGHT - d)
}

/// The frustum's wall as one rational B-spline, round and then up.
fn wall(lean: f64) -> NurbsSurface {
    let ring = [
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
    let (low, high) = (radius(lean, HEIGHT), RIM);
    let points = ring
        .iter()
        .map(|&(x, y)| {
            vec![
                Point3::new(low * x, low * y, 0.0),
                Point3::new(high * x, high * y, HEIGHT),
            ]
        })
        .collect();
    let weights = (0..9)
        .map(|k| vec![if k % 2 == 0 { 1.0 } else { FRAC_1_SQRT_2 }; 2])
        .collect();
    let round = [
        0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
    ];
    NurbsSurface::new(
        2,
        1,
        round.to_vec(),
        vec![0.0, 0.0, 1.0, 1.0],
        points,
        weights,
    )
    .unwrap()
}

/// The frustum, its wall cut in two along a line that runs from the bottom, a
/// quarter turn to either side of the seam, up to the depth `dip` on it.
fn part(topo: &mut Topology, lean: f64, dip: f64) -> SolidId {
    let vertex = |topo: &mut Topology, p| topo.add_vertex(Vertex::new(p, 1e-7));
    let top = vertex(topo, on_wall(lean, 0.0, 0.0));
    let peak = vertex(topo, on_wall(lean, 0.0, dip));
    let right = vertex(topo, on_wall(lean, FRAC_PI_2, HEIGHT));
    let left = vertex(topo, on_wall(lean, -FRAC_PI_2, HEIGHT));
    let circle =
        |r: f64, z: f64| EdgeCurve::Circle(Circle3D::new(Point3::new(0.0, 0.0, z), UP, r).unwrap());
    // From the peak down to the bottom.
    let line = |way: f64| {
        let points: Vec<Point3> = (0..=60)
            .map(|k| {
                let x = f64::from(k) / 60.0;
                let d = (HEIGHT - dip).mul_add(x * x, dip);
                on_wall(lean, way * x * FRAC_PI_2, d)
            })
            .collect();
        EdgeCurve::NurbsCurve(interpolate(&points, 5).unwrap())
    };
    let low = radius(lean, HEIGHT);
    let rim = topo.add_edge(Edge::new(top, top, circle(RIM, HEIGHT)));
    let seam = topo.add_edge(Edge::new(peak, top, EdgeCurve::Line));
    let down_right = topo.add_edge(Edge::new(peak, right, line(1.0)));
    let down_left = topo.add_edge(Edge::new(peak, left, line(-1.0)));
    let far = topo.add_edge(Edge::new(right, left, circle(low, 0.0)));
    let near = topo.add_edge(Edge::new(left, right, circle(low, 0.0)));
    let face = |topo: &mut Topology, surface: FaceSurface, wire: &[(EdgeId, bool)]| {
        let edges = wire.iter().map(|&(e, way)| OrientedEdge::new(e, way));
        let wire = topo.add_wire(Wire::new(edges.collect(), true).unwrap());
        topo.add_face(Face::new(wire, Vec::new(), surface))
    };
    let faces = vec![
        face(
            topo,
            FaceSurface::Nurbs(wall(lean)),
            &[
                (down_right, true),
                (far, true),
                (down_left, false),
                (seam, true),
                (rim, false),
                (seam, false),
            ],
        ),
        face(
            topo,
            FaceSurface::Nurbs(wall(lean)),
            &[(near, true), (down_right, false), (down_left, true)],
        ),
        face(
            topo,
            FaceSurface::Plane {
                normal: UP,
                d: HEIGHT,
            },
            &[(rim, true)],
        ),
        face(
            topo,
            FaceSurface::Plane {
                normal: -UP,
                d: 0.0,
            },
            &[(near, false), (far, false)],
        ),
    ];
    let shell = topo.add_shell(Shell::new(faces).unwrap());
    topo.add_solid(Solid::new(shell, Vec::new()))
}

fn rim(topo: &Topology, solid: SolidId, centre: Point3) -> EdgeId {
    let found: Vec<EdgeId> = solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .filter(|&e| {
            matches!(topo.edge(e).unwrap().curve(), EdgeCurve::Circle(c)
                if (c.center() - centre).length() < 1e-6)
        })
        .collect();
    assert_eq!(found.len(), 1);
    found[0]
}

/// The depth at which the ball of radius `r` rests on the wall.
fn reach(lean: f64, r: f64) -> f64 {
    r * (1.0 - lean / lean.hypot(1.0))
}

/// What the round takes off, slice by slice down to the ball's contact with
/// the wall.
fn taken_off(lean: f64, r: f64) -> f64 {
    const SLICES: u32 = 100_000;
    let centre = lean.mul_add(r, RIM) - r * lean.hypot(1.0);
    let slice = reach(lean, r) / f64::from(SLICES);
    (0..SLICES)
        .map(|k| {
            let d = (f64::from(k) + 0.5) * slice;
            let ball = centre + (r * r - (r - d) * (r - d)).sqrt();
            PI * (radius(lean, d).powi(2) - ball * ball) * slice
        })
        .sum()
}

/// The frustum, its wall cut along two such lines, the second across from the
/// seam: the face at the rim is low in two places, and runs down to the
/// bottom between them.
fn part_low_twice(topo: &mut Topology, lean: f64, dip: f64) -> SolidId {
    let vertex = |topo: &mut Topology, p| topo.add_vertex(Vertex::new(p, 1e-7));
    let circle =
        |r: f64, z: f64| EdgeCurve::Circle(Circle3D::new(Point3::new(0.0, 0.0, z), UP, r).unwrap());
    let half = PI / 3.0;
    let line = |middle: f64, way: f64| {
        let points: Vec<Point3> = (0..=60)
            .map(|k| {
                let x = f64::from(k) / 60.0;
                let d = (HEIGHT - dip).mul_add(x * x, dip);
                on_wall(lean, way.mul_add(x * half, middle), d)
            })
            .collect();
        EdgeCurve::NurbsCurve(interpolate(&points, 5).unwrap())
    };
    let low = radius(lean, HEIGHT);
    let top = vertex(topo, on_wall(lean, 0.0, 0.0));
    let rim = topo.add_edge(Edge::new(top, top, circle(RIM, HEIGHT)));
    // Of each low place: its peak, and its lines to the bottom with their
    // ends, the second a turn on from the first.
    let [a, b] = [0.0, PI].map(|middle| {
        let peak = vertex(topo, on_wall(lean, middle, dip));
        let ends = [-1.0, 1.0].map(|way: f64| {
            let end = vertex(topo, on_wall(lean, way.mul_add(half, middle), HEIGHT));
            (end, topo.add_edge(Edge::new(peak, end, line(middle, way))))
        });
        (peak, ends)
    });
    let seam = topo.add_edge(Edge::new(a.0, top, EdgeCurve::Line));
    let mut arc = |from: usize, to: usize| {
        let ends = [a.1[0].0, a.1[1].0, b.1[0].0, b.1[1].0];
        topo.add_edge(Edge::new(ends[from], ends[to], circle(low, 0.0)))
    };
    let (under_a, a_to_b, under_b, b_to_a) = (arc(0, 1), arc(1, 2), arc(2, 3), arc(3, 0));
    let face = |topo: &mut Topology, surface: FaceSurface, wire: &[(EdgeId, bool)]| {
        let edges = wire.iter().map(|&(e, way)| OrientedEdge::new(e, way));
        let wire = topo.add_wire(Wire::new(edges.collect(), true).unwrap());
        topo.add_face(Face::new(wire, Vec::new(), surface))
    };
    let side = || FaceSurface::Nurbs(wall(lean));
    let plane = |normal: Vec3, d: f64| FaceSurface::Plane { normal, d };
    let (a, b) = (a.1.map(|end| end.1), b.1.map(|end| end.1));
    let faces = vec![
        face(
            topo,
            side(),
            &[
                (a[1], true),
                (a_to_b, true),
                (b[0], false),
                (b[1], true),
                (b_to_a, true),
                (a[0], false),
                (seam, true),
                (rim, false),
                (seam, false),
            ],
        ),
        face(
            topo,
            side(),
            &[(under_a, true), (a[1], false), (a[0], true)],
        ),
        face(
            topo,
            side(),
            &[(under_b, true), (b[1], false), (b[0], true)],
        ),
        face(topo, plane(UP, HEIGHT), &[(rim, true)]),
        face(
            topo,
            plane(-UP, 0.0),
            &[
                (b_to_a, false),
                (under_b, false),
                (a_to_b, false),
                (under_a, false),
            ],
        ),
    ];
    let shell = topo.add_shell(Shell::new(faces).unwrap());
    topo.add_solid(Solid::new(shell, Vec::new()))
}

#[test]
fn a_ball_rolls_off_a_low_wall_on_to_the_face_past_it() {
    check(part, 6);
}

#[test]
fn a_wall_low_in_two_places_is_left_in_two() {
    // Four bands, the two faces past the wall, and its two pieces.
    check(part_low_twice, 10);
}

/// Rounds the top rim of what `part` builds, and checks the result: `faces`
/// faces, and the volume taken off.
fn check(part: impl Fn(&mut Topology, f64, f64) -> SolidId, faces: usize) {
    // Leaning in, upright, and leaning out as the wall runs down.
    for lean in [-0.4, 0.0, 0.3] {
        for (r, low) in [(3.0, 0.4), (5.0, 0.8)] {
            for pose in ["as built", "turned", "mirrored"] {
                let case = format!("lean {lean}, r {r}, wall {low} of the round, {pose}");
                let mut topo = Topology::new();
                let mut solid = part(&mut topo, lean, low * reach(lean, r));
                let mut centre = Point3::new(0.0, 0.0, HEIGHT);
                if pose == "turned" {
                    let turn = Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1);
                    transform_solid(&mut topo, solid, &turn).unwrap();
                    centre = turn.mul_point(centre);
                } else if pose == "mirrored" {
                    let on = Point3::new(0.0, 0.0, 0.0);
                    solid = mirror(&mut topo, solid, on, UP).unwrap();
                    centre = Point3::new(0.0, 0.0, -HEIGHT);
                }
                let report = validate_solid(&topo, solid).unwrap();
                assert!(report.is_valid(), "{case}: {:?}", report.issues);
                let edge = rim(&topo, solid, centre);
                let before = solid_volume(&topo, solid, 0.01).unwrap();
                let result = fillet_v2(&mut topo, solid, &[edge], r).expect(&case);
                assert!(result.failed.is_empty(), "{case}: {:?}", result.failed);
                let rounded = result.solid;
                let report = validate_solid(&topo, rounded).unwrap();
                assert!(report.is_valid(), "{case}: {:?}", report.issues);
                assert_eq!(solid_faces(&topo, rounded).unwrap().len(), faces, "{case}");
                let mesh = tessellate_solid(&topo, rounded, 0.05).unwrap();
                assert!(is_watertight(&mesh), "{case}");
                let taken = before - solid_volume(&topo, rounded, 0.01).unwrap();
                let expected = taken_off(lean, r);
                assert!(
                    (taken - expected).abs() < 1e-3 * expected,
                    "{case}: took off {taken}, expected {expected}"
                );
            }
        }
    }
}
