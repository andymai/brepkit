//! A cone's rim rounded by a ball larger than the outline's tightest bends.
//!
//! The outline is a hexagon with rounded corners, blunt at both ends, and the
//! wall leans out or in. The round folds over at each corner, and its sheets
//! cut each other off along creases. At a blunt end the two corners lie so
//! close that their creases meet under the plane and run on as one.
//!
//! The part is convex, so each level section is the part of the plane inside
//! all of the round's tangent lines at that level, which gives its volume.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::f64::consts::{PI, TAU};

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::fitting::interpolate;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::measure::{oriented_mesh_volume, solid_volume};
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

/// The wall's seam half way along one of the outline's long sides.
const ON_A_SIDE: (f64, u32) = (1.19, 240);
const HEIGHT: f64 = 25.0;
const UP: Vec3 = Vec3::new(0.0, 0.0, 1.0);
/// The hexagon's corners, before they are rounded.
const CORNERS: [(f64, f64); 6] = [
    (60.0, 6.0),
    (0.0, 30.0),
    (-60.0, 6.0),
    (-60.0, -6.0),
    (0.0, -30.0),
    (60.0, -6.0),
];
/// The least radius the outline bends at, and how sharply it takes a corner.
const BEND: f64 = 3.0;
const SHARP: f64 = 8.0;

/// How far the outline reaches in the direction `angle`, and how that
/// changes with the angle.
fn reach(angle: f64) -> (f64, f64) {
    let (sin, cos) = angle.sin_cos();
    let (mut sum, mut rate) = (0.0, 0.0);
    for (x, y) in CORNERS {
        let along = x * cos + y * sin;
        if along > 0.0 {
            sum += along.powf(SHARP);
            rate += along.powf(SHARP - 1.0) * (y * cos - x * sin);
        }
    }
    (
        BEND + sum.powf(1.0 / SHARP),
        rate * sum.powf(1.0 / SHARP - 1.0),
    )
}

/// The outline's point whose way out is the direction `angle`.
fn outline(angle: f64) -> (f64, f64) {
    let ((sin, cos), (h, rate)) = (angle.sin_cos(), reach(angle));
    (h * cos - rate * sin, h * sin + rate * cos)
}

/// `steps` directions round from `seam`, spaced evenly by the outline's
/// length and its turn together: its sides turn little, and its corners
/// are short.
fn directions(seam: f64, steps: u32) -> Vec<f64> {
    const FINE: u32 = 50_000;
    let at = |k: u32| TAU.mul_add(f64::from(k) / f64::from(FINE), seam);
    let mut run = vec![0.0];
    for k in 0..FINE {
        let ((x0, y0), (x1, y1)) = (outline(at(k)), outline(at(k + 1)));
        let step = (x1 - x0).hypot(y1 - y0) + 40.0 * TAU / f64::from(FINE);
        run.push(run[k as usize] + step);
    }
    let whole = run[FINE as usize];
    (0..steps)
        .map(|k| {
            let want = whole * f64::from(k) / f64::from(steps);
            let j = run.partition_point(|&x| x <= want) - 1;
            let part = (want - run[j]) / (run[j + 1] - run[j]);
            TAU.mul_add((j as f64 + part) / f64::from(FINE), seam)
        })
        .collect()
}

/// The part under the outline, its wall `1 + lean * depth` times as wide at a
/// depth under the top; and the top's rim. The wall closes at the outline's
/// point in the direction `seam`, and is fitted through `steps` points.
fn part(topo: &mut Topology, lean: f64, (seam, steps): (f64, u32)) -> (SolidId, EdgeId) {
    let mut points: Vec<Point3> = directions(seam, steps)
        .into_iter()
        .map(|angle| {
            let (x, y) = outline(angle);
            Point3::new(x, y, 0.0)
        })
        .collect();
    points.push(points[0]);
    let curve = interpolate(&points, 5).unwrap();
    let wide = lean.mul_add(HEIGHT, 1.0);
    let ring = |scale: f64, z: f64| {
        let points = curve.control_points().iter();
        let points = points.map(|p| Point3::new(p.x() * scale, p.y() * scale, z));
        points.collect::<Vec<_>>()
    };
    let (low, high) = (ring(wide, 0.0), ring(1.0, HEIGHT));
    let wall = NurbsSurface::new(
        curve.degree(),
        1,
        curve.knots().to_vec(),
        vec![0.0, 0.0, 1.0, 1.0],
        low.iter().zip(&high).map(|(&a, &b)| vec![a, b]).collect(),
        vec![vec![1.0; 2]; low.len()],
    )
    .unwrap();
    let mut closed = |points: Vec<Point3>| {
        let at = topo.add_vertex(Vertex::new(points[0], 1e-7));
        let weights = vec![1.0; points.len()];
        let curve = NurbsCurve::new(curve.degree(), curve.knots().to_vec(), points, weights);
        let edge = topo.add_edge(Edge::new(at, at, EdgeCurve::NurbsCurve(curve.unwrap())));
        (at, edge)
    };
    let ((bottom, foot), (top, rim)) = (closed(low), closed(high));
    let seam = topo.add_edge(Edge::new(bottom, top, EdgeCurve::Line));
    let mut face = |surface: FaceSurface, wire: &[(EdgeId, bool)]| {
        let edges = wire.iter().map(|&(e, way)| OrientedEdge::new(e, way));
        let wire = topo.add_wire(Wire::new(edges.collect(), true).unwrap());
        topo.add_face(Face::new(wire, Vec::new(), surface))
    };
    let faces = vec![
        face(
            FaceSurface::Nurbs(wall),
            &[(foot, true), (seam, true), (rim, false), (seam, false)],
        ),
        face(
            FaceSurface::Plane {
                normal: UP,
                d: HEIGHT,
            },
            &[(rim, true)],
        ),
        face(
            FaceSurface::Plane {
                normal: -UP,
                d: 0.0,
            },
            &[(foot, false)],
        ),
    ];
    let shell = topo.add_shell(Shell::new(faces).unwrap());
    (topo.add_solid(Solid::new(shell, Vec::new())), rim)
}

/// The area inside every line at `reaches[k]` across the `k`th even
/// direction round.
fn inside(reaches: &[f64]) -> f64 {
    let n = reaches.len();
    let cos: Vec<f64> = (0..2 * n)
        .map(|k| (PI * k as f64 / n as f64).cos())
        .collect();
    // Directions half way between the lines', out to the nearest line.
    let area: f64 = (0..n)
        .map(|k| {
            let out = (0..n)
                .filter_map(|j| {
                    let across = cos[(2 * k + 1 + 2 * n - 2 * j) % (2 * n)];
                    (across > 1e-3).then(|| reaches[j] / across)
                })
                .fold(f64::INFINITY, f64::min);
            out * out
        })
        .sum();
    area * PI / n as f64
}

/// What the round takes off, level by level down to the ball's lowest
/// contact with the wall.
fn taken_off(lean: f64, r: f64) -> f64 {
    const WAYS: u32 = 1440;
    const LEVELS: u32 = 60;
    // For each direction out: the outline's reach, the ball's centre's, and
    // the depth of its contact with the wall.
    let ways: Vec<(f64, f64, f64)> = (0..WAYS)
        .map(|k| {
            let h = reach(TAU * f64::from(k) / f64::from(WAYS)).0;
            let slope = lean * h;
            let long = slope.hypot(1.0);
            let depth = r * (1.0 - slope / long);
            (h, h * lean.mul_add(depth, 1.0) - r / long, depth)
        })
        .collect();
    let deepest = ways.iter().map(|w| w.2).fold(0.0, f64::max);
    (0..LEVELS)
        .map(|k| {
            // Levels closer together near the plane, where the round is flat.
            let x = (f64::from(k) + 0.5) / f64::from(LEVELS);
            let depth = deepest * x * x;
            let wall = |h: f64| h * lean.mul_add(depth, 1.0);
            let out = (r * r - (r - depth) * (r - depth)).max(0.0).sqrt();
            let whole: Vec<f64> = ways.iter().map(|w| wall(w.0)).collect();
            let left: Vec<f64> = ways
                .iter()
                .map(|&(h, centre, contact)| {
                    if depth < contact {
                        centre + out
                    } else {
                        wall(h)
                    }
                })
                .collect();
            (inside(&whole) - inside(&left)) * 2.0 * deepest * x / f64::from(LEVELS)
        })
        .sum()
}

/// Rounds the rim as built, turned and mirrored, and checks what comes off.
fn check(lean: f64, r: f64, faces: usize) {
    let expected = taken_off(lean, r);
    for pose in ["as built", "turned", "mirrored"] {
        let case = format!("lean {lean}, r {r}, {pose}");
        let mut topo = Topology::new();
        let (mut solid, mut edge) = part(&mut topo, lean, ON_A_SIDE);
        if pose == "turned" {
            let turn = Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1);
            transform_solid(&mut topo, solid, &turn).unwrap();
        } else if pose == "mirrored" {
            solid = mirror(&mut topo, solid, Point3::new(0.0, 0.0, 0.0), UP).unwrap();
            edge = solid_edges(&topo, solid)
                .unwrap()
                .into_iter()
                .find(|&e| {
                    let edge = topo.edge(e).unwrap();
                    let at = topo.vertex(edge.start()).unwrap().point();
                    edge.start() == edge.end() && (at.z() + HEIGHT).abs() < 1e-6
                })
                .unwrap();
        }
        let report = validate_solid(&topo, solid).unwrap();
        assert!(report.is_valid(), "{case}: {:?}", report.issues);
        let before = solid_volume(&topo, solid, 0.01).unwrap();
        let result = fillet_v2(&mut topo, solid, &[edge], r).expect(&case);
        assert!(result.failed.is_empty(), "{case}: {:?}", result.failed);
        let rounded = result.solid;
        let report = validate_solid(&topo, rounded).unwrap();
        assert!(report.is_valid(), "{case}: {:?}", report.issues);
        let mesh = tessellate_solid(&topo, rounded, 0.05).unwrap();
        assert!(is_watertight(&mesh), "{case}");
        let count = solid_faces(&topo, rounded).unwrap().len();
        assert_eq!(count, faces, "{case}");
        let taken = before - solid_volume(&topo, rounded, 0.01).unwrap();
        assert!(
            (taken - expected).abs() < 2e-4 * expected,
            "{case}: took off {taken}, expected {expected}"
        );
    }
}

#[test]
fn a_wall_leaning_out() {
    check(0.012, 12.0, 13);
}

#[test]
fn a_wall_leaning_in() {
    check(-0.006, 14.0, 11);
}

#[test]
fn a_ball_near_the_most_the_outline_takes() {
    check(0.012, 16.0, 13);
}

#[test]
fn a_corner_across_the_wall_s_seam_rounds_too() {
    // At a blunt end, between its two corners. The fit ripples where it
    // closes, so it takes more points.
    let (lean, r) = (0.012, 16.0);
    let mut topo = Topology::new();
    let (solid, edge) = part(&mut topo, lean, (0.0, 480));
    let volume = |topo: &Topology, solid| {
        let mesh = tessellate_solid(topo, solid, 0.01).unwrap();
        assert!(is_watertight(&mesh));
        oriented_mesh_volume(&mesh).abs()
    };
    let before = volume(&topo, solid);
    let result = fillet_v2(&mut topo, solid, &[edge], r).unwrap();
    assert!(result.failed.is_empty(), "{:?}", result.failed);
    let report = validate_solid(&topo, result.solid).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    assert_eq!(solid_faces(&topo, result.solid).unwrap().len(), 13);
    let (taken, expected) = (before - volume(&topo, result.solid), taken_off(lean, r));
    assert!(
        (taken - expected).abs() < 5e-3 * expected,
        "took off {taken}, expected {expected}"
    );
}
