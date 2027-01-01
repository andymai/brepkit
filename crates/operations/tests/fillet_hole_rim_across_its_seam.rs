//! Rounding the rim of a freeform hole in a rod's side.
//!
//! The hole's wall is one B-spline face closed on itself in `v`, its seam a
//! line from the rim to the hole's floor. The round's contact on the wall
//! crosses that seam wherever the seam falls on the outline, and the rim is
//! an interpolated curve, as a file stores it: off both its faces by a
//! little, and turning slightly at its vertex.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::TAU;

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::fitting::interpolate;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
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

const ROD: f64 = 65.0;
const HEIGHT: f64 = 140.0;
const FLOOR: f64 = -20.0;
const PIECES: usize = 16;

/// The hole's outline at `x`, about `size` in radius: a closed cubic of
/// [`PIECES`] pieces, smooth all round, its ends at `turn` round it.
fn outline(x: f64, size: f64, turn: f64) -> (Vec<Point3>, Vec<f64>) {
    let guide: Vec<Vec3> = (0..PIECES)
        .map(|k| {
            let angle = turn + TAU * k as f64 / PIECES as f64;
            let swell = 1.0 + 0.04 * (3.0 * angle).cos();
            Vec3::new(
                x,
                size * swell * angle.cos(),
                HEIGHT / 2.0 + (size + 1.0) * swell * angle.sin(),
            )
        })
        .collect();
    let at = |k: usize| guide[k % PIECES];
    let point = |v: Vec3| Point3::new(v.x(), v.y(), v.z());
    let mut control = Vec::new();
    let mut knots = vec![0.0; 4];
    for k in 0..PIECES {
        let (before, here, next) = (at(k + PIECES - 1), at(k), at(k + 1));
        control.push(point((before + here * 4.0 + next) * (1.0 / 6.0)));
        control.push(point((here * 2.0 + next) * (1.0 / 3.0)));
        control.push(point((here + next * 2.0) * (1.0 / 3.0)));
        knots.extend([(k + 1) as f64; 3]);
    }
    control.push(control[0]);
    knots.push(PIECES as f64);
    (control, knots)
}

/// The hole's wall, from outside the rod in to its floor.
fn wall(taper: f64, turn: f64) -> NurbsSurface {
    let (outer, knots) = outline(-80.0, 30.0 + taper, turn);
    let (inner, _) = outline(FLOOR, 30.0 - taper, turn);
    let weights = vec![vec![1.0; outer.len()]; 2];
    let ends = vec![0.0, 0.0, 1.0, 1.0];
    NurbsSurface::new(1, 3, ends, knots, vec![outer, inner], weights).unwrap()
}

/// Where the wall leaves the rod, `part` of the way round.
fn on_rim(wall: &NurbsSurface, part: f64) -> (Point3, Vec3) {
    let v = part * PIECES as f64;
    let (mut out, mut inside) = (0.0, 1.0);
    for _ in 0..80 {
        let u = 0.5 * (out + inside);
        let p = wall.evaluate(u, v);
        if p.x().hypot(p.y()) > ROD {
            out = u;
        } else {
            inside = u;
        }
    }
    let p = wall.evaluate(out, v);
    // Out of the material: into the hole.
    let normal = wall.normal(out, v).unwrap();
    let to_axis = Vec3::new(0.0, -p.y(), HEIGHT / 2.0 - p.z());
    let out_of_wall = if normal.dot(to_axis) > 0.0 {
        normal
    } else {
        -normal
    };
    (p, out_of_wall)
}

/// How a rim is stored: through how many points, and how far off its faces
/// (waving that many times round).
type Stored = (usize, f64, f64);

/// The rod with the hole in its side, and the hole's rim.
fn holed_rod(topo: &mut Topology, wall: &NurbsSurface, stored: Stored) -> (SolidId, EdgeId) {
    let (points, off, waves) = stored;
    let rim: Vec<Point3> = (0..=points)
        .map(|k| {
            let part = (k % points) as f64 / points as f64;
            let (p, out_of_wall) = on_rim(wall, part);
            let out_of_rod = Vec3::new(p.x() / ROD, p.y() / ROD, 0.0);
            let wave = waves * TAU * part;
            p + out_of_rod * (off * (wave + 0.7).cos())
                + out_of_wall * (0.5 * off * (wave + 2.0).cos())
        })
        .collect();
    let floor = NurbsCurve::new(
        3,
        wall.knots_v().to_vec(),
        wall.control_points()[1].clone(),
        wall.weights()[1].clone(),
    )
    .unwrap();
    let rod = make_cylinder(topo, ROD, HEIGHT).unwrap();
    let mut faces = solid_faces(topo, rod).unwrap();

    let top = topo.add_vertex(Vertex::new(rim[0], 1e-7));
    let foot = topo.add_vertex(Vertex::new(floor.evaluate(0.0), 1e-7));
    let rim = EdgeCurve::NurbsCurve(interpolate(&rim, 3).unwrap());
    let rim = topo.add_edge(Edge::new(top, top, rim));
    let seam = topo.add_edge(Edge::new(top, foot, EdgeCurve::Line));
    let floor = topo.add_edge(Edge::new(foot, foot, EdgeCurve::NurbsCurve(floor)));
    let mut wire = |edges: &[(EdgeId, bool)]| {
        let edges = edges.iter().map(|&(e, way)| OrientedEdge::new(e, way));
        topo.add_wire(Wire::new(edges.collect(), true).unwrap())
    };
    let opening = wire(&[(rim, true)]);
    let round = wire(&[(rim, false), (seam, true), (floor, true), (seam, false)]);
    let bottom = wire(&[(floor, false)]);

    let side = faces
        .iter()
        .copied()
        .find(|&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Cylinder(_)))
        .unwrap();
    topo.face_mut(side).unwrap().inner_wires_mut().push(opening);
    let (_, out) = on_rim(wall, 0.1);
    let along = wall.normal(0.5, 0.1 * PIECES as f64).unwrap().dot(out) > 0.0;
    let surface = FaceSurface::Nurbs(wall.clone());
    faces.push(topo.add_face(if along {
        Face::new(round, vec![], surface)
    } else {
        Face::new_reversed(round, vec![], surface)
    }));
    let plane = FaceSurface::Plane {
        normal: Vec3::new(-1.0, 0.0, 0.0),
        d: -FLOOR,
    };
    faces.push(topo.add_face(Face::new(bottom, vec![], plane)));
    let shell = topo.add_shell(Shell::new(faces).unwrap());
    (topo.add_solid(Solid::new(shell, vec![])), rim)
}

/// What a round of radius one takes for each unit of its radius squared, as
/// the radius goes to nothing: the corner less the arc in it, along the rim.
fn taken_when_small(wall: &NurbsSurface) -> f64 {
    let steps = 4000_u32;
    let at = |k: u32| on_rim(wall, f64::from(k % steps) / f64::from(steps));
    (0..steps)
        .map(|k| {
            let ((p, out_of_wall), (next, _)) = (at(k), at(k + 1));
            let out_of_rod = Vec3::new(p.x() / ROD, p.y() / ROD, 0.0);
            let turn = out_of_rod.dot(out_of_wall).acos();
            ((turn / 2.0).tan() - turn / 2.0) * (next - p).length()
        })
        .sum()
}

fn check(pose: &str) {
    for taper in [0.0, 5.0] {
        let small = taken_when_small(&wall(taper, 0.0));
        for turn in [0.0, 1.0, 1.6] {
            let wall = wall(taper, turn);
            // The whole is measured with its rim exact: a measure of a body
            // whose rim stands off its faces follows the rim.
            let mut exact = Topology::new();
            let (solid, _) = holed_rod(&mut exact, &wall, (200, 0.0, 1.0));
            let whole = solid_volume(&exact, solid, 1e-2).unwrap();
            for stored in [(200, 0.0, 1.0), (200, 2e-3, 1.0)] {
                let at = format!("{pose}, taper {taper}, seam at {turn}, stored {stored:?}");
                let mut topo = Topology::new();
                let (mut solid, rim) = holed_rod(&mut topo, &wall, stored);
                assert!(validate_solid(&topo, solid).unwrap().is_valid(), "{at}");
                let place = solid_edges(&topo, solid).unwrap();
                let place = place.iter().position(|&e| e == rim).unwrap();
                if pose == "mirrored" {
                    let (from, normal) = (Point3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
                    solid = mirror(&mut topo, solid, from, normal).unwrap();
                }
                if pose == "turned" {
                    let turn = Mat4::translation(30.0, -20.0, 5.0)
                        * Mat4::rotation_z(0.7)
                        * Mat4::rotation_x(1.1);
                    transform_solid(&mut topo, solid, &turn).unwrap();
                }
                let rim = solid_edges(&topo, solid).unwrap()[place];
                let taken = [1.0, 2.0].map(|r| {
                    let mut topo = topo.clone();
                    let made = fillet_v2(&mut topo, solid, &[rim], r)
                        .unwrap_or_else(|e| panic!("{at}, r {r}: {e}"));
                    assert!(made.failed.is_empty(), "{at}, r {r}: {:?}", made.failed);
                    let valid = validate_solid(&topo, made.solid).unwrap();
                    assert!(valid.is_valid(), "{at}, r {r}");
                    let faces = solid_faces(&topo, made.solid).unwrap().len();
                    assert_eq!(faces, 6, "{at}, r {r}");
                    whole - solid_volume(&topo, made.solid, 1e-2).unwrap()
                });
                // What is taken for each unit of `r * r` changes with `r` in
                // step, as the round's ball runs a little inside the rim:
                // the two radii give what it is at none.
                let per_square = 2.0 * taken[0] - taken[1] / 4.0;
                // Within what a rim and seam stored 2e-3 off move the measure.
                assert!(
                    (per_square - small).abs() <= 0.01 * small,
                    "{at}: took {per_square} for {small}"
                );
            }
        }
    }
}

/// A closed cubic of `pieces` pieces about `size` across, turning by `kink`
/// at its ends and smooth elsewhere, at the height `z`.
fn kinked(pieces: usize, size: (f64, f64), turn: f64, kink: f64, z: f64) -> Vec<Point3> {
    let guide: Vec<Vec3> = (0..pieces)
        .map(|k| {
            let angle = turn + TAU * k as f64 / pieces as f64;
            let swell = 1.0 + 0.06 * (3.0 * angle).cos();
            Vec3::new(
                size.0 * swell * angle.cos(),
                size.1 * swell * angle.sin(),
                z,
            )
        })
        .collect();
    let at = |k: usize| guide[k % pieces];
    let mut control = Vec::new();
    for k in 0..pieces {
        let (before, here, next) = (at(k + pieces - 1), at(k), at(k + 1));
        control.push((before + here * 4.0 + next) * (1.0 / 6.0));
        control.push((here * 2.0 + next) * (1.0 / 3.0));
        control.push((here + next * 2.0) * (1.0 / 3.0));
    }
    control.push(control[0]);
    let (first, last) = (control[0], control.len() - 1);
    for (k, part) in [(1, 0.5), (2, 0.25), (last - 1, -0.5), (last - 2, -0.25)] {
        let arm = control[k] - first;
        let (sin, cos) = (part * kink).sin_cos();
        control[k] = first
            + Vec3::new(
                arm.x() * cos - arm.y() * sin,
                arm.x() * sin + arm.y() * cos,
                arm.z(),
            );
    }
    control
        .into_iter()
        .map(|v| Point3::new(v.x(), v.y(), v.z()))
        .collect()
}

/// A blind hole in a block, its rim turning by more than a stored curve does
/// at its vertex: its round is sound, or it is refused.
#[test]
fn a_rim_with_a_corner_at_its_vertex() {
    for (pieces, size, turn, kink, points, r) in [
        (8, (13.8466, 14.4312), 2.897_72, -9.9e-3, 24, 1.4866),
        (16, (30.5399, 27.8599), 1.282_85, -2e-3, 200, 1.374_235),
    ] {
        let at = format!("kink {kink}, r {r}");
        let (top, foot) = (
            kinked(pieces, size, turn, kink, 12.0),
            kinked(pieces, size, turn, kink, 0.0),
        );
        let mut knots = vec![0.0; 4];
        for k in 1..=pieces {
            knots.extend([k as f64; 3]);
        }
        knots.push(pieces as f64);
        let ones = vec![1.0; top.len()];
        let exact = NurbsCurve::new(3, knots.clone(), top.clone(), ones.clone()).unwrap();
        let floor = NurbsCurve::new(3, knots.clone(), foot.clone(), ones).unwrap();
        let rows = top.iter().zip(&foot).map(|(&a, &b)| vec![a, b]).collect();
        let weights = vec![vec![1.0; 2]; top.len()];
        let wall = NurbsSurface::new(3, 1, knots, vec![0.0, 0.0, 1.0, 1.0], rows, weights).unwrap();
        let rim: Vec<Point3> = (0..=points)
            .map(|k| exact.evaluate(pieces as f64 * (k % points) as f64 / points as f64))
            .collect();

        let mut topo = Topology::new();
        let side = 80.0;
        let block = make_box(&mut topo, 2.0 * side, 2.0 * side, 14.0).unwrap();
        transform_solid(&mut topo, block, &Mat4::translation(-side, -side, -2.0)).unwrap();
        let mut faces = solid_faces(&topo, block).unwrap();
        let upper = topo.add_vertex(Vertex::new(top[0], 1e-7));
        let lower = topo.add_vertex(Vertex::new(foot[0], 1e-7));
        let rim = EdgeCurve::NurbsCurve(interpolate(&rim, 3).unwrap());
        let rim = topo.add_edge(Edge::new(upper, upper, rim));
        let seam = topo.add_edge(Edge::new(upper, lower, EdgeCurve::Line));
        let floor = topo.add_edge(Edge::new(lower, lower, EdgeCurve::NurbsCurve(floor)));
        let (on, normal) = (wall.evaluate(0.4, 0.5), wall.normal(0.4, 0.5).unwrap());
        let outward = normal.dot(Vec3::new(on.x(), on.y(), 0.0)) > 0.0;
        let mut wire = |edges: &[(EdgeId, bool)]| {
            let edges = edges.iter().map(|&(e, way)| OrientedEdge::new(e, way));
            topo.add_wire(Wire::new(edges.collect(), true).unwrap())
        };
        let opening = wire(&[(rim, false)]);
        let round = if outward {
            wire(&[(seam, true), (floor, true), (seam, false), (rim, false)])
        } else {
            wire(&[(rim, true), (seam, true), (floor, false), (seam, false)])
        };
        let bottom = wire(&[(floor, true)]);
        let lid = faces
            .iter()
            .copied()
            .find(|&f| {
                matches!(topo.face(f).unwrap().surface(),
                    FaceSurface::Plane { normal, .. } if normal.z() > 0.9)
            })
            .unwrap();
        topo.face_mut(lid).unwrap().inner_wires_mut().push(opening);
        let surface = FaceSurface::Nurbs(wall);
        faces.push(topo.add_face(if outward {
            Face::new_reversed(round, vec![], surface)
        } else {
            Face::new(round, vec![], surface)
        }));
        let plane = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        };
        faces.push(topo.add_face(Face::new(bottom, vec![], plane)));
        let shell = topo.add_shell(Shell::new(faces).unwrap());
        let solid = topo.add_solid(Solid::new(shell, vec![]));
        assert!(validate_solid(&topo, solid).unwrap().is_valid(), "{at}");

        let Ok(made) = fillet_v2(&mut topo, solid, &[rim], r) else {
            continue;
        };
        if made.failed.is_empty() {
            let valid = validate_solid(&topo, made.solid).unwrap();
            assert!(valid.is_valid(), "{at}");
            let mesh = tessellate_solid(&topo, made.solid, 0.02).unwrap();
            assert!(is_watertight(&mesh), "{at}: open mesh");
        }
    }
}

#[test]
fn as_built() {
    check("as built");
}

#[test]
fn turned() {
    check("turned");
}

#[test]
fn mirrored() {
    check("mirrored");
}
