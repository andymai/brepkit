//! A ball of four B-spline quarters fused over the pole of a dome whose wall
//! is one B-spline face, closed round the axis and run together to its pole.
//! The ball cuts the wall along one ring, in four quarter arcs, which parts
//! it into the cap round the pole, inside the ball, and the band down to the
//! rim.
//!
//! With the wall's parameter round the axis stored second, every section was
//! dropped as off the face, and the fuse came back as the two solids as they
//! were, counted whole. With it stored first and the rim in pieces, the cut
//! wall ran the wrong way round.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI};

use brepkit_math::curves::{Circle3D, Ellipse3D};
use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const S: f64 = FRAC_1_SQRT_2;
/// The dome's radius, its height, and the ball's radius and centre height.
const WIDE: f64 = 10.0;
const HIGH: f64 = 14.0;
const BALL: f64 = 5.0;
const CENTRE: f64 = 15.0;

/// Quarter turns as the points and weights of a rational quadratic circle.
fn round(quarters: usize) -> Vec<(f64, f64, f64)> {
    let turn = [
        (1.0, 0.0, 1.0),
        (1.0, 1.0, S),
        (0.0, 1.0, 1.0),
        (-1.0, 1.0, S),
        (-1.0, 0.0, 1.0),
        (-1.0, -1.0, S),
        (0.0, -1.0, 1.0),
        (1.0, -1.0, S),
        (1.0, 0.0, 1.0),
    ];
    turn[..=2 * quarters].to_vec()
}

/// The knots of `round(quarters)`.
fn knots(quarters: usize) -> Vec<f64> {
    let mut knots = vec![0.0; 3];
    for k in 1..quarters {
        knots.extend([k as f64; 2]);
    }
    knots.extend([quarters as f64; 3]);
    knots
}

/// A profile (radius, height, weight) turned about z through `quarters`.
/// Its `u` runs round the axis, or its `v` where `swapped`.
fn turned(profile: &[(f64, f64, f64)], quarters: usize, swapped: bool) -> NurbsSurface {
    let ring = round(quarters);
    let at = |&(x, y, w): &(f64, f64, f64), &(r, z, p): &(f64, f64, f64)| {
        (Point3::new(x * r, y * r, z), w * p)
    };
    let net: Vec<Vec<(Point3, f64)>> = if swapped {
        profile
            .iter()
            .map(|p| ring.iter().map(|c| at(c, p)).collect())
            .collect()
    } else {
        ring.iter()
            .map(|c| profile.iter().map(|p| at(c, p)).collect())
            .collect()
    };
    let (round_knots, up_knots) = (knots(quarters), knots(profile.len() / 2));
    let (u, v) = if swapped {
        (up_knots, round_knots)
    } else {
        (round_knots, up_knots)
    };
    let points = net
        .iter()
        .map(|r| r.iter().map(|q| q.0).collect())
        .collect();
    let weights = net
        .iter()
        .map(|r| r.iter().map(|q| q.1).collect())
        .collect();
    NurbsSurface::new(2, 2, u, v, points, weights).unwrap()
}

/// A face of `surface`, its loop counterclockwise seen from outside. With
/// the parameters `swapped` the surface's normal points in: the face is
/// reversed and its loop runs the other way.
fn face(
    topo: &mut Topology,
    surface: NurbsSurface,
    mut edges: Vec<OrientedEdge>,
    swapped: bool,
) -> brepkit_topology::face::FaceId {
    if swapped {
        edges = edges
            .iter()
            .rev()
            .map(|e| OrientedEdge::new(e.edge(), !e.is_forward()))
            .collect();
    }
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    topo.add_face(if swapped {
        Face::new_reversed(wire, vec![], FaceSurface::Nurbs(surface))
    } else {
        Face::new(wire, vec![], FaceSurface::Nurbs(surface))
    })
}

/// How a dome is stored.
#[derive(Clone, Copy, Debug)]
struct Stored {
    /// The wall's `v` runs round the axis, not its `u`.
    swapped: bool,
    /// The seam is an ellipse's arc, not a B-spline.
    ellipse: bool,
    /// The seam is stored from the pole down, not from the rim up.
    down: bool,
    /// How many arcs the rim is in.
    rim: usize,
}

/// The upper half of an ellipsoid on its disc.
fn dome(topo: &mut Topology, stored: Stored) -> SolidId {
    let mut vertex = |x: f64, z: f64| topo.add_vertex(Vertex::new(Point3::new(x, 0.0, z), 1e-7));
    let pole = vertex(0.0, HIGH);
    let feet: Vec<_> = [WIDE, -WIDE][..stored.rim]
        .iter()
        .map(|&x| vertex(x, 0.0))
        .collect();
    let profile = [(WIDE, 0.0, 1.0), (WIDE, HIGH, S), (0.0, HIGH, 1.0)];
    let (x, z) = (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0));
    let centre = Point3::new(0.0, 0.0, 0.0);
    let curve = if stored.ellipse {
        // Counterclockwise from the rim (+x) to the pole (+z), or back.
        let y = if stored.down { 1.0 } else { -1.0 };
        let across = if stored.down { -x } else { x };
        EdgeCurve::Ellipse(
            Ellipse3D::with_axes(centre, Vec3::new(0.0, y, 0.0), HIGH, WIDE, z, -across).unwrap(),
        )
    } else {
        let mut run = profile.to_vec();
        if stored.down {
            run.reverse();
        }
        EdgeCurve::NurbsCurve(
            NurbsCurve::new(
                2,
                knots(1),
                run.iter()
                    .map(|&(r, z, _)| Point3::new(r, 0.0, z))
                    .collect(),
                run.iter().map(|&(_, _, w)| w).collect(),
            )
            .unwrap(),
        )
    };
    let seam = topo.add_edge(if stored.down {
        Edge::new(pole, feet[0], curve)
    } else {
        Edge::new(feet[0], pole, curve)
    });
    let circle = Circle3D::new_with_ref(centre, z, WIDE, x).unwrap();
    let rim: Vec<_> = (0..stored.rim)
        .map(|i| {
            topo.add_edge(Edge::new(
                feet[i],
                feet[(i + 1) % stored.rim],
                EdgeCurve::Circle(circle.clone()),
            ))
        })
        .collect();
    let mut up: Vec<_> = rim.iter().map(|&e| OrientedEdge::new(e, true)).collect();
    up.push(OrientedEdge::new(seam, !stored.down));
    up.push(OrientedEdge::new(seam, stored.down));
    let wall = face(
        topo,
        turned(&profile, 4, stored.swapped),
        up,
        stored.swapped,
    );
    let under: Vec<_> = rim
        .iter()
        .rev()
        .map(|&e| OrientedEdge::new(e, false))
        .collect();
    let under = topo.add_wire(Wire::new(under, true).unwrap());
    let disc = topo.add_face(Face::new(
        under,
        vec![],
        FaceSurface::Plane { normal: -z, d: 0.0 },
    ));
    let shell = topo.add_shell(Shell::new(vec![wall, disc]).unwrap());
    topo.add_solid(Solid::new(shell, vec![]))
}

/// The ball as four quarters between meridians, its poles on the axis.
fn ball(topo: &mut Topology) -> SolidId {
    let profile = [
        (0.0, CENTRE - BALL, 1.0),
        (BALL, CENTRE - BALL, S),
        (BALL, CENTRE, 1.0),
        (BALL, CENTRE + BALL, S),
        (0.0, CENTRE + BALL, 1.0),
    ];
    let south = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, CENTRE - BALL), 1e-7));
    let north = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, CENTRE + BALL), 1e-7));
    let meridians: Vec<_> = (0..4)
        .map(|k| {
            let (y, x) = (FRAC_PI_2 * f64::from(k)).sin_cos();
            let circle = Circle3D::new_with_ref(
                Point3::new(0.0, 0.0, CENTRE),
                Vec3::new(y, -x, 0.0),
                BALL,
                Vec3::new(0.0, 0.0, -1.0),
            )
            .unwrap();
            topo.add_edge(Edge::new(south, north, EdgeCurve::Circle(circle)))
        })
        .collect();
    let faces = (0..4)
        .map(|k| {
            let quarter = turned(&profile, 1, false);
            let turn = Mat4::rotation_z(FRAC_PI_2 * k as f64);
            let points = quarter
                .control_points()
                .iter()
                .map(|r| r.iter().map(|&p| turn.mul_point(p)).collect())
                .collect();
            let quarter = NurbsSurface::new(
                2,
                2,
                quarter.knots_u().to_vec(),
                quarter.knots_v().to_vec(),
                points,
                quarter.weights().to_vec(),
            )
            .unwrap();
            let sides = vec![
                OrientedEdge::new(meridians[(k + 1) % 4], true),
                OrientedEdge::new(meridians[k], false),
            ];
            face(topo, quarter, sides, false)
        })
        .collect();
    let shell = topo.add_shell(Shell::new(faces).unwrap());
    topo.add_solid(Solid::new(shell, vec![]))
}

/// What the dome and the ball share: discs about the axis, each the smaller
/// of the two solids' there.
fn shared() -> f64 {
    let steps = 200_000;
    let (lo, hi) = (CENTRE - BALL, HIGH);
    let step = (hi - lo) / f64::from(steps);
    (0..steps)
        .map(|k| {
            let z = (f64::from(k) + 0.5).mul_add(step, lo);
            let dome = WIDE * WIDE * (1.0 - (z / HIGH).powi(2));
            let ball = BALL.mul_add(BALL, -(z - CENTRE).powi(2));
            PI * dome.min(ball) * step
        })
        .sum()
}

/// The ball over the dome's pole, fused, cut and shared, for each way the seam
/// and the rim are stored.
fn check(swapped: bool, ellipse: bool) {
    let poses = [
        ("as built", Mat4::identity()),
        (
            "turned",
            Mat4::rotation_z(0.7) * Mat4::rotation_x(0.4) * Mat4::translation(3.0, -2.0, 5.0),
        ),
        ("mirrored", Mat4::scale(-1.0, 1.0, 1.0)),
    ];
    let half = 2.0 / 3.0 * PI * WIDE * WIDE * HIGH;
    let whole = 4.0 / 3.0 * PI * BALL.powi(3);
    let mut wrong = Vec::new();
    for (down, rim) in [(false, 1), (false, 2), (true, 1), (true, 2)] {
        let stored = Stored {
            swapped,
            ellipse,
            down,
            rim,
        };
        for (pose, matrix) in &poses {
            for (op, expected) in [
                (BooleanOp::Fuse, half + whole - shared()),
                (BooleanOp::Cut, half - shared()),
                (BooleanOp::Intersect, shared()),
            ] {
                // Each boolean takes seconds: cut and shared as built alone.
                if op != BooleanOp::Fuse && *pose != "as built" {
                    continue;
                }
                let mut topo = Topology::new();
                let part = dome(&mut topo, stored);
                let tool = ball(&mut topo);
                for (solid, volume) in [(part, half), (tool, whole)] {
                    transform_solid(&mut topo, solid, matrix).unwrap();
                    if op != BooleanOp::Fuse {
                        continue;
                    }
                    let report = validate_solid(&topo, solid).unwrap();
                    assert!(report.is_valid(), "{stored:?}: {:?}", report.issues);
                    let held = solid_volume(&topo, solid, 0.1).unwrap();
                    assert!((held - volume).abs() < 1e-3 * volume, "{stored:?}: {held}");
                }
                let options = BooleanOptions {
                    mesh_fallback: false,
                    ..BooleanOptions::default()
                };
                match boolean_with_options(&mut topo, op, part, tool, options) {
                    Err(e) => wrong.push(format!("{stored:?} {pose} {op:?}: {e}")),
                    Ok(result) => {
                        let volume = solid_volume(&topo, result, 0.1).unwrap();
                        let report = validate_solid(&topo, result).unwrap();
                        if !report.is_valid() || (volume - expected).abs() > 1e-4 * expected {
                            wrong.push(format!(
                                "{stored:?} {pose} {op:?}: volume {volume}, closed form \
                                 {expected}, {:?}",
                                report.issues
                            ));
                        }
                    }
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

#[test]
fn a_wall_closed_in_u_with_a_spline_seam() {
    check(false, false);
}

#[test]
fn a_wall_closed_in_u_with_an_ellipse_seam() {
    check(false, true);
}

#[test]
fn a_wall_closed_in_v_with_a_spline_seam() {
    check(true, false);
}

#[test]
fn a_wall_closed_in_v_with_an_ellipse_seam() {
    check(true, true);
}
