//! A barrel whose wall is one B-spline face closed round its axis, with a
//! ball over its end. The wall's seam bends with the wall, and the ball's
//! section, in pieces where the ball's own edges cross it, winds the wall.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use brepkit_math::curves::Circle3D;
use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::make_sphere;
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

const LENGTH: f64 = 30.0;
const BALL: f64 = 15.0;
/// The poles of the wall's radius along the axis.
const RADII: [f64; 3] = [10.0, 16.0, 8.0];

/// The wall's radius at the height `z`.
fn radius(z: f64) -> f64 {
    let t = z / LENGTH;
    let s = 1.0 - t;
    s * s * RADII[0] + 2.0 * s * t * RADII[1] + t * t * RADII[2]
}

/// The barrel's volume, and the part of it inside the ball about its foot,
/// by Simpson's rule on its discs.
fn volumes() -> (f64, f64) {
    const STEPS: u32 = 200_000;
    let h = LENGTH / f64::from(STEPS);
    let (mut whole, mut shared) = (0.0, 0.0);
    for k in 0..=STEPS {
        let z = h * f64::from(k);
        let w = if k == 0 || k == STEPS {
            1.0
        } else if k % 2 == 1 {
            4.0
        } else {
            2.0
        };
        let disc = radius(z).powi(2);
        whole += w * disc;
        shared += w * disc.min(BALL.mul_add(BALL, -(z * z)).max(0.0));
    }
    (whole * PI * h / 3.0, shared * PI * h / 3.0)
}

/// The barrel on the axis `z`, its foot at the origin.
fn barrel(topo: &mut Topology) -> SolidId {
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
    let heights = [0.0, 0.5 * LENGTH, LENGTH];
    let poles: Vec<Vec<Point3>> = round
        .iter()
        .map(|&(x, y)| {
            RADII
                .iter()
                .zip(heights)
                .map(|(r, z)| Point3::new(r * x, r * y, z))
                .collect()
        })
        .collect();
    let weights = (0..round.len())
        .map(|k| vec![if k % 2 == 0 { 1.0 } else { FRAC_1_SQRT_2 }; 3])
        .collect();
    let along = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let seam = NurbsCurve::new(2, along.clone(), poles[0].clone(), vec![1.0; 3]).unwrap();
    let knots = vec![
        0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
    ];
    let wall = NurbsSurface::new(2, 2, knots, along, poles, weights).unwrap();

    let up = Vec3::new(0.0, 0.0, 1.0);
    let mut rim = |z: f64| {
        let centre = Point3::new(0.0, 0.0, z);
        let circle = Circle3D::with_axes(
            centre,
            up,
            radius(z),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        )
        .unwrap();
        let v = topo.add_vertex(Vertex::new(Point3::new(radius(z), 0.0, z), 1e-7));
        (v, topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(circle))))
    };
    let (a, bottom) = rim(0.0);
    let (b, top) = rim(LENGTH);
    let seam = topo.add_edge(Edge::new(a, b, EdgeCurve::NurbsCurve(seam)));
    let mut face = |edges: &[(EdgeId, bool)], surface: FaceSurface| {
        let edges = edges
            .iter()
            .map(|&(e, forward)| OrientedEdge::new(e, forward))
            .collect();
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        topo.add_face(Face::new(wire, vec![], surface))
    };
    let side = [(bottom, true), (seam, true), (top, false), (seam, false)];
    let faces = vec![
        face(&side, FaceSurface::Nurbs(wall)),
        face(
            &[(bottom, false)],
            FaceSurface::Plane {
                normal: -up,
                d: 0.0,
            },
        ),
        face(
            &[(top, true)],
            FaceSurface::Plane {
                normal: up,
                d: LENGTH,
            },
        ),
    ];
    let shell = topo.add_shell(Shell::new(faces).unwrap());
    topo.add_solid(Solid::new(shell, vec![]))
}

#[test]
fn a_ball_over_the_end_of_a_swelling_spline_wall() {
    let (whole, shared) = volumes();
    let ball = 4.0 / 3.0 * PI * BALL.powi(3);
    let exact = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    let turned = Mat4::translation(7.0, -3.0, 11.0) * Mat4::rotation_x(0.6) * Mat4::rotation_z(1.1);
    let poses = [
        Mat4::identity(),
        turned,
        turned * Mat4::scale(-1.0, 1.0, 1.0),
    ];
    for (pose, m) in poses.iter().enumerate() {
        for (tip, lean) in [(0.5 * PI, 0.3), (1.1, 0.8)] {
            for (op, known) in [
                (BooleanOp::Fuse, whole + ball - shared),
                (BooleanOp::Cut, whole - shared),
                (BooleanOp::Intersect, shared),
            ] {
                let name = format!("pose {pose}, ball turned {tip:.2} and {lean}, {op:?}");
                let mut topo = Topology::new();
                let part = barrel(&mut topo);
                let tool = make_sphere(&mut topo, BALL, 32).unwrap();
                let turn = Mat4::rotation_z(lean) * Mat4::rotation_x(tip);
                transform_solid(&mut topo, tool, &turn).unwrap();
                transform_solid(&mut topo, part, m).unwrap();
                transform_solid(&mut topo, tool, m).unwrap();
                let result = boolean_with_options(&mut topo, op, part, tool, exact)
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                let report = validate_solid(&topo, result).unwrap();
                assert!(report.is_valid(), "{name}: {report:?}");
                for f in solid_faces(&topo, result).unwrap() {
                    let face = topo.face(f).unwrap();
                    if !matches!(face.surface(), FaceSurface::Nurbs(_)) {
                        continue;
                    }
                    for oe in topo.wire(face.outer_wire()).unwrap().edges() {
                        let edge = topo.edge(oe.edge()).unwrap();
                        let (a, b) = (
                            topo.vertex(edge.start()).unwrap().point(),
                            topo.vertex(edge.end()).unwrap().point(),
                        );
                        let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
                        let p = edge.curve().evaluate_with_endpoints(0.5 * (t0 + t1), a, b);
                        let (u, v) = face.surface().project_point(p).unwrap();
                        let off = (face.surface().evaluate(u, v).unwrap() - p).length();
                        let held = edge.tolerance().unwrap_or(0.0).max(1e-4);
                        assert!(off < held, "{name}: an edge of the wall lies {off} off it");
                    }
                }
                let volume = solid_volume(&topo, result, 0.01).unwrap();
                assert!(
                    (volume - known).abs() < 1e-5 * known,
                    "{name}: volume {volume}, not {known}"
                );
                let mesh = tessellate_solid(&topo, result, 0.05).unwrap();
                assert!(is_watertight(&mesh), "{name}");
            }
        }
    }
}
