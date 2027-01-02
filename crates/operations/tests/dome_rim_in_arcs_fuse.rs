//! A dome whose wall is one closed B-spline face, its seam run from the rim to
//! the pole and back, with the rim stored as several arcs, and a block fused
//! into the disc under it. The block never touches the wall, which has to come
//! through as it was. Its seam read as an out-and-back spur unless the rim was
//! one closed edge, and was dropped: the wall was left bounded by its rim
//! alone, which does not say which side of it the face is.
//!
//! The wall is the quadratic profile (R, 0), (R, H), (0, H) turned about z:
//! r = R (1 - t^2), z = H (2t - t^2), which holds 11/15 pi R^2 H.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::HashMap;
use std::f64::consts::{FRAC_1_SQRT_2, PI, TAU};

use brepkit_math::curves::Circle3D;
use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::make_box;
use brepkit_operations::transform::transform_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const R: f64 = 10.0;
const H: f64 = 10.0;

/// The profile's radius and height at its three control points.
const PROFILE: [(f64, f64); 3] = [(R, 0.0), (R, H), (0.0, H)];

fn wall() -> NurbsSurface {
    let s = FRAC_1_SQRT_2;
    let circle = [
        (1.0, 0.0, 1.0),
        (1.0, 1.0, s),
        (0.0, 1.0, 1.0),
        (-1.0, 1.0, s),
        (-1.0, 0.0, 1.0),
        (-1.0, -1.0, s),
        (0.0, -1.0, 1.0),
        (1.0, -1.0, s),
        (1.0, 0.0, 1.0),
    ];
    let points = circle
        .iter()
        .map(|&(x, y, _)| {
            PROFILE
                .iter()
                .map(|&(r, z)| Point3::new(x * r, y * r, z))
                .collect()
        })
        .collect();
    let weights = circle.iter().map(|&(_, _, w)| vec![w; 3]).collect();
    NurbsSurface::new(
        2,
        2,
        vec![
            0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
        ],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        points,
        weights,
    )
    .unwrap()
}

/// The dome on its disc, its rim stored as `pieces` arcs.
fn dome(topo: &mut Topology, pieces: usize) -> SolidId {
    let pole = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, H), 1e-7));
    let feet: Vec<_> = (0..pieces)
        .map(|i| {
            let (y, x) = (TAU * i as f64 / pieces as f64).sin_cos();
            topo.add_vertex(Vertex::new(Point3::new(R * x, R * y, 0.0), 1e-7))
        })
        .collect();
    let profile = NurbsCurve::new(
        2,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        PROFILE
            .iter()
            .map(|&(r, z)| Point3::new(r, 0.0, z))
            .collect(),
        vec![1.0; 3],
    )
    .unwrap();
    let seam = topo.add_edge(Edge::new(feet[0], pole, EdgeCurve::NurbsCurve(profile)));
    let circle = Circle3D::new_with_ref(
        Point3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        R,
        Vec3::new(1.0, 0.0, 0.0),
    )
    .unwrap();
    let rim: Vec<_> = (0..pieces)
        .map(|i| {
            let (a, b) = (feet[i], feet[(i + 1) % pieces]);
            topo.add_edge(Edge::new(a, b, EdgeCurve::Circle(circle.clone())))
        })
        .collect();
    let mut loop_up: Vec<_> = rim.iter().map(|&e| OrientedEdge::new(e, true)).collect();
    loop_up.push(OrientedEdge::new(seam, true));
    loop_up.push(OrientedEdge::new(seam, false));
    let loop_down: Vec<_> = rim
        .iter()
        .rev()
        .map(|&e| OrientedEdge::new(e, false))
        .collect();
    let wall_wire = topo.add_wire(Wire::new(loop_up, true).unwrap());
    let disc_wire = topo.add_wire(Wire::new(loop_down, true).unwrap());
    let wall = topo.add_face(Face::new(wall_wire, vec![], FaceSurface::Nurbs(wall())));
    let disc = topo.add_face(Face::new(
        disc_wire,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, -1.0),
            d: 0.0,
        },
    ));
    let shell = topo.add_shell(Shell::new(vec![wall, disc]).unwrap());
    topo.add_solid(Solid::new(shell, Vec::new()))
}

/// How many edges the outer wire of the solid's one B-spline face runs along
/// both ways.
fn seams_of_the_wall(topo: &Topology, solid: SolidId) -> usize {
    let walls: Vec<_> = solid_faces(topo, solid)
        .unwrap()
        .into_iter()
        .filter(|&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Nurbs(_)))
        .collect();
    assert_eq!(walls.len(), 1, "the wall is one face");
    let wire = topo
        .wire(topo.face(walls[0]).unwrap().outer_wire())
        .unwrap();
    let mut uses: HashMap<usize, usize> = HashMap::new();
    for oe in wire.edges() {
        *uses.entry(oe.edge().index()).or_default() += 1;
    }
    uses.values().filter(|&&n| n == 2).count()
}

#[test]
fn a_dome_keeps_its_seam_whatever_its_rim_is_stored_as() {
    let poses = [
        ("as built", Mat4::identity()),
        (
            "turned",
            Mat4::rotation_z(0.7) * Mat4::rotation_x(0.4) * Mat4::translation(3.0, -2.0, 5.0),
        ),
        ("mirrored", Mat4::scale(-1.0, 1.0, 1.0)),
    ];
    for pieces in [1, 2, 3, 5] {
        for (pose, matrix) in &poses {
            let mut topo = Topology::new();
            let part = dome(&mut topo, pieces);
            // 6 x 6, from 5 under the disc to 1 inside the dome.
            let block = make_box(&mut topo, 6.0, 6.0, 6.0).unwrap();
            transform_solid(&mut topo, block, &Mat4::translation(-3.0, -3.0, -5.0)).unwrap();
            for solid in [part, block] {
                transform_solid(&mut topo, solid, matrix).unwrap();
            }
            assert_eq!(seams_of_the_wall(&topo, part), 1);
            let options = BooleanOptions {
                mesh_fallback: false,
                ..BooleanOptions::default()
            };
            let fused =
                boolean_with_options(&mut topo, BooleanOp::Fuse, part, block, options).unwrap();
            assert_eq!(
                seams_of_the_wall(&topo, fused),
                1,
                "rim in {pieces}, {pose}: the wall's seam"
            );
            let expected = (11.0 / 15.0 * PI * R * R).mul_add(H, 6.0 * 6.0 * 5.0);
            let volume = solid_volume(&topo, fused, 0.01).unwrap();
            assert!(
                (volume - expected).abs() < 1e-3 * expected,
                "rim in {pieces}, {pose}: volume {volume}, closed form {expected}"
            );
        }
    }
}
