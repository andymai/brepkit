//! A pin fused into the hollow round end of a bar, filling it: half of the
//! pin's rim runs along the edge the bar's cap ends on, and the other half
//! lies off the cap. The whole rim was taken as a section of the cap, which
//! then covered the hollow twice over, and the result was not valid.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::{FRAC_PI_2, PI};

use brepkit_math::curves::Circle3D;
use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::primitives::make_cylinder;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const LENGTH: f64 = 20.0;
const RADIUS: f64 = 2.5;
const HEIGHT: f64 = 3.0;

/// A bar along x, `half` wide either side of it, hollowed at its far end by
/// half a turn of the pin. At `half == RADIUS` the hollow meets the sides at
/// a tangent.
fn bar(topo: &mut Topology, half: f64) -> SolidId {
    let up = Vec3::new(0.0, 0.0, 1.0);
    let mut corners = vec![
        (LENGTH, RADIUS),
        (0.0, half),
        (0.0, -half),
        (LENGTH, -RADIUS),
    ];
    if half > RADIUS {
        corners.insert(1, (LENGTH, half));
        corners.insert(4, (LENGTH, -half));
    }
    let v: Vec<_> = corners
        .iter()
        .map(|&(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), 1e-7)))
        .collect();
    let mut edges: Vec<_> = v
        .windows(2)
        .map(|w| OrientedEdge::new(topo.add_edge(Edge::new(w[0], w[1], EdgeCurve::Line)), true))
        .collect();
    // From the upper corner round through the bar to the lower one.
    let center = Point3::new(LENGTH, 0.0, 0.0);
    let hollow = Circle3D::new(center, up, RADIUS).unwrap();
    let arc = Edge::new(v[0], v[v.len() - 1], EdgeCurve::Circle(hollow));
    edges.push(OrientedEdge::new(topo.add_edge(arc), false));
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let plane = FaceSurface::Plane { normal: up, d: 0.0 };
    let face = topo.add_face(Face::new(wire, vec![], plane));
    extrude(topo, face, up, HEIGHT).unwrap()
}

/// Fuses a pin `tall` high, its seam turned by `turn`, into the bar's end, as
/// built, and then turned through `angles` angles far from the origin, every
/// other one mirrored. Where the bar's sides touch the pin's rim, the last
/// digits say whether they read as crossing it, so each angle counts.
fn check(half: f64, tall: f64, turn: f64, faces: usize, angles: u32) {
    for pose in 0..=angles {
        let name = format!("half {half}, tall {tall}, turn {turn:.3}, pose {pose}");
        let mut topo = Topology::new();
        let mut a = bar(&mut topo, half);
        let mut b = make_cylinder(&mut topo, RADIUS, tall).unwrap();
        let place = Mat4::translation(LENGTH, 0.0, 0.0) * Mat4::rotation_z(turn);
        transform_solid(&mut topo, b, &place).unwrap();
        if pose > 0 {
            let angle = 0.21 * f64::from(pose);
            let away = Mat4::translation(250.0, -75.0, 1.0) * Mat4::rotation_z(angle);
            transform_solid(&mut topo, a, &away).unwrap();
            transform_solid(&mut topo, b, &away).unwrap();
        }
        if pose % 2 == 1 {
            let origin = Point3::new(1.0, 2.0, 3.0);
            let normal = Vec3::new(0.3, -0.5, 0.8);
            a = mirror(&mut topo, a, origin, normal).unwrap();
            b = mirror(&mut topo, b, origin, normal).unwrap();
        }
        let half_disc = FRAC_PI_2 * RADIUS * RADIUS;
        let bar_volume = (2.0 * half * LENGTH - half_disc) * HEIGHT;
        let measured = solid_volume(&topo, a, 0.01).unwrap();
        assert!(
            (measured - bar_volume).abs() < 1e-6,
            "{name}: bar {measured}"
        );

        let options = BooleanOptions {
            mesh_fallback: false,
            ..BooleanOptions::default()
        };
        let fused = boolean_with_options(&mut topo, BooleanOp::Fuse, a, b, options)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let report = validate_solid(&topo, fused).unwrap();
        assert!(report.is_valid(), "{name}: {:?}", report.issues);
        let volume = solid_volume(&topo, fused, 0.01).unwrap();
        let exact = bar_volume + PI * RADIUS * RADIUS * tall;
        assert!(
            (volume - exact).abs() < 1e-6,
            "{name}: {volume} for {exact}"
        );
        assert_eq!(solid_faces(&topo, fused).unwrap().len(), faces, "{name}");
        let mesh = tessellate_solid(&topo, fused, 0.05).unwrap();
        assert!(is_watertight(&mesh), "{name}: open mesh");
    }
}

/// The pin's seam on one of the hollow's two corners, as a file writes it.
#[test]
fn the_pin_s_seam_on_a_corner() {
    check(RADIUS, HEIGHT, FRAC_PI_2, 6, 30);
    check(RADIUS, HEIGHT, -FRAC_PI_2, 6, 30);
}

/// The seam inside the hollow, and out on the free half of the pin.
#[test]
fn the_pin_s_seam_off_the_corners() {
    for turn in [0.0, 0.9, 2.4, PI, -2.4] {
        check(RADIUS, HEIGHT, turn, 6, 30);
    }
}

/// A bar wider than the hollow, whose corners stand square to its end.
#[test]
fn a_bar_wider_than_the_pin() {
    for turn in [FRAC_PI_2, -FRAC_PI_2, 0.0, 0.9, PI] {
        check(4.0, HEIGHT, turn, 8, 4);
    }
}

/// A pin standing up past the bar: its wall is whole above the bar's cap.
#[test]
fn a_pin_taller_than_the_bar() {
    for turn in [FRAC_PI_2, 0.0, 0.9, PI] {
        check(RADIUS, 5.0, turn, 7, 30);
        check(4.0, 5.0, turn, 9, 4);
    }
}
