//! Tubes and shells whose two rims make a ring on a face of the other solid:
//! on a round wall, where the bore touches the tube's outside or the tube is
//! foil, and on a tilted plane across a shell of foil. The inner rim is a
//! hole of the ring at any gap between the two.

#![allow(clippy::unwrap_used, clippy::panic)]

use std::f64::consts::{FRAC_PI_2, PI};

use brepkit_math::mat::Mat4;
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cone, make_cylinder, make_torus};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::solid::SolidId;

fn exact(topo: &mut Topology, op: BooleanOp, a: SolidId, b: SolidId, what: &str) -> SolidId {
    let options = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    boolean_with_options(topo, op, a, b, options).unwrap_or_else(|e| panic!("{what}: {e}"))
}

fn volume(topo: &Topology, solid: SolidId) -> f64 {
    solid_volume(topo, solid, 1e-5).unwrap()
}

/// Cut, join and intersect `body` with `tool`, of which `common` lies in it.
fn assert_each(
    topo: &mut Topology,
    (body, tool): (SolidId, SolidId),
    common: f64,
    faces: [usize; 3],
    what: &str,
) {
    let (whole, added) = (volume(topo, body), volume(topo, tool));
    let volumes = [whole - common, whole + added - common, common];
    let ops = [BooleanOp::Cut, BooleanOp::Fuse, BooleanOp::Intersect];
    for ((op, want), faces) in ops.into_iter().zip(volumes).zip(faces) {
        let what = format!("{what}, {op:?}");
        let made = exact(topo, op, body, tool, &what);
        let report = validate_solid(topo, made).unwrap();
        assert!(report.is_valid(), "{what}: {report:?}");
        assert_eq!(solid_faces(topo, made).unwrap().len(), faces, "{what}");
        let got = volume(topo, made);
        let within = 1e-8 * want.max(1000.0);
        assert!((got - want).abs() < within, "{what}: {got} for {want}");
    }
}

/// A rod about a line along x at `(y, z)`, its rims from an angle of `turn`.
fn rod(
    topo: &mut Topology,
    r: f64,
    (y, z): (f64, f64),
    (x0, x1): (f64, f64),
    turn: f64,
) -> SolidId {
    let rod = make_cylinder(topo, r, x1 - x0).unwrap();
    let place = Mat4::translation(x0, y, z) * Mat4::rotation_y(FRAC_PI_2) * Mat4::rotation_z(turn);
    transform_solid(topo, rod, &place).unwrap();
    rod
}

#[test]
fn a_bore_that_touches_its_tubes_outside_goes_through_a_wall() {
    for conical in [false, true] {
        for at in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.6, 0.8), (0.6, -0.8)] {
            let what = format!("conical {conical}, touching toward {at:?}");
            let mut topo = Topology::new();
            let body = if conical {
                make_cone(&mut topo, 11.0, 9.0, 40.0).unwrap()
            } else {
                make_cylinder(&mut topo, 10.0, 40.0).unwrap()
            };
            transform_solid(&mut topo, body, &Mat4::rotation_z(PI)).unwrap();
            let mut inside = |r: f64, at: (f64, f64)| {
                let rod = rod(&mut topo, r, at, (5.0, 14.0), 0.0);
                let part = exact(&mut topo, BooleanOp::Intersect, body, rod, &what);
                (rod, volume(&topo, part))
            };
            let bore_at = (at.0, 20.0 + at.1);
            let ((outside, outer), (_, inner)) = (inside(3.0, (0.0, 20.0)), inside(2.0, bore_at));
            let bore = rod(&mut topo, 2.0, bore_at, (4.0, 15.0), 0.0);
            let tube = exact(&mut topo, BooleanOp::Cut, outside, bore, &what);
            assert_each(&mut topo, (body, tube), outer - inner, [7, 7, 4], &what);
        }
    }
}

#[test]
fn a_tube_of_foil_goes_into_a_wall() {
    for wall in [0.03, 0.001] {
        for turn in [0.0, 0.05] {
            let what = format!("foil of {wall}, bore turned by {turn}");
            let mut topo = Topology::new();
            let body = make_cylinder(&mut topo, 50.0, 100.0).unwrap();
            transform_solid(&mut topo, body, &Mat4::rotation_z(PI)).unwrap();
            let mut inside = |r: f64| {
                let rod = rod(&mut topo, r, (0.0, 50.0), (20.0, 80.0), 0.0);
                let part = exact(&mut topo, BooleanOp::Intersect, body, rod, &what);
                (rod, volume(&topo, part))
            };
            let ((outside, outer), (_, inner)) = (inside(20.0), inside(20.0 - wall));
            let bore = rod(&mut topo, 20.0 - wall, (0.0, 50.0), (10.0, 90.0), turn);
            let tube = exact(&mut topo, BooleanOp::Cut, outside, bore, &what);
            assert_each(&mut topo, (body, tube), outer - inner, [7, 7, 4], &what);
        }
    }
}

#[test]
fn a_tilted_plane_goes_through_a_shell_of_foil() {
    for wall in [0.1, 0.001] {
        let what = format!("foil of {wall}");
        let mut topo = Topology::new();
        let outside = make_torus(&mut topo, 30.0, 6.0, 32).unwrap();
        let inside = make_torus(&mut topo, 30.0, 6.0 - wall, 32).unwrap();
        let shell = exact(&mut topo, BooleanOp::Cut, outside, inside, &what);
        let half = make_box(&mut topo, 200.0, 200.0, 200.0).unwrap();
        let place = Mat4::rotation_x(0.9) * Mat4::translation(-100.0, -100.0, 0.0);
        transform_solid(&mut topo, half, &place).unwrap();
        let common = PI * PI * 30.0 * (36.0 - (6.0 - wall).powi(2));
        assert_each(&mut topo, (shell, half), common, [4, 10, 4], &what);
    }
}
