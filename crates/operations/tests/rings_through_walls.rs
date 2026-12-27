//! Tubes and shells whose two rims make a ring on a face of the other solid:
//! on a round wall, where the bore touches the tube's outside or the tube is
//! foil, and on a tilted plane across a shell of foil. The inner rim is a
//! hole of the ring at any gap between the two.

#![allow(clippy::unwrap_used, clippy::panic)]

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_2, PI};

use brepkit_math::mat::Mat4;
use brepkit_math::vec::Point3;
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::classify::{PointClassification, classify_point};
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

/// How many faces of each kind of surface a solid has.
type Kinds<'a> = &'a [(&'a str, usize)];

/// Points about two solids, each with whether the first holds it and whether
/// the second does, as their own equations say.
type Probes = Vec<(Point3, bool, bool)>;

/// Cut, join and intersect `body` with `tool`, of which `common` lies in it.
fn assert_each(
    topo: &mut Topology,
    (body, tool): (SolidId, SolidId),
    common: f64,
    kinds: [Kinds; 3],
    probes: &Probes,
    what: &str,
) {
    for (in_body, in_tool) in [(true, true), (true, false), (false, true), (false, false)] {
        let there = probes.iter().any(|&(_, b, t)| (b, t) == (in_body, in_tool));
        assert!(there, "{what}: no probe where {in_body}, {in_tool}");
    }
    let (whole, added) = (volume(topo, body), volume(topo, tool));
    let volumes = [whole - common, whole + added - common, common];
    let ops = [BooleanOp::Cut, BooleanOp::Fuse, BooleanOp::Intersect];
    for ((op, want), kinds) in ops.into_iter().zip(volumes).zip(kinds) {
        let what = format!("{what}, {op:?}");
        let made = exact(topo, op, body, tool, &what);
        let report = validate_solid(topo, made).unwrap();
        assert!(report.is_valid(), "{what}: {report:?}");
        let mut found = BTreeMap::new();
        for face in solid_faces(topo, made).unwrap() {
            *found
                .entry(topo.face(face).unwrap().surface().type_tag())
                .or_insert(0) += 1;
        }
        assert_eq!(found, kinds.iter().copied().collect(), "{what}");
        let got = volume(topo, made);
        let within = 1e-8 * want.max(1000.0);
        assert!((got - want).abs() < within, "{what}: {got} for {want}");
        for &(p, in_body, in_tool) in probes {
            let held = match op {
                BooleanOp::Cut => in_body && !in_tool,
                BooleanOp::Fuse => in_body || in_tool,
                BooleanOp::Intersect => in_body && in_tool,
            };
            let read = classify_point(topo, made, p, 0.01, 1e-7).unwrap();
            let want = if held {
                PointClassification::Inside
            } else {
                PointClassification::Outside
            };
            assert_eq!(read, want, "{what}: at {p:?}");
        }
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

            // Where the tube is widest, where it is thinner either side, in
            // its bore, and outside it.
            let (y, z) = at;
            let across = [
                (-2.5 * y, -2.5 * z),
                (2.4 * z, -2.4 * y),
                (-2.4 * z, 2.4 * y),
                (y, z),
                (0.0, 0.0),
                (-4.0 * y, -4.0 * z),
            ];
            let mut probes = Probes::new();
            for x in [4.0, 6.0, 9.0, 12.0, 15.0] {
                for (v, w) in across {
                    let height = 20.0 + w;
                    let wall = if conical { 11.0 - height / 20.0 } else { 10.0 };
                    let in_tube = v.hypot(w) < 3.0 && (v - y).hypot(w - z) > 2.0;
                    let in_tool = in_tube && x > 5.0 && x < 14.0;
                    probes.push((Point3::new(x, v, height), x.hypot(v) < wall, in_tool));
                }
            }
            let cylinders: [Kinds; 3] = [
                &[("cylinder", 4), ("plane", 3)],
                &[("cylinder", 4), ("plane", 3)],
                &[("cylinder", 3), ("plane", 1)],
            ];
            let cones: [Kinds; 3] = [
                &[("cone", 2), ("cylinder", 2), ("plane", 3)],
                &[("cone", 2), ("cylinder", 2), ("plane", 3)],
                &[("cone", 1), ("cylinder", 2), ("plane", 1)],
            ];
            let kinds = if conical { cones } else { cylinders };
            assert_each(
                &mut topo,
                (body, tube),
                outer - inner,
                kinds,
                &probes,
                &what,
            );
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

            let mut probes = Probes::new();
            for x in [10.0_f64, 30.0, 70.0, 85.0] {
                for off in [0.0, 20.0 - 1.5 * wall, 20.0 - 0.5 * wall, 20.0 + 0.5 * wall] {
                    for around in [0.3_f64, 1.9, 3.5, 5.2] {
                        let (sin, cos) = around.sin_cos();
                        let at = Point3::new(x, off * cos, 50.0 + off * sin);
                        let in_foil = off > 20.0 - wall && off < 20.0;
                        let in_tool = in_foil && x > 20.0 && x < 80.0;
                        probes.push((at, x.hypot(at.y()) < 50.0, in_tool));
                    }
                }
            }
            let kinds: [Kinds; 3] = [
                &[("cylinder", 4), ("plane", 3)],
                &[("cylinder", 4), ("plane", 3)],
                &[("cylinder", 3), ("plane", 1)],
            ];
            assert_each(
                &mut topo,
                (body, tube),
                outer - inner,
                kinds,
                &probes,
                &what,
            );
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

        let mut probes = Probes::new();
        for round in [0.4_f64, 1.7, 3.5, 5.2] {
            for off in [0.0, 6.0 - 1.5 * wall, 6.0 - 0.5 * wall, 6.0 + 0.5 * wall] {
                for around in [0.5_f64, 2.6, 4.4] {
                    let from_axis = 30.0 + off * around.cos();
                    let (x, y) = (from_axis * round.cos(), from_axis * round.sin());
                    let z = off * around.sin();
                    let above = z * 0.9_f64.cos() - y * 0.9_f64.sin();
                    let in_shell = off > 6.0 - wall && off < 6.0;
                    probes.push((Point3::new(x, y, z), in_shell, above > 0.0));
                }
            }
        }
        let kinds: [Kinds; 3] = [
            &[("plane", 2), ("torus", 2)],
            &[("plane", 8), ("torus", 2)],
            &[("plane", 2), ("torus", 2)],
        ];
        assert_each(&mut topo, (shell, half), common, kinds, &probes, &what);
    }
}
