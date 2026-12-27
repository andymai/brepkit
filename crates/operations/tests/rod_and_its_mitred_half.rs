//! A rod against one of its own mitred halves, whose seam can stand
//! elsewhere: the half's rim is the section of the rod's wall by the mitre.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cone, make_cylinder};
use brepkit_operations::transform::transform_solid;
use brepkit_topology::Topology;
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::solid::SolidId;

fn rod(topo: &mut Topology, tapered: bool, turn: f64) -> SolidId {
    let rod = if tapered {
        make_cone(topo, 3.0, 1.5, 12.0).unwrap()
    } else {
        make_cylinder(topo, 2.0, 12.0).unwrap()
    };
    transform_solid(topo, rod, &Mat4::rotation_z(turn)).unwrap();
    rod
}

fn cut_by_its_half(tapered: bool, mitre: f64, turn: f64) {
    let name = format!("tapered {tapered}, mitre {mitre}, seam turned {turn}");
    let mut topo = Topology::new();
    let whole = rod(&mut topo, tapered, 0.0);
    let half = rod(&mut topo, tapered, turn);
    let below = make_box(&mut topo, 40.0, 40.0, 40.0).unwrap();
    let pose = Mat4::translation(0.0, 0.0, 6.0)
        * Mat4::rotation_x(mitre)
        * Mat4::translation(-20.0, -20.0, -40.0);
    transform_solid(&mut topo, below, &pose).unwrap();
    let half = boolean(&mut topo, BooleanOp::Cut, half, below).unwrap();
    let volume = |topo: &Topology, s| solid_volume(topo, s, 0.01).unwrap();
    let (all, upper) = (volume(&topo, whole), volume(&topo, half));
    for (op, want, faces) in [
        (BooleanOp::Cut, all - upper, 3),
        (BooleanOp::Intersect, upper, 3),
        (BooleanOp::Fuse, all, 4),
    ] {
        let result = boolean(&mut topo, op, whole, half).unwrap();
        let got = volume(&topo, result);
        assert!(
            (got - want).abs() < 1e-9,
            "{name}, {op:?}: {got}, not {want}"
        );
        assert_eq!(
            solid_faces(&topo, result).unwrap().len(),
            faces,
            "{name}, {op:?}"
        );
    }
}

#[test]
fn a_rod_less_its_mitred_half_is_the_other_half() {
    for (tapered, mitre, turn) in [
        (false, 0.7, 0.0),
        (false, 0.7, 1.0),
        (false, 0.3, 4.0),
        (false, 1.1, 0.4),
        (true, 0.7, 0.0),
        (true, 0.7, 2.0),
    ] {
        cut_by_its_half(tapered, mitre, turn);
    }
}

#[test]
fn a_half_with_its_seam_across_from_the_rods_is_cut_too() {
    for turn in [3.0, 3.1, 3.2, 3.3, 3.4, 3.5] {
        cut_by_its_half(false, 0.7, turn);
        cut_by_its_half(false, 0.3, turn);
    }
}

#[test]
fn a_tapered_half_is_sampled_inside_its_own_mitre() {
    for turn in [3.9, 4.0] {
        cut_by_its_half(true, 0.7, turn);
    }
}
