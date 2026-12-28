//! A pin floating in a solid's pocket, clear of the solid's walls, and a pin
//! in the material beside a pocket.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_math::vec::Point3;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cylinder, make_sphere};
use brepkit_operations::transform::transform_solid;
use brepkit_topology::Topology;
use brepkit_topology::solid::SolidId;

fn block(topo: &mut Topology, lo: [f64; 3], hi: [f64; 3]) -> SolidId {
    let solid = make_box(topo, hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]).unwrap();
    transform_solid(topo, solid, &Mat4::translation(lo[0], lo[1], lo[2])).unwrap();
    solid
}

fn cut(topo: &mut Topology, a: SolidId, b: SolidId) -> SolidId {
    boolean(topo, BooleanOp::Cut, a, b).unwrap()
}

/// A pin about `at` is no part of `solid`: a fuse adds all of it, a cut takes
/// nothing, and the two have nothing in common.
fn assert_empty_at(topo: &mut Topology, solid: SolidId, at: Point3, name: &str) {
    let volume = solid_volume(topo, solid, 0.01).unwrap();
    let pin = 0.2 * 0.2 * 0.2 * std::f64::consts::PI;
    for (op, want) in [
        (BooleanOp::Fuse, volume + pin),
        (BooleanOp::Cut, volume),
        (BooleanOp::Intersect, 0.0),
    ] {
        let rod = make_cylinder(topo, 0.2, 0.2).unwrap();
        let pose = Mat4::translation(at.x(), at.y(), at.z() - 0.1);
        transform_solid(topo, rod, &pose).unwrap();
        let result = boolean(topo, op, solid, rod).unwrap();
        let got = solid_volume(topo, result, 0.01).unwrap();
        assert!(
            (got - want).abs() < 1e-9,
            "{name}, {op:?}: {got}, not {want}"
        );
    }
}

#[test]
fn a_pocket_open_on_any_side_is_empty() {
    for axis in 0..3 {
        for upper in [false, true] {
            let mut topo = Topology::new();
            let part = block(&mut topo, [0.0; 3], [10.0; 3]);
            let (mut lo, mut hi) = ([2.0; 3], [8.0; 3]);
            if upper {
                hi[axis] = 11.0;
            } else {
                lo[axis] = -1.0;
            }
            let pocket = block(&mut topo, lo, hi);
            let part = cut(&mut topo, part, pocket);
            let middle = Point3::new(5.0, 5.0, 5.0);
            assert_empty_at(
                &mut topo,
                part,
                middle,
                &format!("axis {axis}, upper {upper}"),
            );
        }
    }
}

/// A slot along the top runs into one down the side: the walls of the two
/// have four planes between them, and the empty space is no one box.
#[test]
fn two_slots_that_meet_are_both_empty() {
    let mut topo = Topology::new();
    let part = block(&mut topo, [0.0; 3], [10.0; 3]);
    let top = block(&mut topo, [-1.0, 2.0, 5.0], [11.0, 8.0, 11.0]);
    let side = block(&mut topo, [5.0, 2.0, -1.0], [11.0, 8.0, 6.0]);
    let part = cut(&mut topo, part, top);
    let part = cut(&mut topo, part, side);
    assert_empty_at(&mut topo, part, Point3::new(2.0, 5.0, 7.0), "top slot");
    assert_empty_at(&mut topo, part, Point3::new(7.0, 5.0, 2.0), "side slot");
}

#[test]
fn a_ball_dent_beside_a_pocket_is_empty() {
    let mut topo = Topology::new();
    let part = block(&mut topo, [0.0; 3], [10.0; 3]);
    let pocket = block(&mut topo, [2.0, 2.0, 1.0], [8.0, 8.0, 11.0]);
    let part = cut(&mut topo, part, pocket);
    let ball = make_sphere(&mut topo, 1.5, 32).unwrap();
    transform_solid(&mut topo, ball, &Mat4::translation(0.0, 5.0, 5.0)).unwrap();
    let part = cut(&mut topo, part, ball);
    assert_empty_at(&mut topo, part, Point3::new(0.7, 5.0, 5.0), "dent");
}

/// A narrow pocket in the side of a round bar, well off the bar's middle: the
/// pocket's wall toward the middle faces away from it. The material on both
/// sides of the pocket is solid.
#[test]
fn the_material_on_both_sides_of_a_side_pocket_is_solid() {
    for side in [-1.0_f64, 1.0] {
        let mut topo = Topology::new();
        let bar = make_cylinder(&mut topo, 4.0, 10.0).unwrap();
        let (a, b) = (1.5 * side, 2.0 * side);
        let pocket = block(&mut topo, [1.0, a.min(b), 4.0], [5.0, a.max(b), 6.0]);
        let part = cut(&mut topo, bar, pocket);
        let volume = solid_volume(&topo, part, 0.01).unwrap();
        for y in [0.0, 2.6] {
            let pin = make_cylinder(&mut topo, 0.2, 0.2).unwrap();
            transform_solid(&mut topo, pin, &Mat4::translation(2.0, y * side, 4.9)).unwrap();
            let fused = boolean(&mut topo, BooleanOp::Fuse, part, pin).unwrap();
            let got = solid_volume(&topo, fused, 0.01).unwrap();
            assert!(
                (got - volume).abs() < 1e-9,
                "pocket at {a}, pin at {}: {got}, not {volume}",
                y * side
            );
        }
    }
}
