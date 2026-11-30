//! A cone sliced parallel to its axis has a hyperbola edge where the slice
//! plane meets the cone, and its seam splits the cone face in two. A box
//! cutting the slice across the hyperbola leaves an arc on each cone face
//! from the seam to the hyperbola. On the cone face the clip to its outline
//! read that outline as a polygon of 12 samples an edge, which cut the
//! hyperbola's corner by 0.009, and shortened the arc to the chord; and the
//! hyperbola, a B-spline boundary edge, was split only where a point fell
//! within 1e-5 of one of its 64 samples. The arc dangled, the face split
//! into nothing, and the cut fell back to a mesh. Each cut is exact, valid
//! and at the slice's volume below the box, by Simpson's rule, upright,
//! turned and mirrored.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_operations::boolean::{BooleanOp, boolean, mesh_fallback_count};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cone};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::solid::SolidId;

const R: f64 = 10.0;
const H: f64 = 20.0;
const X0: f64 = 4.0;

fn poses() -> [(&'static str, Mat4); 3] {
    [
        ("upright", Mat4::identity()),
        (
            "turned",
            Mat4::translation(3.0, -2.0, 1.0) * Mat4::rotation_x(0.4) * Mat4::rotation_z(0.6),
        ),
        (
            "mirrored",
            Mat4::translation(1.0, 0.5, -2.0) * Mat4::scale(-1.0, 1.0, 1.0),
        ),
    ]
}

fn placed_box(topo: &mut Topology, lo: [f64; 3], hi: [f64; 3], pose: Mat4) -> SolidId {
    let b = make_box(topo, hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]).unwrap();
    transform_solid(topo, b, &(pose * Mat4::translation(lo[0], lo[1], lo[2]))).unwrap();
    b
}

/// The cone's part with x >= X0 and z <= top, by Simpson's rule over z of
/// the disc segment beyond the chord at X0.
fn slice_volume(top: f64) -> f64 {
    let segment = |r: f64| {
        if r <= X0 {
            0.0
        } else {
            r * r * (X0 / r).acos() - X0 * (r * r - X0 * X0).sqrt()
        }
    };
    let n = 20_000;
    let h = top / f64::from(n);
    let mut sum = 0.0;
    for i in 0..=n {
        let z = f64::from(i) * h;
        let w = if i == 0 || i == n {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        sum += w * segment(R * (1.0 - z / H));
    }
    sum * h / 3.0
}

fn slice(topo: &mut Topology, pose: Mat4) -> SolidId {
    let cone = make_cone(topo, R, 0.0, H).unwrap();
    transform_solid(topo, cone, &pose).unwrap();
    let keep = placed_box(
        topo,
        [X0, -2.0 * R, -1.0],
        [2.0 * R, 2.0 * R, H + 1.0],
        pose,
    );
    boolean(topo, BooleanOp::Intersect, cone, keep).unwrap()
}

#[test]
fn a_box_cuts_a_cone_slice_across_its_hyperbola() {
    for (name, pose) in poses() {
        let mut topo = Topology::new();
        let s = slice(&mut topo, pose);
        let v = solid_volume(&topo, s, 1e-3).unwrap();
        assert!(
            (v - slice_volume(H)).abs() < 1e-6 * slice_volume(H),
            "{name}: slice {v}"
        );
        for top in [6.0, 3.0, 9.0] {
            let mut topo = Topology::new();
            let s = slice(&mut topo, pose);
            let cap = placed_box(
                &mut topo,
                [-2.0 * R, -2.0 * R, top],
                [2.0 * R, 2.0 * R, H + 5.0],
                pose,
            );
            let before = mesh_fallback_count();
            let out = boolean(&mut topo, BooleanOp::Cut, s, cap).unwrap();
            assert_eq!(
                mesh_fallback_count(),
                before,
                "{name}: cut at z = {top} fell back to a mesh"
            );
            let report = validate_solid(&topo, out).unwrap();
            assert!(
                report.is_valid(),
                "{name}: cut at z = {top}: {:?}",
                report.issues
            );
            let v = solid_volume(&topo, out, 1e-3).unwrap();
            let want = slice_volume(top);
            assert!(
                (v - want).abs() < 1e-6 * want,
                "{name}: cut at z = {top}: {v} vs {want}"
            );
        }
    }
}
