//! A round whose top face narrows under it to a convex crease. A block's top
//! is a plane strip along its side wall, beyond a crease running in to the
//! wall at a slant a face falling away at 10 degrees. Where the strip is
//! wider than the radius the round of the wall's top edge rests on the
//! strip; where it is narrower the ball rolls over the crease and rests on
//! the falling face, and the strip's tip is cut away.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use brepkit_blend::fillet_builder::FilletBuilder;
use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::classify::{PointClassification, classify_point};
use brepkit_operations::copy::copy_solid;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cylinder};
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::face::FaceSurface;
use brepkit_topology::solid::SolidId;

/// The block x 0..60, y -50..50, z -30..0 with the top beyond the crease
/// from (40, -50, 0) to (0, 50, 0) cut down at `deg` degrees.
fn part(topo: &mut Topology, deg: f64) -> SolidId {
    let block = make_box(topo, 60.0, 100.0, 30.0).unwrap();
    transform_solid(topo, block, &Mat4::translation(0.0, -50.0, -30.0)).unwrap();
    // A big box whose bottom face, before turning, lies in z = 0 along x
    // from 0: turned about the y axis by `deg` (falling with x), then about
    // z so its edge runs along the crease, then moved to the crease.
    let tool = make_box(topo, 400.0, 600.0, 200.0).unwrap();
    transform_solid(topo, tool, &Mat4::translation(0.0, -300.0, 0.0)).unwrap();
    transform_solid(topo, tool, &Mat4::rotation_y(deg.to_radians())).unwrap();
    // y turned onto the crease's direction (-40, 100), x onto its normal
    // away from the wall.
    transform_solid(topo, tool, &Mat4::rotation_z(40.0f64.atan2(100.0))).unwrap();
    transform_solid(topo, tool, &Mat4::translation(40.0, -50.0, 0.0)).unwrap();
    boolean(topo, BooleanOp::Cut, block, tool).unwrap()
}

fn wall_top_edge(topo: &Topology, part: SolidId) -> EdgeId {
    top_edge_at(topo, part, 0.0)
}

/// The edge along y at `x` in the plane z = 0.
fn top_edge_at(topo: &Topology, part: SolidId, x: f64) -> EdgeId {
    let edges: Vec<EdgeId> = solid_edges(topo, part)
        .unwrap()
        .into_iter()
        .filter(|&e| {
            let edge = topo.edge(e).unwrap();
            let (a, b) = (
                topo.vertex(edge.start()).unwrap().point(),
                topo.vertex(edge.end()).unwrap().point(),
            );
            matches!(edge.curve(), EdgeCurve::Line)
                && [a, b]
                    .iter()
                    .all(|p| (p.x() - x).abs() < 1e-9 && p.z().abs() < 1e-9)
        })
        .collect();
    assert_eq!(edges.len(), 1, "the wall's top edge in one piece");
    edges[0]
}

/// The part's plane faces as half-spaces `n . x <= d`, `n` facing out.
fn half_spaces(topo: &Topology, part: SolidId) -> Vec<(Vec3, f64)> {
    solid_faces(topo, part)
        .unwrap()
        .into_iter()
        .map(|f| {
            let face = topo.face(f).unwrap();
            let FaceSurface::Plane { normal, d } = face.surface() else {
                panic!("the part is planes only");
            };
            if face.is_reversed() {
                (-*normal, -*d)
            } else {
                (*normal, *d)
            }
        })
        .collect()
}

/// The distance from `p` to the convex set `{q : n . q <= d - r}` of every
/// half-space, by Dykstra's alternating projections.
fn distance_to_inset(spaces: &[(Vec3, f64)], r: f64, p: Point3) -> f64 {
    let mut x = Vec3::new(p.x(), p.y(), p.z());
    let mut corr = vec![Vec3::new(0.0, 0.0, 0.0); spaces.len()];
    for _ in 0..400 {
        for (k, &(n, d)) in spaces.iter().enumerate() {
            let y = x + corr[k];
            let over = n.dot(y) - (d - r);
            let projected = if over > 0.0 { y - n * over } else { y };
            corr[k] = y - projected;
            x = projected;
        }
    }
    (x - Vec3::new(p.x(), p.y(), p.z())).length()
}

/// The part as built, turned and moved, and mirrored and turned: each
/// rounds the same.
fn poses() -> [(&'static str, Mat4); 3] {
    let turn = Mat4::translation(7.0, -3.0, 11.0) * Mat4::rotation_z(0.6) * Mat4::rotation_x(-0.4);
    [
        ("as built", Mat4::identity()),
        ("turned", turn),
        ("mirrored", turn * Mat4::scale(-1.0, 1.0, 1.0)),
    ]
}

#[test]
fn a_round_rolls_over_the_crease_its_strip_narrows_to() {
    let mut volumes = Vec::new();
    // The moved poses check every third point of the grid each way.
    for (k, (pose, matrix)) in poses().into_iter().enumerate() {
        volumes.push(round_over_the_crease(
            pose,
            &matrix,
            if k == 0 { 1 } else { 3 },
        ));
    }
    for (k, (pose, _)) in poses().iter().enumerate() {
        assert!(
            (volumes[k] - volumes[0]).abs() < 1e-6 * volumes[0],
            "{pose}: volume {} against {}",
            volumes[k],
            volumes[0]
        );
    }
}

/// Rounds the part's wall top edge at r = 10 with the part moved by
/// `matrix`, checks the result against the ball's reach at every `stride`th
/// point of a grid each way, and returns its volume.
fn round_over_the_crease(pose: &str, matrix: &Mat4, stride: usize) -> f64 {
    let mut topo = Topology::new();
    let solid = part(&mut topo, 10.0);
    let volume = solid_volume(&topo, solid, 0.01).unwrap();
    let spaces = half_spaces(&topo, solid);
    let edge = wall_top_edge(&topo, solid);
    transform_solid(&mut topo, solid, matrix).unwrap();
    let r = 10.0;
    let rounded = fillet_v2(&mut topo, solid, &[edge], r).unwrap();
    let out = rounded.solid;
    assert!(rounded.failed.is_empty(), "{pose}: {:?}", rounded.failed);
    let report = validate_solid(&topo, out).unwrap();
    assert!(report.is_valid(), "{pose}: {report:?}");
    let mesh = tessellate_solid(&topo, out, 0.05).unwrap();
    assert!(is_watertight(&mesh), "{pose}");
    let after = solid_volume(&topo, out, 0.01).unwrap();
    assert!(after < volume, "{pose}: the round takes material off");
    // A ball switching faces leaves a patch of itself.
    let spheres = solid_faces(&topo, out)
        .unwrap()
        .into_iter()
        .filter(|&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Sphere(_)))
        .count();
    assert_eq!(spheres, 1, "{pose}");
    // The part is convex, so along the rounded edge the result is the
    // points a ball of the radius inside the part reaches. Points near the
    // crease (which such balls round too, where the fillet does not) and
    // near the end faces are left out.
    let crease = |p: Point3| {
        let (a, b) = (Vec3::new(40.0, -50.0, 0.0), Vec3::new(0.0, 50.0, 0.0));
        let q = Vec3::new(p.x(), p.y(), p.z());
        let t = ((q - a).dot(b - a) / (b - a).dot(b - a)).clamp(0.0, 1.0);
        (q - (a + (b - a) * t)).length()
    };
    let (mut checked, mut wrong) = (0, Vec::new());
    for i in (0..28i32).step_by(stride) {
        for j in (0..144i32).step_by(stride) {
            for k in (0..28i32).step_by(stride) {
                let p = Point3::new(
                    0.25 + 0.5 * f64::from(i),
                    -36.0 + 0.5 * f64::from(j) + 0.25,
                    -14.0 + 0.5 * f64::from(k) + 0.25,
                );
                if crease(p) < 2.5
                    || spaces
                        .iter()
                        .any(|&(n, d)| n.dot(Vec3::new(p.x(), p.y(), p.z())) > d)
                {
                    continue;
                }
                let kept = distance_to_inset(&spaces, r, p) <= r;
                let got = classify_point(&topo, out, matrix.mul_point(p), 0.01, 1e-9).unwrap();
                if got == PointClassification::OnBoundary {
                    continue;
                }
                checked += 1;
                if kept != (got == PointClassification::Inside) {
                    wrong.push((p, kept, got));
                }
            }
        }
    }
    assert!(
        checked * stride.pow(3) > 50_000,
        "{pose}: {checked} points checked"
    );
    assert!(
        wrong.is_empty(),
        "{pose}: {} of {checked} points disagree with the ball's reach, e.g. {:?}",
        wrong.len(),
        &wrong[..wrong.len().min(5)]
    );
    after
}

/// Two such parts back to back, their wall edges 120 apart. A hole in one's
/// strip keeps its round from switching faces, so the walking engine gives
/// up both switches. Nothing of the other's switch stays behind: a corner of
/// a block in a topology of its own, rounded next on the same thread, is
/// whole.
#[test]
fn a_switch_given_up_leaves_no_trace_in_the_next_round() {
    let mut topo = Topology::new();
    let plain = part(&mut topo, 10.0);
    let holed = part(&mut topo, 10.0);
    let drill = make_cylinder(&mut topo, 2.0, 100.0).unwrap();
    transform_solid(&mut topo, drill, &Mat4::translation(24.0, -44.0, -50.0)).unwrap();
    let holed = boolean(&mut topo, BooleanOp::Cut, holed, drill).unwrap();
    let across = Mat4::translation(120.0, 0.0, 0.0) * Mat4::rotation_z(std::f64::consts::PI);
    for (near, far) in [(plain, holed), (holed, plain)] {
        let [near, far] = [near, far].map(|half| copy_solid(&mut topo, half).unwrap());
        transform_solid(&mut topo, far, &across).unwrap();
        let both = boolean(&mut topo, BooleanOp::Fuse, near, far).unwrap();
        let edges: Vec<EdgeId> = [0.0, 120.0]
            .into_iter()
            .map(|x| top_edge_at(&topo, both, x))
            .collect();
        let mut builder = FilletBuilder::new(&mut topo, both);
        builder.add_edges(&edges, 10.0);
        // A switch that is taken leaves a ball at the crease.
        if let Ok(round) = builder.build() {
            let balls = solid_faces(&topo, round.solid)
                .unwrap()
                .into_iter()
                .filter(|&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Sphere(_)))
                .count();
            assert_eq!(balls, 0, "a switch is taken past the hole");
        }

        let mut topo = Topology::new();
        let block = make_box(&mut topo, 10.0, 10.0, 10.0).unwrap();
        let at_origin: Vec<EdgeId> = solid_edges(&topo, block)
            .unwrap()
            .into_iter()
            .filter(|&e| {
                let edge = topo.edge(e).unwrap();
                [edge.start(), edge.end()].iter().any(|&v| {
                    (topo.vertex(v).unwrap().point() - Point3::new(0.0, 0.0, 0.0)).length() < 1e-9
                })
            })
            .collect();
        assert_eq!(at_origin.len(), 3);
        let rounded = fillet_v2(&mut topo, block, &at_origin, 1.0).unwrap();
        assert!(rounded.failed.is_empty(), "{:?}", rounded.failed);
        assert_eq!(solid_faces(&topo, rounded.solid).unwrap().len(), 10);
        let left = solid_volume(&topo, rounded.solid, 1e-3).unwrap();
        let pi = std::f64::consts::PI;
        let want = 1000.0 - 27.0 * (1.0 - pi / 4.0) - (1.0 - pi / 6.0);
        assert!((left - want).abs() < 1e-4, "{left}, not {want}");
    }
}
