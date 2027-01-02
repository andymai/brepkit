//! A fillet some of whose edges the walking engine cannot round: a slab with
//! a round nose, a boss on its underside whose walls stand half a radius in
//! from one long edge of the slab and half a radius out past the other. The
//! edges it refuses are cut by their own rounds' bounded tools.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use brepkit_heal::upgrade::unify_same_domain::{UnifyOptions, unify_same_domain};
use brepkit_math::curves::Circle3D;
use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cylinder};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::make_planar_face_from_wire;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{edge_to_face_map, solid_edges, solid_faces};
use brepkit_topology::face::FaceSurface;
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

/// The nose: an arc of this radius about `(NOSE_X, y, 0)`.
const NOSE: f64 = 17.5;
const NOSE_X: f64 = 98.5;
/// The boss's arc wall, about `(ARC_X, 19, z)`, and where it stands.
const ARC: f64 = 29.0;
const ARC_X: f64 = 110.75;
/// The boss's far end, past the nose.
const BOSS_END: f64 = 121.0;
const LOW: f64 = -13.5;
const HIGH: f64 = 14.5;

/// Where the boss's arc wall meets the slab's underside, `y = -3`.
fn arc_foot() -> f64 {
    ARC_X - ARC.mul_add(ARC, -(22.0 * 22.0)).sqrt()
}

/// `points` joined by lines, but by an arc of `radius` about `centre` from
/// the one at `arc`, extruded by `up`.
fn prism(
    topo: &mut Topology,
    points: &[Point3],
    (arc, centre, radius): (usize, Point3, f64),
    normal: Vec3,
    up: Vec3,
) -> SolidId {
    let vs: Vec<_> = points
        .iter()
        .map(|&p| topo.add_vertex(Vertex::new(p, 1e-7)))
        .collect();
    let edges = (0..vs.len())
        .map(|i| {
            let curve = if i == arc {
                EdgeCurve::Circle(Circle3D::new(centre, normal, radius).unwrap())
            } else {
                EdgeCurve::Line
            };
            let edge = Edge::new(vs[i], vs[(i + 1) % vs.len()], curve);
            OrientedEdge::new(topo.add_edge(edge), true)
        })
        .collect();
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let face = make_planar_face_from_wire(topo, wire).unwrap();
    extrude(topo, face, up.normalize().unwrap(), up.length()).unwrap()
}

fn part(topo: &mut Topology) -> SolidId {
    let p = Point3::new;
    let slab = prism(
        topo,
        &[
            p(0.0, -3.0, -14.0),
            p(0.0, -3.0, 14.0),
            p(109.0, -3.0, 14.0),
            p(109.0, -3.0, -14.0),
        ],
        (2, p(NOSE_X, -3.0, 0.0), NOSE),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 15.0, 0.0),
    );
    let boss = prism(
        topo,
        &[
            p(arc_foot(), -3.0, LOW),
            p(ARC_X, -10.0, LOW),
            p(BOSS_END, -10.0, LOW),
            p(BOSS_END, -3.0, LOW),
        ],
        (0, p(ARC_X, 19.0, LOW), ARC),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(0.0, 0.0, HIGH - LOW),
    );
    let part = boolean(topo, BooleanOp::Fuse, slab, boss).unwrap();
    // The boss's side line splits the slab's underside right across.
    brepkit_operations::heal::unify_faces(topo, part).unwrap();
    let options = UnifyOptions::default();
    unify_same_domain(topo, part, &options).unwrap().0
}

/// The part's edge through `point`, half way along it.
fn edge_at(topo: &Topology, solid: SolidId, point: Point3) -> EdgeId {
    let off = |e: &EdgeId| {
        let edge = topo.edge(*e).unwrap();
        let (a, b) = (
            topo.vertex(edge.start()).unwrap().point(),
            topo.vertex(edge.end()).unwrap().point(),
        );
        let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
        let mid = edge
            .curve()
            .evaluate_with_endpoints(f64::midpoint(t0, t1), a, b);
        (mid - point).length()
    };
    let nearest = solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .min_by(|a, b| off(a).total_cmp(&off(b)))
        .unwrap();
    assert!(
        off(&nearest) < 1e-6,
        "no edge at {point:?}: {}",
        off(&nearest)
    );
    nearest
}

/// The slab's sharp end edge, its long edge under the boss's overhang, and
/// its long edge the boss stands half a radius in from.
fn end_edge() -> Point3 {
    Point3::new(0.0, -3.0, 0.0)
}
fn over_edge() -> Point3 {
    Point3::new(0.5 * arc_foot(), -3.0, 14.0)
}
fn walled_edge() -> Point3 {
    Point3::new(54.5, -3.0, -14.0)
}
/// The boss's arc rims.
fn rim(z: f64) -> Point3 {
    let half = 0.5 * (22.0 / ARC).acos();
    Point3::new(ARC_X - ARC * half.sin(), 19.0 - ARC * half.cos(), z)
}

/// The boss's upper edge that its arc rim runs on into.
fn rim_run_on() -> Point3 {
    Point3::new(f64::midpoint(ARC_X, BOSS_END), -10.0, HIGH)
}

/// What a round of radius 1 takes off a square corner `s` in from one face.
fn depth(s: f64) -> f64 {
    1.0 - (1.0 - (1.0 - s) * (1.0 - s)).max(0.0).sqrt()
}

fn integral(a: f64, b: f64, f: impl Fn(f64) -> f64) -> f64 {
    const N: u32 = 20_000;
    let h = (b - a) / f64::from(N);
    (0..N).map(|i| f(a + (f64::from(i) + 0.5) * h) * h).sum()
}

fn corner_area() -> f64 {
    1.0 - std::f64::consts::FRAC_PI_4
}

/// The walled edge's round: whole up to the boss, then only as far in as the
/// boss's wall, both to the nose.
fn walled_edge_round() -> f64 {
    let nose = |s: f64| NOSE_X + NOSE.mul_add(NOSE, -(14.0 - s).powi(2)).sqrt();
    integral(0.0, 1.0, |s| {
        depth(s) * if s < LOW + 14.0 { nose(s) } else { arc_foot() }
    })
}

/// An arc rim's round, each of its rings running to the slab's underside.
fn rim_round() -> f64 {
    integral(0.0, 1.0, |s| {
        let rho = ARC - s;
        depth(s) * rho * (22.0 / rho).acos()
    })
}

/// The part's `picks` rounded at 1 in several poses take off `removed`.
fn check(picks: &[Point3], removed: f64) {
    check_on(part, picks, 1.0, removed);
}

/// The `picks` of what `build` makes, rounded at `radius` in several poses,
/// take off `removed`.
fn check_on(build: impl Fn(&mut Topology) -> SolidId, picks: &[Point3], radius: f64, removed: f64) {
    for mirrored in [false, true] {
        for turn in 0..4 {
            let case = format!("mirrored {mirrored} turn {turn}");
            let mut topo = Topology::new();
            let solid = build(&mut topo);
            let edges: Vec<EdgeId> = picks.iter().map(|&p| edge_at(&topo, solid, p)).collect();
            let mut pose = Mat4::translation(3.0, -7.0, 11.0)
                * Mat4::rotation_x(0.4 * f64::from(turn))
                * Mat4::rotation_z(0.7 * f64::from(turn));
            if mirrored {
                pose = pose * Mat4::scale(1.0, 1.0, -1.0);
            }
            transform_solid(&mut topo, solid, &pose).unwrap();
            let before = solid_volume(&topo, solid, 1e-3).unwrap();
            let result = fillet_v2(&mut topo, solid, &edges, radius)
                .unwrap_or_else(|e| panic!("{case}: {e}"));
            assert!(result.failed.is_empty(), "{case}: {:?}", result.failed);
            assert!(
                validate_solid(&topo, result.solid).unwrap().is_valid(),
                "{case}"
            );
            let got = before - solid_volume(&topo, result.solid, 1e-3).unwrap();
            assert!(
                (got - removed).abs() < 2e-3 * removed,
                "{case}: {got} off, not {removed}"
            );
        }
    }
}

#[test]
fn an_edge_beside_a_boss_ending_on_a_round_nose_is_cut() {
    check(&[walled_edge()], walled_edge_round());
}

#[test]
fn a_rim_above_the_slab_and_a_walled_edge_are_cut_together() {
    let run_on = corner_area() * (BOSS_END - ARC_X);
    check(
        &[walled_edge(), rim(HIGH), rim_run_on()],
        walled_edge_round() + rim_round() + run_on,
    );
}

#[test]
fn edges_that_round_only_apart_are_rounded_together() {
    // The two long edges' rounds overlap where they meet at the end edge.
    let shared = integral(0.0, 1.0, |s| depth(s) * depth(s));
    let removed = corner_area() * (28.0 + arc_foot()) - shared + rim_round();
    check(&[end_edge(), over_edge(), rim(LOW)], removed);
}

/// A block's top falls away past a line that runs along the picked edge and
/// nears it, so the strip beside the edge narrows below the round's contact:
/// from `x` at the block's front to `y` at its back. A round of `radius`
/// meets the falling face tangent to it or is not made: a cut that took the
/// strip to run on would leave a crest there.
#[test]
fn a_round_does_not_run_off_a_narrowing_strip() {
    for (deg, x, y, radius) in [
        (10.0, 24.7, 0.0, 3.1),
        (29.0, 44.4, 0.0, 8.8),
        (17.2, 1.8, 20.1, 4.0),
        (22.3, 18.1, 0.0, 11.2),
    ] {
        let case = format!("{deg} degrees, {x} to {y}, radius {radius}");
        let mut topo = Topology::new();
        let block = make_box(&mut topo, 60.0, 100.0, 30.0).unwrap();
        let down = Mat4::translation(0.0, 0.0, -30.0);
        transform_solid(&mut topo, block, &down).unwrap();
        let above = make_box(&mut topo, 400.0, 600.0, 200.0).unwrap();
        let turn = Mat4::translation(x, 0.0, 0.0)
            * Mat4::rotation_z(((x - y) / 100.0).atan())
            * Mat4::rotation_y(f64::to_radians(deg))
            * Mat4::translation(0.0, -300.0, 0.0);
        transform_solid(&mut topo, above, &turn).unwrap();
        let part = boolean(&mut topo, BooleanOp::Cut, block, above).unwrap();
        let edge = edge_at(&topo, part, Point3::new(0.0, 50.0, 0.0));
        let Ok(made) = fillet_v2(&mut topo, part, &[edge], radius) else {
            continue;
        };
        if !made.failed.is_empty() {
            continue;
        }
        assert_no_crest(&topo, made.solid, Vec3::new(0.0, 1.0, 0.0), &case);
    }
}

/// Each face of `solid` along `along` meets its rounds tangent to them.
fn assert_no_crest(topo: &Topology, solid: SolidId, along: Vec3, case: &str) {
    let uses = edge_to_face_map(topo, solid).unwrap();
    for edge in solid_edges(topo, solid).unwrap() {
        let data = topo.edge(edge).unwrap();
        let (a, b) = (
            topo.vertex(data.start()).unwrap().point(),
            topo.vertex(data.end()).unwrap().point(),
        );
        let (t0, t1) = data.curve().domain_with_endpoints(a, b);
        let mid = data
            .curve()
            .evaluate_with_endpoints(f64::midpoint(t0, t1), a, b);
        let normals: Vec<(bool, Vec3)> = uses[&edge.index()]
            .iter()
            .map(|&f| {
                let surface = topo.face(f).unwrap().surface().clone();
                let (u, v) = surface.project_point(mid).unwrap_or((0.0, 0.0));
                (surface.is_planar(), surface.normal(u, v))
            })
            .collect();
        let round = normals.iter().find(|(planar, _)| !planar);
        let flat = normals
            .iter()
            .find(|(planar, n)| *planar && n.dot(along).abs() < 0.9);
        if let (Some((_, m)), Some((_, n))) = (round, flat) {
            let off = 1.0 - m.dot(*n).abs();
            assert!(off < 1e-6, "{case}: a crest of {off} at {mid:?}");
        }
    }
}

fn box_between(topo: &mut Topology, lo: [f64; 3], hi: [f64; 3]) -> SolidId {
    let solid = make_box(topo, hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]).unwrap();
    transform_solid(topo, solid, &Mat4::translation(lo[0], lo[1], lo[2])).unwrap();
    solid
}

/// A strip as wide as the round for part of its length, then narrower, the
/// part falling away beyond it: the contact runs along the wide stretch's
/// own outline, and past its end over the drop.
#[test]
fn a_round_does_not_run_off_a_strip_that_steps_in() {
    for radius in [3.0, 3.3, 4.4] {
        for (near, far) in [(36.0, 61.0), (-1.0, 24.0)] {
            let mut topo = Topology::new();
            let block = box_between(&mut topo, [0.0; 3], [60.0, 40.0, 20.0]);
            let beyond = box_between(&mut topo, [-1.0, radius, 15.0], [61.0, 41.0, 25.0]);
            let step = box_between(
                &mut topo,
                [near, radius - 1.0, 15.0],
                [far, radius + 1.0, 25.0],
            );
            let part = boolean(&mut topo, BooleanOp::Cut, block, beyond).unwrap();
            let part = boolean(&mut topo, BooleanOp::Cut, part, step).unwrap();
            let edge = edge_at(&topo, part, Point3::new(30.0, 0.0, 20.0));
            if let Ok(made) = fillet_v2(&mut topo, part, &[edge], radius)
                && made.failed.is_empty()
            {
                let case = format!("radius {radius}, narrower from {near} to {far}");
                assert_no_crest(&topo, made.solid, Vec3::new(1.0, 0.0, 0.0), &case);
            }
        }
    }
}

/// A block, `beside` fused to it by its long edge and `pocket` cut from both,
/// and a rod standing clear, whose rim the walking engine rounds.
fn block_with(topo: &mut Topology, beside: SolidId, pocket: Option<SolidId>) -> SolidId {
    let block = box_between(topo, [0.0; 3], [60.0, 40.0, 20.0]);
    let mut part = boolean(topo, BooleanOp::Fuse, block, beside).unwrap();
    if let Some(pocket) = pocket {
        part = boolean(topo, BooleanOp::Cut, part, pocket).unwrap();
    }
    let rod = make_cylinder(topo, 7.0, 11.0).unwrap();
    transform_solid(topo, rod, &Mat4::translation(50.0, 28.0, 19.0)).unwrap();
    boolean(topo, BooleanOp::Fuse, part, rod).unwrap()
}

/// What a round of `radius` takes off an edge as long as `run` gives for
/// each depth in from the face beside it, and off the clear rod's rim.
fn with_rod_rim(radius: f64, run: impl Fn(f64) -> f64) -> f64 {
    integral(0.0, radius, |s| {
        radius * depth(s / radius) * std::f64::consts::TAU.mul_add(7.0 - s, run(s))
    })
}
const ROD_RIM: Point3 = Point3::new(50.0, 21.0, 30.0);

/// The round passes under a round boss that stands a quarter radius in.
#[test]
fn a_round_passes_under_a_boss_s_foot_beside_a_walked_rim() {
    let build = |topo: &mut Topology| {
        let boss = make_cylinder(topo, 4.0, 9.0).unwrap();
        transform_solid(topo, boss, &Mat4::translation(25.0, 5.0, 19.0)).unwrap();
        block_with(topo, boss, None)
    };
    let edge = Point3::new(30.0, 0.0, 20.0);
    check_on(build, &[edge, ROD_RIM], 4.0, with_rod_rim(4.0, |_| 60.0));
}

/// The edge ends on a small face that cuts off the block's corner, short of
/// the block's end, and the boss runs on to the other end.
#[test]
fn a_round_ends_on_a_cut_off_corner_beside_a_boss() {
    let build = |topo: &mut Topology| {
        let boss = box_between(topo, [30.0, 1.5, 19.0], [60.0, 14.0, 25.0]);
        let corner = make_box(topo, 10.0, 10.0, 22.0).unwrap();
        let turn = Mat4::translation(0.0, 1.0, 0.0)
            * Mat4::rotation_z(-std::f64::consts::FRAC_PI_4)
            * Mat4::translation(-5.0, -10.0, -1.0);
        transform_solid(topo, corner, &turn).unwrap();
        block_with(topo, boss, Some(corner))
    };
    let run = |s: f64| 60.0 - (1.0 - s).max(0.0) - if s > 1.5 { 30.0 } else { 0.0 };
    let edge = Point3::new(30.5, 0.0, 20.0);
    check_on(build, &[edge, ROD_RIM], 3.0, with_rod_rim(3.0, run));
}

/// The boss is hollow down into the block, its wall thinner than the round
/// reaches: the round stops at the wall, and its contact lies in the pocket.
#[test]
fn a_round_stops_at_the_wall_of_a_hollow_boss() {
    let build = |topo: &mut Topology| {
        let boss = box_between(topo, [20.0, 1.0, 19.0], [60.0, 14.0, 25.0]);
        let pocket = box_between(topo, [24.0, 2.2, 8.0], [56.0, 12.0, 40.0]);
        block_with(topo, boss, Some(pocket))
    };
    let run = |s: f64| if s > 1.0 { 20.0 } else { 60.0 };
    let edge = Point3::new(30.0, 0.0, 20.0);
    check_on(build, &[edge, ROD_RIM], 3.0, with_rod_rim(3.0, run));
}

/// A boss stands on a block nearer to its long edge than two radii. The
/// round that fills in the boss's foot and the one that takes off the edge
/// reach over each other on the top. With the boss's upright edge, which ends
/// on the foot, they are refused together, or meet with no groove under the
/// fill.
#[test]
fn a_round_cuts_no_groove_under_the_fill_of_a_boss_s_foot() {
    let mut topo = Topology::new();
    let block = make_box(&mut topo, 57.0, 19.0, 12.5).unwrap();
    let boss = make_box(&mut topo, 24.5, 5.0, 5.0).unwrap();
    let on_top = Mat4::translation(26.5, 3.25, 12.5);
    transform_solid(&mut topo, boss, &on_top).unwrap();
    let part = boolean(&mut topo, BooleanOp::Fuse, block, boss).unwrap();
    let edges = [
        edge_at(&topo, part, Point3::new(38.75, 3.25, 12.5)),
        edge_at(&topo, part, Point3::new(28.5, 0.0, 12.5)),
        edge_at(&topo, part, Point3::new(26.5, 3.25, 15.0)),
    ];
    let Ok(made) = fillet_v2(&mut topo, part, &edges, 2.7) else {
        return;
    };
    if !made.failed.is_empty() {
        return;
    }
    for face in solid_faces(&topo, made.solid).unwrap() {
        let face = topo.face(face).unwrap();
        if let FaceSurface::Plane { normal, d } = face.surface() {
            let up = if face.is_reversed() {
                -*normal
            } else {
                *normal
            };
            let height = d * normal.z();
            assert!(
                up.z() > -0.5 || height.abs() < 1e-9,
                "a face turned down at {height}"
            );
        }
    }
}
