//! A round along a B-spline side under a leg that stands on that side and
//! reaches over the round's contact.
//!
//! The leg's foot crosses the contact and comes back over it. The side's
//! outline then crossed itself between the two, though the result closed.
//! The leg runs on to the round instead, and the two end on their
//! intersection: what the round takes off, less what lies inside the leg.
//!
//! A block under the smooth join of two walls crosses the contact once on
//! each, its top lower than the round's edge and higher than the contact. The
//! round runs on over it, and bares the block's own side there.
//!
//! The volume taken off is integrated over slices along the height.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::primitives::{make_box, make_cylinder};
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

/// The prism's height.
const H: f64 = 12.0;

/// Its B-spline side in plan, a quadratic Bezier; the part lies above it.
const SIDE: [(f64, f64); 3] = [(-5.0, -3.0), (8.0, 0.0), (20.0, 0.0)];

/// Extrudes an outline, its first edge a quadratic Bezier with the control
/// point `curve` where one is given.
fn prism(topo: &mut Topology, corners: &[Point3], curve: Option<Point3>, along: Vec3) -> SolidId {
    let vertices: Vec<_> = corners
        .iter()
        .map(|&p| topo.add_vertex(Vertex::new(p, 1e-7)))
        .collect();
    let mut edges = Vec::new();
    for k in 0..vertices.len() {
        let curve = if let (Some(control), 0) = (curve, k) {
            let points = vec![corners[0], control, corners[1]];
            let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
            EdgeCurve::NurbsCurve(NurbsCurve::new(2, knots, points, vec![1.0; 3]).unwrap())
        } else {
            EdgeCurve::Line
        };
        let edge = Edge::new(vertices[k], vertices[(k + 1) % vertices.len()], curve);
        edges.push(OrientedEdge::new(topo.add_edge(edge), true));
    }
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let normal = along.normalize().unwrap();
    let origin = Point3::new(0.0, 0.0, 0.0);
    let surface = FaceSurface::Plane {
        normal,
        d: normal.dot(corners[0] - origin),
    };
    let face = topo.add_face(Face::new(wire, vec![], surface));
    extrude(topo, face, normal, along.length()).unwrap()
}

/// The prism with the B-spline side, `x` from -5 to 20.
fn plate(topo: &mut Topology) -> SolidId {
    let corners = [SIDE[0], SIDE[2], (20.0, 15.0), (-5.0, 15.0)];
    let corners = corners.map(|(x, y)| Point3::new(x, y, 0.0));
    let control = Point3::new(SIDE[1].0, SIDE[1].1, 0.0);
    prism(topo, &corners, Some(control), Vec3::new(0.0, 0.0, H))
}

/// The top edges along the B-spline side: one for each of its walls.
fn top_edges(topo: &Topology, solid: SolidId) -> Vec<EdgeId> {
    let on_top = |v| (topo.vertex(v).unwrap().point().z() - H).abs() < 1e-6;
    let found = solid_edges(topo, solid).unwrap().into_iter().filter(|&id| {
        let edge = topo.edge(id).unwrap();
        matches!(edge.curve(), EdgeCurve::NurbsCurve(_))
            && on_top(edge.start())
            && on_top(edge.end())
    });
    found.collect()
}

/// What the round of `r` takes off: at depth `t` under the top, the strip
/// between the side and the side moved in by the round's depth there, over
/// the stretches of `x` that `open` gives.
fn taken_off(r: f64, open: impl Fn(f64) -> Vec<(f64, f64)>) -> f64 {
    const SLICES: u32 = 800;
    const STEPS: u32 = 2000;
    let at = |s: f64, d: f64| {
        let [p, k, q] = SIDE;
        let w = 1.0 - s;
        let x = w * w * p.0 + 2.0 * w * s * k.0 + s * s * q.0;
        let y = w * w * p.1 + 2.0 * w * s * k.1 + s * s * q.1;
        let dx = 2.0 * w * (k.0 - p.0) + 2.0 * s * (q.0 - k.0);
        let dy = 2.0 * w * (k.1 - p.1) + 2.0 * s * (q.1 - k.1);
        let long = dx.hypot(dy);
        (x - dy / long * d, y + dx / long * d)
    };
    // The area under the side moved in by `d`, over a stretch of `x`.
    let under = |d: f64, (from, to): (f64, f64)| {
        let mut area = 0.0;
        let mut last = at(0.0, d);
        for k in 1..=STEPS {
            let next = at(f64::from(k) / f64::from(STEPS), d);
            let (x0, x1) = (last.0.max(from), next.0.min(to));
            if x1 > x0 {
                let height = |x: f64| last.1 + (next.1 - last.1) * (x - last.0) / (next.0 - last.0);
                area += (x1 - x0) * 0.5 * (height(x0) + height(x1));
            }
            last = next;
        }
        area
    };
    let mut volume = 0.0;
    for k in 0..SLICES {
        // Slices crowd towards the top, where the round lies flat.
        let edge = |k: u32| r * (f64::from(k) / f64::from(SLICES)).powi(2);
        let t = 0.5 * (edge(k) + edge(k + 1));
        let d = r - (r * r - (r - t) * (r - t)).sqrt();
        for stretch in open(t) {
            volume += (under(d, stretch) - under(0.0, stretch)) * (edge(k + 1) - edge(k));
        }
    }
    volume
}

/// Rounds the top edge as built, turned and mirrored, and checks each result
/// its faces beside the part's, and the volume taken off.
fn check(build: impl Fn(&mut Topology) -> SolidId, r: f64, more: usize, expected: f64) {
    for pose in ["as built", "turned", "mirrored"] {
        let mut topo = Topology::new();
        let mut solid = build(&mut topo);
        let all = solid_edges(&topo, solid).unwrap();
        let picks: Vec<usize> = top_edges(&topo, solid)
            .iter()
            .map(|pick| all.iter().position(|e| e == pick).unwrap())
            .collect();
        if pose == "turned" {
            let turn = Mat4::rotation_x(0.7) * Mat4::rotation_z(1.1);
            transform_solid(&mut topo, solid, &turn).unwrap();
        } else if pose == "mirrored" {
            let (at, normal) = (Point3::new(1.0, 2.0, 3.0), Vec3::new(1.0, 0.0, 0.0));
            solid = mirror(&mut topo, solid, at, normal).unwrap();
        }
        let all = solid_edges(&topo, solid).unwrap();
        let picks: Vec<_> = picks.iter().map(|&k| all[k]).collect();
        let faces = solid_faces(&topo, solid).unwrap().len() + more;
        let before = solid_volume(&topo, solid, 0.01).unwrap();
        let result = fillet_v2(&mut topo, solid, &picks, r).unwrap();
        assert!(
            !picks.is_empty() && result.failed.is_empty(),
            "{pose}: {:?}",
            result.failed
        );
        let report = validate_solid(&topo, result.solid).unwrap();
        assert!(report.is_valid(), "{pose}: {:?}", report.issues);
        assert!(is_watertight(
            &tessellate_solid(&topo, result.solid, 0.05).unwrap()
        ));
        let taken = before - solid_volume(&topo, result.solid, 0.01).unwrap();
        assert!(
            (taken - expected).abs() < 1e-3 * expected,
            "{pose}: took off {taken}, expected {expected}"
        );
        assert_eq!(
            solid_faces(&topo, result.solid).unwrap().len(),
            faces,
            "{pose}"
        );
    }
}

/// A leg's outline in `(x, z)`: an arch, a quadratic Bezier, and the corners
/// that close it.
struct Leg {
    arch: [(f64, f64); 3],
    corners: &'static [(f64, f64)],
}

/// The plate, from `x = 0` on.
fn half_plate(topo: &mut Topology) -> SolidId {
    let whole = plate(topo);
    from_zero_on(topo, whole)
}

/// What a prism holds from `x = 0` on.
fn from_zero_on(topo: &mut Topology, whole: SolidId) -> SolidId {
    let corners = [(0.0, -1.0), (0.0, 13.0), (30.0, 13.0), (30.0, -1.0)]
        .map(|(x, z)| Point3::new(x, -10.0, z));
    let kept = prism(topo, &corners, None, Vec3::new(0.0, 40.0, 0.0));
    boolean(topo, BooleanOp::Intersect, whole, kept).unwrap()
}

/// The plate with the leg on its B-spline side: a prism along `y`.
fn with_leg(topo: &mut Topology, leg: &Leg) -> SolidId {
    let part = half_plate(topo);
    let at = |(x, z): (f64, f64)| Point3::new(x, -8.0, z);
    let mut corners = vec![at(leg.arch[0]), at(leg.arch[2])];
    corners.extend(leg.corners.iter().copied().map(at));
    let along = Vec3::new(0.0, 14.0, 0.0);
    let leg = prism(topo, &corners, Some(at(leg.arch[1])), along);
    boolean(topo, BooleanOp::Fuse, part, leg).unwrap()
}

/// What the round of `r` takes off outside the leg.
fn expected(leg: &Leg, r: f64) -> f64 {
    let [p, k, q] = leg.arch;
    taken_off(r, |t| {
        // Where the arch passes the height.
        let (a, b) = (p.1 - 2.0 * k.1 + q.1, 2.0 * (k.1 - p.1));
        let square = b * b - 4.0 * a * (p.1 - (H - t));
        if square <= 0.0 {
            return vec![(0.0, 20.0)];
        }
        let mut met = [1.0, -1.0].map(|sign| {
            let s = (-b + sign * square.sqrt()) / (2.0 * a);
            assert!((0.0..=1.0).contains(&s));
            let w = 1.0 - s;
            w * w * p.0 + 2.0 * w * s * k.0 + s * s * q.0
        });
        met.sort_by(f64::total_cmp);
        vec![(0.0, met[0]), (met[1], 20.0)]
    })
}

#[test]
fn a_leg_in_the_middle_of_the_side() {
    // Its foot is a hole of the side, and opens into its outline.
    let leg = Leg {
        arch: [(15.0, 3.0), (10.0, 18.0), (5.0, 3.0)],
        corners: &[],
    };
    check(|topo| with_leg(topo, &leg), 3.0, 1, expected(&leg, 3.0));
}

#[test]
fn a_leg_flush_with_the_end_leaves_the_side_in_two() {
    let leg = Leg {
        arch: [(14.0, 3.0), (7.0, 15.0), (0.0, 8.0)],
        corners: &[(0.0, 3.0)],
    };
    check(|topo| with_leg(topo, &leg), 3.0, 2, expected(&leg, 3.0));
}

#[test]
fn a_rod_standing_on_the_side() {
    // Its foot is one closed curve.
    let (x, z, radius, r) = (10.0, 6.5, 4.0, 3.0);
    let expected = taken_off(r, |t| {
        let up: f64 = H - t - z;
        let half = (radius * radius - up * up).max(0.0).sqrt();
        vec![(0.0, x - half), (x + half, 20.0)]
    });
    let build = |topo: &mut Topology| {
        let part = half_plate(topo);
        let rod = make_cylinder(topo, radius, 14.0).unwrap();
        let place = Mat4::translation(x, 6.0, z) * Mat4::rotation_x(std::f64::consts::FRAC_PI_2);
        transform_solid(topo, rod, &place).unwrap();
        boolean(topo, BooleanOp::Fuse, part, rod).unwrap()
    };
    check(build, r, 1, expected);
}

/// The plate with its B-spline side in two walls, joined smoothly where the
/// curve's parameter is 0.4 (`x` = 5.24).
fn two_wall_plate(topo: &mut Topology) -> SolidId {
    let at = |(x, y): (f64, f64)| Point3::new(x, y, 0.0);
    let mix = |a: (f64, f64), b: (f64, f64)| (a.0 * 0.6 + b.0 * 0.4, a.1 * 0.6 + b.1 * 0.4);
    let [p, k, q] = SIDE;
    let (one, two) = (mix(p, k), mix(k, q));
    let join = mix(one, two);
    let up = Vec3::new(0.0, 0.0, H);
    let left = [p, join, (join.0, 15.0), (-5.0, 15.0)].map(at);
    let left = prism(topo, &left, Some(at(one)), up);
    let right = [join, q, (20.0, 15.0), (join.0, 15.0)].map(at);
    let right = prism(topo, &right, Some(at(two)), up);
    let whole = boolean(topo, BooleanOp::Fuse, left, right).unwrap();
    let corners = [(0.0, -1.0), (0.0, 13.0), (30.0, 13.0), (30.0, -1.0)]
        .map(|(x, z)| Point3::new(x, -10.0, z));
    let kept = prism(topo, &corners, None, Vec3::new(0.0, 40.0, 0.0));
    boolean(topo, BooleanOp::Intersect, whole, kept).unwrap()
}

#[test]
fn a_block_under_the_join_of_two_walls_has_its_own_side_bared() {
    // Its top is 1.5 under the plate's, and the contact 3: on each wall the
    // foot crosses the contact once, and ends on the join over the band.
    let build = |topo: &mut Topology| {
        let part = two_wall_plate(topo);
        let block = make_box(topo, 7.0, 10.0, 7.5).unwrap();
        transform_solid(topo, block, &Mat4::translation(5.0, -8.0, 3.0)).unwrap();
        boolean(topo, BooleanOp::Fuse, part, block).unwrap()
    };
    // Two rounds and the block's side in two; the plate's flat top, which
    // the fuse leaves in two, is joined.
    let expected = taken_off(3.0, |_| vec![(0.0, 20.0)]);
    check(build, 3.0, 3, expected);
}

/// The plate with its side bulging outwards, from `x = 0` to 20.
fn bulging(topo: &mut Topology) -> SolidId {
    let corners = [(-5.0, 0.0), (20.0, 0.0), (20.0, 15.0), (-5.0, 15.0)];
    let corners = corners.map(|(x, y)| Point3::new(x, y, 0.0));
    let up = Vec3::new(0.0, 0.0, H);
    let whole = prism(topo, &corners, Some(Point3::new(8.0, -3.0, 0.0)), up);
    from_zero_on(topo, whole)
}

/// `part` with a slot cut into that side from `x = 0` to `to`, from `z = 3`
/// up to `top`.
fn with_slot(topo: &mut Topology, part: SolidId, to: f64, top: f64) -> SolidId {
    let slot = [(0.0, 3.0), (to, 3.0), (to, top), (0.0, top)];
    let slot = slot.map(|(x, z)| Point3::new(x, -8.0, z));
    let slot = prism(topo, &slot, None, Vec3::new(0.0, 13.0, 0.0));
    boolean(topo, BooleanOp::Cut, part, slot).unwrap()
}

fn slotted(topo: &mut Topology, to: f64, top: f64) -> SolidId {
    let part = bulging(topo);
    with_slot(topo, part, to, top)
}

#[test]
fn a_slot_over_the_contact_cuts_the_round_off() {
    // The wall ends at the slot over the contact. The round ends at the
    // slot's ceiling there, and the part is the one that is rounded first and
    // slotted after.
    for top in [11.98, 11.8, 11.5] {
        let mut topo = Topology::new();
        let plain = bulging(&mut topo);
        let picks = top_edges(&topo, plain);
        let plain = fillet_v2(&mut topo, plain, &picks, 1.0).unwrap();
        assert!(!picks.is_empty() && plain.failed.is_empty());
        let after = with_slot(&mut topo, plain.solid, 6.0, top);
        let solid = slotted(&mut topo, 6.0, top);
        let picks = top_edges(&topo, solid);
        assert_eq!(picks.len(), 1);
        let result = fillet_v2(&mut topo, solid, &picks, 1.0).unwrap();
        assert!(result.failed.is_empty(), "slot up to {top}");
        let report = validate_solid(&topo, result.solid).unwrap();
        assert!(report.is_valid(), "slot up to {top}: {:?}", report.issues);
        let mesh = tessellate_solid(&topo, result.solid, 0.05).unwrap();
        assert!(is_watertight(&mesh), "slot up to {top}");
        let [left, want] = [result.solid, after].map(|s| solid_volume(&topo, s, 1e-3).unwrap());
        assert!(
            (left - want).abs() < 1e-3,
            "slot up to {top}: {left}, not {want}"
        );
    }
}

#[test]
fn a_slot_that_ends_at_the_contact_leaves_the_round() {
    let mut topo = Topology::new();
    let solid = slotted(&mut topo, 20.0, 11.0001);
    let picks = top_edges(&topo, solid);
    let result = fillet_v2(&mut topo, solid, &picks, 1.0).unwrap();
    assert!(!picks.is_empty() && result.failed.is_empty());
    let report = validate_solid(&topo, result.solid).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    assert!(is_watertight(
        &tessellate_solid(&topo, result.solid, 0.05).unwrap()
    ));
}
