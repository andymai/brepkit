//! Blocks whose outline turns arcs tighter than the round on their top.
//!
//! The outline is a convex polygon with its corners rounded at `c`, and every
//! edge of the top (or a run of them) is rounded at `r > c`. No ball rolls
//! round such an arc: the rounds of the straight edges beside it meet in a
//! crease that comes down to the arc's axis, and the round passes the corner
//! only below that. It had been refused.
//!
//! What is left is known. The round's section stands in from the wall by
//! `d(z)` at the height `z`, so the part there is the outline inset by `d`:
//! the polygon's lines moved in, and its corners rounded at `c - d` while
//! that is above nothing.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::curves::Circle3D;
use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_entity_counts};
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const HEIGHT: f64 = 20.0;

const SQUARE: [(f64, f64); 4] = [(0.0, 0.0), (40.0, 0.0), (40.0, 30.0), (0.0, 30.0)];

/// Corners that turn by 67, 90, 53, 79 and 71 degrees or so.
const SKEW: [(f64, f64); 5] = [
    (0.0, 0.0),
    (50.0, 0.0),
    (65.0, 35.0),
    (30.0, 60.0),
    (-12.0, 38.0),
];

/// Half the angle the outline turns by at corner `k`.
fn half_turn(corners: &[(f64, f64)], k: usize) -> f64 {
    let n = corners.len();
    let way = |a: (f64, f64), b: (f64, f64)| (b.1 - a.1).atan2(b.0 - a.0);
    let (before, here, after) = (corners[(k + n - 1) % n], corners[k], corners[(k + 1) % n]);
    0.5 * (way(here, after) - way(before, here)).rem_euclid(std::f64::consts::TAU)
}

/// The block, its corners rounded at `bends`, nothing where a bend is zero.
fn block(topo: &mut Topology, corners: &[(f64, f64)], bends: &[f64]) -> SolidId {
    let n = corners.len();
    let at = |(x, y): (f64, f64)| Point3::new(x, y, 0.0);
    let mut stops = Vec::new();
    for k in 0..n {
        let p = at(corners[k]);
        let before = (at(corners[(k + n - 1) % n]) - p).normalize().unwrap();
        let after = (at(corners[(k + 1) % n]) - p).normalize().unwrap();
        let back = bends[k] * half_turn(corners, k).tan();
        let a = topo.add_vertex(Vertex::new(p + before * back, 1e-7));
        if bends[k] == 0.0 {
            stops.push((a, a, None));
            continue;
        }
        let b = topo.add_vertex(Vertex::new(p + after * back, 1e-7));
        let inward = Vec3::new(0.0, 0.0, 1.0).cross(-before);
        let centre = p + before * back + inward * bends[k];
        let circle = Circle3D::new(centre, Vec3::new(0.0, 0.0, 1.0), bends[k]).unwrap();
        stops.push((a, b, Some(circle)));
    }
    let mut edges = Vec::new();
    for k in 0..n {
        let (a, b, arc) = stops[k].clone();
        if let Some(circle) = arc {
            edges.push(Edge::new(a, b, EdgeCurve::Circle(circle)));
        }
        edges.push(Edge::new(b, stops[(k + 1) % n].0, EdgeCurve::Line));
    }
    let edges = edges
        .into_iter()
        .map(|edge| OrientedEdge::new(topo.add_edge(edge), true))
        .collect();
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let up = Vec3::new(0.0, 0.0, 1.0);
    let face = topo.add_face(Face::new(
        wire,
        Vec::new(),
        FaceSurface::Plane { normal: up, d: 0.0 },
    ));
    extrude(topo, face, up, HEIGHT).unwrap()
}

/// The edges of the top, those with a point of `but` on them left out.
fn top_edges(topo: &Topology, solid: SolidId, but: &[(f64, f64)]) -> Vec<EdgeId> {
    solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .filter(|&e| {
            let m = middle(topo, e);
            (m.z() - HEIGHT).abs() < 1e-9
                && !but
                    .iter()
                    .any(|&(x, y)| (m - Point3::new(x, y, HEIGHT)).length() < 1e-6)
        })
        .collect()
}

/// The integral over the round's height of `part(d)`, the area left at the
/// inset `d`.
fn over_round(r: f64, part: impl Fn(f64) -> f64) -> f64 {
    // Simpson's rule over the section's angle.
    let n = 4000;
    let f = |k: i32| {
        let t = std::f64::consts::FRAC_PI_2 * f64::from(k) / f64::from(n);
        part(r * (1.0 - t.cos())) * r * t.cos()
    };
    let sum: f64 = (0..=n)
        .map(|k| {
            let w = match k {
                0 => 1.0,
                _ if k == n => 1.0,
                _ if k % 2 == 1 => 4.0,
                _ => 2.0,
            };
            w * f(k)
        })
        .sum();
    sum * std::f64::consts::FRAC_PI_2 / f64::from(n) / 3.0
}

/// The area a corner rounded at `c` lacks of a sharp one.
fn lacking(half: f64, c: f64) -> f64 {
    let c = c.max(0.0);
    c * c * (half.tan() - half)
}

/// The volume left where the whole top is rounded at `r`.
fn rounded_all_round(corners: &[(f64, f64)], bends: &[f64], r: f64) -> f64 {
    let n = corners.len();
    let (mut area, mut girth) = (0.0, 0.0);
    for k in 0..n {
        let (a, b) = (corners[k], corners[(k + 1) % n]);
        area += 0.5 * (a.0 * b.1 - b.0 * a.1);
        girth += (b.0 - a.0).hypot(b.1 - a.1);
    }
    let halves: Vec<f64> = (0..n).map(|k| half_turn(corners, k)).collect();
    let tans: f64 = halves.iter().map(|h| h.tan()).sum();
    let left = |d: f64| {
        let lack: f64 = halves
            .iter()
            .zip(bends)
            .map(|(&h, &c)| lacking(h, c - d))
            .sum();
        area - girth * d + tans * d * d - lack
    };
    left(0.0) * (HEIGHT - r) + over_round(r, left)
}

/// Rounds `edges` at `r` and checks the result's volume, and its faces.
fn check(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    r: f64,
    expected: f64,
    faces: usize,
) {
    let result = fillet_v2(topo, solid, edges, r).unwrap();
    assert!(result.failed.is_empty(), "r {r}: {:?}", result.failed);
    let report = validate_solid(topo, result.solid).unwrap();
    assert!(report.is_valid(), "r {r}: {:?}", report.issues);
    let volume = solid_volume(topo, result.solid, 0.01).unwrap();
    assert!(
        (volume - expected).abs() < 1e-5 * expected,
        "r {r}: {volume} for {expected}"
    );
    let mesh = tessellate_solid(topo, result.solid, 0.05).unwrap();
    assert!(is_watertight(&mesh), "r {r}: open mesh");
    let (f, _, _) = solid_entity_counts(topo, result.solid).unwrap();
    assert_eq!(f, faces, "r {r}");
}

const ON_MIRROR: Point3 = Point3::new(3.0, 1.0, -2.0);
const MIRROR: Vec3 = Vec3::new(0.6, 0.0, 0.8);

fn turn() -> Mat4 {
    Mat4::translation(31.0, -17.0, 8.0)
        * Mat4::rotation_x(0.7)
        * Mat4::rotation_y(-0.4)
        * Mat4::rotation_z(1.1)
}

/// The three ways the part is given: as built, turned, and mirrored.
fn poses(topo: &mut Topology, build: impl Fn(&mut Topology) -> SolidId) -> [SolidId; 3] {
    let built = build(topo);
    let turned = build(topo);
    transform_solid(topo, turned, &turn()).unwrap();
    let whole = build(topo);
    let mirrored = mirror(topo, whole, ON_MIRROR, MIRROR).unwrap();
    [built, turned, mirrored]
}

/// The middle of an edge.
fn middle(topo: &Topology, e: EdgeId) -> Point3 {
    let edge = topo.edge(e).unwrap();
    let [a, b] = [edge.start(), edge.end()].map(|v| topo.vertex(v).unwrap().point());
    let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
    edge.curve()
        .evaluate_with_endpoints(f64::midpoint(t0, t1), a, b)
}

/// The edges of pose `k` that `edges` of the first are.
fn same_edges(topo: &Topology, solids: [SolidId; 3], edges: &[EdgeId], k: usize) -> Vec<EdgeId> {
    let moved = |p: Point3| match k {
        0 => p,
        1 => turn().mul_point(p),
        _ => p - MIRROR * (2.0 * (p - ON_MIRROR).dot(MIRROR)),
    };
    let own = solid_edges(topo, solids[k]).unwrap();
    edges
        .iter()
        .map(|&e| {
            let at = moved(middle(topo, e));
            *own.iter()
                .find(|&&f| (middle(topo, f) - at).length() < 1e-6)
                .unwrap()
        })
        .collect()
}

fn check_all_round(corners: &[(f64, f64)], bends: &[f64], r: f64) {
    let mut topo = Topology::new();
    let solids = poses(&mut topo, |topo| block(topo, corners, bends));
    let edges = top_edges(&topo, solids[0], &[]);
    let expected = rounded_all_round(corners, bends, r);
    // The top and the floor; a wall and a round to each line; a wall and a
    // band to each corner.
    let faces = 2 + 4 * corners.len();
    for (k, solid) in solids.into_iter().enumerate() {
        let own = same_edges(&topo, solids, &edges, k);
        check(&mut topo, solid, &own, r, expected, faces);
    }
}

#[test]
fn a_whole_top_past_four_square_corners() {
    for (c, r) in [(3.0, 3.5), (3.0, 6.0), (5.0, 10.0), (0.5, 8.0)] {
        check_all_round(&SQUARE, &[c; 4], r);
    }
}

#[test]
fn a_whole_top_past_corners_of_any_turn() {
    for (c, r) in [(4.0, 5.0), (4.0, 9.0), (2.0, 12.0)] {
        check_all_round(&SKEW, &[c; 5], r);
    }
}

/// Three sides of the top: two corners tighter than the round, the rounds
/// ending on the fourth side.
#[test]
fn a_run_of_edges_past_two_tight_corners() {
    let bends = [0.0, 5.0, 5.0, 0.0];
    for r in [6.0, 10.0] {
        let mut topo = Topology::new();
        let solids = poses(&mut topo, |topo| block(topo, &SQUARE, &bends));
        let edges = top_edges(&topo, solids[0], &[(0.0, 15.0)]);
        assert_eq!(edges.len(), 5);
        let quarter = std::f64::consts::FRAC_PI_4;
        let left = |d: f64| (40.0 - d) * (30.0 - 2.0 * d) - 2.0 * lacking(quarter, 5.0 - d);
        let expected = left(0.0) * (HEIGHT - r) + over_round(r, left);
        for (k, solid) in solids.into_iter().enumerate() {
            let own = same_edges(&topo, solids, &edges, k);
            check(&mut topo, solid, &own, r, expected, 8 + 5);
        }
    }
}

/// A hole under the corner's round is not one it can be built past: what
/// comes back is refused, or right.
#[test]
fn a_hole_in_the_corner_is_not_built_over() {
    use brepkit_operations::boolean::{BooleanOp, boolean};
    use brepkit_operations::primitives::make_cylinder;
    let mut topo = Topology::new();
    let whole = block(&mut topo, &SQUARE, &[5.0; 4]);
    let pin = make_cylinder(&mut topo, 1.0, 40.0).unwrap();
    transform_solid(&mut topo, pin, &Mat4::translation(4.5, 4.5, -10.0)).unwrap();
    let solid = boolean(&mut topo, BooleanOp::Cut, whole, pin).unwrap();
    let edges: Vec<EdgeId> = top_edges(&topo, solid, &[])
        .into_iter()
        .filter(|&e| {
            let edge = topo.edge(e).unwrap();
            edge.start() != edge.end()
        })
        .collect();
    let Ok(result) = fillet_v2(&mut topo, solid, &edges, 10.0) else {
        return;
    };
    assert!(!result.failed.is_empty());
}
