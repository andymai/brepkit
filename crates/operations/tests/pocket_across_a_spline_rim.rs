//! A drilled plate whose outline runs round a B-spline arch, pocketed from
//! below by a box that crosses the arch. The box cuts the plate's bottom face
//! along a U whose two legs end on the arch's B-spline edges. The bottom face
//! has a hole, so its outline reaches the splitter whole, and its B-spline
//! edges were never split where the legs end on them (only lines, circles and
//! ellipses were): the legs dangled, were dropped as pendants, and the face
//! stood whole, so the cut fell back to a mesh. The cut is exact, valid, and
//! with the intersection makes up the plate. A second box stands on a chord
//! between two points of one B-spline edge, whose ends split that edge too.
//! Each case runs upright, turned and mirrored; the pockets' volumes come from
//! the arch's own curves and points either side of each pocket's walls read
//! where they lie.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::classify::{PointClassification, classify_point};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cylinder};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

fn poses() -> [(&'static str, Mat4); 3] {
    [
        ("upright", Mat4::identity()),
        (
            "turned",
            Mat4::translation(3.0, -2.0, 1.0) * Mat4::rotation_x(0.4) * Mat4::rotation_z(0.6),
        ),
        (
            "mirrored",
            Mat4::translation(1.0, 0.5, -2.0) * Mat4::scale(1.0, -1.0, 1.0),
        ),
    ]
}

fn arch(x: f64) -> f64 {
    43.35 + 30.65 * (1.0 - (x / 25.0).powi(2)).sqrt()
}

/// The arch's half from `x = from` to `x = to`, a cubic through nine of its
/// points.
fn arch_half(from: f64, to: f64) -> NurbsCurve {
    let pts: Vec<Point3> = (0..=8)
        .map(|i| {
            let x = from + (to - from) * f64::from(i) / 8.0;
            Point3::new(x, arch(x), 0.0)
        })
        .collect();
    brepkit_math::nurbs::fitting::interpolate(&pts, 3).unwrap()
}

/// The plate: a 50 wide outline from y = -24 up to y = 43.35, closed above by
/// an arch rising to y = 74 (two B-spline halves meeting at its top), 4 thick,
/// drilled through below the arch.
fn drilled_arch_plate(topo: &mut Topology, pose: Mat4) -> SolidId {
    let corners = [
        Point3::new(-25.0, -24.0, 0.0),
        Point3::new(25.0, -24.0, 0.0),
        Point3::new(25.0, 43.35, 0.0),
        Point3::new(0.0, 74.0, 0.0),
        Point3::new(-25.0, 43.35, 0.0),
    ];
    let v: Vec<_> = corners
        .iter()
        .map(|&p| topo.add_vertex(Vertex::new(p, 1e-7)))
        .collect();
    let edges = [
        topo.add_edge(Edge::new(v[0], v[1], EdgeCurve::Line)),
        topo.add_edge(Edge::new(v[1], v[2], EdgeCurve::Line)),
        topo.add_edge(Edge::new(
            v[2],
            v[3],
            EdgeCurve::NurbsCurve(arch_half(25.0, 0.0)),
        )),
        topo.add_edge(Edge::new(
            v[3],
            v[4],
            EdgeCurve::NurbsCurve(arch_half(0.0, -25.0)),
        )),
        topo.add_edge(Edge::new(v[4], v[0], EdgeCurve::Line)),
    ];
    let wire = topo.add_wire(
        Wire::new(
            edges.iter().map(|&e| OrientedEdge::new(e, true)).collect(),
            true,
        )
        .unwrap(),
    );
    let face = topo.add_face(Face::new(
        wire,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        },
    ));
    let plate = extrude(topo, face, Vec3::new(0.0, 0.0, 1.0), 4.0).unwrap();
    let drill = make_cylinder(topo, 3.0, 8.0).unwrap();
    transform_solid(topo, drill, &Mat4::translation(0.0, -10.0, -2.0)).unwrap();
    let plate = boolean(topo, BooleanOp::Cut, plate, drill).unwrap();
    transform_solid(topo, plate, &pose).unwrap();
    plate
}

/// A box over `x` in [-8, 8] from `y` = 5 past the arch's top, standing 2 into
/// the plate from below.
fn pocket(topo: &mut Topology, pose: Mat4) -> SolidId {
    let b = make_box(topo, 16.0, 80.0, 4.0).unwrap();
    transform_solid(topo, b, &(pose * Mat4::translation(-8.0, 5.0, -2.0))).unwrap();
    b
}

/// The chord between the arch's points at `x` = 5 and 20, both on its right
/// half: a point of it and its unit direction.
fn chord() -> (Point3, Vec3) {
    let a = Point3::new(5.0, arch(5.0), 0.0);
    let b = Point3::new(20.0, arch(20.0), 0.0);
    (a, (b - a).normalize().unwrap())
}

/// A box standing 2 into the plate from below whose side lies on the chord,
/// over the part of the plate between the chord and the arch.
fn chord_pocket(topo: &mut Topology, pose: Mat4) -> SolidId {
    let (a, dir) = chord();
    let b = make_box(topo, 60.0, 30.0, 4.0).unwrap();
    let corner = a - dir * 20.0;
    let place = pose
        * Mat4::translation(corner.x(), corner.y(), -2.0)
        * Mat4::rotation_z(dir.y().atan2(dir.x()));
    transform_solid(topo, b, &place).unwrap();
    b
}

/// The area of the polygon through `pts`, closed.
fn area(pts: &[(f64, f64)]) -> f64 {
    let n = pts.len();
    0.5 * (0..n)
        .map(|i| {
            let (p, q) = (pts[i], pts[(i + 1) % n]);
            p.0 * q.1 - q.0 * p.1
        })
        .sum::<f64>()
        .abs()
}

/// The parameter where `f` changes sign between `lo` and `hi`.
fn root(f: impl Fn(f64) -> f64, mut lo: f64, mut hi: f64) -> f64 {
    let positive = f(hi) > 0.0;
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if (f(mid) > 0.0) == positive {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

fn domain(c: &NurbsCurve) -> (f64, f64) {
    let k = c.knots();
    (k[c.degree()], k[k.len() - 1 - c.degree()])
}

/// `n + 1` points of `c` from parameter `t0` to `t1`, in the plane.
fn trace(c: &NurbsCurve, t0: f64, t1: f64, n: u32) -> Vec<(f64, f64)> {
    (0..=n)
        .map(|k| {
            let p = c.evaluate(t0 + (t1 - t0) * f64::from(k) / f64::from(n));
            (p.x(), p.y())
        })
        .collect()
}

/// The volume the U pocket takes out of the plate: 2 deep over `x` in
/// [-8, 8] from `y` = 5 up to the arch's curves.
fn u_pocket_volume() -> f64 {
    let (right, left) = (arch_half(25.0, 0.0), arch_half(0.0, -25.0));
    let (r0, r1) = domain(&right);
    let (l0, l1) = domain(&left);
    let at8 = root(|t| right.evaluate(t).x() - 8.0, r0, r1);
    let at_minus8 = root(|t| left.evaluate(t).x() + 8.0, l0, l1);
    let mut outline = trace(&right, at8, r1, 20_000);
    outline.extend(trace(&left, l0, at_minus8, 20_000));
    outline.push((-8.0, 5.0));
    outline.push((8.0, 5.0));
    2.0 * area(&outline)
}

/// The arch's right half past the chord: its parameters where it crosses
/// the chord, and its parameter furthest past it with that distance.
fn past_chord() -> (f64, f64, f64, f64) {
    let right = arch_half(25.0, 0.0);
    let (a, dir) = chord();
    let normal = Vec3::new(-dir.y(), dir.x(), 0.0);
    let past = |t: f64| (right.evaluate(t) - a).dot(normal);
    let (r0, r1) = domain(&right);
    let samples: Vec<f64> = (0..=2000)
        .map(|k| r0 + (r1 - r0) * f64::from(k) / 2000.0)
        .collect();
    let crossings: Vec<f64> = samples
        .windows(2)
        .filter(|w| (past(w[0]) > 0.0) != (past(w[1]) > 0.0))
        .map(|w| root(past, w[0], w[1]))
        .collect();
    assert_eq!(crossings.len(), 2, "the chord crosses the arch twice");
    let furthest = samples
        .iter()
        .copied()
        .max_by(|&s, &t| past(s).total_cmp(&past(t)))
        .unwrap();
    (crossings[0], crossings[1], furthest, past(furthest))
}

/// The volume the chord pocket takes out of the plate: 2 deep between the
/// chord and the arch.
fn chord_pocket_volume() -> f64 {
    let (t0, t1, _, _) = past_chord();
    2.0 * area(&trace(&arch_half(25.0, 0.0), t0, t1, 20_000))
}

/// Whether `solid` came out exact: a few faces, a B-spline wall among them.
/// A mesh fallback gives hundreds of plane facets and no B-spline face.
fn exact(topo: &Topology, solid: SolidId) -> bool {
    let faces = solid_faces(topo, solid).unwrap();
    faces.len() < 40
        && faces
            .iter()
            .any(|&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Nurbs(_)))
}

/// Cuts and intersects the posed plate with the posed tool, and checks both
/// results exact and valid, the cut's volume against the plate less
/// `removed`, and each `(point, removed)` probe in both.
fn check(
    pose_name: &str,
    pose: Mat4,
    tool: fn(&mut Topology, Mat4) -> SolidId,
    removed: f64,
    probes: &[(Point3, bool)],
) {
    let mut topo = Topology::new();
    let plate = drilled_arch_plate(&mut topo, pose);
    let plate_volume = solid_volume(&topo, plate, 0.001).unwrap();

    let t = tool(&mut topo, pose);
    let cut = boolean(&mut topo, BooleanOp::Cut, plate, t).unwrap();
    assert!(exact(&topo, cut), "{pose_name}: cut fell back to a mesh");
    let report = validate_solid(&topo, cut).unwrap();
    assert!(report.is_valid(), "{pose_name}: {:?}", report.issues);

    let plate = drilled_arch_plate(&mut topo, pose);
    let t = tool(&mut topo, pose);
    let common = boolean(&mut topo, BooleanOp::Intersect, plate, t).unwrap();
    assert!(
        exact(&topo, common),
        "{pose_name}: intersection fell back to a mesh"
    );
    let report = validate_solid(&topo, common).unwrap();
    assert!(report.is_valid(), "{pose_name}: {:?}", report.issues);

    let cut_volume = solid_volume(&topo, cut, 0.001).unwrap();
    let common_volume = solid_volume(&topo, common, 0.001).unwrap();
    assert!(
        (common_volume - removed).abs() < 1e-6 * plate_volume,
        "{pose_name}: pocket {common_volume} != {removed}"
    );
    assert!(
        (cut_volume - (plate_volume - removed)).abs() < 1e-6 * plate_volume,
        "{pose_name}: cut {cut_volume} != plate {plate_volume} less {removed}"
    );

    let read = |solid: SolidId, p: Point3| classify_point(&topo, solid, p, 0.01, 1e-6).unwrap();
    for &(p, gone) in probes {
        let q = pose.mul_point(p);
        let (in_cut, in_common) = if gone {
            (PointClassification::Outside, PointClassification::Inside)
        } else {
            (PointClassification::Inside, PointClassification::Outside)
        };
        assert_eq!(read(cut, q), in_cut, "{pose_name}: cut at {p:?}");
        assert_eq!(read(common, q), in_common, "{pose_name}: common at {p:?}");
    }
}

#[test]
fn a_pocket_across_a_spline_arch_cuts_exactly() {
    let probes = [
        (Point3::new(7.5, arch(7.5) - 1.0, 1.0), true),
        (Point3::new(-7.5, arch(-7.5) - 1.0, 1.0), true),
        (Point3::new(8.5, arch(8.5) - 1.0, 1.0), false),
        (Point3::new(-8.5, arch(-8.5) - 1.0, 1.0), false),
        (Point3::new(0.0, 30.0, 1.0), true),
        (Point3::new(0.0, 30.0, 3.0), false),
        (Point3::new(0.0, 4.5, 1.0), false),
    ];
    for (name, pose) in poses() {
        check(name, pose, pocket, u_pocket_volume(), &probes);
    }
}

#[test]
fn a_pocket_along_a_chord_of_one_spline_edge_cuts_exactly() {
    let (_, _, furthest, depth) = past_chord();
    let (_, dir) = chord();
    let inward = Vec3::new(dir.y(), -dir.x(), 0.0);
    let crown = arch_half(25.0, 0.0).evaluate(furthest);
    let mid = crown + inward * (0.5 * depth);
    let probes = [
        (Point3::new(mid.x(), mid.y(), 1.0), true),
        (Point3::new(mid.x(), mid.y(), 3.0), false),
        (
            crown + inward * (depth + 0.5) + Vec3::new(0.0, 0.0, 1.0),
            false,
        ),
    ];
    for (name, pose) in poses() {
        check(name, pose, chord_pocket, chord_pocket_volume(), &probes);
    }
}
