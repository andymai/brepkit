//! Points beside the B-spline edge of a flat face lie on the side of the curve
//! itself, not of chords drawn along it.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_check::classify::face_contains_each;
use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::predicates::point_in_polygon;
use brepkit_math::vec::{Point2, Point3, Vec3};
use brepkit_operations::classify::{PointClassification, classify_point};
use brepkit_operations::extrude::extrude;
use brepkit_operations::primitives::{make_cone, make_torus};
use brepkit_operations::split::split;
use brepkit_operations::transform::transform_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::make_planar_face_from_wire;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire, WireId};

fn poses() -> [(&'static str, Mat4); 3] {
    let turned = Mat4::translation(3.0, -7.0, 2.0) * Mat4::rotation_z(0.7) * Mat4::rotation_x(0.4);
    [
        ("upright", Mat4::identity()),
        ("turned", turned),
        ("mirrored", turned * Mat4::scale(-1.0, 1.0, 1.0)),
    ]
}

/// A closed cubic about 40 by 26 in the plane z = 0, `size` times over.
fn outline(size: f64) -> NurbsCurve {
    let points = [
        (20.0, 0.0),
        (20.0, 12.0),
        (0.0, 14.0),
        (-20.0, 12.0),
        (-20.0, -12.0),
        (0.0, -14.0),
        (20.0, -12.0),
        (20.0, 0.0),
    ]
    .map(|(x, y)| Point3::new(x * size, y * size, 0.0));
    let knots = vec![0.0, 0.0, 0.0, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.0, 1.0, 1.0];
    NurbsCurve::new(3, knots, points.to_vec(), vec![1.0; 8]).unwrap()
}

fn closed_wire(topo: &mut Topology, curve: &NurbsCurve, pose: &Mat4) -> WireId {
    let points = curve.control_points().iter().map(|&p| pose.mul_point(p));
    let posed = NurbsCurve::new(
        curve.degree(),
        curve.knots().to_vec(),
        points.collect(),
        curve.weights().to_vec(),
    )
    .unwrap();
    let start = topo.add_vertex(Vertex::new(posed.evaluate(0.0), 1e-7));
    let edge = topo.add_edge(Edge::new(start, start, EdgeCurve::NurbsCurve(posed)));
    topo.add_wire(Wire::new(vec![OrientedEdge::new(edge, true)], true).unwrap())
}

/// The region of `outline(1.0)`, with a hole a quarter as large where asked.
fn face(topo: &mut Topology, pose: &Mat4, holed: bool) -> FaceId {
    let outer = closed_wire(topo, &outline(1.0), pose);
    let face = make_planar_face_from_wire(topo, outer).unwrap();
    if holed {
        let hole = closed_wire(topo, &outline(0.25), pose);
        topo.face_mut(face).unwrap().inner_wires_mut().push(hole);
    }
    face
}

#[test]
fn a_flat_face_ends_at_its_spline_edge_and_not_at_its_chords() {
    for (name, pose) in poses() {
        for holed in [false, true] {
            let mut topo = Topology::new();
            let face = face(&mut topo, &pose, holed);
            let mut points = Vec::new();
            let mut wanted = Vec::new();
            for (size, inward) in [(1.0, 1.0), (0.25, -1.0)] {
                let curve = outline(size);
                for k in 0..200 {
                    let t = (f64::from(k) + 0.5) / 200.0;
                    let on = curve.evaluate(t);
                    let along = curve.tangent(t).unwrap();
                    let left = Vec3::new(-along.y(), along.x(), 0.0);
                    for off in [1e-5, 1e-3, 1e-1] {
                        for side in [1.0, -1.0] {
                            points.push(pose.mul_point(on + left * (side * off)));
                            wanted.push((size < 1.0 && !holed) || side * inward > 0.0);
                        }
                    }
                }
            }
            let held = face_contains_each(&topo, face, &points).unwrap();
            let wrong = held.iter().zip(&wanted).filter(|(a, b)| a != b).count();
            assert_eq!(wrong, 0, "{name}, holed {holed}: of {} points", held.len());
        }
    }
}

/// 0.01 below the prism's base and 0.03 inside its outline, a ray up through
/// the base and out through the wall met the wall alone.
#[test]
fn a_point_beside_a_spline_rim_lies_on_its_side_of_the_base() {
    for (name, pose) in poses() {
        let mut topo = Topology::new();
        let base = face(&mut topo, &pose, false);
        let up =
            pose.mul_point(Point3::new(0.0, 0.0, 1.0)) - pose.mul_point(Point3::new(0.0, 0.0, 0.0));
        let prism = extrude(&mut topo, base, up, 40.0).unwrap();
        let (x, y) = (19.971_269_123_803_925, 0.606_290_241_876_821_5);
        for (z, wanted) in [
            (-0.01, PointClassification::Outside),
            (0.01, PointClassification::Inside),
        ] {
            let at = pose.mul_point(Point3::new(x, y, z));
            let found = classify_point(&topo, prism, at, 0.01, 1e-6).unwrap();
            assert_eq!(found, wanted, "{name}, z = {z}");
        }
    }
}

/// Points along the rim of the solid's flat face on the plane through `at`,
/// each a little off the rim along an axis.
fn beside_the_cut(topo: &Topology, solid: SolidId, at: Point3, normal: Vec3) -> Vec<Point3> {
    let normal = normal.normalize().unwrap();
    let mut points = Vec::new();
    for face in solid_faces(topo, solid).unwrap() {
        let face = topo.face(face).unwrap();
        let FaceSurface::Plane { normal: n, d } = face.surface() else {
            continue;
        };
        if n.dot(normal).abs() < 1.0 - 1e-9
            || (n.dot(at - Point3::new(0.0, 0.0, 0.0)) - d).abs() > 1e-6
        {
            continue;
        }
        for oe in topo.wire(face.outer_wire()).unwrap().edges() {
            let edge = topo.edge(oe.edge()).unwrap();
            let point = |v| topo.vertex(v).unwrap().point();
            let (a, b) = (point(edge.start()), point(edge.end()));
            let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
            for k in 0..60 {
                let t = t0 + (t1 - t0) * (f64::from(k) + 0.37) / 60.0;
                let on = edge.curve().evaluate_with_endpoints(t, a, b);
                for off in [1e-3, -1e-3, 1e-2, -1e-2] {
                    points.push(on + Vec3::new(off, 0.0, 0.0));
                    points.push(on + Vec3::new(0.0, off, 0.0));
                    points.push(on + Vec3::new(0.0, 0.0, off));
                }
            }
        }
    }
    points
}

/// Cuts `solid` by the plane through `at`, and reads points beside the cut's
/// rim against `inside`, the solid's own clearance: positive in it.
fn cut_reads_right(
    topo: &mut Topology,
    solid: SolidId,
    (at, normal): (Point3, Vec3),
    inside: impl Fn(Point3) -> f64,
) {
    let half = split(topo, solid, at, normal).unwrap().positive;
    let points = beside_the_cut(topo, half, at, normal);
    let normal = normal.normalize().unwrap();
    let wanted: Vec<(Point3, bool)> = points
        .into_iter()
        .map(|p| (p, inside(p).min(normal.dot(p - at))))
        .filter(|(_, clear)| clear.abs() > 2e-4)
        .map(|(p, clear)| (p, clear > 0.0))
        .collect();
    assert!(wanted.len() > 300, "{} points", wanted.len());
    let mut wrong = Vec::new();
    let mut back = Mat4::identity();
    for (name, pose) in poses() {
        transform_solid(topo, half, &(pose * back)).unwrap();
        back = pose.inverse().unwrap();
        for &(p, held) in &wanted {
            let found = classify_point(topo, half, pose.mul_point(p), 0.01, 1e-6).unwrap();
            if (found == PointClassification::Inside) != held {
                wrong.push((name, p, found));
            }
        }
    }
    let count = |name| wrong.iter().filter(|w| w.0 == name).count();
    assert!(
        wrong.is_empty(),
        "of {} points: {} upright, {} turned, {} mirrored wrong, first {:?}",
        wanted.len(),
        count("upright"),
        count("turned"),
        count("mirrored"),
        wrong[0],
    );
}

#[test]
fn a_cut_through_a_cone_reads_right_beside_its_rim() {
    let mut topo = Topology::new();
    let cone = make_cone(&mut topo, 10.0, 2.0, 20.0).unwrap();
    let cut = (Point3::new(3.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
    cut_reads_right(&mut topo, cone, cut, |p| {
        let slant = 1.0_f64.hypot(0.4);
        let wall = (10.0 - 0.4 * p.z() - p.x().hypot(p.y())) / slant;
        wall.min(p.z()).min(20.0 - p.z())
    });
}

#[test]
fn a_cut_through_a_ring_reads_right_beside_its_rim() {
    let mut topo = Topology::new();
    let ring = make_torus(&mut topo, 10.0, 3.0, 32).unwrap();
    let cut = (Point3::new(8.5, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
    cut_reads_right(&mut topo, ring, cut, |p| {
        3.0 - (p.x().hypot(p.y()) - 10.0).hypot(p.z())
    });
}

#[test]
fn a_slanted_cut_through_a_spline_prism_reads_right_beside_its_rim() {
    let mut topo = Topology::new();
    let base = face(&mut topo, &Mat4::identity(), false);
    let prism = extrude(&mut topo, base, Vec3::new(0.0, 0.0, 1.0), 60.0).unwrap();
    let curve = outline(1.0);
    let rim: Vec<Point2> = (0..4000)
        .map(|k| curve.evaluate(f64::from(k) / 4000.0))
        .map(|p| Point2::new(p.x(), p.y()))
        .collect();
    let cut = (Point3::new(1.0, 0.5, 30.0), Vec3::new(1.0, -0.3, 0.8));
    cut_reads_right(&mut topo, prism, cut, |p| {
        let q = Point2::new(p.x(), p.y());
        let off = (0..rim.len())
            .map(|i| {
                let (a, b) = (rim[i], rim[(i + 1) % rim.len()]);
                let along = b - a;
                let t = ((q - a).dot(along) / along.dot(along)).clamp(0.0, 1.0);
                (q - (a + along * t)).length()
            })
            .fold(f64::INFINITY, f64::min);
        let wall = if point_in_polygon(q, &rim) { off } else { -off };
        wall.min(p.z()).min(60.0 - p.z())
    });
}
