//! A B-spline wall that covers a part of its surface ends at its edges,
//! whatever the range of its surface's knots.
#![allow(clippy::unwrap_used)]

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::knot_ops::curve_split;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::classify::{PointClassification, classify_point};
use brepkit_operations::distance::point_to_solid_distance;
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_topology::Topology;
use brepkit_topology::builder::make_planar_face_from_wire;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::FaceSurface;
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const HEIGHT: f64 = 10.0;

fn poses() -> [(&'static str, Mat4); 3] {
    let turned = Mat4::translation(3.0, -7.0, 2.0) * Mat4::rotation_z(0.7) * Mat4::rotation_x(0.4);
    [
        ("upright", Mat4::identity()),
        ("turned", turned),
        ("mirrored", turned * Mat4::scale(-1.0, 1.0, 1.0)),
    ]
}

/// A cubic arch about 20 wide, its knots from 0 to `last`.
fn arch(last: f64, pose: &Mat4) -> NurbsCurve {
    let points = [
        (10.0, 0.0),
        (12.0, 8.0),
        (4.0, 14.0),
        (-4.0, 14.0),
        (-12.0, 8.0),
        (-10.0, 0.0),
    ];
    let knots = [0.0, 0.0, 0.0, 0.0, 0.3, 0.7, 1.0, 1.0, 1.0, 1.0];
    NurbsCurve::new(
        3,
        knots.map(|k| k * last).to_vec(),
        points
            .map(|(x, y)| pose.mul_point(Point3::new(x, y, 0.0)))
            .to_vec(),
        vec![1.0; points.len()],
    )
    .unwrap()
}

/// A prism on the arch from 30% to 80% of it and a line, its wall on the
/// surface along the whole arch.
fn prism(topo: &mut Topology, arch: &NurbsCurve, last: f64, up: Vec3) -> SolidId {
    let (_, rest) = curve_split(arch, 0.3 * last).unwrap();
    let (bow, _) = curve_split(&rest, 0.8 * last).unwrap();
    let ends = [bow.evaluate(0.3 * last), bow.evaluate(0.8 * last)];
    let [a, b] = ends.map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
    let bow = topo.add_edge(Edge::new(a, b, EdgeCurve::NurbsCurve(bow)));
    let line = topo.add_edge(Edge::new(b, a, EdgeCurve::Line));
    let edges = [bow, line].map(|e| OrientedEdge::new(e, true)).to_vec();
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let base = make_planar_face_from_wire(topo, wire).unwrap();
    let solid = extrude(topo, base, up, HEIGHT).unwrap();

    let walls: Vec<_> = solid_faces(topo, solid)
        .unwrap()
        .into_iter()
        .filter(|&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Nurbs(_)))
        .collect();
    assert_eq!(walls.len(), 1, "spline walls");
    let wall = walls[0];
    let points = arch.control_points();
    // The arch along `u`, and the way up along `v` from the top down, for the
    // normal that `extrude` gives the wall.
    let whole = NurbsSurface::new(
        3,
        1,
        arch.knots().to_vec(),
        vec![0.0, 0.0, 1.0, 1.0],
        points.iter().map(|&p| vec![p + up * HEIGHT, p]).collect(),
        vec![vec![1.0; 2]; points.len()],
    )
    .unwrap();
    topo.face_mut(wall)
        .unwrap()
        .set_surface(FaceSurface::Nurbs(whole));
    solid
}

#[test]
fn a_point_beside_a_trimmed_spline_wall_is_off_the_solid() {
    let mut wrong = Vec::new();
    for last in [1.0, 6.0, 10.0, 20.0, 100.0, 200.0] {
        for (name, pose) in poses() {
            let mut topo = Topology::new();
            let arch = arch(last, &pose);
            let up = pose.mul_point(Point3::new(0.0, 0.0, 1.0))
                - pose.mul_point(Point3::new(0.0, 0.0, 0.0));
            let solid = prism(&mut topo, &arch, last, up);
            let volume = solid_volume(&topo, solid, 1e-3).unwrap();
            let (mut off, mut on) = (0, 0);
            for k in 0..24 {
                let share = (f64::from(k) + 0.5) / 24.0;
                let held = share > 0.3 && share < 0.8;
                for height in [0.9, 4.7, 8.6] {
                    let at = arch.evaluate(share * last) + up * height;
                    let found = classify_point(&topo, solid, at, 0.01, 1e-6).unwrap();
                    let far = point_to_solid_distance(&topo, at, solid).unwrap().distance;
                    if held {
                        on += u32::from(found != PointClassification::OnBoundary || far > 1e-6);
                    } else {
                        off += u32::from(found != PointClassification::Outside || far < 0.1);
                    }
                }
            }
            if on + off > 0 {
                wrong.push(format!(
                    "{name}, knots to {last}: {on} of 36 on the wall, {off} of 36 beside it, \
                     volume {volume}"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
