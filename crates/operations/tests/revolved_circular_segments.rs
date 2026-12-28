//! Circular segments revolved part way about an axis they clear, their rims
//! kept as the splines the revolve makes or written as circles, as files
//! write them: the skin measures its exact area and the solid its Pappus
//! volume, however far round the tube and the ring the walls run.
#![allow(clippy::unwrap_used)]

use brepkit_math::curves::Circle3D;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::measure::{solid_surface_area, solid_volume};
use brepkit_operations::revolve::revolve;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::explorer::solid_edges;
use brepkit_topology::face::{Face, FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const RING: f64 = 10.0;
const TUBE: f64 = 2.0;

/// The segment of a circle of radius `TUBE` about `(RING, 0, 0)` in `y = 0`,
/// its arc `arc` long about the tube angle `middle`, closed by its chord.
fn segment(topo: &mut Topology, middle: f64, arc: f64) -> FaceId {
    let center = Point3::new(RING, 0.0, 0.0);
    let facing = Vec3::new(0.0, -1.0, 0.0);
    let [from, to] = [middle - arc / 2.0, middle + arc / 2.0].map(|v: f64| {
        let at = center + Vec3::new(v.cos(), 0.0, v.sin()) * TUBE;
        topo.add_vertex(Vertex::new(at, 1e-7))
    });
    let circle = Circle3D::new(center, facing, TUBE).unwrap();
    let edges = [
        Edge::new(from, to, EdgeCurve::Circle(circle)),
        Edge::new(to, from, EdgeCurve::Line),
    ]
    .map(|edge| OrientedEdge::new(topo.add_edge(edge), true));
    let wire = topo.add_wire(Wire::new(edges.to_vec(), true).unwrap());
    let plane = FaceSurface::Plane {
        normal: facing,
        d: 0.0,
    };
    topo.add_face(Face::new(wire, vec![], plane))
}

/// Puts each rim of the solid, a spline once round part of a circle about z,
/// on that circle.
fn write_rims_as_circles(topo: &mut Topology, solid: SolidId) {
    for id in solid_edges(topo, solid).unwrap() {
        let edge = topo.edge(id).unwrap();
        let EdgeCurve::NurbsCurve(rim) = edge.curve() else {
            continue;
        };
        let start = topo.vertex(edge.start()).unwrap().point();
        let (from, to) = rim.domain();
        let forward = (rim.evaluate(from) - start).length() < 1e-9;
        let up = Vec3::new(0.0, 0.0, if forward { 1.0 } else { -1.0 });
        let center = Point3::new(0.0, 0.0, start.z());
        let circle = Circle3D::new(center, up, start.x().hypot(start.y())).unwrap();
        for t in [0.2, 0.7].map(|s: f64| s.mul_add(to - from, from)) {
            let p = rim.evaluate(t);
            assert!((circle.evaluate(circle.project(p)) - p).length() < 1e-9);
        }
        topo.edge_mut(id)
            .unwrap()
            .set_curve(EdgeCurve::Circle(circle));
    }
}

#[test]
fn a_part_turn_of_a_segment_measures_its_skin_and_volume() {
    let mut wrong = Vec::new();
    for turn in [90.0_f64, 200.0, 300.0] {
        for middle in [0.0_f64, 75.0, 180.0, 217.0] {
            for arc in [60.0_f64, 170.0, 200.0, 250.0, 300.0] {
                let label = format!("turn {turn}, middle {middle}, arc {arc}");
                let [turn, middle, arc] = [turn, middle, arc].map(f64::to_radians);
                let mut topo = Topology::new();
                let profile = segment(&mut topo, middle, arc);
                let origin = Point3::new(0.0, 0.0, 0.0);
                let up = Vec3::new(0.0, 0.0, 1.0);
                let solid = revolve(&mut topo, profile, origin, up, turn).unwrap();

                let (half, out) = (arc / 2.0, middle.cos());
                let area = TUBE * TUBE * (arc - arc.sin()) / 2.0;
                let tube = TUBE * RING.mul_add(arc, 2.0 * TUBE * half.sin() * out);
                let chord = 2.0 * TUBE * half.sin() * (TUBE * half.cos()).mul_add(out, RING);
                let skin = turn.mul_add(tube + chord, 2.0 * area);
                let moment = 2.0 / 3.0 * (TUBE * half.sin()).powi(3) * out;
                let truth = turn * area.mul_add(RING, moment);
                for rims in ["splines", "circles"] {
                    if rims == "circles" {
                        write_rims_as_circles(&mut topo, solid);
                    }
                    let report = validate_solid(&topo, solid).unwrap();
                    assert!(report.is_valid(), "{label}, {rims}: {:?}", report.issues);
                    for (what, read, exact) in [
                        (
                            "skin",
                            solid_surface_area(&topo, solid, 0.01).unwrap(),
                            skin,
                        ),
                        ("volume", solid_volume(&topo, solid, 0.01).unwrap(), truth),
                    ] {
                        if (read - exact).abs() > 1e-9 * exact {
                            wrong.push(format!("{label}, {rims}: {what} {read}, not {exact}"));
                        }
                    }
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}
