//! A pin cut through a flange beside a taller hub, its ends level with the
//! hub's: it misses the hub, whose B-spline outline bulges past its corners,
//! and its rim was read as a section of the hub's end.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::PI;

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cylinder};
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

/// One side of an outline running anticlockwise, from its first point: the
/// inner poles of a cubic, or none for a line.
type Side = ((f64, f64), Option<[(f64, f64); 2]>);

/// The prism on `sides` from `z` up by `height`.
fn prism(topo: &mut Topology, sides: &[Side], z: f64, height: f64) -> SolidId {
    let at = |(x, y): (f64, f64)| Point3::new(x, y, z);
    let vertices: Vec<_> = sides
        .iter()
        .map(|side| topo.add_vertex(Vertex::new(at(side.0), 1e-7)))
        .collect();
    let edges = (0..sides.len())
        .map(|k| {
            let next = (k + 1) % sides.len();
            let curve = sides[k].1.map_or(EdgeCurve::Line, |[p, q]| {
                EdgeCurve::NurbsCurve(
                    NurbsCurve::new(
                        3,
                        vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                        vec![at(sides[k].0), at(p), at(q), at(sides[next].0)],
                        vec![1.0; 4],
                    )
                    .unwrap(),
                )
            });
            let edge = topo.add_edge(Edge::new(vertices[k], vertices[next], curve));
            OrientedEdge::new(edge, true)
        })
        .collect();
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let up = Vec3::new(0.0, 0.0, 1.0);
    let face = topo.add_face(Face::new(
        wire,
        vec![],
        FaceSurface::Plane { normal: up, d: z },
    ));
    extrude(topo, face, up, height).unwrap()
}

/// The area inside `sides`: the shoelace sum over its corners, and for each
/// cubic the exact area between it and its chord.
fn area(sides: &[Side]) -> f64 {
    let cross = |a: (f64, f64), b: (f64, f64)| a.0 * b.1 - a.1 * b.0;
    (0..sides.len())
        .map(|k| {
            let (a, b) = (sides[k].0, sides[(k + 1) % sides.len()].0);
            let Some([p, q]) = sides[k].1 else {
                return 0.5 * cross(a, b);
            };
            // The integral of (x dy - y dx) / 2 over a cubic's poles.
            (6.0 * cross(a, p)
                + 3.0 * cross(a, q)
                + cross(a, b)
                + 3.0 * cross(p, q)
                + 3.0 * cross(p, b)
                + 6.0 * cross(q, b))
                / 20.0
        })
        .sum()
}

/// Runs `op` on the two solids `build` makes, upright, turned and mirrored,
/// and holds the result to `volume` and, where given, its count of faces.
fn check(
    name: &str,
    op: BooleanOp,
    volume: f64,
    faces: usize,
    build: impl Fn(&mut Topology) -> [SolidId; 2],
) {
    let poses = [
        ("upright", Mat4::identity()),
        (
            "turned",
            Mat4::translation(3.0, -2.0, 5.0) * Mat4::rotation_z(0.7) * Mat4::rotation_x(0.4),
        ),
        ("mirrored", Mat4::scale(-1.0, 1.0, 1.0)),
    ];
    for (pose_name, pose) in &poses {
        let label = format!("{name}, {pose_name}");
        let mut topo = Topology::new();
        let [a, b] = build(&mut topo);
        for solid in [a, b] {
            transform_solid(&mut topo, solid, pose).unwrap();
        }
        let options = BooleanOptions {
            mesh_fallback: false,
            ..BooleanOptions::default()
        };
        let result = boolean_with_options(&mut topo, op, a, b, options)
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        let report = validate_solid(&topo, result).unwrap();
        assert!(report.is_valid(), "{label}: {:?}", report.issues);
        let got = solid_volume(&topo, result, 1e-3).unwrap();
        assert!(
            (got - volume).abs() < 1e-6 * volume,
            "{label}: volume {got}, not {volume}"
        );
        assert_eq!(solid_faces(&topo, result).unwrap().len(), faces, "{label}");
        let mesh = tessellate_solid(&topo, result, 0.01).unwrap();
        assert!(is_watertight(&mesh), "{label}: open mesh");
    }
}

#[test]
fn a_pin_beside_a_hub_whose_spline_outline_bulges_past_its_corners() {
    let hub: Vec<Side> = vec![
        ((-10.0, 0.0), None),
        ((10.0, 0.0), Some([(9.0, 14.0), (-9.0, 14.0)])),
    ];
    for x in [9.5, -9.5] {
        let volume = 4.0 * 40.0 * 30.0 + 6.0 * area(&hub) - PI * 4.0;
        // The hub's ends, and its two sides above and below the flange; the
        // flange's ends and sides; and the pin's hole.
        check(
            &format!("pin at {x}"),
            BooleanOp::Cut,
            volume - 3.0 * PI * 4.0,
            13,
            |topo| {
                let hub = prism(topo, &hub, 0.0, 10.0);
                let flange = make_box(topo, 40.0, 30.0, 4.0).unwrap();
                transform_solid(topo, flange, &Mat4::translation(-20.0, -5.0, 3.0)).unwrap();
                let part = boolean_with_options(
                    topo,
                    BooleanOp::Fuse,
                    hub,
                    flange,
                    BooleanOptions::default(),
                )
                .unwrap();
                let pin = make_cylinder(topo, 2.0, 10.0).unwrap();
                transform_solid(topo, pin, &Mat4::translation(x, 9.5, 0.0)).unwrap();
                [part, pin]
            },
        );
    }
}
