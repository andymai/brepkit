//! A rod standing flat on a plate, over the plate's rounded rim.
//!
//! The plate's far side is a B-spline wall, and the rim between that wall and
//! the top is rounded: the round is a B-spline band, tangent to the top along
//! its contact. The contact is redrawn as a file holds it, fitted apart from
//! the band: it wavers through the top's plane by under a micrometre, and
//! stands `SIDE` off the band sideways.
//!
//! The rod's base lies in the top's plane and overhangs the round. The
//! contact crosses that plane wherever it wavers, and the base's section with
//! the band was cut there, its pieces ending off their own curve: the cut
//! fell back to a mesh. The two solids only touch, so a cut of either by the
//! other leaves it as it is.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::primitives::make_cylinder;
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::make_planar_face_from_wire;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::solid_edges;
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const TOP: f64 = 20.0;
const ROUND: f64 = 5.0;
const WAVER: f64 = 3e-7;
const SIDE: f64 = -1e-3;
const ROD: (f64, f64) = (15.0, 10.0);

/// The B-spline edges of `solid` all of whose control points lie at the top.
fn top_splines(topo: &Topology, solid: SolidId) -> Vec<(EdgeId, NurbsCurve)> {
    solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .filter_map(|e| match topo.edge(e).unwrap().curve() {
            EdgeCurve::NurbsCurve(c)
                if c.control_points()
                    .iter()
                    .all(|p| (p.z() - TOP).abs() < 1e-4) =>
            {
                Some((e, c.clone()))
            }
            _ => None,
        })
        .collect()
}

/// The plate, its far side bowed by `bow`, the rim over that side rounded and
/// the round's contact on the top redrawn loosely.
fn plate(topo: &mut Topology, bow: f64) -> SolidId {
    let at = |x: f64, y: f64| Point3::new(x, y, 0.0);
    let corners = [at(0.0, 0.0), at(100.0, 0.0), at(100.0, 60.0), at(0.0, 60.0)];
    let ids = corners.map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
    let side = NurbsCurve::new(
        3,
        vec![0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0],
        vec![
            corners[2],
            at(80.0, 60.0 + bow),
            at(50.0, 60.0 - 0.6 * bow),
            at(20.0, 60.0 + 0.8 * bow),
            corners[3],
        ],
        vec![1.0; 5],
    )
    .unwrap();
    let edges = (0..4)
        .map(|i| {
            let curve = if i == 2 {
                EdgeCurve::NurbsCurve(side.clone())
            } else {
                EdgeCurve::Line
            };
            let edge = Edge::new(ids[i], ids[(i + 1) % 4], curve);
            OrientedEdge::new(topo.add_edge(edge), true)
        })
        .collect();
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let face = make_planar_face_from_wire(topo, wire).unwrap();
    let block = extrude(topo, face, Vec3::new(0.0, 0.0, 1.0), TOP).unwrap();
    let rim: Vec<_> = top_splines(topo, block).iter().map(|c| c.0).collect();
    assert_eq!(rim.len(), 1);
    let solid = fillet_v2(topo, block, &rim, ROUND).unwrap().solid;

    let contact = top_splines(topo, solid);
    assert_eq!(contact.len(), 1);
    for (edge, curve) in contact {
        let last = curve.control_points().len() - 1;
        let points = curve
            .control_points()
            .iter()
            .enumerate()
            .map(|(i, p)| {
                if i == 0 || i == last {
                    return *p;
                }
                let turn = 9.0 * i as f64 / (last + 1) as f64;
                Point3::new(p.x(), p.y() + SIDE, WAVER.mul_add(turn.sin(), p.z()))
            })
            .collect();
        let loose = NurbsCurve::new(
            curve.degree(),
            curve.knots().to_vec(),
            points,
            curve.weights().to_vec(),
        )
        .unwrap();
        topo.edge_mut(edge)
            .unwrap()
            .set_curve(EdgeCurve::NurbsCurve(loose));
    }
    solid
}

fn check(name: &str, place: impl Fn(&mut Topology, SolidId) -> SolidId) {
    for (bow, x, y) in [(20.0, 62.0, 58.0), (5.0, 30.0, 52.0), (5.0, 30.0, 58.0)] {
        let name = format!("{name}, bow {bow}, rod at {x}, {y}");
        let mut topo = Topology::new();
        let part = plate(&mut topo, bow);
        let rod = make_cylinder(&mut topo, ROD.0, ROD.1).unwrap();
        transform_solid(&mut topo, rod, &Mat4::translation(x, y, TOP)).unwrap();
        let whole = solid_volume(&topo, part, 0.01).unwrap();
        let (part, rod) = (place(&mut topo, part), place(&mut topo, rod));
        let drum = std::f64::consts::PI * ROD.0 * ROD.0 * ROD.1;
        for (what, a, b, want) in [
            ("rod less plate", rod, part, drum),
            ("plate less rod", part, rod, whole),
        ] {
            let opts = BooleanOptions {
                mesh_fallback: false,
                ..BooleanOptions::default()
            };
            let cut = boolean_with_options(&mut topo, BooleanOp::Cut, a, b, opts)
                .unwrap_or_else(|e| panic!("{name}, {what}: {e}"));
            let report = validate_solid(&topo, cut).unwrap();
            assert!(report.is_valid(), "{name}, {what}: {:?}", report.issues);
            let got = solid_volume(&topo, cut, 0.01).unwrap();
            assert!(
                (got - want).abs() < 1e-5 * want,
                "{name}, {what}: {got} for {want}"
            );
        }
    }
}

#[test]
fn as_built() {
    check("as built", |_, s| s);
}

#[test]
fn turned() {
    check("turned", |topo, s| {
        let place =
            Mat4::translation(3.0, -2.0, 5.0) * Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1);
        transform_solid(topo, s, &place).unwrap();
        s
    });
}

#[test]
fn mirrored() {
    check("mirrored", |topo, s| {
        mirror(
            topo,
            s,
            Point3::new(0.5, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
        )
        .unwrap()
    });
}
