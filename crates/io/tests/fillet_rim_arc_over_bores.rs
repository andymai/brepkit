//! A hinge boss (a cylinder of radius 10 about y, standing on the plane
//! y = 0.2) over two clearance bores of radius 15.2 about x, with a knuckle
//! of radius 15 in the slot between them. The bores cut the boss's bottom
//! rim, so the rim on the plane is an arc of 124 degrees under the knuckle's
//! slot, and it is rounded at r = 7.
//!
//! The round runs on past the arc's ends until the bores cut it off, and its
//! contact on the plane, of radius 3 about the boss's axis, lies wholly in
//! the slot: it is a whole circle. The blend engine ended the round at the
//! arc's ends, and the plane's trimmed outline crossed itself, so the fillet
//! was refused. The round is now cut as the ring its section sweeps round
//! the boss's axis, less the ring's material on the knuckle's far side,
//! which the slot keeps apart from the rim.
//!
//! Read from STEP, as a file gives the part: the boss's edges with the bores
//! are B-splines standing up to 3.3e-3 off their faces.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;

use brepkit_io::step::reader::read_step;
use brepkit_math::mat::Mat4;
use brepkit_math::vec::Point3;
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::classify::{PointClassification, classify_point};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::face::FaceSurface;
use brepkit_topology::solid::SolidId;

const RADIUS: f64 = 7.0;

fn load(topo: &mut Topology) -> SolidId {
    load_file(topo, "hinge_boss_over_bores.step")
}

fn load_file(topo: &mut Topology, name: &str) -> SolidId {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name);
    read_step(&std::fs::read_to_string(path).unwrap(), topo).unwrap()[0]
}

/// The boss's bottom rim: the circle edge through its lowest point.
fn rim(topo: &Topology, solid: SolidId) -> EdgeId {
    rim_through(topo, solid, Point3::new(0.0, 0.2, -20.5))
}

/// The circle edge of radius 10 through `lowest`.
fn rim_through(topo: &Topology, solid: SolidId, lowest: Point3) -> EdgeId {
    solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .find(|&e| {
            let edge = topo.edge(e).unwrap();
            let EdgeCurve::Circle(c) = edge.curve() else {
                return false;
            };
            let (a, b) = (
                topo.vertex(edge.start()).unwrap().point(),
                topo.vertex(edge.end()).unwrap().point(),
            );
            let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
            (c.radius() - 10.0).abs() < 1e-6
                && (0..=64).any(|k| {
                    let t = (t1 - t0).mul_add(f64::from(k) / 64.0, t0);
                    (edge.curve().evaluate_with_endpoints(t, a, b) - lowest).length() < 1e-3
                })
        })
        .unwrap()
}

#[test]
fn rim_arc_over_bores_rounds_as_a_ring_cut_back_by_them() {
    let mut topo = Topology::new();
    let part = load(&mut topo);
    let before = solid_volume(&topo, part, 1e-3).unwrap();
    let edge = rim(&topo, part);
    let result = fillet_v2(&mut topo, part, &[edge], RADIUS).unwrap();
    assert!(result.failed.is_empty(), "{:?}", result.failed);
    let solid = result.solid;
    assert!(validate_solid(&topo, solid).unwrap().is_valid());
    let mesh = tessellate_solid(&topo, solid, 0.05).unwrap();
    assert!(is_watertight(&mesh));

    // One band, a torus about the boss's axis, and the plane's face inside
    // the band's contact a disc of radius 3 (its rim in arcs).
    let faces = solid_faces(&topo, solid).unwrap();
    assert_eq!(faces.len(), 14);
    let bands: Vec<_> = faces
        .iter()
        .filter(|&&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Torus(_)))
        .collect();
    assert_eq!(bands.len(), 1);
    let disc = faces.iter().any(|&f| {
        let face = topo.face(f).unwrap();
        let edges = topo.wire(face.outer_wire()).unwrap().edges().to_vec();
        matches!(face.surface(), FaceSurface::Plane { .. })
            && face.inner_wires().is_empty()
            && edges.iter().all(|oe| {
                matches!(
                    topo.edge(oe.edge()).unwrap().curve(),
                    EdgeCurve::Circle(c) if (c.radius() - 3.0).abs() < 1e-6
                )
            })
    });
    assert!(disc, "the band's contact on the plane is a whole circle");

    // The knuckle's top, under the same circle across the slot (z near
    // -0.5), keeps its wall: no point of the band lies there.
    let band = topo.face(*bands[0]).unwrap();
    for oe in topo.wire(band.outer_wire()).unwrap().edges() {
        let edge = topo.edge(oe.edge()).unwrap();
        for v in [edge.start(), edge.end()] {
            let p = topo.vertex(v).unwrap().point();
            assert!(p.z() < -3.0, "the band reaches the knuckle's top at {p:?}");
        }
    }

    // The boss's axis runs along y at z = -10.5. The corner under the rim is
    // gone, the boss stands within the round, and the knuckle's top stands
    // where the whole ring would cut it.
    for (at, stands) in [
        ([0.0, 0.7, -20.0], PointClassification::Outside),
        ([0.0, 2.7, -18.0], PointClassification::Inside),
        ([0.0, 5.9, -0.55], PointClassification::Inside),
    ] {
        let at = Point3::new(at[0], at[1], at[2]);
        let inside = PointClassification::Inside;
        assert_eq!(classify_point(&topo, part, at, 0.01, 1e-7).unwrap(), inside);
        assert_eq!(
            classify_point(&topo, solid, at, 0.01, 1e-7).unwrap(),
            stands,
            "{at:?}"
        );
    }

    // Another kernel's volume for this round is 9093.01.
    let after = solid_volume(&topo, solid, 1e-3).unwrap();
    assert!(after < before);
    assert!(
        (after - 9093.01).abs() < 1e-3 * 9093.01,
        "volume {after}, taken off {}",
        before - after
    );
}

/// The same part built by another modeller's steps: its bores' walls are the
/// bores' own cylinders, and its boss's rim edges with them are B-splines.
/// The round's torus is tangent to the boss's wall along its top, so its
/// section with a bore's wall runs into the corner where the bore's edge
/// with the boss meets the torus's top circle tangent to that edge, within
/// 2e-3 of it for the last 0.17 before the corner. The section was trimmed
/// where it first came that near the edge and stopped short of the corner,
/// so the bore's wall was not split and the cut fell back on the mesh,
/// which the fillet declines. The section now runs on to the corner.
/// The hinge as read, turned and moved, and mirrored: each pose rounds to
/// the same ring.
fn poses() -> [(&'static str, Mat4); 3] {
    let turn = Mat4::translation(3.0, -2.0, 5.0) * Mat4::rotation_y(0.5) * Mat4::rotation_x(-0.4);
    [
        ("as read", Mat4::identity()),
        ("turned", turn),
        ("mirrored", turn * Mat4::scale(-1.0, 1.0, 1.0)),
    ]
}

#[test]
fn rim_arc_over_rebuilt_bores_rounds_to_the_same_ring() {
    for (pose, matrix) in poses() {
        let mut topo = Topology::new();
        let part = load_file(&mut topo, "hinge_boss_over_bores_rebuilt.step");
        transform_solid(&mut topo, part, &matrix).unwrap();
        let before = solid_volume(&topo, part, 1e-3).unwrap();
        let edge = rim_through(&topo, part, matrix.mul_point(Point3::new(0.0, 0.2, -20.5)));
        let result = fillet_v2(&mut topo, part, &[edge], RADIUS).unwrap();
        assert!(result.failed.is_empty(), "{pose}: {:?}", result.failed);
        let solid = result.solid;
        assert!(validate_solid(&topo, solid).unwrap().is_valid(), "{pose}");
        let mesh = tessellate_solid(&topo, solid, 0.05).unwrap();
        assert!(is_watertight(&mesh), "{pose}");
        let faces = solid_faces(&topo, solid).unwrap();
        assert_eq!(faces.len(), 14, "{pose}");
        let after = solid_volume(&topo, solid, 1e-3).unwrap();
        assert!(after < before, "{pose}");
        assert!(
            (after - 9093.01).abs() < 1e-3 * 9093.01,
            "{pose}: volume {after}, taken off {}",
            before - after
        );
    }
}
