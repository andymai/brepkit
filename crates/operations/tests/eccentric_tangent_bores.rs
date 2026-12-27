//! A 10 x 10 x 10 block with a wide blind bore, and a narrower one from the
//! wide bore's floor down whose rim touches the wide rim from inside. Both
//! rims on that floor are whole circles from one vertex, the touch. The same
//! pair of rods as bosses on the block.
//!
//! Each boolean runs upright, turned and mirrored.

#![allow(clippy::unwrap_used, clippy::panic)]

use std::collections::BTreeMap;
use std::f64::consts::PI;

use brepkit_math::mat::Mat4;
use brepkit_math::vec::Point3;
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::classify::{PointClassification, classify_point};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cylinder};
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::solid::SolidId;

fn poses() -> [(&'static str, Mat4); 3] {
    [
        ("upright", Mat4::identity()),
        (
            "turned",
            Mat4::translation(3.0, -2.0, 1.0) * Mat4::rotation_x(0.4) * Mat4::rotation_z(0.6),
        ),
        (
            "mirrored",
            Mat4::translation(1.0, 0.5, -2.0) * Mat4::scale(-1.0, 1.0, 1.0),
        ),
    ]
}

/// The block over x and y in [-5, 5] and z in [-10, 0].
fn block(topo: &mut Topology, pose: &Mat4) -> SolidId {
    let block = make_box(topo, 10.0, 10.0, 10.0).unwrap();
    transform_solid(topo, block, &(*pose * Mat4::translation(-5.0, -5.0, -10.0))).unwrap();
    block
}

/// A rod of radius `r` about the line x = `x`, y = 0, over z in [`z0`, `z1`].
fn rod(topo: &mut Topology, pose: &Mat4, (x, r): (f64, f64), (z0, z1): (f64, f64)) -> SolidId {
    let rod = make_cylinder(topo, r, z1 - z0).unwrap();
    transform_solid(topo, rod, &(*pose * Mat4::translation(x, 0.0, z0))).unwrap();
    rod
}

fn exact(topo: &mut Topology, op: BooleanOp, a: SolidId, b: SolidId, what: &str) -> SolidId {
    let options = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    boolean_with_options(topo, op, a, b, options).unwrap_or_else(|e| panic!("{what}: {e}"))
}

fn assert_exact(
    topo: &Topology,
    solid: SolidId,
    volume: f64,
    pose: &Mat4,
    probes: &[(Point3, bool)],
    what: &str,
) {
    let report = validate_solid(topo, solid).unwrap();
    assert!(report.is_valid(), "{what}: {:?}", report.issues);
    let mut kinds: BTreeMap<&str, usize> = BTreeMap::new();
    for f in solid_faces(topo, solid).unwrap() {
        *kinds
            .entry(topo.face(f).unwrap().surface().type_tag())
            .or_default() += 1;
    }
    assert_eq!(
        kinds,
        BTreeMap::from([("cylinder", 2), ("plane", 8)]),
        "{what}"
    );
    let measured = solid_volume(topo, solid, 1e-4).unwrap();
    assert!(
        (measured - volume).abs() <= 1e-9 * volume,
        "{what}: volume {measured}, expected {volume}"
    );
    assert!(
        is_watertight(&tessellate_solid(topo, solid, 0.01).unwrap()),
        "{what}: open mesh"
    );
    for &(p, inside) in probes {
        let want = if inside {
            PointClassification::Inside
        } else {
            PointClassification::Outside
        };
        let read = classify_point(topo, solid, pose.mul_point(p), 0.01, 1e-7).unwrap();
        assert_eq!(read, want, "{what}: at {p:?}");
    }
}

#[test]
fn a_bore_down_from_the_floor_of_a_wider_one_it_touches_inside() {
    let probes = [
        (Point3::new(-1.5, 0.0, -1.5), false),
        (Point3::new(-1.5, 0.0, -4.0), true),
        (Point3::new(1.0, 0.0, -4.0), false),
        (Point3::new(1.0, 0.0, -8.0), true),
    ];
    let wide = ((0.0, 2.0), (-3.0, 1.0));
    let narrow = |top: f64| ((1.0, 1.0), (-7.0, top));
    for (name, pose) in poses() {
        for (order, rods) in [
            ("narrow up to the floor", [wide, narrow(-3.0)]),
            ("narrow up into the bore", [wide, narrow(-1.0)]),
            ("narrow up through the bore", [wide, narrow(1.0)]),
            ("narrow first", [narrow(1.0), wide]),
        ] {
            let what = format!("{name}, {order}");
            let mut topo = Topology::new();
            let mut part = block(&mut topo, &pose);
            for (at, span) in rods {
                let tool = rod(&mut topo, &pose, at, span);
                part = exact(&mut topo, BooleanOp::Cut, part, tool, &what);
            }
            let volume = 1000.0 - PI * 4.0 * 3.0 - PI * 4.0;
            assert_exact(&topo, part, volume, &pose, &probes, &what);
        }
    }
}

/// The two rims on the floor lie nowhere farther apart than 0.002 or 0.0002.
#[test]
fn a_bore_a_hair_narrower_than_the_one_it_touches_inside() {
    let probes = [
        (Point3::new(0.0, 0.0, -1.5), false),
        (Point3::new(-2.5, 0.0, -4.0), true),
        (Point3::new(0.0, 0.0, -4.0), false),
        (Point3::new(0.0, 0.0, -8.0), true),
    ];
    for (name, pose) in poses() {
        for r in [1.999, 1.9999] {
            let wide = ((0.0, 2.0), (-3.0, 1.0));
            let narrow = |top: f64| ((2.0 - r, r), (-7.0, top));
            for (order, rods) in [
                ("narrow up to the floor", [wide, narrow(-3.0)]),
                ("narrow first", [narrow(1.0), wide]),
            ] {
                let what = format!("{name}, radius {r}, {order}");
                let mut topo = Topology::new();
                let mut part = block(&mut topo, &pose);
                for (at, span) in rods {
                    let tool = rod(&mut topo, &pose, at, span);
                    part = exact(&mut topo, BooleanOp::Cut, part, tool, &what);
                }
                let volume = 1000.0 - PI * 4.0 * 3.0 - PI * r * r * 4.0;
                assert_exact(&topo, part, volume, &pose, &probes, &what);
            }
        }
    }
}

#[test]
fn a_boss_up_from_the_top_of_a_wider_one_it_touches_inside() {
    let probes = [
        (Point3::new(-1.5, 0.0, 1.5), true),
        (Point3::new(-1.5, 0.0, 4.0), false),
        (Point3::new(1.0, 0.0, 4.0), true),
        (Point3::new(1.0, 0.0, 8.0), false),
    ];
    for (name, pose) in poses() {
        let mut topo = Topology::new();
        let mut part = block(&mut topo, &pose);
        for (at, span) in [((0.0, 2.0), (0.0, 3.0)), ((1.0, 1.0), (3.0, 7.0))] {
            let tool = rod(&mut topo, &pose, at, span);
            part = exact(&mut topo, BooleanOp::Fuse, part, tool, name);
        }
        let volume = 1000.0 + PI * 4.0 * 3.0 + PI * 4.0;
        assert_exact(&topo, part, volume, &pose, &probes, name);
    }
}
