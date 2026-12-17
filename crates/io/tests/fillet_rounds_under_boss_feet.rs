//! A part whose front face carries bosses standing out of it near its
//! bottom edges, two straight edges of the front rounded at r = 4. Each
//! round's band runs under the foot of a boss: the boss stands on the face
//! through a hole in it, and the hole reaches into the strip between the
//! edge and the round's contact.
//!
//! The prism fallback refuses a hole under a round's band, where something
//! standing in a slot running down into the part would be cut through. It
//! refused a boss's foot alike, though the round's cut lies inside the part,
//! under the face, and passes under the boss's foot, leaving the boss whole
//! above it: the fillet failed. It now refuses a hole only where a face round
//! it runs down into the part.
//!
//! Read from STEP, as a file gives the part. Another engine's result of
//! the same fillet measures 21051.8406.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;

use brepkit_io::step::reader::read_step;
use brepkit_math::vec::Point3;
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{EdgeCurve, EdgeId};
use brepkit_topology::explorer::solid_edges;
use brepkit_topology::solid::SolidId;

fn load(topo: &mut Topology) -> SolidId {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/rounds_under_boss_feet.step");
    read_step(&std::fs::read_to_string(path).unwrap(), topo).unwrap()[0]
}

/// The straight edge whose middle lies at `at`.
fn line_through(topo: &Topology, solid: SolidId, at: Point3) -> EdgeId {
    solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .find(|&e| {
            let edge = topo.edge(e).unwrap();
            let (a, b) = (
                topo.vertex(edge.start()).unwrap().point(),
                topo.vertex(edge.end()).unwrap().point(),
            );
            let middle = Point3::new(
                0.5 * (a.x() + b.x()),
                0.5 * (a.y() + b.y()),
                0.5 * (a.z() + b.z()),
            );
            matches!(edge.curve(), EdgeCurve::Line) && (middle - at).length() < 1e-6
        })
        .expect("the picked edge")
}

#[test]
fn rounds_pass_under_boss_feet() {
    let mut topo = Topology::new();
    let part = load(&mut topo);
    let edges = [
        line_through(&topo, part, Point3::new(18.25, -20.645, -6.81)),
        line_through(&topo, part, Point3::new(-18.25, -20.645, -6.81)),
    ];
    let result = fillet_v2(&mut topo, part, &edges, 4.0).unwrap();
    assert!(
        result.failed.is_empty(),
        "rounds failed: {:?}",
        result.failed
    );
    let solid = result.solid;
    assert!(validate_solid(&topo, solid).unwrap().is_valid());
    let mesh = tessellate_solid(&topo, solid, 0.05).unwrap();
    assert!(is_watertight(&mesh), "the result is open");
    let volume = solid_volume(&topo, solid, 1e-3).unwrap();
    assert!(
        (volume - 21_051.840_6).abs() < 1e-4 * 21_051.840_6,
        "volume {volume}"
    );
}
