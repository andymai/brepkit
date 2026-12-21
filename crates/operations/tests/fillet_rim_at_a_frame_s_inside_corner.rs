//! A frame's inside top rim rounded where blocks stand on its corners.
//!
//! A square frame, its opening running through it, has a block standing on
//! each of its corners, so its top is four strips, one along each side of
//! the opening. The edges where those strips meet the opening's walls are
//! rounded. At each inside corner of the opening two rounds meet across the
//! opening's sharp vertical edge, and each runs into the plane of the
//! other's wall, where the block's foot carries the wall on: neither ball
//! reaches the other round's side of the corner. Each round ends there on
//! its own, as a lone round of that edge does, and the part takes off its
//! section's corner along the whole of each edge.
//!
//! Each round's end patch lies in the plane of the other round's wall and
//! the block's foot, and is one face with the foot; the two patches at a
//! corner share the spoke between them, and the walls end at the contacts.
//! At a corner where only one round ends, the unrounded side's wall, the
//! patch and the foot are one face. So rounding all four sides adds four
//! faces, and two meeting at one corner add none (each of their far ends
//! takes one away).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::FRAC_PI_4;

use brepkit_blend::radius_law::RadiusLaw;
use brepkit_math::mat::Mat4;
use brepkit_math::vec::Point3;
use brepkit_operations::blend_ops::{fillet_v2, fillet_v2_variable};
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::make_box;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeId;
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::solid::SolidId;

/// The frame's outer and inner half widths, its height, and the blocks'.
const OUTER: f64 = 15.0;
const INNER: f64 = 10.0;
const HEIGHT: f64 = 7.0;
const BLOCK: f64 = 3.0;

fn placed_box(topo: &mut Topology, lo: (f64, f64, f64), hi: (f64, f64, f64)) -> SolidId {
    let b = make_box(topo, hi.0 - lo.0, hi.1 - lo.1, hi.2 - lo.2).unwrap();
    transform_solid(topo, b, &Mat4::translation(lo.0, lo.1, lo.2)).unwrap();
    b
}

/// The frame with its four corner blocks.
fn frame(topo: &mut Topology) -> SolidId {
    let plate = placed_box(topo, (-OUTER, -OUTER, 0.0), (OUTER, OUTER, HEIGHT));
    let opening = placed_box(topo, (-INNER, -INNER, -1.0), (INNER, INNER, HEIGHT + 1.0));
    let mut part = boolean(topo, BooleanOp::Cut, plate, opening).unwrap();
    for (sx, sy) in [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] {
        let (x0, x1) = if sx > 0.0 {
            (INNER, OUTER)
        } else {
            (-OUTER, -INNER)
        };
        let (y0, y1) = if sy > 0.0 {
            (INNER, OUTER)
        } else {
            (-OUTER, -INNER)
        };
        let block = placed_box(topo, (x0, y0, HEIGHT), (x1, y1, HEIGHT + BLOCK));
        part = boolean(topo, BooleanOp::Fuse, part, block).unwrap();
    }
    part
}

/// The opening's top edges: straight, at the frame's top, `INNER` out.
fn inside_rim(topo: &Topology, solid: SolidId) -> Vec<EdgeId> {
    let on_rim = |p: Point3| {
        (p.z() - HEIGHT).abs() < 1e-9
            && (p.x().abs() - INNER).abs().min((p.y().abs() - INNER).abs()) < 1e-9
            && p.x().abs() <= INNER + 1e-9
            && p.y().abs() <= INNER + 1e-9
    };
    solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .filter(|&edge_id| {
            let edge = topo.edge(edge_id).unwrap();
            let a = topo.vertex(edge.start()).unwrap().point();
            let b = topo.vertex(edge.end()).unwrap().point();
            on_rim(a) && on_rim(b) && (a - b).length() > INNER
        })
        .collect()
}

#[test]
fn rounds_meeting_at_the_opening_s_corners_end_there_alone() {
    let frame_volume = (4.0 * OUTER * OUTER - 4.0 * INNER * INNER) * HEIGHT
        + 4.0 * (OUTER - INNER) * (OUTER - INNER) * BLOCK;
    for radius in [1.0, 2.5] {
        for sides in [2, 4] {
            let mut topo = Topology::new();
            let part = frame(&mut topo);
            let rim = inside_rim(&topo, part);
            assert_eq!(rim.len(), 4, "the opening has four top edges");
            // Two sides meeting at one corner, or all four.
            let picks: Vec<EdgeId> = if sides == 2 {
                let first = rim[0];
                let corner = {
                    let edge = topo.edge(first).unwrap();
                    [edge.start(), edge.end()]
                };
                let next = rim[1..]
                    .iter()
                    .copied()
                    .find(|&e| {
                        let edge = topo.edge(e).unwrap();
                        corner.contains(&edge.start()) || corner.contains(&edge.end())
                    })
                    .unwrap();
                vec![first, next]
            } else {
                rim
            };
            let case = format!("r = {radius}, {sides} sides");
            let faces_before = solid_faces(&topo, part).unwrap().len();
            let result = fillet_v2(&mut topo, part, &picks, radius)
                .unwrap_or_else(|e| panic!("{case}: {e}"))
                .solid;
            let report = validate_solid(&topo, result).unwrap();
            assert!(report.is_valid(), "{case}: {:?}", report.issues);
            let mesh = tessellate_solid(&topo, result, 0.05).unwrap();
            assert!(is_watertight(&mesh), "{case}: open mesh");
            let faces_after = solid_faces(&topo, result).unwrap().len();
            let added = if sides == 4 { 4 } else { 0 };
            assert_eq!(faces_after, faces_before + added, "{case}: faces");
            let taken = picks.len() as f64 * 2.0 * INNER * (1.0 - FRAC_PI_4) * radius * radius;
            let volume = solid_volume(&topo, result, 0.001).unwrap();
            assert!(
                (volume - (frame_volume - taken)).abs() < 1e-6 * frame_volume,
                "{case}: volume {volume}, expected {}",
                frame_volume - taken
            );
        }
    }
}

/// A constant radius law is the same round as that radius: its end patches
/// join the faces they lie flush with too.
#[test]
fn a_constant_law_rounds_the_opening_as_its_radius_does() {
    let mut topo = Topology::new();
    let part = frame(&mut topo);
    let rim = inside_rim(&topo, part);
    let by_radius = fillet_v2(&mut topo, part, &rim, 1.0).unwrap().solid;
    let laws = rim.iter().map(|&e| (e, RadiusLaw::Constant(1.0))).collect();
    let by_law = fillet_v2_variable(&mut topo, part, laws).unwrap().solid;
    assert!(validate_solid(&topo, by_law).unwrap().is_valid());
    let faces = |solid| solid_faces(&topo, solid).unwrap().len();
    assert_eq!(faces(by_law), faces(by_radius));
}
