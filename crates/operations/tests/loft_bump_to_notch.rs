//! A loft between two outlines whose arcs share an axis but bow opposite
//! ways, a bump on one side of a plate under a notch in it: each ruling runs
//! from the bump to the notch point across the arcs' chord.
#![allow(clippy::unwrap_used)]

use std::f64::consts::PI;

use brepkit_check::classify::{ClassifyOptions, PointClassification, classify_point};
use brepkit_math::curves::Circle3D;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::loft::loft;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::face::{Face, FaceId, FaceSurface};
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

/// The rectangle 10 by 6 at height `z`, its side `y = 6` bowed out, or in,
/// along a half circle of radius `r` about `(5, 6)`.
fn plate(topo: &mut Topology, z: f64, r: f64, out: bool) -> FaceId {
    let up = Vec3::new(0.0, 0.0, 1.0);
    let corners = [
        (0.0, 0.0),
        (10.0, 0.0),
        (10.0, 6.0),
        (5.0 + r, 6.0),
        (5.0 - r, 6.0),
        (0.0, 6.0),
    ]
    .map(|(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, z), 1e-7)));
    let facing = if out { up } else { -up };
    let bow = Circle3D::new(Point3::new(5.0, 6.0, z), facing, r).unwrap();
    let mut edges = Vec::new();
    for k in 0..6 {
        let curve = if k == 3 {
            EdgeCurve::Circle(bow.clone())
        } else {
            EdgeCurve::Line
        };
        let edge = Edge::new(corners[k], corners[(k + 1) % 6], curve);
        edges.push(OrientedEdge::new(topo.add_edge(edge), true));
    }
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let plane = FaceSurface::Plane { normal: up, d: z };
    topo.add_face(Face::new(wire, vec![], plane))
}

#[test]
fn a_bump_lofts_to_a_notch_across_their_chord() {
    const HEIGHT: f64 = 5.0;
    let mut wrong = Vec::new();
    for (r0, r1) in [(2.0_f64, 2.0_f64), (2.0, 1.5), (1.0, 3.0)] {
        for out in [true, false] {
            let mut topo = Topology::new();
            let low = plate(&mut topo, 0.0, r0, out);
            let high = plate(&mut topo, HEIGHT, r1, !out);
            let solid = loft(&mut topo, &[low, high]).unwrap();
            let report = validate_solid(&topo, solid).unwrap();
            let closed = is_watertight(&tessellate_solid(&topo, solid, 0.01).unwrap());
            // The share `t` of the way up, the bow is half an ellipse, its
            // half axes `r0 + (r1 - r0) t` along the chord and
            // `r0 - (r0 + r1) t` across it.
            let bow = PI / 6.0 * (r0 * r0 - r1 * r1);
            let truth = HEIGHT * if out { 60.0 + bow } else { 60.0 - bow };
            let volume = solid_volume(&topo, solid, 1e-3).unwrap();
            // Halfway out over the chord near the bump's end, and halfway into
            // the notch near the other, with a point past each bow: for equal
            // radii a loft that leaves out both bows has the same volume.
            let mut misplaced = Vec::new();
            for t in [0.05, 0.2, 0.8, 0.95] {
                let rise = r0 - (r0 + r1) * t;
                let bow = if out { rise } else { -rise };
                for (share, within) in [(0.5, bow > 0.0), (1.5, bow < 0.0)] {
                    let p = Point3::new(5.0, bow.mul_add(share, 6.0), HEIGHT * t);
                    let read = classify_point(&topo, solid, p, &ClassifyOptions::default());
                    let expected = if within {
                        PointClassification::Inside
                    } else {
                        PointClassification::Outside
                    };
                    if read.unwrap() != expected {
                        misplaced.push(p);
                    }
                }
            }
            if !report.is_valid()
                || !closed
                || !misplaced.is_empty()
                || (volume - truth).abs() > 1e-4 * truth
            {
                wrong.push(format!(
                    "radii {r0} and {r1}, bump first {out}: volume {volume}, not {truth}; \
                     closed mesh {closed}; misplaced {misplaced:?}; {:?}",
                    report.issues
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
