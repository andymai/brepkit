//! Fuses where a flat side runs tangent to a rod, or nearly.
//!
//! Such a side meets the rod twice, and where it reaches no deeper into the
//! rod than the tolerance the two crossings are one contact, though they
//! solve to points microns apart. Every face along the contact has to take
//! the same one vertex there.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::f64::consts::PI;

use brepkit_math::curves::Circle3D;
use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, boolean};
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

/// As built, turned out of the axes, and mirrored.
fn poses() -> [Mat4; 3] {
    let turned =
        Mat4::translation(31.0, -17.0, 5.0) * Mat4::rotation_x(0.4) * Mat4::rotation_z(0.7);
    [
        Mat4::identity(),
        turned,
        turned * Mat4::scale(-1.0, 1.0, 1.0),
    ]
}

/// Fuse `a` and `b` and check the result: valid, watertight, `volume`, and
/// at most `faces` faces, which a mesh result has far more of.
fn check_fused(
    topo: &mut Topology,
    (a, b): (SolidId, SolidId),
    volume: f64,
    faces: usize,
    what: &str,
) {
    let fused = boolean(topo, BooleanOp::Fuse, a, b).unwrap();
    let count = solid_faces(topo, fused).unwrap().len();
    assert!(count <= faces, "{what}: {count} faces");
    let report = validate_solid(topo, fused).unwrap();
    assert!(report.is_valid(), "{what}: {:?}", report.issues);
    let mesh = tessellate_solid(topo, fused, 0.05).unwrap();
    assert!(is_watertight(&mesh), "{what}: open mesh");
    let got = solid_volume(topo, fused, 0.001).unwrap();
    assert!(
        (got - volume).abs() < 1e-8 * volume,
        "{what}: volume {got}, expected {volume}"
    );
}

/// A block that fills the corner beside a rod. One side is tangent to the
/// rod where it reaches it, but for `B` of a turn; the other leans, `lean`
/// lower at the corner, and so runs in the rod for a stretch, at most 4e-8
/// deep.
#[test]
fn a_corner_filled_beside_a_rod_by_sides_almost_tangent_to_it() {
    const R: f64 = 25.0;
    const H: f64 = 50.0;
    const B: f64 = 8.64e-5;
    let (sin, cos) = B.sin_cos();
    for (k, pose) in poses().into_iter().enumerate() {
        for lean in [1e-4, 1.324_483_84e-3, 2.1e-3] {
            for seam in [-1.57085, 0.3, 2.5] {
                for rod_first in [false, true] {
                    let mut topo = Topology::new();
                    let (near, far) = ((-R * cos, R * sin), (0.0, R));
                    let side = (R - lean - R * sin) / cos;
                    let corner = (near.0 + side * sin, R - lean);
                    let ids = [near, far, corner]
                        .map(|(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), 1e-7)));
                    let down = Vec3::new(0.0, 0.0, -1.0);
                    let arc = Circle3D::new(Point3::new(0.0, 0.0, 0.0), down, R).unwrap();
                    let curves = [EdgeCurve::Circle(arc), EdgeCurve::Line, EdgeCurve::Line];
                    let edges = curves
                        .into_iter()
                        .enumerate()
                        .map(|(i, curve)| {
                            let edge = topo.add_edge(Edge::new(ids[i], ids[(i + 1) % 3], curve));
                            OrientedEdge::new(edge, true)
                        })
                        .collect();
                    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
                    let up = Vec3::new(0.0, 0.0, 1.0);
                    let plane = FaceSurface::Plane { normal: up, d: 0.0 };
                    let face = topo.add_face(Face::new(wire, vec![], plane));
                    let block = extrude(&mut topo, face, up, H).unwrap();
                    let rod = make_cylinder(&mut topo, R, H).unwrap();
                    transform_solid(&mut topo, block, &pose).unwrap();
                    transform_solid(&mut topo, rod, &(pose * Mat4::rotation_z(seam))).unwrap();
                    // The corner and the rod's axis span two triangles, with
                    // the arc's sector of the rod inside them.
                    let arc = 0.5f64.mul_add(PI, -B);
                    let area = 0.5 * R * (side - corner.0) + (PI - 0.5 * arc) * R * R;
                    let pair = if rod_first {
                        (rod, block)
                    } else {
                        (block, rod)
                    };
                    let what = format!("pose {k}, lean {lean}, seam {seam}, {rod_first}");
                    check_fused(&mut topo, pair, area * H, 9, &what);
                }
            }
        }
    }
}

/// A rod inside a lug, as wide as the lug to a file's digits, its axis
/// leaning by as little: its wall touches three of the lug's sides, and the
/// fuse is the lug.
#[test]
fn a_rod_as_wide_as_the_lug_it_fills() {
    const R: f64 = 11.5;
    const THICK: f64 = 6.0;
    for (k, pose) in poses().into_iter().enumerate() {
        for over in [0.0, 1.4e-10, 1e-9, 1e-8] {
            for lean in [0.0, 5e-9] {
                for lug_first in [true, false] {
                    let mut topo = Topology::new();
                    let lug = make_box(&mut topo, 2.0 * R, 34.0, THICK).unwrap();
                    let rod = make_cylinder(&mut topo, R + over, THICK).unwrap();
                    let place = Mat4::translation(R, R, 0.5 * THICK)
                        * Mat4::rotation_z(0.03)
                        * Mat4::rotation_x(lean)
                        * Mat4::translation(0.0, 0.0, -0.5 * THICK);
                    transform_solid(&mut topo, lug, &pose).unwrap();
                    transform_solid(&mut topo, rod, &(pose * place)).unwrap();
                    let pair = if lug_first { (lug, rod) } else { (rod, lug) };
                    let what = format!("pose {k}, over {over}, lean {lean}, {lug_first}");
                    check_fused(&mut topo, pair, 2.0 * R * 34.0 * THICK, 12, &what);
                }
            }
        }
    }
}
