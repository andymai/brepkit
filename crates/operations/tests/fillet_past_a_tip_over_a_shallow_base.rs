//! A round wider than its outline's tip, on a nose whose base is so shallow
//! that the round's ends run on to the wall behind it.
//!
//! The round's contact on the top is cut short on that wall, and the band,
//! whose side stands still at the tip, is not cut into faces there. Left
//! whole, it read as valid with an open mesh and a volume that changed with
//! the part's pose. It is refused, or right.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;

use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::make_box;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

#[test]
fn a_band_that_cannot_be_cut_is_refused_or_right() {
    for (h, thick, r) in [(5.2696, 2.316, 1.2696), (3.8478, 2.5414, 1.3219)] {
        let mut taken = Vec::new();
        for pose in [
            Mat4::identity(),
            Mat4::rotation_x(0.7) * Mat4::rotation_z(1.9),
            Mat4::scale(-1.0, 1.0, 1.0),
        ] {
            let mut topo = Topology::new();
            let a = f64::sqrt(h);
            let corners =
                [(-a, 0.0), (-a, -2.0), (a, -2.0), (a, 0.0)].map(|(x, y)| Point3::new(x, y, 0.0));
            let v = corners.map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
            let nose = NurbsCurve::new(
                2,
                vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                vec![corners[3], Point3::new(0.0, h, 0.0), corners[0]],
                vec![1.0; 3],
            )
            .unwrap();
            let edges = [
                Edge::new(v[0], v[1], EdgeCurve::Line),
                Edge::new(v[1], v[2], EdgeCurve::Line),
                Edge::new(v[2], v[3], EdgeCurve::Line),
                Edge::new(v[3], v[0], EdgeCurve::NurbsCurve(nose)),
            ]
            .map(|edge| OrientedEdge::new(topo.add_edge(edge), true));
            let wire = topo.add_wire(Wire::new(edges.to_vec(), true).unwrap());
            let normal = Vec3::new(0.0, 0.0, 1.0);
            let base = topo.add_face(Face::new(
                wire,
                vec![],
                FaceSurface::Plane { normal, d: 0.0 },
            ));
            let solid = extrude(&mut topo, base, normal, thick).unwrap();
            let top = solid_edges(&topo, solid)
                .unwrap()
                .into_iter()
                .find(|&e| {
                    let edge = topo.edge(e).unwrap();
                    matches!(edge.curve(), EdgeCurve::NurbsCurve(_))
                        && topo.vertex(edge.start()).unwrap().point().z() > 0.5 * thick
                })
                .unwrap();
            transform_solid(&mut topo, solid, &pose).unwrap();
            let before = solid_volume(&topo, solid, 1e-3).unwrap();
            let Ok(result) = fillet_v2(&mut topo, solid, &[top], r) else {
                continue;
            };
            if !result.failed.is_empty() {
                continue;
            }
            let mesh = tessellate_solid(&topo, result.solid, 0.005).unwrap();
            assert!(is_watertight(&mesh), "r = {r}: open mesh");
            taken.push(before - solid_volume(&topo, result.solid, 1e-3).unwrap());
        }
        for lost in &taken {
            assert!(
                (lost - taken[0]).abs() < 1e-3 * taken[0],
                "r = {r}: {taken:?}"
            );
        }
    }
}

/// A part that came with a band whose side stands still, as an import can,
/// keeps it: an edge away from it is rounded.
#[test]
fn a_standing_band_of_the_part_is_no_reason_to_refuse() {
    const SIZE: f64 = 10.0;
    let mut topo = Topology::new();
    let solid = make_box(&mut topo, SIZE, SIZE, SIZE).unwrap();
    let top = solid_faces(&topo, solid)
        .unwrap()
        .into_iter()
        .find(|&f| {
            matches!(topo.face(f).unwrap().surface(), FaceSurface::Plane { normal, d }
                if normal.z().abs() > 0.5 && (d * normal.z() - SIZE).abs() < 1e-9)
        })
        .unwrap();
    // The top's plane, drawn so that the side at `y = SIZE` stands still over
    // the middle stretch.
    let row = |y: f64, xs: [f64; 4]| xs.map(|x| Point3::new(x, y, SIZE)).to_vec();
    let drawn = NurbsSurface::new(
        1,
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 2.0, 3.0, 3.0],
        vec![
            row(SIZE, [0.0, 5.0, 5.0, SIZE]),
            row(0.0, [0.0, 4.0, 6.0, SIZE]),
        ],
        vec![vec![1.0; 4]; 2],
    )
    .unwrap();
    let face = topo.face_mut(top).unwrap();
    face.set_surface(FaceSurface::Nurbs(drawn));
    face.set_reversed(false);
    let edge = solid_edges(&topo, solid)
        .unwrap()
        .into_iter()
        .find(|&e| {
            let edge = topo.edge(e).unwrap();
            [edge.start(), edge.end()].iter().all(|&v| {
                let p = topo.vertex(v).unwrap().point();
                p.y().abs() < 1e-9 && p.z().abs() < 1e-9
            })
        })
        .unwrap();
    let before = solid_volume(&topo, solid, 1e-3).unwrap();
    let result = fillet_v2(&mut topo, solid, &[edge], 1.0).expect("the fillet builds");
    assert!(result.failed.is_empty(), "{:?}", result.failed);
    let lost = before - solid_volume(&topo, result.solid, 1e-3).unwrap();
    let want = SIZE * (1.0 - std::f64::consts::FRAC_PI_4);
    assert!(
        (lost - want).abs() < 1e-3 * want,
        "took off {lost}, not {want}"
    );
}
