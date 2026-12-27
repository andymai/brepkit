//! A box whose side grazes the crest or the trough of a spline wall, the
//! wall's extreme between two of the samples the engine reads its outline
//! at: a sliver of known volume lies past the box's side.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, boolean, mesh_fallback_count};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::make_box;
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const HEIGHT: f64 = 3.0;

/// The parabola `x = 10 t`, `y = y0 + rise (8 t (1 - t) + t^2 / 4)`, whose
/// extreme is at `t = 8 / 15.5`.
fn outline(y0: f64, rise: f64) -> NurbsCurve {
    NurbsCurve::new(
        2,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![
            Point3::new(0.0, y0, 0.0),
            Point3::new(5.0, 4.0_f64.mul_add(rise, y0), 0.0),
            Point3::new(10.0, 0.25_f64.mul_add(rise, y0), 0.0),
        ],
        vec![1.0; 3],
    )
    .unwrap()
}

/// The part from `y = -2` up to the outline, `HEIGHT` thick.
fn part(topo: &mut Topology, outline: NurbsCurve) -> SolidId {
    let corners = [
        outline.evaluate(0.0),
        Point3::new(0.0, -2.0, 0.0),
        Point3::new(10.0, -2.0, 0.0),
        outline.evaluate(1.0),
    ];
    let v: Vec<_> = corners
        .iter()
        .map(|&p| topo.add_vertex(Vertex::new(p, 1e-7)))
        .collect();
    let mut sides: Vec<_> = (0..3)
        .map(|i| {
            OrientedEdge::new(
                topo.add_edge(Edge::new(v[i], v[i + 1], EdgeCurve::Line)),
                true,
            )
        })
        .collect();
    let top = topo.add_edge(Edge::new(v[0], v[3], EdgeCurve::NurbsCurve(outline)));
    sides.push(OrientedEdge::new(top, false));
    let wire = topo.add_wire(Wire::new(sides, true).unwrap());
    let face = topo.add_face(Face::new(
        wire,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        },
    ));
    extrude(topo, face, Vec3::new(0.0, 0.0, 1.0), HEIGHT).unwrap()
}

/// Cuts and intersects the part with the half space above `y`, a box larger
/// than it whose base lies below the part's or in its plane, and compares the
/// volume above `y` with `above`, within `slack`.
fn cut_above(outline: &NurbsCurve, y: f64, above: f64, faces: usize, slack: f64) {
    for (tilt, base) in [(0.0, -3.0), (0.7, -3.0), (0.0, 0.0), (0.7, 0.0)] {
        let pose = Mat4::translation(3.0, -1.0, 2.0) * Mat4::rotation_x(tilt);
        for op in [BooleanOp::Cut, BooleanOp::Intersect] {
            let mut topo = Topology::new();
            let body = part(&mut topo, outline.clone());
            let tool = make_box(&mut topo, 20.0, 9.0, 10.0).unwrap();
            transform_solid(&mut topo, tool, &Mat4::translation(-5.0, y, base)).unwrap();
            transform_solid(&mut topo, body, &pose).unwrap();
            transform_solid(&mut topo, tool, &pose).unwrap();
            let whole = solid_volume(&topo, body, 0.01).unwrap();
            let meshed = mesh_fallback_count();
            let result = boolean(&mut topo, op, body, tool).unwrap();
            let what = format!("{op:?} at y = {y}, base at {base}, tilted {tilt}");
            assert_eq!(mesh_fallback_count(), meshed, "{what}: meshed");
            assert!(validate_solid(&topo, result).unwrap().is_valid(), "{what}");
            let volume = solid_volume(&topo, result, 0.01).unwrap();
            let expected = if op == BooleanOp::Cut {
                whole - above
            } else {
                above
            };
            assert!(
                (volume - expected).abs() < slack,
                "{what}: volume {volume}, not {expected}"
            );
            if op == BooleanOp::Cut {
                assert_eq!(solid_faces(&topo, result).unwrap().len(), faces, "{what}");
            }
        }
    }
}

/// The volume between the outline and a chord `depth` from its extreme.
fn sliver(depth: f64) -> f64 {
    // `y` strays from the extreme by `7.75 (t - 8 / 15.5)^2`, and `dx = 10 dt`.
    10.0 * depth * (depth / 7.75).sqrt() * 4.0 / 3.0 * HEIGHT
}

#[test]
fn a_box_down_to_just_above_a_trough_leaves_the_trough() {
    let outline = outline(4.0, -1.0);
    let trough = outline.evaluate(8.0 / 15.5).y();
    for depth in [4e-4, 1e-4, 2e-5] {
        let y = trough + depth;
        // The mean height over the whole outline is `4 - 4/3 - 1/12`.
        let above = 10.0 * HEIGHT * (31.0 / 12.0 - y) + sliver(depth);
        cut_above(&outline, y, above, 8, 1e-3 * sliver(depth));
    }
}

#[test]
fn a_box_biting_the_crest_takes_the_crest_off() {
    let outline = outline(0.0, 1.0);
    let crest = outline.evaluate(8.0 / 15.5).y();
    for depth in [1e-3, 1e-4, 2e-5] {
        let above = sliver(depth);
        cut_above(&outline, crest - depth, above, 8, 1e-3 * above);
    }
}
