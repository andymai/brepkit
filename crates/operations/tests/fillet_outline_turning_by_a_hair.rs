//! A plate's whole top outline rounded where two of its splines run on into
//! each other turning by a hair, as a drawn tip's do.
//!
//! Each round ends square to its own spline, so the two end up to a radius of
//! that turn apart. The trim, which matches contacts' ends at 1e-6, found them
//! apart, or a face a few microns wide was left between them. The edge down from the tip may also be stored a little off
//! both walls.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::fitting::interpolate;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::extrude::extrude;
use brepkit_operations::loft::loft;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::make_planar_face_from_wire;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::face::FaceId;
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const LENGTH: f64 = 30.0;
const WIDTH: f64 = 20.0;
const HEIGHT: f64 = 5.0;

/// The outline at height `z`, its walls leaning in by `lean`: along `x`, up
/// to the tip and back down, turning by `turn` at the tip.
fn outline(lean: f64, turn: f64, z: f64) -> [NurbsCurve; 3] {
    let inset = lean * z;
    let left = Point3::new(inset, 0.0, z);
    let right = Point3::new(LENGTH - inset, 0.0, z);
    let tip = Point3::new(0.5 * LENGTH, WIDTH - inset, z);
    let line = NurbsCurve::new(1, vec![0.0, 0.0, 1.0, 1.0], vec![left, right], vec![1.0; 2]);
    let spline = |points: [Point3; 4]| {
        let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        NurbsCurve::new(3, knots, points.to_vec(), vec![1.0; 4]).unwrap()
    };
    let up = spline([
        right,
        Point3::new(right.x() + 1.0, 8.0, z),
        Point3::new(tip.x() + 6.0, tip.y() + 6.0 * turn, z),
        tip,
    ]);
    let down = spline([
        tip,
        Point3::new(tip.x() - 7.0, tip.y(), z),
        Point3::new(left.x() - 1.0, 9.0, z),
        left,
    ]);
    [line.unwrap(), up, down]
}

fn face(topo: &mut Topology, curves: &[NurbsCurve; 3]) -> FaceId {
    let ids = [0, 1, 2].map(|k: usize| {
        let start = curves[k].control_points()[0];
        topo.add_vertex(Vertex::new(start, 1e-7))
    });
    let [line, up, down] = curves.clone();
    let edges = [
        Edge::new(ids[0], ids[1], EdgeCurve::Line),
        Edge::new(ids[1], ids[2], EdgeCurve::NurbsCurve(up)),
        Edge::new(ids[2], ids[0], EdgeCurve::NurbsCurve(down)),
    ];
    assert_eq!(line.degree(), 1);
    let edges = edges.map(|e| OrientedEdge::new(topo.add_edge(e), true));
    let wire = topo.add_wire(Wire::new(edges.to_vec(), true).unwrap());
    make_planar_face_from_wire(topo, wire).unwrap()
}

/// `edge`, a straight one, bowed `by` a vector at its middle.
fn bow(topo: &mut Topology, edge: EdgeId, by: Vec3) {
    let data = topo.edge(edge).unwrap();
    let [a, b] = [data.start(), data.end()].map(|v| topo.vertex(v).unwrap().point());
    let points: Vec<Point3> = (0..=40)
        .map(|k| {
            let t = f64::from(k) / 40.0;
            a + (b - a) * t + by * (std::f64::consts::PI * t).sin()
        })
        .collect();
    let curve = EdgeCurve::NurbsCurve(interpolate(&points, 3).unwrap());
    topo.edge_mut(edge).unwrap().set_curve(curve);
}

/// The plate in a pose, with its outline's three edges at `z = 0`, the two
/// splines first.
fn plate(pose: &str, lean: f64, turn: f64, bowed: f64) -> (Topology, SolidId, [EdgeId; 3]) {
    let mut topo = Topology::new();
    let faces = [0.0, HEIGHT].map(|z| face(&mut topo, &outline(lean, turn, z)));
    let mut solid = loft(&mut topo, &faces).unwrap();
    let ends = |topo: &Topology, e: EdgeId| {
        let e = topo.edge(e).unwrap();
        [e.start(), e.end()].map(|v| topo.vertex(v).unwrap().point())
    };
    // The edge whose ends stand at these `x`, either side of the mirror, and
    // whether both are at `z = 0`.
    let place = |topo: &Topology, solid: SolidId, wanted: [f64; 2], low: bool| {
        let edges = solid_edges(topo, solid).unwrap();
        let place = edges.iter().position(|&e| {
            let [a, b] = ends(topo, e);
            let at = |p: Point3, x: f64| (p.x().abs() - x).abs() < 1.0;
            let [x, y] = wanted;
            (a.z().max(b.z()) < 1e-9) == low && (at(a, x) && at(b, y) || at(a, y) && at(b, x))
        });
        place.unwrap()
    };
    let tip = 0.5 * LENGTH;
    if bowed > 0.0 {
        let down = place(&topo, solid, [tip, tip], false);
        let down = solid_edges(&topo, solid).unwrap()[down];
        bow(&mut topo, down, Vec3::new(0.0, bowed, 0.0));
    }
    if pose == "mirrored" {
        let (from, normal) = (Point3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
        solid = mirror(&mut topo, solid, from, normal).unwrap();
    }
    let places = [[LENGTH, tip], [tip, 0.0], [0.0, LENGTH]].map(|xs| place(&topo, solid, xs, true));
    if pose == "turned" {
        let turn =
            Mat4::translation(30.0, -20.0, 5.0) * Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1);
        transform_solid(&mut topo, solid, &turn).unwrap();
    }
    let edges = solid_edges(&topo, solid).unwrap();
    (topo, solid, places.map(|k| edges[k]))
}

/// What a round takes along one side for each unit of its radius squared, as
/// the radius goes to nothing: the corner less the arc in it, along the edge.
fn taken_when_small(top: &NurbsCurve, bottom: &NurbsCurve) -> f64 {
    let steps = 4000_u32;
    let step = 1.0 / f64::from(steps);
    (0..steps)
        .map(|k| {
            let [a, m, b] = [0.0, 0.5, 1.0].map(|part| (f64::from(k) + part) * step);
            let along = top.evaluate(b) - top.evaluate(a);
            let out = along.cross(bottom.evaluate(m) - top.evaluate(m));
            // The outline runs anticlockwise, so its walls face the right.
            let turn = Vec3::new(0.0, 0.0, -1.0)
                .dot(out.normalize().unwrap())
                .acos();
            ((turn / 2.0).tan() - turn / 2.0) * along.length()
        })
        .sum()
}

fn check(pose: &str) {
    for lean in [0.02, -0.02, 0.13] {
        for (turn, bowed) in [(1e-5, 0.0), (5e-4, 0.0), (5e-4, 5e-6), (-1e-3, 5e-6)] {
            let (top, bottom) = (outline(lean, turn, 0.0), outline(lean, turn, HEIGHT));
            let small = [0, 1, 2].map(|k| taken_when_small(&top[k], &bottom[k]));
            let (topo, solid, edges) = plate(pose, lean, turn, bowed);
            // The whole is measured with its edge exact: a measure of the
            // bowed one follows the bow.
            let (exact, solid_exact, _) = plate(pose, lean, turn, 0.0);
            let whole = solid_volume(&exact, solid_exact, 1e-3).unwrap();
            for (count, small) in [(2, small[1] + small[2]), (3, small.iter().sum())] {
                // The straight edge's corner with a spline is refused where the
                // walls lean out, whether or not the splines turn.
                if count == 3 && lean < 0.0 {
                    continue;
                }
                let at = format!("{pose}, lean {lean}, turn {turn}, bowed {bowed}, {count} edges");
                let taken = [0.05, 0.4, 0.8].map(|r| {
                    let mut topo = topo.clone();
                    let made = fillet_v2(&mut topo, solid, &edges[..count], r)
                        .unwrap_or_else(|e| panic!("{at}, r {r}: {e}"));
                    assert!(made.failed.is_empty(), "{at}, r {r}: {:?}", made.failed);
                    let valid = validate_solid(&topo, made.solid).unwrap();
                    assert!(valid.is_valid(), "{at}, r {r}: {:?}", valid.issues);
                    let faces = solid_faces(&topo, made.solid).unwrap().len();
                    assert_eq!(faces, 5 + count, "{at}, r {r}");
                    whole - solid_volume(&topo, made.solid, 1e-3).unwrap()
                });
                // What a round takes for each unit of `r * r`, and what two
                // share at a corner, change with `r` in step: the two larger
                // radii give what it is at none.
                let per_square = 2.0 * taken[1] / 0.16 - taken[2] / 0.64;
                assert!(
                    (per_square - small).abs() <= 1e-3 * small,
                    "{at}: took {per_square} for {small}"
                );
            }
        }
    }
}

/// A prism on two splines that close on each other, turning by little more
/// than a thousandth at the first's start, its bottom rounded whole. Moved on
/// to their walls' crossing there, the two rounds leave a corner that does not
/// close; ended on the sections they were walked to, they round it.
#[test]
fn two_splines_closing_on_each_other() {
    let point = |(x, y): (f64, f64)| Point3::new(x, y, 0.0);
    let wide = [
        [
            (34.565_716_713, 9.265_784_871),
            (17.770_335_698, 53.550_465_859),
            (-42.935_388_730, 43.087_181_773),
        ],
        [
            (-36.002_759_888, -3.765_314_969),
            (-29.070_131_046, -50.617_811_712),
            (51.303_513_468, -35.040_692_685),
        ],
    ];
    let narrow = [
        [
            (36.593_138_672, 7.510_650_249),
            (18.326_916_187, 53.223_186_090),
            (-30.549_696_993, 51.573_122_767),
        ],
        [
            (-37.849_889_340, 2.890_497_442),
            (-45.089_222_718, -45.801_215_088),
            (54.745_022_854, -38.247_408_249),
        ],
    ];
    let turn = Mat4::translation(-31.0, 12.0, 45.0) * Mat4::rotation_x(0.7) * Mat4::rotation_z(1.9);
    let over = Mat4::scale(-1.0, 1.0, 1.0);
    for (outline, height, r, pose) in [
        (wide, 23.637_499, 10.744_318, over),
        (narrow, 15.0, 0.155_160_6, turn),
    ] {
        let curves = [0, 1].map(|k| {
            let [a, b, c] = outline[k].map(point);
            let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
            let d = point(outline[1 - k][0]);
            NurbsCurve::new(3, knots, vec![a, b, c, d], vec![1.0; 4]).unwrap()
        });
        let mut topo = Topology::new();
        let ends = curves
            .each_ref()
            .map(|curve| topo.add_vertex(Vertex::new(curve.control_points()[0], 1e-7)));
        let edges = [0, 1].map(|k| {
            let curve = EdgeCurve::NurbsCurve(curves[k].clone());
            let edge = topo.add_edge(Edge::new(ends[k], ends[1 - k], curve));
            OrientedEdge::new(edge, true)
        });
        let wire = topo.add_wire(Wire::new(edges.to_vec(), true).unwrap());
        let base = make_planar_face_from_wire(&mut topo, wire).unwrap();
        let solid = extrude(&mut topo, base, Vec3::new(0.0, 0.0, 1.0), height).unwrap();
        let low: Vec<EdgeId> = solid_edges(&topo, solid)
            .unwrap()
            .into_iter()
            .filter(|&edge| {
                let edge = topo.edge(edge).unwrap();
                [edge.start(), edge.end()]
                    .iter()
                    .all(|&v| topo.vertex(v).unwrap().point().z().abs() < 1e-9)
            })
            .collect();
        assert_eq!(low.len(), 2);
        transform_solid(&mut topo, solid, &pose).unwrap();
        let whole = solid_volume(&topo, solid, 1e-3).unwrap();
        let made = fillet_v2(&mut topo, solid, &low, r).unwrap_or_else(|e| panic!("r {r}: {e}"));
        assert!(made.failed.is_empty(), "r {r}: {:?}", made.failed);
        let valid = validate_solid(&topo, made.solid).unwrap();
        assert!(valid.is_valid(), "r {r}: {:?}", valid.issues);
        // The corner less its arc, carried once round inside the outline.
        let length: f64 = curves
            .iter()
            .flat_map(|curve| {
                (0..8000).map(|k| {
                    let [a, b] = [k, k + 1].map(|k| curve.evaluate(f64::from(k) / 8000.0));
                    (b - a).length()
                })
            })
            .sum();
        let quarter = std::f64::consts::FRAC_PI_4;
        let want = r * r * ((1.0 - quarter) * length)
            - std::f64::consts::TAU * r.powi(3) * (5.0 / 6.0 - quarter);
        let took = whole - solid_volume(&topo, made.solid, 1e-3).unwrap();
        assert!(
            (took - want).abs() < 1e-3 * want,
            "r {r}: took {took}, not {want}"
        );
    }
}

#[test]
fn as_built() {
    check("as built");
}

#[test]
fn turned() {
    check("turned");
}

#[test]
fn mirrored() {
    check("mirrored");
}
