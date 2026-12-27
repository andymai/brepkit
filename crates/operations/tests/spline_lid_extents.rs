//! A block whose lid is a spline with a narrow hump near one side, between
//! any few points sampled across it: the block's box holds the hump, and a
//! boolean with a solid that meets the block in the hump alone finds it.
#![allow(clippy::unwrap_used)]

use std::f64::consts::TAU;

use brepkit_math::aabb::Aabb3;
use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOptions, compound_cut};
use brepkit_operations::compound_ops::fuse_all;
use brepkit_operations::measure::{
    solid_bounding_box, solid_bounding_box_transformed, solid_volume,
};
use brepkit_operations::primitives::make_box;
use brepkit_operations::revolve::revolve;
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::compound::Compound;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

/// The hump's height over the lid at `(x, y)`: 2 at `(1, 5)`, on a base
/// `0 < x < 2`.
fn hump(x: f64, y: f64) -> f64 {
    let across = if x <= 0.0 || x >= 2.0 {
        0.0
    } else if x < 0.5 {
        2.0 * x * x
    } else if x <= 1.5 {
        2.0f64.mul_add(-(1.0 - x) * (1.0 - x), 1.0)
    } else {
        2.0 * (2.0 - x) * (2.0 - x)
    };
    8.0 * across * (y / 10.0) * (1.0 - y / 10.0)
}

/// A box 10 by 10 by 2 whose lid lies on `surface`.
fn block_under(topo: &mut Topology, surface: NurbsSurface) -> SolidId {
    let block = make_box(topo, 10.0, 10.0, 2.0).unwrap();
    let lid = solid_faces(topo, block)
        .unwrap()
        .into_iter()
        .find(|&f| {
            matches!(topo.face(f).unwrap().surface(), FaceSurface::Plane { normal, .. } if normal.z() > 0.5)
        })
        .unwrap();
    topo.face_mut(lid)
        .unwrap()
        .set_surface(FaceSurface::Nurbs(surface));
    block
}

/// A box 10 by 10 by 2 whose lid lies on the quadratic spline surface with
/// these knots across `x`, in tenths of the block, and this height over the
/// lid at the middle control point of each row: it rises by half of that at
/// `y = 5`, and the lid's rim is the box's own.
fn lidded_block(topo: &mut Topology, knots: &[f64], tops: &[f64]) -> SolidId {
    let rows = tops
        .iter()
        .enumerate()
        .map(|(i, top)| {
            let x = 5.0 * (knots[i + 1] + knots[i + 2]);
            [(0.0, 2.0), (5.0, 2.0 + top), (10.0, 2.0)]
                .map(|(y, z)| Point3::new(x, y, z))
                .to_vec()
        })
        .collect();
    let flat = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let weights = vec![vec![1.0; 3]; tops.len()];
    let surface = NurbsSurface::new(2, 2, knots.to_vec(), flat, rows, weights).unwrap();
    block_under(topo, surface)
}

/// A box 10 by 10 by 2 whose lid rises by [`hump`].
fn humped_block(topo: &mut Topology) -> SolidId {
    let knots = [0.0, 0.0, 0.0, 0.05, 0.1, 0.15, 0.2, 1.0, 1.0, 1.0];
    lidded_block(topo, &knots, &[0.0, 0.0, 4.0, 4.0, 0.0, 0.0, 0.0])
}

/// Gives each spline face of the solid other parameters, scaled and shifted
/// in `u` and in `v`: no point of the solid moves.
fn reparametrize(topo: &mut Topology, solid: SolidId, u: (f64, f64), v: (f64, f64)) {
    for face in solid_faces(topo, solid).unwrap() {
        let FaceSurface::Nurbs(s) = topo.face(face).unwrap().surface().clone() else {
            continue;
        };
        let moved = |knots: &[f64], (scale, shift): (f64, f64)| {
            knots.iter().map(|k| k * scale + shift).collect::<Vec<_>>()
        };
        let surface = NurbsSurface::new(
            s.degree_u(),
            s.degree_v(),
            moved(s.knots_u(), u),
            moved(s.knots_v(), v),
            s.control_points().to_vec(),
            s.weights().to_vec(),
        )
        .unwrap();
        topo.face_mut(face)
            .unwrap()
            .set_surface(FaceSurface::Nurbs(surface));
    }
}

/// A bar 4 by 4 by 6 whose floor is at z = 3, over the hump's top.
fn bar_over_the_hump(topo: &mut Topology) -> SolidId {
    let bar = make_box(topo, 4.0, 4.0, 6.0).unwrap();
    transform_solid(topo, bar, &Mat4::translation(-1.0, 3.0, 3.0)).unwrap();
    bar
}

/// The volume of the hump itself, and of its top inside the bar.
fn hump_volumes() -> (f64, f64) {
    const STEPS: u32 = 1000;
    let step = 10.0 / f64::from(STEPS);
    let (mut whole, mut inside) = (0.0, 0.0);
    for i in 0..STEPS / 5 {
        for j in 0..STEPS {
            let y = step * (f64::from(j) + 0.5);
            let rise = hump(step * (f64::from(i) + 0.5), y);
            whole += rise;
            if (3.0..7.0).contains(&y) {
                inside += (rise - 1.0).max(0.0);
            }
        }
    }
    (whole * step * step, inside * step * step)
}

#[test]
fn the_box_of_a_block_holds_its_lids_hump() {
    let mut topo = Topology::new();
    let block = humped_block(&mut topo);
    let read = solid_bounding_box(&topo, block).unwrap();
    assert!(
        (read.max - Point3::new(10.0, 10.0, 4.0)).length() < 1e-9,
        "{read:?}"
    );
    assert!(
        (read.min - Point3::new(0.0, 0.0, 0.0)).length() < 1e-9,
        "{read:?}"
    );

    let turn = Mat4::rotation_y(0.4) * Mat4::rotation_x(-0.3);
    let placed = solid_bounding_box_transformed(&topo, block, &turn).unwrap();
    let mut far = f64::NEG_INFINITY;
    for i in 0..=1000 {
        for j in 0..=1000 {
            let (x, y) = (f64::from(i) / 100.0, f64::from(j) / 100.0);
            far = far.max(turn.mul_point(Point3::new(x, y, 2.0 + hump(x, y))).z());
        }
    }
    let past = placed.max.z() - far;
    assert!((-1e-12..1e-4).contains(&past), "{placed:?}, not {far}");
}

/// A box is of the solid's points, however its faces' surfaces are
/// parametrized: neither the scale of the knots nor where they start counts.
#[test]
fn the_box_does_not_depend_on_the_scale_of_a_lids_knots() {
    let same = (1.0, 0.0);
    let scales = [
        ((10.0, 0.0), same),
        (same, (10.0, 0.0)),
        ((1.0, 50.0), same),
        ((1000.0, -37.0), (0.01, 5.0)),
        ((0.01, 5.0), (1000.0, -37.0)),
    ];
    for (u, v) in scales {
        let mut topo = Topology::new();
        let block = humped_block(&mut topo);
        reparametrize(&mut topo, block, u, v);
        let read = solid_bounding_box(&topo, block).unwrap();
        assert!(
            (read.max.z() - 4.0).abs() < 1e-9,
            "u by {u:?}, v by {v:?}: {read:?}"
        );
    }
}

/// Two humps, the lower with its top on a knot and the higher with its top
/// in the middle of a knot span: samples at the span's ends and thirds read
/// the higher one lower.
#[test]
fn the_box_holds_the_higher_of_two_humps() {
    let knots = [
        0.0, 0.0, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.0, 1.0,
    ];
    let mut tops = [0.0; 12];
    // Two rows raised alike reach their own height at the knot between them;
    // one alone reaches three quarters of it, and 13/18 at a third.
    (tops[3], tops[4], tops[7]) = (2.95, 2.95, 4.0);
    let mut topo = Topology::new();
    let block = lidded_block(&mut topo, &knots, &tops);
    let read = solid_bounding_box(&topo, block).unwrap();
    assert!((read.max.z() - 3.5).abs() < 1e-9, "{read:?}");
}

/// The lid's surface runs on past the block, as a file's often does, and
/// rises there higher than anywhere on the lid.
#[test]
fn the_box_holds_the_lids_hump_beside_a_higher_one_past_its_rim() {
    let knots = [
        0.0, 0.0, 0.0, 0.05, 0.1, 0.15, 0.2, 1.0, 1.1, 1.15, 1.2, 1.25, 1.3, 2.0, 2.0, 2.0,
    ];
    let mut tops = [0.0; 13];
    (tops[2], tops[3], tops[8], tops[9]) = (4.0, 4.0, 16.0, 16.0);
    let mut topo = Topology::new();
    let block = lidded_block(&mut topo, &knots, &tops);
    let read = solid_bounding_box(&topo, block).unwrap();
    assert!((read.max.z() - 4.0).abs() < 1e-9, "{read:?}");
}

/// Lids of many humps and hollows: no point of the lid lies outside the
/// block's box, upright or turned. Half of the surfaces run on past two sides
/// of the block and rise higher there; the box fits a lid on one that does
/// not.
#[test]
fn no_point_of_a_rough_lid_lies_outside_the_box() {
    let turn = Mat4::rotation_y(0.4) * Mat4::rotation_x(-0.3);
    let mut wrong = Vec::new();
    let mut state = 7_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        f64::from(u32::try_from(state >> 33).unwrap()) / f64::from(1_u32 << 31)
    };
    for lid in 0..60 {
        let runs_on = lid % 2 == 0;
        let spans = if runs_on { 16 } else { 10 };
        let rows = spans + 2;
        let knots: Vec<f64> = (0..rows + 3)
            .map(|k| (k as f64 - 2.0).clamp(0.0, spans as f64) / 10.0)
            .collect();
        // The rows and columns that shape the lines over the block's sides.
        let on_rim = |i: usize| {
            i == 0 || i == rows - 1 || (knots[i] < 1.0 - 1e-9 && knots[i + 3] > 1.0 + 1e-9)
        };
        let points: Vec<Vec<Point3>> = (0..rows)
            .map(|i| {
                (0..rows)
                    .map(|j| {
                        let [x, y] = [i, j].map(|k| 5.0 * (knots[k + 1] + knots[k + 2]));
                        let most = if x.max(y) > 10.0 { 20.0 } else { 5.0 };
                        let rise = most * next() - 1.0;
                        let z = if on_rim(i) || on_rim(j) {
                            2.0
                        } else {
                            2.0 + rise
                        };
                        Point3::new(x, y, z)
                    })
                    .collect()
            })
            .collect();
        let weights = vec![vec![1.0; rows]; rows];
        let surface =
            NurbsSurface::new(2, 2, knots.clone(), knots.clone(), points, weights).unwrap();
        let mut topo = Topology::new();
        let block = block_under(&mut topo, surface.clone());
        for (name, pose) in [("upright", Mat4::identity()), ("turned", turn)] {
            let read = solid_bounding_box_transformed(&topo, block, &pose).unwrap();
            let mut held = [0.0, 10.0].into_iter().flat_map(|x| {
                [0.0, 10.0]
                    .into_iter()
                    .flat_map(move |y| [0.0, 2.0].map(|z| Point3::new(x, y, z)))
            });
            let mut truth = Aabb3::from_points(held.by_ref().map(|p| pose.mul_point(p)));
            for i in 0..=120 {
                for j in 0..=120 {
                    let (u, v) = (f64::from(i) / 120.0, f64::from(j) / 120.0);
                    let p = pose.mul_point(surface.evaluate(u, v));
                    truth = truth.union(Aabb3 { min: p, max: p });
                }
            }
            let short = [read.min - truth.min, truth.max - read.max]
                .iter()
                .flat_map(|d| [d.x(), d.y(), d.z()])
                .fold(f64::NEG_INFINITY, f64::max);
            let past = [truth.min - read.min, read.max - truth.max]
                .iter()
                .flat_map(|d| [d.x(), d.y(), d.z()])
                .fold(f64::NEG_INFINITY, f64::max);
            if short > 1e-9 || (past > 0.02 && !runs_on) {
                wrong.push(format!(
                    "lid {lid} {name}: short by {short}, past by {past}"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{} of 120: {wrong:#?}", wrong.len());
}

/// A vase: a spline profile turned round z, widest between its rims, and
/// the same stretched one way, whose wall reaches past what a few points
/// sampled round it do. Its wall as a file can write it too: no seam, one
/// rim its outline and the other a hole in it, and its knots on any scale.
#[test]
fn the_box_of_a_vase_holds_its_belly() {
    let same = (1.0, 0.0);
    for seam in [true, false] {
        a_vases_box_holds_its_belly(seam, same, same);
        a_vases_box_holds_its_belly(seam, (10.0, 0.0), same);
        a_vases_box_holds_its_belly(seam, (0.01, 5.0), (1000.0, -37.0));
    }
}

fn a_vases_box_holds_its_belly(seam: bool, u: (f64, f64), v: (f64, f64)) {
    let profile = [(2.0, 0.0), (6.0, 1.0), (1.0, 6.0), (1.5, 8.0)];
    let radius = |t: f64| {
        let s = 1.0 - t;
        let [a, b, c, d] = profile.map(|(rho, _)| rho);
        a * s * s * s + 3.0 * b * s * s * t + 3.0 * c * s * t * t + d * t * t * t
    };
    let widest = (0..=100_000)
        .map(|k| radius(f64::from(k) / 100_000.0))
        .fold(0.0, f64::max);

    let mut topo = Topology::new();
    let points = profile.map(|(rho, z)| Point3::new(rho, 0.0, z));
    let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let side = NurbsCurve::new(3, knots, points.to_vec(), vec![1.0; 4]).unwrap();
    let foot = Point3::new(0.0, 0.0, 0.0);
    let corners = [points[0], points[3], Point3::new(0.0, 0.0, 8.0), foot]
        .map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
    let curves = [
        EdgeCurve::NurbsCurve(side),
        EdgeCurve::Line,
        EdgeCurve::Line,
        EdgeCurve::Line,
    ];
    let mut edges = Vec::new();
    for (k, curve) in curves.into_iter().enumerate() {
        let edge = Edge::new(corners[k], corners[(k + 1) % 4], curve);
        edges.push(OrientedEdge::new(topo.add_edge(edge), true));
    }
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let plane = FaceSurface::Plane {
        normal: Vec3::new(0.0, -1.0, 0.0),
        d: 0.0,
    };
    let face = topo.add_face(Face::new(wire, vec![], plane));
    let vase = revolve(&mut topo, face, foot, Vec3::new(0.0, 0.0, 1.0), TAU).unwrap();
    if !seam {
        let mut walls = Vec::new();
        for f in solid_faces(&topo, vase).unwrap() {
            if matches!(topo.face(f).unwrap().surface(), FaceSurface::Nurbs(_)) {
                walls.push(f);
            }
        }
        assert_eq!(walls.len(), 1);
        let outline = topo
            .wire(topo.face(walls[0]).unwrap().outer_wire())
            .unwrap();
        let rims: Vec<OrientedEdge> = outline
            .edges()
            .iter()
            .filter(|oe| topo.edge(oe.edge()).unwrap().is_closed())
            .copied()
            .collect();
        assert_eq!(rims.len(), 2);
        let [outer, hole] =
            [rims[0], rims[1]].map(|rim| topo.add_wire(Wire::new(vec![rim], true).unwrap()));
        let wall = topo.face_mut(walls[0]).unwrap();
        wall.set_outer_wire(outer);
        *wall.inner_wires_mut() = vec![hole];
    }
    reparametrize(&mut topo, vase, u, v);
    for (name, stretch) in [("round", 1.0), ("stretched", 1.3)] {
        if stretch > 1.0 {
            transform_solid(&mut topo, vase, &Mat4::scale(stretch, 1.0, 1.0)).unwrap();
        }
        let read = solid_bounding_box(&topo, vase).unwrap();
        // The seam, a spline edge, is bounded by its control points, which
        // stand a little off it.
        let past = [
            -read.min.x() - widest * stretch,
            read.max.x() - widest * stretch,
            -read.min.y() - widest,
            read.max.y() - widest,
        ];
        assert!(
            past.iter().all(|p| (-1e-9..0.04).contains(p)),
            "{name}, seam {seam}, u by {u:?}, v by {v:?}: {read:?} reaches past the belly by {past:?}"
        );
    }
}

#[test]
fn a_bar_that_meets_the_block_in_its_hump_is_fused_to_it() {
    let mut topo = Topology::new();
    let block = humped_block(&mut topo);
    let bar = bar_over_the_hump(&mut topo);
    let pair = topo.add_compound(Compound::new(vec![block, bar]));
    let fused = fuse_all(&mut topo, pair).unwrap();
    let report = validate_solid(&topo, fused).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    let (whole, inside) = hump_volumes();
    let truth = 200.0 + whole + 96.0 - inside;
    let volume = solid_volume(&topo, fused, 1e-3).unwrap();
    assert!((volume - truth).abs() < 1e-3, "{volume}, not {truth}");
}

#[test]
fn tools_that_meet_in_a_hump_cut_what_either_covers() {
    let mut topo = Topology::new();
    let target = make_box(&mut topo, 30.0, 30.0, 30.0).unwrap();
    transform_solid(&mut topo, target, &Mat4::translation(-10.0, -10.0, -10.0)).unwrap();
    let block = humped_block(&mut topo);
    let bar = bar_over_the_hump(&mut topo);
    let cut = compound_cut(&mut topo, target, &[block, bar], BooleanOptions::default()).unwrap();
    let (whole, inside) = hump_volumes();
    let truth = 27000.0 - (200.0 + whole + 96.0 - inside);
    let volume = solid_volume(&topo, cut, 1e-3).unwrap();
    assert!((volume - truth).abs() < 1e-3, "{volume}, not {truth}");
}
