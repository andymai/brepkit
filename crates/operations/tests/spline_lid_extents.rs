//! A block whose lid is a spline with a narrow hump near one side, between
//! any few points sampled across it: the block's box holds the hump, and a
//! boolean with a solid that meets the block in the hump alone finds it.
#![allow(clippy::unwrap_used)]

use std::f64::consts::TAU;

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

/// A box 10 by 10 by 2 whose lid rises by [`hump`].
fn humped_block(topo: &mut Topology) -> SolidId {
    let block = make_box(topo, 10.0, 10.0, 2.0).unwrap();
    let lid = solid_faces(topo, block)
        .unwrap()
        .into_iter()
        .find(|&f| {
            matches!(topo.face(f).unwrap().surface(), FaceSurface::Plane { normal, .. } if normal.z() > 0.5)
        })
        .unwrap();
    let knots = [0.0, 0.0, 0.0, 0.05, 0.1, 0.15, 0.2, 1.0, 1.0, 1.0];
    let rows = (0..7)
        .map(|i| {
            let x = 5.0 * (knots[i + 1] + knots[i + 2]);
            let top = if i == 2 || i == 3 { 6.0 } else { 2.0 };
            [(0.0, 2.0), (5.0, top), (10.0, 2.0)]
                .map(|(y, z)| Point3::new(x, y, z))
                .to_vec()
        })
        .collect();
    let flat = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let surface =
        NurbsSurface::new(2, 2, knots.to_vec(), flat, rows, vec![vec![1.0; 3]; 7]).unwrap();
    topo.face_mut(lid)
        .unwrap()
        .set_surface(FaceSurface::Nurbs(surface));
    block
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

/// A vase: a spline profile turned round z, widest between its rims, and
/// the same stretched one way, whose wall reaches past what a few points
/// sampled round it do.
#[test]
fn the_box_of_a_vase_holds_its_belly() {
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
            "{name}: {read:?} reaches past the belly by {past:?}"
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
