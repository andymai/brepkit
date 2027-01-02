//! A prism whose outline is one closed B-spline, flush at both ends with a
//! prism of another such outline round it, where the two outlines pass each
//! other close by without a contact.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const HEIGHT: f64 = 10.0;

const AROUND: &[(f64, f64)] = &[
    (20.41, 9.94),
    (14.75, 24.01),
    (-0.28, 21.65),
    (-12.53, 15.49),
    (-19.22, 1.82),
    (-12.92, -12.74),
    (1.91, -13.86),
    (15.88, -15.36),
    (26.14, -3.8),
];

/// Inside [`AROUND`], and 0.13 from it at the nearest.
const WITHIN: &[(f64, f64)] = &[
    (22.77, 0.0),
    (21.11, 6.22),
    (17.51, 10.38),
    (13.24, 13.26),
    (8.72, 11.25),
    (4.74, 8.36),
    (1.77, 3.28),
    (1.83, -3.26),
    (4.85, -8.23),
    (8.65, -11.49),
    (13.22, -13.1),
    (18.21, -11.7),
    (21.38, -6.4),
];

/// The closed cubic on `poles`, its knots one apart.
fn outline(poles: &[(f64, f64)], z: f64) -> NurbsCurve {
    let poles: Vec<Point3> = poles
        .iter()
        .chain(&poles[..1])
        .map(|&(x, y)| Point3::new(x, y, z))
        .collect();
    let spans = poles.len() - 3;
    let mut knots = vec![0.0; 3];
    knots.extend((0..=spans).map(|k| k as f64));
    knots.extend([spans as f64; 3]);
    let weights = vec![1.0; poles.len()];
    NurbsCurve::new(3, knots, poles, weights).unwrap()
}

/// The area inside [`outline`]: three Gauss nodes on each span are exact for
/// the integral of `x dy`.
fn area(poles: &[(f64, f64)]) -> f64 {
    let curve = outline(poles, 0.0);
    let off = 0.5 * 0.6_f64.sqrt();
    (0..poles.len() - 2)
        .flat_map(|k| [(-off, 5.0), (0.0, 8.0), (off, 5.0)].map(|(d, w)| (k as f64 + 0.5 + d, w)))
        .map(|(u, w)| w / 18.0 * curve.evaluate(u).x() * curve.derivatives(u, 1)[1].y())
        .sum()
}

fn prism(topo: &mut Topology, poles: &[(f64, f64)]) -> SolidId {
    let (low, high) = (outline(poles, 0.0), outline(poles, HEIGHT));
    let sheet = NurbsSurface::new(
        3,
        1,
        low.knots().to_vec(),
        vec![0.0, 0.0, 1.0, 1.0],
        low.control_points()
            .iter()
            .zip(high.control_points())
            .map(|(&a, &b)| vec![a, b])
            .collect(),
        vec![vec![1.0; 2]; low.control_points().len()],
    )
    .unwrap();
    let a = topo.add_vertex(Vertex::new(low.control_points()[0], 1e-7));
    let b = topo.add_vertex(Vertex::new(high.control_points()[0], 1e-7));
    let bottom = topo.add_edge(Edge::new(a, a, EdgeCurve::NurbsCurve(low)));
    let top = topo.add_edge(Edge::new(b, b, EdgeCurve::NurbsCurve(high)));
    let seam = topo.add_edge(Edge::new(a, b, EdgeCurve::Line));
    let mut face = |edges: &[(EdgeId, bool)], surface: FaceSurface| {
        let edges = edges
            .iter()
            .map(|&(e, forward)| OrientedEdge::new(e, forward))
            .collect();
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        topo.add_face(Face::new(wire, vec![], surface))
    };
    let cap = |z: f64, d: f64| FaceSurface::Plane {
        normal: Vec3::new(0.0, 0.0, z),
        d,
    };
    let faces = vec![
        face(
            &[(bottom, true), (seam, true), (top, false), (seam, false)],
            FaceSurface::Nurbs(sheet),
        ),
        face(&[(bottom, false)], cap(-1.0, 0.0)),
        face(&[(top, true)], cap(1.0, HEIGHT)),
    ];
    let shell = topo.add_shell(Shell::new(faces).unwrap());
    topo.add_solid(Solid::new(shell, vec![]))
}

#[test]
fn closed_splines_that_pass_close_by_are_not_cut_there() {
    let (around, within) = (HEIGHT * area(AROUND), HEIGHT * area(WITHIN));
    let turned = Mat4::rotation_z(0.7) * Mat4::rotation_x(0.4);
    let exact = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    for (pose, place) in [
        ("as built", Mat4::identity()),
        ("turned", turned),
        ("mirrored", turned * Mat4::scale(-1.0, 1.0, 1.0)),
    ] {
        for (op, want) in [
            (BooleanOp::Intersect, within),
            (BooleanOp::Cut, around - within),
            (BooleanOp::Fuse, around),
        ] {
            let mut topo = Topology::new();
            let outer = prism(&mut topo, AROUND);
            let inner = prism(&mut topo, WITHIN);
            for solid in [outer, inner] {
                transform_solid(&mut topo, solid, &place).unwrap();
            }
            let result = boolean_with_options(&mut topo, op, outer, inner, exact)
                .unwrap_or_else(|e| panic!("{pose} {op:?}: {e}"));
            let report = validate_solid(&topo, result).unwrap();
            assert!(report.is_valid(), "{pose} {op:?}: {:?}", report.issues);
            let mesh = tessellate_solid(&topo, result, 0.02).unwrap();
            assert!(is_watertight(&mesh), "{pose} {op:?}: open");
            let volume = solid_volume(&topo, result, 0.01).unwrap();
            assert!(
                (volume - want).abs() < 1e-3,
                "{pose} {op:?}: {volume} for {want}"
            );
        }
    }
}
