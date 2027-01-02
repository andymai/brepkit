//! A block whose bottom passes through a saddle's centre, where the centre is
//! on a side of the saddle patch. That side only touches the block's plane.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::make_box;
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

/// Half the part's width.
const HALF: f64 = 13.7;
const RISE: f64 = 3.1;
const FALL: f64 = 1.2;

/// The four poles on `[-HALF, HALF]` of the cubic that is `(x - at)^2`.
fn square_poles(at: f64) -> [f64; 4] {
    [0, 1, 2, 3].map(|i| {
        let u = [0, 1, 2].map(|k| if k < i { HALF - at } else { -HALF - at });
        (u[0] * u[1] + u[0] * u[2] + u[1] * u[2]) / 3.0
    })
}

/// The poles of `z = 10 + RISE ((x + HALF) / HALF)^2 - FALL (y / HALF)^2`.
fn saddle_poles() -> Vec<Vec<Point3>> {
    let (along, across) = (square_poles(-HALF), square_poles(0.0));
    let spread = |i: usize| -HALF + 2.0 * HALF * i as f64 / 3.0;
    let size = HALF * HALF;
    (0..4)
        .map(|i| {
            (0..4)
                .map(|j| {
                    let z = 10.0 + RISE * along[i] / size - FALL * across[j] / size;
                    Point3::new(spread(i), spread(j), z)
                })
                .collect()
        })
        .collect()
}

/// A square block from z = 0 up to the saddle.
fn part(topo: &mut Topology) -> SolidId {
    let ends = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let poles = saddle_poles();
    let rims = [
        [0, 1, 2, 3].map(|i| poles[i][0]),
        [0, 1, 2, 3].map(|j| poles[3][j]),
        [3, 2, 1, 0].map(|i| poles[i][3]),
        [3, 2, 1, 0].map(|j| poles[0][j]),
    ];
    let saddle = NurbsSurface::new(
        3,
        3,
        ends.clone(),
        ends.clone(),
        poles,
        vec![vec![1.0; 4]; 4],
    )
    .unwrap();
    let low = rims.map(|rim| {
        let foot = Point3::new(rim[0].x(), rim[0].y(), 0.0);
        topo.add_vertex(Vertex::new(foot, 1e-7))
    });
    let high = rims.map(|rim| topo.add_vertex(Vertex::new(rim[0], 1e-7)));
    let next = |i: usize| (i + 1) % 4;
    let mut line = |a, b| topo.add_edge(Edge::new(a, b, EdgeCurve::Line));
    let base = [0, 1, 2, 3].map(|i| line(low[i], low[next(i)]));
    let posts = [0, 1, 2, 3].map(|i| line(low[i], high[i]));
    let tops = [0, 1, 2, 3].map(|i| {
        let curve = NurbsCurve::new(3, ends.clone(), rims[i].to_vec(), vec![1.0; 4]).unwrap();
        topo.add_edge(Edge::new(
            high[i],
            high[next(i)],
            EdgeCurve::NurbsCurve(curve),
        ))
    });
    let mut face = |edges: &[(EdgeId, bool)], surface: FaceSurface| {
        let edges = edges
            .iter()
            .map(|&(e, forward)| OrientedEdge::new(e, forward))
            .collect();
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        topo.add_face(Face::new(wire, vec![], surface))
    };
    let plane = |x: f64, y: f64, z: f64, d: f64| FaceSurface::Plane {
        normal: Vec3::new(x, y, z),
        d,
    };
    let mut faces = vec![
        face(
            &[3, 2, 1, 0].map(|i| (base[i], false)),
            plane(0.0, 0.0, -1.0, 0.0),
        ),
        face(&tops.map(|e| (e, true)), FaceSurface::Nurbs(saddle)),
    ];
    let outward = [(0.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)];
    for (i, (x, y)) in outward.into_iter().enumerate() {
        let edges = [
            (base[i], true),
            (posts[next(i)], true),
            (tops[i], false),
            (posts[i], false),
        ];
        faces.push(face(&edges, plane(x, y, 0.0, HALF)));
    }
    let shell = topo.add_shell(Shell::new(faces).unwrap());
    topo.add_solid(Solid::new(shell, vec![]))
}

#[test]
fn a_block_over_a_saddle_centred_on_its_side() {
    // In units of HALF, the saddle is over z = 10 where |y| < k x.
    let k = (RISE / FALL).sqrt();
    let over = RISE / 4.0 / k.powi(3) - FALL / 12.0 / k + RISE / 3.0 * (8.0 - k.powi(-3))
        - FALL / 3.0 * (2.0 - 1.0 / k);
    let common = 2.0 * HALF * HALF * over;
    let whole = 4.0 * HALF * HALF * (10.0 + RISE * 4.0 / 3.0 - FALL / 3.0);
    let block = 60.0 * 60.0 * 20.0;
    let turned = Mat4::translation(13.0, -6.0, 4.0)
        * Mat4::rotation_x(0.7)
        * Mat4::rotation_y(-0.35)
        * Mat4::rotation_z(1.9);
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
            (BooleanOp::Intersect, common),
            (BooleanOp::Cut, whole - common),
            (BooleanOp::Fuse, whole + block - common),
        ] {
            let mut topo = Topology::new();
            let part = part(&mut topo);
            let tool = make_box(&mut topo, 60.0, 60.0, 20.0).unwrap();
            transform_solid(&mut topo, tool, &Mat4::translation(-30.0, -30.0, 10.0)).unwrap();
            for solid in [part, tool] {
                transform_solid(&mut topo, solid, &place).unwrap();
            }
            let result = boolean_with_options(&mut topo, op, part, tool, exact)
                .unwrap_or_else(|e| panic!("{pose} {op:?}: {e}"));
            let report = validate_solid(&topo, result).unwrap();
            assert!(report.is_valid(), "{pose} {op:?}: {:?}", report.issues);
            let mesh = tessellate_solid(&topo, result, 0.01).unwrap();
            assert!(is_watertight(&mesh), "{pose} {op:?}: open");
            let volume = solid_volume(&topo, result, 0.001).unwrap();
            assert!(
                (volume - want).abs() < 1e-3,
                "{pose} {op:?}: {volume} for {want}"
            );
        }
    }
}
