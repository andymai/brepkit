//! A hole through a block whose outline is one closed B-spline, its cutter as
//! thick as the block, and the same cutter fused back into it.
#![allow(clippy::unwrap_used, clippy::expect_used)]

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
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const HEIGHT: f64 = 20.0;

/// The plate's outline, closed at the back and `y = -25` along the
/// front for 12 either side of `x = 0`.
fn outline(z: f64) -> NurbsCurve {
    let half = [
        (0.0, 25.0),
        (-20.0, 25.0),
        (-45.0, 22.0),
        (-50.0, 0.0),
        (-40.0, -20.0),
        (-24.0, -25.0),
        (-12.0, -25.0),
        (0.0, -25.0),
    ];
    let other = half[..7].iter().rev().map(|&(x, y)| (-x, y));
    let poles: Vec<Point3> = half
        .iter()
        .copied()
        .chain(other)
        .map(|(x, y)| Point3::new(x, y, z))
        .collect();
    let spans = poles.len() - 3;
    let mut knots = vec![0.0; 3];
    knots.extend((0..=spans).map(|k| k as f64));
    knots.extend([spans as f64; 3]);
    let weights = vec![1.0; poles.len()];
    NurbsCurve::new(3, knots, poles, weights).unwrap()
}

fn plate(topo: &mut Topology) -> SolidId {
    let (low, high) = (outline(0.0), outline(HEIGHT));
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
    let start = low.control_points()[0];
    let a = topo.add_vertex(Vertex::new(start, 1e-7));
    let b = topo.add_vertex(Vertex::new(start + Vec3::new(0.0, 0.0, HEIGHT), 1e-7));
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
    let faces = vec![
        face(
            &[(bottom, true), (seam, true), (top, false), (seam, false)],
            FaceSurface::Nurbs(sheet),
        ),
        face(
            &[(bottom, false)],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, -1.0),
                d: 0.0,
            },
        ),
        face(
            &[(top, true)],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: HEIGHT,
            },
        ),
    ];
    let shell = topo.add_shell(Shell::new(faces).unwrap());
    topo.add_solid(Solid::new(shell, vec![]))
}

/// The plate cut out of `around` with both its caps flush, and then fused back
/// into its own hole, which leaves `around` as it was with `faces` faces.
fn out_and_back(around: impl Fn(&mut Topology) -> SolidId, faces: usize) {
    let turned = Mat4::rotation_z(0.7) * Mat4::rotation_x(0.4);
    for (name, pose) in [
        ("as built", Mat4::identity()),
        ("turned", turned),
        ("mirrored", turned * Mat4::scale(-1.0, 1.0, 1.0)),
    ] {
        let mut topo = Topology::new();
        let inner = plate(&mut topo);
        let outer = around(&mut topo);
        for solid in [inner, outer] {
            transform_solid(&mut topo, solid, &pose).unwrap();
        }
        let exact = BooleanOptions {
            mesh_fallback: false,
            ..BooleanOptions::default()
        };
        let whole = solid_volume(&topo, outer, 0.01).unwrap();
        let hole = solid_volume(&topo, inner, 0.01).unwrap();
        let sound = |topo: &Topology, solid: SolidId, faces: usize, want: f64| {
            let report = validate_solid(topo, solid).unwrap();
            assert!(report.is_valid(), "{name}: {:?}", report.issues);
            let mesh = tessellate_solid(topo, solid, 0.1).unwrap();
            assert!(is_watertight(&mesh), "{name}: open");
            let volume = solid_volume(topo, solid, 0.01).unwrap();
            assert!((volume - want).abs() < 1e-3, "{name}: {volume} for {want}");
            assert_eq!(solid_faces(topo, solid).unwrap().len(), faces, "{name}");
        };
        let ring = boolean_with_options(&mut topo, BooleanOp::Cut, outer, inner, exact).unwrap();
        sound(&topo, ring, faces + 1, whole - hole);
        let back = boolean_with_options(&mut topo, BooleanOp::Fuse, ring, inner, exact).unwrap();
        sound(&topo, back, faces, whole);
    }
}

/// The cutter's outline is one closed B-spline wholly inside the block's top
/// and bottom, and lies in their planes.
#[test]
fn a_flush_hole_through_a_block() {
    out_and_back(
        |topo| {
            let block = make_box(topo, 140.0, 80.0, HEIGHT).unwrap();
            let middle = Mat4::translation(-70.0, -40.0, 0.0);
            transform_solid(topo, block, &middle).unwrap();
            block
        },
        6,
    );
}
