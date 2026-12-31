//! The top rim of a block with drafted walls, rounded, where the walls'
//! planes carry twelve digits, as a file writes them. Each normal is then a
//! few 1e-13 off unit length. A round's section by the next wall is an
//! ellipse, and its axes took that error. The finder of crossings on a
//! shared plane reads an ellipse on unit axes only, so a line 100 away from
//! it could not be settled, and the fillet was refused.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::measure::solid_volume;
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

const TOP: [f64; 2] = [62.75, 148.75];
const HEIGHT: f64 = 14.0;
/// The walls' outward normal: across, and up.
const ACROSS: f64 = 0.982_872_186_934;
const UP: f64 = 0.184_288_535_05;

/// The block, its top rim's edges with it.
fn block(topo: &mut Topology) -> (SolidId, Vec<EdgeId>) {
    let spread = HEIGHT * UP / ACROSS;
    let corner = |k: usize, high: bool| {
        let out = if high { 0.0 } else { spread };
        let (x, y) = (TOP[0] / 2.0 + out, TOP[1] / 2.0 + out);
        let (sx, sy) = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)][k];
        Point3::new(sx * x, sy * y, if high { 0.0 } else { -HEIGHT })
    };
    let mut ring = |high: bool| -> Vec<_> {
        (0..4)
            .map(|k| topo.add_vertex(Vertex::new(corner(k, high), 1e-7)))
            .collect()
    };
    let (low, top) = (ring(false), ring(true));
    let mut line = |a, b| topo.add_edge(Edge::new(a, b, EdgeCurve::Line));
    let foot: Vec<_> = (0..4).map(|k| line(low[k], low[(k + 1) % 4])).collect();
    let rim: Vec<_> = (0..4).map(|k| line(top[k], top[(k + 1) % 4])).collect();
    let post: Vec<_> = (0..4).map(|k| line(low[k], top[k])).collect();
    let mut faces = Vec::new();
    let mut face = |edges: Vec<OrientedEdge>, normal: Vec3, on: Point3| {
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        let d = normal.dot(on - Point3::new(0.0, 0.0, 0.0));
        faces.push(topo.add_face(Face::new(wire, vec![], FaceSurface::Plane { normal, d })));
    };
    let up = Vec3::new(0.0, 0.0, 1.0);
    face(
        rim.iter().map(|&e| OrientedEdge::new(e, true)).collect(),
        up,
        corner(0, true),
    );
    face(
        foot.iter()
            .rev()
            .map(|&e| OrientedEdge::new(e, false))
            .collect(),
        -up,
        corner(0, false),
    );
    for (k, (x, y)) in [(0.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)]
        .into_iter()
        .enumerate()
    {
        face(
            vec![
                OrientedEdge::new(foot[k], true),
                OrientedEdge::new(post[(k + 1) % 4], true),
                OrientedEdge::new(rim[k], false),
                OrientedEdge::new(post[k], false),
            ],
            Vec3::new(ACROSS * x, ACROSS * y, UP),
            corner(k, true),
        );
    }
    let shell = topo.add_shell(Shell::new(faces).unwrap());
    (topo.add_solid(Solid::new(shell, vec![])), rim)
}

/// Writes each plane of `solid` as a file does, its normal to twelve digits.
fn to_twelve_digits(topo: &mut Topology, solid: SolidId) {
    let digits = |x: f64| (x * 1e12).round() / 1e12;
    for id in solid_faces(topo, solid).unwrap() {
        let face = topo.face(id).unwrap();
        let FaceSurface::Plane { normal: n, .. } = *face.surface() else {
            continue;
        };
        let edge = topo.wire(face.outer_wire()).unwrap().edges()[0].edge();
        let on = topo.vertex(topo.edge(edge).unwrap().start()).unwrap();
        let normal = Vec3::new(digits(n.x()), digits(n.y()), digits(n.z()));
        let d = normal.dot(on.point() - Point3::new(0.0, 0.0, 0.0));
        let written = FaceSurface::Plane { normal, d };
        topo.face_mut(id).unwrap().set_surface(written);
    }
}

/// What rounding the rim at `r` takes off. The four rounds are alike, so
/// each level's section is the block's own rectangle with every side moved
/// in by one distance: the wall less the round's circle.
fn taken_off(r: f64) -> f64 {
    const STEPS: u32 = 200_000;
    let slope = UP / ACROSS;
    // The ball lies `r` under the top and `r` inside the wall.
    let depth = r * (1.0 - UP);
    let centre_in = r / ACROSS - r * slope;
    let dz = depth / f64::from(STEPS);
    (0..STEPS)
        .map(|k| {
            let z = (f64::from(k) + 0.5) * dz;
            let up = r - z;
            let inset = slope * z + centre_in - (r * r - up * up).sqrt();
            let [a, b] = TOP.map(|side| 2.0f64.mul_add(slope * z, side));
            (a * b - (a - 2.0 * inset) * (b - 2.0 * inset)) * dz
        })
        .sum()
}

#[test]
fn a_drafted_blocks_top_rim_is_rounded() {
    let poses = [
        ("upright", Mat4::identity()),
        (
            "on its side",
            Mat4::rotation_x(-std::f64::consts::FRAC_PI_2),
        ),
        (
            "turned",
            Mat4::rotation_z(0.7) * Mat4::rotation_x(0.4) * Mat4::translation(3.0, -2.0, 5.0),
        ),
        ("mirrored", Mat4::scale(-1.0, 1.0, 1.0)),
    ];
    for (name, pose) in poses {
        for r in [1.0, 2.5] {
            let mut topo = Topology::new();
            let (solid, rim) = block(&mut topo);
            transform_solid(&mut topo, solid, &pose).unwrap();
            to_twelve_digits(&mut topo, solid);
            let before = solid_volume(&topo, solid, 1e-3).unwrap();
            let rounded = fillet_v2(&mut topo, solid, &rim, r).unwrap();
            assert!(
                rounded.failed.is_empty(),
                "{name} r {r}: {:?}",
                rounded.failed
            );
            let report = validate_solid(&topo, rounded.solid).unwrap();
            assert!(report.is_valid(), "{name} r {r}: {:?}", report.issues);
            let faces = solid_faces(&topo, rounded.solid).unwrap();
            assert_eq!(faces.len(), 10, "{name} r {r}: six planes and four rounds");
            let off = before - solid_volume(&topo, rounded.solid, 1e-3).unwrap();
            let want = taken_off(r);
            assert!(
                (off - want).abs() < 1e-5 * want,
                "{name} r {r}: {off} taken off, not {want}"
            );
            assert!(is_watertight(
                &tessellate_solid(&topo, rounded.solid, 0.05).unwrap()
            ));
        }
    }
}
