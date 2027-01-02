//! A cut whose tool ends at a corner standing on a loose edge of the part.
//!
//! The part is a slab `2` thick, from `x = -2` to the plane `x = 0`, its top
//! a gently bowed B-spline wall. The edge between the wall and that plane
//! carries the tolerance some STEP writers record, `1e-3`. The tool is an
//! arch, its outline two parabolas meeting at an apex on `x = 0` over a flat
//! foot, swept down into the part from a cap at `z = CAP`. The apex on the
//! cap stands `5e-4` over the wall, within the edge's tolerance, so the
//! edge's crossing of the cap is the arch's corner.
//!
//! The wall's sections with the cap and with the arch end at that corner,
//! off their own curves by up to that distance, and they run a few
//! hundredths long beside it. They were dropped, or ended short of the
//! corner, and the cut fell back to a mesh.
//!
//! What the cut takes off is the half arch's area over its sweep, less the
//! tip over the wall.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::extrude::extrude;
use brepkit_operations::mirror::mirror;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::make_planar_face_from_wire;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const LENGTH: f64 = 12.0;
const CAP: f64 = 8.0;
const LOOSE: f64 = 1e-3;
const OVER: f64 = 5e-4;
const HALF_WIDTH: f64 = 0.3;
const RISE: f64 = 0.5;
const SWEEP: f64 = 6.0;
const FALL: f64 = 0.3;

/// The wall's height at `z`: `1.6` at both ends, bowed down to `1.3`.
fn wall(z: f64) -> f64 {
    let s = z / LENGTH;
    1.6 - 1.2 * s * (1.0 - s)
}

/// A quadratic from `a` to `b` whose tangents there meet at `m`.
fn parabola(a: Point3, m: Point3, b: Point3) -> EdgeCurve {
    EdgeCurve::NurbsCurve(
        NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![a, m, b],
            vec![1.0; 3],
        )
        .unwrap(),
    )
}

/// The prism over the loop through `points`, each edge a line or the curve
/// at its index.
fn prism(
    topo: &mut Topology,
    points: &[Point3],
    curves: &[(usize, EdgeCurve)],
    along: Vec3,
) -> SolidId {
    let ids: Vec<_> = points
        .iter()
        .map(|&p| topo.add_vertex(Vertex::new(p, 1e-7)))
        .collect();
    let edges = (0..ids.len())
        .map(|i| {
            let curve = curves
                .iter()
                .find(|c| c.0 == i)
                .map_or(EdgeCurve::Line, |c| c.1.clone());
            let edge = Edge::new(ids[i], ids[(i + 1) % ids.len()], curve);
            OrientedEdge::new(topo.add_edge(edge), true)
        })
        .collect();
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let face = make_planar_face_from_wire(topo, wire).unwrap();
    extrude(topo, face, along, 1.0).unwrap()
}

fn part(topo: &mut Topology) -> SolidId {
    let at = |y: f64, z: f64| Point3::new(0.0, y, z);
    // The wall is a parabola: its tangents at the ends meet at mid length.
    let top = parabola(
        at(wall(LENGTH), LENGTH),
        at(1.0, LENGTH / 2.0),
        at(wall(0.0), 0.0),
    );
    let solid = prism(
        topo,
        &[
            at(0.0, 0.0),
            at(0.0, LENGTH),
            at(wall(LENGTH), LENGTH),
            at(wall(0.0), 0.0),
        ],
        &[(2, top)],
        Vec3::new(-2.0, 0.0, 0.0),
    );
    for edge in brepkit_topology::explorer::solid_edges(topo, solid).unwrap() {
        let e = topo.edge(edge).unwrap();
        let on_face = [e.start(), e.end()]
            .iter()
            .all(|&v| topo.vertex(v).unwrap().point().x().abs() < 1e-9);
        if on_face && matches!(e.curve(), EdgeCurve::NurbsCurve(_)) {
            topo.edge_mut(edge).unwrap().set_tolerance(Some(LOOSE));
        }
    }
    solid
}

fn arch(topo: &mut Topology) -> SolidId {
    let top = wall(CAP) + OVER;
    let at = |x: f64, y: f64| Point3::new(x, y, CAP);
    let (left, right, apex) = (
        at(-HALF_WIDTH, top - RISE),
        at(HALF_WIDTH, top - RISE),
        at(0.0, top),
    );
    let half = HALF_WIDTH / 2.0;
    prism(
        topo,
        &[left, right, apex],
        &[
            (1, parabola(right, at(half, top), apex)),
            (2, parabola(apex, at(-half, top), left)),
        ],
        Vec3::new(0.0, -FALL, -SWEEP),
    )
}

/// What the cut takes off.
fn taken() -> f64 {
    let bend = RISE / (HALF_WIDTH * HALF_WIDTH);
    let steps = 200_000;
    let dz = SWEEP / f64::from(steps);
    let tip: f64 = (0..steps)
        .map(|k| {
            let down = (f64::from(k) + 0.5) * dz;
            let apex = wall(CAP) + OVER - FALL * down / SWEEP;
            let over = (apex - wall(CAP - down)).max(0.0);
            2.0 / 3.0 * over * (over / bend).sqrt() * dz
        })
        .sum();
    2.0 / 3.0 * HALF_WIDTH * RISE * SWEEP - tip
}

/// The volume inside a fine mesh of `solid`. A mesh spreads the corner's
/// `5e-4` stand-off from the wall over its small triangles there only.
fn mesh_volume(topo: &Topology, solid: SolidId) -> f64 {
    let mesh = tessellate_solid(topo, solid, 1e-4).unwrap();
    let at = |i: u32| mesh.positions[i as usize] - Point3::new(0.0, 0.0, 0.0);
    mesh.indices
        .chunks_exact(3)
        .map(|t| at(t[0]).dot(at(t[1]).cross(at(t[2]))) / 6.0)
        .sum()
}

fn check(name: &str, place: impl Fn(&mut Topology, SolidId) -> SolidId) {
    let mut topo = Topology::new();
    let (body, tool) = (part(&mut topo), arch(&mut topo));
    let (body, tool) = (place(&mut topo, body), place(&mut topo, tool));
    let whole = mesh_volume(&topo, body);
    let opts = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    let cut = boolean_with_options(&mut topo, BooleanOp::Cut, body, tool, opts)
        .unwrap_or_else(|e| panic!("{name}: {e}"));
    let report = validate_solid(&topo, cut).unwrap();
    assert!(report.is_valid(), "{name}: {:?}", report.issues);
    let faces = brepkit_topology::explorer::solid_faces(&topo, cut)
        .unwrap()
        .len();
    // The part's six, and the arch's cap, side, foot and end.
    assert_eq!(faces, 10, "{name}: faces");
    let mesh = tessellate_solid(&topo, cut, 0.01).unwrap();
    assert!(is_watertight(&mesh), "{name}: open");
    let off = whole - mesh_volume(&topo, cut);
    assert!(
        (off - taken()).abs() < 1e-3 * taken(),
        "{name}: {off} taken off for {}",
        taken()
    );
}

#[test]
fn as_built() {
    check("as built", |_, s| s);
}

#[test]
fn turned() {
    check("turned", |topo, s| {
        let place =
            Mat4::translation(3.0, -2.0, 5.0) * Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1);
        transform_solid(topo, s, &place).unwrap();
        s
    });
}

#[test]
fn mirrored() {
    check("mirrored", |topo, s| {
        mirror(
            topo,
            s,
            Point3::new(0.5, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
        )
        .unwrap()
    });
}
