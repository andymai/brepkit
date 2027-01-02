//! A cut whose tool comes out through a wall just past its own end.
//!
//! The part is a slab `2` thick, from `x = -2` to the plane `x = 0`, its top
//! a gently bowed B-spline wall. The tool is an arch, its outline two
//! parabolas meeting at an apex on `x = 0` over a flat foot, swept level
//! down into the part from a cap at `z = CAP`. The apex stands a little
//! under the wall on the cap, and the wall falls away below it, so the
//! arch's ridge comes out through the wall a short way down.
//!
//! The ridge lies in the plane `x = 0` and splits the part's face there. The
//! piece of it between the cap and the wall is shorter than the space
//! between two samples of the ridge, and nearer the face's curved outline
//! than the sag of the outline's own sample chords. It was left out, the
//! face kept the area the tool takes, and the cut fell back to a mesh.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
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
const HALF_WIDTH: f64 = 0.3;
const RISE: f64 = 0.5;
const SWEEP: f64 = 1.5;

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
    prism(
        topo,
        &[
            at(0.0, 0.0),
            at(0.0, LENGTH),
            at(wall(LENGTH), LENGTH),
            at(wall(0.0), 0.0),
        ],
        &[(2, top)],
        Vec3::new(-2.0, 0.0, 0.0),
    )
}

/// The arch with its apex `under` the wall on the cap.
fn arch(topo: &mut Topology, under: f64) -> SolidId {
    let top = wall(CAP) - under;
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
        Vec3::new(0.0, 0.0, -SWEEP),
    )
}

/// What the cut takes off.
fn taken(under: f64) -> f64 {
    let bend = RISE / (HALF_WIDTH * HALF_WIDTH);
    let steps = 200_000;
    let dz = SWEEP / f64::from(steps);
    let tip: f64 = (0..steps)
        .map(|k| {
            let down = (f64::from(k) + 0.5) * dz;
            let over = (wall(CAP) - under - wall(CAP - down)).max(0.0);
            2.0 / 3.0 * over * (over / bend).sqrt() * dz
        })
        .sum();
    2.0 / 3.0 * HALF_WIDTH * RISE * SWEEP - tip
}

fn volume(topo: &Topology, solid: SolidId) -> f64 {
    solid_volume(topo, solid, 0.01).unwrap()
}

fn check(name: &str, under: f64, place: impl Fn(&mut Topology, SolidId) -> SolidId) {
    let mut topo = Topology::new();
    let (body, tool) = (part(&mut topo), arch(&mut topo, under));
    let (body, tool) = (place(&mut topo, body), place(&mut topo, tool));
    let whole = volume(&topo, body);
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
    let off = whole - volume(&topo, cut);
    assert!(
        (off - taken(under)).abs() < 2e-4 * taken(under),
        "{name}: {off} taken off for {}",
        taken(under)
    );
}

/// How far under the wall the apex stands on the cap: the ridge comes out
/// `0.006` to `0.06` below the cap.
const UNDER: [f64; 4] = [2e-4, 5e-4, 1e-3, 2e-3];

fn check_all(name: &str, place: impl Fn(&mut Topology, SolidId) -> SolidId) {
    for under in UNDER {
        check(&format!("{name}, {under} under"), under, &place);
    }
}

#[test]
fn as_built() {
    check_all("as built", |_, s| s);
}

#[test]
fn turned() {
    check_all("turned", |topo, s| {
        let place =
            Mat4::translation(3.0, -2.0, 5.0) * Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1);
        transform_solid(topo, s, &place).unwrap();
        s
    });
}

#[test]
fn mirrored() {
    check_all("mirrored", |topo, s| {
        mirror(
            topo,
            s,
            Point3::new(0.5, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
        )
        .unwrap()
    });
}
