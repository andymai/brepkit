//! A partial turn of the sliver between a square corner and a quarter round
//! (what rounding an arc of a rim takes off) cut by a block whose face leans
//! across the sector's end. The sector's ends are reversed plane faces, which
//! read inward by their wires alone, and the cut leaves its wall a B-spline
//! arc bulging past a few samples of it.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use brepkit_math::curves::Circle3D;
use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::revolve::revolve;
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::{make_planar_face_from_wire, make_polygon_wire};
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const BIG: f64 = 29.0;
const R: f64 = 1.0;
const SPAN: f64 = 0.709_602_853_535;

/// The sector, turning about `sense` times z by `SPAN + past`, and the block
/// standing on the plane through the rim's point at `SPAN`, leaning `lean`
/// off the sector's own section there.
fn sector_and_block(topo: &mut Topology, sense: f64, past: f64, lean: f64) -> [SolidId; 2] {
    let (o, down) = (Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -1.0));
    let u = Vec3::new(1.0, 0.0, 0.0);
    let corners = [o + u * (BIG - R), o + u * BIG, o + u * BIG + down * R];
    let vs = corners.map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
    let arc = Circle3D::new_with_ref(corners[0] + down * R, down.cross(u), R, u).unwrap();
    let edges = [
        Edge::new(vs[0], vs[1], EdgeCurve::Line),
        Edge::new(vs[1], vs[2], EdgeCurve::Line),
        Edge::new(vs[2], vs[0], EdgeCurve::Circle(arc)),
    ]
    .map(|e| OrientedEdge::new(topo.add_edge(e), true));
    let wire = topo.add_wire(Wire::new(edges.to_vec(), true).unwrap());
    let face = make_planar_face_from_wire(topo, wire).unwrap();
    let axis = Vec3::new(0.0, 0.0, sense);
    let sector = revolve(topo, face, o, axis, SPAN + past).unwrap();

    let p = Point3::new(BIG * SPAN.cos(), sense * BIG * SPAN.sin(), 0.0);
    let a = SPAN + lean;
    let n = Vec3::new(-a.sin(), sense * a.cos(), 0.0);
    let across = down.cross(n) * 6.0;
    let up = down * -6.0;
    let base = [
        p + across - up,
        p - across - up,
        p - across + up,
        p + across + up,
    ];
    let wire = make_polygon_wire(topo, &base, 1e-7).unwrap();
    let face = make_planar_face_from_wire(topo, wire).unwrap();
    [sector, extrude(topo, face, n, 6.0).unwrap()]
}

/// The volume left: each ring of radius `rho` turns until the leaning plane
/// crosses it, or to the sector's own end. `rho = BIG - R + R sin(t)` takes
/// the root at the wall out of the integrand.
fn volume_left(past: f64, lean: f64) -> f64 {
    const N: u32 = 2000;
    let at = |t: f64| {
        let rho = BIG - R + R * t.sin();
        let turn = (SPAN + lean - (BIG * lean.sin() / rho).asin()).min(SPAN + past);
        rho * turn * R * (1.0 - t.cos()) * R * t.cos()
    };
    let h = std::f64::consts::FRAC_PI_2 / f64::from(N);
    (0..N).map(|i| at((f64::from(i) + 0.5) * h) * h).sum()
}

fn check(past: f64, lean: f64) {
    let want = volume_left(past, lean);
    for sense in [1.0, -1.0] {
        for mirrored in [false, true] {
            for turn in 0..13 {
                let mut topo = Topology::new();
                let solids = sector_and_block(&mut topo, sense, past, lean);
                let mut pose =
                    Mat4::translation(110.7, 19.0, 14.5) * Mat4::rotation_z(0.5 * f64::from(turn));
                if mirrored {
                    pose = pose * Mat4::scale(1.0, 1.0, -1.0);
                }
                for solid in solids {
                    transform_solid(&mut topo, solid, &pose).unwrap();
                }
                let case = format!("sense {sense} mirrored {mirrored} turn {turn}");
                let options = BooleanOptions {
                    mesh_fallback: false,
                    ..BooleanOptions::default()
                };
                let cut =
                    boolean_with_options(&mut topo, BooleanOp::Cut, solids[0], solids[1], options)
                        .unwrap_or_else(|e| panic!("{case}: {e}"));
                assert!(validate_solid(&topo, cut).unwrap().is_valid(), "{case}");
                let got = solid_volume(&topo, cut, 1e-3).unwrap();
                assert!((got - want).abs() < 1e-4 * want, "{case}: {got} not {want}");
            }
        }
    }
}

#[test]
fn a_sector_s_end_is_trimmed_by_a_plane_leaning_out() {
    check(0.06, 0.861);
}

#[test]
fn a_sector_s_end_is_trimmed_by_a_plane_leaning_in() {
    check(0.06, -0.861);
}

#[test]
fn a_sector_running_just_past_the_plane_is_trimmed() {
    check(0.002_155_172_413_8, 0.861);
}
