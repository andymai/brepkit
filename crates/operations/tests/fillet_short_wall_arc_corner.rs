//! A round on the whole rim of a D-shaped slab's top (a disc with a flat cut
//! along its side), its radius more than the slab's thickness: the ball
//! touches the top and rolls over the bottom's rim, and the side walls go.
//! The rim's arc meets the flat at corners, where the outline set in loses
//! area at no fixed rate, so the volume the round takes off is checked here
//! against the D set in, read in closed form: the disc of radius `R - t`
//! cut by the flat moved in by `t`.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::f64::consts::PI;

use brepkit_math::mat::Mat4;
use brepkit_math::vec::Vec3;
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cylinder};
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeId;
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::FaceSurface;
use brepkit_topology::solid::SolidId;

/// A disc of radius `rad`, `h` thick, cut along `y = flat`.
fn d_slab(topo: &mut Topology, rad: f64, flat: f64, h: f64) -> SolidId {
    let disc = make_cylinder(topo, rad, h).unwrap();
    let cut = make_box(topo, 2.0 * rad + 2.0, rad, h + 2.0).unwrap();
    transform_solid(topo, cut, &Mat4::translation(-rad - 1.0, flat, -1.0)).unwrap();
    boolean(topo, BooleanOp::Cut, disc, cut).unwrap()
}

/// The edges of the outer wire of the plane face facing `up` farthest along
/// it.
fn rim_facing(topo: &Topology, solid: SolidId, up: Vec3) -> Vec<EdgeId> {
    let mut best: Option<(f64, brepkit_topology::face::FaceId)> = None;
    for f in solid_faces(topo, solid).unwrap() {
        let face = topo.face(f).unwrap();
        if let FaceSurface::Plane { normal, d } = face.surface() {
            let out = if face.is_reversed() {
                -*normal
            } else {
                *normal
            };
            let height = *d * normal.dot(up);
            if out.dot(up) > 0.999 && best.is_none_or(|(h, _)| height > h) {
                best = Some((height, f));
            }
        }
    }
    let face = topo.face(best.unwrap().1).unwrap();
    topo.wire(face.outer_wire())
        .unwrap()
        .edges()
        .iter()
        .map(brepkit_topology::wire::OrientedEdge::edge)
        .collect()
}

/// The D's area set in by `t`: the disc of radius `rad - t` less its cap
/// beyond the flat moved in by `t`.
fn d_area(rad: f64, flat: f64, t: f64) -> f64 {
    let (rho, off) = (rad - t, flat - t);
    let cap = if off >= rho {
        0.0
    } else {
        rho * rho * (off / rho).acos() - off * (rho * rho - off * off).sqrt()
    };
    PI * rho * rho - cap
}

/// The volume a ball of radius `r` rolling over the bottom's rim takes off
/// the D `h` thick: at a height `z` the ball reaches `f(z)` in from the
/// wall, and the D set in by `f` is kept. Integrated by Simpson's rule in
/// `u = r cos φ`, `u` the height measured down from the ball's centre.
fn d_removal(rad: f64, flat: f64, h: f64, r: f64) -> f64 {
    let reach = (r * r - (r - h).powi(2)).sqrt();
    let top = ((r - h) / r).acos();
    let whole = d_area(rad, flat, 0.0);
    let n = 20_000;
    let step = top / f64::from(n);
    let mut sum = 0.0;
    for i in 0..=n {
        let phi = f64::from(i) * step;
        let rise = r * phi.sin();
        let value = (whole - d_area(rad, flat, (reach - rise).max(0.0))) * rise;
        let weight = if i == 0 || i == n {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        sum += weight * value;
    }
    sum * step / 3.0
}

fn round(rad: f64, flat: f64, h: f64, r: f64, pose: &Mat4, what: &str) {
    let mut topo = Topology::new();
    let slab = d_slab(&mut topo, rad, flat, h);
    transform_solid(&mut topo, slab, pose).unwrap();
    let up = pose.mul_point(brepkit_math::vec::Point3::new(0.0, 0.0, 1.0))
        - pose.mul_point(brepkit_math::vec::Point3::new(0.0, 0.0, 0.0));
    let before = solid_volume(&topo, slab, 1e-3).unwrap();
    let rim = rim_facing(&topo, slab, up);
    let result = fillet_v2(&mut topo, slab, &rim, r).unwrap();
    assert!(result.failed.is_empty(), "{what}: {:?}", result.failed);
    let report = validate_solid(&topo, result.solid).unwrap();
    assert!(report.is_valid(), "{what}: {:?}", report.issues);
    // The floor, the top, the arc's torus and the flat's cylinder.
    assert_eq!(solid_faces(&topo, result.solid).unwrap().len(), 4, "{what}");
    let mesh = tessellate_solid(&topo, result.solid, 0.05).unwrap();
    assert!(is_watertight(&mesh), "{what}: open mesh");
    let after = solid_volume(&topo, result.solid, 1e-3).unwrap();
    let removed = d_removal(rad, flat, h, r);
    assert!(
        ((before - after) - removed).abs() < 1e-6 * removed,
        "{what}: took off {}, the round takes {removed}",
        before - after
    );
}

#[test]
fn a_d_slab_rounded_past_its_thickness() {
    let turned = Mat4::translation(1.0, -2.0, 0.5) * Mat4::rotation_x(0.6) * Mat4::rotation_z(0.4);
    for (pose, name) in [(Mat4::identity(), "upright"), (turned, "turned")] {
        // A flat well in from the rim: corners turning about 48 degrees.
        round(30.0, 20.0, 8.0, 10.0, &pose, &format!("{name}, flat 20"));
        // A flat just in from the rim: corners turning about 5 degrees.
        round(61.0, 60.5, 25.0, 27.5, &pose, &format!("{name}, flat 60.5"));
    }
}
