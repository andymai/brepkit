//! A slab whose flat top runs on into a B-spline wall, and a round's cutter
//! on the edge between two sides that meet at an obtuse angle. The cutter
//! lies flush with both sides and the top, and reaches just past the flat on
//! to the wall.
//!
//! The step that divides two faces of one plane read the wall's edge by its
//! samples' chords, so it crossed the cutter's upright a chord's sag off the
//! vertex there, and the slab kept a flap of no thickness between the two.
//! The cutter's cylinder touches the side along that upright, and the section
//! it cuts on the wall is short: the march stopped before its corners, or
//! found nothing, and the shell stayed open.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::PI;

use brepkit_math::curves::Circle3D;
use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

/// How far the slab's flat top runs, its height, and its length.
const FLAT: f64 = 3.9;
const HEIGHT: f64 = 8.0;
const LENGTH: f64 = 30.0;

/// The wall's poles in the profile's (x, z), from the floor up to the flat,
/// which it leaves at a slope of 0.01.
const WALL: [(f64, f64); 4] = [(28.4, 0.0), (20.0, 5.0), (11.0, 7.929), (FLAT, HEIGHT)];

/// The wall's point at `t`.
fn wall(t: f64) -> (f64, f64) {
    let s = 1.0 - t;
    let b = [s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t];
    let sum = |f: fn(&(f64, f64)) -> f64| b.iter().zip(&WALL).map(|(b, p)| b * f(p)).sum();
    (sum(|p| p.0), sum(|p| p.1))
}

fn extruded(
    topo: &mut Topology,
    corners: &[Point3],
    curves: Vec<EdgeCurve>,
    along: Vec3,
) -> SolidId {
    let vertices: Vec<_> = corners
        .iter()
        .map(|&p| topo.add_vertex(Vertex::new(p, 1e-7)))
        .collect();
    let edges = curves
        .into_iter()
        .enumerate()
        .map(|(k, curve)| {
            let ends = (vertices[k], vertices[(k + 1) % vertices.len()]);
            OrientedEdge::new(topo.add_edge(Edge::new(ends.0, ends.1, curve)), true)
        })
        .collect();
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let normal = (corners[1] - corners[0])
        .cross(corners[2] - corners[0])
        .normalize()
        .unwrap();
    let face = topo.add_face(Face::new(
        wire,
        vec![],
        FaceSurface::Plane { normal, d: 0.0 },
    ));
    extrude(topo, face, along.normalize().unwrap(), along.length()).unwrap()
}

/// The slab: its profile in the plane y = 0, extruded so that its end faces
/// make the angle `inner` with the side at x = 0.
fn slab(topo: &mut Topology, inner: f64) -> SolidId {
    let at = |x: f64, z: f64| Point3::new(x, 0.0, z);
    let curve = NurbsCurve::new(
        3,
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        WALL.map(|(x, z)| at(x, z)).to_vec(),
        vec![1.0; 4],
    )
    .unwrap();
    extruded(
        topo,
        &[
            at(0.0, 0.0),
            at(28.4, 0.0),
            at(FLAT, HEIGHT),
            at(0.0, HEIGHT),
        ],
        vec![
            EdgeCurve::Line,
            EdgeCurve::NurbsCurve(curve),
            EdgeCurve::Line,
            EdgeCurve::Line,
        ],
        Vec3::new(inner.cos(), inner.sin(), 0.0) * LENGTH,
    )
}

/// What a round touching both sides `reach` from the edge at the origin takes
/// off: the corner between the sides and the round's circle, of radius
/// `reach` tan(`inner` / 2).
fn cutter(topo: &mut Topology, inner: f64, reach: f64) -> SolidId {
    let radius = reach * (inner / 2.0).tan();
    let centre = Point3::new(reach, radius, 0.0);
    let circle = Circle3D::new(centre, Vec3::new(0.0, 0.0, -1.0), radius).unwrap();
    extruded(
        topo,
        &[
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(reach, 0.0, 0.0),
            Point3::new(reach * inner.cos(), reach * inner.sin(), 0.0),
        ],
        vec![EdgeCurve::Line, EdgeCurve::Circle(circle), EdgeCurve::Line],
        Vec3::new(0.0, 0.0, HEIGHT),
    )
}

/// The slab's volume less the cutter's, but for the cutter's part above the
/// wall: that part's height at x times its depth there, along the slab's
/// length, from the side to the circle.
fn volume_left(inner: f64, reach: f64) -> f64 {
    const STEPS: u32 = 4000;
    let radius = reach * (inner / 2.0).tan();
    let mid = |k: u32| (f64::from(k) + 0.5) / f64::from(STEPS);
    // The area under the wall, by Green's theorem over its cubic's midpoints.
    let under_wall: f64 = (0..STEPS)
        .map(|k| {
            let (t0, t1) = (
                f64::from(k) / f64::from(STEPS),
                f64::from(k + 1) / f64::from(STEPS),
            );
            wall(mid(k)).1 * (wall(t0).0 - wall(t1).0)
        })
        .sum();
    let slab = (FLAT * HEIGHT + under_wall) * LENGTH * inner.sin();
    let cutter = (reach * radius - radius * radius * (PI - inner) / 2.0) * HEIGHT;
    let above: f64 = (0..STEPS)
        .map(|k| {
            let x = FLAT + (reach - FLAT) * mid(k);
            let (mut lo, mut hi) = (0.0, 1.0);
            for _ in 0..60 {
                let t = f64::midpoint(lo, hi);
                if wall(t).0 > x { lo = t } else { hi = t }
            }
            let along = (x - reach) * inner.cos() - radius * inner.sin();
            let off = (x - reach).powi(2);
            let depth = -along - (along * along - off).sqrt();
            (HEIGHT - wall(lo).1) * depth
        })
        .sum::<f64>()
        * (reach - FLAT)
        / f64::from(STEPS)
        * inner.sin();
    slab - cutter + above
}

#[test]
fn a_rounds_cutter_reaching_past_the_flat_on_to_the_wall_cuts_exactly() {
    let poses = [
        ("upright", Mat4::identity()),
        (
            "turned",
            Mat4::rotation_z(0.7) * Mat4::rotation_x(0.4) * Mat4::translation(3.0, -2.0, 5.0),
        ),
        ("mirrored", Mat4::scale(-1.0, 1.0, 1.0)),
    ];
    for degrees in [130.0_f64, 150.0, 155.0] {
        let inner = degrees.to_radians();
        for reach in [3.95, 4.1, 4.3, 4.4] {
            let want = volume_left(inner, reach);
            for (name, pose) in &poses {
                let label = format!("{name}, {degrees} degrees, reach {reach}");
                let mut topo = Topology::new();
                let part = slab(&mut topo, inner);
                let tool = cutter(&mut topo, inner, reach);
                for solid in [part, tool] {
                    transform_solid(&mut topo, solid, pose).unwrap();
                }
                let options = BooleanOptions {
                    mesh_fallback: false,
                    ..BooleanOptions::default()
                };
                let cut = boolean_with_options(&mut topo, BooleanOp::Cut, part, tool, options)
                    .unwrap_or_else(|e| panic!("{label}: {e}"));
                let report = validate_solid(&topo, cut).unwrap();
                assert!(report.is_valid(), "{label}: {:?}", report.issues);
                let volume = solid_volume(&topo, cut, 1e-3).unwrap();
                assert!(
                    (volume - want).abs() < 1e-6 * want,
                    "{label}: volume {volume}, not {want}"
                );
                // The slab's six and the round.
                assert_eq!(solid_faces(&topo, cut).unwrap().len(), 7, "{label}");
                let mesh = tessellate_solid(&topo, cut, 0.01).unwrap();
                assert!(is_watertight(&mesh), "{label}: open mesh");
            }
        }
    }
}
