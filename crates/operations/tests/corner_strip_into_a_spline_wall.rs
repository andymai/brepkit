//! A round's corner strip run into a B-spline wall, its material measured.
//!
//! The part is a prism: the profile `x = 0`, `y = -B`, `y = B` closed by a
//! lopsided bulge out to `x = X0 + 3` stored as a cubic B-spline, extruded
//! `H` up `z`. The tool is the strip a round of radius 1 takes off the
//! bottom edge `y = -B`, `z = 0`: the corner square less the quarter disc
//! about `(y, z) = (-B + 1, 1)`, extruded along `x` from just inside the
//! wall's foot at `x = X0` to past the bulge. Their intersection is the
//! part's material in the strip: the wall cuts the strip's cylinder face
//! along a curve running from the floor up round the cylinder to where it
//! touches the side `y = -B`.
//!
//! Two faults lost it:
//!
//! - The cylinder's piece inside the wall, a corner of the face cut off by
//!   the curved section, was sampled at its loop's middle and then moved to
//!   the middle of its `v` range, across the section and off the piece: it
//!   read Outside and was dropped, leaving the result open.
//! - With the strip run on a radius past the bulge, the section on the
//!   cylinder is a whole loop, cut at the cylinder's seam on the floor. It
//!   is marched in two pieces whose ends stall just either side of the
//!   seam, and the chainer took the second piece's end for a re-trace of the
//!   first's start and dropped it, leaving a gap a whole step wide: the
//!   wall's section dangled and its face split into nothing.
//!
//! The material is `(X0 - x0)` times the strip's area plus the integral of
//! the bulge past `X0` over the strip's width, found from the spline.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use brepkit_math::curves::Circle3D;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::fitting::interpolate;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::make_planar_face_from_wire;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const B: f64 = 5.0;
const X0: f64 = 10.0;
const H: f64 = 6.0;

/// The bulge's profile curve, from `(X0, -B)` to `(X0, B)`.
fn bulge() -> NurbsCurve {
    let points: Vec<Point3> = (0..=20)
        .map(|k| {
            let s = f64::from(k) / 10.0 - 1.0;
            let x = X0 + 3.0 * (1.0 - s * s) * (1.0 + 0.4 * s);
            Point3::new(x, B * s, 0.0)
        })
        .collect();
    interpolate(&points, 3).unwrap()
}

/// The prism, its bulge counter-clockwise about `+z`.
fn spline_prism(topo: &mut Topology) -> SolidId {
    let corners = [(X0, -B), (X0, B), (0.0, B), (0.0, -B)];
    let ids: Vec<_> = corners
        .iter()
        .map(|&(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), 1e-7)))
        .collect();
    let spline = bulge();
    let edges: Vec<_> = (0..ids.len())
        .map(|i| {
            let curve = if i == 0 {
                EdgeCurve::NurbsCurve(spline.clone())
            } else {
                EdgeCurve::Line
            };
            let edge = Edge::new(ids[i], ids[(i + 1) % ids.len()], curve);
            OrientedEdge::new(topo.add_edge(edge), true)
        })
        .collect();
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let face = topo.add_face(Face::new(
        wire,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        },
    ));
    extrude(topo, face, Vec3::new(0.0, 0.0, 1.0), H).unwrap()
}

/// The corner strip from `x0` to `x1`: in each section the corner at
/// `(y, z) = (-B, 0)`, pushed a little out, less the quarter disc of radius 1 about
/// `(-B + 1, 1)`.
fn strip(topo: &mut Topology, x0: f64, x1: f64) -> SolidId {
    let at = |y: f64, z: f64| Point3::new(x0, y, z);
    // The corner stands 1e-3 out along its bisector, so the strip's sides
    // cross the part's faces rather than lying on them.
    let out = 1e-3 * std::f64::consts::FRAC_1_SQRT_2;
    let points = [at(-B - out, -out), at(-B, 1.0), at(-B + 1.0, 0.0)];
    let v: Vec<_> = points
        .iter()
        .map(|&p| topo.add_vertex(Vertex::new(p, 1e-7)))
        .collect();
    let along = Vec3::new(1.0, 0.0, 0.0);
    let centre = at(-B + 1.0, 1.0);
    // The arc from the side's contact to the floor's, the short way round.
    let normal = if (points[1] - centre).cross(points[2] - centre).dot(along) >= 0.0 {
        along
    } else {
        -along
    };
    let arc = EdgeCurve::Circle(Circle3D::new(centre, normal, 1.0).unwrap());
    let edges = [
        Edge::new(v[0], v[1], EdgeCurve::Line),
        Edge::new(v[1], v[2], arc),
        Edge::new(v[2], v[0], EdgeCurve::Line),
    ]
    .into_iter()
    .map(|e| OrientedEdge::new(topo.add_edge(e), true))
    .collect();
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let face = make_planar_face_from_wire(topo, wire).unwrap();
    extrude(topo, face, along, x1 - x0).unwrap()
}

/// The part's material in the strip from `x0` (inside `X0`) on past the
/// bulge: the strip's area over `X0 - x0`, and the bulge past `X0` over the
/// strip's height at each `y`.
fn material(x0: f64) -> f64 {
    let area = 1.0 - std::f64::consts::FRAC_PI_4;
    let curve = bulge();
    let (t0, t1) = (curve.knots()[0], *curve.knots().last().unwrap());
    let n = 200_000;
    let points: Vec<Point3> = (0..=n)
        .map(|k| curve.evaluate(t0 + (t1 - t0) * f64::from(k) / f64::from(n)))
        .collect();
    let beyond: f64 = points
        .windows(2)
        .map(|w| {
            let (y, x) = (0.5 * (w[0].y() + w[1].y()), 0.5 * (w[0].x() + w[1].x()));
            if !(-B..=-B + 1.0).contains(&y) {
                return 0.0;
            }
            let height = 1.0 - (1.0 - (y + B - 1.0).powi(2)).max(0.0).sqrt();
            (x - X0) * height * (w[1].y() - w[0].y()).abs()
        })
        .sum();
    area * (X0 - x0) + beyond
}

fn check(x1: f64) {
    let x0 = X0 - 0.05;
    let mut topo = Topology::new();
    let part = spline_prism(&mut topo);
    let tool = strip(&mut topo, x0, x1);
    let opts = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    let piece = boolean_with_options(&mut topo, BooleanOp::Intersect, part, tool, opts)
        .unwrap_or_else(|e| panic!("strip to x = {x1}: {e}"));
    assert!(
        validate_solid(&topo, piece).unwrap().is_valid(),
        "strip to x = {x1}: the piece is invalid"
    );
    let mesh = tessellate_solid(&topo, piece, 0.01).unwrap();
    assert!(is_watertight(&mesh), "strip to x = {x1}: the piece is open");
    let volume = solid_volume(&topo, piece, 1e-3).unwrap();
    let expected = material(x0);
    assert!(
        (volume - expected).abs() < 5e-4 * expected,
        "strip to x = {x1}: {volume} for {expected}"
    );
}

/// The strip ending just past the bulge's reach in it.
#[test]
fn strip_ending_just_past_the_wall() {
    check(X0 + 0.787_770_757_088_227);
}

/// The strip run on a radius further: the wall's section on its cylinder
/// is a whole loop, cut at the cylinder's seam.
#[test]
fn strip_running_on_past_the_wall() {
    check(X0 + 1.787_770_757_088_227);
}
