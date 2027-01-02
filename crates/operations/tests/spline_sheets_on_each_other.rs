//! Booleans of parts whose walls are closed B-spline sheets: a whole ball,
//! whose one face is bounded by its seam alone, and two rods of one section
//! that stand in each other, so that their walls lie on each other.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI};

use brepkit_math::curves::Ellipse3D;
use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::OperationsError;
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cone};
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::make_planar_face_from_wire;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

/// The half axes of a ball drawn out along `y` and `z`.
type Axes = (f64, f64, f64);

/// A whole turn about `z` as one rational quadratic: nine poles of a square.
const TURN: [(f64, f64); 9] = [
    (1.0, 0.0),
    (1.0, 1.0),
    (0.0, 1.0),
    (-1.0, 1.0),
    (-1.0, 0.0),
    (-1.0, -1.0),
    (0.0, -1.0),
    (1.0, -1.0),
    (1.0, 0.0),
];

/// A half turn from the lower pole to the upper one, `(radius, height)`.
const RISE: [(f64, f64); 5] = [(0.0, -1.0), (1.0, -1.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];

/// The weight of pole `i` of either.
fn weight(i: usize) -> f64 {
    if i % 2 == 1 { FRAC_1_SQRT_2 } else { 1.0 }
}

/// A ball with one face: a rational B-spline closed round `z` and to a point
/// at both ends, bounded by its seam, run up and back.
fn spline_ball(topo: &mut Topology, (a, b, c): Axes) -> SolidId {
    let up = vec![0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 2.0];
    let round = vec![0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 4.0];
    let net = TURN
        .iter()
        .map(|&(x, y)| {
            let pole = |&(r, z): &(f64, f64)| Point3::new(a * r * x, b * r * y, c * z);
            RISE.iter().map(pole).collect()
        })
        .collect();
    let weights = (0..TURN.len())
        .map(|i| (0..RISE.len()).map(|j| weight(i) * weight(j)).collect())
        .collect();
    let sheet = NurbsSurface::new(2, 2, round, up.clone(), net, weights).unwrap();
    let poles = RISE
        .iter()
        .map(|&(r, z)| Point3::new(a * r, 0.0, c * z))
        .collect();
    let seam = NurbsCurve::new(2, up, poles, (0..RISE.len()).map(weight).collect()).unwrap();
    let [low, high] = [-c, c].map(|z| topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, z), 1e-7)));
    let seam = topo.add_edge(Edge::new(low, high, EdgeCurve::NurbsCurve(seam)));
    let outline = vec![
        OrientedEdge::new(seam, true),
        OrientedEdge::new(seam, false),
    ];
    let wire = topo.add_wire(Wire::new(outline, true).unwrap());
    let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(sheet)));
    let shell = topo.add_shell(Shell::new(vec![face]).unwrap());
    topo.add_solid(Solid::new(shell, vec![]))
}

/// A rod along `z` over the ellipse of half axes 3 and 1.5, from `foot` and
/// 2 high, its rim in two arcs that start at angle `from`.
fn rod(topo: &mut Topology, foot: f64, from: f64) -> SolidId {
    let centre = Point3::new(0.0, 0.0, foot);
    let (z, x) = (Vec3::new(0.0, 0.0, 1.0), Vec3::new(1.0, 0.0, 0.0));
    let rim = Ellipse3D::new_with_ref(centre, z, 3.0, 1.5, x).unwrap();
    let ends = [from, from + PI].map(|t| topo.add_vertex(Vertex::new(rim.evaluate(t), 1e-7)));
    let arcs = [(0, 1), (1, 0)].map(|(i, j)| {
        let arc = Edge::new(ends[i], ends[j], EdgeCurve::Ellipse(rim.clone()));
        OrientedEdge::new(topo.add_edge(arc), true)
    });
    let wire = topo.add_wire(Wire::new(arcs.to_vec(), true).unwrap());
    let floor = make_planar_face_from_wire(topo, wire).unwrap();
    extrude(topo, floor, z, 2.0).unwrap()
}

/// Turned about all three axes and moved by shares of `size`.
fn turned(size: f64) -> Mat4 {
    Mat4::translation(1.3 * size, -0.6 * size, 0.4 * size)
        * Mat4::rotation_x(0.7)
        * Mat4::rotation_y(-0.35)
        * Mat4::rotation_z(1.9)
}

fn mirrored() -> Mat4 {
    Mat4::scale(-1.0, 1.0, 1.0)
}

/// `op` on the two in a pose, with no mesh in its place.
fn exact(
    topo: &mut Topology,
    op: BooleanOp,
    [a, b]: [SolidId; 2],
    pose: &Mat4,
) -> Result<SolidId, OperationsError> {
    for solid in [a, b] {
        transform_solid(topo, solid, pose).unwrap();
    }
    let options = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    boolean_with_options(topo, op, a, b, options)
}

/// Holds a result to a valid, closed solid of this volume.
fn sound(topo: &Topology, solid: SolidId, want: f64, case: &str) {
    let report = validate_solid(topo, solid).unwrap();
    assert!(report.is_valid(), "{case}: {:?}", report.issues);
    let mesh = tessellate_solid(topo, solid, 0.01).unwrap();
    assert!(is_watertight(&mesh), "{case}: open");
    let volume = solid_volume(topo, solid, 1e-3).unwrap();
    assert!(
        (volume - want).abs() < 3e-4 * want,
        "{case}: {volume} for {want}"
    );
}

/// A cone from the middle of a flat ball out through its wall. The cone is
/// `20 pi (1 + 1/2 + 1/4) / 3`. What they share is the integral along the
/// cone's axis of the part of its circle inside the ball's ellipse, by
/// Simpson's rule in steps that change it by less than 1e-7.
#[test]
fn a_cone_out_of_a_whole_spline_ball() {
    const SHARED: f64 = 13.589_297_6;
    let cone_volume = 20.0 * PI * 1.75 / 3.0;
    for (name, pose) in [
        ("as built", Mat4::identity()),
        ("turned", turned(10.0)),
        ("mirrored", mirrored()),
    ] {
        for (op, want) in [
            (BooleanOp::Intersect, SHARED),
            (BooleanOp::Cut, cone_volume - SHARED),
        ] {
            let case = format!("{name}, cone {op:?} ball");
            let mut topo = Topology::new();
            let ball = spline_ball(&mut topo, (5.0, 5.0, 2.5));
            transform_solid(&mut topo, ball, &Mat4::rotation_z(PI)).unwrap();
            let cone = make_cone(&mut topo, 1.0, 0.5, 20.0).unwrap();
            let lay = Mat4::rotation_z(4.808_475_624_062_121) * Mat4::rotation_y(FRAC_PI_2);
            transform_solid(&mut topo, cone, &lay).unwrap();
            let result =
                exact(&mut topo, op, [cone, ball], &pose).unwrap_or_else(|e| panic!("{case}: {e}"));
            sound(&topo, result, want, &case);
        }
    }
}

/// A plane face that leans a little cuts the top off a thin ball. The
/// operation may decline it, but never gives back nothing. A ball stretched
/// by its half axes to one of radius 1 meets the plane at `cut` from its
/// middle, and the cap past it is `(1 - cut)^2 (2 + cut) / 4` of the whole.
#[test]
fn the_top_of_a_thin_spline_ball_is_never_lost() {
    const LEAN: f64 = 0.043_421_917_129_307_985;
    let (a, b, c) = (5.0, 1.5, 5.0);
    let cut = 1.0 / (b * LEAN.sin()).hypot(c * LEAN.cos());
    let want = 4.0 / 3.0 * PI * a * b * c * (1.0 - cut).powi(2) * (2.0 + cut) / 4.0;
    for (name, pose) in [
        ("as built", Mat4::identity()),
        ("turned", turned(10.0)),
        ("mirrored", mirrored()),
    ] {
        let mut topo = Topology::new();
        let ball = spline_ball(&mut topo, (a, b, c));
        let block = make_box(&mut topo, 40.0, 40.0, 40.0).unwrap();
        let place = Mat4::rotation_x(LEAN) * Mat4::translation(-20.0, -20.0, 1.0);
        transform_solid(&mut topo, block, &place).unwrap();
        if let Ok(result) = exact(&mut topo, BooleanOp::Intersect, [ball, block], &pose) {
            sound(&topo, result, want, name);
        }
    }
}

/// Two rods over one ellipse, the upper from halfway up the lower and with
/// its seams 0.3 further round. They share half of each: `4.5 pi`, and the cut
/// leaves the other half.
#[test]
fn two_rods_standing_in_each_other() {
    use BooleanOp::{Cut, Intersect};
    let want = PI * 3.0 * 1.5;
    for (name, pose, op) in [
        ("as built", Mat4::identity(), Cut),
        ("turned", turned(6.0), Cut),
        ("mirrored", mirrored(), Cut),
        ("mirrored", mirrored(), Intersect),
    ] {
        let case = format!("{name}, {op:?}");
        let mut topo = Topology::new();
        let lower = rod(&mut topo, 0.0, 0.0);
        let upper = rod(&mut topo, 1.0, 0.3);
        let result =
            exact(&mut topo, op, [lower, upper], &pose).unwrap_or_else(|e| panic!("{case}: {e}"));
        sound(&topo, result, want, &case);
    }
}
