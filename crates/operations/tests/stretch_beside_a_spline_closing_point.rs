//! A part with one end stretch of a closed B-spline wall, up to the point
//! where the spline closes on itself: the wall has that point at both ends of
//! its parameter, and the face lies at one of them.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use brepkit_math::curves::Circle3D;
use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::surfaces::CylindricalSurface;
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

const HEIGHT: f64 = 5.0;

/// The share of the spline the part leaves out.
const CUT_AT: f64 = 0.6;

/// A drop, one cubic out from the origin and back to it:
/// `x = 90 t (1 - t)` and `y = 2/3 x (2 t - 1)`.
fn drop_outline(z: f64) -> NurbsCurve {
    let poles = [(0.0, 0.0), (30.0, -20.0), (30.0, 20.0), (0.0, 0.0)]
        .iter()
        .map(|&(x, y)| Point3::new(x, y, z))
        .collect();
    let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    NurbsCurve::new(3, knots, poles, vec![1.0; 4]).unwrap()
}

/// A side of a part's section: a stretch of the spline between two of its
/// parameters, the chord between them, or an arc bulging away from the closing
/// point, about a centre on the x axis.
#[derive(Clone, Copy)]
enum Side {
    Stretch(f64, f64),
    Chord(f64, f64),
    Arc(f64, f64),
}

/// The prism over a section with these sides, anticlockwise.
fn prism(topo: &mut Topology, sides: &[Side]) -> SolidId {
    let rims = [drop_outline(0.0), drop_outline(HEIGHT)];
    let net = rims[0]
        .control_points()
        .iter()
        .zip(rims[1].control_points());
    let wall = NurbsSurface::new(
        3,
        1,
        rims[0].knots().to_vec(),
        vec![0.0, 0.0, 1.0, 1.0],
        net.map(|(&a, &b)| vec![a, b]).collect(),
        vec![vec![1.0; 2]; 4],
    )
    .unwrap();
    let n = sides.len();
    let ends = |side: Side| match side {
        Side::Stretch(from, to) | Side::Chord(from, to) | Side::Arc(from, to) => (from, to),
    };
    let corners: Vec<_> = sides
        .iter()
        .map(|&side| [0, 1].map(|k| rims[k].evaluate(ends(side).0)))
        .map(|pair| pair.map(|p| topo.add_vertex(Vertex::new(p, 1e-7))))
        .collect();
    let rails: Vec<EdgeId> = corners
        .iter()
        .map(|&[low, high]| topo.add_edge(Edge::new(low, high, EdgeCurve::Line)))
        .collect();
    let up = Vec3::new(0.0, 0.0, 1.0);
    // The arc's centre on the axis, a third of its end's `x` short of it.
    let arc = |t: f64, k: usize| {
        let end = rims[k].evaluate(t);
        let centre = Point3::new(end.x() * 2.0 / 3.0, 0.0, end.z());
        (centre, (end - centre).length())
    };
    let rims_of: Vec<[EdgeId; 2]> = (0..n)
        .map(|i| {
            [0, 1].map(|k| {
                let (mut a, mut b) = (corners[i][k], corners[(i + 1) % n][k]);
                let curve = match sides[i] {
                    Side::Stretch(..) => EdgeCurve::NurbsCurve(rims[k].clone()),
                    Side::Chord(..) => EdgeCurve::Line,
                    Side::Arc(from, to) => {
                        if from > to {
                            std::mem::swap(&mut a, &mut b);
                        }
                        let (centre, r) = arc(from, k);
                        EdgeCurve::Circle(Circle3D::new(centre, up, r).unwrap())
                    }
                };
                topo.add_edge(Edge::new(a, b, curve))
            })
        })
        .collect();
    let mut face = |edges: Vec<(EdgeId, bool)>, surface: FaceSurface, inward: bool| {
        let edges = edges
            .into_iter()
            .map(|(e, forward)| OrientedEdge::new(e, forward))
            .collect();
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        topo.add_face(if inward {
            Face::new_reversed(wire, vec![], surface)
        } else {
            Face::new(wire, vec![], surface)
        })
    };
    let plane = |normal: Vec3, d: f64| FaceSurface::Plane { normal, d };
    // Whether a side's rims run the way the outline does, and whether its
    // surface faces into the part.
    let along = |i: usize| !matches!(sides[i], Side::Arc(from, to) if from > to);
    let mut faces = Vec::new();
    for (i, &side) in sides.iter().enumerate() {
        let surface = match side {
            Side::Stretch(..) => FaceSurface::Nurbs(wall.clone()),
            Side::Chord(from, to) => {
                let (a, b) = (rims[0].evaluate(from), rims[0].evaluate(to));
                let normal = (b - a).cross(up).normalize().unwrap();
                plane(normal, normal.dot(a - Point3::new(0.0, 0.0, 0.0)))
            }
            Side::Arc(from, _) => {
                let (centre, r) = arc(from, 0);
                FaceSurface::Cylinder(CylindricalSurface::new(centre, up, r).unwrap())
            }
        };
        let [low, high] = rims_of[i];
        let round = vec![
            (low, along(i)),
            (rails[(i + 1) % n], true),
            (high, !along(i)),
            (rails[i], false),
        ];
        faces.push(face(round, surface, !along(i)));
    }
    let floor = (0..n).rev().map(|i| (rims_of[i][0], !along(i))).collect();
    faces.push(face(floor, plane(-up, 0.0), false));
    let roof = (0..n).map(|i| (rims_of[i][1], along(i))).collect();
    faces.push(face(roof, plane(up, HEIGHT), false));
    let shell = topo.add_shell(Shell::new(faces).unwrap());
    topo.add_solid(Solid::new(shell, vec![]))
}

/// The prism between the spline's last stretch (or its first, the last one
/// over the x axis) and the chord under it.
fn part(topo: &mut Topology, last: bool) -> SolidId {
    let (from, to) = if last {
        (CUT_AT, 1.0)
    } else {
        (0.0, 1.0 - CUT_AT)
    };
    prism(topo, &[Side::Stretch(from, to), Side::Chord(to, from)])
}

/// The section's area from the closing point out to `x`, in closed form: the
/// stretch is `y = 2/3 x sqrt(1 - k x)` and the chord `y = 2/3 x s`.
fn area_to(x: f64) -> f64 {
    let k = 4.0 / 90.0;
    let s = 2.0 * CUT_AT - 1.0;
    let w = (1.0 - k * x).sqrt();
    let under = |w: f64| w.powi(3) / 3.0 - w.powi(5) / 5.0;
    2.0 / 3.0 * (2.0 / (k * k) * (under(1.0) - under(w)) - s * x * x / 2.0)
}

/// As built, turned, and turned and mirrored.
fn poses() -> [(&'static str, Mat4); 3] {
    let turned = Mat4::translation(31.0, -12.0, 7.0)
        * Mat4::rotation_x(0.7)
        * Mat4::rotation_y(-1.1)
        * Mat4::rotation_z(2.3);
    [
        ("as built", Mat4::identity()),
        ("turned", turned),
        ("mirrored", turned * Mat4::scale(-1.0, 1.0, 1.0)),
    ]
}

/// `op` on the two, held to a sound, exact solid of this volume.
fn sound(topo: &mut Topology, op: BooleanOp, a: SolidId, b: SolidId, want: f64, case: &str) {
    let exact = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    let result = boolean_with_options(topo, op, a, b, exact);
    let result = result.unwrap_or_else(|e| panic!("{case}: {e}"));
    let report = validate_solid(topo, result).unwrap();
    assert!(report.is_valid(), "{case}: {:?}", report.issues);
    let mesh = tessellate_solid(topo, result, 0.05).unwrap();
    assert!(is_watertight(&mesh), "{case}: open");
    let faces = solid_faces(topo, result).unwrap().len();
    assert!(faces <= 14, "{case}: {faces} faces");
    let volume = solid_volume(topo, result, 0.01).unwrap();
    assert!((volume - want).abs() < 1e-3, "{case}: {volume} for {want}");
}

/// A box over `x` from `near` to `far` and through the part's height, past the
/// stretch on both sides, put to the part by each operation.
fn check(near: f64, far: f64) {
    let end = 90.0 * CUT_AT * (1.0 - CUT_AT);
    let whole = area_to(end) * HEIGHT;
    let (far_in, near_in) = (far.min(end), near.max(0.0));
    let shared = HEIGHT * (area_to(far_in) - area_to(near_in));
    let reach = 40.0;
    let tall = HEIGHT + 2.0;
    let tool = (far - near) * reach * tall;
    for last in [true, false] {
        for (name, pose) in poses() {
            for (op, want) in [
                (BooleanOp::Cut, whole - shared),
                (BooleanOp::Intersect, shared),
                (BooleanOp::Fuse, whole + tool - shared),
            ] {
                let case = format!("{near} to {far}, last {last}, {name}, {op:?}");
                let mut topo = Topology::new();
                let solid = part(&mut topo, last);
                let block = make_box(&mut topo, far - near, reach, tall).unwrap();
                let place = Mat4::translation(near, -20.0, -1.0);
                transform_solid(&mut topo, block, &place).unwrap();
                for s in [solid, block] {
                    transform_solid(&mut topo, s, &pose).unwrap();
                }
                let before = solid_volume(&topo, solid, 0.01).unwrap();
                assert!(
                    (before - whole).abs() < 1e-3,
                    "{case}: {before} for {whole}"
                );
                sound(&mut topo, op, solid, block, want, &case);
            }
        }
    }
}

#[test]
fn a_slot_across_the_stretch() {
    check(4.0, 9.0);
}

#[test]
fn the_end_past_the_closing_point() {
    check(-3.0, 5.0);
}

/// The drop cut in two across its tip and put together again. The tip keeps
/// both end stretches of the wall the other part has the middle of: that
/// part's side meets the wall at each stretch's far edge, off the other one.
#[test]
fn a_tip_back_on_its_drop() {
    for across in [0.1_f64, 0.217, 0.35] {
        let back = 1.0 - across;
        // The drop runs out to a quarter of 90.
        let whole = (2.0 * area_to(22.5) + (2.0 * CUT_AT - 1.0) * 2.0 / 3.0 * 22.5 * 22.5) * HEIGHT;
        for (name, pose) in poses() {
            for swapped in [false, true] {
                let case = format!("cut at {across}, {name}, swapped {swapped}");
                let mut topo = Topology::new();
                let tip = [
                    Side::Stretch(0.0, across),
                    Side::Arc(across, back),
                    Side::Stretch(back, 1.0),
                ];
                let tip = prism(&mut topo, &tip);
                let round = [Side::Stretch(across, back), Side::Arc(back, across)];
                let round = prism(&mut topo, &round);
                for s in [tip, round] {
                    transform_solid(&mut topo, s, &pose).unwrap();
                }
                let (a, b) = if swapped { (round, tip) } else { (tip, round) };
                sound(&mut topo, BooleanOp::Fuse, a, b, whole, &case);
            }
        }
    }
}
