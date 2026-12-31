//! Parts that lie flush in one plane where one of them has a B-spline side.
//!
//! A tooth with B-spline flanks set flush into a drilled wheel, its flat root
//! a little inside the rim and beside a flat: on the wheel's ends the root's
//! line joins the ends of the flanks' sections, and it was dropped as already
//! given by the tooth's own wall.
//!
//! A pin standing on a plate, two B-spline pieces of the plate's outline
//! running just inside the pin's rim with their ends on it: a piece came out
//! as a straight chord, a valid solid of the wrong shape.
//!
//! A pin on a nose whose B-spline sides leave its tip just inside the pin's
//! rim: the rim's arc outside the nose was taken as a section of its top, and
//! the pin's underside lost the crescent between the two.
//!
//! Two plates in one plane whose B-spline sides run a hair apart: the strip
//! between the two is thinner than their chords stand off them, and it was
//! made a face wound the wrong way round.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::PI;

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cylinder};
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

/// One side of an outline running anticlockwise, from its first point: the
/// inner poles of a cubic, or none for a line.
type Side = ((f64, f64), Option<[(f64, f64); 2]>);

/// The prism on `sides` from `z` up by `height`.
fn prism(topo: &mut Topology, sides: &[Side], z: f64, height: f64) -> SolidId {
    let at = |(x, y): (f64, f64)| Point3::new(x, y, z);
    let vertices: Vec<_> = sides
        .iter()
        .map(|side| topo.add_vertex(Vertex::new(at(side.0), 1e-7)))
        .collect();
    let edges = (0..sides.len())
        .map(|k| {
            let next = (k + 1) % sides.len();
            let curve = sides[k].1.map_or(EdgeCurve::Line, |[p, q]| {
                EdgeCurve::NurbsCurve(
                    NurbsCurve::new(
                        3,
                        vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                        vec![at(sides[k].0), at(p), at(q), at(sides[next].0)],
                        vec![1.0; 4],
                    )
                    .unwrap(),
                )
            });
            let edge = topo.add_edge(Edge::new(vertices[k], vertices[next], curve));
            OrientedEdge::new(edge, true)
        })
        .collect();
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let up = Vec3::new(0.0, 0.0, 1.0);
    let face = topo.add_face(Face::new(
        wire,
        vec![],
        FaceSurface::Plane { normal: up, d: z },
    ));
    extrude(topo, face, up, height).unwrap()
}

/// The area inside `sides`: the shoelace sum over its corners, and for each
/// cubic the exact area between it and its chord.
fn area(sides: &[Side]) -> f64 {
    let cross = |a: (f64, f64), b: (f64, f64)| a.0 * b.1 - a.1 * b.0;
    (0..sides.len())
        .map(|k| {
            let (a, b) = (sides[k].0, sides[(k + 1) % sides.len()].0);
            let Some([p, q]) = sides[k].1 else {
                return 0.5 * cross(a, b);
            };
            // The integral of (x dy - y dx) / 2 over a cubic's poles.
            (6.0 * cross(a, p)
                + 3.0 * cross(a, q)
                + cross(a, b)
                + 3.0 * cross(p, q)
                + 3.0 * cross(p, b)
                + 6.0 * cross(q, b))
                / 20.0
        })
        .sum()
}

/// Runs `op` on the two solids `build` makes, upright, turned and mirrored,
/// and holds the result to `volume` and, where given, its count of faces.
fn check(
    name: &str,
    op: BooleanOp,
    volume: f64,
    faces: usize,
    build: impl Fn(&mut Topology) -> [SolidId; 2],
) {
    let poses = [
        ("upright", Mat4::identity()),
        (
            "turned",
            Mat4::translation(3.0, -2.0, 5.0) * Mat4::rotation_z(0.7) * Mat4::rotation_x(0.4),
        ),
        ("mirrored", Mat4::scale(-1.0, 1.0, 1.0)),
    ];
    for (pose_name, pose) in &poses {
        let label = format!("{name}, {pose_name}");
        let mut topo = Topology::new();
        let [a, b] = build(&mut topo);
        for solid in [a, b] {
            transform_solid(&mut topo, solid, pose).unwrap();
        }
        let options = BooleanOptions {
            mesh_fallback: false,
            ..BooleanOptions::default()
        };
        let result = boolean_with_options(&mut topo, op, a, b, options)
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        let report = validate_solid(&topo, result).unwrap();
        assert!(report.is_valid(), "{label}: {:?}", report.issues);
        let got = solid_volume(&topo, result, 1e-3).unwrap();
        assert!(
            (got - volume).abs() < 1e-6 * volume,
            "{label}: volume {got}, not {volume}"
        );
        assert_eq!(solid_faces(&topo, result).unwrap().len(), faces, "{label}");
        let mesh = tessellate_solid(&topo, result, 0.01).unwrap();
        assert!(is_watertight(&mesh), "{label}: open mesh");
    }
}

#[test]
fn a_tooth_with_spline_flanks_set_flush_into_a_wheel() {
    const WHEEL: f64 = 20.0;
    const HEIGHT: f64 = 10.0;
    const BORE: f64 = 3.0;
    // The tooth's middle, off the wheel's own toward a flat on its rim: the
    // root's line, run on, crosses the flat close by and the rim far off.
    const MIDDLE: f64 = 1.5;
    for (root, flat) in [(19.5_f64, 4.0_f64), (19.6, 3.5)] {
        let tip = 25.0;
        let third = (tip - root) / 3.0;
        // The flanks' x runs evenly along them, so their half width at x is
        // the cubic's own.
        let half = [1.5, 1.4, 1.2, 0.7];
        let flank = |k: u32, side: f64| {
            (
                third.mul_add(f64::from(k), root),
                side.mul_add(half[usize::try_from(k).unwrap()], MIDDLE),
            )
        };
        let tooth: Vec<Side> = vec![
            (flank(0, -1.0), Some([flank(1, -1.0), flank(2, -1.0)])),
            (flank(3, -1.0), None),
            (flank(3, 1.0), Some([flank(2, 1.0), flank(1, 1.0)])),
            (flank(0, 1.0), None),
        ];
        // The tooth's part inside the wheel, over x from the root to the rim:
        // between the flanks, and between the rim's two sides.
        let steps = 200_000_u32;
        let step = (WHEEL - root) / f64::from(steps);
        let inside: f64 = (0..steps)
            .map(|k| {
                let x = step.mul_add(f64::from(k) + 0.5, root);
                let (t, s) = ((x - root) / (tip - root), (tip - x) / (tip - root));
                let y = half[0] * s * s * s
                    + 3.0 * half[1] * s * s * t
                    + 3.0 * half[2] * s * t * t
                    + half[3] * t * t * t;
                let rim = (WHEEL * WHEEL - x * x).sqrt();
                step * ((MIDDLE + y).min(rim) - (MIDDLE - y).max(-rim)).max(0.0)
            })
            .sum();
        // The wheel is cut off at y = `flat`.
        let gone =
            WHEEL * WHEEL * (flat / WHEEL).acos() - flat * (WHEEL * WHEEL - flat * flat).sqrt();
        let wheel = PI * (WHEEL * WHEEL - BORE * BORE) - gone;
        // The wheel's rim either side of the tooth, its flat, bore and ends,
        // the flanks and the tip; the wheel's six, and the slot's three
        // sides; the tooth's piece in the wheel.
        for (op, plan, faces) in [
            (BooleanOp::Fuse, wheel + area(&tooth) - inside, 9),
            (BooleanOp::Cut, wheel - inside, 9),
            (BooleanOp::Intersect, inside, 6),
        ] {
            check(
                &format!("{op:?}, root at {root}, flat at {flat}"),
                op,
                plan * HEIGHT,
                faces,
                |topo| {
                    let cut = |topo: &mut Topology, from, tool| {
                        boolean_with_options(
                            topo,
                            BooleanOp::Cut,
                            from,
                            tool,
                            BooleanOptions::default(),
                        )
                        .unwrap()
                    };
                    let whole = make_cylinder(topo, WHEEL, HEIGHT).unwrap();
                    transform_solid(topo, whole, &Mat4::rotation_z(2.0)).unwrap();
                    let off = make_box(topo, 60.0, 30.0, 30.0).unwrap();
                    transform_solid(topo, off, &Mat4::translation(-30.0, flat, -10.0)).unwrap();
                    let wheel = cut(topo, whole, off);
                    let bore = make_cylinder(topo, BORE, 3.0 * HEIGHT).unwrap();
                    transform_solid(topo, bore, &Mat4::translation(0.0, 0.0, -HEIGHT)).unwrap();
                    [cut(topo, wheel, bore), prism(topo, &tooth, 0.0, HEIGHT)]
                },
            );
        }
    }
}

#[test]
fn a_pin_overhanging_a_plate_along_spline_edges_that_end_on_its_rim() {
    const PIN: f64 = 8.0;
    let on_rim = |turn: f64| (PIN * turn.sin(), PIN * turn.cos());
    // A cubic between two points of the rim. Its poles lie from the chord out
    // toward the arc's own tangents, by `sag` at one end and half that at the
    // other: inside the rim, and no arc itself.
    let piece = |from: f64, to: f64, sag: f64| {
        let (a, b) = (on_rim(from), on_rim(to));
        let reach = 4.0 / 3.0 * ((to - from) / 4.0).tan() * PIN;
        let pole = |end: (f64, f64), turn: f64, reach: f64, third: f64, sag: f64| {
            let tangent = (
                reach.mul_add(turn.cos(), end.0),
                (-reach).mul_add(turn.sin(), end.1),
            );
            let chord = (
                (b.0 - a.0).mul_add(third, a.0),
                (b.1 - a.1).mul_add(third, a.1),
            );
            (
                sag.mul_add(tangent.0 - chord.0, chord.0),
                sag.mul_add(tangent.1 - chord.1, chord.1),
            )
        };
        [
            pole(a, from, reach, 1.0 / 3.0, sag),
            pole(b, to, -reach, 2.0 / 3.0, 0.5 * sag),
        ]
    };
    for (turn, sag) in [(0.2, 0.5), (0.35, 0.8), (0.2, 0.2)] {
        let (a, b) = (on_rim(turn), on_rim(-turn));
        let plate: Vec<Side> = vec![
            ((-20.0, -30.0), None),
            ((20.0, -30.0), None),
            ((20.0, 12.0), None),
            ((12.0, 12.0), None),
            ((12.0, a.1), None),
            (a, Some(piece(turn, 0.0, sag))),
            ((0.0, PIN), Some(piece(0.0, -turn, sag))),
            (b, None),
            ((-12.0, b.1), None),
            ((-12.0, 12.0), None),
            ((-20.0, 12.0), None),
        ];
        let volume = area(&plate) * 4.0 + PI * PIN * PIN * 5.0;
        // The plate's thirteen, the pin's wall and top, and the pin's underside
        // where it overhangs either piece.
        check(
            &format!("pieces over {turn}, sag {sag}"),
            BooleanOp::Fuse,
            volume,
            17,
            |topo| {
                let pin = make_cylinder(topo, PIN, 5.0).unwrap();
                [prism(topo, &plate, -4.0, 4.0), pin]
            },
        );
    }
}

#[test]
fn a_pin_on_a_nose_whose_spline_sides_leave_its_rim() {
    // Each side starts at the nose's tip on the rim, runs inside the rim and
    // crosses out of it further on: the piece inside is a run of the side. The
    // last is inside by less than a thousandth, and chords of the side past
    // the crossing cut back over the rim.
    for (pin, far, drop, reach) in [
        (8.0, 7.4, 0.2, 4.0),
        (8.0, 7.1, 0.3, 4.0),
        (8.0, 6.5, 0.7, 3.0),
        (7.0, 5.2, 0.05, 4.75),
    ] {
        let nose: Vec<Side> = vec![
            ((-20.0, -30.0), None),
            ((20.0, -30.0), None),
            ((20.0, -10.0), Some([(12.0, far), (reach, pin - drop)])),
            ((0.0, pin), Some([(-reach, pin - drop), (-12.0, far)])),
            ((-20.0, -10.0), None),
        ];
        let volume = area(&nose) * 4.0 + PI * pin * pin * 5.0;
        // The nose's seven, the pin's wall and top, and the pin's underside
        // where it overhangs either side.
        check(
            &format!("sides {far} down {drop} over {reach}"),
            BooleanOp::Fuse,
            volume,
            11,
            |topo| {
                let pin = make_cylinder(topo, pin, 5.0).unwrap();
                [prism(topo, &nose, -4.0, 4.0), pin]
            },
        );
    }
}

#[test]
fn two_plates_whose_spline_sides_run_a_hair_apart() {
    let (p, q) = ((2.0, 0.3), (8.5, -1.7));
    for apart in [1e-3, 1e-2] {
        let low: Vec<Side> = vec![
            ((-3.0, -8.0), None),
            ((14.0, -8.0), None),
            ((14.0, 0.0), None),
            ((12.0, 0.0), Some([q, p])),
            ((0.0, 0.0), None),
            ((-3.0, 0.0), None),
        ];
        let under = |up: f64| -> Vec<Side> {
            vec![
                ((0.0, -5.0), None),
                ((12.0, -5.0), None),
                ((12.0, 0.0), Some([(q.0, q.1 + up), (p.0, p.1 + up)])),
                ((0.0, 0.0), None),
            ]
        };
        // The upper plate's side runs above the lower's all along.
        let (high, shared) = (under(apart), area(&under(0.0)));
        let volume = area(&low) * 4.0 + area(&high) * 7.0 - shared * 4.0;
        // The lower plate's eight and the higher's six, of whose bottom the
        // strip between the two sides is left, less the lower's own spline
        // side, which that strip buries.
        check(
            &format!("{apart} apart"),
            BooleanOp::Fuse,
            volume,
            13,
            |topo| [prism(topo, &low, 0.0, 4.0), prism(topo, &high, 0.0, 7.0)],
        );
    }
}
