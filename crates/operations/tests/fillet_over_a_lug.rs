//! A plate's top rim rounded where a lug stands on its side, its top nearer
//! the rim than the round reaches: the round runs on under the lug, and the
//! lug ends on the round.
//!
//! The plate's side is one B-spline wall closed round the outline, as files
//! write a plate cut from a spline outline, and runs straight along `y =
//! -25` where a round or square lug stands. At a depth `t` under the top, the
//! round of radius `r` stands `w(t) = r - sqrt(r^2 - (r - t)^2)` in from the
//! wall, so the lug adds to the rounded plate what of it lies outside that
//! line.
//!
//! A pocket of the same outline sunk in the side is the lug's mirror: it takes
//! from the rounded plate what of it lies inside that line.
//!
//! Where the plate's bottom rim was rounded before and the lug's lower cap
//! stands within that round, the lug stands across the edge between the round
//! and the wall.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::PI;

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cylinder};
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::make_planar_face_from_wire;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

/// The plate's height, and the round's radius.
const HEIGHT: f64 = 20.0;
const RADIUS: f64 = 3.0;
/// The lug's lower cap, and where its upper one stands: within the round, or
/// right where the round starts.
const LOW: f64 = 4.0;
/// The lower cap of one standing across the older round's edge.
const ACROSS: f64 = 1.5;
const TOPS: [f64; 2] = [18.0, HEIGHT - RADIUS];
/// How far along the wall the lug stands from its middle.
const ASIDE: f64 = 6.5;
/// The round lug's radius, and how far its axis stands off the wall.
const ROD: f64 = 6.0;
const OFF: f64 = 3.0;
/// The parabola's height over `y = -25`, and half its width there.
const RISE: f64 = 6.0;
const HALF: f64 = 5.0;
/// How the wall bows where the parabola stands: `y = -25 + BOW x^2`.
const BOW: f64 = 0.005;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Lug {
    Round,
    Square,
    /// Its side one B-spline, a parabola, standing on a wall that bows.
    Parabola,
}

impl Lug {
    fn bow(self) -> f64 {
        match self {
            Self::Round | Self::Square => 0.0,
            Self::Parabola => BOW,
        }
    }
}

/// The plate's outline, closed at the back and `y = -25 + bow x^2` along the
/// front for 12 either side of `x = 0`.
fn outline(z: f64, bow: f64) -> NurbsCurve {
    let half = [
        (0.0, 25.0),
        (-20.0, 25.0),
        (-45.0, 22.0),
        (-50.0, 0.0),
        (-40.0, -20.0),
        (-24.0, bow.mul_add(528.0, -25.0)),
        (-12.0, bow.mul_add(96.0, -25.0)),
        (0.0, bow.mul_add(-48.0, -25.0)),
    ];
    let other = half[..7].iter().rev().map(|&(x, y)| (-x, y));
    let poles: Vec<Point3> = half
        .iter()
        .copied()
        .chain(other)
        .map(|(x, y)| Point3::new(x, y, z))
        .collect();
    let spans = poles.len() - 3;
    let mut knots = vec![0.0; 3];
    knots.extend((0..=spans).map(|k| k as f64));
    knots.extend([spans as f64; 3]);
    let weights = vec![1.0; poles.len()];
    NurbsCurve::new(3, knots, poles, weights).unwrap()
}

fn plate(topo: &mut Topology, bow: f64) -> SolidId {
    let (low, high) = (outline(0.0, bow), outline(HEIGHT, bow));
    let sheet = NurbsSurface::new(
        3,
        1,
        low.knots().to_vec(),
        vec![0.0, 0.0, 1.0, 1.0],
        low.control_points()
            .iter()
            .zip(high.control_points())
            .map(|(&a, &b)| vec![a, b])
            .collect(),
        vec![vec![1.0; 2]; low.control_points().len()],
    )
    .unwrap();
    let start = low.control_points()[0];
    let a = topo.add_vertex(Vertex::new(start, 1e-7));
    let b = topo.add_vertex(Vertex::new(start + Vec3::new(0.0, 0.0, HEIGHT), 1e-7));
    let bottom = topo.add_edge(Edge::new(a, a, EdgeCurve::NurbsCurve(low)));
    let top = topo.add_edge(Edge::new(b, b, EdgeCurve::NurbsCurve(high)));
    let seam = topo.add_edge(Edge::new(a, b, EdgeCurve::Line));
    let mut face = |edges: &[(EdgeId, bool)], surface: FaceSurface| {
        let edges = edges
            .iter()
            .map(|&(e, forward)| OrientedEdge::new(e, forward))
            .collect();
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        topo.add_face(Face::new(wire, vec![], surface))
    };
    let faces = vec![
        face(
            &[(bottom, true), (seam, true), (top, false), (seam, false)],
            FaceSurface::Nurbs(sheet),
        ),
        face(
            &[(bottom, false)],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, -1.0),
                d: 0.0,
            },
        ),
        face(
            &[(top, true)],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: HEIGHT,
            },
        ),
    ];
    let shell = topo.add_shell(Shell::new(faces).unwrap());
    topo.add_solid(Solid::new(shell, vec![]))
}

/// A parabola from past the wall's far side, closed by a line there, as a
/// solid between the lug's caps.
fn parabola(topo: &mut Topology, (low, top): (f64, f64), sunk: bool) -> SolidId {
    let way = if sunk { 1.0 } else { -1.0 };
    // Where `t` is `reach` either side, and the pole between.
    let reach = 8.0;
    let foot = RISE * (1.0 - (reach / HALF) * (reach / HALF));
    let peak = 2.0 * RISE - foot;
    let at = |t: f64, rise: f64| Point3::new(ASIDE + t, -25.0 + way * rise, low);
    let curve = NurbsCurve::new(
        2,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![at(-reach, foot), at(0.0, peak), at(reach, foot)],
        vec![1.0; 3],
    )
    .unwrap();
    let a = topo.add_vertex(Vertex::new(at(-reach, foot), 1e-7));
    let b = topo.add_vertex(Vertex::new(at(reach, foot), 1e-7));
    let side = topo.add_edge(Edge::new(a, b, EdgeCurve::NurbsCurve(curve)));
    let back = topo.add_edge(Edge::new(b, a, EdgeCurve::Line));
    let ring = vec![OrientedEdge::new(side, true), OrientedEdge::new(back, true)];
    let wire = topo.add_wire(Wire::new(ring, true).unwrap());
    let face = make_planar_face_from_wire(topo, wire).unwrap();
    extrude(topo, face, Vec3::new(0.0, 0.0, 1.0), top - low).unwrap()
}

fn with_lug(
    topo: &mut Topology,
    plate: SolidId,
    lug: Lug,
    (low, top): (f64, f64),
    sunk: bool,
) -> SolidId {
    let (tool, at) = match lug {
        Lug::Parabola => (parabola(topo, (low, top), sunk), Vec3::new(0.0, 0.0, 0.0)),
        Lug::Square if sunk => (
            make_box(topo, 10.0, 14.0, top - low).unwrap(),
            Vec3::new(ASIDE - 5.0, -31.0, low),
        ),
        Lug::Round => (
            make_cylinder(topo, ROD, top - low).unwrap(),
            Vec3::new(ASIDE, -25.0 - OFF, low),
        ),
        Lug::Square => (
            make_box(topo, 10.0, 14.0, top - low).unwrap(),
            Vec3::new(ASIDE - 5.0, -33.0, low),
        ),
    };
    transform_solid(topo, tool, &Mat4::translation(at.x(), at.y(), at.z())).unwrap();
    let op = if sunk {
        BooleanOp::Cut
    } else {
        BooleanOp::Fuse
    };
    boolean(topo, op, plate, tool).unwrap()
}

/// A rim: the B-spline edges that lie at the height `z`.
fn rim(topo: &Topology, solid: SolidId, z: f64) -> Vec<EdgeId> {
    let edges = solid_edges(topo, solid).unwrap();
    edges
        .into_iter()
        .filter(|&e| {
            let edge = topo.edge(e).unwrap();
            let at = |v| topo.vertex(v).unwrap().point().z();
            matches!(edge.curve(), EdgeCurve::NurbsCurve(_))
                && (at(edge.start()) - z).abs() < 1e-6
                && (at(edge.end()) - z).abs() < 1e-6
        })
        .collect()
}

/// The area between the parabola and the bowed wall's line `inset` in from it.
fn past_parabola(inset: f64, sunk: bool) -> f64 {
    let way = if sunk { 1.0 } else { -1.0 };
    // The parabola, over `y = -25`, and the line `inset` in from the wall.
    let arch = |t: f64| {
        let rise = RISE * (1.0 - (t / HALF) * (t / HALF));
        (ASIDE + t, way * rise)
    };
    let line = |s: f64| {
        let slope = 2.0 * BOW * s;
        let size = (1.0 + slope * slope).sqrt();
        (s - inset * slope / size, BOW * s * s + inset / size)
    };
    // The wall's point a point stands over, and how far in it stands.
    let over = |(x, y): (f64, f64)| {
        let mut s = x;
        for _ in 0..40 {
            s = x + 2.0 * BOW * s * (y - BOW * s * s);
        }
        let size = (1.0 + 4.0 * BOW * BOW * s * s).sqrt();
        (s, (y - BOW * s * s) * size)
    };
    // Where the parabola crosses the line, from its top to either end.
    let end = |mut out: f64| {
        let mut within = 0.0;
        for _ in 0..60 {
            let mid = f64::midpoint(within, out);
            if way * (over(arch(mid)).1 - inset) > 0.0 {
                within = mid;
            } else {
                out = mid;
            }
        }
        within
    };
    let (from, to) = (end(-8.0), end(8.0));
    let (back, start) = (over(arch(to)).0, over(arch(from)).0);
    let n = 2000;
    let share = |k: i32| f64::from(k) / f64::from(n);
    let ring: Vec<(f64, f64)> = (0..n)
        .map(|k| arch((to - from).mul_add(share(k), from)))
        .chain((0..n).map(|k| line((start - back).mul_add(share(k), back))))
        .collect();
    let twice: f64 = (0..ring.len())
        .map(|k| {
            let ((a, b), (c, d)) = (ring[k], ring[(k + 1) % ring.len()]);
            a * d - c * b
        })
        .sum();
    0.5 * twice.abs()
}

/// What of the lug lies outside the rounded plate, or of the pocket in it.
fn lug_outside(lug: Lug, (low, top): (f64, f64), sunk: bool) -> f64 {
    let section = |z: f64| {
        // Past the foot of the new round, or of the older one.
        let older = if low < RADIUS { RADIUS - z } else { 0.0 };
        let up = (RADIUS - (HEIGHT - z)).max(older).max(0.0);
        let inset = RADIUS - (RADIUS * RADIUS - up * up).sqrt();
        if lug == Lug::Parabola {
            return past_parabola(inset, sunk);
        }
        let inset = if sunk { -inset } else { inset };
        match lug {
            Lug::Square => 10.0 * (8.0 + inset),
            Lug::Parabola => unreachable!(),
            Lug::Round if sunk => {
                let d = OFF - inset;
                ROD * ROD * (d / ROD).acos() - d * (ROD * ROD - d * d).sqrt()
            }
            Lug::Round => {
                let d = OFF + inset;
                ROD * ROD * (PI - (d / ROD).acos()) + d * (ROD * ROD - d * d).sqrt()
            }
        }
    };
    // Simpson's rule, on either side of where the round starts.
    let over = |lo: f64, hi: f64| {
        let n = 200;
        let h = (hi - lo) / f64::from(n);
        (0..=n)
            .map(|k| {
                let weight = match k {
                    _ if k == 0 || k == n => 1.0,
                    _ if k % 2 == 1 => 4.0,
                    _ => 2.0,
                };
                weight * section(h.mul_add(f64::from(k), lo))
            })
            .sum::<f64>()
            * h
            / 3.0
    };
    let foot = low.max(RADIUS);
    over(low, foot) + over(foot, HEIGHT - RADIUS) + over(HEIGHT - RADIUS, top)
}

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

fn check(lug: Lug, low: f64, sunk: bool) {
    for (top, (name, pose)) in TOPS
        .into_iter()
        .flat_map(|top| poses().map(|pose| (top, pose)))
    {
        let case = format!("{lug:?} sunk {sunk} from {low} to {top} {name}");
        let across = low < RADIUS;
        let mut topo = Topology::new();
        // The plate, its bottom rim rounded where the lug stands across it.
        let plate = |topo: &mut Topology| {
            let plate = plate(topo, lug.bow());
            if !across {
                return plate;
            }
            let edges = rim(topo, plate, 0.0);
            fillet_v2(topo, plate, &edges, RADIUS).unwrap().solid
        };
        let bare = plate(&mut topo);
        let edges = rim(&topo, bare, HEIGHT);
        transform_solid(&mut topo, bare, &pose).unwrap();
        let bare = fillet_v2(&mut topo, bare, &edges, RADIUS).unwrap().solid;
        let sign = if sunk { -1.0 } else { 1.0 };
        let expected =
            solid_volume(&topo, bare, 0.01).unwrap() + sign * lug_outside(lug, (low, top), sunk);

        let whole = plate(&mut topo);
        let part = with_lug(&mut topo, whole, lug, (low, top), sunk);
        let edges = rim(&topo, part, HEIGHT);
        assert_eq!(edges.len(), 1, "{case}");
        transform_solid(&mut topo, part, &pose).unwrap();
        let rounded = fillet_v2(&mut topo, part, &edges, RADIUS).unwrap();
        assert!(!rounded.is_partial, "{case}");
        let report = validate_solid(&topo, rounded.solid).unwrap();
        assert!(report.is_valid(), "{case}: {:?}", report.issues);
        let mesh = tessellate_solid(&topo, rounded.solid, 0.05).unwrap();
        assert!(is_watertight(&mesh), "{case}: open");
        let faces = solid_faces(&topo, rounded.solid).unwrap().len();
        // The plate's three and its rounds, and the lug's caps and sides.
        let own = match lug {
            Lug::Round | Lug::Parabola => 3,
            Lug::Square => 5,
        };
        assert_eq!(faces, 4 + usize::from(across) + own, "{case}");
        let volume = solid_volume(&topo, rounded.solid, 0.01).unwrap();
        // The older round's contact stands 6e-6 off the wall, and in one pose
        // a face along it is measured off its mesh, 0.02 out in 83,000.
        let within = if across { 0.03 } else { 0.01 };
        assert!(
            (volume - expected).abs() < within,
            "{case}: volume {volume}, expected {expected}"
        );
    }
}

#[test]
fn a_round_lug() {
    check(Lug::Round, LOW, false);
}

#[test]
fn a_square_lug() {
    check(Lug::Square, LOW, false);
}

#[test]
fn a_lug_with_a_spline_side() {
    check(Lug::Parabola, LOW, false);
}

#[test]
fn a_round_pocket() {
    check(Lug::Round, LOW, true);
}

#[test]
fn a_square_pocket() {
    check(Lug::Square, LOW, true);
}

#[test]
fn a_pocket_with_a_spline_floor() {
    check(Lug::Parabola, LOW, true);
}

#[test]
fn a_round_lug_across_an_older_round() {
    check(Lug::Round, ACROSS, false);
}

#[test]
fn a_square_lug_across_an_older_round() {
    check(Lug::Square, ACROSS, false);
}

#[test]
fn a_lug_with_a_spline_side_across_an_older_round() {
    check(Lug::Parabola, ACROSS, false);
}

#[test]
fn a_round_pocket_across_an_older_round() {
    check(Lug::Round, ACROSS, true);
}

#[test]
fn a_square_pocket_across_an_older_round() {
    check(Lug::Square, ACROSS, true);
}

#[test]
fn a_pocket_with_a_spline_floor_across_an_older_round() {
    check(Lug::Parabola, ACROSS, true);
}
