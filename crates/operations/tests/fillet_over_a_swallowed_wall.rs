//! A straight hollow edge rounded over a wall lower than the round, as at a
//! gear tooth's root.
//!
//! In section the root is a circle of radius `ROOT` whose top is the origin,
//! the wall runs up from there to `(0, WALL)`, and the flank goes on from
//! the wall's top, `LEAN` off it: a line, or an arc of radius `FLANK` that
//! bends farther off. A round wider than the wall touches the root and the flank, so its
//! centre lies `r` off both, where two circles (or a circle and a line)
//! cross. What it fills is the area between the outline and the
//! round, times the length.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use brepkit_math::curves::Circle3D;
use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::tessellate::{boundary_edge_count, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::{Vertex, VertexId};
use brepkit_topology::wire::{OrientedEdge, Wire};

const ROOT: f64 = 37.0;
const WALL: f64 = 1.67;
const LEAN: f64 = 0.048;
const FLANK: f64 = 9.0;
/// How far the flank runs, and how long the part is.
const RUN: f64 = 6.0;
const LENGTH: f64 = 10.0;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Flank {
    Line,
    Arc,
    Spline,
}

type P2 = (f64, f64);

/// The flank's centre of bend.
fn bend() -> P2 {
    (-FLANK * LEAN.cos(), FLANK.mul_add(-LEAN.sin(), WALL))
}

/// The flank's point `s` along it from the wall's top.
fn flank_at(flank: Flank, s: f64) -> P2 {
    if flank == Flank::Line {
        return (-s * LEAN.sin(), s.mul_add(LEAN.cos(), WALL));
    }
    let (x, y) = bend();
    let a = LEAN + s / FLANK;
    (FLANK.mul_add(a.cos(), x), FLANK.mul_add(a.sin(), y))
}

fn root_at(x: f64) -> P2 {
    (x, ROOT.mul_add(ROOT, -x * x).sqrt() - ROOT)
}

/// The part, under the root and behind the wall, and its edge at the origin.
fn part(topo: &mut Topology, flank: Flank) -> (SolidId, EdgeId) {
    let p = |(x, y): P2| Point3::new(x, y, 0.0);
    let up = Vec3::new(0.0, 0.0, 1.0);
    let (top, far) = (flank_at(flank, RUN), root_at(10.0));
    let outline: Vec<P2> = vec![
        (0.0, 0.0),
        (0.0, WALL),
        top,
        (-12.0, top.1),
        (-12.0, -5.0),
        (10.0, -5.0),
        far,
    ];
    let corners: Vec<VertexId> = outline
        .iter()
        .map(|&at| topo.add_vertex(Vertex::new(p(at), 1e-7)))
        .collect();
    let n = corners.len();
    let edges = (0..n)
        .map(|k| {
            let (i, j) = (k, (k + 1) % n);
            let on = |at: P2| outline[i] == at || outline[j] == at;
            // The arcs run anticlockwise: up the flank, and back along the root.
            let (curve, back) = if on(far) && on((0.0, 0.0)) {
                let circle = Circle3D::new(p((0.0, -ROOT)), up, ROOT).unwrap();
                (EdgeCurve::Circle(circle), outline[i] != far)
            } else if on(top) && on((0.0, WALL)) {
                let curve = match flank {
                    Flank::Line => EdgeCurve::Line,
                    Flank::Arc => EdgeCurve::Circle(Circle3D::new(p(bend()), up, FLANK).unwrap()),
                    Flank::Spline => {
                        let half = 0.5 * RUN / FLANK;
                        let (x, y) = bend();
                        let out = FLANK / half.cos();
                        let (sin, cos) = (LEAN + half).sin_cos();
                        let middle = (out.mul_add(cos, x), out.mul_add(sin, y));
                        let spline = NurbsCurve::new(
                            2,
                            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                            vec![p((0.0, WALL)), p(middle), p(top)],
                            vec![1.0, half.cos(), 1.0],
                        );
                        EdgeCurve::NurbsCurve(spline.unwrap())
                    }
                };
                (curve, outline[i] == top)
            } else {
                (EdgeCurve::Line, false)
            };
            let (a, b) = if back { (j, i) } else { (i, j) };
            let edge = topo.add_edge(Edge::new(corners[a], corners[b], curve));
            OrientedEdge::new(edge, !back)
        })
        .collect();
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let face = topo.add_face(Face::new(
        wire,
        vec![],
        FaceSurface::Plane { normal: up, d: 0.0 },
    ));
    let solid = extrude(topo, face, up, LENGTH).unwrap();
    let edge = solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .find(|&e| {
            let e = topo.edge(e).unwrap();
            let ends = [e.start(), e.end()].map(|v| topo.vertex(v).unwrap().point());
            e.start() != e.end() && ends.iter().all(|q| q.x().hypot(q.y()) < 1e-9)
        })
        .unwrap();
    (solid, edge)
}

/// The area between the outline and a round of radius `r`.
fn section(flank: Flank, r: f64) -> f64 {
    const STEPS: u32 = 4000;
    // The centre lies on the circle round the root; along it, find where it
    // is `r` off the flank.
    let centre = |a: f64| -> P2 {
        let out = ROOT + r;
        (out * a.sin(), out.mul_add(a.cos(), -ROOT))
    };
    let off_flank = |(x, y): P2| {
        if flank == Flank::Line {
            x.mul_add(LEAN.cos(), (y - WALL) * LEAN.sin())
        } else {
            let (bx, by) = bend();
            (x - bx).hypot(y - by) - FLANK
        }
    };
    let (mut low, mut high) = (0.0, 0.5);
    for _ in 0..80 {
        let mid = 0.5 * (low + high);
        if off_flank(centre(mid)) < r {
            low = mid;
        } else {
            high = mid;
        }
    }
    let (x, y) = centre(low);
    // Where it touches each, as angles about its own centre.
    let on_root = (-ROOT - y).atan2(-x);
    let on_flank = if flank == Flank::Line {
        LEAN - std::f64::consts::PI
    } else {
        let (bx, by) = bend();
        (by - y).atan2(bx - x)
    };
    let on_flank = if on_flank > 0.0 {
        on_flank - std::f64::consts::TAU
    } else {
        on_flank
    };
    let touch = (r.mul_add(on_flank.cos(), x), r.mul_add(on_flank.sin(), y));
    let run = if flank == Flank::Line {
        (touch.1 - WALL) / LEAN.cos()
    } else {
        let (bx, by) = bend();
        ((touch.1 - by).atan2(touch.0 - bx) - LEAN) * FLANK
    };
    assert!(run > 0.0 && run < RUN, "the round touches the flank");
    let mut outline = vec![(0.0, 0.0)];
    for k in 0..=STEPS {
        let s = f64::from(k) / f64::from(STEPS);
        outline.push(flank_at(flank, run * s));
    }
    for k in 0..=STEPS {
        let s = f64::from(k) / f64::from(STEPS);
        let a = (on_root - on_flank).mul_add(s, on_flank);
        outline.push((r.mul_add(a.cos(), x), r.mul_add(a.sin(), y)));
    }
    let from = r.mul_add(on_root.cos(), x);
    for k in 0..STEPS {
        outline.push(root_at(from * (1.0 - f64::from(k) / f64::from(STEPS))));
    }
    let n = outline.len();
    let twice: f64 = (0..n)
        .map(|k| {
            let (a, b) = (outline[k], outline[(k + 1) % n]);
            a.0.mul_add(b.1, -b.0 * a.1)
        })
        .sum();
    0.5 * twice.abs()
}

fn check(flank: Flank, r: f64, place: &Mat4) {
    let case = format!("{flank:?}, r {r}");
    let mut topo = Topology::new();
    let (solid, edge) = part(&mut topo, flank);
    transform_solid(&mut topo, solid, place).unwrap();
    let before = solid_volume(&topo, solid, 1e-4).unwrap();
    let faces = solid_faces(&topo, solid).unwrap().len();
    let result = fillet_v2(&mut topo, solid, &[edge], r).unwrap();
    assert!(result.failed.is_empty(), "{case}");
    let report = validate_solid(&topo, result.solid).unwrap();
    assert!(report.is_valid(), "{case}: {:?}", report.issues);
    let mesh = tessellate_solid(&topo, result.solid, 0.01).unwrap();
    assert_eq!(boundary_edge_count(&mesh), 0, "{case}: the mesh");
    // The round takes the wall's place.
    assert_eq!(solid_faces(&topo, result.solid).unwrap().len(), faces);
    let change = solid_volume(&topo, result.solid, 1e-4).unwrap() - before;
    let want = section(flank, r) * LENGTH;
    assert!(
        (change - want).abs() < 1e-5 * want,
        "{case}: {change}, not {want}"
    );
}

#[test]
fn a_round_wider_than_the_wall_touches_the_flank() {
    for flank in [Flank::Line, Flank::Arc, Flank::Spline] {
        for r in [2.0, 3.0] {
            check(flank, r, &Mat4::identity());
        }
    }
}

#[test]
fn a_round_over_a_low_wall_turned_and_mirrored() {
    let turned = Mat4::translation(3.0, -7.0, 11.0) * Mat4::rotation_x(0.7) * Mat4::rotation_z(1.9);
    let mirrored = turned * Mat4::scale(1.0, 1.0, -1.0);
    for flank in [Flank::Line, Flank::Arc, Flank::Spline] {
        for place in [turned, mirrored] {
            check(flank, 2.0, &place);
        }
    }
}
