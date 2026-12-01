//! A walked round meeting another round at a corner whose third edge is
//! left sharp, past the other round's strip.
//!
//! A flat cut into a tapered peg's end leaves a lobe whose inner face `F`
//! meets the end face `E` square and the peg's wall at an acute angle. Its
//! outline on `F` is rounded: a straight round along `F`'s edge with `E` (a
//! cylinder) and a walked round along its edges with the wall. The wall
//! leans in over `F`, so the walked round's section at the corner stops
//! short of `E` on the wall: it reaches farther along `E` than the straight
//! round's strip. It is carried on to the ball whose contact on the wall
//! lies on `E`, the ball resting on the wall along the wall's normal there,
//! and on past `E`; the straight round ends on it along a crease, and `E`
//! is notched along the curve where the walked round meets it. Before this,
//! both rounds ran to the corner and a patch closed the gap, the straight
//! round's contact on `E` running past `E`'s rim (`E`'s loop crossing
//! itself), and the fillet was refused.
//!
//! Each result is held against the rounds' rolling balls, taken off the
//! lobe as read: the part a ball of the radius rolling on `F` and on `E`,
//! or on `F` and on the wall, cannot reach, the walked rounds cut off at the
//! lobe's foot. Its volume is read by sampling that solid.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]

use std::path::Path;

use brepkit_check::validate::{CheckId, Severity, ValidateOptions, validate_solid as check_solid};
use brepkit_io::step::reader::read_step;
use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::mirror::mirror;
use brepkit_operations::primitives::make_cylinder;
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeId;
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::face::FaceSurface;
use brepkit_topology::solid::SolidId;

fn load(topo: &mut Topology, name: &str) -> SolidId {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name);
    read_step(&std::fs::read_to_string(path).unwrap(), topo).unwrap()[0]
}

/// The edge of `solid` passing nearest `p`, within `within` of it.
fn edge_near(topo: &Topology, solid: SolidId, p: Point3, within: f64) -> EdgeId {
    let off = |e: EdgeId| {
        let edge = topo.edge(e).unwrap();
        let (a, b) = (
            topo.vertex(edge.start()).unwrap().point(),
            topo.vertex(edge.end()).unwrap().point(),
        );
        let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
        (0..=20_000)
            .map(|k| {
                let t = (t1 - t0).mul_add(f64::from(k) / 20_000.0, t0);
                (edge.curve().evaluate_with_endpoints(t, a, b) - p).length()
            })
            .fold(f64::MAX, f64::min)
    };
    let edges = solid_edges(topo, solid).unwrap();
    let best = edges
        .iter()
        .copied()
        .min_by(|&a, &b| off(a).total_cmp(&off(b)))
        .unwrap();
    assert!(off(best) < within, "no edge through {p:?}: {}", off(best));
    best
}

/// The mesh edges not shared by exactly two triangles, the mesh's points
/// welded at 1e-5, as a consumer would.
fn welded_bad_edges(topo: &Topology, solid: SolidId, deflection: f64) -> usize {
    let (mesh, _) = brepkit_operations::tessellate::tessellate_solid_grouped_with_tolerance(
        topo, solid, deflection, 0.5,
    )
    .unwrap();
    #[allow(clippy::cast_possible_truncation)]
    let key = |p: Point3| {
        (
            (p.x() * 1e5).round() as i64,
            (p.y() * 1e5).round() as i64,
            (p.z() * 1e5).round() as i64,
        )
    };
    let mut weld = std::collections::HashMap::new();
    let ids: Vec<usize> = mesh
        .positions
        .iter()
        .map(|&p| {
            let n = weld.len();
            *weld.entry(key(p)).or_insert(n)
        })
        .collect();
    let mut uses = std::collections::HashMap::new();
    for t in mesh.indices.chunks_exact(3) {
        for (i, j) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let (a, b) = (ids[i as usize], ids[j as usize]);
            if a != b {
                *uses.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
    }
    uses.values().filter(|&&n| n != 2).count()
}

/// How many times the plane face's wires cross themselves, each edge
/// sampled in the plane.
fn self_crossings(topo: &Topology, solid: SolidId) -> usize {
    let mut hits = 0;
    for face_id in solid_faces(topo, solid).unwrap() {
        let face = topo.face(face_id).unwrap();
        let FaceSurface::Plane { normal, .. } = face.surface() else {
            continue;
        };
        let across = if normal.x().abs() < 0.9 {
            Vec3::new(1.0, 0.0, 0.0)
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        };
        let u = normal.cross(across).normalize().unwrap();
        let v = normal.cross(u);
        for wire in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            let mut poly: Vec<(f64, f64)> = Vec::new();
            for oe in topo.wire(wire).unwrap().edges() {
                let edge = topo.edge(oe.edge()).unwrap();
                let a = topo.vertex(edge.start()).unwrap().point();
                let b = topo.vertex(edge.end()).unwrap().point();
                let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
                for k in 0..32 {
                    let f = f64::from(k) / 32.0;
                    let f = if oe.is_forward() { f } else { 1.0 - f };
                    let p = edge
                        .curve()
                        .evaluate_with_endpoints((t1 - t0).mul_add(f, t0), a, b);
                    let p = Vec3::new(p.x(), p.y(), p.z());
                    poly.push((p.dot(u), p.dot(v)));
                }
            }
            let n = poly.len();
            let side = |a: (f64, f64), b: (f64, f64), c: (f64, f64)| {
                (b.0 - a.0).mul_add(c.1 - a.1, -((b.1 - a.1) * (c.0 - a.0)))
            };
            for i in 0..n {
                for j in i + 2..n {
                    if i == 0 && j == n - 1 {
                        continue;
                    }
                    let (a, b, c, d) = (poly[i], poly[(i + 1) % n], poly[j], poly[(j + 1) % n]);
                    // Strictly on either side: samples of one straight
                    // edge lie on a line, within rounding.
                    let ab = (b.0 - a.0).hypot(b.1 - a.1);
                    let cd = (d.0 - c.0).hypot(d.1 - c.1);
                    let eps = 1e-9 * ab.max(cd).powi(2).max(1e-300);
                    let apart = |x: f64, y: f64| (x > eps && y < -eps) || (x < -eps && y > eps);
                    if apart(side(a, b, c), side(a, b, d)) && apart(side(c, d, a), side(c, d, b)) {
                        hits += 1;
                    }
                }
            }
        }
    }
    hits
}

// The lobe as read: `F` the plane x = 4.5 (the lobe on x > 4.5), `E` the
// plane y = 30 (the lobe below it), the wall a cone about y with its apex
// at y = APEX and a half-angle of 10 degrees, the lobe's foot at y = 20.
const APEX: f64 = 90.891_022_745_400_85;
const FX: f64 = 4.5;
const EY: f64 = 30.0;
const FOOT: f64 = 20.0;

/// The wall's radius at height `y`.
fn rho(y: f64) -> f64 {
    (APEX - y) * 10.0_f64.to_radians().tan()
}

/// Whether `p` lies in the lobe.
fn in_lobe(p: Point3) -> bool {
    p.x() > FX && p.y() < EY && p.y() > FOOT && p.x().hypot(p.z()) < rho(p.y())
}

/// Whether `p` lies past the straight round's ball, in its corner.
fn past_straight(p: Point3, r: f64) -> bool {
    let (u, v) = (p.x() - FX, EY - p.y());
    u < r && v < r && (r - u).hypot(r - v) > r
}

/// The walked round's ball centre at height `y`, on the side `sign` of z:
/// a radius from `F` and from the wall.
fn centre(y: f64, r: f64, sign: f64) -> Option<Point3> {
    let rc = rho(y) - r / 10.0_f64.to_radians().cos();
    let x = FX + r;
    let zz = rc.mul_add(rc, -(x * x));
    (zz > 0.0).then(|| Point3::new(x, y, sign * zz.sqrt()))
}

/// Whether `p` lies past the walked round's ball on side `sign`, in its
/// corner: past the ball it is nearest, between that ball's contacts.
fn past_walked(p: Point3, r: f64, sign: f64) -> bool {
    let v = |q: Point3| Vec3::new(q.x(), q.y(), q.z());
    let (mut y, h) = (p.y(), 1e-6);
    for _ in 0..30 {
        let (Some(c), Some(up), Some(down)) = (
            centre(y, r, sign),
            centre(y + h, r, sign),
            centre(y - h, r, sign),
        ) else {
            return false;
        };
        let d1 = (v(up) - v(down)) * (0.5 / h);
        let d2 = (v(up) - v(c) * 2.0 + v(down)) * (1.0 / (h * h));
        let w = p - c;
        let step = -w.dot(d1) / (w.dot(d2) - d1.dot(d1));
        y += step;
        if step.abs() < 1e-13 {
            break;
        }
    }
    let Some(c) = centre(y, r, sign) else {
        return false;
    };
    let w = p - c;
    let to_f = Vec3::new(-1.0, 0.0, 0.0);
    let (sin, cos) = 10.0_f64.to_radians().sin_cos();
    let radial = Vec3::new(c.x(), 0.0, c.z()).normalize().unwrap();
    let to_wall = radial * cos + Vec3::new(0.0, sin, 0.0);
    // `w` in the frame of the two contact directions.
    let g = to_f.dot(to_wall);
    let (a, b) = (w.dot(to_f), w.dot(to_wall));
    let det = g.mul_add(-g, 1.0);
    let (l, m) = ((a - b * g) / det, (b - a * g) / det);
    l > 0.0 && m > 0.0 && w.length() > r
}

fn taken(p: Point3, r: f64) -> bool {
    in_lobe(p) && (past_straight(p, r) || past_walked(p, r, 1.0) || past_walked(p, r, -1.0))
}

/// A small xorshift generator, for samples the same at each run.
struct Samples(u64);

impl Samples {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1_u64 << 53) as f64
    }
}

/// The volume the rolling balls take off the lobe, by jittered samples
/// over the straight round's corner, then over a band along each walked
/// round's edge less that corner.
fn volume_taken(r: f64) -> f64 {
    const ACROSS: usize = 40;
    const ALONG: usize = 250;
    let mut samples = Samples(0x9e37_79b9_7f4a_7c15);
    let zb = 11.0;
    let cell = (r / ACROSS as f64) * (r / ACROSS as f64) * (2.0 * zb / ALONG as f64);
    let mut total = 0.0;
    for i in 0..ACROSS {
        for j in 0..ACROSS {
            for k in 0..ALONG {
                let p = Point3::new(
                    FX + r * (i as f64 + samples.next()) / ACROSS as f64,
                    EY - r * (j as f64 + samples.next()) / ACROSS as f64,
                    2.0 * zb * (k as f64 + samples.next()) / ALONG as f64 - zb,
                );
                if taken(p, r) {
                    total += cell;
                }
            }
        }
    }
    let span = 4.5 * r;
    let cell = (EY - FOOT) / ALONG as f64 * (3.0 * r / ACROSS as f64) * (span / ACROSS as f64);
    for sign in [1.0, -1.0] {
        for j in 0..ALONG {
            for i in 0..ACROSS {
                for k in 0..ACROSS {
                    let y = (EY - FOOT).mul_add((j as f64 + samples.next()) / ALONG as f64, FOOT);
                    let edge = rho(y).mul_add(rho(y), -(FX * FX)).sqrt();
                    let p = Point3::new(
                        (3.0 * r).mul_add((i as f64 + samples.next()) / ACROSS as f64, FX),
                        y,
                        sign * span
                            .mul_add((k as f64 + samples.next()) / ACROSS as f64, edge - 4.0 * r),
                    );
                    let in_corner = p.x() <= FX + r && p.y() >= EY - r && p.z().abs() <= zb;
                    if !in_corner && taken(p, r) {
                        total += cell;
                    }
                }
            }
        }
    }
    total
}

/// The lobe's three edges the rounds run along: with `E`, then with the
/// wall on either side.
fn picks() -> [Point3; 3] {
    [
        Point3::new(4.5, 30.0, 0.0),
        Point3::new(4.5, 25.001_192_399_121_788, -10.711_280_128_285_926),
        Point3::new(4.5, 25.001_192_399_121_784, 10.711_280_128_285_923),
    ]
}

/// The part as read (pose 0), turned, tilted or mirrored through a slanted
/// plane, with `points` taken along.
fn posed(topo: &mut Topology, solid: SolidId, points: &mut [Point3], pose: usize) -> SolidId {
    let matrix = match pose {
        0 => return solid,
        1 => Mat4::translation(3.0, -7.0, 2.0) * Mat4::rotation_z(0.7) * Mat4::rotation_x(-1.1),
        2 => Mat4::rotation_y(0.37) * Mat4::rotation_x(0.21) * Mat4::rotation_z(-0.13),
        _ => {
            let (at, n) = (
                Point3::new(0.3, -0.2, 0.1),
                Vec3::new(1.0, 0.4, -0.3).normalize().unwrap(),
            );
            for p in points.iter_mut() {
                *p = *p - n * (2.0 * (*p - at).dot(n));
            }
            return mirror(topo, solid, at, n).unwrap();
        }
    };
    transform_solid(topo, solid, &matrix).unwrap();
    for p in points.iter_mut() {
        *p = matrix.mul_point(*p);
    }
    solid
}

/// Rounds the lobe's outline at `r` in `pose` and checks the result: whole,
/// closed, no face wound against its surface, no loop crossing itself, and
/// the volume the rolling balls take off within `2e-3` of it.
fn rounds_the_lobe(r: f64, pose: usize, taken_volume: f64) {
    let mut topo = Topology::new();
    let peg = load(&mut topo, "peg_flat_corner_rounds.step");
    let mut points = picks();
    let peg = posed(&mut topo, peg, &mut points, pose);
    let before = brepkit_check::properties::exact_solid_volume(&topo, peg)
        .unwrap()
        .unwrap();
    let picks = points.map(|p| edge_near(&topo, peg, p, 0.05));
    let result = fillet_v2(&mut topo, peg, &picks, r).unwrap();
    assert!(
        result.failed.is_empty(),
        "r {r} pose {pose}: {:?}",
        result.failed
    );
    let report = validate_solid(&topo, result.solid).unwrap();
    assert!(report.is_valid(), "r {r} pose {pose}: {:?}", report.issues);
    let checked = check_solid(&topo, result.solid, &ValidateOptions::default()).unwrap();
    let faults: Vec<_> = checked
        .issues
        .iter()
        .filter(|issue| {
            issue.severity == Severity::Error
                || matches!(
                    issue.check,
                    CheckId::FaceOrientationConsistency | CheckId::SolidFacesOverlap
                )
        })
        .collect();
    assert!(faults.is_empty(), "r {r} pose {pose}: {faults:?}");
    assert_eq!(
        self_crossings(&topo, result.solid),
        0,
        "r {r} pose {pose}: a loop crosses itself"
    );
    // The part's thirteen faces and the three rounds: no corner patches.
    assert_eq!(solid_faces(&topo, result.solid).unwrap().len(), 16);
    for deflection in [0.5, 0.05] {
        let bad = welded_bad_edges(&topo, result.solid, deflection);
        assert_eq!(
            bad, 0,
            "r {r} pose {pose}: {bad} mesh edges not shared by two triangles at {deflection}"
        );
    }
    let after = brepkit_check::properties::exact_solid_volume(&topo, result.solid)
        .unwrap()
        .unwrap();
    let removed = before - after;
    assert!(
        (removed - taken_volume).abs() < 2e-3 * taken_volume,
        "r {r} pose {pose}: took off {removed}, the balls {taken_volume}"
    );
}

#[test]
fn a_walked_round_runs_on_to_the_end_face_past_the_straight_round() {
    let taken_volume = volume_taken(1.0);
    for pose in 0..4 {
        rounds_the_lobe(1.0, pose, taken_volume);
    }
}

#[test]
fn rounds_of_other_radii_run_on_to_the_end_face() {
    for r in [0.5, 1.6, 2.5] {
        rounds_the_lobe(r, 0, volume_taken(r));
    }
}

/// Where the corner the walked round is carried on to is not met so (the
/// end face has a hole, which the meeting does not read), the fillet is
/// made as it was without the carry: here refused, the part kept whole.
#[test]
fn a_corner_not_met_after_the_carry_is_made_as_before() {
    let mut topo = Topology::new();
    let peg = load(&mut topo, "peg_flat_corner_rounds.step");
    let drill = make_cylinder(&mut topo, 0.6, 4.0).unwrap();
    transform_solid(
        &mut topo,
        drill,
        &(Mat4::translation(7.8, 27.0, 0.0) * Mat4::rotation_x(-std::f64::consts::FRAC_PI_2)),
    )
    .unwrap();
    let holed = boolean(&mut topo, BooleanOp::Cut, peg, drill).unwrap();
    let picks = picks().map(|p| edge_near(&topo, holed, p, 0.05));
    let result = fillet_v2(&mut topo, holed, &picks, 1.0).unwrap();
    assert_eq!(result.solid, holed);
    assert_eq!(result.failed.len(), 3, "{:?}", result.failed);
}
