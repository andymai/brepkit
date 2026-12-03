//! A round of a boss's rim, where the boss's wall near each end of the rim
//! is lower than the radius.
//!
//! A boss stands on the side of a tapered peg, its axis square to the peg's.
//! Its plane cap is a disc with a bore, and its cylinder wall runs from the
//! cap's rim into the peg. Near the peg's collar the wall meets the peg less
//! than the radius from the cap, on a concave edge `E`. The rim, which ends
//! at the collar, is rounded at r = 1: a torus where the wall is high enough,
//! and near each end a band of the balls that touch the cap and roll over
//! `E`. Each band ends on a plane section of the ball whose centre is over
//! the rim's end, and the rim past that section stays sharp.
//!
//! Each result is held against the volume of the material the balls take
//! off: the torus's part by its section turned about the axis, and each
//! band's part by its sections swept along the band, out to the wall.
//!
//! The file's `E` lies up to 6.4e-4 inside the wall, and no face covers the
//! strip between them. The measure sums a solid's faces about the centre of
//! its box, so along the bands it also reads the strip's flux about that
//! point, and the expected volume takes that flux in. Near the torus `E` is
//! 3.4e-5 inside the wall, so the last ball that touches it turns its section
//! off the torus's meridian, where the band starts: the wedge between them
//! bounds the difference there.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::f64::consts::{FRAC_PI_4, PI, TAU};
use std::path::Path;

use brepkit_check::validate::{
    CheckId, EntityRef, Severity, ValidateOptions, validate_solid as check_solid,
};
use brepkit_io::step::reader::read_step;
use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::primitives::make_box;
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{EdgeCurve, EdgeId};
use brepkit_topology::explorer::{face_vertices, solid_edges, solid_faces};
use brepkit_topology::face::FaceSurface;
use brepkit_topology::solid::SolidId;

/// The boss's axis runs along x through this y (and z = 0).
const AXIS_Y: f64 = -25.000_000_372_52;
/// The cap's plane, x = `CAP_X`, its outward side toward -x.
const CAP_X: f64 = -7.0;
/// The boss's wall radius.
const WALL: f64 = 5.05;
/// The round's radius.
const RADIUS: f64 = 1.0;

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

/// The edge of `solid` between `a` and `b`.
fn edge_between(topo: &Topology, solid: SolidId, a: Point3, b: Point3) -> EdgeId {
    let at = |v, p: Point3| (topo.vertex(v).unwrap().point() - p).length() < 1e-9;
    solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .find(|&e| {
            let edge = topo.edge(e).unwrap();
            (at(edge.start(), a) && at(edge.end(), b)) || (at(edge.start(), b) && at(edge.end(), a))
        })
        .unwrap()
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

/// How many times the plane faces' wires cross themselves, each edge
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

/// The angle of `p` round the boss's axis, from -y toward the side `sign`
/// of z.
fn angle(p: Point3, sign: f64) -> f64 {
    (p.z() * sign).atan2(AXIS_Y - p.y())
}

/// A concave edge `E` where the boss's wall meets the peg, as the file gives
/// it, on the side `sign` of z.
struct Foot {
    curve: EdgeCurve,
    ends: (Point3, Point3),
    span: (f64, f64),
    sign: f64,
}

/// A ball's section across a band: its plane through the ball's centre,
/// spanned by the cap's normal and the way to the ball's contact on `E`,
/// and the part of it the ball takes off, from the cap's corner out to the
/// wall.
struct Section {
    centre: Point3,
    /// The plane's normal.
    normal: Vec3,
    area: f64,
    centroid: Point3,
    /// The part's first moment about the line through the centre along
    /// the cap's normal.
    moment: f64,
}

impl Foot {
    fn read(topo: &Topology, solid: SolidId, sign: f64) -> Self {
        let edge = edge_between(
            topo,
            solid,
            Point3::new(-4.0, -26.279_218_004_65, 4.885_294_489_554 * sign),
            Point3::new(-6.461_230_244_676, -30.0, 0.708_874_971_55 * sign),
        );
        let edge = topo.edge(edge).unwrap();
        let ends = (
            topo.vertex(edge.start()).unwrap().point(),
            topo.vertex(edge.end()).unwrap().point(),
        );
        Self {
            curve: edge.curve().clone(),
            ends,
            span: edge.curve().domain_with_endpoints(ends.0, ends.1),
            sign,
        }
    }

    /// The edge's point a fraction `s` from its start.
    fn at(&self, s: f64) -> Point3 {
        let t = (self.span.1 - self.span.0).mul_add(s, self.span.0);
        self.curve
            .evaluate_with_endpoints(t, self.ends.0, self.ends.1)
    }

    /// The fraction along the edge where `f` changes sign, the edge's one
    /// crossing.
    fn crossing(&self, f: impl Fn(Point3) -> f64) -> f64 {
        let count = 4000;
        let s = |k: u32| f64::from(k) / f64::from(count);
        let k = (0..count)
            .find(|&k| (f(self.at(s(k))) > 0.0) != (f(self.at(s(k + 1))) > 0.0))
            .unwrap();
        let (mut lo, mut hi) = (s(k), s(k + 1));
        let low_side = f(self.at(lo)) > 0.0;
        for _ in 0..100 {
            let mid = 0.5 * (lo + hi);
            if (f(self.at(mid)) > 0.0) == low_side {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }

    /// The point of the edge nearest `p`.
    fn nearest(&self, p: Point3) -> Point3 {
        let count = 400;
        let dist = |s: f64| (self.at(s) - p).length();
        let step = 1.0 / f64::from(count);
        let k = (0..=count)
            .min_by(|&a, &b| dist(f64::from(a) * step).total_cmp(&dist(f64::from(b) * step)))
            .unwrap();
        let mid = f64::from(k) * step;
        let (mut lo, mut hi) = ((mid - step).max(0.0), (mid + step).min(1.0));
        let ratio = 0.5 * (5f64.sqrt() - 1.0);
        for _ in 0..60 {
            let a = (hi - lo).mul_add(-ratio, hi);
            let b = (hi - lo).mul_add(ratio, lo);
            if dist(a) < dist(b) {
                hi = b;
            } else {
                lo = a;
            }
        }
        // The sections' turn is read off their contacts by differences, so
        // each foot is taken on to where `p` lies square to the edge.
        let point = |t: f64| {
            self.curve
                .evaluate_with_endpoints(t, self.ends.0, self.ends.1)
        };
        let mut t = (self.span.1 - self.span.0).mul_add(0.5 * (lo + hi), self.span.0);
        let dt = 1e-6 * (self.span.1 - self.span.0);
        for _ in 0..30 {
            let d = (point(t + dt) - point(t - dt)) * (0.5 / dt);
            t -= (point(t) - p).dot(d) / d.dot(d);
        }
        point(t)
    }

    /// The ball at `angle` round the axis that touches the cap and the
    /// edge: its centre, and where it touches the edge.
    fn ball(&self, angle: f64) -> (Point3, Point3) {
        let centre = |rho: f64| {
            Point3::new(
                CAP_X + RADIUS,
                rho.mul_add(-angle.cos(), AXIS_Y),
                rho * angle.sin() * self.sign,
            )
        };
        let (mut lo, mut hi) = (WALL - RADIUS, WALL);
        for _ in 0..60 {
            let rho = 0.5 * (lo + hi);
            let c = centre(rho);
            if (self.nearest(c) - c).length() > RADIUS {
                lo = rho;
            } else {
                hi = rho;
            }
        }
        let c = centre(0.5 * (lo + hi));
        (c, self.nearest(c))
    }

    /// The section of the ball at `angle`. In the plane, with `a` along the
    /// way to the contact and `b` along the cap's normal from the centre,
    /// the part taken off is the cap's corner less the ball's quarter disc
    /// down to the contact `(a_e, b_e)`, and the strip out from there to
    /// the wall, from the contact's height up to the cap.
    fn section(&self, angle: f64) -> Section {
        let up = Vec3::new(-1.0, 0.0, 0.0);
        let (centre, contact) = self.ball(angle);
        let rel = contact - centre;
        let b_e = rel.dot(up);
        let a_e = (rel - up * b_e).length();
        let across = (rel - up * b_e).normalize().unwrap();
        let (oy, oz) = (centre.y() - AXIS_Y, centre.z());
        let reach = oy.mul_add(across.y(), oz * across.z());
        let a_wall = -reach
            + reach
                .mul_add(reach, WALL.mul_add(WALL, -oy.mul_add(oy, oz * oz)))
                .sqrt();
        let r = RADIUS;
        let strip = (a_wall - a_e) * (r - b_e);
        let area = r.mul_add(a_e, -0.5 * a_e * b_e) - 0.5 * r * r * (a_e / r).asin() + strip;
        let moment_a =
            0.5 * r * a_e * a_e + (b_e.powi(3) - r.powi(3)) / 3.0 + strip * 0.5 * (a_e + a_wall);
        let moment_b = a_e.powi(3) / 6.0 + strip * 0.5 * (r + b_e);
        Section {
            centre,
            normal: up.cross(across),
            area,
            centroid: centre + across * (moment_a / area) + up * (moment_b / area),
            moment: moment_a,
        }
    }

    /// Where the edge is a radius below the cap: the torus meets it there.
    fn meet(&self) -> f64 {
        self.crossing(|p| p.x() - CAP_X - RADIUS)
    }

    /// The volume the band's sections sweep from `from` to `to` round the
    /// axis: each section's area times the speed of its centroid across
    /// its plane.
    fn band_volume(&self, from: f64, to: f64) -> f64 {
        let (n, h) = (100, 1e-4);
        let mut total = 0.0;
        for k in 0..=n {
            let angle = (to - from).mul_add(f64::from(k) / f64::from(n), from);
            let at = self.section(angle);
            let (plus, minus) = (self.section(angle + h), self.section(angle - h));
            let turn = (plus.normal - minus.normal) * (0.5 / h);
            let travel = (plus.centre - minus.centre) * (0.5 / h);
            let speed = at.normal.dot(travel) + turn.dot(at.centre - at.centroid);
            let weight = if k == 0 || k == n {
                1.0
            } else if k % 2 == 1 {
                4.0
            } else {
                2.0
            };
            total += weight * at.area * speed;
        }
        (total * (to - from) / (3.0 * f64::from(n))).abs()
    }

    /// The strip between the edge and the wall, from the fraction `from`
    /// to `to` along the edge, as pieces: each piece's middle, and its
    /// area along its normal away from the cap.
    fn gap(&self, from: f64, to: f64) -> Vec<(Point3, Vec3)> {
        let count = 20_000u32;
        let mut pieces = Vec::new();
        let mut last = self.at(from);
        for k in 1..=count {
            let p = self.at((to - from).mul_add(f64::from(k) / f64::from(count), from));
            let m = last + (p - last) * 0.5;
            let radial = Vec3::new(0.0, m.y() - AXIS_Y, m.z());
            let out = radial.normalize().unwrap();
            let width = WALL - radial.length();
            let mut along = (p - last).cross(out) * width;
            if along.x() < 0.0 {
                along = -along;
            }
            pieces.push((m + out * (0.5 * width), along));
            last = p;
        }
        pieces
    }
}

/// The material the round takes off the boss as read, and how far the
/// file's `E` lets the measured volume stray from it.
struct Taken {
    volume: f64,
    /// Twice the wedge at the meet, one for each band.
    wedges: f64,
    /// The strips between `E` and the wall along the bands.
    gaps: Vec<(Point3, Vec3)>,
}

impl Taken {
    /// The volume the measure reads as taken off, summing about `about`
    /// in the part as read.
    fn measured_about(&self, about: Point3) -> f64 {
        let flux: f64 = self
            .gaps
            .iter()
            .map(|&(m, along)| (m - about).dot(along))
            .sum();
        self.volume - flux / 3.0
    }
}

fn volume_taken(topo: &Topology, solid: SolidId) -> Taken {
    let rim_end = angle(
        Point3::new(CAP_X, -30.004_738_431_88, 0.674_608_743_82),
        1.0,
    );
    let mut taken = Taken {
        volume: 0.0,
        wedges: 0.0,
        gaps: Vec::new(),
    };
    let mut torus_span = TAU;
    for sign in [1.0, -1.0] {
        let foot = Foot::read(topo, solid, sign);
        let meet_at = foot.meet();
        let meet = angle(foot.at(meet_at), sign);
        torus_span -= meet;
        taken.volume += foot.band_volume(rim_end, meet);
        // The last ball's section, turned off the torus's meridian about
        // the line through its centre along the cap's normal.
        let last = foot.section(meet);
        let radial = Vec3::new(0.0, last.centre.y() - AXIS_Y, last.centre.z())
            .normalize()
            .unwrap();
        let turn = last.normal.dot(radial).abs().asin();
        taken.wedges += turn * last.moment;
        let end_contact = foot.ball(rim_end).1;
        let end_at = foot.crossing(|p| angle(p, sign) - angle(end_contact, sign));
        taken.gaps.extend(foot.gap(end_at, meet_at));
    }
    // The torus's section is the square at the corner less its quarter
    // disc; its centroid is (10 - 3π) / (12 - 3π) of a radius in from the
    // corner.
    let area = RADIUS * RADIUS * (1.0 - FRAC_PI_4);
    let inset = RADIUS * 3.0f64.mul_add(-PI, 10.0) / 3.0f64.mul_add(-PI, 12.0);
    taken.volume += area * (WALL - inset) * torus_span;
    taken
}

/// The rim's pick, on the boss's rim at the top.
fn pick() -> Point3 {
    Point3::new(CAP_X, -19.950_000_372_529, 0.0)
}

/// The part as read (pose 0), turned, tilted or mirrored through a slanted
/// plane, with `point` taken along.
fn posed(topo: &mut Topology, solid: SolidId, point: &mut Point3, pose: usize) -> SolidId {
    let matrix = match pose {
        0 => return solid,
        1 => Mat4::translation(3.0, -7.0, 2.0) * Mat4::rotation_z(0.7) * Mat4::rotation_x(-1.1),
        2 => Mat4::rotation_y(0.37) * Mat4::rotation_x(0.21) * Mat4::rotation_z(-0.13),
        _ => {
            let (at, n) = (
                Point3::new(0.3, -0.2, 0.1),
                Vec3::new(1.0, 0.4, -0.3).normalize().unwrap(),
            );
            *point = *point - n * (2.0 * (*point - at).dot(n));
            return mirror(topo, solid, at, n).unwrap();
        }
    };
    transform_solid(topo, solid, &matrix).unwrap();
    *point = matrix.mul_point(*point);
    solid
}

/// `p` in pose `pose` taken back to the part as read.
fn unposed(p: Point3, pose: usize) -> Point3 {
    match pose {
        0 => p,
        1 => (Mat4::translation(3.0, -7.0, 2.0) * Mat4::rotation_z(0.7) * Mat4::rotation_x(-1.1))
            .inverse()
            .unwrap()
            .mul_point(p),
        2 => (Mat4::rotation_y(0.37) * Mat4::rotation_x(0.21) * Mat4::rotation_z(-0.13))
            .inverse()
            .unwrap()
            .mul_point(p),
        _ => {
            let (at, n) = (
                Point3::new(0.3, -0.2, 0.1),
                Vec3::new(1.0, 0.4, -0.3).normalize().unwrap(),
            );
            p - n * (2.0 * (p - at).dot(n))
        }
    }
}

/// The centre of the box round `solid`'s vertices.
fn box_centre(topo: &Topology, solid: SolidId) -> Point3 {
    let mut lo = Point3::new(f64::MAX, f64::MAX, f64::MAX);
    let mut hi = Point3::new(f64::MIN, f64::MIN, f64::MIN);
    for e in solid_edges(topo, solid).unwrap() {
        let edge = topo.edge(e).unwrap();
        for v in [edge.start(), edge.end()] {
            let p = topo.vertex(v).unwrap().point();
            lo = Point3::new(lo.x().min(p.x()), lo.y().min(p.y()), lo.z().min(p.z()));
            hi = Point3::new(hi.x().max(p.x()), hi.y().max(p.y()), hi.z().max(p.z()));
        }
    }
    lo + (hi - lo) * 0.5
}

/// The surfaces of the faces of `solid` that the check reads as wound
/// against their surfaces.
fn read_as_wound(topo: &Topology, solid: SolidId) -> Vec<String> {
    check_solid(topo, solid, &ValidateOptions::default())
        .unwrap()
        .issues
        .iter()
        .filter(|issue| issue.check == CheckId::FaceOrientationConsistency)
        .filter_map(|issue| match issue.entity {
            EntityRef::Face(face) => Some(format!("{:?}", topo.face(face).unwrap().surface())),
            _ => None,
        })
        .collect()
}

/// Rounds the rim in `pose` and checks the result: whole, closed, no face
/// wound against its surface, no loop crossing itself, and the volume taken
/// off as `taken` gives it.
fn rounds_the_rim(pose: usize, taken: &Taken) {
    let mut topo = Topology::new();
    let peg = load(&mut topo, "peg_boss_rim_tab.step");
    let mut point = pick();
    let peg = posed(&mut topo, peg, &mut point, pose);
    // The check reads the peg's cone, which wraps round the peg, as wound
    // against its surface in the part as read; the round leaves that face
    // as it was.
    let wound_before = read_as_wound(&topo, peg);
    let before = solid_volume(&topo, peg, 0.01).unwrap();
    let about = box_centre(&topo, peg);
    let rim = edge_near(&topo, peg, point, 0.05);
    let result = fillet_v2(&mut topo, peg, &[rim], RADIUS).unwrap();
    assert!(result.failed.is_empty(), "pose {pose}: {:?}", result.failed);
    let report = validate_solid(&topo, result.solid).unwrap();
    assert!(report.is_valid(), "pose {pose}: {:?}", report.issues);
    let checked = check_solid(&topo, result.solid, &ValidateOptions::default()).unwrap();
    let faults: Vec<_> = checked
        .issues
        .iter()
        .filter(|issue| match (issue.check, issue.entity) {
            (CheckId::FaceOrientationConsistency, EntityRef::Face(face)) => {
                !wound_before.contains(&format!("{:?}", topo.face(face).unwrap().surface()))
            }
            (CheckId::FaceOrientationConsistency | CheckId::SolidFacesOverlap, _) => true,
            _ => issue.severity == Severity::Error,
        })
        .collect();
    assert!(faults.is_empty(), "pose {pose}: {faults:?}");
    assert_eq!(
        self_crossings(&topo, result.solid),
        0,
        "pose {pose}: a loop crosses itself"
    );
    // The part's 22 faces less the wall, the wall in three, the torus, and
    // at each end a band and its end.
    assert_eq!(solid_faces(&topo, result.solid).unwrap().len(), 29);
    for deflection in [0.5, 0.05] {
        let bad = welded_bad_edges(&topo, result.solid, deflection);
        assert_eq!(
            bad, 0,
            "pose {pose}: {bad} mesh edges not shared by two triangles at {deflection}"
        );
    }
    // The measure sums a solid's faces about the centre of its box. Past
    // the bands, both solids keep the strips between `E` and the wall, and
    // these cancel only about one point.
    assert!((box_centre(&topo, result.solid) - about).length() < 1e-9);
    let removed = before - solid_volume(&topo, result.solid, 0.01).unwrap();
    let expected = taken.measured_about(unposed(about, pose));
    let slack = 1e-5f64.mul_add(taken.volume, taken.wedges);
    assert!(
        (removed - expected).abs() < slack,
        "pose {pose}: took off {removed}, the balls {expected}, within {slack}"
    );
}

#[test]
fn a_rim_on_a_low_wall_rolls_over_the_edge_the_wall_ends_on() {
    let mut topo = Topology::new();
    let peg = load(&mut topo, "peg_boss_rim_tab.step");
    let taken = volume_taken(&topo, peg);
    for pose in 0..4 {
        rounds_the_rim(pose, &taken);
    }
}

/// A cavity 6 from the rim stays through the round, which takes off the
/// volume it takes off the part without the cavity, and the result's cavity
/// is its own: the input's cavity stays where it was as the result moves.
#[test]
fn a_rim_round_keeps_a_cavity_of_its_own() {
    let mut topo = Topology::new();
    let peg = load(&mut topo, "peg_boss_rim_tab.step");
    let taken = volume_taken(&topo, peg);
    let cube = make_box(&mut topo, 2.0, 2.0, 2.0).unwrap();
    transform_solid(
        &mut topo,
        cube,
        &Mat4::translation(-1.0, AXIS_Y - 1.0, -1.0),
    )
    .unwrap();
    let hollow = boolean(&mut topo, BooleanOp::Cut, peg, cube).unwrap();
    assert_eq!(topo.solid(hollow).unwrap().inner_shells().len(), 1);
    let before = solid_volume(&topo, hollow, 0.01).unwrap();
    let about = box_centre(&topo, hollow);
    let rim = edge_near(&topo, hollow, pick(), 0.05);
    let result = fillet_v2(&mut topo, hollow, &[rim], RADIUS).unwrap();
    assert!(result.failed.is_empty(), "{:?}", result.failed);
    assert_eq!(topo.solid(result.solid).unwrap().inner_shells().len(), 1);
    // The 29 faces of the round part, and the cavity's 6.
    assert_eq!(solid_faces(&topo, result.solid).unwrap().len(), 35);
    let report = validate_solid(&topo, result.solid).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    let removed = before - solid_volume(&topo, result.solid, 0.01).unwrap();
    let expected = taken.measured_about(about);
    let slack = 1e-5f64.mul_add(taken.volume, taken.wedges);
    assert!(
        (removed - expected).abs() < slack,
        "took off {removed}, the balls {expected}, within {slack}"
    );
    transform_solid(&mut topo, result.solid, &Mat4::translation(0.0, 0.0, 100.0)).unwrap();
    let cavity = topo.solid(hollow).unwrap().inner_shells()[0];
    for &face in topo.shell(cavity).unwrap().faces() {
        for v in face_vertices(&topo, face).unwrap() {
            let z = topo.vertex(v).unwrap().point().z();
            assert!(
                (-1.0 - 1e-9..=1.0 + 1e-9).contains(&z),
                "the input's cavity moved to z {z}"
            );
        }
    }
}
