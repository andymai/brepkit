//! Faces cut out of rough spline walls that close round one parameter or
//! both, or draw together to a pole: each face is read as it was cut, and its
//! box holds it, wherever its rims run and however its surface is
//! parametrized.
#![allow(
    clippy::unwrap_used,
    clippy::cast_precision_loss,
    clippy::suboptimal_flops
)]

use std::f64::consts::TAU;

use brepkit_check::classify::face_contains_each;
use brepkit_math::aabb::Aabb3;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::measure::solid_bounding_box;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::vertex::{Vertex, VertexId};
use brepkit_topology::wire::{OrientedEdge, Wire, WireId};

/// Shares of the surface's domain along `u` and `v`, any whole turn added
/// where it closes.
type Share = (f64, f64);

#[derive(Clone, Copy, Debug, PartialEq)]
enum Wall {
    /// Closed round `u`, open along `v`.
    Tube,
    /// The same, drawn together to a point at the end of `v`.
    Dome,
    /// The same, drawn together at both ends of `v`.
    Egg,
    /// Closed round both.
    Ring,
    /// Open both ways, drawn together to a point at the end of `v`.
    Petal,
}

struct Random(u64);

impl Random {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        f64::from(u32::try_from(self.0 >> 33).unwrap()) / f64::from(1_u32 << 31)
    }

    fn between(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.next()
    }
}

/// A rough quadratic surface of the kind, over the domains `u` and `v`, or,
/// `turned`, with its two parameters swapped.
fn surface(wall: Wall, random: &mut Random, u: Share, v: Share, turned: bool) -> NurbsSurface {
    const N: usize = 13;
    let knots = |(from, to): Share| -> Vec<f64> {
        (0..N + 3)
            .map(|k| (k as f64 - 2.0).clamp(0.0, (N - 2) as f64) / (N - 2) as f64)
            .map(|t| from + (to - from) * t)
            .collect()
    };
    let round = |i: usize| TAU * i as f64 / (N - 1) as f64;
    let mut rows: Vec<Vec<Point3>> = (0..N)
        .map(|i| {
            (0..N)
                .map(|j| {
                    let rough = random.between(-1.0, 2.5);
                    let along = j as f64 / (N - 1) as f64;
                    match wall {
                        Wall::Tube => {
                            let (sin, cos) = round(i).sin_cos();
                            let r = 6.0 + rough;
                            Point3::new(r * cos, r * sin, 12.0 * along)
                        }
                        Wall::Dome => {
                            let (sin, cos) = round(i).sin_cos();
                            let (lean, up) = (along * TAU / 4.0).sin_cos();
                            let r = if j == N - 1 { 0.0 } else { (6.0 + rough) * up };
                            let rise = if j == N - 1 {
                                6.0
                            } else {
                                (6.0 + rough) * lean
                            };
                            Point3::new(r * cos, r * sin, rise)
                        }
                        Wall::Egg => {
                            let (sin, cos) = round(i).sin_cos();
                            let (rise, out) = ((along - 0.5) * TAU / 2.0).sin_cos();
                            let end = j == 0 || j == N - 1;
                            let r = if end { 6.0 } else { 6.0 + rough };
                            let far = if end { 0.0 } else { r * out };
                            Point3::new(far * cos, far * sin, r * rise)
                        }
                        Wall::Ring => {
                            let (sin, cos) = round(i).sin_cos();
                            let (up, out) = round(j).sin_cos();
                            let r = 3.0 + 0.5 * rough;
                            let far = 12.0 + r * out;
                            Point3::new(far * cos, far * sin, r * up)
                        }
                        Wall::Petal => {
                            let across = (i as f64 / (N - 1) as f64 - 0.5) * (1.0 - along);
                            let z = if j == N - 1 { 0.0 } else { rough };
                            Point3::new(12.0 * across, 12.0 * along, z)
                        }
                    }
                })
                .collect()
        })
        .collect();
    if wall != Wall::Petal {
        let first = rows[0].clone();
        rows[N - 1] = first;
    }
    if wall == Wall::Ring {
        for row in &mut rows {
            row[N - 1] = row[0];
        }
    }
    let weights = vec![vec![1.0; N]; N];
    if turned {
        let columns = (0..N)
            .map(|j| rows.iter().map(|row| row[j]).collect())
            .collect();
        NurbsSurface::new(2, 2, knots(v), knots(u), columns, weights).unwrap()
    } else {
        NurbsSurface::new(2, 2, knots(u), knots(v), rows, weights).unwrap()
    }
}

/// A face's wall and its frame of shares.
struct Cut {
    wall: Wall,
    /// Its loops run with the face on their right, and not on their left as
    /// they are to.
    against: bool,
    surface: NurbsSurface,
    turned: bool,
    topo: Topology,
    rims: Vec<Point3>,
}

impl Cut {
    fn at(&self, (u, v): Share) -> Point3 {
        let fold = |share: f64, closes: bool| {
            if closes {
                share.rem_euclid(1.0)
            } else {
                share.clamp(0.0, 1.0)
            }
        };
        let (u, v) = (
            fold(u, self.wall != Wall::Petal),
            fold(v, self.wall == Wall::Ring),
        );
        let (u, v) = if self.turned { (v, u) } else { (u, v) };
        let on = |(from, to): Share, share: f64| from + (to - from) * share;
        self.surface.evaluate(
            on(self.surface.domain_u(), u),
            on(self.surface.domain_v(), v),
        )
    }

    fn vertex(&mut self, share: Share) -> VertexId {
        let p = self.at(share);
        self.topo.add_vertex(Vertex::new(p, 1e-7))
    }

    /// An edge along the wall, on a polyline of many short chords, with a
    /// corner on each seam that it crosses: the wall creases there.
    fn edge(&mut self, ends: (VertexId, VertexId), line: impl Fn(f64) -> Share) -> EdgeId {
        const STEPS: u32 = 600;
        let turn = |t: f64| {
            let (u, v) = line(t);
            (u.floor(), v.floor())
        };
        let mut points = vec![self.at(line(0.0))];
        for k in 0..STEPS {
            let [from, to] = [k, k + 1].map(|k| f64::from(k) / f64::from(STEPS));
            let (mut low, mut high) = (from, to);
            if turn(from) != turn(to) {
                for _ in 0..50 {
                    let mid = f64::midpoint(low, high);
                    if turn(mid) == turn(from) {
                        low = mid;
                    } else {
                        high = mid;
                    }
                }
                if low > from && high < to {
                    points.push(self.at(line(low)));
                }
            }
            points.push(self.at(line(to)));
        }
        let last = points.len() - 1;
        let mut knots: Vec<f64> = (0..=last).map(|k| k as f64).collect();
        knots.insert(0, 0.0);
        knots.push(last as f64);
        let weights = vec![1.0; points.len()];
        self.rims.extend(&points);
        let curve = NurbsCurve::new(1, knots, points, weights).unwrap();
        self.topo
            .add_edge(Edge::new(ends.0, ends.1, EdgeCurve::NurbsCurve(curve)))
    }

    /// A wire along `edges`, given with the face on its left in `(u, v)`: the
    /// other way round where the two are swapped, as the normal is then.
    fn wire(&mut self, edges: &[(EdgeId, bool)]) -> WireId {
        let back = self.turned != self.against;
        let mut edges: Vec<OrientedEdge> = edges
            .iter()
            .map(|&(edge, forward)| OrientedEdge::new(edge, forward != back))
            .collect();
        if back {
            edges.reverse();
        }
        self.topo.add_wire(Wire::new(edges, true).unwrap())
    }

    /// A wire of one closed edge.
    fn round(&mut self, line: impl Fn(f64) -> Share) -> WireId {
        let start = self.vertex(line(0.0));
        let edge = self.edge((start, start), line);
        self.wire(&[(edge, true)])
    }

    fn solid(&mut self, outline: WireId, holes: Vec<WireId>) -> SolidId {
        let surface = FaceSurface::Nurbs(self.surface.clone());
        let face = self.topo.add_face(Face::new(outline, holes, surface));
        let shell = self.topo.add_shell(Shell::new(vec![face]).unwrap());
        self.topo.add_solid(Solid::new(shell, vec![]))
    }
}

/// Whether a face holds the wall's point at a share.
type Holds = Box<dyn Fn(Share) -> bool>;

/// A solid of one face, cut out of a random wall.
struct Case {
    cut: Cut,
    solid: SolidId,
    holds: Holds,
}

/// Shares over the whole wall, its seams and its far ends too.
fn grid(n: u32) -> impl Iterator<Item = Share> {
    let on = move |k: u32| f64::from(k) / f64::from(n);
    (0..=n).flat_map(move |i| (0..=n).map(move |j| (on(i), on(j))))
}

impl Case {
    /// How far the solid's box falls short of the points of its face, and how
    /// far it reaches past them and past the few points of the whole surface
    /// that it always takes in.
    fn misfit(&self) -> (f64, f64) {
        let Self { cut, solid, holds } = self;
        let read = solid_bounding_box(&cut.topo, *solid).unwrap();
        let held = grid(200).filter(|&share| holds(share));
        let least = Aabb3::from_points(held.map(|at| cut.at(at)).chain(cut.rims.iter().copied()));
        let most = least.union(Aabb3::from_points(grid(4).filter_map(|(u, v)| {
            let within = |share: f64| share > 0.0 && share < 1.0;
            (within(u) && within(v)).then(|| cut.at((u, v)))
        })));
        let worst = |d: [Vec3; 2]| {
            d.iter()
                .flat_map(|d| [d.x(), d.y(), d.z()])
                .fold(f64::NEG_INFINITY, f64::max)
        };
        (
            worst([read.min - least.min, least.max - read.max]),
            worst([most.min - read.min, read.max - most.max]),
        )
    }

    /// Shares away from the face's edges that the face is read wrong at.
    fn misread(&self) -> Vec<Share> {
        const CLEAR: f64 = 0.01;
        let Self { cut, solid, holds } = self;
        let clear: Vec<Share> = grid(40)
            .map(|(u, v)| (u + 0.003, v - 0.007))
            .filter(|&(u, v)| (0.0..1.0).contains(&v) && u < 1.0)
            .filter(|&(u, v)| {
                let near = [-CLEAR, 0.0, CLEAR];
                near.iter()
                    .flat_map(|du| near.iter().map(move |dv| (u + du, v + dv)))
                    .all(|near| holds(near) == holds((u, v)))
            })
            .collect();
        let points: Vec<Point3> = clear.iter().map(|&share| cut.at(share)).collect();
        let face = solid_faces(&cut.topo, *solid).unwrap()[0];
        let read = face_contains_each(&cut.topo, face, &points).unwrap();
        clear
            .into_iter()
            .zip(read)
            .filter_map(|(share, read)| (read != holds(share)).then_some(share))
            .collect()
    }
}

/// What tells which side of its loops a face lies on.
#[derive(Clone, Copy, PartialEq)]
enum Told {
    /// Where they run.
    ByPlace,
    /// Only which way they run.
    ByWay,
}

/// Cuts a face out of random walls over plain and odd domains, each way
/// round, and holds the solid's box and the points of the face against the
/// lines it was cut along. Every other face's loops run the wrong way: that
/// counts only where nothing else tells which side of them the face is on,
/// and the box holds the face there too.
fn each(wall: Wall, told: Told, make: impl Fn(Cut, &mut Random, u32) -> Case) {
    const CASES: u32 = 24;
    /// An edge's chords leave its line by about this much.
    const CHORD: f64 = 1e-3;
    /// The highest point of the grid can lie this far under the wall's.
    const GRID: f64 = 0.02;
    let mut random = Random(11);
    let mut wrong = Vec::new();
    let domains = [((0.0, 1.0), (0.0, 1.0)), ((-3.0, 40.0), (100.0, 107.0))];
    for (u, v) in domains {
        for turned in [false, true] {
            for case in 0..CASES {
                let cut = Cut {
                    wall,
                    against: case % 2 == 1,
                    surface: surface(wall, &mut random, u, v, turned),
                    turned,
                    topo: Topology::new(),
                    rims: Vec::new(),
                };
                let case_of = make(cut, &mut random, case);
                let (short, past) = case_of.misfit();
                let at = format!("over {u:?} and {v:?}, turned {turned}, case {case}");
                if short > CHORD {
                    wrong.push(format!("{at}: the box is {short} too small"));
                }
                if told == Told::ByWay && case % 2 == 1 {
                    continue;
                }
                if told == Told::ByPlace && past > GRID {
                    wrong.push(format!("{at}: the box is {past} too large"));
                }
                let misread = case_of.misread();
                if !misread.is_empty() {
                    let (n, first) = (misread.len(), misread[0]);
                    wrong.push(format!("{at}: {n} points misread, one at {first:?}"));
                }
            }
        }
    }
    let n = wrong.len();
    wrong.truncate(12);
    assert!(wrong.is_empty(), "{n} wrong: {wrong:#?}");
}

/// A line round the wall near a level of the other share.
#[derive(Clone, Copy)]
struct Rim {
    level: f64,
    depth: f64,
    waves: f64,
    phase: f64,
}

impl Rim {
    fn at(self, share: f64) -> f64 {
        self.level + self.depth * (TAU * (self.waves * share + self.phase)).sin()
    }
}

/// A low rim, and a high one that runs beside it.
fn rims(random: &mut Random, case: u32) -> [Rim; 2] {
    let (phase, waves) = (random.next(), f64::from(case % 3));
    let depth = 0.08 * random.next();
    [(0.1, 0.35), (0.6, 0.9)].map(|(from, to)| Rim {
        level: random.between(from, to),
        depth,
        waves,
        phase,
    })
}

fn blend(a: f64, b: f64, t: f64) -> f64 {
    a * (1.0 - t) + b * t
}

fn band_no_seam(wall: Wall, told: Told) {
    each(wall, told, |mut cut, random, case| {
        let [low, high] = rims(random, case);
        let from = random.next();
        let outline = cut.round(|t| (from + t, low.at(from + t)));
        let hole = cut.round(|t| (from - t, high.at(from - t)));
        let solid = cut.solid(outline, vec![hole]);
        Case {
            cut,
            solid,
            holds: Box::new(move |(u, v)| v > low.at(u) && v < high.at(u)),
        }
    });
}

#[test]
fn a_band_with_no_seam() {
    band_no_seam(Wall::Tube, Told::ByPlace);
}

/// Two rims cut a ring in two bands.
#[test]
fn a_ring_band_with_no_seam() {
    band_no_seam(Wall::Ring, Told::ByWay);
}

#[test]
fn a_piece_of_a_ring_between_two_rims_round_its_tube() {
    each(Wall::Ring, Told::ByWay, |mut cut, random, case| {
        let [start, end] = rims(random, case);
        let from = random.next();
        let outline = cut.round(|t| (start.at(from - t), from - t));
        let hole = cut.round(|t| (end.at(from + t), from + t));
        let solid = cut.solid(outline, vec![hole]);
        Case {
            cut,
            solid,
            holds: Box::new(move |(u, v)| {
                let u = u.rem_euclid(1.0);
                u > start.at(v) && u < end.at(v)
            }),
        }
    });
}

/// One rim round a wall with a pole at each end.
#[test]
fn a_cap_of_an_egg_with_no_seam() {
    each(Wall::Egg, Told::ByWay, |mut cut, random, case| {
        let [low, _] = rims(random, case);
        let from = random.next();
        let outline = cut.round(|t| (from + t, low.at(from + t)));
        let solid = cut.solid(outline, vec![]);
        Case {
            cut,
            solid,
            holds: Box::new(move |(u, v)| v > low.at(u)),
        }
    });
}

#[test]
fn a_slice_of_an_egg_from_pole_to_pole() {
    each(Wall::Egg, Told::ByWay, |mut cut, random, _| {
        let (from, wide) = (random.next(), random.between(0.1, 0.9));
        let bend = 0.1 * random.next();
        let side = move |v: f64| bend * (TAU * v).sin();
        let poles = [0.0, 1.0].map(|v| cut.vertex((from, v)));
        let end = cut.edge((poles[0], poles[1]), |t| (from + wide + side(t), t));
        let start = cut.edge((poles[1], poles[0]), |t| (from + side(1.0 - t), 1.0 - t));
        let outline = cut.wire(&[(end, true), (start, true)]);
        let solid = cut.solid(outline, vec![]);
        Case {
            cut,
            solid,
            holds: Box::new(move |(u, v)| {
                let on = (0.0..=1.0).contains(&v);
                on && (u - from - side(v)).rem_euclid(1.0) < wide
            }),
        }
    });
}

#[test]
fn a_band_whose_seam_runs_aslant() {
    each(Wall::Tube, Told::ByPlace, |mut cut, random, case| {
        let [low, high] = rims(random, case);
        let (from, slant) = (random.next(), random.between(-0.8, 0.8));
        let to = from + slant;
        let (a, b) = (
            cut.vertex((from, low.at(from))),
            cut.vertex((to, high.at(to))),
        );
        let under = cut.edge((a, a), |t| (from + t, low.at(from + t)));
        let over = cut.edge((b, b), |t| (to + t, high.at(to + t)));
        let seam = cut.edge((a, b), |t| {
            let u = blend(from, to, t);
            (u, blend(low.at(u), high.at(u), t))
        });
        let outline = cut.wire(&[(under, true), (seam, true), (over, false), (seam, false)]);
        let solid = cut.solid(outline, vec![]);
        Case {
            cut,
            solid,
            holds: Box::new(move |(u, v)| v > low.at(u) && v < high.at(u)),
        }
    });
}

fn patch(wall: Wall, up: f64) {
    each(wall, Told::ByPlace, move |mut cut, random, case| {
        let [mut low, mut high] = rims(random, case);
        low.level += up;
        high.level += up;
        let (from, to) = (random.between(0.55, 0.95), random.between(1.05, 1.4));
        let corners = [(from, low), (to, low), (to, high), (from, high)]
            .map(|(u, rim)| cut.vertex((u, rim.at(u))));
        let sides = [
            cut.edge((corners[0], corners[1]), |t| {
                let u = blend(from, to, t);
                (u, low.at(u))
            }),
            cut.edge((corners[1], corners[2]), |t| {
                (to, blend(low.at(to), high.at(to), t))
            }),
            cut.edge((corners[2], corners[3]), |t| {
                let u = blend(to, from, t);
                (u, high.at(u))
            }),
            cut.edge((corners[3], corners[0]), |t| {
                (from, blend(high.at(from), low.at(from), t))
            }),
        ];
        let outline = cut.wire(&sides.map(|e| (e, true)));
        let solid = cut.solid(outline, vec![]);
        Case {
            cut,
            solid,
            holds: Box::new(move |(u, v)| {
                [0.0, 1.0].iter().any(|k| {
                    let u = u + k;
                    u > from
                        && u < to
                        && [0.0, 1.0]
                            .iter()
                            .any(|m| v + m > low.at(u) && v + m < high.at(u))
                })
            }),
        }
    });
}

#[test]
fn a_patch_over_the_seam() {
    patch(Wall::Tube, 0.0);
}

#[test]
fn a_ring_patch_over_both_seams() {
    patch(Wall::Ring, 0.5);
}

#[test]
fn a_band_with_a_hole() {
    each(Wall::Tube, Told::ByPlace, |mut cut, random, _| {
        let (low, high) = (random.between(0.1, 0.35), random.between(0.6, 0.9));
        let (a, b) = (cut.vertex((0.0, low)), cut.vertex((0.0, high)));
        let under = cut.edge((a, a), |t| (t, low));
        let over = cut.edge((b, b), |t| (t, high));
        let seam = cut.edge((a, b), |t| (0.0, blend(low, high, t)));
        let outline = cut.wire(&[(under, true), (seam, true), (over, false), (seam, false)]);
        let (at, mid) = (random.next(), f64::midpoint(low, high));
        let (wide, tall) = (random.between(0.05, 0.3), 0.4 * (high - low));
        let hole = cut.round(|t| {
            let (sin, cos) = (TAU * t).sin_cos();
            (at + wide * cos, mid + tall * sin)
        });
        let solid = cut.solid(outline, vec![hole]);
        Case {
            cut,
            solid,
            holds: Box::new(move |(u, v)| {
                let off = (u - at + 0.5).rem_euclid(1.0) - 0.5;
                v > low && v < high && (off / wide).powi(2) + ((v - mid) / tall).powi(2) > 1.0
            }),
        }
    });
}

#[test]
fn a_cap_over_a_pole_with_no_seam() {
    each(Wall::Dome, Told::ByPlace, |mut cut, random, case| {
        let [low, _] = rims(random, case);
        let from = random.next();
        let outline = cut.round(|t| (from + t, low.at(from + t)));
        let solid = cut.solid(outline, vec![]);
        Case {
            cut,
            solid,
            holds: Box::new(move |(u, v)| v > low.at(u)),
        }
    });
}

/// `tip` adds an edge at the pole that is a point, as a file can have it.
fn cap_with_a_seam(tip: bool) {
    each(Wall::Dome, Told::ByPlace, |mut cut, random, case| {
        let [low, _] = rims(random, case);
        let from = random.next();
        let (a, b) = (cut.vertex((from, low.at(from))), cut.vertex((from, 1.0)));
        let under = cut.edge((a, a), |t| (from + t, low.at(from + t)));
        let seam = cut.edge((a, b), |t| (from, blend(low.at(from), 1.0, t)));
        let mut edges = vec![(under, true), (seam, true), (seam, false)];
        if tip {
            let point = cut.topo.add_edge(Edge::new(b, b, EdgeCurve::Line));
            edges.insert(2, (point, true));
        }
        let outline = cut.wire(&edges);
        let solid = cut.solid(outline, vec![]);
        Case {
            cut,
            solid,
            holds: Box::new(move |(u, v)| v > low.at(u)),
        }
    });
}

#[test]
fn a_cap_over_a_pole_with_a_seam() {
    cap_with_a_seam(false);
}

#[test]
fn a_cap_whose_seam_meets_a_point_edge_at_the_pole() {
    cap_with_a_seam(true);
}

#[test]
fn a_petal_to_its_point() {
    each(Wall::Petal, Told::ByPlace, |mut cut, random, case| {
        let [low, _] = rims(random, case);
        let (from, to) = (random.between(0.05, 0.3), random.between(0.5, 0.95));
        let corners =
            [(from, low.at(from)), (to, low.at(to)), (to, 1.0)].map(|share| cut.vertex(share));
        let sides = [
            cut.edge((corners[0], corners[1]), |t| {
                let u = blend(from, to, t);
                (u, low.at(u))
            }),
            cut.edge((corners[1], corners[2]), |t| {
                (to, blend(low.at(to), 1.0, t))
            }),
            cut.edge((corners[2], corners[0]), |t| {
                (from, blend(1.0, low.at(from), t))
            }),
        ];
        let outline = cut.wire(&sides.map(|e| (e, true)));
        let solid = cut.solid(outline, vec![]);
        Case {
            cut,
            solid,
            holds: Box::new(move |(u, v)| u > from && u < to && v > low.at(u)),
        }
    });
}
