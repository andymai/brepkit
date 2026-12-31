//! A rim that ends on two tighter rounds, rounded with the edges at its ends.
//!
//! A bar with a flat, the corners beside the flat rounded at 1 and the flat's
//! top edge at 1 or less, has its round rim rounded at more. No ball of that radius
//! rolls along the rounds' own edges, so one patch at each end of the rim
//! joins the rim's round to the two tighter ones.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::curves::Circle3D;
use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::primitives::make_box;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::make_planar_face_from_wire;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{edge_to_face_map, solid_edges, solid_faces};
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const HEIGHT: f64 = 10.0;
const BAR: f64 = 10.0;

/// The prism `along` from the outline through `corners`, each side with the
/// centre of its arc, or `None` where it is straight. Arcs turn about `along`.
fn prism(topo: &mut Topology, corners: &[(Point3, Option<Point3>)], along: Vec3) -> SolidId {
    let vertices: Vec<_> = corners
        .iter()
        .map(|&(p, _)| topo.add_vertex(Vertex::new(p, 1e-7)))
        .collect();
    let axis = along.normalize().unwrap();
    let edges = corners
        .iter()
        .enumerate()
        .map(|(k, &(p, centre))| {
            let curve = centre.map_or(EdgeCurve::Line, |c| {
                let x = (p - c).normalize().unwrap();
                let radius = (p - c).length();
                EdgeCurve::Circle(Circle3D::with_axes(c, axis, radius, x, axis.cross(x)).unwrap())
            });
            let edge = Edge::new(vertices[k], vertices[(k + 1) % vertices.len()], curve);
            OrientedEdge::new(topo.add_edge(edge), true)
        })
        .collect();
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let face = make_planar_face_from_wire(topo, wire).unwrap();
    extrude(topo, face, axis, along.length()).unwrap()
}

/// The bar's outline: the disc of radius `BAR` up to `x = flat`, its corners
/// rounded at 1 about `(x, ±y)`, and the radius of the flat's top edge.
struct Outline {
    flat: f64,
    edge: f64,
    x: f64,
    y: f64,
}

impl Outline {
    fn new(flat: f64, edge: f64) -> Self {
        let x = flat - 1.0;
        let y = (BAR - 1.0).mul_add(BAR - 1.0, -(x * x)).sqrt();
        Self { flat, edge, x, y }
    }

    /// The bar, its flat's top edge rounded.
    fn bar(&self, topo: &mut Topology) -> SolidId {
        let out = BAR / (BAR - 1.0);
        let at = |x: f64, y: f64| Point3::new(x, y, 0.0);
        let bar = prism(
            topo,
            &[
                (at(self.flat, -self.y), None),
                (at(self.flat, self.y), Some(at(self.x, self.y))),
                (at(self.x * out, self.y * out), Some(at(0.0, 0.0))),
                (at(self.x * out, -self.y * out), Some(at(self.x, -self.y))),
            ],
            Vec3::new(0.0, 0.0, HEIGHT),
        );
        let side = |x: f64, z: f64| Point3::new(x, 2.0 * BAR, z);
        let foot = HEIGHT - self.edge;
        let keep = prism(
            topo,
            &[
                (side(self.flat, -BAR), None),
                (
                    side(self.flat, foot),
                    Some(side(self.flat - self.edge, foot)),
                ),
                (side(self.flat - self.edge, HEIGHT), None),
                (side(-2.0 * BAR, HEIGHT), None),
                (side(-2.0 * BAR, -BAR), None),
            ],
            Vec3::new(0.0, -4.0 * BAR, 0.0),
        );
        boolean(topo, BooleanOp::Intersect, bar, keep).unwrap()
    }

    /// The outline's area and length.
    fn size(&self) -> (f64, f64) {
        // Half the angle of the bar's arc, and of a corner's.
        let half = self.y.atan2(-self.x);
        let corner = std::f64::consts::PI - half;
        let length = 2.0 * BAR.mul_add(half, corner + self.y);
        let area = BAR * BAR * half + corner + self.y * (self.flat + 1.0);
        (area, length)
    }

    /// The area of the bar's section where its rim's round stands `rim` in
    /// from the disc and the flat's round `flat` in from the flat.
    fn cut_area(&self, rim: f64, flat: f64) -> f64 {
        const FINE: u32 = 4000;
        let r = BAR - rim;
        let tangent = self.y * BAR / (BAR - 1.0);
        let top = r.min(self.y + if self.x < 0.0 { 1.0 } else { 9.0 });
        let step = std::f64::consts::FRAC_PI_2 / f64::from(FINE);
        let half: f64 = (0..FINE)
            .map(|k| {
                let (sin, cos) = ((f64::from(k) + 0.5) * step).sin_cos();
                let y = top * sin;
                let disc = r.mul_add(r, -(y * y)).max(0.0).sqrt();
                let mut left = -disc;
                let mut right = disc.min(self.flat - flat);
                if y > self.y && (y < tangent || self.x < 0.0) {
                    let reach = (1.0 - (y - self.y).powi(2)).max(0.0).sqrt();
                    right = right.min(self.x + reach);
                    if y > tangent {
                        left = left.max(self.x - reach);
                    }
                }
                (right - left).max(0.0) * top * cos * step
            })
            .sum();
        2.0 * half
    }

    /// The volume with the rim rounded at `r` and nothing done where that
    /// round and the flat's cross.
    fn volume_with_creases(&self, r: f64) -> f64 {
        const SLICES: u32 = 400;
        let below = |radius: f64, depth: f64| {
            let up = (radius - depth).max(0.0);
            radius - radius.mul_add(radius, -(up * up)).sqrt()
        };
        // Denser towards the top, where the rounds run level.
        let slices: f64 = (0..SLICES)
            .map(|k| {
                let f = (f64::from(k) + 0.5) / f64::from(SLICES);
                let depth = r * f * f;
                self.cut_area(below(r, depth), below(self.edge, depth)) * 2.0 * r * f
                    / f64::from(SLICES)
            })
            .sum();
        slices + self.size().0 * (HEIGHT - r)
    }

    /// The volume with the whole rim, flat and corners too, rounded at 1.
    fn volume_all_at_one(&self) -> f64 {
        use std::f64::consts::PI;
        // An outline moved in by w has the area A - L w + π w².
        let (area, length) = self.size();
        area.mul_add(HEIGHT, -length * (1.0 - PI / 4.0)) + PI * (5.0 / 3.0 - PI / 2.0)
    }
}

/// The rim and the two edges at each of its ends.
fn picks(topo: &Topology, solid: SolidId, outline: &Outline) -> Vec<EdgeId> {
    let rounds: Vec<EdgeId> = solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .filter(|&e| {
            let edge = topo.edge(e).unwrap();
            let [a, b] = [edge.start(), edge.end()].map(|v| topo.vertex(v).unwrap().point());
            let high = |p: Point3| p.z() > HEIGHT - 1.0 - 1e-6;
            let long = (a.y() - b.y()).abs() > outline.y && (a.x() - b.x()).abs() < 1e-9;
            let rim =
                matches!(edge.curve(), EdgeCurve::Circle(c) if (c.radius() - BAR).abs() < 1e-6);
            high(a) && high(b) && (rim || !long)
        })
        .collect();
    assert_eq!(rounds.len(), 5, "the rim and two edges at each end");
    rounds
}

/// The most two faces' normals differ along the edges of the patches.
fn worst_turn(topo: &Topology, solid: SolidId) -> f64 {
    let faces = solid_faces(topo, solid).unwrap();
    let is_patch = |f: FaceId| matches!(topo.face(f).unwrap().surface(), FaceSurface::Nurbs(_));
    assert_eq!(faces.iter().filter(|&&f| is_patch(f)).count(), 2);
    let normal = |f: FaceId, p: Point3| {
        let face = topo.face(f).unwrap();
        let (u, v) = face.surface().project_point(p).unwrap_or((0.0, 0.0));
        let n = face.surface().normal(u, v);
        if face.is_reversed() { -n } else { n }
    };
    let mut worst = 0.0f64;
    for (edge, sides) in edge_to_face_map(topo, solid).unwrap() {
        if !sides.iter().any(|&f| is_patch(f)) {
            continue;
        }
        let id = solid_edges(topo, solid)
            .unwrap()
            .into_iter()
            .find(|e| e.index() == edge)
            .unwrap();
        let edge = topo.edge(id).unwrap();
        let [a, b] = [edge.start(), edge.end()].map(|v| topo.vertex(v).unwrap().point());
        let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
        for k in 0..=20 {
            let t = (t1 - t0).mul_add(f64::from(k) / 20.0, t0);
            let p = edge.curve().evaluate_with_endpoints(t, a, b);
            worst = worst.max((normal(sides[0], p) - normal(sides[1], p)).length());
        }
    }
    worst
}

fn check(flat: f64, edge: f64, r: f64) {
    let outline = Outline::new(flat, edge);
    for pose in ["as built", "turned", "mirrored"] {
        let case = format!("flat at {flat}, its edge at {edge}, rim at {r}, {pose}");
        let mut topo = Topology::new();
        let mut solid = outline.bar(&mut topo);
        let edges = picks(&topo, solid, &outline);
        let ends = |topo: &Topology, e: EdgeId| {
            let edge = topo.edge(e).unwrap();
            [edge.start(), edge.end()].map(|v| topo.vertex(v).unwrap().point())
        };
        let picked: Vec<[Point3; 2]> = edges.iter().map(|&e| ends(&topo, e)).collect();
        let turn =
            Mat4::translation(3.0, -2.0, 5.0) * Mat4::rotation_x(0.7) * Mat4::rotation_z(1.1);
        let (at, normal) = (Point3::new(1.0, 0.0, 0.0), Vec3::new(1.0, 2.0, 0.5));
        let across = normal.normalize().unwrap();
        let moved = |p: Point3| match pose {
            "turned" => turn.mul_point(p),
            "mirrored" => p - across * (2.0 * (p - at).dot(across)),
            _ => p,
        };
        match pose {
            "turned" => transform_solid(&mut topo, solid, &turn).unwrap(),
            "mirrored" => solid = mirror(&mut topo, solid, at, normal).unwrap(),
            _ => {}
        }
        let near = |a: Point3, b: Point3| (a - b).length() < 1e-6;
        let edges: Vec<EdgeId> = solid_edges(&topo, solid)
            .unwrap()
            .into_iter()
            .filter(|&e| {
                let [a, b] = ends(&topo, e);
                picked.iter().any(|&[p, q]| {
                    let (p, q) = (moved(p), moved(q));
                    (near(a, p) && near(b, q)) || (near(a, q) && near(b, p))
                })
            })
            .collect();
        assert_eq!(edges.len(), 5, "{case}");
        let before = solid_faces(&topo, solid).unwrap().len();
        let result = fillet_v2(&mut topo, solid, &edges, r).unwrap();
        assert!(result.failed.is_empty(), "{case}: {:?}", result.failed);
        let rounded = result.solid;
        let report = validate_solid(&topo, rounded).unwrap();
        assert!(report.is_valid(), "{case}: {:?}", report.issues);
        assert_eq!(
            solid_faces(&topo, rounded).unwrap().len(),
            before + 3,
            "{case}"
        );
        let mesh = tessellate_solid(&topo, rounded, 0.02).unwrap();
        assert!(is_watertight(&mesh), "{case}: the mesh is open");
        let turn = worst_turn(&topo, rounded);
        assert!(
            turn < 2e-3,
            "{case}: a patch turns {turn} from its neighbour"
        );
        let volume = solid_volume(&topo, rounded, 0.005).unwrap();
        if r < 1.01 {
            let known = outline.volume_all_at_one();
            assert!(
                (volume - known).abs() < 0.03,
                "{case}: {volume}, not {known}"
            );
        } else {
            // The patches round off the creases, and no more than that.
            let creased = outline.volume_with_creases(r);
            let off = creased - volume;
            assert!(
                off > 0.0 && off < 0.2 * r.powi(3),
                "{case}: {volume} is {off} under {creased}"
            );
        }
    }
}

#[test]
fn a_rim_barely_wider_than_its_neighbours() {
    // Within 0.02 of every edge rounded at 1, a volume known in closed form;
    // the patches alone take off over ten times that.
    check(-4.0, 1.0, 1.002);
}

#[test]
fn a_rim_longer_than_half_a_turn() {
    check(4.0, 0.5, 1.5);
}

#[test]
fn a_rim_shorter_than_half_a_turn() {
    check(-4.0, 1.0, 1.5);
}

#[test]
fn a_rim_twice_as_wide_as_its_neighbours() {
    check(-4.0, 1.0, 2.0);
}

/// A slot up through the bar, across the middle of its wall, that ends `under`
/// the top. The round comes down over its end where that is less than `R`.
#[test]
fn a_rim_over_a_slot_in_its_wall_makes_no_solid_across_the_slot() {
    const R: f64 = 1.5;
    for (under, clear) in [(1.1, false), (1.4, false), (2.5, true)] {
        let outline = Outline::new(4.0, 0.5);
        let mut topo = Topology::new();
        let bar = outline.bar(&mut topo);
        let slot = make_box(&mut topo, 3.0, 2.0, HEIGHT + 1.0 - under).unwrap();
        transform_solid(&mut topo, slot, &Mat4::translation(-11.0, -1.0, -1.0)).unwrap();
        let solid = boolean(&mut topo, BooleanOp::Cut, bar, slot).unwrap();
        let edges = picks(&topo, solid, &outline);
        let rounded = fillet_v2(&mut topo, solid, &edges, R).is_ok_and(|r| r.failed.is_empty());
        assert_eq!(rounded, clear, "the slot ends {under} under the top");
    }
}
