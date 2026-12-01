//! A solid whose lid lies on a cone 1e-8 rad from flat, as a STEP file
//! stores a flat annulus. The rod is a cylinder of radius 10 about x = 3 from
//! z = 0 to 5, its lid a disc that holds the cone's apex. The bored rod has a
//! bore of radius 2 about the z axis, its lid an annulus. The apex lies in the
//! lid's plane or 5e-8 or 1e-7 under it, which puts the lid's rims within the
//! vertex tolerance of the cone. In an upright pose and a turned one, each
//! solid classifies a grid of 60 points right, has its true volume from both
//! volume measures, and has a closed mesh.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::f64::consts::PI;

use brepkit_check::classify::{ClassifyOptions, PointClassification, classify_point};
use brepkit_check::properties::{PropertiesOptions, solid_volume as check_volume};
use brepkit_math::curves::Circle3D;
use brepkit_math::mat::Mat4;
use brepkit_math::surfaces::{ConicalSurface, CylindricalSurface};
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::tessellate::{TriangleMesh, is_watertight, tessellate_solid};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces, solid_vertices};
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire, WireId};

const X: Vec3 = Vec3::new(1.0, 0.0, 0.0);
const Y: Vec3 = Vec3::new(0.0, 1.0, 0.0);
const Z: Vec3 = Vec3::new(0.0, 0.0, 1.0);
/// The height of the lid's plane.
const H: f64 = 5.0;
/// How far the cone's apex lies under the lid's plane.
const UNDER: [f64; 3] = [0.0, 5e-8, 1e-7];

fn wire(t: &mut Topology, edges: &[(EdgeId, bool)]) -> WireId {
    let edges = edges
        .iter()
        .map(|&(e, forward)| OrientedEdge::new(e, forward))
        .collect();
    t.add_wire(Wire::new(edges, true).unwrap())
}

/// A closed circle in the plane at height `z`, its vertex at angle 0.
fn circle(t: &mut Topology, x: f64, z: f64, r: f64) -> EdgeId {
    let c = Circle3D::with_axes(Point3::new(x, 0.0, z), Z, r, X, Y).unwrap();
    let v = t.add_vertex(Vertex::new(c.evaluate(0.0), 1e-7));
    t.add_edge(Edge::new(v, v, EdgeCurve::Circle(c)))
}

/// The rod, or with `bore` the bored rod, its lid on the flat cone whose
/// apex lies `under` below the lid's plane.
fn solid(t: &mut Topology, under: f64, bore: bool) -> SolidId {
    let walls: &[(f64, f64, bool)] = if bore {
        &[(3.0, 10.0, false), (0.0, 2.0, true)]
    } else {
        &[(3.0, 10.0, false)]
    };
    let mut faces = Vec::new();
    let mut rims = Vec::new();
    for &(x, r, hole) in walls {
        let low = circle(t, x, 0.0, r);
        let high = circle(t, x, H, r);
        let (a, b) = (t.edge(low).unwrap().start(), t.edge(high).unwrap().start());
        let seam = t.add_edge(Edge::new(a, b, EdgeCurve::Line));
        let round = wire(
            t,
            &[(low, true), (seam, true), (high, false), (seam, false)],
        );
        let wall = CylindricalSurface::with_ref_dir(Point3::new(x, 0.0, 0.0), Z, r, X).unwrap();
        let wall = FaceSurface::Cylinder(wall);
        faces.push(t.add_face(if hole {
            Face::new_reversed(round, vec![], wall)
        } else {
            Face::new(round, vec![], wall)
        }));
        rims.push((low, high));
    }
    let outer = wire(t, &[(rims[0].0, false)]);
    let inner: Vec<WireId> = rims[1..].iter().map(|r| wire(t, &[(r.0, true)])).collect();
    let floor = FaceSurface::Plane { normal: -Z, d: 0.0 };
    faces.push(t.add_face(Face::new(outer, inner, floor)));
    let outer = wire(t, &[(rims[0].1, false)]);
    let inner: Vec<WireId> = rims[1..].iter().map(|r| wire(t, &[(r.1, true)])).collect();
    let apex = Point3::new(0.0, 0.0, H - under);
    let lid = FaceSurface::Cone(ConicalSurface::new(apex, Z, 1e-8).unwrap());
    faces.push(t.add_face(Face::new_reversed(outer, inner, lid)));
    let shell = t.add_shell(Shell::new(faces).unwrap());
    t.add_solid(Solid::new(shell, vec![]))
}

/// A general pose.
fn turned() -> Mat4 {
    Mat4::translation(3.0, -2.0, 5.0)
        * Mat4::rotation_x(0.4)
        * Mat4::rotation_y(1.1)
        * Mat4::rotation_z(0.3)
}

/// `s` carried by `m`: its points, curves and surfaces.
fn place(t: &mut Topology, s: SolidId, m: &Mat4) {
    let m = *m;
    let origin = Point3::new(0.0, 0.0, 0.0);
    let at = |p: Point3| m.mul_point(p);
    let turn = |v: Vec3| m.mul_point(origin + v) - m.mul_point(origin);
    for v in solid_vertices(t, s).unwrap() {
        let p = at(t.vertex(v).unwrap().point());
        t.vertex_mut(v).unwrap().set_point(p);
    }
    for e in solid_edges(t, s).unwrap() {
        if let EdgeCurve::Circle(c) = t.edge(e).unwrap().curve().clone() {
            let (u, v) = (turn(c.u_axis()), turn(c.v_axis()));
            let moved = Circle3D::with_axes(at(c.center()), u.cross(v), c.radius(), u, v).unwrap();
            t.edge_mut(e).unwrap().set_curve(EdgeCurve::Circle(moved));
        }
    }
    for f in solid_faces(t, s).unwrap() {
        let surface = match t.face(f).unwrap().surface().clone() {
            FaceSurface::Plane { normal, d } => {
                let n = turn(normal);
                FaceSurface::Plane {
                    normal: n,
                    d: n.dot(at(origin + normal * d) - origin),
                }
            }
            FaceSurface::Cylinder(c) => FaceSurface::Cylinder(
                CylindricalSurface::with_ref_dir(
                    at(c.origin()),
                    turn(c.axis()),
                    c.radius(),
                    turn(c.x_axis()),
                )
                .unwrap(),
            ),
            FaceSurface::Cone(c) => FaceSurface::Cone(
                ConicalSurface::with_ref_dir(
                    at(c.apex()),
                    turn(c.axis()),
                    c.half_angle(),
                    turn(c.x_axis()),
                )
                .unwrap(),
            ),
            other => other,
        };
        t.face_mut(f).unwrap().set_surface(surface);
    }
}

/// Every solid and pose: the rod and the bored rod, upright and turned.
fn each(mut check: impl FnMut(&mut Topology, SolidId, &Mat4, &str)) {
    for under in UNDER {
        for bore in [false, true] {
            for (pose, name) in [(Mat4::identity(), "upright"), (turned(), "turned")] {
                let mut t = Topology::new();
                let s = solid(&mut t, under, bore);
                place(&mut t, s, &pose);
                let label = format!(
                    "{} under {under:e} {name}",
                    if bore { "bored" } else { "rod" }
                );
                check(&mut t, s, &pose, &label);
            }
        }
    }
}

/// The volume the solid has, from its radius 10, its bore of radius 2 if any,
/// and its height 5.
fn true_volume(bored: bool) -> f64 {
    PI * H * if bored { 96.0 } else { 100.0 }
}

#[test]
fn each_point_of_a_grid_reads_its_side_of_a_solid_with_a_flat_cone_lid() {
    let columns = [
        (3.0, 0.0),
        (8.0, 0.0),
        (-4.0, 3.0),
        (3.0, -8.0),
        (0.5, 0.5),
        (14.0, 0.0),
        (-7.8, 0.6),
        (3.0, 11.0),
        (-8.0, -5.0),
        (15.0, 9.0),
    ];
    each(|t, s, pose, label| {
        let bored = label.starts_with("bored");
        let mut wrong = Vec::new();
        for (x, y) in columns {
            for z in [0.5, 1.5, 2.5, 3.5, 4.3, 4.8] {
                let p = pose.mul_point(Point3::new(x, y, z));
                let found = classify_point(t, s, p, &ClassifyOptions::default()).unwrap();
                let in_rod = (x - 3.0_f64).hypot(y) < 10.0;
                let in_bore = bored && x.hypot(y) < 2.0;
                let want = if in_rod && !in_bore {
                    PointClassification::Inside
                } else {
                    PointClassification::Outside
                };
                if found != want {
                    wrong.push(format!("({x}, {y}, {z}) read {found:?}"));
                }
            }
        }
        assert!(wrong.is_empty(), "{label}: {wrong:?}");
    });
}

#[test]
fn a_solid_with_a_flat_cone_lid_has_its_true_volume() {
    each(|t, s, _, label| {
        let want = true_volume(label.starts_with("bored"));
        let ops = solid_volume(t, s, 0.01).unwrap();
        let check = check_volume(t, s, &PropertiesOptions::default()).unwrap();
        for (name, found) in [("operations", ops), ("check", check)] {
            assert!(
                (found - want).abs() < 1e-6 * want,
                "{label}: {name} volume {found} against {want}"
            );
        }
    });
}

/// The volume a closed mesh holds: the sum of the signed volumes of the
/// tetrahedra from the origin to its triangles.
fn mesh_volume(mesh: &TriangleMesh) -> f64 {
    mesh.indices
        .chunks_exact(3)
        .map(|tri| {
            let p = |i: u32| mesh.positions[i as usize];
            let (a, b, c) = (p(tri[0]), p(tri[1]), p(tri[2]));
            let to = |q: Point3| Vec3::new(q.x(), q.y(), q.z());
            to(a).dot(to(b).cross(to(c))) / 6.0
        })
        .sum()
}

#[test]
fn the_mesh_of_a_solid_with_a_flat_cone_lid_is_closed() {
    each(|t, s, _, label| {
        let mesh = tessellate_solid(t, s, 0.01).unwrap();
        assert!(is_watertight(&mesh), "{label}: the mesh is not watertight");
        let want = true_volume(label.starts_with("bored"));
        let found = mesh_volume(&mesh);
        assert!(
            (found - want).abs() < 0.005 * want,
            "{label}: mesh volume {found} against {want}"
        );
    });
}
