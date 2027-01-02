//! An arm whose end wraps most of the way round a disc, its spline sides
//! leaving the rim close to its tangent. Each side passes outside the disc,
//! but the chord of its first stretch cuts across it: read by that chord, the
//! side divided the disc's caps where no other face met them.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
use std::f64::consts::PI;

use brepkit_math::curves::Circle3D;
use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::extrude::extrude;
use brepkit_operations::mirror::mirror;
use brepkit_operations::transform::transform_solid;
use brepkit_operations::{measure, primitives, validate};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const R: f64 = 10.0;
const H: f64 = 8.0;
/// The radius of the holes.
const BORE: f64 = 3.0;

fn spline(a: Point3, da: Vec3, b: Point3, db: Vec3) -> NurbsCurve {
    let k = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    NurbsCurve::new(3, k, vec![a, a + da, b + db, b], vec![1.0; 4]).unwrap()
}

/// Twice the area between a cubic's run and the origin, the curve read in
/// its own direction: a degree 5 polynomial, which three Gauss points take
/// exactly.
fn swept(c: &NurbsCurve) -> f64 {
    let node = 0.6f64.sqrt() / 2.0;
    [(0.5 - node, 5.0), (0.5, 8.0), (0.5 + node, 5.0)]
        .into_iter()
        .map(|(t, w)| {
            let (p, d) = (c.evaluate(t), c.derivatives(t, 1)[1]);
            w / 18.0 * (p.x() * d.y() - p.y() * d.x())
        })
        .sum()
}

/// The arm, and the area of its outline.
fn arm(topo: &mut Topology, lean: f64) -> (SolidId, f64) {
    let up = Vec3::new(0.0, 0.0, 1.0);
    let (x, y) = (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0));
    let rim = Circle3D::with_axes(Point3::new(0.0, 0.0, 0.0), up, R, x, y).unwrap();
    let (a0, a1) = (150f64.to_radians(), 420f64.to_radians());
    let (p, q) = (rim.evaluate(a0), rim.evaluate(a1));
    let dir = |t: f64| Vec3::new(t.cos(), t.sin(), 0.0);
    // The sides leave along the rim's tangents, turned out by `lean`.
    let half = std::f64::consts::FRAC_PI_2;
    let (e0, e1) = (Point3::new(0.0, -60.0, 0.0), Point3::new(20.0, -55.0, 0.0));
    let pts = [p, e0, e1, q];
    let v = pts.map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
    let s0 = spline(
        p,
        dir(a0 + half - lean) * 15.0,
        e0,
        Vec3::new(-4.0, 15.0, 0.0),
    );
    let s1 = spline(
        e1,
        Vec3::new(4.0, 15.0, 0.0),
        q,
        dir(a1 - half + lean) * 15.0,
    );
    // Round the outline and back along the rim, from `a1` down to `a0`.
    let chord = e0.x() * e1.y() - e0.y() * e1.x();
    let area = 0.5 * (swept(&s0) + chord + swept(&s1) - R * R * (a1 - a0));
    let [s0, s1] = [s0, s1].map(EdgeCurve::NurbsCurve);
    let w = vec![
        OrientedEdge::new(topo.add_edge(Edge::new(v[0], v[1], s0)), true),
        OrientedEdge::new(topo.add_edge(Edge::new(v[1], v[2], EdgeCurve::Line)), true),
        OrientedEdge::new(topo.add_edge(Edge::new(v[2], v[3], s1)), true),
        OrientedEdge::new(
            topo.add_edge(Edge::new(v[0], v[3], EdgeCurve::Circle(rim))),
            false,
        ),
    ];
    let w = topo.add_wire(Wire::new(w, true).unwrap());
    let f = topo.add_face(Face::new(
        w,
        vec![],
        FaceSurface::Plane { normal: up, d: 0.0 },
    ));
    (extrude(topo, f, up, H).unwrap(), area)
}

fn drilled(topo: &mut Topology, solid: SolidId, (x, y): (f64, f64)) -> SolidId {
    let drill = primitives::make_cylinder(topo, BORE, H + 2.0).unwrap();
    transform_solid(topo, drill, &Mat4::translation(x, y, -1.0)).unwrap();
    boolean(topo, BooleanOp::Cut, solid, drill).unwrap()
}

fn posed(topo: &mut Topology, solid: SolidId, turn: f64, mirrored: bool) -> SolidId {
    let solid = if mirrored {
        let at = Point3::new(7.0, 0.0, 0.0);
        mirror(topo, solid, at, Vec3::new(1.0, 0.0, 0.0)).unwrap()
    } else {
        solid
    };
    let about = Mat4::rotation_z(turn) * Mat4::rotation_x(0.4 * turn);
    transform_solid(topo, solid, &about).unwrap();
    solid
}

#[test]
fn an_arm_round_a_disc_fuses_exactly() {
    for lean in [0.003, 0.02, 0.05] {
        for seam in [0.0, PI / 3.0, 2.0, 4.0] {
            for bored in [false, true] {
                for (turn, mirrored) in [(0.0, false), (0.7, false), (0.0, true), (2.1, true)] {
                    let case = format!(
                        "lean {lean}, seam {seam}, bored {bored}, turn {turn}, mirrored {mirrored}"
                    );
                    let mut topo = Topology::new();
                    let (mut arm, area) = arm(&mut topo, lean);
                    let mut disc = primitives::make_cylinder(&mut topo, R, H).unwrap();
                    transform_solid(&mut topo, disc, &Mat4::rotation_z(seam)).unwrap();
                    let mut want = (R * R).mul_add(PI, area) * H;
                    // Two caps of two faces each, the arm's three sides and
                    // the rim left bare.
                    let mut sides = 8;
                    if bored {
                        arm = drilled(&mut topo, arm, (8.0, -45.0));
                        disc = drilled(&mut topo, disc, (0.0, 0.0));
                        want -= 2.0 * PI * BORE * BORE * H;
                        sides += 2;
                    }
                    let arm = posed(&mut topo, arm, turn, mirrored);
                    let disc = posed(&mut topo, disc, turn, mirrored);

                    let result = boolean(&mut topo, BooleanOp::Fuse, arm, disc).unwrap();
                    let volume = measure::solid_volume(&topo, result, 0.01).unwrap();
                    assert!(
                        (volume - want).abs() < 1e-9 * want,
                        "{case}: {volume} for {want}"
                    );
                    // The disc's own seam can part the bare rim in two.
                    let faces = solid_faces(&topo, result).unwrap().len();
                    assert!(
                        (sides..=sides + 1).contains(&faces),
                        "{case}: {faces} faces"
                    );
                    let report = validate::validate_solid(&topo, result).unwrap();
                    assert!(report.is_valid(), "{case}: {:?}", report.issues);
                }
            }
        }
    }
}
