//! Rounds of a circular rim whose flat ring is narrower than the round: the
//! ball rolls on the ring's other circle and on the wall under the rim. A tall
//! block stands against part of that circle, so that it is two edges.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cylinder, make_sphere, make_torus};
use brepkit_operations::revolve::revolve;
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::make_planar_face_from_wire;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::face::FaceSurface;
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

fn moved(topo: &mut Topology, solid: SolidId, x: f64, y: f64, z: f64) -> SolidId {
    transform_solid(topo, solid, &Mat4::translation(x, y, z)).unwrap();
    solid
}

/// The whole circle of `radius` round the z axis at height `z`.
fn rim(topo: &Topology, solid: SolidId, radius: f64, z: f64) -> EdgeId {
    let mut found = solid_edges(topo, solid).unwrap().into_iter().filter(|&e| {
        let edge = topo.edge(e).unwrap();
        matches!(edge.curve(), EdgeCurve::Circle(c) if (c.radius() - radius).abs() < 1e-9
            && (c.center() - Point3::new(0.0, 0.0, z)).length() < 1e-9)
            && edge.start() == edge.end()
    });
    let rim = found.next().unwrap();
    assert!(found.next().is_none());
    rim
}

/// What lies down to `depth` between the wall, at `wall(depth)` from the axis,
/// and the ball of 5 with its centre at `ball`, turned about the axis.
fn washers(depth: f64, ball: (f64, f64), wall: impl Fn(f64) -> f64) -> f64 {
    const STEPS: u32 = 200_000;
    let step = depth / f64::from(STEPS);
    let area = |k: u32| {
        let d = step * (f64::from(k) + 0.5);
        let arc = ball.0 - (25.0 - (d - ball.1).powi(2)).sqrt();
        arc * arc - wall(d).powi(2)
    };
    std::f64::consts::PI * step * (0..STEPS).map(area).sum::<f64>()
}

/// Rounds the circle of `radius` at `z` of what `build` makes, in three poses,
/// and holds the volume taken off to `removed`, the ring gone for a torus face
/// on each edge of its other circle.
fn check(
    build: impl Fn(&mut Topology) -> SolidId,
    (radius, z): (f64, f64),
    round: f64,
    removed: f64,
) {
    for (name, pose) in [
        ("as built", Mat4::identity()),
        (
            "turned",
            Mat4::translation(-31.0, 12.0, 45.0) * Mat4::rotation_x(0.7) * Mat4::rotation_z(1.9),
        ),
        ("mirrored", Mat4::scale(-1.0, 1.0, 1.0)),
    ] {
        let mut topo = Topology::new();
        let part = build(&mut topo);
        let edge = rim(&topo, part, radius, z);
        transform_solid(&mut topo, part, &pose).unwrap();
        let before = solid_volume(&topo, part, 1e-4).unwrap();
        let faces = solid_faces(&topo, part).unwrap();
        let ring = faces.iter().find_map(|&f| {
            let face = topo.face(f).unwrap();
            let hole = *face.inner_wires().first()?;
            let hole = topo.wire(hole).unwrap().edges();
            (face.surface().is_planar() && hole[0].edge() == edge).then_some(face.outer_wire())
        });
        let bands = topo.wire(ring.unwrap()).unwrap().edges().len();
        assert!(bands > 1, "{name}: the block parts the ring's other circle");
        let result = fillet_v2(&mut topo, part, &[edge], round).unwrap();
        assert!(result.failed.is_empty(), "{name}: {:?}", result.failed);
        let report = validate_solid(&topo, result.solid).unwrap();
        assert!(report.is_valid(), "{name}: {:?}", report.issues);
        let rounded = solid_faces(&topo, result.solid).unwrap();
        assert_eq!(
            rounded.len(),
            faces.len() - 1 + bands,
            "{name}: the ring goes"
        );
        let toruses = rounded
            .iter()
            .filter(|&&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Torus(_)));
        assert_eq!(toruses.count(), bands, "{name}");
        let after = solid_volume(&topo, result.solid, 1e-4).unwrap();
        assert!(
            (before - after - removed).abs() < 1e-5 * removed,
            "{name}: took off {}, not {removed}",
            before - after
        );
        let mesh =
            brepkit_operations::tessellate::tessellate_solid(&topo, result.solid, 0.05).unwrap();
        assert_eq!(
            brepkit_operations::tessellate::boundary_edge_count(&mesh),
            0,
            "{name}: the mesh is open"
        );
    }
}

/// `part` (10 round at its end, at 20) with a block 4 taller standing against
/// its side where `x > 3`.
fn beside_a_block(topo: &mut Topology, part: SolidId) -> SolidId {
    let block = make_box(topo, 15.0, 40.0, 24.0).unwrap();
    let block = moved(topo, block, 3.0, -20.0, 0.0);
    let hole = make_cylinder(topo, 10.0, 30.0).unwrap();
    let hole = moved(topo, hole, 0.0, 0.0, -1.0);
    let block = boolean(topo, BooleanOp::Cut, block, hole).unwrap();
    boolean(topo, BooleanOp::Fuse, part, block).unwrap()
}

fn sleeve(topo: &mut Topology) -> SolidId {
    let rod = make_cylinder(topo, 10.0, 20.0).unwrap();
    let bore = make_cylinder(topo, 7.0, 22.0).unwrap();
    let bore = moved(topo, bore, 0.0, 0.0, -1.0);
    let sleeve = boolean(topo, BooleanOp::Cut, rod, bore).unwrap();
    beside_a_block(topo, sleeve)
}

/// A sleeve's end, 3 wide, its bore's rim rounded at 5: the ball stands on
/// the sleeve's outer rim.
#[test]
fn a_bore_s_rim_in_a_thin_sleeve() {
    let depth = 21.0_f64.sqrt();
    let removed = washers(depth, (12.0, depth), |_| 7.0);
    check(sleeve, (7.0, 20.0), 5.0, removed);
}

/// The wall as a B-spline turned about the axis, its bore widening from 7 at
/// the rim along `rho = 7 + 2 s^2`, `depth = 20 s`.
#[test]
fn a_flared_spline_bore_s_rim() {
    let build = |topo: &mut Topology| {
        let at = |rho: f64, depth: f64| Point3::new(rho, 0.0, 20.0 - depth);
        let corners = [at(7.0, 0.0), at(9.0, 20.0), at(10.0, 20.0), at(10.0, 0.0)]
            .map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
        let flare = NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![at(7.0, 0.0), at(7.0, 10.0), at(9.0, 20.0)],
            vec![1.0; 3],
        )
        .unwrap();
        let curves = [
            EdgeCurve::NurbsCurve(flare),
            EdgeCurve::Line,
            EdgeCurve::Line,
            EdgeCurve::Line,
        ];
        let edges = curves
            .into_iter()
            .enumerate()
            .map(|(k, curve)| {
                let edge = Edge::new(corners[k], corners[(k + 1) % 4], curve);
                OrientedEdge::new(topo.add_edge(edge), true)
            })
            .collect();
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        let face = make_planar_face_from_wire(topo, wire).unwrap();
        let axis = Vec3::new(0.0, 0.0, 1.0);
        let part = revolve(
            topo,
            face,
            Point3::new(0.0, 0.0, 0.0),
            axis,
            std::f64::consts::TAU,
        )
        .unwrap();
        beside_a_block(topo, part)
    };
    // The ball's centre on the circle of 5 round the ring's outer rim, 5 off
    // the flare.
    let gap = |centre: (f64, f64)| {
        (0..=20_000)
            .map(|k| {
                let s = f64::from(k) / 20_000.0;
                let (rho, depth) = (2.0f64.mul_add(s * s, 7.0), 20.0 * s);
                ((rho - centre.0).hypot(depth - centre.1), (rho, depth))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap()
    };
    let centre = |swing: f64| (5.0f64.mul_add(swing.sin(), 10.0), 5.0 * swing.cos());
    let (mut low, mut high) = (0.0_f64, 1.5_f64);
    for _ in 0..60 {
        let mid = 0.5 * (low + high);
        if gap(centre(mid)).0 < 5.0 {
            low = mid;
        } else {
            high = mid;
        }
    }
    let ball = centre(low);
    let contact = gap(ball).1;
    let removed = washers(contact.1, ball, |d| 2.0f64.mul_add((d / 20.0).powi(2), 7.0));
    check(build, (7.0, 20.0), 5.0, removed);
}

/// A bore that widens as it goes down, or narrows, `rho = 7 + slope depth`:
/// the ball rests square on the cone.
#[test]
fn a_tapered_bore_s_rim() {
    for slope in [0.3_f64, 0.05, -0.1] {
        let build = |topo: &mut Topology| {
            let profile = [
                (7.0, 20.0),
                (20.0f64.mul_add(slope, 7.0), 0.0),
                (10.0, 0.0),
                (10.0, 20.0),
            ];
            let profile = if slope < 0.15 {
                profile
            } else {
                [(7.0, 20.0), (9.4, 12.0), (10.0, 12.0), (10.0, 20.0)]
            };
            let corners = profile
                .map(|(rho, z)| topo.add_vertex(Vertex::new(Point3::new(rho, 0.0, z), 1e-7)));
            let edges = (0..4)
                .map(|k| {
                    let edge = Edge::new(corners[k], corners[(k + 1) % 4], EdgeCurve::Line);
                    OrientedEdge::new(topo.add_edge(edge), true)
                })
                .collect();
            let wire = topo.add_wire(Wire::new(edges, true).unwrap());
            let face = make_planar_face_from_wire(topo, wire).unwrap();
            let (at, axis) = (Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0));
            let part = revolve(topo, face, at, axis, std::f64::consts::TAU).unwrap();
            beside_a_block(topo, part)
        };
        // The centre lies 5 off the bore's line, on the circle of 5 round the
        // ring's outer rim: `5 sin s - 5 slope cos s = 5 sec - 3`.
        let sec = slope.hypot(1.0);
        let swing = slope.atan() + ((5.0 * sec - 3.0) / (5.0 * sec)).asin();
        let ball = (5.0f64.mul_add(swing.sin(), 10.0), 5.0 * swing.cos());
        let depth = ball.1 + 5.0 * slope / sec;
        let removed = washers(depth, ball, |d| slope.mul_add(d, 7.0));
        check(build, (7.0, 20.0), 5.0, removed);
    }
}

/// A hole drilled along a chord of the ring, one through the wall, and
/// cavities that no outer face shows, each reach past the round by less than
/// their own radius: refused, wherever they lie round the axis.
#[test]
fn a_ring_with_a_hidden_hole_in_its_round_is_refused() {
    let drill = |topo: &mut Topology| {
        let drill = make_cylinder(topo, 0.5, 40.0).unwrap();
        let along =
            Mat4::translation(-8.427, 20.0, 18.58) * Mat4::rotation_x(std::f64::consts::FRAC_PI_2);
        transform_solid(topo, drill, &along).unwrap();
        drill
    };
    let torus = |topo: &mut Topology| {
        let torus = make_torus(topo, 7.69, 0.5, 32).unwrap();
        moved(topo, torus, 0.0, 0.0, 17.42)
    };
    let ball = |topo: &mut Topology| {
        let ball = make_sphere(topo, 0.45, 32).unwrap();
        let (sin, cos) = 2.0_f64.sin_cos();
        moved(topo, ball, 7.641 * cos, 7.641 * sin, 17.436)
    };
    // Out through the bore's wall, across its seam, over the contact.
    let through = |topo: &mut Topology| {
        let hole = make_cylinder(topo, 0.3, 3.0).unwrap();
        let out = Mat4::translation(5.0, 0.0, 15.6) * Mat4::rotation_y(std::f64::consts::FRAC_PI_2);
        transform_solid(topo, hole, &out).unwrap();
        hole
    };
    let tools = [
        ("drill", drill as fn(&mut Topology) -> SolidId),
        ("through the wall", through),
        ("torus", torus),
        ("ball", ball),
    ];
    for (name, tool) in tools {
        let mut topo = Topology::new();
        let part = sleeve(&mut topo);
        let tool = tool(&mut topo);
        let part = boolean(&mut topo, BooleanOp::Cut, part, tool).unwrap();
        let edge = rim(&topo, part, 7.0, 20.0);
        let refused = fillet_v2(&mut topo, part, &[edge], 5.0);
        assert!(
            refused.is_err() || !refused.unwrap().failed.is_empty(),
            "{name}: rounded into the hole"
        );
    }
}

/// A bore whose wall bows out from the rim, with a closed cavity between the
/// wall and the chord from the rim to the round's contact: the round takes
/// that part off, so it is refused. Without the cavity it is made.
#[test]
fn a_cavity_behind_a_bowed_wall_is_refused() {
    for cavity in [false, true] {
        let mut topo = Topology::new();
        let at = |rho: f64, depth: f64| Point3::new(rho, 0.0, 20.0 - depth);
        let corners = [at(7.0, 0.0), at(6.4, 15.0), at(10.0, 15.0), at(10.0, 0.0)]
            .map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
        let wall = NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![at(7.0, 0.0), at(4.0, 6.0), at(6.4, 15.0)],
            vec![1.0; 3],
        )
        .unwrap();
        let curves = [
            EdgeCurve::NurbsCurve(wall),
            EdgeCurve::Line,
            EdgeCurve::Line,
            EdgeCurve::Line,
        ];
        let edges = curves
            .into_iter()
            .enumerate()
            .map(|(k, curve)| {
                let edge = Edge::new(corners[k], corners[(k + 1) % 4], curve);
                OrientedEdge::new(topo.add_edge(edge), true)
            })
            .collect();
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        let face = make_planar_face_from_wire(&mut topo, wire).unwrap();
        let (origin, axis) = (Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0));
        let mut part = revolve(&mut topo, face, origin, axis, std::f64::consts::TAU).unwrap();
        if cavity {
            // The wall stands 5.94 from the axis there, and the chord 6.31.
            let room = make_box(&mut topo, 0.14, 0.14, 0.14).unwrap();
            let room = moved(&mut topo, room, 6.05, -0.07, 17.13);
            part = boolean(&mut topo, BooleanOp::Cut, part, room).unwrap();
            let inner = topo.solid(part).unwrap().inner_shells().len();
            assert_eq!(inner, 1, "the cavity is closed");
        }
        let edge = rim(&topo, part, 7.0, 20.0);
        let made = fillet_v2(&mut topo, part, &[edge], 7.5);
        let made = made.is_ok_and(|made| made.failed.is_empty());
        assert_eq!(made, !cavity, "cavity: {cavity}");
    }
}

/// A hole drilled across under the ring opens into the round: refused.
#[test]
fn a_ring_with_a_hole_under_it_is_refused() {
    let mut topo = Topology::new();
    let part = sleeve(&mut topo);
    let drill = make_cylinder(&mut topo, 1.0, 30.0).unwrap();
    let across = Mat4::translation(0.0, 0.0, 17.5) * Mat4::rotation_y(std::f64::consts::FRAC_PI_2);
    transform_solid(&mut topo, drill, &across).unwrap();
    let part = boolean(&mut topo, BooleanOp::Cut, part, drill).unwrap();
    let edge = rim(&topo, part, 7.0, 20.0);
    let refused = fillet_v2(&mut topo, part, &[edge], 5.0);
    assert!(refused.is_err() || !refused.unwrap().failed.is_empty());
}
