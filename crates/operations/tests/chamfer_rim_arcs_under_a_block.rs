//! A rod's top rim chamfered where a block stands on the rod's top, narrower
//! than the rod one way and overhanging it a little the other. The rim is in
//! arcs: convex ones on the two crescents of the rod's top beside the block,
//! concave ones where the rod meets the block's overhanging underside. The
//! convex arcs are chamfered, each crescent's bevel cut off square at the
//! block's walls rising from it, and the rod's seam picked with them is
//! skipped. A pick that holds a concave arc is refused.
//!
//! A bevel that would reach anything other than the picked arcs and the walls
//! rising at their ends (another arc of the rim, the rim of a second boss, a
//! bore, the foot of a wall shorter than the chamfer) is not cut this way.

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use brepkit_check::classify::{ClassifyOptions, PointClassification, classify_point};
    use brepkit_math::mat::Mat4;
    use brepkit_math::vec::Point3;
    use brepkit_operations::blend_ops::{all_blended, chamfer_v2};
    use brepkit_operations::boolean::{BooleanOp, boolean};
    use brepkit_operations::chamfer::chamfer;
    use brepkit_operations::measure::solid_volume;
    use brepkit_operations::primitives::{make_box, make_cylinder};
    use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
    use brepkit_operations::transform::transform_solid;
    use brepkit_operations::validate::validate_solid;
    use brepkit_topology::Topology;
    use brepkit_topology::edge::{EdgeCurve, EdgeId};
    use brepkit_topology::explorer::{solid_edges, solid_faces};
    use brepkit_topology::face::FaceSurface;
    use brepkit_topology::solid::SolidId;

    /// The rod's radius and height.
    const R: f64 = 2.5;
    const H: f64 = 5.0;
    /// The block's half-width across x (inside the rod) and the chamfer.
    const HALF: f64 = 1.7;
    const D: f64 = 0.7;

    fn placed_box(topo: &mut Topology, from: [f64; 3], to: [f64; 3]) -> SolidId {
        let b = make_box(topo, to[0] - from[0], to[1] - from[1], to[2] - from[2]).unwrap();
        transform_solid(topo, b, &Mat4::translation(from[0], from[1], from[2])).unwrap();
        b
    }

    /// A rod of radius `R`, `H` tall, with a block `2 HALF` by `2 half_y` by 5
    /// standing on its top, centred on its axis.
    fn rod_under_a_block(topo: &mut Topology, half_y: f64) -> SolidId {
        let rod = make_cylinder(topo, R, H).unwrap();
        let block = make_box(topo, 2.0 * HALF, 2.0 * half_y, 5.0).unwrap();
        transform_solid(topo, block, &Mat4::translation(-HALF, -half_y, H)).unwrap();
        boolean(topo, BooleanOp::Fuse, rod, block).unwrap()
    }

    /// The arcs of radius `radius` round the z axis at height `z`.
    fn arcs_at(topo: &Topology, solid: SolidId, radius: f64, z: f64) -> Vec<EdgeId> {
        solid_edges(topo, solid)
            .unwrap()
            .into_iter()
            .filter(|&e| match topo.edge(e).unwrap().curve() {
                EdgeCurve::Circle(c) => {
                    (c.center().z() - z).abs() < 1e-9
                        && c.center().x().hypot(c.center().y()) < 1e-9
                        && (c.radius() - radius).abs() < 1e-9
                }
                _ => false,
            })
            .collect()
    }

    /// The rod's rim arcs, and its seam (the line along its wall) when `seam`.
    fn rim(topo: &Topology, solid: SolidId, seam: bool) -> Vec<EdgeId> {
        let mut edges = arcs_at(topo, solid, R, H);
        if seam {
            edges.extend(solid_edges(topo, solid).unwrap().into_iter().filter(|&e| {
                let edge = topo.edge(e).unwrap();
                let (a, b) = (
                    topo.vertex(edge.start()).unwrap().point(),
                    topo.vertex(edge.end()).unwrap().point(),
                );
                matches!(edge.curve(), EdgeCurve::Line)
                    && (a.z() - b.z()).abs() > H - 1e-9
                    && (a.x().hypot(a.y()) - R).abs() < 1e-9
            }));
        }
        edges
    }

    /// A point of an arc's edge halfway along it.
    fn midpoint(topo: &Topology, edge: EdgeId) -> Point3 {
        let edge = topo.edge(edge).unwrap();
        let (a, b) = (
            topo.vertex(edge.start()).unwrap().point(),
            topo.vertex(edge.end()).unwrap().point(),
        );
        let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
        edge.curve().evaluate_with_endpoints(0.5 * (t0 + t1), a, b)
    }

    /// The edges of `edges` whose midpoint lies beyond the block's walls at
    /// `x = +-half`: of a rim, its convex arcs (and its seam, at `+x`).
    fn beside_the_block(topo: &Topology, edges: &[EdgeId], half: f64) -> Vec<EdgeId> {
        edges
            .iter()
            .copied()
            .filter(|&e| midpoint(topo, e).x().abs() > half)
            .collect()
    }

    fn classify(topo: &Topology, solid: SolidId, p: Point3) -> PointClassification {
        classify_point(topo, solid, p, &ClassifyOptions::default()).unwrap()
    }

    /// The crescents' bevel: `(r - (R - D))` deep over the part of each ring of
    /// radius `r` outside the block, `4 acos(HALF / r)` of a turn.
    fn crescents_bevel() -> f64 {
        let n = 4000;
        let (lo, hi) = (R - D, R);
        let f = |r: f64| (r - lo) * r * 4.0 * (HALF / r).acos();
        let h = (hi - lo) / f64::from(n);
        let mut sum = f(lo) + f(hi);
        for k in 1..n {
            sum += f(lo + h * f64::from(k)) * if k % 2 == 1 { 4.0 } else { 2.0 };
        }
        sum * h / 3.0
    }

    fn chamfered(seam: bool) {
        let mut topo = Topology::new();
        let part = rod_under_a_block(&mut topo, R + 0.2);
        let edges = beside_the_block(&topo, &rim(&topo, part, seam), HALF);
        assert!(edges.len() >= 2, "the convex arcs: {}", edges.len());
        let before = solid_volume(&topo, part, 0.01).unwrap();
        let result = chamfer(&mut topo, part, &edges, D).unwrap();
        let report = validate_solid(&topo, result).unwrap();
        assert!(report.is_valid(), "{:?}", report.issues);
        let mesh = tessellate_solid(&topo, result, 0.05).unwrap();
        assert!(is_watertight(&mesh), "mesh not watertight");
        let removed = before - solid_volume(&topo, result, 0.01).unwrap();
        let want = crescents_bevel();
        assert!(
            (removed - want).abs() < 1e-6 * want,
            "took off {removed}, want {want}"
        );
        let cones = solid_faces(&topo, result)
            .unwrap()
            .into_iter()
            .filter(|&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Cone(_)))
            .count();
        assert_eq!(cones, 2, "a cone on each crescent");
    }

    #[test]
    fn the_convex_arcs_beside_an_overhanging_block_are_chamfered() {
        chamfered(false);
    }

    #[test]
    fn the_rods_seam_picked_with_the_convex_arcs_is_skipped() {
        chamfered(true);
    }

    /// The whole rim holds the arcs under the overhang, which this chamfer
    /// cannot cut, whether the overhang is narrower than the chamfer or wider.
    /// The call returns the blend engine's error, and no solid with those arcs
    /// sharp.
    #[test]
    fn a_pick_with_an_arc_under_the_overhang_is_refused() {
        for (half_y, seam) in [(R + 0.2, false), (R + 0.2, true), (R + 1.5, false)] {
            let mut topo = Topology::new();
            let part = rod_under_a_block(&mut topo, half_y);
            let edges = rim(&topo, part, seam);
            assert!(edges.len() >= 4, "the rim in arcs: {}", edges.len());
            let blended = chamfer_v2(&mut topo, part, &edges, D, D)
                .and_then(all_blended)
                .map_err(|e| e.to_string());
            let message = chamfer(&mut topo, part, &edges, D)
                .map_err(|e| e.to_string())
                .expect_err("a pick with an arc under the overhang");
            assert_eq!(Err(message), blended.map(|_| ()), "{half_y} {seam}");
        }
    }

    /// Two blocks overhang the rod at +y and -y, so the rod's top is one face
    /// with a convex arc at +x and another at -x. With the arc at +x alone
    /// picked, the arc at -x keeps its edge.
    #[test]
    fn an_arc_left_out_of_the_pick_keeps_its_edge() {
        let mut topo = Topology::new();
        let rod = make_cylinder(&mut topo, R, H).unwrap();
        let north = placed_box(&mut topo, [-1.0, 1.5, H], [1.0, 2.7, H + 5.0]);
        let south = placed_box(&mut topo, [-1.0, -2.7, H], [1.0, -1.5, H + 5.0]);
        let part = boolean(&mut topo, BooleanOp::Fuse, rod, north).unwrap();
        let part = boolean(&mut topo, BooleanOp::Fuse, part, south).unwrap();
        let edges: Vec<EdgeId> = arcs_at(&topo, part, R, H)
            .into_iter()
            .filter(|&e| midpoint(&topo, e).x() > 1.0)
            .collect();
        assert!(!edges.is_empty(), "the +x arc");
        if let Ok(result) = chamfer(&mut topo, part, &edges, D) {
            for (x, want) in [
                (2.3, PointClassification::Outside),
                (-2.3, PointClassification::Inside),
            ] {
                let at = Point3::new(x, 0.0, H - 0.2);
                assert_eq!(classify(&topo, result, at), want, "{at:?}");
            }
        }
    }

    /// Two bosses of one height fused side by side, the rim of their top an
    /// arc of each boss. The first boss's arc picked alone, its bevel stays
    /// off the second boss, inside which its circle runs on.
    #[test]
    fn a_bosss_arc_leaves_the_boss_beside_it_whole() {
        let mut topo = Topology::new();
        let a = make_cylinder(&mut topo, R, H).unwrap();
        let b = make_cylinder(&mut topo, R, H).unwrap();
        transform_solid(&mut topo, b, &Mat4::translation(3.0, 0.0, 0.0)).unwrap();
        let part = boolean(&mut topo, BooleanOp::Fuse, a, b).unwrap();
        let edges: Vec<EdgeId> = arcs_at(&topo, part, R, H)
            .into_iter()
            .filter(|&e| {
                let m = midpoint(&topo, e);
                (m.x() - 3.0).hypot(m.y()) > R
            })
            .collect();
        assert!(!edges.is_empty(), "the first boss's arc");
        if let Ok(result) = chamfer(&mut topo, part, &edges, D) {
            let inside_b = Point3::new(2.3, 0.0, H - 0.2);
            assert_eq!(
                classify(&topo, result, inside_b),
                PointClassification::Inside,
                "a groove in the second boss"
            );
        }
    }

    /// The rod as a boss 0.5 tall on a plate, the block on its top: a bevel
    /// 0.7 down its wall would run on into the plate.
    #[test]
    fn a_wall_shorter_than_the_chamfer_is_not_bevelled_into_the_plate() {
        let mut topo = Topology::new();
        let plate = placed_box(&mut topo, [-10.0, -10.0, 0.0], [10.0, 10.0, 5.0]);
        let boss = make_cylinder(&mut topo, R, 0.5).unwrap();
        transform_solid(&mut topo, boss, &Mat4::translation(0.0, 0.0, 5.0)).unwrap();
        let block = placed_box(&mut topo, [-HALF, -R - 0.2, 5.5], [HALF, R + 0.2, 10.5]);
        let part = boolean(&mut topo, BooleanOp::Fuse, plate, boss).unwrap();
        let part = boolean(&mut topo, BooleanOp::Fuse, part, block).unwrap();
        let edges = beside_the_block(&topo, &arcs_at(&topo, part, R, 5.5), HALF);
        assert!(edges.len() >= 2, "the boss's convex arcs");
        if let Ok(result) = chamfer(&mut topo, part, &edges, D) {
            let in_plate = Point3::new(2.45, 0.0, 4.95);
            assert_eq!(
                classify(&topo, result, in_plate),
                PointClassification::Inside,
                "a groove in the plate"
            );
        }
    }

    /// The rod bored to a wall 0.4 thick: a bevel 0.7 across its top would
    /// run on into the bore.
    #[test]
    fn a_tube_thinner_than_the_chamfer_is_not_bevelled_into_its_bore() {
        let mut topo = Topology::new();
        let rod = make_cylinder(&mut topo, R, H).unwrap();
        let bore = make_cylinder(&mut topo, 2.1, H + 2.0).unwrap();
        transform_solid(&mut topo, bore, &Mat4::translation(0.0, 0.0, -1.0)).unwrap();
        let tube = boolean(&mut topo, BooleanOp::Cut, rod, bore).unwrap();
        let block = placed_box(&mut topo, [-HALF, -R - 0.2, H], [HALF, R + 0.2, H + 5.0]);
        let part = boolean(&mut topo, BooleanOp::Fuse, tube, block).unwrap();
        let edges = beside_the_block(&topo, &arcs_at(&topo, part, R, H), HALF);
        assert!(edges.len() >= 2, "the tube's convex arcs");
        if let Ok(result) = chamfer(&mut topo, part, &edges, D) {
            let in_wall = Point3::new(2.2, 0.0, H - 0.2);
            assert_eq!(
                classify(&topo, result, in_wall),
                PointClassification::Inside,
                "the wall bevelled into the bore"
            );
        }
    }

    /// A blind hole drilled up the rod's axis, its floor's rim picked with
    /// the top rim's convex arcs: the floor runs in from its rim to the axis, so a chamfer
    /// fits on it, and the call does not return with the rim left as it was.
    #[test]
    fn a_blind_holes_floor_rim_is_not_left() {
        let mut topo = Topology::new();
        let part = rod_under_a_block(&mut topo, R + 0.2);
        let drill = make_cylinder(&mut topo, 0.8, 3.0).unwrap();
        transform_solid(&mut topo, drill, &Mat4::translation(0.0, 0.0, -1.0)).unwrap();
        let part = boolean(&mut topo, BooleanOp::Cut, part, drill).unwrap();
        let mut edges = beside_the_block(&topo, &rim(&topo, part, false), HALF);
        let floor = arcs_at(&topo, part, 0.8, 2.0);
        assert!(!floor.is_empty(), "the floor's rim");
        edges.extend(floor);
        if let Ok(result) = chamfer(&mut topo, part, &edges, D) {
            let in_corner = Point3::new(0.7, 0.0, 1.9);
            assert_eq!(
                classify(&topo, result, in_corner),
                PointClassification::Inside,
                "the floor's rim was left as it was"
            );
        }
    }

    /// A rod of radius 1 under a block: the chamfer's ring cannot be built
    /// (its section reaches across the axis), and the call returns the blend
    /// engine's own error.
    #[test]
    fn a_ring_that_cannot_be_built_keeps_the_blend_engines_error() {
        let mut topo = Topology::new();
        let rod = make_cylinder(&mut topo, 1.0, H).unwrap();
        let block = placed_box(&mut topo, [-0.5, -1.2, H], [0.5, 1.2, H + 5.0]);
        let part = boolean(&mut topo, BooleanOp::Fuse, rod, block).unwrap();
        let edges = beside_the_block(&topo, &arcs_at(&topo, part, 1.0, H), 0.5);
        assert!(edges.len() >= 2, "the rim's convex arcs");
        let blended = chamfer_v2(&mut topo, part, &edges, D, D)
            .and_then(all_blended)
            .map_err(|e| e.to_string());
        let message = chamfer(&mut topo, part, &edges, D)
            .map_err(|e| e.to_string())
            .expect_err("a chamfer whose ring cannot be built");
        assert!(!message.contains("revolve"), "{message}");
        assert_eq!(Err(message), blended.map(|_| ()));
    }
}
