//! A pocket's rim edge chamfered between two notches cut off the rim, each
//! notch exactly as deep as the chamfer is wide and narrower than it: the
//! bevel ends on the notches' walls, its end triangles reaching past them.
//! The plate is drilled too, so the body has a curved edge. The chamfer
//! takes off its prism, half the distances' product along the edge.

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use brepkit_check::classify::{ClassifyOptions, PointClassification, classify_point};
    use brepkit_math::mat::Mat4;
    use brepkit_math::vec::{Point3, Vec3};
    use brepkit_operations::boolean::{BooleanOp, boolean};
    use brepkit_operations::chamfer::{chamfer, chamfer_two_on};
    use brepkit_operations::measure::solid_volume;
    use brepkit_operations::mirror::mirror;
    use brepkit_operations::primitives::{make_box, make_cylinder};
    use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
    use brepkit_operations::transform::transform_solid;
    use brepkit_operations::validate::validate_solid;
    use brepkit_topology::Topology;
    use brepkit_topology::adjacency::AdjacencyIndex;
    use brepkit_topology::edge::EdgeId;
    use brepkit_topology::explorer::{solid_edges, solid_faces};
    use brepkit_topology::face::{FaceId, FaceSurface};
    use brepkit_topology::solid::SolidId;

    /// The chamfer's width, and the notches' depth.
    const D: f64 = 5.0;

    fn cut_box(topo: &mut Topology, part: SolidId, at: [f64; 3], size: [f64; 3]) -> SolidId {
        let tool = make_box(topo, size[0], size[1], size[2]).unwrap();
        transform_solid(topo, tool, &Mat4::translation(at[0], at[1], at[2])).unwrap();
        boolean(topo, BooleanOp::Cut, part, tool).unwrap()
    }

    /// A point of the upright plate where the plate stands: upright, or
    /// mirrored in the plane `y = 0`.
    fn placed(p: Point3, mirrored: bool) -> Point3 {
        if mirrored {
            Point3::new(p.x(), -p.y(), p.z())
        } else {
            p
        }
    }

    /// The straight edge of `solid` from `a` to `b`, either way round.
    fn edge_between(topo: &Topology, solid: SolidId, a: Point3, b: Point3) -> EdgeId {
        solid_edges(topo, solid)
            .unwrap()
            .into_iter()
            .find(|&e| {
                let edge = topo.edge(e).unwrap();
                let (p, q) = (
                    topo.vertex(edge.start()).unwrap().point(),
                    topo.vertex(edge.end()).unwrap().point(),
                );
                let near = |u: Point3, v: Point3| (u - v).length() < 1e-9;
                (near(p, a) && near(q, b)) || (near(p, b) && near(q, a))
            })
            .expect("the edge")
    }

    /// A 100 x 60 x 20 plate with a pocket 10 deep (x 10..90, y 10..40), two
    /// notches `D` deep and 4 wide off its rim at y = 40 (x 10..20 and 60..70),
    /// and a bore, mirrored in `y = 0` when `mirrored`. Returns the plate and
    /// the rim edge between the notches.
    fn notched_pocket_placed(topo: &mut Topology, mirrored: bool) -> (SolidId, EdgeId) {
        let plate = make_box(topo, 100.0, 60.0, 20.0).unwrap();
        let plate = cut_box(topo, plate, [10.0, 10.0, 10.0], [80.0, 30.0, 11.0]);
        let plate = cut_box(topo, plate, [10.0, 39.0, 20.0 - D], [10.0, 5.0, D + 1.0]);
        let plate = cut_box(topo, plate, [60.0, 39.0, 20.0 - D], [10.0, 5.0, D + 1.0]);
        let drill = make_cylinder(topo, 3.0, 22.0).unwrap();
        transform_solid(topo, drill, &Mat4::translation(90.0, 50.0, -1.0)).unwrap();
        let plate = boolean(topo, BooleanOp::Cut, plate, drill).unwrap();
        let plate = if mirrored {
            mirror(
                topo,
                plate,
                Point3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            )
            .unwrap()
        } else {
            plate
        };
        let edge = edge_between(
            topo,
            plate,
            placed(Point3::new(20.0, 40.0, 20.0), mirrored),
            placed(Point3::new(60.0, 40.0, 20.0), mirrored),
        );
        (plate, edge)
    }

    fn notched_pocket(topo: &mut Topology) -> (SolidId, EdgeId) {
        notched_pocket_placed(topo, false)
    }

    fn check(topo: &Topology, before: f64, result: SolidId, want: f64, label: &str) {
        let report = validate_solid(topo, result).unwrap();
        assert!(report.is_valid(), "{label}: {:?}", report.issues);
        let mesh = tessellate_solid(topo, result, 0.05).unwrap();
        assert!(is_watertight(&mesh), "{label}: mesh not watertight");
        let removed = before - solid_volume(topo, result, 0.01).unwrap();
        assert!(
            (removed - want).abs() < 1e-6 * want,
            "{label}: took off {removed}, want {want}"
        );
    }

    /// The face of `edge` that is a plane standing upright (the pocket's
    /// wall), or the other one (the plate's top).
    fn face_of(topo: &Topology, solid: SolidId, edge: EdgeId, upright: bool) -> FaceId {
        let faces = solid_faces(topo, solid).unwrap();
        let adjacency = AdjacencyIndex::build_from_faces(topo, &faces).unwrap();
        adjacency
            .faces_for_edge(edge)
            .iter()
            .copied()
            .find(|&f| {
                matches!(topo.face(f).unwrap().surface(),
                    FaceSurface::Plane { normal, .. } if (normal.z().abs() < 0.5) == upright)
            })
            .unwrap()
    }

    #[test]
    fn a_rim_edge_between_notches_as_deep_as_the_chamfer_is_chamfered() {
        let mut topo = Topology::new();
        let (plate, edge) = notched_pocket(&mut topo);
        let before = solid_volume(&topo, plate, 0.01).unwrap();
        let result = chamfer(&mut topo, plate, &[edge], D).unwrap();
        check(&topo, before, result, 0.5 * D * D * 40.0, "equal");
    }

    #[test]
    fn a_rim_edge_between_notches_takes_two_distances() {
        let mut topo = Topology::new();
        let (plate, edge) = notched_pocket(&mut topo);
        let before = solid_volume(&topo, plate, 0.01).unwrap();
        // 5 down the pocket's wall, 3 across the top.
        let wall = face_of(&topo, plate, edge, true);
        let result = chamfer_two_on(&mut topo, plate, &[(edge, wall)], D, 3.0).unwrap();
        check(&topo, before, result, 0.5 * D * 3.0 * 40.0, "two distances");
    }

    /// With the wall as the reference, the bevel runs from 5 down the wall
    /// to 3 across the top: `(40, 40.5, 16)` lies above it, cut away, and
    /// `(40, 44, 19.5)` beyond its contact on the top, kept. With the top as
    /// the reference it runs from 3 down the wall to 5 across the top, which
    /// keeps the first and cuts the second.
    #[test]
    fn each_reference_face_takes_the_first_distance() {
        for mirrored in [false, true] {
            for wall_first in [true, false] {
                let label = format!("mirrored {mirrored}, wall reference {wall_first}");
                let mut topo = Topology::new();
                let (plate, edge) = notched_pocket_placed(&mut topo, mirrored);
                let before = solid_volume(&topo, plate, 0.01).unwrap();
                let reference = face_of(&topo, plate, edge, wall_first);
                let result =
                    chamfer_two_on(&mut topo, plate, &[(edge, reference)], D, 3.0).unwrap();
                check(&topo, before, result, 0.5 * D * 3.0 * 40.0, &label);
                let (low, high) = if wall_first {
                    (PointClassification::Outside, PointClassification::Inside)
                } else {
                    (PointClassification::Inside, PointClassification::Outside)
                };
                for (p, want) in [
                    (Point3::new(40.0, 40.5, 16.0), low),
                    (Point3::new(40.0, 44.0, 19.5), high),
                ] {
                    let at = placed(p, mirrored);
                    let got =
                        classify_point(&topo, result, at, &ClassifyOptions::default()).unwrap();
                    assert_eq!(got, want, "{label}: {at:?}");
                }
            }
        }
    }

    /// A rib 0.499 wide, 10 long and 10 tall on a drilled block: a chamfer
    /// of 0.5 runs 0.001 past the rib's top and ends on its far wall. Its
    /// bevel takes off 0.000005 less than its prism, inside the volume's
    /// tolerance, so the prism's contact is read against the top itself.
    #[test]
    fn a_bevel_a_thousandth_wider_than_the_rib_is_refused() {
        let mut topo = Topology::new();
        let block = make_box(&mut topo, 150.0, 100.0, 100.0).unwrap();
        let drill = make_cylinder(&mut topo, 3.0, 102.0).unwrap();
        transform_solid(&mut topo, drill, &Mat4::translation(20.0, 20.0, -1.0)).unwrap();
        let block = boolean(&mut topo, BooleanOp::Cut, block, drill).unwrap();
        let rib = make_box(&mut topo, 0.499, 10.0, 10.0).unwrap();
        transform_solid(&mut topo, rib, &Mat4::translation(50.0, 45.0, 100.0)).unwrap();
        let part = boolean(&mut topo, BooleanOp::Fuse, block, rib).unwrap();
        let edge = edge_between(
            &topo,
            part,
            Point3::new(50.0, 45.0, 110.0),
            Point3::new(50.0, 55.0, 110.0),
        );
        let got = chamfer(&mut topo, part, &[edge], 0.5);
        assert!(got.is_err(), "a chamfer wider than the rib: {got:?}");
    }

    /// A rib 0.4995 wide and 10000 long: a chamfer of 0.5 runs 0.0005 past
    /// its top. The strip's tolerance across the face must not grow with the
    /// edge's length, which would read the far wall as clear of the bevel.
    #[test]
    fn a_bevel_a_little_wider_than_a_long_rib_is_refused() {
        let mut topo = Topology::new();
        let block = make_box(&mut topo, 150.0, 10100.0, 100.0).unwrap();
        let drill = make_cylinder(&mut topo, 3.0, 102.0).unwrap();
        transform_solid(&mut topo, drill, &Mat4::translation(20.0, 20.0, -1.0)).unwrap();
        let block = boolean(&mut topo, BooleanOp::Cut, block, drill).unwrap();
        let rib = make_box(&mut topo, 0.4995, 10000.0, 10.0).unwrap();
        transform_solid(&mut topo, rib, &Mat4::translation(50.0, 45.0, 100.0)).unwrap();
        let part = boolean(&mut topo, BooleanOp::Fuse, block, rib).unwrap();
        let edge = edge_between(
            &topo,
            part,
            Point3::new(50.0, 45.0, 110.0),
            Point3::new(50.0, 10045.0, 110.0),
        );
        let got = chamfer(&mut topo, part, &[edge], 0.5);
        assert!(got.is_err(), "a chamfer wider than the rib: {got:?}");
    }

    /// A rib 0.49 wide, 10 long and 10 tall on a large drilled block,
    /// chamfered at 0.5 with the block's top front edge, 150 long: the rib's
    /// bevel runs past its top by 0.01 and takes off 0.0005 less than its
    /// prism, which the front edge's bevel, 18.75 of the 20 the prisms hold,
    /// does not make up for.
    #[test]
    fn a_bevel_wider_than_the_rib_is_refused_beside_a_long_edge() {
        let mut topo = Topology::new();
        let block = make_box(&mut topo, 150.0, 100.0, 100.0).unwrap();
        let drill = make_cylinder(&mut topo, 3.0, 102.0).unwrap();
        transform_solid(&mut topo, drill, &Mat4::translation(20.0, 20.0, -1.0)).unwrap();
        let block = boolean(&mut topo, BooleanOp::Cut, block, drill).unwrap();
        let rib = make_box(&mut topo, 0.49, 10.0, 10.0).unwrap();
        transform_solid(&mut topo, rib, &Mat4::translation(50.0, 45.0, 100.0)).unwrap();
        let part = boolean(&mut topo, BooleanOp::Fuse, block, rib).unwrap();
        let edges = [
            edge_between(
                &topo,
                part,
                Point3::new(50.0, 45.0, 110.0),
                Point3::new(50.0, 55.0, 110.0),
            ),
            edge_between(
                &topo,
                part,
                Point3::new(0.0, 0.0, 100.0),
                Point3::new(150.0, 0.0, 100.0),
            ),
        ];
        let got = chamfer(&mut topo, part, &edges, 0.5);
        assert!(got.is_err(), "a chamfer wider than the rib: {got:?}");
    }

    /// A rib 0.35 wide, 10 long and 10 tall on a large drilled block: a
    /// chamfer of 0.5 runs past the rib's top, so it has no chamfer. Its
    /// bevel's prism reaches past the rib's far side, and the material it
    /// takes off falls short of the prism by 0.1125, under a tenth of a
    /// millionth of the block.
    #[test]
    fn a_bevel_wider_than_the_rib_it_runs_across_is_refused() {
        let mut topo = Topology::new();
        let block = make_box(&mut topo, 150.0, 100.0, 100.0).unwrap();
        let drill = make_cylinder(&mut topo, 3.0, 102.0).unwrap();
        transform_solid(&mut topo, drill, &Mat4::translation(20.0, 20.0, -1.0)).unwrap();
        let block = boolean(&mut topo, BooleanOp::Cut, block, drill).unwrap();
        let rib = make_box(&mut topo, 0.35, 10.0, 10.0).unwrap();
        transform_solid(&mut topo, rib, &Mat4::translation(50.0, 45.0, 100.0)).unwrap();
        let part = boolean(&mut topo, BooleanOp::Fuse, block, rib).unwrap();
        let edge = edge_between(
            &topo,
            part,
            Point3::new(50.0, 45.0, 110.0),
            Point3::new(50.0, 55.0, 110.0),
        );
        let got = chamfer(&mut topo, part, &[edge], 0.5);
        assert!(got.is_err(), "a chamfer wider than the rib: {got:?}");
    }
}
