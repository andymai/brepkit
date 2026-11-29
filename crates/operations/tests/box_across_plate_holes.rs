//! A 40 x 40 x 6 plate with seven round holes of radius 1.7, and a box sunk
//! 1 into its top face. The box's two long walls cross four of the holes,
//! and two more holes lie whole in its footprint. The filler cuts each
//! section of the top face at the holes' rims, so a piece of each section
//! runs across a hole from rim to rim. That piece is air, and the top face's
//! split must drop it.
//!
//! Each boolean runs upright, turned and mirrored.

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use std::f64::consts::PI;

    use brepkit_math::mat::Mat4;
    use brepkit_math::vec::Point3;
    use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
    use brepkit_operations::classify::{PointClassification, classify_point};
    use brepkit_operations::measure::solid_volume;
    use brepkit_operations::primitives::{make_box, make_cylinder};
    use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
    use brepkit_operations::transform::transform_solid;
    use brepkit_operations::validate::validate_solid;
    use brepkit_topology::Topology;
    use brepkit_topology::solid::SolidId;

    const RADIUS: f64 = 1.7;

    fn poses() -> [(&'static str, Mat4); 3] {
        [
            ("upright", Mat4::identity()),
            (
                "turned",
                Mat4::translation(3.0, -2.0, 1.0) * Mat4::rotation_x(0.4) * Mat4::rotation_z(0.6),
            ),
            (
                "mirrored",
                Mat4::translation(1.0, 0.5, -2.0) * Mat4::scale(-1.0, 1.0, 1.0),
            ),
        ]
    }

    /// How far the centres of the holes the walls cross lie from 208 in y.
    fn offset() -> f64 {
        5.0 * 3.0_f64.sqrt()
    }

    fn centres() -> [(f64, f64); 7] {
        let h = offset();
        [
            (-5.0, 208.0 + h),
            (5.0, 208.0 + h),
            (-10.0, 208.0),
            (-5.0, 208.0 - h),
            (0.0, 208.0),
            (10.0, 208.0),
            (5.0, 208.0 - h),
        ]
    }

    /// The plate over x in [-20, 20], y in [188, 228] and z in [0, 6], less
    /// its holes, and the box over x in [-48, 8], y in [200, 216] and z in
    /// [5, 16], placed by `pose`.
    fn parts(topo: &mut Topology, pose: &Mat4) -> (SolidId, SolidId) {
        let exact = exact();
        let mut plate = make_box(topo, 40.0, 40.0, 6.0).unwrap();
        transform_solid(topo, plate, &(*pose * Mat4::translation(-20.0, 188.0, 0.0))).unwrap();
        for (x, y) in centres() {
            let rod = make_cylinder(topo, RADIUS, 8.0).unwrap();
            transform_solid(topo, rod, &(*pose * Mat4::translation(x, y, -1.0))).unwrap();
            plate = boolean_with_options(topo, BooleanOp::Cut, plate, rod, exact).unwrap();
        }
        let block = make_box(topo, 56.0, 16.0, 11.0).unwrap();
        transform_solid(topo, block, &(*pose * Mat4::translation(-48.0, 200.0, 5.0))).unwrap();
        (plate, block)
    }

    fn exact() -> BooleanOptions {
        BooleanOptions {
            mesh_fallback: false,
            ..BooleanOptions::default()
        }
    }

    /// The volume the plate and the box share: the box's footprint on the
    /// plate, 28 x 16, 1 deep, less two whole holes and the four segments of
    /// holes past the walls.
    fn overlap() -> f64 {
        let d = offset() - 8.0;
        let segment = RADIUS * RADIUS * (d / RADIUS).acos() - d * (RADIUS * RADIUS - d * d).sqrt();
        28.0 * 16.0 - 2.0 * PI * RADIUS * RADIUS - 4.0 * segment
    }

    /// That `solid` is valid and closed, within 1e-9 of `volume`, and holds
    /// each of `inside` and none of `outside`, placed by `pose`.
    fn assert_exact(
        topo: &Topology,
        solid: SolidId,
        volume: f64,
        (inside, outside): (&[Point3], &[Point3]),
        pose: &Mat4,
        what: &str,
    ) {
        let report = validate_solid(topo, solid).unwrap();
        assert!(report.is_valid(), "{what}: {:?}", report.issues);
        let measured = solid_volume(topo, solid, 1e-4).unwrap();
        assert!(
            (measured - volume).abs() <= 1e-9 * volume,
            "{what}: volume {measured}, expected {volume}"
        );
        assert!(
            is_watertight(&tessellate_solid(topo, solid, 0.01).unwrap()),
            "{what}: open mesh"
        );
        for (points, want) in [
            (inside, PointClassification::Inside),
            (outside, PointClassification::Outside),
        ] {
            for &p in points {
                let read = classify_point(topo, solid, pose.mul_point(p), 0.01, 1e-7).unwrap();
                assert_eq!(read, want, "{what}: at {p:?}");
            }
        }
    }

    #[test]
    fn a_box_whose_walls_cross_a_plates_holes_fuses_exactly() {
        let plate = 40.0 * 40.0 * 6.0 - 7.0 * PI * RADIUS * RADIUS * 6.0;
        let volume = plate + 56.0 * 16.0 * 11.0 - overlap();
        for (name, pose) in poses() {
            let mut topo = Topology::new();
            let (plate, block) = parts(&mut topo, &pose);
            let fused =
                boolean_with_options(&mut topo, BooleanOp::Fuse, plate, block, exact()).unwrap();
            assert_exact(
                &topo,
                fused,
                volume,
                (
                    &[
                        // In the holes inside the footprint, above the box's
                        // floor.
                        Point3::new(-10.0, 208.0, 5.5),
                        Point3::new(-5.0, 215.5, 5.5),
                        Point3::new(5.0, 200.5, 5.5),
                        Point3::new(-15.0, 205.0, 3.0),
                        Point3::new(-30.0, 205.0, 10.0),
                    ],
                    &[
                        // In the same holes below the floor, and past the
                        // walls.
                        Point3::new(-10.0, 208.0, 4.5),
                        Point3::new(-5.0, 215.5, 4.5),
                        Point3::new(-5.0, 217.5, 5.5),
                        Point3::new(5.0, 199.0, 5.5),
                        Point3::new(10.0, 208.0, 3.0),
                    ],
                ),
                &pose,
                &format!("fuse, {name}"),
            );
        }
    }

    #[test]
    fn a_box_whose_walls_cross_a_plates_holes_meets_it_exactly() {
        for (name, pose) in poses() {
            let mut topo = Topology::new();
            let (plate, block) = parts(&mut topo, &pose);
            let common =
                boolean_with_options(&mut topo, BooleanOp::Intersect, plate, block, exact())
                    .unwrap();
            assert_exact(
                &topo,
                common,
                overlap(),
                (
                    &[
                        Point3::new(-15.0, 205.0, 5.5),
                        Point3::new(-5.0, 214.5, 5.5),
                        Point3::new(5.0, 201.5, 5.5),
                    ],
                    &[
                        Point3::new(-10.0, 208.0, 5.5),
                        Point3::new(-5.0, 215.5, 5.5),
                        Point3::new(5.0, 200.5, 5.5),
                        Point3::new(-15.0, 205.0, 4.5),
                    ],
                ),
                &pose,
                &format!("intersect, {name}"),
            );
        }
    }
}
