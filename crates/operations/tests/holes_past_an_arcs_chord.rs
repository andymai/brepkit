//! A 10 x 10 x 2 plate whose hole is a disc of radius 2 about (5, 5) less
//! its part past x = 6, with or without a notch to (6.5, 5) on that flat,
//! and a triangular prism from z = 1 to 3 that crosses the plate's top
//! face. The hole's arc runs 240 degrees, so material lies inside the circle
//! on the far side of the arc's chord: beside the notch, and past the flat.
//! The prism's walls there must stay where they bound material.
//!
//! Each boolean runs upright, turned and mirrored.

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use std::f64::consts::PI;

    use brepkit_math::curves::Circle3D;
    use brepkit_math::mat::Mat4;
    use brepkit_math::vec::{Point3, Vec3};
    use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
    use brepkit_operations::classify::{PointClassification, classify_point};
    use brepkit_operations::extrude::extrude;
    use brepkit_operations::measure::solid_volume;
    use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
    use brepkit_operations::transform::transform_solid;
    use brepkit_operations::validate::validate_solid;
    use brepkit_topology::Topology;
    use brepkit_topology::builder::{make_planar_face, make_polygon_wire};
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::face::{Face, FaceSurface};
    use brepkit_topology::solid::SolidId;
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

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

    fn exact() -> BooleanOptions {
        BooleanOptions {
            mesh_fallback: false,
            ..BooleanOptions::default()
        }
    }

    /// The area of the disc of radius 2 past a chord `d` from its centre.
    fn segment(d: f64) -> f64 {
        4.0 * (d / 2.0).acos() - d * (4.0 - d * d).sqrt()
    }

    /// The plate, extruded from a square whose hole is the disc less its
    /// part past x = 6. With `notch`, the hole's flat runs out to
    /// (`notch`, 5) and back.
    fn plate(topo: &mut Topology, notch: Option<f64>) -> SolidId {
        let up = Vec3::new(0.0, 0.0, 1.0);
        let outer = make_polygon_wire(
            topo,
            &[
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(10.0, 0.0, 0.0),
                Point3::new(10.0, 10.0, 0.0),
                Point3::new(0.0, 10.0, 0.0),
            ],
            1e-7,
        )
        .unwrap();
        let circle = Circle3D::with_axes(
            Point3::new(5.0, 5.0, 0.0),
            up,
            2.0,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        )
        .unwrap();
        let r3 = 3.0_f64.sqrt();
        let top = topo.add_vertex(Vertex::new(Point3::new(6.0, 5.0 + r3, 0.0), 1e-7));
        let bottom = topo.add_vertex(Vertex::new(Point3::new(6.0, 5.0 - r3, 0.0), 1e-7));
        let arc = topo.add_edge(Edge::new(top, bottom, EdgeCurve::Circle(circle)));
        let mut edges = Vec::new();
        if let Some(x) = notch {
            let tip = topo.add_vertex(Vertex::new(Point3::new(x, 5.0, 0.0), 1e-7));
            let low = topo.add_edge(Edge::new(bottom, tip, EdgeCurve::Line));
            let high = topo.add_edge(Edge::new(tip, top, EdgeCurve::Line));
            edges.push(OrientedEdge::new(high, false));
            edges.push(OrientedEdge::new(low, false));
        } else {
            let flat = topo.add_edge(Edge::new(bottom, top, EdgeCurve::Line));
            edges.push(OrientedEdge::new(flat, false));
        }
        edges.push(OrientedEdge::new(arc, false));
        let hole = topo.add_wire(Wire::new(edges, true).unwrap());
        let base = topo.add_face(Face::new(
            outer,
            vec![hole],
            FaceSurface::Plane { normal: up, d: 0.0 },
        ));
        extrude(topo, base, up, 2.0).unwrap()
    }

    /// A prism over the triangle `corners`, from z = 1 to 3.
    fn prism(topo: &mut Topology, corners: [(f64, f64); 3]) -> SolidId {
        let points = corners.map(|(x, y)| Point3::new(x, y, 1.0));
        let base = make_planar_face(topo, &points, 1e-7).unwrap();
        extrude(topo, base, Vec3::new(0.0, 0.0, 1.0), 2.0).unwrap()
    }

    /// That `op` of the plate and the prism, placed by `pose`, is valid and
    /// closed, within 1e-9 of `volume`, and holds each of `inside` and none
    /// of `outside`.
    #[allow(clippy::too_many_arguments)]
    fn assert_exact(
        notch: Option<f64>,
        corners: [(f64, f64); 3],
        op: BooleanOp,
        volume: f64,
        (inside, outside): (&[Point3], &[Point3]),
        pose: &Mat4,
        what: &str,
    ) {
        let mut topo = Topology::new();
        let a = plate(&mut topo, notch);
        let b = prism(&mut topo, corners);
        for solid in [a, b] {
            transform_solid(&mut topo, solid, pose).unwrap();
        }
        let result = boolean_with_options(&mut topo, op, a, b, exact())
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        let report = validate_solid(&topo, result).unwrap();
        assert!(report.is_valid(), "{what}: {:?}", report.issues);
        let measured = solid_volume(&topo, result, 1e-4).unwrap();
        assert!(
            (measured - volume).abs() <= 1e-9 * volume,
            "{what}: volume {measured}, expected {volume}"
        );
        assert!(
            is_watertight(&tessellate_solid(&topo, result, 0.01).unwrap()),
            "{what}: open mesh"
        );
        for (points, want) in [
            (inside, PointClassification::Inside),
            (outside, PointClassification::Outside),
        ] {
            for &p in points {
                let read = classify_point(&topo, result, pose.mul_point(p), 0.01, 1e-7).unwrap();
                assert_eq!(read, want, "{what}: at {p:?}");
            }
        }
    }

    /// The prism's walls cross the notch's sides at (6.278, 5 -/+ 0.768) and
    /// run on into the hole. Between the notch and the prism's edge at
    /// (7.2, 5), each wall bounds material inside the circle past the arc's
    /// chord.
    #[test]
    fn a_prism_across_a_notched_holes_sides_is_exact() {
        let r3 = 3.0_f64.sqrt();
        let hole = 4.0 * PI - segment(1.0) + 0.5 * r3;
        let plate_volume = (100.0 - hole) * 2.0;
        // The walls' slope, the notch's, and where they cross.
        let (k, m) = (5.0 / 6.0, 2.0 * r3);
        let x = (m * 6.5 - 7.2 * k) / (m - k);
        let notch_in_prism = k * (1.44 - (7.2 - x).powi(2)) + m * (6.5 - x).powi(2);
        // The prism's footprint past the flat, less the notch, 1 deep.
        let shared = 1.2 - notch_in_prism;
        let corners = [(7.2, 5.0), (5.4, 6.5), (5.4, 3.5)];
        let material_in_prism = Point3::new(6.7, 5.3, 1.5);
        let material_below = Point3::new(6.7, 5.3, 0.5);
        let notch_in_prism = Point3::new(6.3, 5.0, 1.5);
        let notch_below = Point3::new(6.3, 5.0, 0.5);
        let prism_above = Point3::new(5.6, 5.0, 2.5);
        let plate_only = Point3::new(8.0, 8.0, 1.0);
        for (name, pose) in poses() {
            assert_exact(
                Some(6.5),
                corners,
                BooleanOp::Fuse,
                plate_volume + 5.4 - shared,
                (
                    &[
                        material_in_prism,
                        material_below,
                        notch_in_prism,
                        prism_above,
                        plate_only,
                    ],
                    &[notch_below],
                ),
                &pose,
                &format!("fuse, {name}"),
            );
            assert_exact(
                Some(6.5),
                corners,
                BooleanOp::Cut,
                plate_volume - shared,
                (
                    &[material_below, plate_only],
                    &[material_in_prism, notch_in_prism, notch_below, prism_above],
                ),
                &pose,
                &format!("cut, {name}"),
            );
            assert_exact(
                Some(6.5),
                corners,
                BooleanOp::Intersect,
                shared,
                (
                    &[material_in_prism],
                    &[material_below, notch_in_prism, prism_above, plate_only],
                ),
                &pose,
                &format!("common, {name}"),
            );
        }
    }

    /// The prism's walls pass through the ends of the hole's flat, and its
    /// third wall, at x = 5.4, crosses the hole. Between the flat's ends and
    /// the prism's edge at (7.2, 5), each wall bounds material inside the
    /// circle past the chord of the arc the third wall leaves.
    #[test]
    fn a_prism_through_the_ends_of_a_holes_flat_is_exact() {
        let r3 = 3.0_f64.sqrt();
        let plate_volume = (100.0 - (4.0 * PI - segment(1.0))) * 2.0;
        // The prism's footprint less the hole's slice from x = 5.4 to 6,
        // 1 deep.
        let shared = 2.7 * r3 - (segment(0.4) - segment(1.0));
        let corners = [(7.2, 5.0), (5.4, 5.0 + 1.5 * r3), (5.4, 5.0 - 1.5 * r3)];
        let material_in_prism = Point3::new(6.6, 5.8, 1.5);
        let material_below = Point3::new(6.6, 5.8, 0.5);
        let hole_in_prism = Point3::new(5.7, 5.0, 1.5);
        let hole_below = Point3::new(5.7, 5.0, 0.5);
        let plate_only = Point3::new(5.7, 7.3, 1.5);
        for (name, pose) in poses() {
            assert_exact(
                None,
                corners,
                BooleanOp::Fuse,
                plate_volume + 2.0 * 2.7 * r3 - shared,
                (
                    &[material_in_prism, material_below, hole_in_prism, plate_only],
                    &[hole_below],
                ),
                &pose,
                &format!("fuse, {name}"),
            );
            assert_exact(
                None,
                corners,
                BooleanOp::Cut,
                plate_volume - shared,
                (
                    &[material_below, plate_only],
                    &[material_in_prism, hole_in_prism, hole_below],
                ),
                &pose,
                &format!("cut, {name}"),
            );
        }
    }
}
