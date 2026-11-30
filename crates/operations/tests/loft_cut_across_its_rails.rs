//! A smooth loft through three squares, of half-widths 4, 6 and 4 at z = 0,
//! 5 and 10, has four B-spline side faces and four rails of degree two
//! between them: each side runs at half-width `h(z) = 6 - 0.08 (z - 5)^2`.
//! A box cutting the loft across its rails leaves sections on the sides that
//! end on the rails. Where a side has a hole (the loft drilled through two
//! sides first), its outline reaches the splitter whole, and its rails split
//! at the vertices their pave images carry. Each cut is exact, valid and at
//! its volume in closed form, upright, turned and mirrored.

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use std::f64::consts::{FRAC_PI_2, PI};

    use brepkit_math::mat::Mat4;
    use brepkit_math::vec::Point3;
    use brepkit_operations::boolean::{BooleanOp, boolean, mesh_fallback_count};
    use brepkit_operations::loft::loft_smooth;
    use brepkit_operations::measure::solid_volume;
    use brepkit_operations::primitives::{make_box, make_cylinder};
    use brepkit_operations::transform::transform_solid;
    use brepkit_operations::validate::validate_solid;
    use brepkit_topology::Topology;
    use brepkit_topology::builder::make_planar_face;
    use brepkit_topology::edge::EdgeCurve;
    use brepkit_topology::explorer::solid_edges;
    use brepkit_topology::face::FaceId;
    use brepkit_topology::solid::SolidId;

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

    fn square(topo: &mut Topology, pose: Mat4, half: f64, z: f64) -> FaceId {
        let corners = [(-half, -half), (half, -half), (half, half), (-half, half)]
            .map(|(x, y)| pose.mul_point(Point3::new(x, y, z)));
        make_planar_face(topo, &corners, 1e-7).unwrap()
    }

    fn loft(topo: &mut Topology, pose: Mat4) -> SolidId {
        let profiles = [
            square(topo, pose, 4.0, 0.0),
            square(topo, pose, 6.0, 5.0),
            square(topo, pose, 4.0, 10.0),
        ];
        let solid = loft_smooth(topo, &profiles).unwrap();
        let rails = solid_edges(topo, solid)
            .unwrap()
            .into_iter()
            .filter(|&e| {
                matches!(topo.edge(e).unwrap().curve(), EdgeCurve::NurbsCurve(n) if n.degree() == 2)
            })
            .count();
        assert_eq!(rails, 4);
        solid
    }

    /// The loft's volume up to height `top`: the integral of `(2 h(z))^2`.
    fn volume_below(top: f64) -> f64 {
        let at = |u: f64| 36.0 * u - 0.32 * u.powi(3) + 0.00128 * u.powi(5);
        4.0 * (at(top - 5.0) - at(-5.0))
    }

    /// The bore of radius 1 along x at z = 5: over its disc each point runs
    /// `2 h(z)` through the loft, `12 pi - 0.04 pi` in all.
    const BORE: f64 = 11.96 * PI;

    fn bored(topo: &mut Topology, pose: Mat4) -> SolidId {
        let solid = loft(topo, pose);
        let rod = make_cylinder(topo, 1.0, 20.0).unwrap();
        let along_x = Mat4::translation(-10.0, 0.0, 5.0) * Mat4::rotation_y(FRAC_PI_2);
        transform_solid(topo, rod, &(pose * along_x)).unwrap();
        boolean(topo, BooleanOp::Cut, solid, rod).unwrap()
    }

    /// The box over everything above z = `from`.
    fn cap(topo: &mut Topology, pose: Mat4, from: f64) -> SolidId {
        let b = make_box(topo, 40.0, 40.0, 20.0).unwrap();
        transform_solid(topo, b, &(pose * Mat4::translation(-20.0, -20.0, from))).unwrap();
        b
    }

    fn check(name: &str, topo: &Topology, solid: SolidId, before: u64, want: f64) {
        assert_eq!(mesh_fallback_count(), before, "{name}: fell back to a mesh");
        let report = validate_solid(topo, solid).unwrap();
        assert!(report.is_valid(), "{name}: {:?}", report.issues);
        let v = solid_volume(topo, solid, 1e-3).unwrap();
        assert!((v - want).abs() < 1e-6 * want, "{name}: {v} vs {want}");
    }

    /// One test, as the fallback count is shared by every test running.
    #[test]
    fn a_box_cuts_a_lofts_rails_bored_or_not() {
        for (name, pose) in poses() {
            for top in [3.0, 7.0] {
                let mut topo = Topology::new();
                let solid = loft(&mut topo, pose);
                let tool = cap(&mut topo, pose, top);
                let before = mesh_fallback_count();
                let out = boolean(&mut topo, BooleanOp::Cut, solid, tool).unwrap();
                let what = format!("{name}, cut at z = {top}");
                check(&what, &topo, out, before, volume_below(top));
            }
            let mut topo = Topology::new();
            let before = mesh_fallback_count();
            let solid = bored(&mut topo, pose);
            check(
                &format!("{name}, bored"),
                &topo,
                solid,
                before,
                volume_below(10.0) - BORE,
            );
            let tool = cap(&mut topo, pose, 7.0);
            let out = boolean(&mut topo, BooleanOp::Cut, solid, tool).unwrap();
            check(
                &format!("{name}, bored and cut at z = 7"),
                &topo,
                out,
                before,
                volume_below(7.0) - BORE,
            );
        }
    }
}
