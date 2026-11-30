//! A ring torus, 10 round its axis and 3 round its tube, drilled through its
//! tube by a rod of radius 1 standing at (10, 0) along the axis: its face is
//! the whole torus less the drill's two holes, its outer wire only the
//! torus's seams. A slab from z = 1 to 2 over x > 0 meets it in arcs of two
//! circles, which the face holds, away from its holes.
//!
//! The slab's share is the half of the torus between the two heights, less
//! the drill's column there, wholly inside the tube: at height `z` the torus
//! holds a ring `4 pi R sqrt(r^2 - z^2)` in area, half of it over x > 0.

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use std::f64::consts::PI;

    use brepkit_math::mat::Mat4;
    use brepkit_math::vec::{Point3, Vec3};
    use brepkit_operations::boolean::{BooleanOp, boolean, mesh_fallback_count};
    use brepkit_operations::measure::solid_volume;
    use brepkit_operations::mirror::mirror;
    use brepkit_operations::primitives::{make_box, make_cylinder, make_torus};
    use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
    use brepkit_operations::transform::transform_solid;
    use brepkit_operations::validate::validate_solid;
    use brepkit_topology::Topology;
    use brepkit_topology::explorer::solid_faces;
    use brepkit_topology::face::FaceSurface;
    use brepkit_topology::solid::SolidId;

    const MAJOR: f64 = 10.0;
    const MINOR: f64 = 3.0;

    fn posed(topo: &mut Topology, s: SolidId, pose: &str) -> SolidId {
        match pose {
            "turned" => {
                let m = Mat4::translation(1.0, -2.0, 0.5)
                    * Mat4::rotation_x(0.6)
                    * Mat4::rotation_z(0.4);
                transform_solid(topo, s, &m).unwrap();
                s
            }
            "mirrored" => mirror(
                topo,
                s,
                Point3::new(0.3, 0.0, 0.0),
                Vec3::new(1.0, 0.3, 0.2),
            )
            .unwrap(),
            _ => s,
        }
    }

    fn drilled_torus(topo: &mut Topology) -> SolidId {
        let torus = make_torus(topo, MAJOR, MINOR, 16).unwrap();
        let rod = make_cylinder(topo, 1.0, 10.0).unwrap();
        transform_solid(topo, rod, &Mat4::translation(MAJOR, 0.0, -5.0)).unwrap();
        boolean(topo, BooleanOp::Cut, torus, rod).unwrap()
    }

    /// `int sqrt(r^2 - z^2) dz` from `a` to `b`.
    fn half_chord_integral(r: f64, a: f64, b: f64) -> f64 {
        let f = |z: f64| 0.5 * (z * (r * r - z * z).sqrt() + r * r * (z / r).asin());
        f(b) - f(a)
    }

    #[test]
    fn a_slab_across_a_drilled_torus_takes_its_share() {
        let share = 2.0 * PI * MAJOR * half_chord_integral(MINOR, 1.0, 2.0) - PI;
        for pose in ["upright", "turned", "mirrored"] {
            let mut topo = Topology::new();
            let part = drilled_torus(&mut topo);
            let holed = solid_faces(&topo, part)
                .unwrap()
                .into_iter()
                .filter(|&f| {
                    let face = topo.face(f).unwrap();
                    matches!(face.surface(), FaceSurface::Torus(_)) && face.inner_wires().len() == 2
                })
                .count();
            assert_eq!(holed, 1, "{pose}: the torus face with the drill's holes");
            let part = posed(&mut topo, part, pose);
            let whole = solid_volume(&topo, part, 1e-3).unwrap();
            let mut sum = 0.0;
            for op in [BooleanOp::Intersect, BooleanOp::Cut] {
                let case = format!("{pose} {op:?}");
                let mut topo = topo.clone();
                let slab = make_box(&mut topo, 20.0, 40.0, 1.0).unwrap();
                transform_solid(&mut topo, slab, &Mat4::translation(0.0, -20.0, 1.0)).unwrap();
                let slab = posed(&mut topo, slab, pose);
                let before = mesh_fallback_count();
                let result = boolean(&mut topo, op, part, slab).unwrap();
                assert_eq!(mesh_fallback_count(), before, "{case}: mesh fallback");
                let report = validate_solid(&topo, result).unwrap();
                assert!(report.is_valid(), "{case}: {:?}", report.issues);
                let mesh = tessellate_solid(&topo, result, 0.02).unwrap();
                assert!(is_watertight(&mesh), "{case}: open mesh");
                let volume = solid_volume(&topo, result, 1e-3).unwrap();
                if op == BooleanOp::Intersect {
                    assert!(
                        (volume - share).abs() < 1e-4 * share,
                        "{case}: volume {volume}, its share {share}"
                    );
                }
                sum += volume;
            }
            assert!(
                (sum - whole).abs() < 1e-6 * whole,
                "{pose}: the pieces sum to {sum}, the whole {whole}"
            );
        }
    }
}
