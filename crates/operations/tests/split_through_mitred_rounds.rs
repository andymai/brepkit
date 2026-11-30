//! A disc with two flats down its sides has its top rim rounded: two pieces
//! of one torus over the arcs and a cylinder over each flat, meeting at
//! mitres. A plane across the rounds, below the top, cuts all four pieces,
//! and each torus piece only along its own arc of the plane's circle, also
//! when one piece runs more than half way round and its box holds the
//! other's arc.
//!
//! The disc's outline is convex, so the rounded top stands at
//! `30 + sqrt(100 - (10 - s)^2)` a distance `s < 10` in from the outline, and
//! the part below a height `z` over 30 holds `30 A(0)` and, from 30 up to
//! `z`, the area `A(s)` of the outline set in by the `s` the top reaches at
//! each height: the disc's radius less `s`, cut by the flats set in by `s`.

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use std::f64::consts::PI;

    use brepkit_math::mat::Mat4;
    use brepkit_math::vec::{Point3, Vec3};
    use brepkit_operations::blend_ops::fillet_v2;
    use brepkit_operations::boolean::{BooleanOp, boolean};
    use brepkit_operations::measure::solid_volume;
    use brepkit_operations::mirror::mirror;
    use brepkit_operations::primitives::{make_box, make_cylinder};
    use brepkit_operations::split::split;
    use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
    use brepkit_operations::transform::transform_solid;
    use brepkit_operations::validate::validate_solid;
    use brepkit_topology::Topology;
    use brepkit_topology::explorer::solid_faces;
    use brepkit_topology::face::FaceSurface;
    use brepkit_topology::solid::SolidId;

    const RADIUS: f64 = 60.0;
    const HEIGHT: f64 = 40.0;
    const ROUND: f64 = 10.0;

    fn block(topo: &mut Topology, from: [f64; 3], to: [f64; 3]) -> SolidId {
        let b = make_box(topo, to[0] - from[0], to[1] - from[1], to[2] - from[2]).unwrap();
        transform_solid(topo, b, &Mat4::translation(from[0], from[1], from[2])).unwrap();
        b
    }

    /// The disc, flattened at `flat` from its axis on the sides `sides` (an
    /// axis, 0 for x or 1 for y, and a sign), its top rim rounded.
    fn rounded_disc(topo: &mut Topology, flat: f64, sides: [(usize, f64); 2]) -> SolidId {
        let mut disc = make_cylinder(topo, RADIUS, HEIGHT).unwrap();
        for (axis, sign) in sides {
            let (a, b) = (sign * flat, sign * (RADIUS + 5.0));
            let mut from = [-RADIUS - 5.0, -RADIUS - 5.0, -5.0];
            let mut to = [RADIUS + 5.0, RADIUS + 5.0, HEIGHT + 5.0];
            (from[axis], to[axis]) = (a.min(b), a.max(b));
            let cutter = block(topo, from, to);
            disc = boolean(topo, BooleanOp::Cut, disc, cutter).unwrap();
        }
        let top = solid_faces(topo, disc)
            .unwrap()
            .into_iter()
            .find(|&f| match topo.face(f).unwrap().surface() {
                FaceSurface::Plane { normal, d } => {
                    normal.z().abs() > 0.5 && (d * normal.z() - HEIGHT).abs() < 1e-9
                }
                _ => false,
            })
            .unwrap();
        let rim: Vec<_> = topo
            .wire(topo.face(top).unwrap().outer_wire())
            .unwrap()
            .edges()
            .iter()
            .map(brepkit_topology::wire::OrientedEdge::edge)
            .collect();
        assert!(rim.len() >= 4, "the arcs and two flats");
        fillet_v2(topo, disc, &rim, ROUND).unwrap().solid
    }

    fn kinds(topo: &Topology, solid: SolidId) -> (usize, usize, usize) {
        let faces = solid_faces(topo, solid).unwrap();
        let count = |want: fn(&FaceSurface) -> bool| {
            faces
                .iter()
                .filter(|&&f| want(topo.face(f).unwrap().surface()))
                .count()
        };
        (
            faces.len(),
            count(|s| matches!(s, FaceSurface::Torus(_))),
            count(|s| matches!(s, FaceSurface::Cylinder(_))),
        )
    }

    /// The mirror plane of the mirrored pose.
    const MIRROR_AT: (f64, f64, f64) = (0.3, 0.0, 0.0);
    const MIRROR_NORMAL: (f64, f64, f64) = (1.0, 0.3, 0.2);

    fn turn() -> Mat4 {
        Mat4::translation(1.0, -2.0, 0.5) * Mat4::rotation_x(0.6) * Mat4::rotation_z(0.4)
    }

    /// A point of the upright disc where the posed disc has it.
    fn posed_point(p: Point3, pose: &str) -> Point3 {
        match pose {
            "turned" => turn().mul_point(p),
            "mirrored" => {
                let at = Point3::new(MIRROR_AT.0, MIRROR_AT.1, MIRROR_AT.2);
                let n = Vec3::new(MIRROR_NORMAL.0, MIRROR_NORMAL.1, MIRROR_NORMAL.2)
                    .normalize()
                    .unwrap();
                p - n * (2.0 * (p - at).dot(n))
            }
            _ => p,
        }
    }

    fn posed(topo: &mut Topology, s: SolidId, pose: &str) -> SolidId {
        match pose {
            "turned" => {
                transform_solid(topo, s, &turn()).unwrap();
                s
            }
            "mirrored" => mirror(
                topo,
                s,
                Point3::new(MIRROR_AT.0, MIRROR_AT.1, MIRROR_AT.2),
                Vec3::new(MIRROR_NORMAL.0, MIRROR_NORMAL.1, MIRROR_NORMAL.2),
            )
            .unwrap(),
            _ => s,
        }
    }

    /// The area of the disc's outline set in by `s`: a disc of radius
    /// `RADIUS - s` less the caps beyond the flats, set in to `flat - s`.
    fn set_in_area(s: f64, flat: f64) -> f64 {
        let (rho, b) = (RADIUS - s, flat - s);
        // The two flats beside each other cut caps that do not meet.
        assert!(b * std::f64::consts::SQRT_2 > rho);
        let cap = rho * rho * (b / rho).acos() - b * (rho * rho - b * b).sqrt();
        PI * rho * rho - 2.0 * cap
    }

    /// The volume of the rounded disc below the height `z`, over 30: the
    /// heights from 30 up are `30 + 10 sin(a)`, where the top reaches
    /// `10 - 10 cos(a)` in from the outline.
    fn volume_below(z: f64, flat: f64) -> f64 {
        let lo = HEIGHT - ROUND;
        let top = ((z - lo) / ROUND).clamp(-1.0, 1.0).asin();
        let f = |a: f64| set_in_area(ROUND * (1.0 - a.cos()), flat) * ROUND * a.cos();
        let n = 2000;
        let step = top / f64::from(n);
        let mut sum = f(0.0) + f(top);
        for k in 1..n {
            sum += f(step * f64::from(k)) * if k % 2 == 1 { 4.0 } else { 2.0 };
        }
        lo.mul_add(set_in_area(0.0, flat), sum * step / 3.0)
    }

    #[test]
    fn a_plane_across_the_rounds_cuts_each_piece() {
        let opposite = [(0, -1.0), (0, 1.0)];
        let beside = [(0, 1.0), (1, 1.0)];
        for pose in ["upright", "turned", "mirrored"] {
            for (flat, sides) in [(58.0, opposite), (50.0, opposite), (58.0, beside)] {
                let case = format!("{pose}, flat {flat} {sides:?}");
                let mut topo = Topology::new();
                let solid = rounded_disc(&mut topo, flat, sides);
                let solid = posed(&mut topo, solid, pose);
                let (_, tori, _) = kinds(&topo, solid);
                assert!(tori >= 2, "{case}: the rim's arcs");
                let whole = solid_volume(&topo, solid, 1e-3).unwrap();
                let cut_at = HEIGHT - 0.4 * ROUND;
                let at = posed_point(Point3::new(0.0, 0.0, cut_at), pose);
                let up = posed_point(Point3::new(0.0, 0.0, cut_at + 1.0), pose) - at;
                let halves = split(&mut topo, solid, at, up).unwrap();
                let mut total = 0.0;
                for (half, name) in [(halves.positive, "top"), (halves.negative, "bottom")] {
                    let report = validate_solid(&topo, half).unwrap();
                    assert!(report.is_valid(), "{case}, {name}: {:?}", report.issues);
                    let mesh = tessellate_solid(&topo, half, 0.05).unwrap();
                    assert!(is_watertight(&mesh), "{case}, {name}: open mesh");
                    let (faces, cut_tori, cylinders) = kinds(&topo, half);
                    // Exact pieces, not a mesh: the cap or the base, the cut,
                    // the torus pieces and the two flats' rounds, and below,
                    // the wall's arcs and two flats.
                    assert!(faces <= 12, "{case}, {name}: {faces} faces");
                    assert_eq!(cut_tori, tori, "{case}, {name}: torus pieces");
                    assert!(cylinders >= 2, "{case}, {name}: {cylinders} cylinders");
                    let volume = solid_volume(&topo, half, 1e-3).unwrap();
                    if name == "bottom" {
                        let want = volume_below(cut_at, flat);
                        assert!(
                            (volume - want).abs() < 1e-5 * want,
                            "{case}: the bottom holds {volume}, the rounded disc below the cut {want}"
                        );
                    }
                    total += volume;
                }
                assert!(
                    (total - whole).abs() < 1e-6 * whole,
                    "{case}: halves hold {total}, the whole {whole}"
                );
                let want = volume_below(HEIGHT, flat);
                assert!(
                    (whole - want).abs() < 1e-5 * want,
                    "{case}: the whole holds {whole}, the rounded disc {want}"
                );
            }
        }
    }
}
