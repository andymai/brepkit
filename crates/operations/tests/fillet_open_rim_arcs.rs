//! A round of the rim where two faces of revolution about one axis meet, on
//! a quarter of a ring. The ring ends on two planes through the axis, which
//! cut the round square, so the round changes the volume by a quarter turn
//! of the corner between the two faces and the ball: `∮ ρ²/2 dz` round that
//! corner, by Green's theorem in the `(ρ, z)` half plane.

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use std::f64::consts::{FRAC_PI_2, PI, TAU};

    use brepkit_math::curves::Circle3D;
    use brepkit_math::mat::Mat4;
    use brepkit_math::quadrature::gauss_legendre_points;
    use brepkit_math::vec::{Point3, Vec3};
    use brepkit_operations::blend_ops::fillet_v2;
    use brepkit_operations::measure::solid_volume;
    use brepkit_operations::revolve::revolve;
    use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
    use brepkit_operations::transform::transform_solid;
    use brepkit_operations::validate::validate_solid;
    use brepkit_topology::Topology;
    use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
    use brepkit_topology::explorer::solid_edges;
    use brepkit_topology::face::{Face, FaceSurface};
    use brepkit_topology::solid::SolidId;
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    /// A point of the section, `(rho, z)`.
    type Pt = (f64, f64);

    /// The wall of a ring from one corner of its section to the next, the
    /// ring on its left.
    #[derive(Clone, Copy)]
    enum Side {
        Line,
        /// An arc of the sphere centred on the axis at this height, run
        /// against the clock.
        Ball(f64),
    }
    use Side::{Ball, Line};

    /// How far `p` lies into the ring from the side that starts at `a` and
    /// ends at `b`, and the direction in which that grows.
    fn depth(side: Side, a: Pt, b: Pt, p: Pt) -> (f64, Pt) {
        let to = |q: Pt, c: Pt| ((c.0 - q.0), (c.1 - q.1));
        match side {
            Line => {
                let (dx, dy) = to(a, b);
                let len = dx.hypot(dy);
                let inward = (-dy / len, dx / len);
                let (x, y) = to(a, p);
                (x.mul_add(inward.0, y * inward.1), inward)
            }
            Ball(height) => {
                let (x, y) = to(p, (0.0, height));
                let (rx, ry) = to(a, (0.0, height));
                let off = x.hypot(y);
                (rx.hypot(ry) - off, (x / off, y / off))
            }
        }
    }

    /// `∫ ρ²/2 dz` from `a` to `b` along an arc about `c`, the short way.
    fn along_arc(c: Pt, a: Pt, b: Pt) -> f64 {
        let r = (a.0 - c.0).hypot(a.1 - c.1);
        let start = (a.1 - c.1).atan2(a.0 - c.0);
        let turn = ((b.1 - c.1).atan2(b.0 - c.0) - start + PI).rem_euclid(TAU) - PI;
        gauss_legendre_points(20)
            .iter()
            .map(|g| {
                let t = (0.5 * turn).mul_add(1.0 + g.x, start);
                0.5 * turn * g.w * 0.5 * r.mul_add(t.cos(), c.0).powi(2) * r * t.cos()
            })
            .sum()
    }

    /// `∫ ρ²/2 dz` from `a` to `b` along the side.
    fn along_side(side: Side, a: Pt, b: Pt) -> f64 {
        match side {
            Line => (b.1 - a.1) * a.0.mul_add(a.0, a.0.mul_add(b.0, b.0 * b.0)) / 6.0,
            Ball(height) => along_arc((0.0, height), a, b),
        }
    }

    /// The change in volume, for each radian of the ring, when the second
    /// corner of its section is rounded by `r`.
    fn rounded_off(section: &[(Pt, Side)], r: f64) -> f64 {
        let ((before, first), (corner, second), (after, _)) = (section[0], section[1], section[2]);
        let depths = |p: Pt| {
            [
                depth(first, before, corner, p),
                depth(second, corner, after, p),
            ]
        };
        let [(_, n1), (_, n2)] = depths(corner);
        // The second side leaves a convex corner into the first one's ring.
        let ahead = depth(first, before, corner, after).0;
        let side = r.copysign(ahead);
        let mut c = (
            side.mul_add(n1.0 + n2.0, corner.0),
            side.mul_add(n1.1 + n2.1, corner.1),
        );
        for _ in 0..50 {
            let [(d1, g1), (d2, g2)] = depths(c);
            let (e1, e2) = (side - d1, side - d2);
            let det = g1.0.mul_add(g2.1, -(g1.1 * g2.0));
            c.0 += e1.mul_add(g2.1, -(g1.1 * e2)) / det;
            c.1 += g1.0.mul_add(e2, -(e1 * g2.0)) / det;
        }
        let [a, b] = depths(c).map(|(d, g)| (d.mul_add(-g.0, c.0), d.mul_add(-g.1, c.1)));
        let corner_area =
            along_side(first, a, corner) + along_side(second, corner, b) + along_arc(c, b, a);
        -corner_area
    }

    /// The ring whose section has these corners, against the clock, turned
    /// about z by `angle`.
    fn ring(topo: &mut Topology, section: &[(Pt, Side)], angle: f64) -> SolidId {
        let at = |&((rho, z), _): &(Pt, Side)| Point3::new(rho, 0.0, z);
        let corners: Vec<_> = section
            .iter()
            .map(|corner| topo.add_vertex(Vertex::new(at(corner), 1e-7)))
            .collect();
        let normal = Vec3::new(0.0, -1.0, 0.0);
        let edges = section
            .iter()
            .enumerate()
            .map(|(k, corner)| {
                let curve = match corner.1 {
                    Line => EdgeCurve::Line,
                    Ball(height) => {
                        let center = Point3::new(0.0, 0.0, height);
                        let radius = (at(corner) - center).length();
                        EdgeCurve::Circle(Circle3D::new(center, normal, radius).unwrap())
                    }
                };
                let (from, to) = (corners[k], corners[(k + 1) % corners.len()]);
                OrientedEdge::new(topo.add_edge(Edge::new(from, to, curve)), true)
            })
            .collect();
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        let plane = FaceSurface::Plane { normal, d: 0.0 };
        let face = topo.add_face(Face::new(wire, vec![], plane));
        let origin = Point3::new(0.0, 0.0, 0.0);
        revolve(topo, face, origin, Vec3::new(0.0, 0.0, 1.0), angle).unwrap()
    }

    fn poses() -> Vec<(&'static str, Mat4)> {
        vec![
            ("upright", Mat4::identity()),
            (
                "tilted",
                Mat4::rotation_x(0.4) * Mat4::rotation_y(1.1) * Mat4::rotation_z(0.3),
            ),
            ("mirrored", Mat4::scale(-1.0, 1.0, 1.0)),
            ("upside down", Mat4::rotation_x(PI)),
        ]
    }

    /// The edges of `solid` along the circle that `pose` places at height `z`
    /// and radius `rho` about the axis.
    fn rim(topo: &Topology, solid: SolidId, pose: &Mat4, (rho, z): Pt) -> Vec<EdgeId> {
        let center = pose.mul_point(Point3::new(0.0, 0.0, z));
        let axis = pose.mul_point(Point3::new(0.0, 0.0, z + 1.0)) - center;
        solid_edges(topo, solid)
            .unwrap()
            .into_iter()
            .filter(|&e| {
                let edge = topo.edge(e).unwrap();
                let start = topo.vertex(edge.start()).unwrap().point();
                let end = topo.vertex(edge.end()).unwrap().point();
                let (t0, t1) = edge.curve().domain_with_endpoints(start, end);
                [0.0, 0.25, 0.5, 0.75, 1.0].into_iter().all(|k| {
                    let t = (t1 - t0).mul_add(k, t0);
                    let arm = edge.curve().evaluate_with_endpoints(t, start, end) - center;
                    arm.dot(axis).abs() < 1e-6 && (arm.length() - rho).abs() < 1e-6
                })
            })
            .collect()
    }

    /// Rounds the rim at the second corner of the section by `r` on a quarter
    /// of the ring, in each pose.
    fn a_quarter_rounds_its_own_corner(section: &[(Pt, Side)], r: f64) {
        let expected = FRAC_PI_2 * rounded_off(section, r);
        let mut wrong = Vec::new();
        for (what, pose) in poses() {
            let mut topo = Topology::new();
            let solid = ring(&mut topo, section, FRAC_PI_2);
            transform_solid(&mut topo, solid, &pose).unwrap();
            let edges = rim(&topo, solid, &pose, section[1].0);
            assert_eq!(edges.len(), 1, "{what}: the rim's edges");
            let before = solid_volume(&topo, solid, 1e-4).unwrap();
            let round = fillet_v2(&mut topo, solid, &edges, r).unwrap();
            if !round.failed.is_empty() {
                wrong.push(format!("{what}: {:?}", round.failed));
                continue;
            }
            let report = validate_solid(&topo, round.solid).unwrap();
            if !report.is_valid() {
                wrong.push(format!("{what}: {:?}", report.issues));
            }
            let mesh = tessellate_solid(&topo, round.solid, 0.01).unwrap();
            if !is_watertight(&mesh) {
                wrong.push(format!("{what}: open mesh"));
            }
            let change = solid_volume(&topo, round.solid, 1e-4).unwrap() - before;
            if (change - expected).abs() > 1e-5 * expected.abs() {
                wrong.push(format!(
                    "{what}: volume changed by {change}, not {expected}"
                ));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn a_quarter_of_the_seam_of_two_balls() {
        // Balls of 2 about 0 and 2.5 about 3 meet at z = 1.125.
        let z = 1.125f64;
        a_quarter_rounds_its_own_corner(
            &[
                ((3.0f64.sqrt(), -1.0), Ball(0.0)),
                (((4.0 - z * z).sqrt(), z), Ball(3.0)),
                ((2.0, 4.5), Line),
                ((0.5, 4.5), Line),
                ((0.5, -1.0), Line),
            ],
            0.4,
        );
    }

    #[test]
    fn a_quarter_of_the_rim_of_a_rod_on_a_ball() {
        a_quarter_rounds_its_own_corner(
            &[
                ((8.0f64.sqrt(), -1.0), Ball(0.0)),
                ((2.0, 5.0f64.sqrt()), Line),
                ((2.0, 6.0), Line),
                ((0.5, 6.0), Line),
                ((0.5, -1.0), Line),
            ],
            0.4,
        );
    }

    #[test]
    fn a_quarter_of_the_rim_of_a_cone_on_a_ball() {
        a_quarter_rounds_its_own_corner(
            &[
                ((8.0f64.sqrt(), -1.0), Ball(0.0)),
                ((2.0, 5.0f64.sqrt()), Line),
                ((1.0, 6.0), Line),
                ((0.5, 6.0), Line),
                ((0.5, -1.0), Line),
            ],
            0.4,
        );
    }

    #[test]
    fn a_quarter_of_the_rim_of_a_cone_on_a_wider_cone() {
        a_quarter_rounds_its_own_corner(
            &[
                ((4.0, 0.0), Line),
                ((2.0, 1.0), Line),
                ((1.0, 4.0), Line),
                ((0.5, 4.0), Line),
                ((0.5, 0.0), Line),
            ],
            0.3,
        );
    }

    #[test]
    fn a_quarter_of_the_rim_of_a_ball_on_a_plate() {
        a_quarter_rounds_its_own_corner(
            &[
                ((4.0, 0.0), Line),
                ((3.0f64.sqrt(), 0.0), Ball(1.0)),
                ((3.0f64.sqrt(), 2.0), Line),
                ((0.5, 2.0), Line),
                ((0.5, -1.0), Line),
                ((4.0, -1.0), Line),
            ],
            0.3,
        );
    }

    #[test]
    fn a_quarter_of_the_rim_where_a_flat_cuts_a_ball() {
        a_quarter_rounds_its_own_corner(
            &[
                ((3.0f64.sqrt(), -1.0), Ball(0.0)),
                ((3.0f64.sqrt(), 1.0), Line),
                ((0.5, 1.0), Line),
                ((0.5, -1.0), Line),
            ],
            0.3,
        );
    }

    #[test]
    fn a_quarter_of_the_ridge_of_a_lens() {
        // Balls of 3 about -2 and 2 meet at z = 0, on a circle of radius
        // sqrt(5), the lens between them.
        let (rho, z) = (0.5f64, 8.75f64.sqrt() - 2.0);
        a_quarter_rounds_its_own_corner(
            &[
                ((rho, -z), Ball(2.0)),
                ((5.0f64.sqrt(), 0.0), Ball(-2.0)),
                ((rho, z), Line),
            ],
            0.2,
        );
    }

    #[test]
    fn a_quarter_of_the_rim_of_a_rod_with_a_round_end() {
        a_quarter_rounds_its_own_corner(
            &[
                ((2.0, -1.0), Line),
                ((2.0, 5.0f64.sqrt()), Ball(0.0)),
                ((0.5, 8.75f64.sqrt()), Line),
                ((0.5, -1.0), Line),
            ],
            0.3,
        );
    }

    #[test]
    fn a_quarter_of_the_ridge_of_two_cones() {
        a_quarter_rounds_its_own_corner(
            &[
                ((4.0, 0.0), Line),
                ((3.0, 3.0), Line),
                ((1.0, 4.0), Line),
                ((0.5, 4.0), Line),
                ((0.5, 0.0), Line),
            ],
            0.3,
        );
    }
}
