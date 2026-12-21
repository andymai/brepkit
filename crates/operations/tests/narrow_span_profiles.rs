//! Extrusions and sweeps of profiles whose spline edge runs its shape in
//! knot spans that even samples of its parameter pass over, or runs back
//! against its own chord.

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, TAU};

    use brepkit_math::curves::Circle3D;
    use brepkit_math::nurbs::curve::NurbsCurve;
    use brepkit_math::vec::{Point3, Vec3};
    use brepkit_operations::extrude::extrude;
    use brepkit_operations::measure::{
        face_area, oriented_mesh_volume, oriented_solid_volume, solid_volume,
    };
    use brepkit_operations::revolve::revolve;
    use brepkit_operations::sweep::sweep;
    use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
    use brepkit_operations::validate::validate_solid;
    use brepkit_topology::Topology;
    use brepkit_topology::builder::{make_planar_face_from_wire, make_polygon_wire};
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::explorer::solid_faces;
    use brepkit_topology::face::{Face, FaceId, FaceSurface};
    use brepkit_topology::solid::SolidId;
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire, WireId};

    /// A polygon whose first corners, up to `spline`, lie along one degree-1
    /// spline with a knot at each of `knots` between its ends.
    struct Profile {
        corners: Vec<(f64, f64)>,
        spline: usize,
        knots: Vec<f64>,
    }

    impl Profile {
        /// Run round in the first 2000th of the spline's domain, the rest of
        /// it over a leg 0.001 long.
        fn narrow() -> Self {
            Self {
                corners: vec![
                    (7.0, 2.0),
                    (7.0, 0.0),
                    (11.0, 0.0),
                    (11.0, 4.0),
                    (5.0, 4.0),
                    (5.0, 2.001),
                    (5.0, 2.0),
                    (6.0, 3.0),
                ],
                spline: 7,
                knots: vec![0.0001, 0.0002, 0.0003, 0.0004, 0.0005],
            }
        }

        /// Its middle leg, over the middle half of its domain, run against its
        /// chord.
        fn hook() -> Self {
            Self {
                corners: vec![
                    (0.0, 0.0),
                    (6.0, 0.0),
                    (6.0, 3.0),
                    (1.0, 3.0),
                    (1.0, 1.0),
                    (2.0, 1.0),
                ],
                spline: 6,
                knots: vec![0.125, 0.25, 0.75, 0.875],
            }
        }

        /// The corners in the other order.
        fn turned_over(mut self) -> Self {
            self.corners[..self.spline].reverse();
            self.corners[self.spline..].reverse();
            self.knots = self.knots.iter().rev().map(|k| 1.0 - k).collect();
            self
        }

        fn face(&self, topo: &mut Topology) -> FaceId {
            let wire = self.wire(topo);
            make_planar_face_from_wire(topo, wire).unwrap()
        }

        fn wire(&self, topo: &mut Topology) -> WireId {
            let at = |&(x, y): &(f64, f64)| Point3::new(x, y, 0.0);
            let mut knots = vec![0.0, 0.0];
            knots.extend_from_slice(&self.knots);
            knots.extend([1.0, 1.0]);
            let points: Vec<Point3> = self.corners[..self.spline].iter().map(at).collect();
            let weights = vec![1.0; points.len()];
            let curve = NurbsCurve::new(1, knots, points, weights).unwrap();
            let vertices: Vec<_> = std::iter::once(&self.corners[0])
                .chain(&self.corners[self.spline - 1..])
                .map(|c| topo.add_vertex(Vertex::new(at(c), 1e-7)))
                .collect();
            let mut curves = vec![EdgeCurve::NurbsCurve(curve)];
            curves.resize(vertices.len(), EdgeCurve::Line);
            let edges = curves
                .into_iter()
                .enumerate()
                .map(|(i, curve)| {
                    let ends = (vertices[i], vertices[(i + 1) % vertices.len()]);
                    OrientedEdge::new(topo.add_edge(Edge::new(ends.0, ends.1, curve)), true)
                })
                .collect();
            topo.add_wire(Wire::new(edges, true).unwrap())
        }

        /// The polygon's area, and its first moment about the x axis.
        fn area_and_moment(&self) -> (f64, f64) {
            let next = self.corners.iter().cycle().skip(1);
            let (area, moment) =
                self.corners
                    .iter()
                    .zip(next)
                    .fold((0.0, 0.0), |(area, moment), (a, b)| {
                        let cross = a.0 * b.1 - b.0 * a.1;
                        (area + cross / 2.0, moment + cross * (a.1 + b.1) / 6.0)
                    });
            (area.abs(), moment.abs())
        }
    }

    fn check(topo: &Topology, solid: SolidId, volume: f64, label: &str) {
        let report = validate_solid(topo, solid).unwrap();
        assert!(report.is_valid(), "{label}: {:?}", report.issues);
        let mesh = tessellate_solid(topo, solid, 0.01).unwrap();
        assert!(is_watertight(&mesh), "{label}");
        let measured = solid_volume(topo, solid, 0.001).unwrap();
        assert!(
            (measured - volume).abs() < 1e-6 * volume,
            "{label}: {measured} against {volume}"
        );
        let oriented = oriented_solid_volume(topo, solid, 0.001).unwrap();
        assert!(
            (oriented - volume).abs() < 1e-3 * volume,
            "{label}: oriented {oriented} against {volume}"
        );
    }

    #[test]
    fn profiles_extrude_either_way_wound_either_way() {
        for (name, profile) in [
            ("narrow", Profile::narrow()),
            ("narrow turned over", Profile::narrow().turned_over()),
            ("hook", Profile::hook()),
            ("hook turned over", Profile::hook().turned_over()),
        ] {
            let (area, _) = profile.area_and_moment();
            for height in [10.0, -10.0] {
                let label = format!("{name} by {height}");
                let mut topo = Topology::new();
                let face = profile.face(&mut topo);
                let up = Vec3::new(0.0, 0.0, 1.0);
                let solid = extrude(&mut topo, face, up, height).unwrap();
                check(&topo, solid, area * 10.0, &label);
                for cap in solid_faces(&topo, solid).unwrap() {
                    let surface = topo.face(cap).unwrap().surface();
                    if matches!(surface, FaceSurface::Plane { normal, .. } if normal.z().abs() > 0.5)
                    {
                        let measured = face_area(&topo, cap, 0.001).unwrap();
                        assert!(
                            (measured - area).abs() < 1e-9 * area,
                            "{label}: a cap of {measured} against {area}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn profiles_extrude_as_holes_wound_either_way() {
        for (name, profile) in [
            ("narrow", Profile::narrow()),
            ("narrow turned over", Profile::narrow().turned_over()),
            ("hook", Profile::hook()),
            ("hook turned over", Profile::hook().turned_over()),
        ] {
            let (area, _) = profile.area_and_moment();
            for height in [10.0, -10.0] {
                let label = format!("a {name} hole by {height}");
                let mut topo = Topology::new();
                let plate = [(-2.0, -2.0), (13.0, -2.0), (13.0, 6.0), (-2.0, 6.0)]
                    .map(|(x, y)| Point3::new(x, y, 0.0));
                let outer = make_polygon_wire(&mut topo, &plate, 1e-7).unwrap();
                let hole = profile.wire(&mut topo);
                let surface = FaceSurface::Plane {
                    normal: Vec3::new(0.0, 0.0, 1.0),
                    d: 0.0,
                };
                let face = topo.add_face(Face::new(outer, vec![hole], surface));
                let up = Vec3::new(0.0, 0.0, 1.0);
                let solid = extrude(&mut topo, face, up, height).unwrap();
                check(&topo, solid, (120.0 - area) * 10.0, &label);
            }
        }
    }

    /// Along a quarter circle about the line `y = 22`, `z = 0`.
    #[test]
    fn profiles_sweep_round_a_quarter_turn_wound_either_way() {
        let path = NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![
                Point3::new(7.0, 2.0, 0.0),
                Point3::new(7.0, 2.0, 20.0),
                Point3::new(7.0, 22.0, 20.0),
            ],
            vec![1.0, FRAC_1_SQRT_2, 1.0],
        )
        .unwrap();
        for (name, profile) in [
            ("narrow", Profile::narrow()),
            ("narrow turned over", Profile::narrow().turned_over()),
            ("hook", Profile::hook()),
            ("hook turned over", Profile::hook().turned_over()),
        ] {
            let (area, moment) = profile.area_and_moment();
            let mut topo = Topology::new();
            let face = profile.face(&mut topo);
            let solid = sweep(&mut topo, face, &path).unwrap();
            check(&topo, solid, FRAC_PI_2 * (22.0 * area - moment), name);
        }
    }

    /// A parabola over three lines, its weights growing 225 times along it, so
    /// that even parameters crowd towards its end and cut under the lines.
    #[test]
    fn a_profile_crowded_by_its_weights_keeps_its_winding() {
        let at = |x: f64, y: f64| Point3::new(x, y, 0.0);
        let arch = |topo: &mut Topology, forward: bool| {
            let corners = [(0.0, 0.0), (1.0, 0.0), (0.75, 0.6), (0.5, 0.9), (0.25, 0.6)];
            let vertices = corners.map(|(x, y)| topo.add_vertex(Vertex::new(at(x, y), 1e-7)));
            let curve = NurbsCurve::new(
                2,
                vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                vec![at(0.0, 0.0), at(0.5, 2.0), at(1.0, 0.0)],
                vec![1.0, 15.0, 225.0],
            )
            .unwrap();
            let mut curves = vec![EdgeCurve::NurbsCurve(curve)];
            curves.resize(5, EdgeCurve::Line);
            let mut edges: Vec<_> = curves
                .into_iter()
                .enumerate()
                .map(|(i, curve)| {
                    let edge = Edge::new(vertices[i], vertices[(i + 1) % 5], curve);
                    OrientedEdge::new(topo.add_edge(edge), forward)
                })
                .collect();
            if !forward {
                edges.reverse();
            }
            let wire = topo.add_wire(Wire::new(edges, true).unwrap());
            let normal = Vec3::new(0.0, 0.0, 1.0);
            topo.add_face(Face::new(
                wire,
                vec![],
                FaceSurface::Plane { normal, d: 0.0 },
            ))
        };
        let (area, moment) = (2.0 / 3.0 - 0.525, 8.0 / 30.0 - 0.1725);
        // A coarse mesh of a wall that curves both ways reads low at such
        // weights (#2937), and validation reads which way faces point off one.
        let check_wound = |topo: &Topology, solid: SolidId, volume: f64, label: &str| {
            let mesh = tessellate_solid(topo, solid, 0.0001).unwrap();
            assert!(is_watertight(&mesh), "{label}");
            let oriented = oriented_mesh_volume(&mesh);
            assert!(
                (oriented - volume).abs() < 0.1 * volume,
                "{label}: oriented {oriented} against {volume}"
            );
        };
        let up = Vec3::new(0.0, 0.0, 1.0);
        let path = NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![
                at(0.0, 0.0),
                Point3::new(0.0, 0.0, 20.0),
                Point3::new(0.0, 20.0, 20.0),
            ],
            vec![1.0, FRAC_1_SQRT_2, 1.0],
        )
        .unwrap();
        for forward in [true, false] {
            let mut topo = Topology::new();
            let face = arch(&mut topo, forward);
            for height in [10.0, -10.0] {
                let solid = extrude(&mut topo, face, up, height).unwrap();
                check_wound(&topo, solid, area * 10.0, "extruded");
            }
            let solid = sweep(&mut topo, face, &path).unwrap();
            check_wound(&topo, solid, FRAC_PI_2 * (20.0 * area - moment), "swept");
            for angle in [1.5, TAU] {
                let axis = Vec3::new(1.0, 0.0, 0.0);
                let solid = revolve(&mut topo, face, at(0.0, -5.0), axis, angle).unwrap();
                check_wound(
                    &topo,
                    solid,
                    angle * 5.0f64.mul_add(area, moment),
                    "revolved",
                );
            }
        }
    }
    /// The last third of the path runs in a fortieth of its domain: the round
    /// wall's mesh joins neighbours along the path, and not its two sides
    /// across the curve.
    #[test]
    fn a_round_wall_along_a_fast_knot_span_is_meshed_on_its_curve() {
        let at = |x: f64, y: f64, z: f64| Point3::new(x, y, z);
        let mut topo = Topology::new();
        let v = [(0.0, -1.0), (0.0, 1.0)]
            .map(|(x, y)| topo.add_vertex(Vertex::new(at(x, y, 0.0), 1e-7)));
        let normal = Vec3::new(0.0, 0.0, 1.0);
        let arc = Circle3D::new(at(0.0, 0.0, 0.0), normal, 1.0).unwrap();
        let edges = [EdgeCurve::Circle(arc), EdgeCurve::Line]
            .into_iter()
            .enumerate()
            .map(|(i, curve)| {
                let edge = Edge::new(v[i], v[1 - i], curve);
                OrientedEdge::new(topo.add_edge(edge), true)
            })
            .collect();
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        let face = topo.add_face(Face::new(
            wire,
            vec![],
            FaceSurface::Plane { normal, d: 0.0 },
        ));
        let path = NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 0.973, 1.0, 1.0, 1.0],
            vec![
                at(0.0, 0.0, 0.0),
                at(0.0, 0.0, 12.0),
                at(-6.0, 2.0, 22.0),
                at(-12.0, 8.0, 32.0),
            ],
            vec![1.0; 4],
        )
        .unwrap();
        let solid = sweep(&mut topo, face, &path).unwrap();
        let exact = solid_volume(&topo, solid, 0.02).unwrap();
        let mesh = tessellate_solid(&topo, solid, 0.02).unwrap();
        assert!(is_watertight(&mesh));
        let meshed = oriented_mesh_volume(&mesh);
        assert!(
            (meshed - exact).abs() < 0.01 * exact,
            "meshed {meshed} against {exact}"
        );
    }
}
