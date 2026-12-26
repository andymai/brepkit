//! Sweeps and pipes of profiles with arc and conic edges along straight,
//! curved, cornered and closed paths, each against its closed-form volume.

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use std::f64::consts::{FRAC_1_SQRT_2, PI};

    use brepkit_math::curves::{Circle3D, Ellipse3D};
    use brepkit_math::mat::Mat4;
    use brepkit_math::nurbs::curve::NurbsCurve;
    use brepkit_math::nurbs::fitting::interpolate;
    use brepkit_math::surfaces::CylindricalSurface;
    use brepkit_math::vec::{Point3, Vec3};
    use brepkit_operations::measure::{oriented_mesh_volume, solid_volume};
    use brepkit_operations::pipe::pipe;
    use brepkit_operations::sweep::{
        SweepContactMode, SweepCornerMode, SweepOptions, sweep, sweep_along_edges, sweep_smooth,
        sweep_with_options,
    };
    use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
    use brepkit_operations::validate::validate_solid;
    use brepkit_topology::Topology;
    use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
    use brepkit_topology::explorer::solid_faces;
    use brepkit_topology::face::{Face, FaceId, FaceSurface};
    use brepkit_topology::solid::SolidId;
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire, WireId};

    /// Where a test builds its profile, in the xy plane, and its path, which
    /// leaves the origin along z.
    #[derive(Clone, Copy)]
    struct Pose(Mat4);

    impl Pose {
        fn all() -> [Self; 3] {
            let turned = Mat4::translation(3.0, -7.0, 2.0)
                * Mat4::rotation_x(0.7)
                * Mat4::rotation_z(1.1)
                * Mat4::rotation_y(-0.4);
            let mirrored = turned * Mat4::scale(1.0, -1.0, 1.0);
            [Self(Mat4::identity()), Self(turned), Self(mirrored)]
        }

        fn at(self, x: f64, y: f64, z: f64) -> Point3 {
            self.0.mul_point(Point3::new(x, y, z))
        }

        fn along(self, x: f64, y: f64, z: f64) -> Vec3 {
            self.at(x, y, z) - self.at(0.0, 0.0, 0.0)
        }

        /// The axis that a curve running anticlockwise about (x, y, z) runs
        /// anticlockwise about once posed: a mirror turns it round.
        fn about(self, x: f64, y: f64, z: f64) -> Vec3 {
            let across = self.along(1.0, 0.0, 0.0).cross(self.along(0.0, 1.0, 0.0));
            self.along(x, y, z) * across.dot(self.along(0.0, 0.0, 1.0)).signum()
        }

        fn polyline(self, points: &[(f64, f64)]) -> NurbsCurve {
            let last = points.len() - 1;
            let mut knots = vec![0.0];
            knots.extend((0..=last).map(|k| k as f64 / last as f64));
            knots.push(1.0);
            let points = points.iter().map(|&(x, z)| self.at(x, 0.0, z)).collect();
            NurbsCurve::new(1, knots, points, vec![1.0; last + 1]).unwrap()
        }

        /// `quarters` of the circle of radius 20 about (20, 0, 0), from the
        /// origin.
        fn ring(self, quarters: usize) -> NurbsCurve {
            let round = [
                (0.0, 0.0),
                (0.0, 20.0),
                (20.0, 20.0),
                (40.0, 20.0),
                (40.0, 0.0),
                (40.0, -20.0),
                (20.0, -20.0),
                (0.0, -20.0),
                (0.0, 0.0),
            ];
            let mut knots = vec![0.0];
            for k in 0..=quarters {
                knots.extend([k as f64 / quarters as f64; 2]);
            }
            knots.push(1.0);
            let points: Vec<Point3> = round[..=2 * quarters]
                .iter()
                .map(|&(x, z)| self.at(x, 0.0, z))
                .collect();
            let weights = (0..points.len())
                .map(|i| if i % 2 == 0 { 1.0 } else { FRAC_1_SQRT_2 })
                .collect();
            NurbsCurve::new(2, knots, points, weights).unwrap()
        }

        /// The edges of a rectangle 46 by 36 with corners of radius 8, from
        /// the start of one of its straight sides at the origin.
        fn rounded_rectangle(self, topo: &mut Topology) -> Vec<EdgeId> {
            let corners = [
                (0.0, 0.0),
                (0.0, 20.0),
                (8.0, 28.0),
                (38.0, 28.0),
                (46.0, 20.0),
                (46.0, 0.0),
                (38.0, -8.0),
                (8.0, -8.0),
            ];
            let centres = [(8.0, 20.0), (38.0, 20.0), (38.0, 0.0), (8.0, 0.0)];
            let v = corners.map(|(x, z)| topo.add_vertex(Vertex::new(self.at(x, 0.0, z), 1e-7)));
            (0..8)
                .map(|i| {
                    let curve = if i % 2 == 0 {
                        EdgeCurve::Line
                    } else {
                        let (x, z) = centres[i / 2];
                        let round = self.about(0.0, 1.0, 0.0);
                        EdgeCurve::Circle(Circle3D::new(self.at(x, 0.0, z), round, 8.0).unwrap())
                    };
                    topo.add_edge(Edge::new(v[i], v[(i + 1) % 8], curve))
                })
                .collect()
        }

        fn face(self, topo: &mut Topology, outline: WireId, holes: Vec<WireId>) -> FaceId {
            let normal = self.along(0.0, 0.0, 1.0);
            let on = self.at(0.0, 0.0, 0.0) - Point3::new(0.0, 0.0, 0.0);
            let d = normal.dot(on);
            topo.add_face(Face::new(outline, holes, FaceSurface::Plane { normal, d }))
        }

        fn wire(
            self,
            topo: &mut Topology,
            corners: &[(f64, f64)],
            curves: Vec<EdgeCurve>,
        ) -> WireId {
            let v: Vec<_> = corners
                .iter()
                .map(|&(x, y)| topo.add_vertex(Vertex::new(self.at(x, y, 0.0), 1e-7)))
                .collect();
            let edges = curves
                .into_iter()
                .enumerate()
                .map(|(i, curve)| {
                    let edge = Edge::new(v[i], v[(i + 1) % v.len()], curve);
                    OrientedEdge::new(topo.add_edge(edge), true)
                })
                .collect();
            topo.add_wire(Wire::new(edges, true).unwrap())
        }

        fn arc(self, x: f64) -> EdgeCurve {
            let up = self.about(0.0, 0.0, 1.0);
            EdgeCurve::Circle(Circle3D::new(self.at(x, 0.0, 0.0), up, 2.0).unwrap())
        }

        /// Two arcs of radius 2 and two lines 6 long, about the path.
        fn stadium(self, topo: &mut Topology) -> Profile {
            let corners = [(3.0, -2.0), (3.0, 2.0), (-3.0, 2.0), (-3.0, -2.0)];
            let curves = vec![
                self.arc(3.0),
                EdgeCurve::Line,
                self.arc(-3.0),
                EdgeCurve::Line,
            ];
            let wire = self.wire(topo, &corners, curves);
            Profile {
                face: self.face(topo, wire, vec![]),
                area: 4.0f64.mul_add(PI, 24.0),
                moment: 0.0,
            }
        }

        /// The half of a disc of radius 2 on the side the path turns to.
        fn half_disc(self, topo: &mut Topology) -> Profile {
            let curves = vec![self.arc(0.0), EdgeCurve::Line];
            let wire = self.wire(topo, &[(0.0, -2.0), (0.0, 2.0)], curves);
            Profile {
                face: self.face(topo, wire, vec![]),
                area: 2.0 * PI,
                moment: 16.0 / 3.0,
            }
        }

        /// A rectangle 4 by 3 whose straight sides are cubic splines of eight
        /// spans, as a planar boolean leaves them.
        fn spline_rectangle(self, topo: &mut Topology) -> Profile {
            let corners = [(-1.0, -1.5), (3.0, -1.5), (3.0, 1.5), (-1.0, 1.5)];
            let side = |i: usize| {
                let ((x0, y0), (x1, y1)) = (corners[i], corners[(i + 1) % 4]);
                let points: Vec<Point3> = (0..=8)
                    .map(|k| {
                        let f = f64::from(k) / 8.0;
                        self.at(x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, 0.0)
                    })
                    .collect();
                EdgeCurve::NurbsCurve(interpolate(&points, 3).unwrap())
            };
            let wire = self.wire(topo, &corners, (0..4).map(side).collect());
            Profile {
                face: self.face(topo, wire, vec![]),
                area: 12.0,
                moment: 12.0,
            }
        }

        /// An ellipse about the path with an elliptic hole off it, each one
        /// closed edge.
        fn pierced_ellipse(self, topo: &mut Topology) -> Profile {
            let mut ellipse = |x: f64, a: f64, b: f64, up: f64| {
                let curve = Ellipse3D::new_with_ref(
                    self.at(x, 0.0, 0.0),
                    self.about(0.0, 0.0, up),
                    a,
                    b,
                    self.along(1.0, 0.0, 0.0),
                )
                .unwrap();
                self.wire(topo, &[(x + a, 0.0)], vec![EdgeCurve::Ellipse(curve)])
            };
            let outline = ellipse(0.0, 3.0, 2.0, 1.0);
            let hole = ellipse(1.0, 1.0, 0.5, -1.0);
            Profile {
                face: self.face(topo, outline, vec![hole]),
                area: 5.5 * PI,
                moment: -0.5 * PI,
            }
        }
    }

    struct Profile {
        face: FaceId,
        area: f64,
        /// The integral of x over the profile.
        moment: f64,
    }

    type Operation = fn(&mut Topology, FaceId, &NurbsCurve) -> SolidId;

    fn mitred(topo: &mut Topology, face: FaceId, path: &NurbsCurve) -> SolidId {
        let options = SweepOptions {
            corner_mode: SweepCornerMode::Miter,
            ..SweepOptions::default()
        };
        sweep_with_options(topo, face, path, &options).unwrap()
    }

    fn smooth(topo: &mut Topology, face: FaceId, path: &NurbsCurve) -> SolidId {
        sweep_smooth(topo, face, path).unwrap()
    }

    const OPERATIONS: [(&str, Operation); 5] = [
        ("sweep", |t, f, p| sweep(t, f, p).unwrap()),
        ("smooth", smooth),
        ("options", |t, f, p| {
            sweep_with_options(t, f, p, &SweepOptions::default()).unwrap()
        }),
        ("mitred", mitred),
        ("pipe", |t, f, p| pipe(t, f, p, None).unwrap()),
    ];

    fn check(topo: &Topology, solid: SolidId, volume: f64, label: &str) {
        let report = validate_solid(topo, solid).unwrap();
        assert!(report.is_valid(), "{label}: {:?}", report.issues);
        let exact = solid_volume(topo, solid, 0.01).unwrap();
        assert!(
            (exact - volume).abs() < 1e-7 * volume,
            "{label}: {exact} against {volume}"
        );
        let mesh = tessellate_solid(topo, solid, 0.01).unwrap();
        assert!(is_watertight(&mesh), "{label}");
        let meshed = oriented_mesh_volume(&mesh);
        assert!(
            (meshed - volume).abs() < 0.01 * volume,
            "{label}: meshed {meshed} against {volume}"
        );
    }

    /// Each profile swept by each of `operations` along `path` in each pose,
    /// its volume `volume` of its area and moment. A closed edge sweeps four
    /// walls where an open one sweeps one.
    fn check_all(
        path: impl Fn(Pose) -> NurbsCurve,
        operations: &[(&str, Operation)],
        faces: [usize; 3],
        volume: impl Fn(f64, f64) -> f64,
    ) {
        for (pose, posed) in Pose::all()
            .into_iter()
            .zip(["upright", "turned", "mirrored"])
        {
            let path = path(pose);
            for (name, operation) in operations {
                let mut topo = Topology::new();
                let profiles = [
                    pose.stadium(&mut topo),
                    pose.half_disc(&mut topo),
                    pose.pierced_ellipse(&mut topo),
                ];
                for (k, (profile, count)) in profiles.into_iter().zip(faces).enumerate() {
                    let label = format!("{name} {posed} profile {k}");
                    let solid = operation(&mut topo, profile.face, &path);
                    let held = solid_faces(&topo, solid).unwrap().len();
                    assert_eq!(held, count, "{label}");
                    let want = volume(profile.area, profile.moment);
                    check(&topo, solid, want, &label);
                }
            }
        }
    }

    #[test]
    fn a_straight_path_sweeps_a_prism() {
        check_all(
            |pose| pose.polyline(&[(0.0, 0.0), (0.0, 10.0)]),
            &OPERATIONS,
            [6, 4, 10],
            |area, _| 10.0 * area,
        );
    }

    #[test]
    fn a_quarter_turn_sweeps_each_edge_on_its_curve() {
        check_all(
            |pose| pose.ring(1),
            &OPERATIONS,
            [6, 4, 10],
            |area, moment| PI / 2.0 * 20.0f64.mul_add(area, -moment),
        );
    }

    #[test]
    fn a_closed_circle_sweeps_a_ring() {
        check_all(
            |pose| pose.ring(4),
            &OPERATIONS,
            [16, 8, 32],
            |area, moment| 2.0 * PI * 20.0f64.mul_add(area, -moment),
        );
    }

    /// Curved, pierced and spline-encoded profiles along a chain of lines and
    /// arcs. The straight sides of a spline-encoded one are read as lines, so
    /// its walls are planes and cylinders, one to each side and path edge.
    #[test]
    fn a_rounded_rectangle_of_edges_sweeps_each_edge_on_its_curve() {
        let length = 100.0 + 16.0 * PI;
        for (pose, posed) in Pose::all()
            .into_iter()
            .zip(["upright", "turned", "mirrored"])
        {
            let mut topo = Topology::new();
            let profiles = [
                (pose.stadium(&mut topo), 16),
                (pose.half_disc(&mut topo), 8),
                (pose.pierced_ellipse(&mut topo), 32),
                (pose.spline_rectangle(&mut topo), 32),
            ];
            for (k, (profile, count)) in profiles.into_iter().enumerate() {
                let label = format!("{posed} profile {k}");
                let edges = pose.rounded_rectangle(&mut topo);
                let solid = sweep_along_edges(&mut topo, profile.face, &edges).unwrap();
                let faces = solid_faces(&topo, solid).unwrap();
                assert_eq!(faces.len(), count, "{label}");
                if k == 3 {
                    for &face in &faces {
                        let surface = topo.face(face).unwrap().surface();
                        assert!(
                            matches!(
                                surface,
                                FaceSurface::Plane { .. } | FaceSurface::Cylinder(_)
                            ),
                            "{label}: {surface:?}"
                        );
                    }
                }
                let volume = profile.area.mul_add(length, -2.0 * PI * profile.moment);
                check(&topo, solid, volume, &label);
            }
        }
    }

    /// A point `x` off the path towards the corner is cut `x` short of it on
    /// both legs.
    #[test]
    fn mitred_walls_meet_in_the_plane_halving_a_corner() {
        check_all(
            |pose| pose.polyline(&[(0.0, 0.0), (0.0, 20.0), (20.0, 20.0)]),
            &[("mitred", mitred)],
            [10, 6, 18],
            |area, moment| 40.0f64.mul_add(area, -2.0 * moment),
        );
    }

    #[test]
    fn a_closed_path_is_mitred_where_it_closes() {
        check_all(
            |pose| {
                let corners = [
                    (0.0, 0.0),
                    (0.0, 40.0),
                    (40.0, 40.0),
                    (40.0, 0.0),
                    (0.0, 0.0),
                ];
                pose.polyline(&corners)
            },
            &[("mitred", mitred)],
            [16, 8, 32],
            |area, moment| 160.0f64.mul_add(area, -8.0 * moment),
        );
    }

    /// Two lines 20 long that meet square at the origin, closed by three
    /// quarters of a circle of radius 20. The corner's mitre stays on the
    /// lines: along the arc the profile sweeps a true ring.
    #[test]
    fn a_mitre_leaves_the_curved_part_of_a_leg_alone() {
        let teardrop = |pose: Pose| {
            let corners = [
                (0.0, 0.0),
                (0.0, 10.0),
                (0.0, 20.0),
                (0.0, 40.0),
                (20.0, 40.0),
                (40.0, 40.0),
                (40.0, 20.0),
                (40.0, 0.0),
                (20.0, 0.0),
                (10.0, 0.0),
                (0.0, 0.0),
            ];
            let mut knots = vec![0.0];
            for k in 0..=5 {
                knots.extend([f64::from(k) / 5.0; 2]);
            }
            knots.push(1.0);
            let points = corners.iter().map(|&(x, z)| pose.at(x, 0.0, z)).collect();
            let mut weights = vec![1.0; corners.len()];
            for k in [3, 5, 7] {
                weights[k] = FRAC_1_SQRT_2;
            }
            NurbsCurve::new(2, knots, points, weights).unwrap()
        };
        check_all(
            teardrop,
            &[("mitred", mitred)],
            [16, 8, 32],
            |area, moment| {
                30.0f64
                    .mul_add(PI, 40.0)
                    .mul_add(area, -moment * 1.5f64.mul_add(PI, 2.0))
            },
        );
    }

    /// A profile on a cylinder of radius 5 about a line across the path, with
    /// six edges and a hole, is closed at both ends by that cylinder. Each
    /// end stands the same way off its section's plane, so the solid holds
    /// the path's length times the profile's area seen along the path.
    #[test]
    fn a_profile_on_a_cylinder_is_closed_by_its_own_surface() {
        let (radius, half) = (5.0, 0.4_f64);
        for pose in Pose::all() {
            let build = |topo: &mut Topology| {
                let mut outline = |corners: &[(f64, f64)]| {
                    let on = |(turn, y): (f64, f64)| {
                        pose.at(radius * turn.sin(), y, radius * (turn.cos() - 1.0))
                    };
                    let v: Vec<_> = corners
                        .iter()
                        .map(|&c| topo.add_vertex(Vertex::new(on(c), 1e-7)))
                        .collect();
                    let edges = (0..corners.len())
                        .map(|i| {
                            let j = (i + 1) % corners.len();
                            let (a, b) = (corners[i], corners[j]);
                            let curve = if (a.0 - b.0).abs() < 1e-12 {
                                EdgeCurve::Line
                            } else {
                                let way = (b.0 - a.0).signum();
                                let centre = pose.at(0.0, a.1, -radius);
                                let axis = pose.about(0.0, way, 0.0);
                                EdgeCurve::Circle(Circle3D::new(centre, axis, radius).unwrap())
                            };
                            OrientedEdge::new(topo.add_edge(Edge::new(v[i], v[j], curve)), true)
                        })
                        .collect();
                    topo.add_wire(Wire::new(edges, true).unwrap())
                };
                let rim = [
                    (-half, -2.0),
                    (0.0, -2.0),
                    (half, -2.0),
                    (half, 2.0),
                    (0.0, 2.0),
                    (-half, 2.0),
                ];
                let hole = [(-0.1, -1.0), (-0.1, 1.0), (0.1, 1.0), (0.1, -1.0)];
                let wires = (outline(&rim), outline(&hole));
                let cylinder = CylindricalSurface::new(
                    pose.at(0.0, 0.0, -radius),
                    pose.along(0.0, 1.0, 0.0),
                    radius,
                )
                .unwrap();
                topo.add_face(Face::new(
                    wires.0,
                    vec![wires.1],
                    FaceSurface::Cylinder(cylinder),
                ))
            };
            let seen = 2.0 * radius * (4.0 * half.sin() - 2.0 * 0.1_f64.sin());
            let bent = pose.polyline(&[(0.0, 0.0), (0.0, 20.0), (20.0, 20.0)]);
            let paths = [
                ("straight", pose.polyline(&[(0.0, 0.0), (0.0, 10.0)]), 10.0),
                ("ring", pose.ring(1), 10.0 * PI),
                ("bent", bent, 40.0),
            ];
            for (way, path, length) in paths {
                for (name, operation) in OPERATIONS {
                    if way == "bent" && name != "mitred" {
                        continue;
                    }
                    let mut topo = Topology::new();
                    let profile = build(&mut topo);
                    let solid = operation(&mut topo, profile, &path);
                    let cylinders = solid_faces(&topo, solid)
                        .unwrap()
                        .into_iter()
                        .filter(|&f| {
                            matches!(topo.face(f).unwrap().surface(), FaceSurface::Cylinder(_))
                        })
                        .count();
                    assert!(cylinders >= 2, "{name} {way}: {cylinders} cylinders");
                    check(&topo, solid, seen * length, &format!("{name} {way}"));
                }
            }

            // Scaled across the path from 1 to 2 and not along it: a point x
            // from the path's plane keeps its height h(x) on the cylinder, and
            // the taper adds 3/2 the integral of -x h'(x) over the area seen.
            let path = pose.polyline(&[(0.0, 0.0), (0.0, 10.0)]);
            let guide = pose.polyline(&[(10.0, 0.0), (20.0, 10.0)]);
            let mut topo = Topology::new();
            let profile = build(&mut topo);
            let solid = pipe(&mut topo, profile, &path, Some(&guide)).unwrap();
            let strip =
                |width: f64, turn: f64| width * radius * radius * (turn - (2.0 * turn).sin() / 2.0);
            let leaning = strip(4.0, half) - strip(2.0, 0.1);
            let want = (seen * 10.0).mul_add(7.0 / 3.0, 1.5 * leaning);
            check(&topo, solid, want, "guided");
        }
    }

    /// A guide that leaves the path at a constant rate tapers the profile to
    /// twice its size.
    #[test]
    fn a_guided_pipe_scales_every_edge_on_its_curve() {
        for pose in Pose::all() {
            let path = pose.polyline(&[(0.0, 0.0), (0.0, 10.0)]);
            let guide = pose.polyline(&[(10.0, 0.0), (20.0, 10.0)]);
            let mut topo = Topology::new();
            let profiles = [
                pose.stadium(&mut topo),
                pose.half_disc(&mut topo),
                pose.pierced_ellipse(&mut topo),
            ];
            for (k, profile) in profiles.into_iter().enumerate() {
                let solid = pipe(&mut topo, profile.face, &path, Some(&guide)).unwrap();
                let want = profile.area * 10.0 * 7.0 / 3.0;
                check(&topo, solid, want, &format!("profile {k}"));
            }
        }
    }

    /// A guide of radius 30 about the ring of radius 20 stands 10 off it all
    /// the way round.
    #[test]
    fn a_guide_round_a_closed_path_ends_as_it_starts() {
        let pose = Pose::all()[1];
        let path = pose.ring(4);
        let mut topo = Topology::new();
        let profile = pose.stadium(&mut topo);
        let grown: Vec<Point3> = path
            .control_points()
            .iter()
            .map(|&p| pose.at(-10.0, 0.0, 0.0) + (p - pose.at(0.0, 0.0, 0.0)) * 1.5)
            .collect();
        let guide =
            NurbsCurve::new(2, path.knots().to_vec(), grown, path.weights().to_vec()).unwrap();
        let solid = pipe(&mut topo, profile.face, &path, Some(&guide)).unwrap();
        check(&topo, solid, 40.0 * PI * profile.area, "even guide");

        let away = pose.polyline(&[(10.0, 0.0), (90.0, 0.0)]);
        let refused = pipe(&mut topo, profile.face, &path, Some(&away)).unwrap_err();
        assert!(
            refused.to_string().contains("closed sweep path"),
            "{refused}"
        );
    }

    /// A constant normal turns the profile with the path, and a fixed one
    /// carries it along without a turn, round a corner too.
    #[test]
    fn options_carry_every_edge_on_its_curve() {
        for pose in Pose::all() {
            let path = pose.ring(1);
            let mut topo = Topology::new();
            let profile = pose.stadium(&mut topo);
            let options = SweepOptions {
                contact_mode: SweepContactMode::ConstantNormal(pose.along(0.0, 1.0, 0.0)),
                ..SweepOptions::default()
            };
            let solid = sweep_with_options(&mut topo, profile.face, &path, &options).unwrap();
            check(&topo, solid, 10.0 * PI * profile.area, "constant normal");

            let options = SweepOptions {
                contact_mode: SweepContactMode::Fixed,
                ..SweepOptions::default()
            };
            let path = pose.polyline(&[(0.0, 0.0), (0.0, 10.0), (5.0, 30.0)]);
            let solid = sweep_with_options(&mut topo, profile.face, &path, &options).unwrap();
            check(&topo, solid, 30.0 * profile.area, "fixed");
        }
    }

    /// A corner that turns back on itself cannot be mitred, and is cut.
    #[test]
    fn a_corner_too_sharp_to_mitre_is_cut() {
        let pose = Pose::all()[0];
        let path = pose.polyline(&[(0.0, 0.0), (0.0, 60.0), (2.0, 0.0)]);
        let mut topo = Topology::new();
        let profile = pose.half_disc(&mut topo);
        let solid = mitred(&mut topo, profile.face, &path);
        let cut = sweep(&mut topo, profile.face, &path).unwrap();
        let count = |solid| solid_faces(&topo, solid).unwrap().len();
        assert_eq!(count(solid), count(cut));
    }
}
