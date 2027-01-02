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
    use brepkit_math::nurbs::surface::NurbsSurface;
    use brepkit_math::surfaces::{CylindricalSurface, SphericalSurface};
    use brepkit_math::vec::{Point3, Vec3};
    use brepkit_operations::boolean::{BooleanOp, boolean};
    use brepkit_operations::classify::{PointClassification, classify_point};
    use brepkit_operations::measure::{oriented_mesh_volume, solid_volume};
    use brepkit_operations::pipe::pipe;
    use brepkit_operations::primitives::{make_box, make_sphere};
    use brepkit_operations::sweep::{
        SweepContactMode, SweepCornerMode, SweepOptions, sweep, sweep_along_edges, sweep_smooth,
        sweep_with_options,
    };
    use brepkit_operations::tessellate::{
        TriangleMesh, is_watertight, tessellate, tessellate_solid,
    };
    use brepkit_operations::transform::transform_solid;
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

        /// Lines through `points`, each at its own knot.
        fn lines(self, points: &[(f64, f64, f64)], knots: &[f64]) -> NurbsCurve {
            let mut clamped = vec![knots[0]];
            clamped.extend(knots);
            clamped.push(knots[knots.len() - 1]);
            let points: Vec<Point3> = points.iter().map(|&(x, y, z)| self.at(x, y, z)).collect();
            let weights = vec![1.0; points.len()];
            NurbsCurve::new(1, clamped, points, weights).unwrap()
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

        /// A rectangle 4 by 3 about (x, 0, 0), its normal along z or against it.
        fn rectangle(self, topo: &mut Topology, x: f64, up: bool) -> FaceId {
            let mut corners = [
                (x - 2.0, -1.5),
                (x + 2.0, -1.5),
                (x + 2.0, 1.5),
                (x - 2.0, 1.5),
            ];
            if !up {
                corners.reverse();
            }
            let wire = self.wire(topo, &corners, vec![EdgeCurve::Line; 4]);
            self.face(topo, wire, vec![])
        }

        /// The circle that `ring` runs round, its parameter 0 lying `before`
        /// the origin on the way round.
        fn circle(self, before: f64) -> Circle3D {
            let centre = self.at(20.0, 0.0, 0.0);
            let from = self.along(-before.cos(), 0.0, -before.sin());
            Circle3D::new_with_ref(centre, self.about(0.0, 1.0, 0.0), 20.0, from).unwrap()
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

    fn check_solid(
        topo: &Topology,
        solid: SolidId,
        volume: f64,
        within: f64,
        label: &str,
    ) -> TriangleMesh {
        let report = validate_solid(topo, solid).unwrap();
        assert!(report.is_valid(), "{label}: {:?}", report.issues);
        let exact = solid_volume(topo, solid, 0.01).unwrap();
        assert!(
            (exact - volume).abs() < within * volume,
            "{label}: {exact} against {volume}"
        );
        let mesh = tessellate_solid(topo, solid, 0.01).unwrap();
        assert!(is_watertight(&mesh), "{label}");
        mesh
    }

    fn check(topo: &Topology, solid: SolidId, volume: f64, label: &str) {
        let mesh = check_solid(topo, solid, volume, 1e-7, label);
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

    /// The sides of a patch 4 by 3 bow out of its corners' plane and tilt its
    /// boundary by 9 degrees. It is swept from where it lies, as its corners
    /// stand square to the path.
    #[test]
    fn a_patch_with_bowed_sides_is_swept_from_where_it_lies() {
        for pose in Pose::all() {
            let mut topo = Topology::new();
            let at = |i: i32, j: i32| {
                let (x, y) = (2.0 * f64::from(i - 1), 1.5 * f64::from(j - 1));
                let z = match (i, j) {
                    (1, 1) => 1.0,
                    (1, _) | (_, 1) => 0.6 * (x - y).signum(),
                    _ => 0.2 * x * y / 3.0,
                };
                pose.at(x, y, z)
            };
            let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
            let rows = (0..3).map(|i| (0..3).map(|j| at(i, j)).collect()).collect();
            let weights = vec![vec![1.0; 3]; 3];
            let surface =
                NurbsSurface::new(2, 2, knots.clone(), knots.clone(), rows, weights).unwrap();
            let sides = [
                [(0, 0), (1, 0), (2, 0)],
                [(2, 0), (2, 1), (2, 2)],
                [(2, 2), (1, 2), (0, 2)],
                [(0, 2), (0, 1), (0, 0)],
            ]
            .map(|side| side.map(|(i, j)| at(i, j)));
            let v = sides.map(|side| topo.add_vertex(Vertex::new(side[0], 1e-7)));
            let edges = (0..4)
                .map(|i| {
                    let curve =
                        NurbsCurve::new(2, knots.clone(), sides[i].to_vec(), vec![1.0; 3]).unwrap();
                    let edge = Edge::new(v[i], v[(i + 1) % 4], EdgeCurve::NurbsCurve(curve));
                    OrientedEdge::new(topo.add_edge(edge), true)
                })
                .collect();
            let wire = topo.add_wire(Wire::new(edges, true).unwrap());
            let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(surface)));
            let path = pose.polyline(&[(0.0, 0.0), (0.0, 12.0)]);
            for (name, operation) in OPERATIONS {
                let solid = operation(&mut topo, face, &path);
                check(&topo, solid, 144.0, name);
            }
        }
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

    /// A corner well under a degree still parts the walls of a profile this
    /// wide by more than their fit takes.
    #[test]
    fn a_slight_corner_is_mitred() {
        for degrees in [0.01_f64, 0.2, 0.7, 0.9, 0.99] {
            let turn = degrees.to_radians();
            let end = (30.0 * turn.sin(), 30.0f64.mul_add(turn.cos(), 30.0));
            let volume =
                |area: f64, moment: f64| 60.0f64.mul_add(area, -2.0 * (turn / 2.0).tan() * moment);
            check_all(
                |pose| pose.polyline(&[(0.0, 0.0), (0.0, 30.0), end]),
                &OPERATIONS,
                [10, 6, 18],
                volume,
            );

            let mut topo = Topology::new();
            let upright = Pose::all()[0];
            let profile = upright.half_disc(&mut topo);
            let v = [(0.0, 0.0), (0.0, 30.0), end]
                .map(|(x, z)| topo.add_vertex(Vertex::new(Point3::new(x, 0.0, z), 1e-7)));
            let edges = [(0, 1), (1, 2)]
                .map(|(a, b)| topo.add_edge(Edge::new(v[a], v[b], EdgeCurve::Line)));
            let solid = sweep_along_edges(&mut topo, profile.face, &edges).unwrap();
            let want = volume(profile.area, profile.moment);
            check(&topo, solid, want, &format!("edges {degrees}"));
        }
    }

    /// A regular polygon of 400 sides about a circle of radius 20 turns by 0.9
    /// degrees at each corner.
    #[test]
    fn a_polygon_of_many_sides_is_mitred_at_each() {
        let half = PI / 400.0;
        let mut points = vec![(0.0, 0.0, 0.0)];
        points.extend((0..400).map(|k| {
            let at = half * f64::from(2 * k + 1);
            let out = 20.0 / half.cos();
            (out.mul_add(-at.cos(), 20.0), 0.0, out * at.sin())
        }));
        points.push((0.0, 0.0, 0.0));
        let knots: Vec<f64> = (0..points.len()).map(|k| k as f64).collect();
        for pose in Pose::all() {
            let mut topo = Topology::new();
            let profile = pose.rectangle(&mut topo, 0.0, true);
            let solid = sweep(&mut topo, profile, &pose.lines(&points, &knots)).unwrap();
            check(&topo, solid, 12.0 * 800.0 * half.tan() * 20.0, "polygon");
        }
    }

    /// Past the centre of the bend a profile moves against the path.
    #[test]
    fn a_profile_past_the_centre_of_a_bend_sweeps_a_solid_facing_out() {
        for (pose, quarters) in Pose::all().into_iter().zip([1, 2, 4]) {
            let path = pose.ring(quarters);
            for x in [10.0, 30.0, 60.0] {
                for up in [true, false] {
                    for (name, operation) in OPERATIONS {
                        let mut topo = Topology::new();
                        let profile = pose.rectangle(&mut topo, x, up);
                        let solid = operation(&mut topo, profile, &path);
                        let volume = 6.0 * PI * quarters as f64 * (20.0_f64 - x).abs();
                        let label = format!("{name} at {x}, {quarters} quarters, up {up}");
                        check(&topo, solid, volume, &label);
                    }
                }
            }
        }
    }

    /// The circle as two halves, with the profile where the chain ends its
    /// first half, and as one edge that starts anywhere on its own parameter.
    #[test]
    fn a_circle_of_edges_is_swept_from_any_vertex() {
        let volume = 480.0 * PI;
        for pose in Pose::all() {
            let mut topo = Topology::new();
            let profile = pose.rectangle(&mut topo, 0.0, true);
            let [near, far] =
                [0.0, 40.0].map(|x| topo.add_vertex(Vertex::new(pose.at(x, 0.0, 0.0), 1e-7)));
            let circle = EdgeCurve::Circle(pose.circle(0.0));
            let halves = [(far, near), (near, far)]
                .map(|(a, b)| topo.add_edge(Edge::new(a, b, circle.clone())));
            let solid = sweep_along_edges(&mut topo, profile, &halves).unwrap();
            check(&topo, solid, volume, "halves");

            for before in [0.0, 0.3, PI / 2.0, PI, 5.0] {
                let whole = EdgeCurve::Circle(pose.circle(before));
                let edge = topo.add_edge(Edge::new(near, near, whole));
                let solid = sweep_along_edges(&mut topo, profile, &[edge]).unwrap();
                check(&topo, solid, volume, &format!("whole from {before}"));
            }
        }
    }

    /// A triangle of side 5 with corners rounded at 10, started where a corner
    /// ends, so that the last quarter of the path turns about the profile's
    /// inner side. That side stays where it is over the walls' closing.
    #[test]
    fn a_side_the_path_closes_about_stays_in_place() {
        let (side, radius) = (5.0, 10.0);
        for pose in Pose::all() {
            let mut at = (0.0, 0.0);
            let mut points = vec![at];
            let mut weights = vec![1.0];
            for corner in 0..3 {
                let heading = f64::from(corner) * 2.0 * PI / 3.0;
                let go = |from: (f64, f64), angle: f64, by: f64| {
                    (
                        by.mul_add(angle.sin(), from.0),
                        by.mul_add(angle.cos(), from.1),
                    )
                };
                let straight = go(at, heading, side);
                let reach = radius * (PI / 3.0).tan();
                let tip = go(straight, heading, reach);
                at = go(tip, heading + 2.0 * PI / 3.0, reach);
                points.extend([
                    go(points[points.len() - 1], heading, side / 2.0),
                    straight,
                    tip,
                    at,
                ]);
                weights.extend([1.0, 1.0, (PI / 3.0).cos(), 1.0]);
            }
            let end = points.len() - 1;
            points[end] = points[0];
            let mut knots = vec![0.0];
            for k in 0..=6 {
                knots.extend([f64::from(k) / 6.0; 2]);
            }
            knots.push(1.0);
            let points = points.iter().map(|&(x, z)| pose.at(x, 0.0, z)).collect();
            let path = NurbsCurve::new(2, knots, points, weights).unwrap();
            let corners = [(0.0, -1.5), (radius, -1.5), (radius, 1.5), (0.0, 1.5)];
            for (name, operation) in OPERATIONS {
                let mut topo = Topology::new();
                let lines = vec![EdgeCurve::Line; 4];
                let wire = pose.wire(&mut topo, &corners, lines);
                let face = pose.face(&mut topo, wire, vec![]);
                let solid = operation(&mut topo, face, &path);
                let volume = 3.0 * radius * 3.0f64.mul_add(side, PI * radius);
                check(&topo, solid, volume, name);
                for face in solid_faces(&topo, solid).unwrap() {
                    let wire = topo.face(face).unwrap().outer_wire();
                    for oe in topo.wire(wire).unwrap().edges() {
                        let edge = topo.edge(oe.edge()).unwrap();
                        let [a, b] =
                            [edge.start(), edge.end()].map(|v| topo.vertex(v).unwrap().point());
                        assert!((b - a).length() > 1e-6, "{name}: no length at {a:?}");
                    }
                }
            }
        }
    }

    /// The sides of a patch 100 wide bow 5e-5 out of its corners' plane, so no
    /// plane holds them: each end is closed by the patch's own surface.
    #[test]
    fn a_shallow_patch_is_closed_by_its_own_surface() {
        for pose in Pose::all() {
            let mut topo = Topology::new();
            let at = |i: usize, j: usize| {
                let bow = if (i + j) % 2 == 1 { 1e-4 } else { 0.0 };
                pose.at(50.0 * i as f64 - 50.0, 50.0 * j as f64 - 50.0, bow)
            };
            let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
            let rows = (0..3).map(|i| (0..3).map(|j| at(i, j)).collect()).collect();
            let weights = vec![vec![1.0; 3]; 3];
            let surface =
                NurbsSurface::new(2, 2, knots.clone(), knots.clone(), rows, weights).unwrap();
            let sides = [
                [(0, 0), (1, 0), (2, 0)],
                [(2, 0), (2, 1), (2, 2)],
                [(2, 2), (1, 2), (0, 2)],
                [(0, 2), (0, 1), (0, 0)],
            ]
            .map(|side| side.map(|(i, j)| at(i, j)));
            let v = sides.map(|side| topo.add_vertex(Vertex::new(side[0], 1e-7)));
            let edges = (0..4)
                .map(|i| {
                    let curve =
                        NurbsCurve::new(2, knots.clone(), sides[i].to_vec(), vec![1.0; 3]).unwrap();
                    let edge = Edge::new(v[i], v[(i + 1) % 4], EdgeCurve::NurbsCurve(curve));
                    OrientedEdge::new(topo.add_edge(edge), true)
                })
                .collect();
            let wire = topo.add_wire(Wire::new(edges, true).unwrap());
            let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(surface)));
            let path = pose.polyline(&[(0.0, 0.0), (0.0, 30.0)]);
            for (name, operation) in OPERATIONS {
                let solid = operation(&mut topo, face, &path);
                check(&topo, solid, 300_000.0, name);
                for face in solid_faces(&topo, solid).unwrap() {
                    let face = topo.face(face).unwrap();
                    for oe in topo.wire(face.outer_wire()).unwrap().edges() {
                        let edge = topo.edge(oe.edge()).unwrap();
                        let [a, b] =
                            [edge.start(), edge.end()].map(|v| topo.vertex(v).unwrap().point());
                        let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
                        let middle =
                            edge.curve()
                                .evaluate_with_endpoints(f64::midpoint(t0, t1), a, b);
                        let off = match face.surface() {
                            FaceSurface::Plane { normal, d } => {
                                let v = middle - Point3::new(0.0, 0.0, 0.0);
                                (v.dot(*normal) - d).abs()
                            }
                            surface => {
                                let (u, v) = surface.project_point(middle).unwrap();
                                (surface.evaluate(u, v).unwrap() - middle).length()
                            }
                        };
                        assert!(off < 1e-6, "{name}: an edge lies {off:e} off its face");
                    }
                }
            }
        }
    }

    /// The ends of a slit ring do not meet, and each has a cap. The mesh keeps
    /// the ends of its walls apart.
    #[test]
    fn a_path_whose_ends_nearly_meet_is_open() {
        for (pose, slit) in Pose::all().into_iter().zip([2e-5, 5e-5, 1e-4]) {
            let ring = pose.ring(4);
            let slit = 1.0 - slit / (2.0 * PI * 20.0);
            let (path, _) = brepkit_math::nurbs::knot_ops::curve_split(&ring, slit).unwrap();
            for (name, operation) in OPERATIONS {
                let mut topo = Topology::new();
                let profile = pose.stadium(&mut topo);
                let solid = operation(&mut topo, profile.face, &path);
                let whole = 2.0 * PI * 20.0f64.mul_add(profile.area, -profile.moment);
                let mesh = oriented_mesh_volume(&check_solid(&topo, solid, whole, 1e-5, name));
                assert!((mesh - whole).abs() < 0.01 * whole, "{name}: meshed {mesh}");
                assert_eq!(solid_faces(&topo, solid).unwrap().len(), 18, "{name}");
            }
        }
    }

    /// Ends that miss by less than the edges of a chain may close the path, and
    /// a guide that misses by as much still leads round it.
    #[test]
    fn a_path_whose_ends_miss_by_a_rounding_closes() {
        for pose in Pose::all() {
            let cut = |ring: &NurbsCurve| {
                let slit = 1.0 - 5e-6 / (2.0 * PI * 20.0);
                brepkit_math::nurbs::knot_ops::curve_split(ring, slit)
                    .unwrap()
                    .0
            };
            let ring = pose.ring(4);
            let path = cut(&ring);
            let whole =
                |profile: &Profile| 2.0 * PI * 20.0f64.mul_add(profile.area, -profile.moment);
            for (name, operation) in OPERATIONS {
                let mut topo = Topology::new();
                let profile = pose.stadium(&mut topo);
                let solid = operation(&mut topo, profile.face, &path);
                check_solid(&topo, solid, whole(&profile), 1e-6, name);
                assert_eq!(solid_faces(&topo, solid).unwrap().len(), 16, "{name}");
            }
            let mut topo = Topology::new();
            let profile = pose.stadium(&mut topo);
            let ends = [path.domain().0, path.domain().1].map(|t| path.evaluate(t));
            let ends = ends.map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
            let edge = topo.add_edge(Edge::new(
                ends[0],
                ends[1],
                EdgeCurve::NurbsCurve(path.clone()),
            ));
            let solid = sweep_along_edges(&mut topo, profile.face, &[edge]).unwrap();
            check_solid(&topo, solid, whole(&profile), 1e-6, "edge");
            assert_eq!(solid_faces(&topo, solid).unwrap().len(), 16, "edge");

            let up = pose.at(0.0, 0.0, 0.0) - pose.at(0.0, 5.0, 0.0);
            let lift = |curve: &NurbsCurve| {
                let points = curve.control_points().iter().map(|&p| p + up).collect();
                NurbsCurve::new(
                    curve.degree(),
                    curve.knots().to_vec(),
                    points,
                    curve.weights().to_vec(),
                )
                .unwrap()
            };
            for (name, path, guide) in [
                ("both miss", &path, lift(&path)),
                ("the guide misses", &ring, lift(&path)),
            ] {
                let mut topo = Topology::new();
                let profile = pose.stadium(&mut topo);
                let options = SweepOptions {
                    aux_spine: Some(guide),
                    ..SweepOptions::default()
                };
                let solid = sweep_with_options(&mut topo, profile.face, path, &options).unwrap();
                check_solid(&topo, solid, whole(&profile), 1e-6, name);
            }
        }
    }

    /// The path of a square that keeps its orientation turns back across the
    /// square's plane by 1.3e-6, between any even samples of it.
    #[test]
    fn a_fixed_profile_is_refused_along_a_path_that_turns_back_a_little() {
        for pose in Pose::all() {
            let path = |slow: f64| {
                let points = [
                    (0.0, 0.0),
                    (0.0, slow / 3.0),
                    (1.0 / 3.0, 2.0 * slow / 3.0 - 0.1),
                ];
                let mut points: Vec<Point3> =
                    points.iter().map(|&(x, z)| pose.at(x, 0.0, z)).collect();
                points.push(pose.at(1.0, 0.0, 1.0 / 3.0 - 0.3 + slow));
                let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
                NurbsCurve::new(3, knots, points, vec![1.0; 4]).unwrap()
            };
            let options = SweepOptions {
                contact_mode: SweepContactMode::Fixed,
                ..SweepOptions::default()
            };
            let mut topo = Topology::new();
            let square = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)];
            let wire = pose.wire(&mut topo, &square, vec![EdgeCurve::Line; 4]);
            let face = pose.face(&mut topo, wire, vec![]);
            assert!(sweep_with_options(&mut topo, face, &path(0.0899), &options).is_err());
            let rising = sweep_with_options(&mut topo, face, &path(0.0901), &options).unwrap();
            check_solid(&topo, rising, 1.0 / 3.0 - 0.3 + 0.0901, 1e-7, "rising");
        }
    }

    /// The guide crosses the path at a third of the way, between any even
    /// samples of either.
    #[test]
    fn a_guide_that_crosses_the_path_is_refused() {
        for pose in Pose::all() {
            let mut topo = Topology::new();
            let profile = pose.stadium(&mut topo);
            let path = pose.polyline(&[(0.0, 0.0), (0.0, 10.0)]);
            let past = |end: f64| pose.lines(&[(1.0, 0.0, 0.0), (end, 0.0, 10.0)], &[0.0, 1.0]);
            assert!(pipe(&mut topo, profile.face, &path, Some(&past(-2.0))).is_err());
            let far = pose.polyline(&[(0.0, 0.0), (0.0, 1e4)]);
            for (path, end, z) in [(&far, -2.0, 1e4), (&path, 0.0, 10.0), (&path, 5e-8, 10.0)] {
                let guide = pose.lines(&[(1.0, 0.0, 0.0), (end, 0.0, z)], &[0.0, 1.0]);
                assert!(pipe(&mut topo, profile.face, path, Some(&guide)).is_err());
            }
            let solid = pipe(&mut topo, profile.face, &path, Some(&past(0.01))).unwrap();
            check_solid(&topo, solid, profile.area * 10.101 / 3.0, 1e-6, "near");
        }
    }

    /// Two sides of a patch bow along the path, which the mitre flattens. Seen
    /// along it, their control points step back but the sides do not.
    #[test]
    fn a_side_that_runs_on_past_a_control_point_behind_is_mitred() {
        for pose in Pose::all() {
            let mut topo = Topology::new();
            let rows: Vec<Vec<Point3>> = [(-2.0, 0.0), (0.0, 0.6), (-0.2, 0.6), (2.0, 0.0)]
                .iter()
                .map(|&(x, z)| vec![pose.at(x, -1.5, z), pose.at(x, 1.5, z)])
                .collect();
            let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
            let side = |j: usize, back: bool| {
                let mut points: Vec<Point3> = rows.iter().map(|row| row[j]).collect();
                if back {
                    points.reverse();
                }
                EdgeCurve::NurbsCurve(
                    NurbsCurve::new(3, knots.clone(), points, vec![1.0; 4]).unwrap(),
                )
            };
            let curves = vec![
                side(0, false),
                EdgeCurve::Line,
                side(1, true),
                EdgeCurve::Line,
            ];
            let corners = [(-2.0, -1.5), (2.0, -1.5), (2.0, 1.5), (-2.0, 1.5)];
            let wire = pose.wire(&mut topo, &corners, curves);
            let surface = NurbsSurface::new(
                3,
                1,
                knots.clone(),
                vec![0.0, 0.0, 1.0, 1.0],
                rows.clone(),
                vec![vec![1.0; 2]; 4],
            )
            .unwrap();
            let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(surface)));
            let turn = [(0.0, 0.0, 0.0), (0.0, 0.0, 20.0), (0.0, 20.0, 20.0)];
            let solid = mitred(&mut topo, face, &pose.lines(&turn, &[0.0, 0.5, 1.0]));
            check_solid(&topo, solid, 480.0, 1e-7, "patch");
        }
    }

    /// The rim of a hemisphere lies in a plane, and the hemisphere still closes
    /// each end.
    #[test]
    fn a_hemisphere_is_closed_by_itself() {
        for pose in Pose::all() {
            for side in [1.0, -1.0] {
                for (path, volume) in [
                    (pose.ring(1), 40.0 * PI * PI),
                    (pose.polyline(&[(0.0, 0.0), (0.0, 10.0)]), 40.0 * PI),
                ] {
                    for (name, operation) in OPERATIONS {
                        let mut topo = Topology::new();
                        let up = pose.about(0.0, 0.0, side);
                        let rim = Circle3D::new(pose.at(0.0, 0.0, 0.0), up, 2.0).unwrap();
                        let start = topo.add_vertex(Vertex::new(rim.evaluate(0.0), 1e-7));
                        let edge = topo.add_edge(Edge::new(start, start, EdgeCurve::Circle(rim)));
                        let wire = Wire::new(vec![OrientedEdge::new(edge, true)], true).unwrap();
                        let wire = topo.add_wire(wire);
                        let ball = SphericalSurface::with_axis(
                            pose.at(0.0, 0.0, 0.0),
                            2.0,
                            pose.along(0.0, 0.0, side),
                        )
                        .unwrap();
                        let face =
                            topo.add_face(Face::new(wire, vec![], FaceSurface::Sphere(ball)));
                        let solid = operation(&mut topo, face, &path);
                        let faces = solid_faces(&topo, solid).unwrap();
                        let balls = faces.iter().filter(|&&f| {
                            matches!(topo.face(f).unwrap().surface(), FaceSurface::Sphere(_))
                        });
                        assert_eq!(balls.count(), 2, "{name}");
                        check(&topo, solid, volume, name);
                    }
                }
            }
        }
    }

    /// The walls on each side of a corner of a chain meet in the plane halving
    /// it, so the solid holds the profile's area times the path's length.
    #[test]
    fn a_chain_of_edges_is_mitred_at_its_corners() {
        for pose in Pose::all() {
            let arc = |x: f64, z: f64, side: f64| {
                let about = pose.about(0.0, side, 0.0);
                EdgeCurve::Circle(Circle3D::new(pose.at(x, 0.0, z), about, 10.0).unwrap())
            };
            let line = || EdgeCurve::Line;
            let turn = 5.0 * PI;
            let closed = vec![
                (0.0, 0.0),
                (0.0, 20.0),
                (30.0, 20.0),
                (30.0, 0.0),
                (0.0, 0.0),
            ];
            for (name, points, curves, length) in [
                (
                    "right angle",
                    vec![(0.0, 0.0), (0.0, 10.0), (10.0, 10.0)],
                    vec![line(), line()],
                    20.0,
                ),
                (
                    "half a right angle",
                    vec![(0.0, 0.0), (0.0, 10.0), (10.0, 20.0)],
                    vec![line(), line()],
                    10.0f64.mul_add(2.0f64.sqrt(), 10.0),
                ),
                (
                    "arc then corner",
                    vec![(0.0, 0.0), (0.0, 20.0), (10.0, 30.0), (10.0, 50.0)],
                    vec![line(), arc(10.0, 20.0, 1.0), line()],
                    40.0 + turn,
                ),
                (
                    "corner then arc",
                    vec![(0.0, 0.0), (0.0, 20.0), (20.0, 20.0), (30.0, 30.0)],
                    vec![line(), line(), arc(20.0, 30.0, -1.0)],
                    40.0 + turn,
                ),
                (
                    "closed",
                    closed,
                    vec![line(), line(), line(), line()],
                    100.0,
                ),
            ] {
                let mut topo = Topology::new();
                let v: Vec<_> = points
                    .iter()
                    .map(|&(x, z)| topo.add_vertex(Vertex::new(pose.at(x, 0.0, z), 1e-7)))
                    .collect();
                let edges: Vec<EdgeId> = curves
                    .into_iter()
                    .zip(v.windows(2))
                    .map(|(curve, ends)| topo.add_edge(Edge::new(ends[0], ends[1], curve)))
                    .collect();
                for profile in [
                    pose.stadium(&mut topo),
                    Profile {
                        face: pose.rectangle(&mut topo, 0.0, true),
                        area: 12.0,
                        moment: 0.0,
                    },
                ] {
                    let solid = sweep_along_edges(&mut topo, profile.face, &edges).unwrap();
                    check_solid(&topo, solid, profile.area * length, 1e-7, name);
                }
            }
        }
    }

    /// Lines and arcs of radius `r` in the xz plane from the origin along z,
    /// each `(length, turn before it, r)`, a line where `r` is 0. Gives the
    /// edges and each one's length.
    fn chain(pose: Pose, topo: &mut Topology, parts: &[(f64, f64, f64)]) -> (Vec<EdgeId>, f64) {
        let (mut x, mut z, mut way) = (0.0, 0.0, 0.0f64);
        let mut from = topo.add_vertex(Vertex::new(pose.at(x, 0.0, z), 1e-7));
        let mut edges = Vec::new();
        for &(length, turn, r) in parts {
            way += turn.to_radians();
            let curve = if r > 0.0 {
                let (cx, cz) = (x + r * way.cos(), z - r * way.sin());
                way += length / r;
                (x, z) = (cx - r * way.cos(), cz + r * way.sin());
                let about = pose.about(0.0, 1.0, 0.0);
                EdgeCurve::Circle(Circle3D::new(pose.at(cx, 0.0, cz), about, r).unwrap())
            } else {
                (x, z) = (x + length * way.sin(), z + length * way.cos());
                EdgeCurve::Line
            };
            let to = topo.add_vertex(Vertex::new(pose.at(x, 0.0, z), 1e-7));
            edges.push(topo.add_edge(Edge::new(from, to, curve)));
            from = to;
        }
        (edges, parts.iter().map(|part| part.0).sum())
    }

    /// An edge shorter than the mitres at its two ends need. One such edge
    /// sent the whole path to a sweep that cuts every corner and crosses
    /// itself.
    #[test]
    fn a_short_edge_between_slight_corners_keeps_the_sweep_whole() {
        let arc = |degrees: f64, r: f64| r * degrees.to_radians();
        let rounded = vec![
            (arc(60.0, 20.0), 0.0, 20.0),
            (0.02, 2.0, 0.0),
            (arc(60.0, 20.0), 2.0, 20.0),
        ];
        let turned = vec![
            (arc(60.0, 20.0), 0.0, 20.0),
            (0.1, 20.0, 0.0),
            (arc(60.0, 20.0), 20.0, 20.0),
        ];
        let mut starts_short = vec![(0.05, 0.0, 0.0)];
        starts_short.extend(vec![(3.5, 5.0, 0.0); 19]);
        let mut ends_short = vec![(3.5, 0.0, 0.0)];
        ends_short.extend(vec![(3.5, 5.0, 0.0); 12]);
        ends_short.extend([(0.03, 5.0, 0.0), (0.02, 4.0, 0.0)]);
        for pose in Pose::all() {
            for parts in [&rounded, &turned, &starts_short, &ends_short] {
                let mut topo = Topology::new();
                let (edges, length) = chain(pose, &mut topo, parts);
                for profile in [
                    pose.stadium(&mut topo),
                    Profile {
                        face: pose.rectangle(&mut topo, 0.0, true),
                        area: 12.0,
                        moment: 0.0,
                    },
                ] {
                    let solid = sweep_along_edges(&mut topo, profile.face, &edges).unwrap();
                    check_solid(&topo, solid, profile.area * length, 2e-4, "short edge");
                }
            }
        }
    }

    /// The mitre reaches 17.99 back along each edge of 20, and the control
    /// points of the profile's arcs would need 20.09.
    #[test]
    fn a_mitre_that_fits_its_edges_is_not_cut() {
        for pose in Pose::all() {
            let mut topo = Topology::new();
            let rolled = Pose(pose.0 * Mat4::rotation_z(20.0f64.to_radians()));
            let parts = [(20.0, 0.0, 0.0), (20.0, 150.0, 0.0)];
            let (edges, length) = chain(rolled, &mut topo, &parts);
            let profile = pose.stadium(&mut topo);
            let solid = sweep_along_edges(&mut topo, profile.face, &edges).unwrap();
            check_solid(&topo, solid, profile.area * length, 1e-7, "rolled corner");
        }
    }

    /// The walls beside a short edge stand off the path by the profile's half
    /// width, and by no more than one mitre of the whole turn does.
    #[test]
    fn the_walls_beside_a_short_edge_stay_beside_the_path() {
        for (pose, degrees) in Pose::all().into_iter().zip([2.0, 10.0, 20.0]) {
            let mut topo = Topology::new();
            let parts = [(10.0, 0.0, 0.0), (0.02, degrees, 0.0), (10.0, degrees, 0.0)];
            let (edges, _) = chain(pose, &mut topo, &parts);
            let legs: Vec<(Point3, Point3)> = edges
                .iter()
                .map(|&e| {
                    let edge = topo.edge(e).unwrap();
                    let [a, b] =
                        [edge.start(), edge.end()].map(|v| topo.vertex(v).unwrap().point());
                    (a, b)
                })
                .collect();
            let off_path = |p: Point3| {
                let to_leg = |&(a, b): &(Point3, Point3)| {
                    let along = b - a;
                    let f = (p - a).dot(along) / along.dot(along);
                    (p - (a + along * f.clamp(0.0, 1.0))).length()
                };
                legs.iter().map(to_leg).fold(f64::MAX, f64::min)
            };
            let across = pose.along(0.0, 1.0, 0.0);
            let level = |p: Point3| (p - pose.at(0.0, 0.0, 0.0)).dot(across);
            let profile = pose.rectangle(&mut topo, 0.0, true);
            let solid = sweep_along_edges(&mut topo, profile, &edges).unwrap();
            let most = 2.0 / degrees.to_radians().cos();
            let mut walls = 0;
            for face in solid_faces(&topo, solid).unwrap() {
                let mesh = tessellate(&topo, face, 0.002).unwrap();
                let levels = mesh.positions.iter().map(|&p| level(p));
                let (lo, hi) =
                    levels.fold((f64::MAX, f64::MIN), |(lo, hi), y| (lo.min(y), hi.max(y)));
                assert!(
                    lo > -1.5 - 1e-6 && hi < 1.5 + 1e-6,
                    "{degrees}: {lo} to {hi}"
                );
                if hi - lo < 1.0 {
                    continue;
                }
                walls += 1;
                for &p in &mesh.positions {
                    let off = off_path(p - across * level(p));
                    assert!(
                        off > 2.0 - 1e-3 && off < most + 1e-3,
                        "{degrees}: a wall {off} off the path, {most} at most"
                    );
                }
            }
            assert!(walls >= 8, "{degrees}: {walls} walls");
        }
    }

    /// Each edge of the path has a third of its parameter, so nearly all of
    /// each law's bend lies on the short middle one.
    #[test]
    fn a_scale_law_keeps_its_shape_on_an_edge_too_short_to_mitre() {
        type Law = fn(f64) -> f64;
        let laws: [(&str, Law, f64); 2] = [
            (
                "peak",
                |t| 1.0 + (1.0 - ((t - 0.5) / 0.15).powi(2)).max(0.0),
                3.0,
            ),
            ("sine", |t| 1.0 + 0.5 * (PI * t).sin(), 2.25),
        ];
        let short = 0.02;
        for pose in Pose::all() {
            for (name, law, half_width) in laws {
                let (a, b) = (2.0f64.to_radians(), 4.0f64.to_radians());
                let (x, z) = (short * a.sin(), 20.0 + short * a.cos());
                let end = (x + 20.0 * b.sin(), z + 20.0 * b.cos());
                let path = pose.polyline(&[(0.0, 0.0), (0.0, 20.0), (x, z), end]);
                let steps = 3000;
                let volume: f64 = (0..steps)
                    .map(|i| {
                        let length = if i / (steps / 3) == 1 { short } else { 20.0 };
                        let size = law((f64::from(i) + 0.5) / f64::from(steps));
                        12.0 * size * size * length * 3.0 / f64::from(steps)
                    })
                    .sum();
                let mut topo = Topology::new();
                let profile = pose.rectangle(&mut topo, 0.0, true);
                let options = SweepOptions {
                    corner_mode: SweepCornerMode::Miter,
                    scale_law: Some(Box::new(law)),
                    ..SweepOptions::default()
                };
                let solid = sweep_with_options(&mut topo, profile, &path, &options).unwrap();
                let mesh = check_solid(&topo, solid, volume, 2e-5, name);
                let across = pose.along(0.0, 1.0, 0.0);
                let widest = mesh
                    .positions
                    .iter()
                    .map(|&p| (p - pose.at(0.0, 0.0, 0.0)).dot(across).abs())
                    .fold(0.0, f64::max);
                assert!(
                    (widest - half_width).abs() < 0.01 * half_width,
                    "{name}: {widest} wide to one side, {half_width} wanted"
                );
            }
        }
    }

    /// The bridge starts on the square profile and ends in the corner's plane,
    /// where the section is `1 / cos(20)` times as wide along the bend.
    #[test]
    fn a_scale_law_does_not_favour_the_larger_end_of_a_short_edge() {
        let turn = 20.0f64.to_radians();
        let wide = 1.25 * 2.0 * f64::midpoint(1.0, 1.0 / turn.cos());
        for pose in Pose::all() {
            let end = (20.0 * turn.sin(), 0.02 + 20.0 * turn.cos());
            let path = pose.polyline(&[(0.0, 0.0), (0.0, 0.02), end]);
            let mut topo = Topology::new();
            let profile = pose.rectangle(&mut topo, 0.0, true);
            let options = SweepOptions {
                corner_mode: SweepCornerMode::Miter,
                scale_law: Some(Box::new(|t| 1.0 + t)),
                ..SweepOptions::default()
            };
            let solid = sweep_with_options(&mut topo, profile, &path, &options).unwrap();
            for (x, inside) in [(0.998 * wide, true), (1.002 * wide, false)] {
                for x in [x, -x] {
                    let class = classify_point(&topo, solid, pose.at(x, 0.0, 0.01), 0.001, 1e-7);
                    let wanted = if inside {
                        PointClassification::Inside
                    } else {
                        PointClassification::Outside
                    };
                    assert_eq!(class.unwrap(), wanted, "{x} from the path");
                }
            }
        }
    }

    /// The direction all but follows the short edge, so the frames of the
    /// edges beside it differ by nearly half a turn.
    #[test]
    fn a_constant_normal_keeps_the_section_whole_on_a_short_edge() {
        let (a, b) = (10.0f64.to_radians(), 20.0f64.to_radians());
        let short = (0.1 * a.sin(), 20.0 + 0.1 * a.cos());
        let end = (short.0 + 20.0 * b.sin(), short.1 + 20.0 * b.cos());
        for pose in Pose::all() {
            for off in [0.001, 0.05, 0.2] {
                let path = pose.polyline(&[(0.0, 0.0), (0.0, 20.0), short, end]);
                let mut topo = Topology::new();
                let profile = pose.rectangle(&mut topo, 0.0, true);
                let normal = pose.along(a.sin() + off, off, a.cos());
                let options = SweepOptions {
                    contact_mode: SweepContactMode::ConstantNormal(normal),
                    corner_mode: SweepCornerMode::Miter,
                    ..SweepOptions::default()
                };
                let solid = sweep_with_options(&mut topo, profile, &path, &options).unwrap();
                let name = format!("{off} off the short edge");
                check_solid(&topo, solid, 12.0 * 40.1, 1e-4, &name);
            }
        }
    }

    /// The short edges wind nine times round the path's direction, which rolls
    /// the profile by about half a turn. Every section across that direction
    /// is the whole profile.
    #[test]
    fn a_winding_run_of_short_edges_keeps_the_section_whole() {
        let lean = 20.0f64.to_radians();
        for pose in Pose::all() {
            for short in [0.1, 0.3] {
                let mut points = vec![(0.0, 0.0, 0.0), (0.0, 0.0, 20.0)];
                let mut end = points[1];
                for k in 0..72 {
                    let round = f64::from(k) * PI / 4.0;
                    end.0 += short * lean.sin() * round.cos();
                    end.1 += short * lean.sin() * round.sin();
                    end.2 += short * lean.cos();
                    points.push(end);
                }
                points.push((end.0, end.1, end.2 + 20.0));
                let knots: Vec<f64> = (0..75).map(f64::from).collect();
                let path = pose.lines(&points, &knots);
                let mut topo = Topology::new();
                let profile = pose.rectangle(&mut topo, 0.0, true);
                let options = SweepOptions {
                    corner_mode: SweepCornerMode::Miter,
                    ..SweepOptions::default()
                };
                let solid = sweep_with_options(&mut topo, profile, &path, &options).unwrap();
                let name = format!("winding edges of {short}");
                check_solid(&topo, solid, 12.0 * (end.2 + 20.0), 5e-4, &name);
            }
        }
    }

    /// At 175 degrees the mitre reaches 46 back along each edge.
    #[test]
    fn a_path_that_all_but_turns_back_is_mitred_and_past_the_limit_an_error() {
        for pose in Pose::all() {
            for (degrees, fits) in [(175.0, true), (179.5, false), (180.0, false)] {
                let mut topo = Topology::new();
                let parts = [(100.0, 0.0, 0.0), (100.0, degrees, 0.0)];
                let (edges, length) = chain(pose, &mut topo, &parts);
                let profile = pose.rectangle(&mut topo, 0.0, true);
                let swept = sweep_along_edges(&mut topo, profile, &edges);
                if fits {
                    check_solid(&topo, swept.unwrap(), 12.0 * length, 1e-7, "175 degrees");
                } else {
                    let error = swept.unwrap_err().to_string();
                    assert!(error.contains("turns back at a corner"), "{error}");
                }
            }
        }
    }

    #[test]
    fn a_short_edge_between_wide_corners_is_an_error() {
        for pose in Pose::all() {
            let mut topo = Topology::new();
            let parts = [(20.0, 0.0, 0.0), (1.0, 45.0, 0.0), (20.0, 45.0, 0.0)];
            let (edges, _) = chain(pose, &mut topo, &parts);
            let profile = pose.rectangle(&mut topo, 0.0, true);
            let swept = sweep_along_edges(&mut topo, profile, &edges);
            let error = swept.unwrap_err().to_string();
            assert!(error.contains("too short between two corners"), "{error}");
        }
    }

    /// An edge on a closed spline that runs on past the spline's own ends: the
    /// kernel reads it as the whole spline, which its vertices do not bound.
    #[test]
    fn a_side_past_the_ends_of_its_closed_spline_is_refused() {
        for pose in Pose::all() {
            let mut topo = Topology::new();
            let round: Vec<Point3> = [
                (2.0, 0.0),
                (2.0, 2.0),
                (0.0, 2.0),
                (-2.0, 2.0),
                (-2.0, 0.0),
                (-2.0, -2.0),
                (0.0, -2.0),
                (2.0, -2.0),
                (2.0, 0.0),
            ]
            .iter()
            .map(|&(x, y)| pose.at(x, y, 0.0))
            .collect();
            let knots = vec![
                0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
            ];
            let weights = (0..9)
                .map(|i| if i % 2 == 0 { 1.0 } else { FRAC_1_SQRT_2 })
                .collect();
            let spline = EdgeCurve::NurbsCurve(NurbsCurve::new(2, knots, round, weights).unwrap());
            let h = 3.0f64.sqrt();
            let wire = pose.wire(
                &mut topo,
                &[(1.0, -h), (1.0, h)],
                vec![spline.clone(), EdgeCurve::Line],
            );
            let face = pose.face(&mut topo, wire, vec![]);
            for path in [pose.ring(1), pose.polyline(&[(0.0, 0.0), (0.0, 10.0)])] {
                assert!(sweep(&mut topo, face, &path).is_err());
            }
            let ends = [(1.0, -h), (1.0, h)]
                .map(|(x, y)| topo.add_vertex(Vertex::new(pose.at(x, y, 0.0), 1e-7)));
            let path = topo.add_edge(Edge::new(ends[0], ends[1], spline));
            let small = pose.rectangle(&mut topo, 0.0, true);
            assert!(sweep_along_edges(&mut topo, small, &[path]).is_err());
        }
    }

    /// An arc whose vertices stand off it, as a file's can: its walls and rims
    /// run onto the vertices together.
    #[test]
    fn an_arc_that_stands_off_its_vertices_makes_a_valid_solid() {
        for pose in Pose::all() {
            for (path, volume) in [
                (pose.ring(1), PI / 2.0 * 40.0f64.mul_add(PI, -16.0 / 3.0)),
                (pose.polyline(&[(0.0, 0.0), (0.0, 10.0)]), 20.0 * PI),
            ] {
                for (name, operation) in OPERATIONS {
                    let mut topo = Topology::new();
                    let up = pose.about(0.0, 0.0, 1.0);
                    let arc = Circle3D::new(pose.at(0.0, 5e-5, 0.0), up, 2.0).unwrap();
                    let curves = vec![EdgeCurve::Circle(arc), EdgeCurve::Line];
                    let wire = pose.wire(&mut topo, &[(0.0, -2.0), (0.0, 2.0)], curves);
                    let face = pose.face(&mut topo, wire, vec![]);
                    let solid = operation(&mut topo, face, &path);
                    check_solid(&topo, solid, volume, 1e-4, name);
                }
            }
        }
    }

    /// An outline parts a ball in two. The larger part bulges out past the
    /// outline, so its walls would run through it.
    #[test]
    fn more_than_half_a_ball_is_refused() {
        for pose in Pose::all() {
            for (centre, is_less) in [(-1.0, true), (1.0, false)] {
                let mut topo = Topology::new();
                let up = pose.along(0.0, 0.0, 1.0);
                let rim = Circle3D::new(pose.at(0.0, 0.0, 0.0), up, 3.0f64.sqrt()).unwrap();
                let start = topo.add_vertex(Vertex::new(rim.evaluate(0.0), 1e-7));
                let edge = topo.add_edge(Edge::new(start, start, EdgeCurve::Circle(rim)));
                let wire = Wire::new(vec![OrientedEdge::new(edge, true)], true).unwrap();
                let wire = topo.add_wire(wire);
                let centre = pose.at(0.0, 0.0, centre);
                let ball = SphericalSurface::with_axis(centre, 2.0, up).unwrap();
                let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Sphere(ball)));
                match sweep(&mut topo, face, &pose.ring(1)) {
                    Ok(solid) if is_less => {
                        check_solid(&topo, solid, 30.0 * PI * PI, 1e-6, "cap");
                    }
                    swept => assert!(!is_less && swept.is_err()),
                }
            }
        }
    }

    /// A ball's cap that a cut leaves, in a part and in the pocket it was cut
    /// from.
    #[test]
    fn a_ball_cap_from_a_cut_is_swept() {
        for (operation, name) in [(BooleanOp::Intersect, "lens"), (BooleanOp::Cut, "pocket")] {
            let mut topo = Topology::new();
            let ball = make_sphere(&mut topo, 2.0, 32).unwrap();
            let block = make_box(&mut topo, 10.0, 10.0, 10.0).unwrap();
            transform_solid(&mut topo, block, &Mat4::translation(-5.0, -5.0, 1.0)).unwrap();
            let part = boolean(&mut topo, operation, block, ball).unwrap();
            let is_cap =
                |&f: &FaceId| matches!(topo.face(f).unwrap().surface(), FaceSurface::Sphere(_));
            let cap = solid_faces(&topo, part).unwrap().into_iter().find(is_cap);
            let path = Pose::all()[0].polyline(&[(0.0, 1.0), (0.0, 6.0)]);
            let solid = sweep(&mut topo, cap.unwrap(), &path).unwrap();
            check_solid(&topo, solid, 15.0 * PI, 1e-6, name);
        }
    }

    /// A turn at the end of a path of many spans is fitted as closely as one
    /// at the end of few.
    #[test]
    fn a_turn_after_many_spans_keeps_its_shape() {
        for pose in Pose::all() {
            let turn = |spans: usize| {
                let mut points = vec![(0.0, 0.0, 0.0)];
                let mut knots = vec![0.0];
                for k in 0..spans {
                    let z = k as f64;
                    points.extend([(0.0, 0.0, 0.01 * (z + 0.5)), (0.0, 0.0, 0.01 * (z + 1.0))]);
                }
                let top = 0.01 * spans as f64;
                points.extend([(0.0, 0.0, top + 1.0), (1.0, 0.0, top + 1.0)]);
                for k in 0..=spans + 1 {
                    knots.extend([k as f64 / (spans + 1) as f64; 2]);
                }
                knots.push(1.0);
                let mut weights = vec![1.0; points.len()];
                weights[2 * spans + 1] = FRAC_1_SQRT_2;
                let points = points.iter().map(|&(x, y, z)| pose.at(x, y, z)).collect();
                NurbsCurve::new(2, knots, points, weights).unwrap()
            };
            for spans in [1, 341, 1200] {
                let mut topo = Topology::new();
                let h = 0.25;
                let wire = pose.wire(
                    &mut topo,
                    &[(-h, -h), (h, -h), (h, h), (-h, h)],
                    vec![EdgeCurve::Line; 4],
                );
                let face = pose.face(&mut topo, wire, vec![]);
                let solid = sweep(&mut topo, face, &turn(spans)).unwrap();
                let length = 0.01f64.mul_add(spans as f64, PI / 2.0);
                let label = format!("{spans} spans");
                check_solid(&topo, solid, 0.25 * length, 1e-6, &label);
            }
        }
    }

    /// A guide that stands at the centre of a ring gives each section its
    /// direction there.
    #[test]
    fn a_guide_can_stand_at_the_centre_of_a_ring() {
        for pose in Pose::all() {
            let mut topo = Topology::new();
            let profile = pose.stadium(&mut topo);
            let centre = pose.at(20.0, 0.0, 0.0);
            let knots = vec![0.0, 0.0, 1.0, 1.0];
            let guide = NurbsCurve::new(1, knots, vec![centre; 2], vec![1.0; 2]).unwrap();
            let options = SweepOptions {
                aux_spine: Some(guide),
                ..SweepOptions::default()
            };
            let path = pose.ring(4);
            let solid = sweep_with_options(&mut topo, profile.face, &path, &options).unwrap();
            let volume = 2.0 * PI * 20.0f64.mul_add(profile.area, -profile.moment);
            check(&topo, solid, volume, "ring");
        }
    }

    /// A side of a square 1e-3 wide that bows out by 8e-6 is no line, and the
    /// face it bounds keeps the splines that are.
    #[test]
    fn a_slight_bow_is_kept_and_the_profile_left_as_it_was() {
        let (h, bow, radius) = (5e-4, 8e-6, 3e-3);
        for pose in Pose::all() {
            let mut topo = Topology::new();
            let spline = |points: [Point3; 3], middle: f64| {
                let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
                NurbsCurve::new(2, knots, points.to_vec(), vec![1.0, middle, 1.0]).unwrap()
            };
            let side = |points: [(f64, f64); 3]| {
                EdgeCurve::NurbsCurve(spline(points.map(|(x, y)| pose.at(x, y, 0.0)), 1.0))
            };
            let curves = vec![
                side([(-h, -h), (0.0, -h), (h, -h)]),
                side([(h, -h), (h + 2.0 * bow, 0.0), (h, h)]),
                EdgeCurve::Line,
                EdgeCurve::Line,
            ];
            let wire = pose.wire(&mut topo, &[(-h, -h), (h, -h), (h, h), (-h, h)], curves);
            let face = pose.face(&mut topo, wire, vec![]);
            let turn = [(0.0, 0.0), (0.0, radius), (radius, radius)];
            let path = spline(turn.map(|(x, z)| pose.at(x, 0.0, z)), FRAC_1_SQRT_2);
            // A parabola covers two thirds of the box about it.
            let bowed = 4.0 / 3.0 * bow * h;
            let moment = bowed * 0.4f64.mul_add(bow, h);
            let volume = PI / 2.0 * radius.mul_add(4.0f64.mul_add(h * h, bowed), -moment);
            let straight = pose.polyline(&[(0.0, 0.0), (0.0, radius)]);
            let prism = radius * 4.0f64.mul_add(h * h, bowed);
            for (path, volume) in [(path, volume), (straight, prism)] {
                for (name, operation) in OPERATIONS {
                    let solid = operation(&mut topo, face, &path);
                    let report = validate_solid(&topo, solid).unwrap();
                    assert!(report.is_valid(), "{name}: {:?}", report.issues);
                    let held = solid_volume(&topo, solid, 1e-6).unwrap();
                    assert!(
                        (held - volume).abs() < 1e-5 * volume,
                        "{name}: {held:e} against {volume:e}"
                    );
                }
            }
            let splines = topo
                .wire(wire)
                .unwrap()
                .edges()
                .iter()
                .filter(|oe| {
                    let curve = topo.edge(oe.edge()).unwrap().curve();
                    matches!(curve, EdgeCurve::NurbsCurve(_))
                })
                .count();
            assert_eq!(splines, 2);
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

    /// The knots of a path say how fast it runs, not where: on any domain its
    /// corners are mitred alike.
    #[test]
    fn a_mitre_does_not_hang_on_the_paths_knots() {
        let bend = [(0.0, 0.0, 0.0), (0.0, 0.0, 30.0), (25.0, 0.0, 30.0)];
        let stairs = [
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 26.0),
            (24.0, 0.0, 26.0),
            (24.0, 28.0, 26.0),
            (24.0, 28.0, 62.0),
            (-10.0, 28.0, 62.0),
            (-10.0, -18.0, 84.0),
        ];
        let run = |points: &[(f64, f64, f64)]| {
            let mut along = vec![0.0];
            for w in points.windows(2) {
                let ((a, b, c), (d, e, f)) = (w[0], w[1]);
                let step = Vec3::new(d - a, e - b, f - c).length();
                along.push(along[along.len() - 1] + step);
            }
            along
        };
        for (pose, posed) in Pose::all()
            .into_iter()
            .zip(["upright", "turned", "mirrored"])
        {
            for points in [&bend[..], &stairs[..]] {
                let along = run(points);
                let length = along[along.len() - 1];
                let moved: Vec<f64> = along.iter().map(|a| a * 1.3 - 3.7).collect();
                for knots in [along, moved] {
                    let mut topo = Topology::new();
                    let profile = pose.stadium(&mut topo);
                    let path = pose.lines(points, &knots);
                    let solid = mitred(&mut topo, profile.face, &path);
                    let label = format!("{posed}, {} points, from {}", points.len(), knots[0]);
                    check(&topo, solid, length * profile.area, &label);
                }
            }
        }
    }

    /// A fixed direction gives the two legs at a corner frames that differ by
    /// a roll about the path. Each leg takes half of it, and the profile,
    /// centred on the path, still holds its area times the path's length, as
    /// near as walls that twist are fitted.
    #[test]
    fn a_constant_normal_is_mitred_where_its_legs_differ_by_a_roll() {
        let points = [
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 40.0),
            (40.0, 0.0, 60.0),
            (90.0, 16.0, 70.0),
        ];
        let length = 40.0 + 2000.0f64.sqrt() + (50.0f64 * 50.0 + 16.0 * 16.0 + 10.0 * 10.0).sqrt();
        for pose in Pose::all() {
            for (x, y, z) in [(0.0, 1.0, 0.0), (0.3, 0.8, 0.5)] {
                let mut topo = Topology::new();
                let profile = pose.stadium(&mut topo);
                let path = pose.lines(&points, &[0.0, 40.0, 85.0, 140.0]);
                let options = SweepOptions {
                    contact_mode: SweepContactMode::ConstantNormal(pose.along(x, y, z)),
                    corner_mode: SweepCornerMode::Miter,
                    ..SweepOptions::default()
                };
                let solid = sweep_with_options(&mut topo, profile.face, &path, &options).unwrap();
                assert_eq!(solid_faces(&topo, solid).unwrap().len(), 14);
                let volume = length * profile.area;
                check_solid(&topo, solid, volume, 1e-6, "constant normal");
            }
        }
    }

    /// A profile that keeps its orientation has no thickness along a path in
    /// its own plane, and encloses nothing round a closed one.
    #[test]
    fn a_fixed_profile_is_refused_along_its_own_plane() {
        for pose in Pose::all() {
            let paths = [
                pose.ring(4),
                pose.ring(3),
                pose.polyline(&[(0.0, 0.0), (0.0, 20.0), (20.0, 20.0)]),
                pose.polyline(&[(0.0, 0.0), (0.0, 20.0), (20.0, 5.0)]),
            ];
            for path in paths {
                for corner_mode in [SweepCornerMode::Smooth, SweepCornerMode::Miter] {
                    let mut topo = Topology::new();
                    let profile = pose.stadium(&mut topo);
                    let options = SweepOptions {
                        contact_mode: SweepContactMode::Fixed,
                        corner_mode,
                        ..SweepOptions::default()
                    };
                    let refused =
                        sweep_with_options(&mut topo, profile.face, &path, &options).unwrap_err();
                    assert!(
                        refused.to_string().contains("keeps its orientation"),
                        "{refused}"
                    );
                }
            }
        }
    }

    /// Round a closed path with corners, straight sides sweep plane walls, and
    /// a finer count of segments does not run its sections through each other.
    #[test]
    fn a_closed_path_with_cut_corners_sweeps_plane_walls() {
        for pose in Pose::all() {
            let square = [
                (0.0, 0.0),
                (0.0, 40.0),
                (40.0, 40.0),
                (40.0, 0.0),
                (0.0, 0.0),
            ];
            let path = pose.polyline(&square);
            let mut volumes = Vec::new();
            for operation in [
                smooth as Operation,
                |t, f, p| sweep(t, f, p).unwrap(),
                |t, f, p| {
                    let options = SweepOptions {
                        segments: 100,
                        ..SweepOptions::default()
                    };
                    sweep_with_options(t, f, p, &options).unwrap()
                },
            ] {
                let mut topo = Topology::new();
                let profile = pose.spline_rectangle(&mut topo);
                let solid = operation(&mut topo, profile.face, &path);
                for face in solid_faces(&topo, solid).unwrap() {
                    assert!(topo.face(face).unwrap().surface().is_planar());
                }
                let volume = solid_volume(&topo, solid, 0.01).unwrap();
                check(&topo, solid, volume, "cut corners");
                volumes.push(volume);
            }
            assert!(volumes.iter().all(|v| (v - volumes[0]).abs() < 1e-9 * v));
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
