//! Faces on a cone a hair from flat, as a file writes a flat annulus. Their
//! edges lie within a file's tolerance of the cone, and their radius from its
//! axis changes along them, so the cone's `v` changes along edges that run in
//! one plane. Every expected area is the plane figure's own.

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use brepkit_check::face_loops::FaceLoops;
    use brepkit_check::properties::face_integrator::integrate_face;
    use brepkit_check::properties::{PropertiesOptions, solid_volume};
    use brepkit_math::curves::{Circle3D, Ellipse3D};
    use brepkit_math::mat::Mat4;
    use brepkit_math::surfaces::{ConicalSurface, CylindricalSurface};
    use brepkit_math::vec::{Point3, Vec3};
    use brepkit_topology::Topology;
    use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
    use brepkit_topology::face::{Face, FaceId, FaceSurface};
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::{Solid, SolidId};
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire, WireId};
    use std::f64::consts::PI;

    const X: Vec3 = Vec3::new(1.0, 0.0, 0.0);
    const Y: Vec3 = Vec3::new(0.0, 1.0, 0.0);
    const Z: Vec3 = Vec3::new(0.0, 0.0, 1.0);
    /// The plane the flat faces lie in.
    const H: f64 = 5.0;

    /// A cone 1e-8 from flat about the z axis, its apex `under` below the
    /// faces' plane (above it when negative). Its natural normal faces down,
    /// so the faces on it are reversed, their outlines running clockwise
    /// seen from above and their holes counter-clockwise.
    fn flat_cone(under: f64) -> FaceSurface {
        let apex = Point3::new(0.0, 0.0, H - under);
        FaceSurface::Cone(ConicalSurface::new(apex, Z, 1e-8).unwrap())
    }

    fn wire(topo: &mut Topology, edges: &[(EdgeId, bool)]) -> WireId {
        let edges = edges
            .iter()
            .map(|&(e, forward)| OrientedEdge::new(e, forward))
            .collect();
        topo.add_wire(Wire::new(edges, true).unwrap())
    }

    /// A closed circle in the plane at height `z`, its vertex `at` round it.
    fn circle(topo: &mut Topology, centre: (f64, f64, f64), r: f64, at: f64) -> EdgeId {
        let centre = Point3::new(centre.0, centre.1, centre.2);
        let c = Circle3D::with_axes(centre, Z, r, X, Y).unwrap();
        let v = topo.add_vertex(Vertex::new(c.evaluate(at), 1e-7));
        topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(c)))
    }

    /// An outline through `corners`, run clockwise seen from above.
    fn outline(topo: &mut Topology, corners: &[(f64, f64)]) -> WireId {
        let vertices: Vec<_> = corners
            .iter()
            .map(|&(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, H), 1e-7)))
            .collect();
        let n = vertices.len();
        let mut edges: Vec<(EdgeId, bool)> = (0..n)
            .map(|i| {
                let line = Edge::new(vertices[i], vertices[(i + 1) % n], EdgeCurve::Line);
                (topo.add_edge(line), false)
            })
            .collect();
        edges.reverse();
        wire(topo, &edges)
    }

    /// The face's area and its flux about the origin, `H` times a third of
    /// that area for a face in the plane facing up.
    fn assert_flat(topo: &Topology, face: FaceId, area: f64, label: &str) {
        let found = integrate_face(topo, face, 5).unwrap();
        assert!(
            (found.area - area).abs() < 1e-6 * area,
            "{label}: area {} against {area}",
            found.area
        );
        let flux = H * area / 3.0;
        assert!(
            (found.volume - flux).abs() < 1e-6 * flux,
            "{label}: volume term {} against {flux}",
            found.volume
        );
    }

    /// Apexes below the plane and above it, so on either nappe of the cone.
    const UNDER: [f64; 3] = [1e-7, -1e-7, -3e-7];

    #[test]
    fn a_flat_cone_face_with_an_outline_off_its_axis_integrates_its_area() {
        for under in UNDER {
            // A circle about (3, 0), 7 to 13 from the axis, round a hole about
            // the axis: wherever its vertex stands.
            for at in [0.0, PI] {
                let mut t = Topology::new();
                let outer = circle(&mut t, (3.0, 0.0, H), 10.0, at);
                let inner = circle(&mut t, (0.0, 0.0, H), 2.0, 0.0);
                let (ow, iw) = (
                    wire(&mut t, &[(outer, false)]),
                    wire(&mut t, &[(inner, true)]),
                );
                let face = t.add_face(Face::new_reversed(ow, vec![iw], flat_cone(under)));
                assert_flat(
                    &t,
                    face,
                    96.0 * PI,
                    &format!("circle, {under:e}, vertex {at}"),
                );
            }
            // A rectangle about the axis round the same hole.
            let mut t = Topology::new();
            let ow = outline(
                &mut t,
                &[(-8.0, -6.0), (8.0, -6.0), (8.0, 6.0), (-8.0, 6.0)],
            );
            let inner = circle(&mut t, (0.0, 0.0, H), 2.0, 0.0);
            let iw = wire(&mut t, &[(inner, true)]);
            let face = t.add_face(Face::new_reversed(ow, vec![iw], flat_cone(under)));
            assert_flat(&t, face, 192.0 - 4.0 * PI, &format!("rectangle, {under:e}"));
            // A rectangle clear of the axis.
            let mut t = Topology::new();
            let ow = outline(&mut t, &[(3.0, 1.0), (9.0, 1.0), (9.0, 5.0), (3.0, 5.0)]);
            let face = t.add_face(Face::new_reversed(ow, vec![], flat_cone(under)));
            assert_flat(&t, face, 24.0, &format!("patch, {under:e}"));
        }
    }

    /// An outline exactly on a cone 0.03 from flat, its radius changing along
    /// it: the cone's section by the plane `z = c + kx`, an ellipse. A cone's
    /// area is its shadow's over `cos a`.
    #[test]
    fn an_exact_section_of_a_flat_cone_integrates_its_area() {
        let alpha: f64 = 0.03;
        let (c, k) = (10.0 * alpha.tan(), 0.3 * alpha.tan());
        let (p, e) = (c / alpha.tan(), k / alpha.tan());
        let (a, b) = (p / (1.0 - e * e), p / (1.0 - e * e).sqrt());
        let n = (1.0 + k * k).sqrt();
        let ellipse = Ellipse3D::with_axes(
            Point3::new(a * e, 0.0, c + k * a * e),
            Vec3::new(-k / n, 0.0, 1.0 / n),
            a * n,
            b,
            Vec3::new(1.0 / n, 0.0, k / n),
            Y,
        )
        .unwrap();
        let mut t = Topology::new();
        let v = t.add_vertex(Vertex::new(ellipse.evaluate(0.0), 1e-7));
        let outer = t.add_edge(Edge::new(v, v, EdgeCurve::Ellipse(ellipse)));
        let inner = circle(&mut t, (0.0, 0.0, 2.0 * alpha.tan()), 2.0, 0.0);
        let (ow, iw) = (
            wire(&mut t, &[(outer, false)]),
            wire(&mut t, &[(inner, true)]),
        );
        let cone = ConicalSurface::new(Point3::new(0.0, 0.0, 0.0), Z, alpha).unwrap();
        let face = t.add_face(Face::new_reversed(ow, vec![iw], FaceSurface::Cone(cone)));
        let area = (PI * a * b - 4.0 * PI) / alpha.cos();
        let found = integrate_face(&t, face, 5).unwrap().area;
        assert!((found - area).abs() < 1e-9 * area, "{found} against {area}");
    }

    /// On the far nappe `v` is negative, and so is the radius's part of it. A
    /// face there is run the way that nappe's own parameters turn, the other
    /// way round: one 1e-3 past the apex plane of a nearly flat cone, and one
    /// exactly on a 0.03 cone past its apex.
    #[test]
    fn a_face_on_a_flat_cone_s_far_nappe_integrates_its_area() {
        let mut t = Topology::new();
        let outer = circle(&mut t, (3.0, 0.0, H), 10.0, 0.0);
        let inner = circle(&mut t, (0.0, 0.0, H), 2.0, 0.0);
        let (ow, iw) = (
            wire(&mut t, &[(outer, true)]),
            wire(&mut t, &[(inner, false)]),
        );
        let face = t.add_face(Face::new_reversed(ow, vec![iw], flat_cone(-1e-3)));
        let found = integrate_face(&t, face, 5).unwrap().area;
        let area = 96.0 * PI;
        assert!((found - area).abs() < 1e-6 * area, "{found} against {area}");

        let alpha: f64 = 0.03;
        let (c, k) = (10.0 * alpha.tan(), 0.3 * alpha.tan());
        let (p, e) = (c / alpha.tan(), k / alpha.tan());
        let (a, b) = (p / (1.0 - e * e), p / (1.0 - e * e).sqrt());
        let n = (1.0 + k * k).sqrt();
        let ellipse = Ellipse3D::with_axes(
            Point3::new(a * e, 0.0, -(c + k * a * e)),
            Vec3::new(k / n, 0.0, 1.0 / n),
            a * n,
            b,
            Vec3::new(1.0 / n, 0.0, -k / n),
            Y,
        )
        .unwrap();
        let mut t = Topology::new();
        let v = t.add_vertex(Vertex::new(ellipse.evaluate(0.0), 1e-7));
        let outer = t.add_edge(Edge::new(v, v, EdgeCurve::Ellipse(ellipse)));
        let inner = circle(&mut t, (0.0, 0.0, -2.0 * alpha.tan()), 2.0, 0.0);
        let (ow, iw) = (
            wire(&mut t, &[(outer, true)]),
            wire(&mut t, &[(inner, false)]),
        );
        let cone = ConicalSurface::new(Point3::new(0.0, 0.0, 0.0), Z, alpha).unwrap();
        let face = t.add_face(Face::new_reversed(ow, vec![iw], FaceSurface::Cone(cone)));
        let area = (PI * a * b - 4.0 * PI) / alpha.cos();
        let found = integrate_face(&t, face, 5).unwrap().area;
        assert!((found - area).abs() < 1e-9 * area, "{found} against {area}");
    }

    /// An annulus exactly on the far nappe of a cone 1e-8 from flat, apex at
    /// the origin, radii 10 and 2, its wires run the way that nappe's own
    /// parameters turn. Its points lie within 2e-7 of either nappe, so none
    /// says which one it is on; read on the near one it comes out of no area,
    /// and is read on the far one. Upright, turned and mirrored.
    #[test]
    fn an_annulus_on_a_flat_cone_s_far_nappe_near_its_apex_has_its_area() {
        let alpha: f64 = 1e-8;
        let turned = Mat4::translation(3.0, -2.0, 5.0)
            * Mat4::rotation_x(0.4)
            * Mat4::rotation_y(1.1)
            * Mat4::rotation_z(0.3);
        let mirrored = Mat4::scale(1.0, -1.0, 1.0) * turned;
        let origin = Point3::new(0.0, 0.0, 0.0);
        for (pose, label) in [
            (Mat4::identity(), "upright"),
            (turned, "turned"),
            (mirrored, "mirrored"),
        ] {
            let at = |p: Point3| pose.mul_point(p);
            let dir = |v: Vec3| pose.mul_point(origin + v) - pose.mul_point(origin);
            let mut t = Topology::new();
            let mut rim = |r: f64, forward: bool| {
                let (x, y) = (dir(X), dir(Y));
                let centre = at(Point3::new(0.0, 0.0, -r * alpha.tan()));
                let c = Circle3D::with_axes(centre, x.cross(y), r, x, y).unwrap();
                let v = t.add_vertex(Vertex::new(c.evaluate(0.0), 1e-7));
                let e = t.add_edge(Edge::new(v, v, EdgeCurve::Circle(c)));
                wire(&mut t, &[(e, forward)])
            };
            let (outer, inner) = (rim(10.0, true), rim(2.0, false));
            let cone = ConicalSurface::new(at(origin), dir(Z), alpha).unwrap();
            let face = t.add_face(Face::new_reversed(
                outer,
                vec![inner],
                FaceSurface::Cone(cone),
            ));
            let found = integrate_face(&t, face, 5).unwrap();
            let area = 96.0 * PI / alpha.cos();
            assert!(
                (found.area - area).abs() < 1e-6 * area,
                "{label}: area {} against {area}",
                found.area
            );
            assert!(
                found.volume.is_finite()
                    && found.centroid_x.is_finite()
                    && found.centroid_y.is_finite()
                    && found.centroid_z.is_finite(),
                "{label}: {found:?}"
            );
        }
    }

    /// A cylinder of radius 10 about x = 3 from z = 0 to the plane, bored
    /// along the z axis to radius 2, its lid on the flat cone. Returns the
    /// solid and the lid.
    fn bored(t: &mut Topology, under: f64) -> (SolidId, FaceId) {
        lidded(t, under, true)
    }

    /// [`bored`], or with `bore` false the cylinder whole, its lid a disc on
    /// the flat cone that holds the cone's apex.
    fn lidded(t: &mut Topology, under: f64, bore: bool) -> (SolidId, FaceId) {
        let mut rims = Vec::new();
        let mut faces = Vec::new();
        let walls: &[(f64, f64, bool)] = if bore {
            &[(3.0, 10.0, false), (0.0, 2.0, true)]
        } else {
            &[(3.0, 10.0, false)]
        };
        for &(x, r, hole) in walls {
            let low = circle(t, (x, 0.0, 0.0), r, 0.0);
            let high = circle(t, (x, 0.0, H), r, 0.0);
            let (a, b) = (t.edge(low).unwrap().start(), t.edge(high).unwrap().start());
            let seam = t.add_edge(Edge::new(a, b, EdgeCurve::Line));
            let round = wire(
                t,
                &[(low, true), (seam, true), (high, false), (seam, false)],
            );
            let wall = CylindricalSurface::with_ref_dir(Point3::new(x, 0.0, 0.0), Z, r, X).unwrap();
            let wall = FaceSurface::Cylinder(wall);
            faces.push(t.add_face(if hole {
                Face::new_reversed(round, vec![], wall)
            } else {
                Face::new(round, vec![], wall)
            }));
            rims.push((low, high));
        }
        let outer = wire(t, &[(rims[0].0, false)]);
        let inner: Vec<WireId> = rims[1..].iter().map(|r| wire(t, &[(r.0, true)])).collect();
        let floor = FaceSurface::Plane { normal: -Z, d: 0.0 };
        faces.push(t.add_face(Face::new(outer, inner, floor)));
        let outer = wire(t, &[(rims[0].1, false)]);
        let inner: Vec<WireId> = rims[1..].iter().map(|r| wire(t, &[(r.1, true)])).collect();
        let lid = t.add_face(Face::new_reversed(outer, inner, flat_cone(under)));
        faces.push(lid);
        let shell = t.add_shell(Shell::new(faces).unwrap());
        (t.add_solid(Solid::new(shell, vec![])), lid)
    }

    #[test]
    fn a_solid_with_a_flat_cone_lid_off_its_axis_has_its_volume() {
        for under in UNDER {
            let mut t = Topology::new();
            let (solid, _) = bored(&mut t, under);
            let volume = solid_volume(&t, solid, &PropertiesOptions::default()).unwrap();
            let want = H * 96.0 * PI;
            assert!(
                (volume - want).abs() < 1e-6 * want,
                "{under:e}: {volume} against {want}"
            );
        }
    }

    /// A general pose.
    fn turned() -> Mat4 {
        Mat4::translation(3.0, -2.0, 5.0)
            * Mat4::rotation_x(0.4)
            * Mat4::rotation_y(1.1)
            * Mat4::rotation_z(0.3)
    }

    /// `solid` carried to a general pose: its points, curves and surfaces.
    fn posed(t: &mut Topology, solid: SolidId) {
        placed(t, solid, &turned());
    }

    /// `solid` carried by `m`, which may mirror it: its points, curves and
    /// surfaces. A mirror leaves its faces turned inside out, which no ray's
    /// count of crossings reads.
    fn placed(t: &mut Topology, solid: SolidId, m: &Mat4) {
        let m = *m;
        let origin = Point3::new(0.0, 0.0, 0.0);
        let at = |p: Point3| m.mul_point(p);
        let turn = |v: Vec3| m.mul_point(origin + v) - m.mul_point(origin);
        for v in brepkit_topology::explorer::solid_vertices(t, solid).unwrap() {
            let p = at(t.vertex(v).unwrap().point());
            t.vertex_mut(v).unwrap().set_point(p);
        }
        for e in brepkit_topology::explorer::solid_edges(t, solid).unwrap() {
            if let EdgeCurve::Circle(c) = t.edge(e).unwrap().curve().clone() {
                // A mirror turns the frame left-handed: the normal is taken
                // from the carried axes, so the circle runs as before.
                let (u, v) = (turn(c.u_axis()), turn(c.v_axis()));
                let moved =
                    Circle3D::with_axes(at(c.center()), u.cross(v), c.radius(), u, v).unwrap();
                t.edge_mut(e).unwrap().set_curve(EdgeCurve::Circle(moved));
            }
        }
        for f in brepkit_topology::explorer::solid_faces(t, solid).unwrap() {
            let surface = match t.face(f).unwrap().surface().clone() {
                FaceSurface::Plane { normal, d } => {
                    let n = turn(normal);
                    FaceSurface::Plane {
                        normal: n,
                        d: n.dot(at(origin + normal * d) - origin),
                    }
                }
                FaceSurface::Cylinder(c) => FaceSurface::Cylinder(
                    CylindricalSurface::with_ref_dir(
                        at(c.origin()),
                        turn(c.axis()),
                        c.radius(),
                        turn(c.x_axis()),
                    )
                    .unwrap(),
                ),
                FaceSurface::Cone(c) => FaceSurface::Cone(
                    ConicalSurface::with_ref_dir(
                        at(c.apex()),
                        turn(c.axis()),
                        c.half_angle(),
                        turn(c.x_axis()),
                    )
                    .unwrap(),
                ),
                other => other,
            };
            t.face_mut(f).unwrap().set_surface(surface);
        }
    }

    /// With the apex in the lid's own plane, a pose leaves the rims' heights
    /// over it as rounding of either sign, which says nothing of the nappe.
    /// The lid still reads whole, and its hole still runs against its outline.
    #[test]
    fn a_flat_cone_lid_with_its_apex_in_its_plane_reads_alike_in_any_pose() {
        for turned in [false, true] {
            let mut t = Topology::new();
            let (solid, lid) = bored(&mut t, 0.0);
            if turned {
                posed(&mut t, solid);
            }
            let area = integrate_face(&t, lid, 5).unwrap().area;
            let want = 96.0 * PI;
            assert!(
                (area - want).abs() < 1e-6 * want,
                "turned {turned}: area {area} against {want}"
            );
            let loops = FaceLoops::of(&t, lid, 1e-7).unwrap().unwrap();
            assert_eq!(loops.misplaced_hole(), None, "turned {turned}");
            assert_eq!(
                loops.holes_running_with_outline(),
                vec![Some(false)],
                "turned {turned}"
            );
        }
    }

    /// A cylinder lidded by a disc on a cone 1e-8 from flat, the disc round
    /// the cone's apex with no vertex there: every point of a grid reads on
    /// its side of the solid. A ray meets both of the cone's nappes beside
    /// the lid, the lid on one of them. The apex lies under the lid, upright,
    /// turned and mirrored, or in its plane, upright and turned (mirrored, a
    /// ray from (3, 0, 0.5) that crosses the lid meets neither nappe: its
    /// quadratic's terms of 10 leave its roots' gap of 1e-14 to rounding).
    #[test]
    fn a_point_by_a_flat_cone_lid_round_the_apex_reads_its_side() {
        use brepkit_check::classify::{ClassifyOptions, PointClassification, classify_point};
        let columns = [
            (3.0, 0.0),
            (8.0, 0.0),
            (-4.0, 3.0),
            (3.0, -8.0),
            (0.5, 0.5),
            (14.0, 0.0),
            (-7.8, 0.6),
            (3.0, 11.0),
            (-8.0, -5.0),
            (15.0, 9.0),
        ];
        let mirrored = Mat4::scale(1.0, -1.0, 1.0) * turned();
        for under in [5e-8, 1e-7, 0.0] {
            for (pose, label) in [
                (Mat4::identity(), "upright"),
                (turned(), "turned"),
                (mirrored, "mirrored"),
            ] {
                if under == 0.0 && label == "mirrored" {
                    continue;
                }
                let mut t = Topology::new();
                let (solid, _) = lidded(&mut t, under, false);
                placed(&mut t, solid, &pose);
                for (x, y) in columns {
                    for z in [0.5, 1.5, 2.5, 3.5, 4.3, 4.8] {
                        let p = pose.mul_point(Point3::new(x, y, z));
                        let found = classify_point(&t, solid, p, &ClassifyOptions::default());
                        let want = if (x - 3.0_f64).hypot(y) < 10.0 {
                            PointClassification::Inside
                        } else {
                            PointClassification::Outside
                        };
                        assert_eq!(found.unwrap(), want, "{under:e} {label}: ({x}, {y}, {z})");
                    }
                }
            }
        }
    }

    /// A cut-off cone with no seam, one rim its outline and the other a hole,
    /// with a window beside them: the tip past the second rim is no part of
    /// the face.
    #[test]
    fn a_seamless_cut_off_cone_with_a_window_does_not_reach_its_tip() {
        use brepkit_check::classify::face_contains;
        for under in [0.0, 1e-7, -1e-7] {
            let mut t = Topology::new();
            let outer = circle(&mut t, (0.0, 0.0, H), 10.0, 0.0);
            let inner = circle(&mut t, (0.0, 0.0, H), 4.0, 0.0);
            let (ow, iw) = (
                wire(&mut t, &[(outer, false)]),
                wire(&mut t, &[(inner, true)]),
            );
            let window = outline(&mut t, &[(6.0, -1.0), (8.0, -1.0), (8.0, 1.0), (6.0, 1.0)]);
            let face = t.add_face(Face::new_reversed(ow, vec![iw, window], flat_cone(under)));
            for (x, y) in [(2.0, 0.5), (-1.0, -2.0), (0.3, 0.2)] {
                let found = face_contains(&t, face, Point3::new(x, y, H)).unwrap();
                assert!(!found, "{under:e}: ({x}, {y}) is past the second rim");
            }
        }
    }
}
