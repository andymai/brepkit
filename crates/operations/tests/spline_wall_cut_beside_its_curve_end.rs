//! A prism on a B-spline arc whose corner vertices stand off the arc's end
//! along the straight back wall, as a file's vertices stand off their
//! edges' curves by the file's tolerance, cut by a box across the arc. The
//! cut splits each cap's arc in two, and the piece from the cut to the
//! corner read as the whole arc, through the other piece: the cut fell
//! back to the mesh boolean and lost 2% of its volume.

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use brepkit_math::mat::Mat4;
    use brepkit_math::nurbs::NurbsCurve;
    use brepkit_math::vec::{Point3, Vec3};
    use brepkit_operations::boolean::{BooleanOp, boolean, mesh_fallback_count};
    use brepkit_operations::extrude::extrude;
    use brepkit_operations::heal::cover_curve_end_gaps;
    use brepkit_operations::measure::solid_volume;
    use brepkit_operations::primitives::make_box;
    use brepkit_operations::transform::transform_solid;
    use brepkit_operations::validate::validate_solid;
    use brepkit_topology::Topology;
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::explorer::{solid_faces, solid_vertices};
    use brepkit_topology::face::{Face, FaceSurface};
    use brepkit_topology::solid::SolidId;
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    fn poses() -> Vec<(&'static str, Mat4)> {
        vec![
            ("upright", Mat4::identity()),
            ("turned", Mat4::rotation_z(0.7)),
            (
                "tilted",
                Mat4::rotation_x(0.4) * Mat4::rotation_y(1.1) * Mat4::rotation_z(0.3),
            ),
            ("mirrored", Mat4::scale(-1.0, 1.0, 1.0)),
        ]
    }

    /// The arc from `(10, 0)` up to `y = 2.5` and down to the origin, closed
    /// by the x axis, raised 4 along z. Its two vertices at `x = 10` move
    /// `gap` along the x axis, off the arc's end, and take the gap as
    /// tolerance as a file's vertices do on import.
    fn prism(topo: &mut Topology, gap: f64) -> SolidId {
        let b = topo.add_vertex(Vertex::new(Point3::new(10.0, 0.0, 0.0), 1e-7));
        let a = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 0.0), 1e-7));
        let arc = NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![
                Point3::new(10.0, 0.0, 0.0),
                Point3::new(5.0, 5.0, 0.0),
                Point3::new(0.0, 0.0, 0.0),
            ],
            vec![1.0; 3],
        )
        .unwrap();
        let edges = vec![
            OrientedEdge::new(
                topo.add_edge(Edge::new(b, a, EdgeCurve::NurbsCurve(arc))),
                true,
            ),
            OrientedEdge::new(topo.add_edge(Edge::new(a, b, EdgeCurve::Line)), true),
        ];
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        let plane = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        };
        let face = topo.add_face(Face::new(wire, Vec::new(), plane));
        let solid = extrude(topo, face, Vec3::new(0.0, 0.0, 1.0), 4.0).unwrap();
        for v in solid_vertices(topo, solid).unwrap() {
            let p = topo.vertex(v).unwrap().point();
            if (p.x() - 10.0).abs() < 1e-9 {
                topo.vertex_mut(v)
                    .unwrap()
                    .set_point(Point3::new(10.0 + gap, 0.0, p.z()));
            }
        }
        let faces = solid_faces(topo, solid).unwrap();
        assert_eq!(cover_curve_end_gaps(topo, &faces).unwrap(), 2);
        solid
    }

    /// The box over `4 <= x <= 6`, `y >= 2` takes the arc's top off between
    /// `x = 4` and `x = 6`: the area under `y = x - x^2 / 10` above `y = 2`
    /// there is 14 / 15, 56 / 15 over the prism's height. The prism holds
    /// two thirds of 10 by 2.5 by 4. The faces at the corners end on the arc
    /// `gap` off their vertices, so the volume is read to `gap` times the
    /// arc's span of 10.
    #[test]
    fn a_cut_across_the_arc_is_exact() {
        let want = 200.0 / 3.0 - 56.0 / 15.0;
        for gap in [5e-3, 5e-4] {
            for (name, pose) in poses() {
                let mut topo = Topology::new();
                let solid = prism(&mut topo, gap);
                assert!(validate_solid(&topo, solid).unwrap().is_valid());
                let tool = make_box(&mut topo, 2.0, 8.0, 6.0).unwrap();
                transform_solid(&mut topo, tool, &Mat4::translation(4.0, 2.0, -1.0)).unwrap();
                transform_solid(&mut topo, solid, &pose).unwrap();
                transform_solid(&mut topo, tool, &pose).unwrap();
                let before = mesh_fallback_count();
                let result = boolean(&mut topo, BooleanOp::Cut, solid, tool).unwrap();
                assert_eq!(mesh_fallback_count(), before, "{gap} {name}: mesh fallback");
                let report = validate_solid(&topo, result).unwrap();
                assert!(report.is_valid(), "{gap} {name}: {:?}", report.issues);
                let volume = solid_volume(&topo, result, 0.001).unwrap();
                assert!(
                    (volume - want).abs() < 10.0 * gap,
                    "{gap} {name}: volume {volume}, want {want}"
                );
            }
        }
    }
}
