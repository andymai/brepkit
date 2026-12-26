//! A bracket cut out of a frame whose wall is a fitted B-spline. The cut's
//! section across the wall is a fitted curve, split in pieces where it meets
//! the bracket's edges, and the faces either side walk some pieces
//! backwards. Each piece is a window of the section, cut to its span, so its
//! edge must hold its vertices in the curve's order: built in the walk's
//! order, a piece's domain read as running from the vertex its curve ends
//! at, and the edge missed both its vertices by its length. The pieces' ends
//! also sit a fitting error (6e-5 on a piece 8 long) off the vertices they
//! were merged to, which those vertices' tolerances now cover. The cut is
//! valid, keeps the wall's own surface, and takes off the bracket's overlap
//! with the frame.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_io::step::reader::read_step;
use brepkit_math::mat::Mat4;
use brepkit_operations::boolean::{BooleanOp, boolean, boolean_with_evolution};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::FaceSurface;
use brepkit_topology::solid::SolidId;

type Cut = fn(&mut Topology, SolidId, SolidId) -> SolidId;

fn check(cut: Cut) {
    let turned = Mat4::rotation_z(0.7) * Mat4::rotation_x(0.4);
    let mirrored = Mat4::scale(-1.0, 1.0, 1.0);
    for pose in [Mat4::identity(), turned, mirrored] {
        let mut topo = Topology::new();
        let frame = include_str!("data/frame_with_a_spline_wall.step");
        let bracket = include_str!("data/bracket_cut_from_a_spline_wall.step");
        let [frame, bracket] = [frame, bracket].map(|file| {
            let solid = read_step(file, &mut topo).unwrap()[0];
            transform_solid(&mut topo, solid, &pose).unwrap();
            solid
        });
        let before = solid_volume(&topo, frame, 0.01).unwrap();
        let left = cut(&mut topo, frame, bracket);
        let report = validate_solid(&topo, left).unwrap();
        assert!(
            report.is_valid(),
            "{:?}",
            report
                .issues
                .iter()
                .map(|i| &i.description)
                .collect::<Vec<_>>()
        );
        let faces = solid_faces(&topo, left).unwrap();
        let is_spline = |&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Nurbs(_));
        let count = faces.len();
        assert!(faces.iter().any(is_spline), "{count} faces, no spline wall");
        // A reference kernel takes 293.7 off (1038030.2 to 1037736.5); the
        // meshed measure of the B-spline wall reads within a few tenths of that.
        let taken = before - solid_volume(&topo, left, 0.01).unwrap();
        assert!((taken - 293.7).abs() < 2.0, "took off {taken}");
    }
}

#[test]
fn a_cut_through_a_spline_wall_leaves_its_section_pieces_on_their_vertices() {
    check(|topo, frame, bracket| boolean(topo, BooleanOp::Cut, frame, bracket).unwrap());
}

#[test]
fn a_cut_through_a_spline_wall_that_tracks_its_faces_keeps_the_wall() {
    check(|topo, frame, bracket| {
        let cut = boolean_with_evolution(topo, BooleanOp::Cut, frame, bracket);
        cut.unwrap().0
    });
}
