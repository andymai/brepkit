//! A part cut by a tool that lies against one of its plane faces and stands
//! a pin of radius 1 out of that face into the part, with a cone at the
//! pin's tip. The pin's rim is three B-spline edges lying in the shared
//! plane. The plane meets the pin's wall along that rim, and the search for
//! where the rim crossed the plane read noise as crossings all along it: the
//! section was cut into dozens of arcs, the pin's wall was split along them,
//! a strip of it was dropped, and the cut came back valid and 0.2% wrong.
//! The rim now ends the section's arcs at its two ends only. The arcs along
//! it are dropped, since the coplanar faces already put the rim on the part's
//! face. The cut takes off the whole pin.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_io::step::reader::read_step;
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::measure::{face_area, solid_volume};
use brepkit_topology::Topology;
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::FaceSurface;

const PART: &str = include_str!("data/pin_on_a_shared_face_part.step");
const TOOL: &str = include_str!("data/pin_on_a_shared_face_tool.step");

/// The tool's cylinder faces of radius 1 whose axis leans as the pin's does.
fn pin_walls(topo: &Topology, solid: brepkit_topology::solid::SolidId) -> Vec<f64> {
    solid_faces(topo, solid)
        .unwrap()
        .into_iter()
        .filter(|&f| {
            matches!(
                topo.face(f).unwrap().surface(),
                FaceSurface::Cylinder(c)
                    if (c.radius() - 1.0).abs() < 1e-9
                        && c.axis().y().abs() > 0.2
                        && c.origin().y() > 0.0
                        && c.origin().y() < 20.0
            )
        })
        .map(|f| face_area(topo, f, 0.01).unwrap())
        .collect()
}

#[test]
fn a_pin_standing_out_of_a_shared_face_is_cut_whole() {
    let mut topo = Topology::new();
    let part = read_step(PART, &mut topo).unwrap()[0];
    let tool = read_step(TOOL, &mut topo).unwrap()[0];
    let walls = pin_walls(&topo, tool);
    assert_eq!(walls.len(), 1, "the tool has one pin wall");
    let wall = walls[0];
    let before = solid_volume(&topo, part, 0.001).unwrap();
    let opts = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    let result = boolean_with_options(&mut topo, BooleanOp::Cut, part, tool, opts).unwrap();
    let after = solid_volume(&topo, result, 0.001).unwrap();
    // The pin's wall, of radius 1, holds half its area in volume; its tip is
    // a cone one high on the same radius.
    let pin = wall / 2.0 + std::f64::consts::FRAC_PI_3;
    let removed = before - after;
    assert!(
        (removed - pin).abs() < 1e-3,
        "took off {removed}, the pin holds {pin}"
    );
    // The bore keeps the pin's whole wall.
    let bore = pin_walls(&topo, result);
    assert_eq!(bore.len(), 1, "one bore wall: {bore:?}");
    assert!(
        (bore[0] - wall).abs() < 1e-6 * wall,
        "bore wall {} for the pin's {wall}",
        bore[0]
    );
}
