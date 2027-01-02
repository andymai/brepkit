//! A line section on a holed plane face that runs out through the face's
//! outline and back in, ended at the outline.
//!
//! The section of two plane faces runs the whole length they can share. Where
//! one of them opens under it (a strip's edge across the mouth of a slot) the
//! section crosses ground the face has not. A face without holes has its
//! outline split where the section crosses it. One with holes keeps its
//! outline whole for the weave, so neither was split there, and the face came
//! out as one piece filling the slot's mouth and another running over it
//! backwards.

use brepkit_math::curves2d::{Curve2D, Line2D};
use brepkit_math::vec::Point3;
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeCurve;
use brepkit_topology::face::FaceId;

use super::super::plane_frame::PlaneFrame;
use super::super::split_types::{OrientedPCurveEdge, SectionEdge};
use super::containment::is_inside_any_hole;
use crate::pave_filler::phase_ff::line_face_intervals;

/// `sections` with each line cut at the stretches it runs outside `face_id`'s
/// outline between two it runs inside. The stretches over a hole stay, for the
/// hole weave. `None` when there is nothing to cut.
pub(super) fn cut_at_outline_gaps(
    topo: &Topology,
    face_id: FaceId,
    sections: &[SectionEdge],
    holes: &[Vec<OrientedPCurveEdge>],
    frame: &PlaneFrame,
    linear: f64,
) -> Option<Vec<SectionEdge>> {
    let mut cut = false;
    let mut out = Vec::with_capacity(sections.len());
    for section in sections {
        let gaps = outline_gaps(topo, face_id, section, holes, frame, linear);
        if gaps.is_empty() {
            out.push(section.clone());
            continue;
        }
        cut = true;
        let mut from = section.start;
        for (a, b) in gaps {
            out.extend(piece(section, from, a, frame));
            from = b;
        }
        out.extend(piece(section, from, section.end, frame));
    }
    cut.then_some(out)
}

/// The stretches of a line section outside the face's outline, between runs
/// inside it.
fn outline_gaps(
    topo: &Topology,
    face_id: FaceId,
    section: &SectionEdge,
    holes: &[Vec<OrientedPCurveEdge>],
    frame: &PlaneFrame,
    linear: f64,
) -> Vec<(Point3, Point3)> {
    if !matches!(section.curve_3d, EdgeCurve::Line) {
        return Vec::new();
    }
    let (p0, p1) = (section.start, section.end);
    let Some(runs) = line_face_intervals(topo, face_id, p0, p1, linear) else {
        return Vec::new();
    };
    let at = |t: f64| p0 + (p1 - p0) * t;
    runs.windows(2)
        .map(|w| (w[0].1, w[1].0))
        .filter(|&(a, b)| !is_inside_any_hole(&frame.project(at(0.5 * (a + b))), holes))
        .map(|(a, b)| (at(a), at(b)))
        .collect()
}

/// The piece of a line section from `start` to `end`. It is no longer the
/// whole of its pave block, so it does not stand for it.
fn piece(
    section: &SectionEdge,
    start: Point3,
    end: Point3,
    frame: &PlaneFrame,
) -> Option<SectionEdge> {
    let (a, b) = (frame.project(start), frame.project(end));
    let pcurve = Curve2D::Line(Line2D::new(a, b - a).ok()?);
    Some(SectionEdge {
        pcurve_a: pcurve.clone(),
        pcurve_b: pcurve,
        start,
        end,
        start_uv_a: Some(a),
        end_uv_a: Some(b),
        start_uv_b: Some(a),
        end_uv_b: Some(b),
        pave_block_id: None,
        ..section.clone()
    })
}
