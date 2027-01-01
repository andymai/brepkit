//! Rounds whose contact runs off the face it lies on.
//!
//! A round wider than its face reaches past the face's far edges. Where the
//! contact comes back on to the face, the trim takes the round to where the
//! walls beyond cut it. Where it never does, the trim has nothing to cut and
//! built a strip of the face's plane beside the part: such a round is refused
//! here, for the ways that cut it off at the faces beyond.

use brepkit_math::frame::Frame3;
use brepkit_math::madd::Madd;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::vec::{Point2, Point3};
use brepkit_topology::Topology;
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::planar::{wire_area_2d, wire_region_2d};
use brepkit_topology::wire::Wire;

use crate::BlendError;
use crate::rim_roll_over::flip;
use crate::stripe::Stripe;

/// How far off a face's outline a contact must lie to be off the face: one
/// that runs along the far edge is a round just as wide as the face.
const OFF: f64 = 1e-6;

/// The plane face one of `stripe`'s contacts lies all off, outside it and
/// every other of `faces` in its plane.
pub(super) fn contact_off_its_face(
    topo: &Topology,
    faces: &[FaceId],
    stripe: &Stripe,
) -> Result<Option<FaceId>, BlendError> {
    for (face, contact) in [
        (stripe.face1, &stripe.contact1),
        (stripe.face2, &stripe.contact2),
    ] {
        let FaceSurface::Plane { normal, .. } = *topo.face(face)?.surface() else {
            continue;
        };
        let points = along(contact);
        let Some(Ok(frame)) = points.first().map(|&p| Frame3::from_normal(p, normal)) else {
            continue;
        };
        let flat = |p: Point3| {
            let d = p - frame.origin;
            Point2::new(d.dot(frame.x), d.dot(frame.y))
        };
        let mut off = true;
        for &other in faces {
            let data = topo.face(other)?;
            let FaceSurface::Plane { normal: n, d } = *data.surface() else {
                continue;
            };
            let from = Point3::new(0.0, 0.0, 0.0);
            let in_plane = n.cross(frame.z).length() < 1e-9 * n.length()
                && (n.dot(frame.origin - from) - d).abs() < OFF * n.length();
            if !in_plane && other != face {
                continue;
            }
            let outer = data.outer_wire();
            let Some(region) = wire_region_2d(topo, outer, frame.origin, frame.x, frame.y, 1e-7)?
            else {
                off = false;
                break;
            };
            if points
                .iter()
                .any(|&p| region.side(flat(p), OFF) != Some(false))
            {
                off = false;
                break;
            }
        }
        if off {
            return Ok(Some(face));
        }
    }
    Ok(None)
}

/// Points all along a contact.
fn along(contact: &NurbsCurve) -> Vec<Point3> {
    const SAMPLES: u32 = 64;
    let (t0, t1) = contact.domain();
    (0..SAMPLES)
        .map(|k| contact.evaluate((t1 - t0).madd(f64::from(k) / f64::from(SAMPLES), t0)))
        .collect()
}

/// Whether a plane face without holes is wound against its surface's normal;
/// `None` for any other face, or one too thin to tell.
fn wound_against(topo: &Topology, face: FaceId) -> Result<Option<bool>, BlendError> {
    let data = topo.face(face)?;
    let FaceSurface::Plane { normal, .. } = *data.surface() else {
        return Ok(None);
    };
    let wire = topo.wire(data.outer_wire())?;
    let Some(first) = wire.edges().first() else {
        return Ok(None);
    };
    if !data.inner_wires().is_empty() {
        return Ok(None);
    }
    let from = topo.vertex(topo.edge(first.edge())?.start())?.point();
    let Ok(frame) = Frame3::from_normal(from, normal) else {
        return Ok(None);
    };
    let area = wire_area_2d(topo, data.outer_wire(), frame.x, frame.y)?;
    Ok(area.filter(|a| a.abs() > OFF).map(|a| a < 0.0))
}

/// Turns each plane face of `faces`, the ones of `original` left out, that is
/// wound against its normal: its outline and its side both, which keeps it
/// matched to the faces beside it. A round that runs off a face can leave a
/// piece of it past the round whose outline the trim reads backward, and the
/// piece then faces into the part to match its neighbours.
///
/// Nothing is turned where a face of the part itself is wound so.
pub(super) fn turn_right_side_out(
    topo: &mut Topology,
    faces: &[FaceId],
    original: &[FaceId],
) -> Result<(), BlendError> {
    let mut against = Vec::new();
    for &face in faces {
        if !original.contains(&face) && wound_against(topo, face)? == Some(true) {
            against.push(face);
        }
    }
    if against.is_empty() {
        return Ok(());
    }
    for &face in original {
        if wound_against(topo, face)? == Some(true) {
            return Ok(());
        }
    }
    for face in against {
        log::debug!("{face:?} is wound against its normal: turned right side out");
        let wire = topo.face(face)?.outer_wire();
        let edges = flip(topo.wire(wire)?.edges());
        let wire = topo.add_wire(Wire::new(edges, true)?);
        let data = topo.face_mut(face)?;
        data.set_outer_wire(wire);
        data.set_reversed(!data.is_reversed());
    }
    Ok(())
}
