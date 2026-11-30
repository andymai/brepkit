//! Chamfers of separate straight edges cut as triangular prisms.
//!
//! A straight convex edge between two planes, ending at each end on a plane
//! square to it, is chamfered exactly by cutting away the prism its bevel
//! sweeps: the triangle between the edge and its two contacts, run along the
//! edge from end to end. The cut ends on the end planes as the chamfer does,
//! however the faces beyond them run (a rim notched right where the chamfer
//! ends, its notch no deeper than the chamfer is wide, leaves the bevel's end
//! reaching past the notch's wall, which the trimmer cannot close).

use std::collections::HashSet;

use brepkit_math::madd::Madd;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{EdgeCurve, EdgeId};
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;

/// How far square the end planes must stand to the edge, as `1 - |n . t|`.
const SQUARE_TOL: f64 = 1e-9;

/// One edge's prism: the triangle at its start, and the run along it.
struct Prism {
    triangle: [Point3; 3],
    along: Vec3,
    length: f64,
    /// The area of the bevel's section, the triangle between the edge and
    /// its contacts.
    section: f64,
}

/// The outward normal of a plane face.
fn plane_normal(topo: &Topology, face: FaceId) -> Result<Option<Vec3>, crate::OperationsError> {
    let face = topo.face(face)?;
    let FaceSurface::Plane { normal, .. } = face.surface() else {
        return Ok(None);
    };
    Ok(Some(if face.is_reversed() {
        -*normal
    } else {
        *normal
    }))
}

/// The direction into `face` square to `edge`, from the way the face's wire
/// runs along it: the face lies to the left of its wires seen from the side
/// its surface's normal points to (whichever way the face is turned).
fn into_face(
    topo: &Topology,
    face_id: FaceId,
    edge: EdgeId,
) -> Result<Option<Vec3>, crate::OperationsError> {
    let face = topo.face(face_id)?;
    let FaceSurface::Plane { normal, .. } = face.surface() else {
        return Ok(None);
    };
    let normal = *normal;
    let edge_data = topo.edge(edge)?;
    let (a, b) = (
        topo.vertex(edge_data.start())?.point(),
        topo.vertex(edge_data.end())?.point(),
    );
    let mut ways = Vec::new();
    for wire in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        for oe in topo.wire(wire)?.edges() {
            if oe.edge() == edge {
                ways.push(if oe.is_forward() { b - a } else { a - b });
            }
        }
    }
    let [way] = ways[..] else {
        return Ok(None);
    };
    Ok(normal.cross(way).normalize().ok())
}

/// Whether the segment from `p` to `q` meets the open box from `lo` to `hi`.
fn segment_enters(p: (f64, f64), q: (f64, f64), lo: (f64, f64), hi: (f64, f64)) -> bool {
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    for (start, delta, low, high) in [(p.0, q.0 - p.0, lo.0, hi.0), (p.1, q.1 - p.1, lo.1, hi.1)] {
        if low >= high {
            return false;
        }
        if delta == 0.0 {
            if start <= low || start >= high {
                return false;
            }
            continue;
        }
        let (a, b) = ((low - start) / delta, (high - start) / delta);
        let (a, b) = if a < b { (a, b) } else { (b, a) };
        t0 = t0.max(a);
        t1 = t1.min(b);
        if t0 >= t1 {
            return false;
        }
    }
    t0 < t1
}

/// Whether the strip a bevel takes off `face`, `depth` in from `edge` along
/// `into` over the edge's `length` from `origin`, lies wholly on the face:
/// no other edge of its wires enters the strip. A curved edge is read by its
/// chords with their sag added, a spline by its control points' box.
#[allow(clippy::too_many_arguments)]
fn strip_clear(
    topo: &Topology,
    face_id: FaceId,
    edge: EdgeId,
    origin: Point3,
    along: Vec3,
    length: f64,
    into: Vec3,
    depth: f64,
) -> Result<bool, crate::OperationsError> {
    const CHORDS: u32 = 64;
    // Not scaled by the edge's length: on a long edge that would read a far
    // wall a little inside the bevel's width as clear of it.
    let eps = 1e-7 * depth.max(1.0);
    let flat = |p: Point3| {
        let d = p - origin;
        (d.dot(along), d.dot(into))
    };
    let (lo, hi) = ((eps, eps), (length - eps, depth - eps));
    let face = topo.face(face_id)?;
    for wire in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        for oe in topo.wire(wire)?.edges() {
            if oe.edge() == edge {
                continue;
            }
            let other = topo.edge(oe.edge())?;
            let (sp, ep) = (
                topo.vertex(other.start())?.point(),
                topo.vertex(other.end())?.point(),
            );
            let curve = other.curve();
            let sagged = |reach: f64| -> bool {
                let (t0, t1) = curve.domain_with_endpoints(sp, ep);
                let step = (t1 - t0) / f64::from(CHORDS);
                let sag = reach * (1.0 - (0.5 * step).cos());
                let at = |k: u32| {
                    flat(curve.evaluate_with_endpoints(step.madd(f64::from(k), t0), sp, ep))
                };
                (0..CHORDS).any(|k| {
                    segment_enters(
                        at(k),
                        at(k + 1),
                        (lo.0 - sag, lo.1 - sag),
                        (hi.0 + sag, hi.1 + sag),
                    )
                })
            };
            let enters = match curve {
                EdgeCurve::Line => segment_enters(flat(sp), flat(ep), lo, hi),
                EdgeCurve::Circle(c) => sagged(c.radius()),
                EdgeCurve::Ellipse(e) => sagged(e.semi_major()),
                EdgeCurve::NurbsCurve(n) => {
                    let points: Vec<(f64, f64)> =
                        n.control_points().iter().map(|&p| flat(p)).collect();
                    let low = points.iter().fold((f64::INFINITY, f64::INFINITY), |m, p| {
                        (m.0.min(p.0), m.1.min(p.1))
                    });
                    let high = points
                        .iter()
                        .fold((f64::NEG_INFINITY, f64::NEG_INFINITY), |m, p| {
                            (m.0.max(p.0), m.1.max(p.1))
                        });
                    low.0 < hi.0 && high.0 > lo.0 && low.1 < hi.1 && high.1 > lo.1
                }
            };
            if enters {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// The prism of a picked edge, `d1` into `reference` and `d2` into its
/// other face, or `None` when the edge is not a straight convex edge between
/// two planes ending on planes square to it.
#[allow(clippy::too_many_arguments)]
fn prism(
    topo: &Topology,
    faces: &[FaceId],
    adjacency: &brepkit_topology::adjacency::AdjacencyIndex,
    edge: EdgeId,
    reference: Option<FaceId>,
    d1: f64,
    d2: f64,
) -> Result<Option<Prism>, crate::OperationsError> {
    let edge_data = topo.edge(edge)?;
    if !matches!(edge_data.curve(), EdgeCurve::Line) {
        return Ok(None);
    }
    let (start, end) = (edge_data.start(), edge_data.end());
    let (a, b) = (topo.vertex(start)?.point(), topo.vertex(end)?.point());
    let length = (b - a).length();
    let Ok(along) = (b - a).normalize() else {
        return Ok(None);
    };
    let &[f1, f2] = adjacency.faces_for_edge(edge) else {
        return Ok(None);
    };
    let (f1, f2) = if reference == Some(f2) {
        (f2, f1)
    } else {
        (f1, f2)
    };
    let (Some(n1), Some(n2)) = (plane_normal(topo, f1)?, plane_normal(topo, f2)?) else {
        return Ok(None);
    };
    let (Some(w1), Some(w2)) = (into_face(topo, f1, edge)?, into_face(topo, f2, edge)?) else {
        return Ok(None);
    };
    // Convex: each face runs off the edge away from the other's outside.
    if w1.dot(n2) >= -1e-9 || w2.dot(n1) >= -1e-9 {
        return Ok(None);
    }
    if !strip_clear(topo, f1, edge, a, along, length, w1, d1)?
        || !strip_clear(topo, f2, edge, a, along, length, w2, d2)?
    {
        return Ok(None);
    }
    // Each end on a plane square to the edge that bounds the material
    // beyond it.
    for (vertex, out) in [(start, -along), (end, along)] {
        let mut square = false;
        for &face in faces {
            if face == f1 || face == f2 {
                continue;
            }
            let Some(n) = plane_normal(topo, face)? else {
                continue;
            };
            if 1.0 - n.dot(out) > SQUARE_TOL {
                continue;
            }
            if brepkit_topology::explorer::face_vertices(topo, face)?.contains(&vertex) {
                square = true;
                break;
            }
        }
        if !square {
            return Ok(None);
        }
    }
    let (c1, c2) = (w1 * d1, w2 * d2);
    // The apex a little outside the corner, so the cut leaves no film along
    // the edge; its sides cross the faces along the contacts.
    let Ok(out) = (n1 + n2).normalize() else {
        return Ok(None);
    };
    let apex = a + out * (1e-3 * d1.min(d2));
    Ok(Some(Prism {
        triangle: [apex, a + c1, a + c2],
        along,
        length,
        section: 0.5 * c1.cross(c2).length(),
    }))
}

/// Chamfers `edges`, each `d1` into its reference face (or into either face
/// with `None`) and `d2` into the other, by cutting away each edge's bevel
/// prism. `None` unless every edge is a straight convex edge between two
/// planes, ending at both ends on planes square to it, and no two share a
/// vertex; or when a cut fails, takes off other than its own prism's volume,
/// or leaves an invalid solid.
///
/// # Errors
///
/// Returns an error on a failed topology lookup.
pub fn chamfer_by_prisms(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[(EdgeId, Option<FaceId>)],
    d1: f64,
    d2: f64,
) -> Result<Option<SolidId>, crate::OperationsError> {
    if edges.is_empty() || d1 <= 0.0 || d2 <= 0.0 {
        return Ok(None);
    }
    let faces = brepkit_topology::explorer::solid_faces(topo, solid)?;
    let adjacency = brepkit_topology::adjacency::AdjacencyIndex::build_from_faces(topo, &faces)?;
    let mut ends = HashSet::new();
    let mut prisms = Vec::with_capacity(edges.len());
    let mut seen = HashSet::new();
    for &(edge, reference) in edges {
        if !seen.insert(edge) {
            continue;
        }
        let data = topo.edge(edge)?;
        if !ends.insert(data.start()) || !ends.insert(data.end()) {
            return Ok(None);
        }
        let Some(p) = prism(topo, &faces, &adjacency, edge, reference, d1, d2)? else {
            return Ok(None);
        };
        prisms.push(p);
    }
    let opts = crate::boolean::BooleanOptions {
        mesh_fallback: false,
        ..crate::boolean::BooleanOptions::default()
    };
    // Each cut is read on its own: a long edge's bevel would hide a short
    // one's shortfall in their sum.
    let mut volume = measured_volume(topo, solid)?;
    let mut result = solid;
    for p in &prisms {
        let base = brepkit_topology::builder::make_planar_face(topo, &p.triangle, 1e-7)?;
        let tool = crate::extrude::extrude(topo, base, p.along, p.length)?;
        match crate::boolean::boolean_with_options(
            topo,
            crate::boolean::BooleanOp::Cut,
            result,
            tool,
            opts,
        ) {
            Ok(cut) => result = cut,
            Err(e) => {
                log::debug!("chamfer by prisms: a cut failed: {e}");
                return Ok(None);
            }
        }
        let after = measured_volume(topo, result)?;
        let removed = p.section * p.length;
        if !takes_off(volume, after, removed) {
            log::debug!(
                "chamfer by prisms: a cut took off {} (to within {}), its prism holds {removed}",
                volume.volume - after.volume,
                volume.spread + after.spread
            );
            return Ok(None);
        }
        volume = after;
    }
    if !crate::validate::validate_solid(topo, result)?.is_valid() {
        log::debug!("chamfer by prisms: the result is not valid");
        return Ok(None);
    }
    Ok(Some(result))
}

/// A solid's volume, and how far from it the true volume may lie.
#[derive(Clone, Copy, Debug)]
struct Measured {
    volume: f64,
    spread: f64,
}

/// The volume of `solid` at a deflection of its own size and at a quarter
/// of it: the spread is their difference, and the rounding of the sum.
fn measured_volume(topo: &Topology, solid: SolidId) -> Result<Measured, crate::OperationsError> {
    let bbox = crate::measure::solid_bounding_box(topo, solid)?;
    let deflection = ((bbox.max - bbox.min).length() * 5e-5).max(1e-9);
    let coarse = crate::measure::solid_volume(topo, solid, deflection)?;
    let fine = crate::measure::solid_volume(topo, solid, 0.25 * deflection)?;
    Ok(Measured {
        volume: fine,
        spread: (fine - coarse).abs() + 1e-12 * fine.abs(),
    })
}

/// Whether a cut from `before` to `after` takes off `removed`, a prism's
/// volume, to a ten-thousandth of it: the measured shortfall and the two
/// volumes' spreads together stay within that.
fn takes_off(before: Measured, after: Measured, removed: f64) -> bool {
    let off = ((before.volume - after.volume) - removed).abs();
    off + before.spread + after.spread <= 1e-4 * removed
}

#[cfg(test)]
mod tests {
    use super::{Measured, takes_off};

    fn exact(volume: f64) -> Measured {
        Measured {
            volume,
            spread: 1e-12 * volume,
        }
    }

    #[test]
    fn a_cut_that_takes_off_nothing_is_not_the_prisms() {
        // Distances 0.01 along 40 on a part of 94000: the prisms hold 0.002.
        let removed = 0.5 * 0.01 * 0.01 * 40.0;
        assert!(!takes_off(exact(94_000.0), exact(94_000.0), removed));
        assert!(takes_off(
            exact(94_000.0),
            exact(94_000.0 - removed),
            removed
        ));
    }

    /// Prisms holding 100, to a ten-thousandth: 0.01. A cut measured to take
    /// off 99.991 with the volumes known to 0.009 may take off 99.982.
    #[test]
    fn a_cut_measured_near_the_prisms_within_its_spread_alone_declines() {
        let before = Measured {
            volume: 1000.0,
            spread: 0.0045,
        };
        let after = Measured {
            volume: 1000.0 - 99.991,
            spread: 0.0045,
        };
        assert!(!takes_off(before, after, 100.0));
    }

    #[test]
    fn volumes_that_cannot_resolve_the_prisms_decline() {
        let removed = 0.002;
        let rough = Measured {
            volume: 94_000.0,
            spread: 0.01,
        };
        let cut = Measured {
            volume: 94_000.0 - removed,
            spread: 0.01,
        };
        assert!(!takes_off(rough, cut, removed));
    }
}
