//! STEP (ISO 10303) data exchange.

mod assembly;
pub mod reader;
mod revolution;
pub mod writer;

pub use reader::read_step;
pub use writer::write_step;

use brepkit_math::tolerance::Tolerance;
use brepkit_math::vec::Point3;
use brepkit_topology::Topology;
use brepkit_topology::explorer::{solid_faces, solid_vertices};
use brepkit_topology::solid::SolidId;

use crate::IoError;

/// The `FILE_DESCRIPTION` brepkit writes.
const EXPORT_DESCRIPTION: &str = "brepkit STEP export";

/// Marks a brepkit export whose face bounds follow ISO 10303-42 (a bound runs
/// about the face's normal). Earlier exports wrote a reversed face's bounds
/// about its surface's normal.
const ISO_FACE_BOUNDS: &str = "face bounds per ISO 10303-42";

/// Marks a brepkit export whose cones carry ISO 10303-42 semi-angles, from the
/// axis, placed at their apex. Earlier exports wrote the angle from the plane
/// across the axis.
const ISO_CONE_ANGLES: &str = "cone semi-angles per ISO 10303-42";

/// Gives each vertex of `solids` the linear tolerance, in the millimetres
/// the solids are placed in, raised where one of its edges' curves ends off
/// it. The reader builds each vertex with the linear tolerance in the
/// file's unit, and a placement scales the tolerance with the unit.
///
/// Each solid comes with the vertices a B-spline edge's curve was run onto
/// (see `trimmed_to_vertices_off_it`), each as its point and its foot on
/// the curve the file gives, placed as the solid is. The vertex at that
/// point takes the linear tolerance plus the distance to the foot: a gap
/// read from the placed points, which no placement's scale can misread.
fn settle_tolerances(
    topo: &mut Topology,
    solids: &[(SolidId, Vec<(Point3, Point3)>)],
) -> Result<(), IoError> {
    let linear = Tolerance::new().linear;
    for (solid, gaps) in solids {
        let vertices = solid_vertices(topo, *solid)?;
        for &vertex in &vertices {
            topo.vertex_mut(vertex)?.set_tolerance(linear);
        }
        let faces = solid_faces(topo, *solid)?;
        brepkit_operations::heal::cover_curve_end_gaps(topo, &faces)?;
        for &(point, foot) in gaps {
            let size = point.x().abs().max(point.y().abs()).max(point.z().abs());
            let mut nearest = None;
            for &v in &vertices {
                let off = (topo.vertex(v)?.point() - point).length();
                if off <= 1e-9 * (1.0 + size) && nearest.is_none_or(|(_, o)| off < o) {
                    nearest = Some((v, off));
                }
            }
            if let Some((v, _)) = nearest {
                let vertex = topo.vertex_mut(v)?;
                let covered = linear + (point - foot).length() * (1.0 + 1e-6);
                vertex.set_tolerance(vertex.tolerance().max(covered));
            }
        }
    }
    Ok(())
}
