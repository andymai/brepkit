//! V2 offset operations delegating to brepkit-offset.

use brepkit_offset::{JointType, OffsetError, OffsetOptions};
use brepkit_topology::Topology;
use brepkit_topology::face::FaceId;
use brepkit_topology::solid::SolidId;

use crate::OperationsError;
use crate::validate::{Severity, validate_solid};

/// Map an `OffsetError` to the most appropriate `OperationsError` variant,
/// preserving structured error information where possible.
fn map_offset_error(e: OffsetError) -> OperationsError {
    match e {
        OffsetError::Topology(t) => OperationsError::Topology(t),
        OffsetError::Math(m) => OperationsError::Math(m),

        other => OperationsError::InvalidInput {
            reason: format!("{other}"),
        },
    }
}

/// `result`, or an error where it is not a valid solid.
fn valid_offset(topo: &Topology, result: SolidId) -> Result<SolidId, OperationsError> {
    let report = validate_solid(topo, result)?;
    match report.issues.iter().find(|i| i.severity == Severity::Error) {
        Some(issue) => Err(OperationsError::InvalidInput {
            reason: format!("the offset leaves an invalid solid: {}", issue.description),
        }),
        None => Ok(result),
    }
}

/// Offset all faces of a solid (V2 pipeline).
///
/// # Errors
///
/// Returns an error if the offset fails or its result is not a valid solid.
pub fn offset_solid_v2(
    topo: &mut Topology,
    solid: SolidId,
    distance: f64,
) -> Result<SolidId, OperationsError> {
    let result = brepkit_offset::offset_solid(topo, solid, distance, OffsetOptions::default())
        .map_err(map_offset_error)?;
    valid_offset(topo, result)
}

/// Shell (hollow solid) operation (V2 pipeline).
///
/// # Errors
///
/// Returns an error if the offset fails or its result is not a valid solid.
pub fn shell_v2(
    topo: &mut Topology,
    solid: SolidId,
    thickness: f64,
    exclude: &[FaceId],
) -> Result<SolidId, OperationsError> {
    let result =
        brepkit_offset::thick_solid(topo, solid, thickness, exclude, OffsetOptions::default())
            .map_err(map_offset_error)?;
    valid_offset(topo, result)
}

/// The shell of [`shell_v2`] built exact as images of the solid's faces,
/// or `None` when that does not apply.
///
/// # Errors
///
/// Returns an error if a topology lookup fails.
pub(crate) fn shell_by_image(
    topo: &mut Topology,
    solid: SolidId,
    thickness: f64,
    exclude: &[FaceId],
    tolerance: f64,
) -> Result<Option<SolidId>, OperationsError> {
    brepkit_offset::thick_solid_by_image(topo, solid, thickness, exclude, tolerance)
        .map_err(map_offset_error)
}

/// Offset with arc joints (V2 pipeline).
///
/// # Errors
///
/// Returns an error if the offset fails or its result is not a valid solid.
pub fn offset_solid_arc_v2(
    topo: &mut Topology,
    solid: SolidId,
    distance: f64,
) -> Result<SolidId, OperationsError> {
    let options = OffsetOptions {
        joint: JointType::Arc,
        ..Default::default()
    };
    let result =
        brepkit_offset::offset_solid(topo, solid, distance, options).map_err(map_offset_error)?;
    valid_offset(topo, result)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use brepkit_topology::Topology;

    #[test]
    fn offset_v2_box() {
        let mut topo = Topology::new();
        let solid = crate::primitives::make_box(&mut topo, 2.0, 2.0, 2.0).unwrap();
        let result = offset_solid_v2(&mut topo, solid, 0.5).unwrap();
        let shell = topo
            .shell(topo.solid(result).unwrap().outer_shell())
            .unwrap();
        assert_eq!(shell.faces().len(), 6);
    }
}
