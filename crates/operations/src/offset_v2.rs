//! V2 offset operations delegating to brepkit-offset.

use brepkit_offset::{JointType, OffsetError, OffsetOptions};
use brepkit_topology::Topology;
use brepkit_topology::face::FaceId;
use brepkit_topology::solid::{Solid, SolidId};

use crate::OperationsError;
use crate::offset_walls::{cavities_left, walls_passed};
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

/// The solid that `build` makes, or an error where it is not a valid one: the
/// topology is then as it was before.
fn valid_offset(
    topo: &mut Topology,
    build: impl FnOnce(&mut Topology) -> Result<SolidId, OffsetError>,
) -> Result<SolidId, OperationsError> {
    topo.transaction(|topo| {
        let result = build(topo).map_err(map_offset_error)?;
        let report = validate_solid(topo, result)?;
        match report.issues.iter().find(|i| i.severity == Severity::Error) {
            Some(issue) => Err(OperationsError::InvalidInput {
                reason: format!("the offset leaves an invalid solid: {}", issue.description),
            }),
            None => Ok(result),
        }
    })
}

/// An error where `result`, an offset of `solid` or its shell with `openings`,
/// has walls that moved past each other.
pub(crate) fn keep_walls_apart(
    topo: &Topology,
    solid: SolidId,
    result: SolidId,
    distance: f64,
    openings: Option<&[FaceId]>,
) -> Result<(), OperationsError> {
    if walls_passed(topo, solid, result, distance, openings)? {
        return Err(OperationsError::InvalidInput {
            reason: "the offset moves walls of the solid past each other".into(),
        });
    }
    Ok(())
}

/// The offset of `solid`, valid and with no wall moved past another, where the
/// cavities that sharp joints close up are filled.
fn checked_offset(
    topo: &mut Topology,
    solid: SolidId,
    distance: f64,
    options: OffsetOptions,
) -> Result<SolidId, OperationsError> {
    topo.transaction(|topo| {
        // The input goes without the cavities that close up until the offset is
        // built, and so no second solid is made of it.
        let whole = topo.solid(solid)?.clone();
        if options.joint == JointType::Intersection {
            let left = cavities_left(topo, solid, distance)?;
            *topo.solid_mut(solid)? = Solid::new(whole.outer_shell(), left);
        }
        let result = valid_offset(topo, |topo| {
            brepkit_offset::offset_solid(topo, solid, distance, options)
        })?;
        keep_walls_apart(topo, solid, result, distance, None)?;
        *topo.solid_mut(solid)? = whole;
        Ok(result)
    })
}

/// Offset all faces of a solid (V2 pipeline).
///
/// # Errors
///
/// Returns an error if the offset fails, if its result is not a valid solid, or
/// if it moves walls of the solid past each other.
pub fn offset_solid_v2(
    topo: &mut Topology,
    solid: SolidId,
    distance: f64,
) -> Result<SolidId, OperationsError> {
    checked_offset(topo, solid, distance, OffsetOptions::default())
}

/// Shell (hollow solid) operation (V2 pipeline).
///
/// # Errors
///
/// Returns an error if the offset fails, if its result is not a valid solid, or
/// if it moves walls of the solid past each other.
pub fn shell_v2(
    topo: &mut Topology,
    solid: SolidId,
    thickness: f64,
    exclude: &[FaceId],
) -> Result<SolidId, OperationsError> {
    topo.transaction(|topo| {
        let result = valid_offset(topo, |topo| {
            brepkit_offset::thick_solid(topo, solid, thickness, exclude, OffsetOptions::default())
        })?;
        keep_walls_apart(topo, solid, result, thickness, Some(exclude))?;
        Ok(result)
    })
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
/// Returns an error if the offset fails, if its result is not a valid solid, or
/// if it moves walls of the solid past each other.
pub fn offset_solid_arc_v2(
    topo: &mut Topology,
    solid: SolidId,
    distance: f64,
) -> Result<SolidId, OperationsError> {
    let options = OffsetOptions {
        joint: JointType::Arc,
        ..Default::default()
    };
    checked_offset(topo, solid, distance, options)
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
