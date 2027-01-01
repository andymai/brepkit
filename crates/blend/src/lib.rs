//! Walking-based fillet and chamfer engine.
//!
//! This crate implements blend surface computation using a
//! Newton-Raphson walking algorithm. It produces G1-continuous fillet
//! and chamfer surfaces for all combinations of analytic and NURBS faces.

#[allow(dead_code)]
pub(crate) mod adaptive_tolerance;
pub(crate) mod analytic;
pub(crate) mod blend_func;
pub mod boundary_registry;
pub(crate) mod builder_utils;
pub mod chamfer_builder;
pub(crate) mod corner;
pub mod fillet_builder;
pub mod fillet_plan;
pub(crate) mod folded_rim;
#[allow(dead_code)]
pub(crate) mod g1_chain;
pub(crate) mod kinked_rim;
pub mod radius_law;
pub(crate) mod rim_roll_over;
pub(crate) mod rim_run_on;
pub(crate) mod section;
pub mod setback_corner;
pub(crate) mod signed_volume;
pub(crate) mod spherical_triangle;
pub mod spine;
pub mod standing_band;
pub(crate) mod stripe;
pub(crate) mod tight_tip;
pub(crate) mod trimmer;
pub(crate) mod walked_setback;
pub(crate) mod walker;

use brepkit_topology::edge::EdgeId;
use brepkit_topology::face::FaceId;
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::VertexId;

/// Error type for blend operations.
#[derive(Debug, thiserror::Error)]
pub enum BlendError {
    /// No initial solution found at the spine start.
    #[error("no start solution at edge {edge:?}, t={t}")]
    StartSolutionFailure {
        /// The edge where the start solution failed.
        edge: EdgeId,
        /// The parameter value at the failure point.
        t: f64,
    },
    /// Walker diverged during marching.
    #[error("walking failure at edge {edge:?}, t={t}, residual={residual}")]
    WalkingFailure {
        /// The edge where walking failed.
        edge: EdgeId,
        /// The parameter value at the failure point.
        t: f64,
        /// The residual norm at failure.
        residual: f64,
    },
    /// Generated surface is twisted or self-intersecting.
    #[error("twisted surface on stripe {stripe_idx}")]
    TwistedSurface {
        /// Index of the stripe that is twisted.
        stripe_idx: usize,
    },
    /// Radius too large for the edge geometry.
    #[error("radius too large for edge {edge:?}: max={max_radius}")]
    RadiusTooLarge {
        /// The edge for which the radius is too large.
        edge: EdgeId,
        /// The maximum allowable radius.
        max_radius: f64,
    },
    /// Face trimming failed.
    #[error("trimming failure on face {face:?}")]
    TrimmingFailure {
        /// The face where trimming failed.
        face: FaceId,
    },
    /// Corner solver failed at vertex.
    #[error("corner failure at vertex {vertex:?}")]
    CornerFailure {
        /// The vertex where the corner solver failed.
        vertex: VertexId,
    },
    /// Surface type not supported.
    #[error("unsupported surface on face {face:?}: {surface_tag}")]
    UnsupportedSurface {
        /// The face with the unsupported surface.
        face: FaceId,
        /// A description of the unsupported surface type.
        surface_tag: String,
    },
    /// Stage 1 could not construct a deterministic fillet plan.
    #[error("fillet planning failure: {reason}")]
    PlanningFailure {
        /// A human-readable planning diagnostic.
        reason: String,
    },
    /// A registry planned an invalid or multiply-owned boundary.
    #[error(transparent)]
    BoundaryRegistry(#[from] boundary_registry::BoundaryAuditError),
    /// Topology error from underlying operations.
    #[error(transparent)]
    Topology(#[from] brepkit_topology::TopologyError),
    /// Math error from underlying computations.
    #[error(transparent)]
    Math(#[from] brepkit_math::MathError),
}

impl BlendError {
    /// Why an edge whose faces are tangent along it is not rounded.
    #[must_use]
    pub fn no_angle() -> Self {
        Self::PlanningFailure {
            reason: "the edge's two faces are tangent along it, with no angle to round".to_owned(),
        }
    }
}

/// Result of a blend operation.
///
/// A fillet leaves an edge whose two faces are tangent along it out of both
/// lists where it rounds others: there is no angle to round. Where no edge
/// has an angle, each is in `failed`.
pub struct BlendResult {
    /// The resulting solid.
    pub solid: SolidId,
    /// Edges that were successfully blended.
    pub succeeded: Vec<EdgeId>,
    /// Edges that failed with diagnostic info.
    pub failed: Vec<(EdgeId, BlendError)>,
    /// Whether this is a partial result (some edges failed).
    pub is_partial: bool,
}
