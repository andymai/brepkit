//! # brepkit-algo
//!
//! General Fuse Algorithm (GFA) engine for boolean operations.
//!
//! This is layer L2, depending on `brepkit-math` and `brepkit-topology`.
//! The `brepkit-operations` crate delegates boolean, section, and split
//! operations to this crate.
//!
//! # Architecture
//!
//! The GFA follows a proven two-phase approach:
//!
//! 1. **PaveFiller** — intersects all shape pairs, builds pave blocks
//!    (edge segments at intersection points), and populates face info.
//! 2. **Builder** — splits faces using pave block data, classifies
//!    sub-faces relative to opposing solids, assembles result shells.
//! 3. **BOP** — selects faces based on boolean operation type
//!    (fuse/cut/intersect).

pub mod bop;
pub mod diagnostic;
pub mod error;
pub mod gfa;
pub mod perf;

mod builder;
pub mod classifier;

pub use builder::FaceClass;
pub use builder::face_splitter::curves_one_curve;
pub use builder::pcurve_compute::compute_pcurve_on_surface;
pub use builder::plane_frame::PlaneFrame;
pub(crate) mod ds;
mod nurbs_sides;
pub(crate) mod pave_filler;
mod spline_side;
mod surface_reach;
