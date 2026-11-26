//! Reproduction of the dxtbx data models and format readers.
//!
//! Scope (PLAN §4): Beam, Detector, Goniometer, Scan, Crystal, Experiment and
//! ExperimentList, with `ImageSequence` as the only imageset (rotation and still
//! sequences). `.expt` JSON compatibility, and a `Format` abstraction with NXmx first.

pub mod format;
pub mod geometry;
pub mod identifier;
pub mod image;
pub mod model;
pub mod serialize;

pub use model::*;
