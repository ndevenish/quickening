//! Rotation prediction and Gaussian profile estimation, plus ellipsoid
//! integration of stills as used by xia2.ssx (docs/integration.md).

pub mod geometry;
pub mod integrator;
pub mod mcd;
pub mod memory;
pub mod model;
pub mod radial;
pub mod refiner;
pub mod rotation;
pub mod rotation_bench;
pub mod rotation_box;
pub mod rotation_ledger;
pub mod rotation_pixels;
pub mod rotation_profile;
pub mod rotation_reference;
pub mod shoebox;
pub mod stats;
