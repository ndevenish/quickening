//! Stills integration with the ellipsoid profile model, as `dials.ssx_integrate` runs
//! it for xia2.ssx (docs/dials-integration.md, docs/integration.md).

pub mod geometry;
pub mod integrator;
pub mod mcd;
pub mod model;
pub mod radial;
pub mod refiner;
pub mod shoebox;
pub mod stats;
