//! EMC for sparse serial frames (docs/quicken-emc-plan.md).
//!
//! Packet 1: the detector table ([`detector`]), the per-frame radial background
//! ([`background`]), candidate peaks ([`peaks`]), and the sparse frame store
//! ([`store`]) that [`extract`] fills. Packet 2: rotation sampling ([`sampling`]) in a
//! fundamental zone of the Laue group ([`symmetry`]), and candidate orientations per
//! frame ([`candidates`]). Packet 3 adds the [`reference`] iteration and
//! [`synthetic`] data. Packet 4 adds the resumable [`schedule`]. Packet 12 adds the
//! lattice-patch pixels and sums ([`patches`]), packet 13 the global [`screen`].

pub mod background;
pub mod candidates;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod detector;
pub mod extract;
pub mod model;
pub mod oriented;
pub mod output;
pub mod patches;
pub mod peaks;
pub mod prior;
pub mod quaternion;
pub mod reference;
pub mod rng;
pub mod sampling;
pub mod schedule;
pub mod screen;
pub mod seed;
pub mod store;
pub mod symmetry;
pub mod synthetic;
pub mod template;
