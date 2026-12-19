//! Rotation indexing primitives (`dials.index` on sequences; docs/indexing.md §4.5):
//! spot mapping to reciprocal space ([`sweep`]), nearest-neighbour `max_cell`
//! ([`max_cell`]), the FFT3D basis-vector search ([`fft3d`]), non-primitive basis
//! correction ([`non_primitive`]) and the weighted solution ranking ([`rank`]).
//! The driver lives in the `quicken index` command, which also owns refinement.

pub mod fft3d;
pub mod max_cell;
pub mod non_primitive;
pub mod rank;
pub mod sweep;
