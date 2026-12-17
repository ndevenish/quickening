//! Bitshuffle, LZ4 and CBF codecs with runtime SIMD multi-dispatch (PLAN §7.3).
//!
//! Every SIMD path has a scalar reference and must produce bit-identical output.
//! `QUICKEN_SIMD` selects the SIMD level ([`quicken_accel::level`]; docs/spotfinding.md
//! §3.2), e.g. `scalar` for the scalar paths.

pub mod bitshuffle;
pub mod bslz4;
pub mod cbf;
