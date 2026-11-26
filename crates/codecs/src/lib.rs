//! Bitshuffle and LZ4 codecs with runtime SIMD multi-dispatch (PLAN §7.3).
//!
//! Every SIMD path has a scalar reference and must produce bit-identical output. Phase 1
//! (M3) has the scalar references only.

pub mod bitshuffle;
pub mod bslz4;
