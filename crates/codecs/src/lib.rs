//! Bitshuffle and LZ4 codecs with runtime SIMD multi-dispatch (PLAN §7.3).
//!
//! Every SIMD path has a scalar reference and must produce bit-identical output.
//! `QUICKEN_SIMD=scalar` forces the scalar paths (docs/spotfinding.md §3.2).

pub mod bitshuffle;
pub mod bslz4;

/// Whether `QUICKEN_SIMD=scalar` asks for the scalar paths (read once).
pub fn force_scalar() -> bool {
    static SCALAR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SCALAR.get_or_init(|| std::env::var("QUICKEN_SIMD").is_ok_and(|v| v == "scalar"))
}
