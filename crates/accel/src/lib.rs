//! Acceleration support (PLAN §7.3): CPU feature detection, SIMD level selection,
//! the spotfinding backend trait and reusable buffer pools.
//!
//! The SIMD level is detected once at startup. `QUICKEN_SIMD` lowers it for testing
//! (docs/spotfinding.md §3.2): `scalar` uses the baseline build only (no
//! runtime-dispatched code, no hand-written intrinsics; on aarch64 the compiler's own
//! NEON code remains), `avx2` caps x86-64 at AVX2, `avx512` at AVX-512. A level the
//! CPU lacks is never selected.
//!
//! Kernels written to auto-vectorise are compiled once more per level with
//! [`multiversion!`]; hand-written intrinsic kernels check [`level`] themselves.

use std::sync::OnceLock;

/// The SIMD levels quicken dispatches on, lowest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    /// The baseline build: SSE2 on x86-64, NEON on aarch64 (compiler-generated).
    Scalar,
    /// aarch64 NEON intrinsic kernels (always available on aarch64).
    Neon,
    /// x86-64-v3: AVX2, FMA, BMI1/2, LZCNT, MOVBE, F16C.
    Avx2,
    /// x86-64-v4: x86-64-v3 plus AVX-512 F, BW, CD, DQ and VL.
    Avx512,
}

impl Level {
    pub fn name(self) -> &'static str {
        match self {
            Level::Scalar => "scalar",
            Level::Neon => "neon",
            Level::Avx2 => "avx2",
            Level::Avx512 => "avx512",
        }
    }

    fn parse(s: &str) -> Option<Level> {
        [Level::Scalar, Level::Neon, Level::Avx2, Level::Avx512]
            .into_iter()
            .find(|l| l.name() == s)
    }
}

/// The best level this CPU supports.
pub fn detected() -> Level {
    #[cfg(target_arch = "x86_64")]
    {
        // Every feature `multiversion!` enables for its x86-64-v3 copies.
        use std::arch::is_x86_feature_detected as has;
        if has!("avx")
            && has!("avx2")
            && has!("fma")
            && has!("bmi1")
            && has!("bmi2")
            && has!("lzcnt")
            && has!("movbe")
            && has!("popcnt")
            && has!("f16c")
        {
            // Every feature `multiversion!` adds for its x86-64-v4 copies.
            if has!("avx512f")
                && has!("avx512bw")
                && has!("avx512cd")
                && has!("avx512dq")
                && has!("avx512vl")
            {
                return Level::Avx512;
            }
            return Level::Avx2;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        return Level::Neon;
    }
    #[allow(unreachable_code)]
    Level::Scalar
}

/// The level in use: [`detected`], lowered by `QUICKEN_SIMD` (read once). An unknown
/// `QUICKEN_SIMD` value is ignored, and one above [`detected`] is clamped to it.
pub fn level() -> Level {
    static LEVEL: OnceLock<Level> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let best = detected();
        match std::env::var("QUICKEN_SIMD")
            .ok()
            .as_deref()
            .and_then(Level::parse)
        {
            Some(want) => want.min(best),
            None => best,
        }
    })
}

/// Whether the AVX2 (x86-64-v3) code paths are in use (also true at AVX-512).
#[inline]
pub fn avx2() -> bool {
    level() >= Level::Avx2
}

/// Whether the AVX-512 (x86-64-v4) code paths are in use.
#[inline]
pub fn avx512() -> bool {
    level() >= Level::Avx512
}

/// Define functions, each compiled once per SIMD level, dispatching on [`level`] at each
/// call: on x86-64 with [`avx512`], a copy compiled for x86-64-v4 (512-bit vectors);
/// with [`avx2`], one for x86-64-v3; otherwise the baseline build. Generic parameters go in square brackets (`fn f[T: Copy](x: &[T])`), and
/// arguments must be plain `name: Type`.
///
/// Each copy is a real function with the same parameters, so the compiler keeps what
/// it knows about them (e.g. that `&mut` slices don't alias), as it would for a plain
/// function. Write the body to auto-vectorise and keep it free of non-inlined calls in
/// the hot loop: functions it calls are compiled for the baseline unless inlined. The
/// floating-point operations are the same at every level (Rust never contracts
/// `a * b + c` into an FMA), so results are bit-identical.
#[macro_export]
macro_rules! multiversion {
    ($(
        $(#[$m:meta])*
        $vis:vis fn $name:ident $([$($g:tt)*])? ($($arg:ident : $ty:ty),* $(,)?) $(-> $ret:ty)?
        $body:block
    )*) => {$(
        $(#[$m])*
        $vis fn $name $(<$($g)*>)? ($($arg: $ty),*) $(-> $ret)? {
            #[inline(always)]
            fn imp $(<$($g)*>)? ($($arg: $ty),*) $(-> $ret)? $body
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx,avx2,fma,bmi1,bmi2,lzcnt,movbe,popcnt,f16c")]
            fn v3 $(<$($g)*>)? ($($arg: $ty),*) $(-> $ret)? {
                imp($($arg),*)
            }
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx,avx2,fma,bmi1,bmi2,lzcnt,movbe,popcnt,f16c,avx512f,avx512bw,avx512cd,avx512dq,avx512vl")]
            fn v4 $(<$($g)*>)? ($($arg: $ty),*) $(-> $ret)? {
                imp($($arg),*)
            }
            #[cfg(target_arch = "x86_64")]
            match $crate::level() {
                // SAFETY: `level()` never exceeds what the CPU supports.
                $crate::Level::Avx512 => return unsafe { v4($($arg),*) },
                // SAFETY: as above, x86-64-v3.
                $crate::Level::Avx2 => return unsafe { v3($($arg),*) },
                _ => {}
            }
            imp($($arg),*)
        }
    )*};
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_is_supported() {
        assert!(level() <= detected());
    }

    crate::multiversion! {
        fn sum[T: Copy + Into<u64>](v: &[T]) -> u64 {
            v.iter().map(|&x| x.into()).sum()
        }
    }

    #[test]
    fn multiversion_runs() {
        let v: Vec<u32> = (0..1000).collect();
        assert_eq!(sum(&v), 499_500);
    }
}
