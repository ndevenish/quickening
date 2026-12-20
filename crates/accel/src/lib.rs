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

static LEVEL: OnceLock<Level> = OnceLock::new();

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

/// The level in use, initialized once for the process. Explicit `QUICKEN_SIMD`
/// values are clamped to the hardware capability. Unknown values are ignored.
pub fn level() -> Level {
    *LEVEL.get_or_init(|| configured_level(detected(), false))
}

/// Initialize dispatch for the rotation integration command before any kernels run.
/// The shared setting covers both the decoder and the integration workers.
pub fn init_rotation_level() -> Level {
    *LEVEL.get_or_init(|| configured_level(detected(), true))
}

fn configured_level(best: Level, rotation: bool) -> Level {
    let requested = std::env::var("QUICKEN_SIMD").ok();
    #[cfg(target_arch = "x86_64")]
    let prefer_avx512 = !rotation || best != Level::Avx512 || rotation_avx512_cpu();
    #[cfg(not(target_arch = "x86_64"))]
    let prefer_avx512 = !rotation || best != Level::Avx512;

    select_level(best, requested.as_deref(), prefer_avx512)
}

fn select_level(best: Level, requested: Option<&str>, prefer_avx512: bool) -> Level {
    let default = if prefer_avx512 {
        best
    } else {
        best.min(Level::Avx2)
    };
    requested
        .and_then(Level::parse)
        .map_or(default, |want| want.min(best))
}

#[cfg(target_arch = "x86_64")]
fn rotation_avx512_cpu() -> bool {
    use std::arch::x86_64::__cpuid;

    let vendor = __cpuid(0);
    let signature = __cpuid(1).eax;
    rotation_avx512_signature([vendor.ebx, vendor.edx, vendor.ecx], signature)
}

#[cfg(target_arch = "x86_64")]
fn rotation_avx512_signature(vendor: [u32; 3], signature: u32) -> bool {
    const INTEL: [u32; 3] = [0x756e6547, 0x49656e69, 0x6c65746e]; // GenuineIntel
    const AMD: [u32; 3] = [0x68747541, 0x69746e65, 0x444d4163]; // AuthenticAMD
    let base_family = (signature >> 8) & 0xf;
    let base_model = (signature >> 4) & 0xf;
    match (vendor, base_family) {
        (INTEL, 6) => {
            // On Cascade Lake (Xeon W-2275), AVX-512 rotation integration
            // was 6.9% slower than AVX2 with the decoder held at AVX2
            // (docs/validation.md, 9XYK with the decoder held at AVX2).
            // Intel model IDs are not chronological. List the known
            // AVX-512-capable models from Ice Lake onward.
            let model = base_model | ((signature >> 12) & 0xf0);
            matches!(
                model,
                0x6a | 0x6c | 0x7d | 0x7e // Ice Lake
                | 0x8c | 0x8d | 0xa7 // Tiger Lake, Rocket Lake
                | 0x8f | 0xcf // Sapphire Rapids, Emerald Rapids
                | 0xad | 0xae // Granite Rapids
            )
        }
        // Zen 4 was AMD's first AVX-512 architecture. The feature check
        // excludes earlier Zen parts sharing family 19h and masked VMs.
        (AMD, 0xf) => base_family + ((signature >> 20) & 0xff) >= 0x19,
        _ => false,
    }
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

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn rotation_simd_defaults_follow_cpu_and_capability() {
        let intel = [0x756e6547, 0x49656e69, 0x6c65746e];
        let amd = [0x68747541, 0x69746e65, 0x444d4163];
        for (name, vendor, signature, supported, expected) in [
            ("Cascade Lake", intel, 0x50657, Level::Avx512, Level::Avx2),
            (
                "Ice Lake Xeon",
                intel,
                0x606a6,
                Level::Avx512,
                Level::Avx512,
            ),
            (
                "Ice Lake client",
                intel,
                0x706e5,
                Level::Avx512,
                Level::Avx512,
            ),
            (
                "Granite Rapids",
                intel,
                0xa06d1,
                Level::Avx512,
                Level::Avx512,
            ),
            ("Zen 3", amd, 0xa20f10, Level::Avx2, Level::Avx2),
            ("Zen 4", amd, 0xa10f11, Level::Avx512, Level::Avx512),
            ("Zen 5", amd, 0xb00f21, Level::Avx512, Level::Avx512),
            ("masked AVX-512", intel, 0x606a6, Level::Avx2, Level::Avx2),
            (
                "unknown vendor",
                [0; 3],
                0x606a6,
                Level::Avx512,
                Level::Avx2,
            ),
        ] {
            let prefer = rotation_avx512_signature(vendor, signature);
            assert_eq!(select_level(supported, None, prefer), expected, "{name}");
        }
    }

    #[test]
    fn simd_override_respects_hardware_and_bypasses_default() {
        use Level::*;
        assert_eq!(select_level(Avx512, Some("avx512"), false), Avx512);
        assert_eq!(select_level(Avx2, Some("avx512"), true), Avx2);
        assert_eq!(select_level(Avx512, Some("avx2"), true), Avx2);
        assert_eq!(select_level(Avx512, Some("scalar"), true), Scalar);
        assert_eq!(select_level(Avx512, Some("unknown"), false), Avx2);
        assert_eq!(select_level(Neon, None, false), Neon);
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
