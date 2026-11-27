//! Spotfinding: threshold algorithms, labelling, spot moments and filters
//! (docs/spotfinding.md).
//!
//! Serial (still) data is labelled per image in 2D and never merged across images.
//! Rotation data is labelled in 2D and then merged across frames in 3D (later).
//!
//! Each algorithm has a staged scalar reference ([`reference`]) that materialises
//! whole-image intermediates and is the specification; fused kernels ([`cpu`]) must
//! match it bit for bit (docs/spotfinding.md §3.1).

pub mod cpu;
pub mod dispersion;
pub mod filter;
pub mod label;
pub mod measure;
pub mod merge;
pub mod reference;
pub mod synthetic;
pub mod values;

pub use dispersion::Dispersion;
pub use label::Spot;

/// Pixels at or above this are left out of window sums, as in DIALS (`local.h`).
pub const BIG: i32 = 1 << 24;

/// Which pixels are usable: the static mask (detector mask, pixel mask) combined with
/// the inclusive trusted range, tested on raw values (docs/spotfinding.md §1 step 1).
#[derive(Debug, Clone)]
pub struct PixelMask<'a> {
    /// Row-major `true` = usable; `None` = all usable.
    pub static_mask: Option<&'a [bool]>,
    /// Inclusive `[lo, hi]` on the dxtbx value.
    pub trusted_range: (f64, f64),
}

impl PixelMask<'_> {
    /// Whether pixel `i` with dxtbx value `v` is usable.
    #[inline]
    pub fn valid(&self, i: usize, v: i32) -> bool {
        let v = f64::from(v);
        self.static_mask.is_none_or(|m| m[i])
            && self.trusted_range.0 <= v
            && v <= self.trusted_range.1
    }
}

/// `poisson_local` parameters (docs/spotfinding.md §1): a pixel is strong when it is
/// valid, its window has at least `min_local` summed pixels, `v ≥ min_count`, and
/// `v ≥ m + k·√(g·m)` with `m` the mean of the window (the pixel included).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PoissonLocal {
    /// Half-sizes `(x, y)` of the window: `(2x+1) × (2y+1)` pixels. At most 5 each, so
    /// the window sum fits in `i32` ([`BIG`] × 121 < 2³¹).
    pub kernel_size: (usize, usize),
    /// `k`.
    pub sigma_strong: f64,
    /// `g`.
    pub gain: f64,
    pub min_local: u32,
    pub min_count: i32,
}

impl Default for PoissonLocal {
    fn default() -> Self {
        PoissonLocal {
            kernel_size: (3, 3),
            sigma_strong: 3.0,
            gain: 1.0,
            min_local: 2,
            min_count: 3,
        }
    }
}

impl PoissonLocal {
    /// Check the parameters are in the supported range.
    pub fn validate(&self) -> Result<(), String> {
        let (x, y) = self.kernel_size;
        if x > 5 || y > 5 {
            return Err(format!(
                "kernel_size {x},{y}: at most 5,5 is supported by poisson_local"
            ));
        }
        if self.gain.is_nan()
            || self.gain <= 0.0
            || !self.sigma_strong.is_finite()
            || self.sigma_strong < 0.0
        {
            return Err("gain must be > 0 and sigma_strong ≥ 0".into());
        }
        Ok(())
    }

    /// `k²·g`, the constant of the strong test.
    #[inline]
    pub fn k2g(&self) -> f64 {
        self.sigma_strong * self.sigma_strong * self.gain
    }

    /// The strong test for value `v` with window count `n` and sum `s`. Shared by the
    /// reference and the fused kernels, so both evaluate exactly the same expression.
    #[inline]
    pub fn is_strong(&self, k2g: f64, v: i32, n: u32, s: i32) -> bool {
        if n < self.min_local || v < self.min_count {
            return false;
        }
        let d = i64::from(v) * i64::from(n) - i64::from(s);
        d >= 0 && (d as f64) * (d as f64) >= k2g * (f64::from(s) * f64::from(n))
    }
}

/// The result of spotfinding on one image.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImageSpots {
    /// Spots in order of their first pixel (raster order), after no filtering.
    pub spots: Vec<Spot>,
    /// Number of strong pixels.
    pub n_strong: usize,
    /// Number of usable pixels.
    pub n_valid: usize,
}
