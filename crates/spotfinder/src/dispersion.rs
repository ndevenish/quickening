//! DIALS' `dispersion` and `dispersion_extended` thresholds (docs/spotfinding.md §1),
//! following `dials/algorithms/image/threshold/local.h`.
//!
//! The window sums are exact integers here; DIALS accumulates them in a `double`
//! summed-area table, which is exact while the table stays below 2⁵³. The tests below
//! convert the integer sums to `f64` and then evaluate DIALS' expressions in DIALS'
//! order of operations. Both the staged reference and any fused kernel call these
//! functions, so they compare exactly the same values.

/// Parameters of both DIALS dispersion algorithms (`spotfinder.threshold.dispersion`;
/// defaults from `dials/extensions/dispersion*_spotfinder_threshold_ext.py`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dispersion {
    /// Half-sizes `(x, y)` of the window: `(2x+1) × (2y+1)` pixels. The PHIL
    /// `kernel_size = a b` is `(slow, fast)`, i.e. `(y, x)`, as in DIALS.
    pub kernel_size: (usize, usize),
    /// `sigma_background` (`nsig_b`).
    pub sigma_background: f64,
    /// `sigma_strong` (`nsig_s`).
    pub sigma_strong: f64,
    /// `global_threshold`: a strong pixel must be strictly above it.
    pub global_threshold: f64,
    /// `min_local`: the fewest summed pixels in the window for the dispersion test.
    /// `0` means the whole window, as in DIALS.
    pub min_local: u32,
    /// `gain`: `None` uses DIALS' no-gain formulas; `Some(g)` its gain-map formulas
    /// with a constant map, which are not bit-identical to the no-gain ones even at
    /// `g = 1`.
    pub gain: Option<f64>,
}

impl Default for Dispersion {
    fn default() -> Self {
        Dispersion {
            kernel_size: (3, 3),
            sigma_background: 6.0,
            sigma_strong: 3.0,
            global_threshold: 0.0,
            min_local: 2,
            gain: None,
        }
    }
}

impl Dispersion {
    /// Largest supported half-size: the window Σ² of pixels below 2²⁴ then fits in
    /// `i64` ((2·90+1)² · 2⁴⁸ < 2⁶³).
    pub const MAX_KERNEL: usize = 90;

    /// Check the parameters as DIALS does (`DispersionThreshold` constructor and the
    /// Python strategy).
    pub fn validate(&self) -> Result<(), String> {
        let (x, y) = self.kernel_size;
        if x == 0 || y == 0 {
            return Err(format!("kernel_size {y},{x}: both must be > 0"));
        }
        if x > Self::MAX_KERNEL || y > Self::MAX_KERNEL {
            return Err(format!(
                "kernel_size {y},{x}: at most {m},{m} is supported",
                m = Self::MAX_KERNEL
            ));
        }
        if self.sigma_background.is_nan()
            || self.sigma_strong.is_nan()
            || self.sigma_background < 0.0
            || self.sigma_strong < 0.0
        {
            return Err("sigma_background and sigma_strong must be ≥ 0".into());
        }
        if self.global_threshold.is_nan() || self.global_threshold < 0.0 {
            return Err("global_threshold must be ≥ 0".into());
        }
        let n = self.window_pixels();
        if self.min_local != 0 && (self.min_local < 2 || self.min_local > n) {
            return Err(format!(
                "min_local {}: must be 0 (the whole window) or 2–{n}",
                self.min_local
            ));
        }
        if let Some(g) = self.gain
            && (g.is_nan() || g <= 0.0)
        {
            return Err("gain must be > 0".into());
        }
        Ok(())
    }

    /// Pixels in the full window.
    pub fn window_pixels(&self) -> u32 {
        let (x, y) = self.kernel_size;
        ((2 * x + 1) * (2 * y + 1)) as u32
    }

    /// `min_local` resolved: `0` means the whole window.
    pub fn min_count(&self) -> u32 {
        if self.min_local == 0 {
            self.window_pixels()
        } else {
            self.min_local
        }
    }

    /// Half-sizes of the `dispersion_extended` mean window (`kernel_size + 2`).
    pub fn mean_kernel(&self) -> (usize, usize) {
        (self.kernel_size.0 + 2, self.kernel_size.1 + 2)
    }

    /// The `dispersion_extended` erosion distance, `min(kernel_size)`: a dispersed pixel
    /// stays out of the background only if no background pixel is within Chebyshev
    /// distance `erosion_distance − 1`.
    pub fn erosion_distance(&self) -> usize {
        self.kernel_size.0.min(self.kernel_size.1)
    }

    /// The index-of-dispersion test (`a > c` in `local.h`) on a window with `n` summed
    /// pixels, sum `x` and sum of squares `y`. The caller checks `n ≥ min_count` and
    /// `x ≥ 0` first.
    #[inline]
    pub fn is_dispersed(&self, n: u32, x: i64, y: i64) -> bool {
        self.is_dispersed_root(n, x, y, Self::dispersion_root(n))
    }

    /// `√(2(m − 1))` for a window of `n` pixels, the root in [`Self::is_dispersed`]
    /// (kernels may tabulate it by `n`).
    #[inline]
    pub fn dispersion_root(n: u32) -> f64 {
        (2.0 * (f64::from(n) - 1.0)).sqrt()
    }

    /// [`Self::is_dispersed`] with its root `s` = [`Self::dispersion_root`]`(n)` given.
    #[inline]
    pub fn is_dispersed_root(&self, n: u32, x: i64, y: i64, s: f64) -> bool {
        self.dispersed(n, x as f64, y as f64, s)
    }

    #[inline]
    pub(crate) fn dispersed(&self, n: u32, x: f64, y: f64, s: f64) -> bool {
        let m = f64::from(n);
        match self.gain {
            None => {
                let a = m * y - x * x - x * (m - 1.0);
                let c = x * self.sigma_background * s;
                a > c
            }
            Some(g) => {
                let a = m * y - x * x;
                let c = g * x * (m - 1.0 + self.sigma_background * s);
                a > c
            }
        }
    }

    /// `dispersion`'s strong test (`b > d` in `local.h`) for value `v`.
    #[inline]
    pub fn is_above_window(&self, v: i32, n: u32, x: i64) -> bool {
        self.above_window(f64::from(v), n, x as f64)
    }

    #[inline]
    pub(crate) fn above_window(&self, v: f64, n: u32, x: f64) -> bool {
        let m = f64::from(n);
        let b = m * v - x;
        let d = match self.gain {
            None => self.sigma_strong * (x * m).sqrt(),
            Some(g) => self.sigma_strong * (g * x * m).sqrt(),
        };
        b > d
    }

    /// `dispersion_extended`'s final test, `v ≥ mean + σ_s·√(g·mean)` with the mean of
    /// the `n` background pixels summing to `x` (0 when `n < 2`).
    #[inline]
    pub fn is_above_mean(&self, v: i32, n: u32, x: i64) -> bool {
        self.above_mean(f64::from(v), n, x as f64)
    }

    #[inline]
    pub(crate) fn above_mean(&self, v: f64, n: u32, x: f64) -> bool {
        let m = f64::from(n);
        let mean = if m >= 2.0 { x / m } else { 0.0 };
        let t = match self.gain {
            None => mean + self.sigma_strong * mean.sqrt(),
            Some(g) => mean + self.sigma_strong * (g * mean).sqrt(),
        };
        v >= t
    }

    /// Whether `v` is above the global threshold.
    #[inline]
    pub fn above_global(&self, v: i32) -> bool {
        f64::from(v) > self.global_threshold
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validation_follows_dials() {
        let p = Dispersion::default();
        assert!(p.validate().is_ok());
        assert_eq!(p.min_count(), 2);
        assert_eq!(Dispersion { min_local: 0, ..p }.min_count(), 49);
        assert!(Dispersion { min_local: 1, ..p }.validate().is_err());
        assert!(Dispersion { min_local: 50, ..p }.validate().is_err());
        assert!(
            Dispersion {
                gain: Some(0.0),
                ..p
            }
            .validate()
            .is_err()
        );
        assert!(
            Dispersion {
                kernel_size: (0, 3),
                ..p
            }
            .validate()
            .is_err()
        );
        assert_eq!(p.mean_kernel(), (5, 5));
        assert_eq!(p.erosion_distance(), 3);
    }

    #[test]
    fn flat_window_is_not_dispersed() {
        let p = Dispersion::default();
        // 49 pixels of 4: variance 0.
        assert!(!p.is_dispersed(49, 49 * 4, 49 * 16));
        // One pixel of 100 among 48 of 1.
        assert!(p.is_dispersed(49, 148, 48 + 10_000));
        assert!(p.is_above_window(100, 49, 148));
        assert!(!p.is_above_window(1, 49, 148));
    }

    #[test]
    fn mean_test_uses_zero_below_two_pixels() {
        let p = Dispersion::default();
        // mean 0 → any v ≥ 0 passes.
        assert!(p.is_above_mean(0, 1, 5));
        // mean 4 → 4 + 3·2 = 10.
        assert!(p.is_above_mean(10, 10, 40));
        assert!(!p.is_above_mean(9, 10, 40));
    }
}
