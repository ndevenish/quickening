//! Staged scalar references (docs/spotfinding.md §3.1): one simple stage per step,
//! materialising whole-image intermediates. These are the specification the fused
//! kernels ([`crate::cpu`]) must match bit for bit.

use crate::label::label_image;
use crate::{BIG, ImageSpots, PixelMask, PoissonLocal};

/// Stage 1: usable pixels.
pub fn valid_mask(values: &[i32], mask: &PixelMask) -> Vec<bool> {
    values
        .iter()
        .enumerate()
        .map(|(i, &v)| mask.valid(i, v))
        .collect()
}

/// Stage 2: per pixel, the count and sum of the summed pixels (valid and below
/// [`BIG`]) in the `(2·kx+1) × (2·ky+1)` window, clipped to the image. Valid values
/// can be negative (a trusted range from −1 admits the −1 sentinel); the sums are
/// exact in `i32` (121 × 2²⁴ < 2³¹).
pub fn window_sums(
    values: &[i32],
    valid: &[bool],
    width: usize,
    kernel: (usize, usize),
) -> (Vec<u32>, Vec<i32>) {
    let height = values.len() / width;
    let (kx, ky) = kernel;
    let mut n = vec![0u32; values.len()];
    let mut s = vec![0i32; values.len()];
    for y in 0..height {
        for x in 0..width {
            let (mut cn, mut cs) = (0u32, 0i32);
            for yy in y.saturating_sub(ky)..(y + ky + 1).min(height) {
                for xx in x.saturating_sub(kx)..(x + kx + 1).min(width) {
                    let i = yy * width + xx;
                    if valid[i] && values[i] < BIG {
                        cn += 1;
                        cs += values[i];
                    }
                }
            }
            n[y * width + x] = cn;
            s[y * width + x] = cs;
        }
    }
    (n, s)
}

/// Stage 3: the `poisson_local` strong mask.
pub fn poisson_strong(
    values: &[i32],
    valid: &[bool],
    n: &[u32],
    s: &[i32],
    p: &PoissonLocal,
) -> Vec<bool> {
    let k2g = p.k2g();
    (0..values.len())
        .map(|i| valid[i] && p.is_strong(k2g, values[i], n[i], s[i]))
        .collect()
}

/// `poisson_local` on one image of dxtbx values: valid mask → window sums → strong mask
/// → labelled spots (unfiltered).
pub fn poisson_local(
    values: &[i32],
    width: usize,
    mask: &PixelMask,
    p: &PoissonLocal,
) -> ImageSpots {
    let valid = valid_mask(values, mask);
    let (n, s) = window_sums(values, &valid, width, p.kernel_size);
    let strong = poisson_strong(values, &valid, &n, &s, p);
    ImageSpots {
        spots: label_image(&strong, values, width),
        n_strong: strong.iter().filter(|&&b| b).count(),
        n_valid: valid.iter().filter(|&&b| b).count(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isolated_peak_on_flat_background() {
        let (w, h) = (15, 15);
        let mut v = vec![1i32; w * h];
        v[7 * w + 7] = 30;
        v[7 * w + 8] = 20;
        v[8 * w + 7] = 20;
        let mask = PixelMask {
            static_mask: None,
            trusted_range: (0.0, 1000.0),
        };
        let r = poisson_local(&v, w, &mask, &PoissonLocal::default());
        assert_eq!(r.n_strong, 3);
        assert_eq!(r.spots.len(), 1);
        assert_eq!(r.spots[0].n, 3);
        assert_eq!(r.n_valid, w * h);
    }

    #[test]
    fn masked_and_untrusted_pixels_are_not_strong_or_summed() {
        let w = 9;
        let mut v = vec![0i32; w * w];
        v[4 * w + 4] = 50; // above the trusted range
        v[2 * w + 2] = -1;
        let mut sm = vec![true; w * w];
        sm[6 * w + 6] = false;
        v[6 * w + 6] = 40;
        let mask = PixelMask {
            static_mask: Some(&sm),
            trusted_range: (0.0, 45.0),
        };
        let valid = valid_mask(&v, &mask);
        assert!(!valid[4 * w + 4] && !valid[2 * w + 2] && !valid[6 * w + 6]);
        let (n, s) = window_sums(&v, &valid, w, (3, 3));
        assert_eq!(s.iter().max(), Some(&0));
        assert_eq!(n[0], 15); // 4×4 corner window minus the masked (2, 2)
        let r = poisson_local(&v, w, &mask, &PoissonLocal::default());
        assert_eq!(r.n_strong, 0);
    }

    #[test]
    fn single_photons_need_min_count() {
        let w = 11;
        let mut v = vec![0i32; w * w];
        v[5 * w + 5] = 1;
        let mask = PixelMask {
            static_mask: None,
            trusted_range: (0.0, 100.0),
        };
        let p = PoissonLocal::default();
        assert_eq!(poisson_local(&v, w, &mask, &p).n_strong, 0);
        let p1 = PoissonLocal { min_count: 1, ..p };
        assert_eq!(poisson_local(&v, w, &mask, &p1).n_strong, 1);
    }
}
