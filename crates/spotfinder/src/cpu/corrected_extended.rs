//! Stream the three extended-dispersion windows through row rings, retaining
//! the scalar reference's row-prefix and window subtraction order.

use super::poisson_components::{Components, LabelledPixels};
use crate::{BIG, Dispersion, PixelMask};

/// Cumulative rows, including an all-zero row and column above and to the left.
/// Each field uses its own ring so the final mean pass stores no sum of squares.
struct Rows<T> {
    data: Vec<T>,
    stride: usize,
    depth: usize,
}

impl<T: Copy + Default> Rows<T> {
    fn new(width: usize, radius: usize) -> Self {
        let stride = width + 1;
        let depth = 2 * radius + 2;
        Self {
            data: vec![T::default(); stride * depth],
            stride,
            depth,
        }
    }

    fn write(&mut self, y: usize, values: impl Iterator<Item = T>, add: impl Fn(T, T) -> T) {
        let above = y % self.depth * self.stride;
        let out = (y + 1) % self.depth * self.stride;
        let mut prefix = T::default();
        for (x, v) in values.enumerate() {
            prefix = add(prefix, v);
            self.data[out + x + 1] = add(self.data[above + x + 1], prefix);
        }
    }

    fn write_rows(&mut self, y: usize) -> (&[T], &mut [T]) {
        let above = y % self.depth;
        let out = (y + 1) % self.depth;
        let (earlier, later) = self.data.split_at_mut(above.max(out) * self.stride);
        if above < out {
            (
                &earlier[above * self.stride..][..self.stride],
                &mut later[..self.stride],
            )
        } else {
            (
                &later[..self.stride],
                &mut earlier[out * self.stride..][..self.stride],
            )
        }
    }

    fn window_rows(&self, y: usize, radius: usize, height: usize) -> (&[T], &[T]) {
        let top = y.saturating_sub(radius) % self.depth * self.stride;
        let bottom = (1 + (y + radius).min(height - 1)) % self.depth * self.stride;
        (
            &self.data[top..top + self.stride],
            &self.data[bottom..bottom + self.stride],
        )
    }
}

#[derive(Clone, Copy, Default)]
struct Mean {
    count: u32,
    sum: f64,
}

impl Mean {
    fn add(a: Self, b: Self) -> Self {
        Self {
            count: a.count + b.count,
            sum: a.sum + b.sum,
        }
    }

    fn window(corner: Self, left: Self, top: Self, end: Self) -> Self {
        Self {
            count: end.count + corner.count - (left.count + top.count),
            sum: (corner.sum - (left.sum + top.sum)) + end.sum,
        }
    }
}

struct VarianceRows {
    count: Rows<u32>,
    sum: Rows<f64>,
    squares: Rows<f64>,
}

type PrefixRows<'a, T> = (&'a [T], &'a [T]);

struct VarianceWindow<'a> {
    count: PrefixRows<'a, u32>,
    sum: PrefixRows<'a, f64>,
    squares: PrefixRows<'a, f64>,
}

impl VarianceRows {
    fn new(width: usize, radius: usize) -> Self {
        Self {
            count: Rows::new(width, radius),
            sum: Rows::new(width, radius),
            squares: Rows::new(width, radius),
        }
    }

    fn write(&mut self, y: usize, values: &[(f64, bool)]) {
        let (above_n, out_n) = self.count.write_rows(y);
        let (above_sum, out_sum) = self.sum.write_rows(y);
        let (above_squares, out_squares) = self.squares.write_rows(y);
        let (mut n, mut sum, mut squares) = (0, 0.0, 0.0);
        for (x, &(v, valid)) in values.iter().enumerate() {
            let (included, value) = if valid && v < f64::from(BIG) {
                (1, v)
            } else {
                (0, 0.0)
            };
            n += included;
            sum += value;
            squares += value * value;
            out_n[x + 1] = above_n[x + 1] + n;
            out_sum[x + 1] = above_sum[x + 1] + sum;
            out_squares[x + 1] = above_squares[x + 1] + squares;
        }
    }

    fn window(&self, y: usize, radius: usize, height: usize) -> VarianceWindow<'_> {
        VarianceWindow {
            count: self.count.window_rows(y, radius, height),
            sum: self.sum.window_rows(y, radius, height),
            squares: self.squares.window_rows(y, radius, height),
        }
    }
}

impl VarianceWindow<'_> {
    fn background(&self, values: &[(f64, bool)], roots: &[f64], p: &Dispersion, out: &mut [u32]) {
        let width = values.len();
        let radius = p.kernel_size.0;
        let min_count = p.min_count();
        let scalar = |x: usize| {
            if !values[x].1 {
                return 0;
            }
            let (l, r) = (x.saturating_sub(radius), (x + radius + 1).min(width));
            let (top, bottom) = self.count;
            let n = bottom[r] + top[l] - (bottom[l] + top[r]);
            let moment =
                |(top, bottom): PrefixRows<'_, f64>| (top[l] - (bottom[l] + top[r])) + bottom[r];
            let sum = moment(self.sum);
            u32::from(
                !(n >= min_count
                    && sum >= 0.0
                    && p.dispersed(n, sum, moment(self.squares), roots[n as usize])),
            )
        };
        #[cfg(target_arch = "x86_64")]
        if quicken_accel::avx512() && width >= 2 * radius + 8 {
            let interior = (width - 2 * radius) / 8 * 8;
            let end = radius + interior;
            // SAFETY: AVX-512 was detected. All eight lane windows stay inside the row.
            unsafe { self.background_avx512(values, p, &mut out[radius..end]) };
            for x in (0..radius).chain(end..width) {
                out[x] = scalar(x);
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if quicken_accel::avx2() && width >= 2 * radius + 4 {
            let interior = (width - 2 * radius) / 4 * 4;
            let end = radius + interior;
            // SAFETY: AVX2 was detected. All four lane windows stay inside the row.
            unsafe { self.background_avx2(values, p, &mut out[radius..end]) };
            for x in (0..radius).chain(end..width) {
                out[x] = scalar(x);
            }
            return;
        }
        for (x, flag) in out.iter_mut().enumerate() {
            *flag = scalar(x);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn background_avx2(&self, values: &[(f64, bool)], p: &Dispersion, out: &mut [u32]) {
        use std::arch::x86_64::*;
        let radius = p.kernel_size.0;
        let one = _mm256_set1_pd(1.0);
        let two = _mm256_set1_pd(2.0);
        let zero = _mm256_setzero_pd();
        let sigma = _mm256_set1_pd(p.sigma_background);
        let min_count = _mm256_set1_pd(f64::from(p.min_count()));
        for (block, flags) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let l = block * 4;
            let r = l + 2 * radius + 1;
            // The caller limits the vector loop to windows wholly inside the frame.
            // Each prefix row includes the zero column, so r + 3 can be width.
            let (count, sum, squares) = unsafe {
                let (top, bottom) = self.count;
                let load_n = |row: &[u32], x| _mm_loadu_si128(row.as_ptr().add(x).cast());
                let n = _mm_sub_epi32(
                    _mm_add_epi32(load_n(bottom, r), load_n(top, l)),
                    _mm_add_epi32(load_n(bottom, l), load_n(top, r)),
                );
                let moment = |(top, bottom): PrefixRows<'_, f64>| {
                    let load = |row: &[f64], x| _mm256_loadu_pd(row.as_ptr().add(x));
                    _mm256_add_pd(
                        _mm256_sub_pd(load(top, l), _mm256_add_pd(load(bottom, l), load(top, r))),
                        load(bottom, r),
                    )
                };
                (
                    _mm256_cvtepi32_pd(n),
                    moment(self.sum),
                    moment(self.squares),
                )
            };
            let degrees = _mm256_sub_pd(count, one);
            let root = _mm256_sqrt_pd(_mm256_mul_pd(two, degrees));
            let variance = _mm256_sub_pd(_mm256_mul_pd(count, squares), _mm256_mul_pd(sum, sum));
            let (a, c) = match p.gain {
                None => (
                    _mm256_sub_pd(variance, _mm256_mul_pd(sum, degrees)),
                    _mm256_mul_pd(_mm256_mul_pd(sum, sigma), root),
                ),
                Some(g) => (
                    variance,
                    _mm256_mul_pd(
                        _mm256_mul_pd(_mm256_set1_pd(g), sum),
                        _mm256_add_pd(degrees, _mm256_mul_pd(sigma, root)),
                    ),
                ),
            };
            let dispersed = _mm256_movemask_pd(_mm256_and_pd(
                _mm256_and_pd(
                    _mm256_cmp_pd::<_CMP_GE_OQ>(count, min_count),
                    _mm256_cmp_pd::<_CMP_GE_OQ>(sum, zero),
                ),
                _mm256_cmp_pd::<_CMP_GT_OQ>(a, c),
            ));
            for (lane, flag) in flags.iter_mut().enumerate() {
                *flag = u32::from(values[l + radius + lane].1 && (dispersed & (1 << lane)) == 0);
            }
        }
    }

    /// [`Self::background_avx2`] with eight lanes and mask-register compares.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn background_avx512(&self, values: &[(f64, bool)], p: &Dispersion, out: &mut [u32]) {
        use std::arch::x86_64::*;
        let radius = p.kernel_size.0;
        let one = _mm512_set1_pd(1.0);
        let two = _mm512_set1_pd(2.0);
        let zero = _mm512_setzero_pd();
        let sigma = _mm512_set1_pd(p.sigma_background);
        let min_count = _mm512_set1_pd(f64::from(p.min_count()));
        for (block, flags) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let l = block * 8;
            let r = l + 2 * radius + 1;
            // As in the AVX2 kernel: windows wholly inside the frame, and each
            // prefix row includes the zero column, so r + 7 can be width.
            let (count, sum, squares) = unsafe {
                let (top, bottom) = self.count;
                let load_n = |row: &[u32], x| _mm256_loadu_si256(row.as_ptr().add(x).cast());
                let n = _mm256_sub_epi32(
                    _mm256_add_epi32(load_n(bottom, r), load_n(top, l)),
                    _mm256_add_epi32(load_n(bottom, l), load_n(top, r)),
                );
                let moment = |(top, bottom): PrefixRows<'_, f64>| {
                    let load = |row: &[f64], x| _mm512_loadu_pd(row.as_ptr().add(x));
                    _mm512_add_pd(
                        _mm512_sub_pd(load(top, l), _mm512_add_pd(load(bottom, l), load(top, r))),
                        load(bottom, r),
                    )
                };
                (
                    _mm512_cvtepi32_pd(n),
                    moment(self.sum),
                    moment(self.squares),
                )
            };
            let degrees = _mm512_sub_pd(count, one);
            let root = _mm512_sqrt_pd(_mm512_mul_pd(two, degrees));
            let variance = _mm512_sub_pd(_mm512_mul_pd(count, squares), _mm512_mul_pd(sum, sum));
            let (a, c) = match p.gain {
                None => (
                    _mm512_sub_pd(variance, _mm512_mul_pd(sum, degrees)),
                    _mm512_mul_pd(_mm512_mul_pd(sum, sigma), root),
                ),
                Some(g) => (
                    variance,
                    _mm512_mul_pd(
                        _mm512_mul_pd(_mm512_set1_pd(g), sum),
                        _mm512_add_pd(degrees, _mm512_mul_pd(sigma, root)),
                    ),
                ),
            };
            let dispersed = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(count, min_count)
                & _mm512_cmp_pd_mask::<_CMP_GE_OQ>(sum, zero)
                & _mm512_cmp_pd_mask::<_CMP_GT_OQ>(a, c);
            for (lane, flag) in flags.iter_mut().enumerate() {
                *flag = u32::from(values[l + radius + lane].1 && (dispersed & (1 << lane)) == 0);
            }
        }
    }
}

/// Extended dispersion on corrected decoded pixels, with the same component
/// order and floating-point threshold as the whole-frame reference.
pub fn corrected_extended_components<E>(
    (height, width): (usize, usize),
    z: u32,
    mut raw: impl FnMut() -> Result<i32, E>,
    mask: &PixelMask,
    (gain, pedestal): (f64, f64),
    p: &Dispersion,
) -> Result<LabelledPixels, E> {
    let (_, ky) = p.kernel_size;
    let erosion = p.erosion_distance() - 1;
    let (mx, my) = p.mean_kernel();
    let value_rows = 1 + ky + erosion + my;
    let mean_rows = my + 1;
    let mut values = vec![(0.0, false); width * value_rows];
    let mut background = vec![false; width * mean_rows];
    let mut moments = VarianceRows::new(width, ky);
    let mut variance_background = vec![0u32; width];
    let mut erosion_counts = Rows::new(width, erosion);
    let mut means = Rows::new(width, my);
    let mut components = Components::default();
    let roots: Vec<_> = (0..=p.window_pixels())
        .map(Dispersion::dispersion_root)
        .collect();
    let (mut raw_y, mut variance_y, mut mean_y) = (0, 0, 0);

    for y in 0..height {
        let mean_end = (y + my).min(height - 1);
        let variance_end = (mean_end + erosion).min(height - 1);
        let raw_end = (variance_end + ky).min(height - 1);
        // Advance a stage only as far as its downstream consumer needs. This
        // keeps its oldest required cumulative row live in the ring.
        while mean_y <= mean_end {
            while variance_y <= (mean_y + erosion).min(height - 1) {
                while raw_y <= (variance_y + ky).min(raw_end) {
                    let row = raw_y % value_rows * width;
                    for (x, pixel) in values[row..row + width].iter_mut().enumerate() {
                        let stored = raw()?;
                        *pixel = (
                            (f64::from(stored) - pedestal) / gain,
                            mask.valid(raw_y * width + x, stored),
                        );
                    }
                    moments.write(raw_y, &values[row..row + width]);
                    raw_y += 1;
                }
                let row = variance_y % value_rows * width;
                moments.window(variance_y, ky, height).background(
                    &values[row..row + width],
                    &roots,
                    p,
                    &mut variance_background,
                );
                erosion_counts.write(variance_y, variance_background.iter().copied(), |a, b| {
                    a + b
                });
                variance_y += 1;
            }

            let (top, bottom) = erosion_counts.window_rows(mean_y, erosion, height);
            let row = mean_y % value_rows * width;
            let bg = mean_y % mean_rows * width;
            means.write(
                mean_y,
                (0..width).map(|x| {
                    let (v, valid) = values[row + x];
                    let (l, r) = (x.saturating_sub(erosion), (x + erosion + 1).min(width));
                    let include = valid && bottom[r] + top[l] != bottom[l] + top[r];
                    background[bg + x] = include;
                    if include && v < f64::from(BIG) {
                        Mean { count: 1, sum: v }
                    } else {
                        Mean::default()
                    }
                }),
                Mean::add,
            );
            mean_y += 1;
        }

        let (top, bottom) = means.window_rows(y, my, height);
        let row = y % value_rows * width;
        let bg = y % mean_rows * width;
        components.start_row();
        for x in 0..width {
            let (v, valid) = values[row + x];
            if !valid || background[bg + x] || v <= p.global_threshold {
                continue;
            }
            let (l, r) = (x.saturating_sub(mx), (x + mx + 1).min(width));
            let mean = Mean::window(top[l], bottom[l], top[r], bottom[r]);
            if mean.sum >= 0.0 && p.above_mean(v, mean.count, mean.sum) {
                components.push((x as u32, y as u32, z, v as f32));
            }
        }
    }
    Ok(components.finish())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::{corrected_dispersion_mask, label_3d};

    #[test]
    fn row_rings_match_corrected_reference() {
        let mut seed = 1597u64;
        for (height, width) in [(1, 9), (7, 3), (31, 37), (9, 75)] {
            let stored: Vec<i32> = (0..height * width)
                .map(|i| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let (y, x) = (i / width, i % width);
                    let peak = if (x + 3) % 13 < 4 && y % 13 < 4 {
                        32
                    } else {
                        0
                    };
                    ((seed >> 33) % 19) as i32 + peak + 6
                })
                .collect();
            let static_mask: Vec<_> = (0..height * width)
                .map(|i| i % 17 != 0 && i / width != 15)
                .collect();
            let mask = PixelMask {
                static_mask: Some(&static_mask),
                trusted_range: (5.0, 58.0),
            };
            let valid: Vec<_> = stored
                .iter()
                .enumerate()
                .map(|(i, &r)| mask.valid(i, r))
                .collect();
            for (gain, pedestal) in [(0.6, 10.0), (1.7, 9.2)] {
                let values: Vec<_> = stored
                    .iter()
                    .map(|&r| (f64::from(r) - pedestal) / gain)
                    .collect();
                for (kernel_size, threshold_gain, min_local) in [
                    ((1, 1), None, 2),
                    ((2, 4), Some(0.75), 5),
                    ((3, 3), None, 0),
                ] {
                    let p = Dispersion {
                        kernel_size,
                        gain: threshold_gain,
                        min_local,
                        ..Dispersion::default()
                    };
                    let strong = corrected_dispersion_mask(&values, &valid, width, &p, true);
                    let pixels: Vec<_> = strong
                        .iter()
                        .enumerate()
                        .filter(|&(_, &s)| s)
                        .map(|(i, _)| ((i % width) as u32, (i / width) as u32, 5, values[i] as f32))
                        .collect();
                    let mut raw = stored.iter().copied();
                    let got = corrected_extended_components(
                        (height, width),
                        5,
                        || Ok::<_, std::convert::Infallible>(raw.next().unwrap()),
                        &mask,
                        (gain, pedestal),
                        &p,
                    )
                    .unwrap();
                    assert_eq!(
                        got,
                        (label_3d(&pixels), pixels.len()),
                        "{height}×{width}, kernel {kernel_size:?}, gain {gain}"
                    );
                    assert!(raw.next().is_none());
                }
            }
        }
    }
}
