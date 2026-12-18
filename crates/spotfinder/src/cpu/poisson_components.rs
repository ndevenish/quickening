//! Row-streamed Poisson threshold for find_spots, retaining component pixels.
//!
//! The window test is evaluated per pixel in the corrected scalar reference's order
//! ([`strong_at`]). On x86-64, pixels whose windows lie wholly inside the row take
//! AVX2 (four `f64` lanes) or AVX-512 (eight) kernels with the same operations in the
//! same order, so the strong pixels are bit-identical at every level.
//!
//! The kernels read the interleaved summed-area rows the scalar loop builds: in-lane
//! unpacks split the 64-bit counts from the sums, leaving the lanes in a permuted pixel
//! order. The values are permuted to match, and the strong mask back.
//!
//! Most pixels of a frame fail `min_count`, so a block whose pixels all fail is skipped
//! after one 256-bit compare, without loading its windows. The AVX-512 block test is
//! a separate function, so a row without candidates runs no 512-bit instruction: even
//! the constants' broadcasts, run per row, slowed a nearly empty frame by 5% (W-2275,
//! 2026-12-18; such code lowers the core's clock, and the per-pixel decode and prefix
//! loop, most of the time, slows with it).

use crate::measure::Pixel;
use crate::{BIG, PixelMask, PoissonLocal};

/// One summed-area entry, 16 bytes without padding, so the kernels load whole entries
/// and read `count` as a 64-bit lane. (A `u32` count with an explicit zero pad word
/// made the prefix loop 18% slower: 2026-12-18.)
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Prefix {
    count: u64,
    sum: f64,
}

pub(super) type LabelledPixels = (Vec<Vec<Pixel<f32>>>, usize);

/// The parts of [`PoissonLocal`]'s test the row kernels take, in the scalar test's types.
#[derive(Clone, Copy)]
struct Test {
    kx: usize,
    min_value: f64,
    min_local: u32,
    k2g: f64,
}

/// The test of pixel `x` (of `width`) with corrected value `v` (−∞ when not usable),
/// between the cumulative rows `top` (above the window) and `bottom` (its last row),
/// each `width + 1` long: the specification the vector kernels follow.
#[inline(always)]
fn strong_at(top: &[Prefix], bottom: &[Prefix], x: usize, v: f64, t: &Test, width: usize) -> bool {
    if v < t.min_value {
        return false;
    }
    let left = x.saturating_sub(t.kx);
    let right = (x + t.kx + 1).min(width);
    let (corner, left_edge) = (top[left], bottom[left]);
    let (top_edge, end) = (top[right], bottom[right]);
    let count = end.count + corner.count - (left_edge.count + top_edge.count);
    let sum = (corner.sum - (left_edge.sum + top_edge.sum)) + end.sum;
    // Window counts are at most 121: exact as f64.
    let n = count as f64;
    let d = v * n - sum;
    count > 0 && count >= u64::from(t.min_local) && d >= 0.0 && d * d >= t.k2g * (sum * n)
}

/// The strong pixels of a row with corrected values `values` (−∞ when not usable),
/// in increasing `x`, into `out` (cleared first), through the level's kernel: false,
/// leaving the row to the caller's scalar loop, below AVX2, off x86-64, or when the
/// row is narrower than a block.
fn vector_row(
    top: &[Prefix],
    bottom: &[Prefix],
    values: &[f64],
    t: &Test,
    out: &mut Vec<u32>,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let width = values.len();
        let lanes = if quicken_accel::avx512() {
            8
        } else if quicken_accel::avx2() {
            4
        } else {
            return false;
        };
        if width < 2 * t.kx + lanes {
            return false;
        }
        // Pixels whose windows are unclipped, in whole blocks.
        let inner = t.kx..t.kx + (width - 2 * t.kx) / lanes * lanes;
        let scalar = |range: std::ops::Range<usize>, out: &mut Vec<u32>| {
            for x in range {
                if strong_at(top, bottom, x, values[x], t, width) {
                    out.push(x as u32);
                }
            }
        };
        out.clear();
        scalar(0..inner.start, out);
        // SAFETY: the level's features were detected; `inner` holds whole blocks of
        // unclipped windows.
        unsafe {
            if lanes == 8 {
                strong_avx512(top, bottom, values, t, inner.clone(), out);
            } else {
                strong_avx2(top, bottom, values, t, inner.clone(), out);
            }
        }
        scalar(inner.end..width, out);
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (top, bottom, values, t, out);
        false
    }
}

/// Append `x + lane` for each set bit of `mask`, lowest first.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn push_lanes(mut mask: u32, x: usize, out: &mut Vec<u32>) {
    while mask != 0 {
        out.push(x as u32 + mask.trailing_zeros());
        mask &= mask - 1;
    }
}

/// Check a kernel's preconditions: every window in `inner` is unclipped (`kx ≤ x`,
/// `x + kx + 1 ≤ width`, the last prefix column) and `inner` is whole blocks.
#[cfg(target_arch = "x86_64")]
fn check_inner(
    top: &[Prefix],
    bottom: &[Prefix],
    width: usize,
    kx: usize,
    inner: &std::ops::Range<usize>,
    lanes: usize,
) {
    assert!(inner.start >= kx && inner.end + kx <= width);
    assert!(inner.len().is_multiple_of(lanes) && top.len() > width && bottom.len() > width);
}

/// [`strong_at`] for the pixels `inner`, four at a time ([`check_inner`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn strong_avx2(
    top: &[Prefix],
    bottom: &[Prefix],
    values: &[f64],
    t: &Test,
    inner: std::ops::Range<usize>,
    out: &mut Vec<u32>,
) {
    use std::arch::x86_64::*;
    check_inner(top, bottom, values.len(), t.kx, &inner, 4);
    let min_value = _mm256_set1_pd(t.min_value);
    let min_local = _mm256_set1_pd(f64::from(t.min_local));
    let k2g = _mm256_set1_pd(t.k2g);
    let zero = _mm256_setzero_pd();
    // 2⁵² as a bit pattern and a value: or-ing a 64-bit integer below 2⁵² into its
    // mantissa and subtracting 2⁵² converts it exactly.
    let magic = _mm256_set1_epi64x(0x4330_0000_0000_0000);
    let two52 = _mm256_set1_pd(4_503_599_627_370_496.0);
    for x in inner.step_by(4) {
        // SAFETY: x + 3 < width.
        let v = unsafe { _mm256_loadu_pd(values.as_ptr().add(x)) };
        let candidate = _mm256_cmp_pd::<_CMP_GE_OQ>(v, min_value);
        if _mm256_movemask_pd(candidate) == 0 {
            continue;
        }
        let (l, r) = (x - t.kx, x + t.kx + 1);
        // Pixels x..x+4 of a row, as (count, sum) lanes in pixel order 0, 2, 1, 3.
        let corner = |row: &[Prefix], i: usize| {
            // SAFETY: i + 3 ≤ r + 3 ≤ width < row.len() (checked above).
            let (a, b) = unsafe {
                let p = row.as_ptr().add(i).cast::<__m256i>();
                (_mm256_loadu_si256(p), _mm256_loadu_si256(p.add(1)))
            };
            let (pa, pb) = (_mm256_castsi256_pd(a), _mm256_castsi256_pd(b));
            (_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_pd(pa, pb))
        };
        let (tl, bl, tr, br) = (
            corner(top, l),
            corner(bottom, l),
            corner(top, r),
            corner(bottom, r),
        );
        let count = _mm256_sub_epi64(_mm256_add_epi64(br.0, tl.0), _mm256_add_epi64(bl.0, tr.0));
        let sum = _mm256_add_pd(_mm256_sub_pd(tl.1, _mm256_add_pd(bl.1, tr.1)), br.1);
        let n = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(count, magic)), two52);
        let v = _mm256_permute4x64_pd::<0b11_01_10_00>(v);
        let d = _mm256_sub_pd(_mm256_mul_pd(v, n), sum);
        let strong = _mm256_and_pd(
            _mm256_and_pd(
                _mm256_and_pd(
                    _mm256_cmp_pd::<_CMP_GE_OQ>(v, min_value),
                    _mm256_cmp_pd::<_CMP_GT_OQ>(n, zero),
                ),
                _mm256_and_pd(
                    _mm256_cmp_pd::<_CMP_GE_OQ>(n, min_local),
                    _mm256_cmp_pd::<_CMP_GE_OQ>(d, zero),
                ),
            ),
            _mm256_cmp_pd::<_CMP_GE_OQ>(
                _mm256_mul_pd(d, d),
                _mm256_mul_pd(k2g, _mm256_mul_pd(sum, n)),
            ),
        );
        // Lanes are pixels 0, 2, 1, 3: swap bits 1 and 2.
        let m = _mm256_movemask_pd(strong) as u32;
        push_lanes(
            (m & 0b1001) | ((m & 0b0010) << 1) | ((m & 0b0100) >> 1),
            x,
            out,
        );
    }
}

/// [`strong_avx2`] with blocks of eight: screened with 256-bit compares, the blocks
/// holding a candidate tested by [`block_avx512`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn strong_avx512(
    top: &[Prefix],
    bottom: &[Prefix],
    values: &[f64],
    t: &Test,
    inner: std::ops::Range<usize>,
    out: &mut Vec<u32>,
) {
    use std::arch::x86_64::*;
    check_inner(top, bottom, values.len(), t.kx, &inner, 8);
    let min_value = _mm256_set1_pd(t.min_value);
    for x in inner.step_by(8) {
        // SAFETY: x + 7 < width.
        let (v0, v1) = unsafe {
            let p = values.as_ptr().add(x);
            (_mm256_loadu_pd(p), _mm256_loadu_pd(p.add(4)))
        };
        let candidate = _mm256_or_pd(
            _mm256_cmp_pd::<_CMP_GE_OQ>(v0, min_value),
            _mm256_cmp_pd::<_CMP_GE_OQ>(v1, min_value),
        );
        if _mm256_movemask_pd(candidate) != 0 {
            // SAFETY: AVX-512 F and DQ and BMI2 were detected (the AVX-512 level); the
            // block's windows are unclipped (checked above).
            unsafe { block_avx512(top, bottom, values, t, x, out) };
        }
    }
}

/// The test of the eight pixels `x..x + 8`, whose windows are unclipped, with
/// mask-register compares. Not inlined, so its 512-bit constants are set up only for
/// blocks with candidates.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2,avx512f,avx512dq")]
#[inline(never)]
unsafe fn block_avx512(
    top: &[Prefix],
    bottom: &[Prefix],
    values: &[f64],
    t: &Test,
    x: usize,
    out: &mut Vec<u32>,
) {
    use std::arch::x86_64::*;
    let (l, r) = (x - t.kx, x + t.kx + 1);
    // Pixels x..x+8 of a row, as (count, sum) lanes in pixel order 0, 4, 1, 5, ….
    let corner = |row: &[Prefix], i: usize| {
        // SAFETY: i + 7 ≤ r + 7 ≤ width < row.len() (the caller's precondition).
        let (a, b) = unsafe {
            let p = row.as_ptr().add(i).cast::<__m512i>();
            (_mm512_loadu_si512(p), _mm512_loadu_si512(p.add(1)))
        };
        let (pa, pb) = (_mm512_castsi512_pd(a), _mm512_castsi512_pd(b));
        (_mm512_unpacklo_epi64(a, b), _mm512_unpackhi_pd(pa, pb))
    };
    let (tl, bl, tr, br) = (
        corner(top, l),
        corner(bottom, l),
        corner(top, r),
        corner(bottom, r),
    );
    let count = _mm512_sub_epi64(_mm512_add_epi64(br.0, tl.0), _mm512_add_epi64(bl.0, tr.0));
    let sum = _mm512_add_pd(_mm512_sub_pd(tl.1, _mm512_add_pd(bl.1, tr.1)), br.1);
    // Exact: window counts are at most 121.
    let n = _mm512_cvtepi64_pd(count);
    // SAFETY: x + 7 < width.
    let v = unsafe { _mm512_loadu_pd(values.as_ptr().add(x)) };
    let v = _mm512_permutexvar_pd(_mm512_setr_epi64(0, 4, 1, 5, 2, 6, 3, 7), v);
    let d = _mm512_sub_pd(_mm512_mul_pd(v, n), sum);
    let zero = _mm512_setzero_pd();
    let strong = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(v, _mm512_set1_pd(t.min_value))
        & _mm512_cmp_pd_mask::<_CMP_GT_OQ>(n, zero)
        & _mm512_cmp_pd_mask::<_CMP_GE_OQ>(n, _mm512_set1_pd(f64::from(t.min_local)))
        & _mm512_cmp_pd_mask::<_CMP_GE_OQ>(d, zero)
        & _mm512_cmp_pd_mask::<_CMP_GE_OQ>(
            _mm512_mul_pd(d, d),
            _mm512_mul_pd(_mm512_set1_pd(t.k2g), _mm512_mul_pd(sum, n)),
        );
    // Lanes are pixels 0, 4, 1, 5, …: even bits are pixels 0–3, odd bits 4–7.
    let m = u32::from(strong);
    push_lanes(_pext_u32(m, 0x55) | (_pext_u32(m, 0xAA) << 4), x, out);
}

/// Threshold decoded pixels in raster order and label four-connected components
/// as they arrive. Keep only the summed-area rows needed by the current window.
/// The prefix arithmetic follows the corrected scalar reference.
pub fn poisson_components<E>(
    shape: (usize, usize),
    z: u32,
    mut raw: impl FnMut() -> Result<i32, E>,
    mask: &PixelMask,
    (gain, pedestal): (f64, f64),
    p: &PoissonLocal,
) -> Result<LabelledPixels, E> {
    let (height, width) = shape;
    let (kx, ky) = p.kernel_size;
    let rows = 2 * ky + 2;
    let stride = width + 1;
    let mut prefixes = vec![Prefix::default(); rows * stride];
    let candidate_rows = ky + 1;
    let mut candidates = vec![f64::NEG_INFINITY; candidate_rows * width];
    let test = Test {
        kx,
        min_value: f64::from(p.min_count),
        min_local: p.min_local,
        k2g: p.k2g(),
    };
    let corrected = |raw: i32| (f64::from(raw) - pedestal) / gain;
    let mut labels = Components::default();
    let mut strong = Vec::with_capacity(width);
    let mut next = 0;
    for y in 0..height {
        let bottom = (y + ky).min(height - 1);
        while next <= bottom {
            let offset = (next + 1) % rows * stride;
            let above = next % rows * stride;
            let candidate = next % candidate_rows * width;
            let mut prefix = Prefix::default();
            for x in 0..width {
                let i = next * width + x;
                let raw = raw()?;
                let v = corrected(raw);
                let valid = mask.valid(i, raw);
                candidates[candidate + x] = if valid { v } else { f64::NEG_INFINITY };
                if valid && v < f64::from(BIG) {
                    prefix.count += 1;
                    prefix.sum += v;
                }
                let prev = prefixes[above + x + 1];
                prefixes[offset + x + 1] = Prefix {
                    count: prefix.count + prev.count,
                    sum: prev.sum + prefix.sum,
                };
            }
            next += 1;
        }
        let (top, bottom) = (
            &prefixes[y.saturating_sub(ky) % rows * stride..][..stride],
            &prefixes[(bottom + 1) % rows * stride..][..stride],
        );
        labels.start_row();
        let candidate = y % candidate_rows * width;
        let values = &candidates[candidate..candidate + width];
        if vector_row(top, bottom, values, &test, &mut strong) {
            for &x in &strong {
                labels.push((x, y as u32, z, values[x as usize] as f32));
            }
        } else {
            for (x, &v) in values.iter().enumerate() {
                if strong_at(top, bottom, x, v, &test, width) {
                    labels.push((x as u32, y as u32, z, v as f32));
                }
            }
        }
    }
    Ok(labels.finish())
}

#[derive(Default)]
pub(super) struct Components {
    pixels: Vec<Pixel<f32>>,
    parent: Vec<usize>,
    previous: std::ops::Range<usize>,
    row_start: usize,
    above: usize,
}

impl Components {
    pub(super) fn start_row(&mut self) {
        let end = self.pixels.len();
        self.previous = self.row_start..end;
        self.above = self.previous.start;
        self.row_start = end;
    }

    pub(super) fn push(&mut self, pixel: Pixel<f32>) {
        let i = self.pixels.len();
        self.pixels.push(pixel);
        self.parent.push(i);
        let x = pixel.0;
        if i > self.row_start && self.pixels[i - 1].0 + 1 == x {
            self.join(i, i - 1);
        }
        while self.above < self.previous.end && self.pixels[self.above].0 < x {
            self.above += 1;
        }
        if self.above < self.previous.end && self.pixels[self.above].0 == x {
            self.join(i, self.above);
        }
    }

    fn root(&mut self, mut i: usize) -> usize {
        while self.parent[i] != i {
            self.parent[i] = self.parent[self.parent[i]];
            i = self.parent[i];
        }
        i
    }

    fn join(&mut self, a: usize, b: usize) {
        let (a, b) = (self.root(a), self.root(b));
        self.parent[a.max(b)] = a.min(b);
    }

    pub(super) fn finish(mut self) -> (Vec<Vec<Pixel<f32>>>, usize) {
        let n = self.pixels.len();
        let mut labels = vec![0; n];
        let mut spots = Vec::new();
        for i in 0..n {
            let root = self.root(i);
            if root == i {
                labels[i] = spots.len();
                spots.push(Vec::new());
            }
            spots[labels[root]].push(self.pixels[i]);
        }
        (spots, n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::{corrected_poisson_mask, label_3d};

    #[test]
    fn agrees_with_scalar_threshold_and_labelling() {
        let (w, h) = (37, 23);
        let mut seed = 42u64;
        let values: Vec<i32> = (0..w * h)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((seed >> 33) % 77) as i32
            })
            .collect();
        let static_mask: Vec<_> = (0..w * h).map(|i| i % 9 != 0 && i / w != 12).collect();
        let mask = PixelMask {
            static_mask: Some(&static_mask),
            trusted_range: (1.0, 70.0),
        };
        let valid: Vec<_> = values
            .iter()
            .enumerate()
            .map(|(i, &v)| mask.valid(i, v))
            .collect();
        for (gain, pedestal) in [(1.0, 0.0), (0.6, 10.0)] {
            let corrected: Vec<_> = values
                .iter()
                .map(|&v| (f64::from(v) - pedestal) / gain)
                .collect();
            for kernel_size in [(0, 0), (1, 0), (3, 3), (2, 5)] {
                let params = PoissonLocal {
                    kernel_size,
                    sigma_strong: 0.8,
                    ..PoissonLocal::default()
                };
                let strong = corrected_poisson_mask(&corrected, &valid, w, &params);
                let pixels: Vec<_> = strong
                    .iter()
                    .enumerate()
                    .filter(|&(_, &keep)| keep)
                    .map(|(i, _)| ((i % w) as u32, (i / w) as u32, 5, corrected[i] as f32))
                    .collect();
                assert_eq!(
                    {
                        let mut pixels = values.iter().copied();
                        poisson_components(
                            (h, w),
                            5,
                            || Ok::<_, std::convert::Infallible>(pixels.next().unwrap()),
                            &mask,
                            (gain, pedestal),
                            &params,
                        )
                        .unwrap()
                    },
                    (label_3d(&pixels), pixels.len()),
                    "gain {gain}, pedestal {pedestal}, kernel {kernel_size:?}",
                );
            }
        }
    }

    /// Each x86-64 row kernel gives the scalar test's strong pixels on every row of
    /// random frames: spots, unusable pixels (−∞), negative corrected values, ties of
    /// `d = 0` (flat regions), sparse and dense rows, and widths around the block
    /// sizes. Every kernel the CPU supports runs whatever the `QUICKEN_SIMD` level.
    #[test]
    fn row_kernels_match_scalar() {
        let mut seed = 7u64;
        let mut next = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
        let mut kernels_run = 0;
        for width in [1, 3, 7, 8, 9, 12, 15, 16, 17, 23, 31, 64, 75, 130] {
            for (kernel_size, gain, pedestal, min_count, min_local, bg) in [
                ((3, 3), 1.0, 0.0, 3, 2, 3),
                ((3, 3), 1.0, 0.0, 3, 2, 12),
                ((0, 0), 1.0, 0.0, 0, 0, 9),
                ((1, 2), 0.6, 10.0, -2, 1, 9),
                ((5, 5), 1.7, 0.3, 1, 30, 6),
                ((2, 0), 1.0, 0.0, 3, 5, 9),
            ] {
                let p = PoissonLocal {
                    kernel_size,
                    sigma_strong: [3.0, 1.0, 0.0][next() as usize % 3],
                    gain: 1.0,
                    min_local,
                    min_count,
                };
                let height = 19;
                // Flat blocks (ties), background with spots, and masked pixels.
                let raw: Vec<i32> = (0..width * height)
                    .map(|i| match next() % 20 {
                        0 => 500 + (next() % 3000) as i32,
                        1 => -1,
                        2..=5 if (i / 4) % 3 == 0 => 4,
                        _ => (next() % bg) as i32,
                    })
                    .collect();
                let mask = PixelMask {
                    static_mask: None,
                    trusted_range: (0.0, 3000.0),
                };
                let stride = width + 1;
                let mut prefixes = vec![Prefix::default(); stride * (height + 1)];
                let mut values = vec![f64::NEG_INFINITY; width * height];
                for y in 0..height {
                    let (above, out) = (y * stride, (y + 1) * stride);
                    let (mut count, mut sum) = (0, 0.0);
                    for x in 0..width {
                        let r = raw[y * width + x];
                        let v = (f64::from(r) - pedestal) / gain;
                        if mask.valid(y * width + x, r) {
                            values[y * width + x] = v;
                            count += 1;
                            sum += v;
                        }
                        let prev = prefixes[above + x + 1];
                        prefixes[out + x + 1] = Prefix {
                            count: count + prev.count,
                            sum: prev.sum + sum,
                        };
                    }
                }
                let test = Test {
                    kx: p.kernel_size.0,
                    min_value: f64::from(p.min_count),
                    min_local: p.min_local,
                    k2g: p.k2g(),
                };
                let ky = p.kernel_size.1;
                for y in 0..height {
                    let row_at = |y: usize| &prefixes[y * stride..(y + 1) * stride];
                    let (top, bottom) = (
                        row_at(y.saturating_sub(ky)),
                        row_at((y + ky).min(height - 1) + 1),
                    );
                    let row = &values[y * width..(y + 1) * width];
                    let scalar = |range: std::ops::Range<usize>| -> Vec<u32> {
                        range
                            .filter(|&x| strong_at(top, bottom, x, row[x], &test, width))
                            .map(|x| x as u32)
                            .collect()
                    };
                    let want = scalar(0..width);
                    // The dispatched kernel, where the level has one.
                    let mut got = vec![7];
                    if vector_row(top, bottom, row, &test, &mut got) {
                        assert_eq!(got, want, "dispatched, width {width} {p:?} row {y}");
                    }
                    #[cfg(target_arch = "x86_64")]
                    for lanes in [4, 8] {
                        use std::arch::is_x86_feature_detected as has;
                        let supported = has!("avx2")
                            && (lanes == 4
                                || (has!("bmi2") && has!("avx512f") && has!("avx512dq")));
                        let kx = test.kx;
                        if !supported || width < 2 * kx + lanes {
                            continue;
                        }
                        let inner = kx..kx + (width - 2 * kx) / lanes * lanes;
                        let mut got = scalar(0..inner.start);
                        // SAFETY: the features were detected; `inner` is whole blocks of
                        // unclipped windows.
                        unsafe {
                            if lanes == 4 {
                                strong_avx2(top, bottom, row, &test, inner.clone(), &mut got);
                            } else {
                                strong_avx512(top, bottom, row, &test, inner.clone(), &mut got);
                            }
                        }
                        got.extend(scalar(inner.end..width));
                        assert_eq!(got, want, "{lanes} lanes, width {width} {p:?} row {y}");
                        kernels_run += 1;
                    }
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            assert!(kernels_run > 100);
        }
        let _ = kernels_run;
    }
}
