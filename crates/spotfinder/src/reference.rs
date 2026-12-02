//! Staged scalar references (docs/spotfinding.md §3.1): one simple stage per step,
//! materialising whole-image intermediates. These are the specification the fused
//! kernels ([`crate::cpu`]) must match bit for bit.

use crate::dispersion::Dispersion;
use crate::label::label_image;
use crate::measure::{DialsFilter, Measured, Pixel, measure, raster_key};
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

/// Window moments: per pixel, the count `n`, sum `x` and sum of squares `y` of the
/// summed pixels in its window, clipped to the image.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Moments {
    pub n: Vec<u32>,
    pub x: Vec<i64>,
    pub y: Vec<i64>,
}

/// Window moments over the pixels with `include` set and a value below [`BIG`] (DIALS'
/// `mask[k] && src[k] < BIG`), in `(2·kx+1) × (2·ky+1)` windows clipped to the image.
/// `y` (Σv²) is only computed when `squares` is set; otherwise it is empty.
///
/// Exact integer sums from a vertical sliding window: per-column sums over the window's
/// rows (add the row entering, subtract the row leaving), then a horizontal prefix sum
/// per row. Working memory is O(width); each window's Σv² fits in `i64` (see
/// [`Dispersion::MAX_KERNEL`]).
pub fn window_moments(
    values: &[i32],
    include: &[bool],
    width: usize,
    kernel: (usize, usize),
    squares: bool,
) -> Moments {
    let height = values.len() / width;
    let (kx, ky) = kernel;
    let mut m = Moments {
        n: vec![0; values.len()],
        x: vec![0; values.len()],
        y: if squares {
            vec![0; values.len()]
        } else {
            Vec::new()
        },
    };
    // Column sums over rows [lo, hi).
    let (mut cn, mut cx, mut cy) = (vec![0u32; width], vec![0i64; width], vec![0i64; width]);
    let (mut lo, mut hi) = (0, 0);
    let row = |r: usize, sign: i64, cn: &mut [u32], cx: &mut [i64], cy: &mut [i64]| {
        for c in 0..width {
            let i = r * width + c;
            let v = values[i];
            if include[i] && v < BIG {
                let v = i64::from(v);
                if sign > 0 {
                    cn[c] += 1;
                } else {
                    cn[c] -= 1;
                }
                cx[c] += sign * v;
                cy[c] += sign * v * v;
            }
        }
    };
    // Horizontal prefix sums of the column sums.
    let (mut pn, mut px, mut py) = (
        vec![0u32; width + 1],
        vec![0i64; width + 1],
        vec![0i64; width + 1],
    );
    for r in 0..height {
        let (r0, r1) = (r.saturating_sub(ky), (r + ky + 1).min(height));
        while hi < r1 {
            row(hi, 1, &mut cn, &mut cx, &mut cy);
            hi += 1;
        }
        while lo < r0 {
            row(lo, -1, &mut cn, &mut cx, &mut cy);
            lo += 1;
        }
        for c in 0..width {
            pn[c + 1] = pn[c] + cn[c];
            px[c + 1] = px[c] + cx[c];
            py[c + 1] = py[c] + cy[c];
        }
        for c in 0..width {
            let (c0, c1) = (c.saturating_sub(kx), (c + kx + 1).min(width));
            let i = r * width + c;
            m.n[i] = pn[c1] - pn[c0];
            m.x[i] = px[c1] - px[c0];
            if squares {
                m.y[i] = py[c1] - py[c0];
            }
        }
    }
    m
}

/// `dispersion`: valid ∧ `n ≥ min_count` ∧ `x ≥ 0` ∧ above the global threshold ∧
/// dispersed ∧ above the window (`DispersionThreshold::compute_threshold`).
pub fn dispersion_strong(values: &[i32], valid: &[bool], m: &Moments, p: &Dispersion) -> Vec<bool> {
    let min = p.min_count();
    (0..values.len())
        .map(|i| {
            valid[i]
                && m.n[i] >= min
                && m.x[i] >= 0
                && p.above_global(values[i])
                && p.is_dispersed(m.n[i], m.x[i], m.y[i])
                && p.is_above_window(values[i], m.n[i], m.x[i])
        })
        .collect()
}

/// `dispersion_extended` step 1: non-background pixels, i.e. invalid pixels and
/// dispersed ones (`compute_dispersion_threshold`).
pub fn dispersion_nonbackground(valid: &[bool], m: &Moments, p: &Dispersion) -> Vec<bool> {
    let min = p.min_count();
    (0..valid.len())
        .map(|i| {
            !valid[i] || (m.n[i] >= min && m.x[i] >= 0 && p.is_dispersed(m.n[i], m.x[i], m.y[i]))
        })
        .collect()
}

/// `dispersion_extended` step 2 (`erode_dispersion_mask`): the background pixels used
/// for the mean, which are the valid pixels except the *core* non-background ones. A
/// pixel is core when no background pixel lies within Chebyshev distance
/// `distance − 1` (DIALS: Chebyshev distance to the nearest background pixel
/// ≥ `distance`; pixels outside the image are not background).
pub fn erode(valid: &[bool], nonbackground: &[bool], width: usize, distance: usize) -> Vec<bool> {
    let height = valid.len() / width;
    let r = distance - 1;
    // Summed-area table of background pixels.
    let w1 = width + 1;
    let mut t = vec![0u32; w1 * (height + 1)];
    for y in 0..height {
        let mut row = 0;
        for x in 0..width {
            row += u32::from(!nonbackground[y * width + x]);
            t[(y + 1) * w1 + x + 1] = t[y * w1 + x + 1] + row;
        }
    }
    (0..valid.len())
        .map(|i| {
            let (y, x) = (i / width, i % width);
            let (y0, y1) = (y.saturating_sub(r), (y + r + 1).min(height));
            let (x0, x1) = (x.saturating_sub(r), (x + r + 1).min(width));
            let n_bg = t[y1 * w1 + x1] + t[y0 * w1 + x0] - t[y0 * w1 + x1] - t[y1 * w1 + x0];
            let core = nonbackground[i] && n_bg == 0;
            valid[i] && !core
        })
        .collect()
}

/// `dispersion_extended` step 3 (`compute_final_threshold`): valid ∧ `x ≥ 0` ∧ core
/// (not background) ∧ above the global threshold ∧ above the background mean.
pub fn dispersion_extended_strong(
    values: &[i32],
    valid: &[bool],
    background: &[bool],
    m: &Moments,
    p: &Dispersion,
) -> Vec<bool> {
    (0..values.len())
        .map(|i| {
            valid[i]
                && m.x[i] >= 0
                && !background[i]
                && p.above_global(values[i])
                && p.is_above_mean(values[i], m.n[i], m.x[i])
        })
        .collect()
}

/// `dispersion` on one image: valid mask → moments → strong mask.
pub fn dispersion_mask(
    values: &[i32],
    width: usize,
    mask: &PixelMask,
    p: &Dispersion,
) -> Vec<bool> {
    let valid = valid_mask(values, mask);
    let m = window_moments(values, &valid, width, p.kernel_size, true);
    dispersion_strong(values, &valid, &m, p)
}

/// `dispersion_extended` on one image: valid mask → moments → non-background →
/// erosion → background moments over the wider window → strong mask.
pub fn dispersion_extended_mask(
    values: &[i32],
    width: usize,
    mask: &PixelMask,
    p: &Dispersion,
) -> Vec<bool> {
    let valid = valid_mask(values, mask);
    let m = window_moments(values, &valid, width, p.kernel_size, true);
    let nonbg = dispersion_nonbackground(&valid, &m, p);
    drop(m);
    let background = erode(&valid, &nonbg, width, p.erosion_distance());
    let mb = window_moments(values, &background, width, p.mean_kernel(), false);
    dispersion_extended_strong(values, &valid, &background, &mb, p)
}

#[derive(Clone, Copy, Default)]
struct FloatMoments {
    count: u32,
    sum: f64,
    squares: f64,
}

/// Poisson local threshold on gain/pedestal-corrected values. The caller supplies
/// the trusted mask evaluated on raw values, as for corrected dispersion.
pub fn corrected_poisson_mask(
    values: &[f64],
    valid: &[bool],
    width: usize,
    p: &PoissonLocal,
) -> Vec<bool> {
    let mut table = vec![FloatMoments::default(); values.len()];
    float_summed_area(values, valid, width, &mut table);
    let k2g = p.k2g();
    (0..values.len())
        .map(|i| {
            if !valid[i] || values[i] < f64::from(p.min_count) {
                return false;
            }
            let FloatMoments { count, sum, .. } = float_window(&table, width, i, p.kernel_size);
            let n = f64::from(count);
            let d = values[i] * n - sum;
            count > 0 && count >= p.min_local && d >= 0.0 && d * d >= k2g * (sum * n)
        })
        .collect()
}

/// DIALS' dispersion thresholds on corrected values. The trusted-range mask is
/// supplied by the caller, since dxtbx evaluates it on the raw values.
pub fn corrected_dispersion_mask(
    values: &[f64],
    valid: &[bool],
    width: usize,
    p: &Dispersion,
    extended: bool,
) -> Vec<bool> {
    let mut table = vec![FloatMoments::default(); values.len()];
    float_summed_area(values, valid, width, &mut table);
    let dispersed = |FloatMoments {
                         count,
                         sum,
                         squares,
                     }| {
        count >= p.min_count()
            && sum >= 0.0
            && p.dispersed(count, sum, squares, Dispersion::dispersion_root(count))
    };

    if !extended {
        return (0..values.len())
            .map(|i| {
                if !valid[i] || values[i] <= p.global_threshold {
                    return false;
                }
                let moments = float_window(&table, width, i, p.kernel_size);
                dispersed(moments) && p.above_window(values[i], moments.count, moments.sum)
            })
            .collect();
    }

    let nonbackground = (0..values.len())
        .map(|i| !valid[i] || dispersed(float_window(&table, width, i, p.kernel_size)))
        .collect::<Vec<_>>();
    let background = erode(valid, &nonbackground, width, p.erosion_distance());
    float_summed_area(values, &background, width, &mut table);
    (0..values.len())
        .map(|i| {
            if !valid[i] || background[i] || values[i] <= p.global_threshold {
                return false;
            }
            let FloatMoments { count, sum, .. } = float_window(&table, width, i, p.mean_kernel());
            sum >= 0.0 && p.above_mean(values[i], count, sum)
        })
        .collect()
}

// Match the double-precision row prefix and window subtraction order in DIALS local.h.
fn float_summed_area(values: &[f64], include: &[bool], width: usize, table: &mut [FloatMoments]) {
    for row in (0..values.len()).step_by(width) {
        let mut prefix = FloatMoments::default();
        for i in row..row + width {
            let v = values[i];
            if include[i] && v < f64::from(BIG) {
                prefix.count += 1;
                prefix.sum += v;
                prefix.squares += v * v;
            }
            table[i] = prefix;
            if i >= width {
                let above = table[i - width];
                table[i].count += above.count;
                table[i].sum = above.sum + prefix.sum;
                table[i].squares = above.squares + prefix.squares;
            }
        }
    }
}

fn float_window(
    table: &[FloatMoments],
    width: usize,
    i: usize,
    (kx, ky): (usize, usize),
) -> FloatMoments {
    let (x, y) = (i % width, i / width);
    let (left, top) = (x.checked_sub(kx + 1), y.checked_sub(ky + 1));
    let right = (x + kx).min(width - 1);
    let bottom = (y + ky).min(table.len() / width - 1);
    let at = |x, y| table[y * width + x];
    let left_edge = left.map_or_else(FloatMoments::default, |x| at(x, bottom));
    let top_edge = top.map_or_else(FloatMoments::default, |y| at(right, y));
    let corner = left
        .zip(top)
        .map_or_else(FloatMoments::default, |(x, y)| at(x, y));
    let end = at(right, bottom);
    FloatMoments {
        count: end.count + corner.count - (left_edge.count + top_edge.count),
        sum: (corner.sum - (left_edge.sum + top_edge.sum)) + end.sum,
        squares: (corner.squares - (left_edge.squares + top_edge.squares)) + end.squares,
    }
}

/// 4-connected components of the strong pixels of image `z`, each as its pixels in
/// raster order; spots ordered by their first pixel.
pub fn label_pixels(strong: &[bool], values: &[i32], width: usize, z: u32) -> Vec<Vec<Pixel>> {
    let height = strong.len() / width;
    let mut seen = vec![false; strong.len()];
    let mut spots = Vec::new();
    let mut stack = Vec::new();
    for start in 0..strong.len() {
        if !strong[start] || seen[start] {
            continue;
        }
        let mut pixels = Vec::new();
        seen[start] = true;
        stack.push(start);
        while let Some(i) = stack.pop() {
            pixels.push(i);
            let (x, y) = (i % width, i / width);
            let mut visit = |j: usize| {
                if strong[j] && !seen[j] {
                    seen[j] = true;
                    stack.push(j);
                }
            };
            if x > 0 {
                visit(i - 1);
            }
            if x + 1 < width {
                visit(i + 1);
            }
            if y > 0 {
                visit(i - width);
            }
            if y + 1 < height {
                visit(i + width);
            }
        }
        pixels.sort_unstable();
        spots.push(
            pixels
                .into_iter()
                .map(|i| ((i % width) as u32, (i / width) as u32, z, values[i]))
                .collect(),
        );
    }
    spots
}

/// DIALS' 3D labelling (`PixelListLabeller::labels_3d`): 6-connected components of the
/// strong pixels of consecutive images, given in raster order (by `(z, y, x)`), by
/// union–find; spots numbered, and returned, in order of their first pixel.
pub fn label_3d<T: Copy>(pixels: &[Pixel<T>]) -> Vec<Vec<Pixel<T>>> {
    assert!(pixels.is_sorted_by_key(raster_key));
    let n = pixels.len();
    let mut parent: Vec<usize> = (0..n).collect();
    let find = |parent: &mut Vec<usize>, mut i: usize| {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    };
    let mut join = |a: usize, b: usize| {
        let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
        parent[ra.max(rb)] = ra.min(rb);
    };
    // Neighbours at x + 1, y + 1 and z + 1, found by two cursors that only move forward.
    let (mut i2, mut i3) = (0, 0);
    for i1 in 0..n.saturating_sub(1) {
        let (x, y, z, _) = pixels[i1];
        let key = raster_key;
        if key(&pixels[i1 + 1]) == (z, y, x + 1) {
            join(i1, i1 + 1);
        }
        let below = (z, y + 1, x);
        while key(&pixels[i2]) < below && i2 < n - 1 {
            i2 += 1;
        }
        if key(&pixels[i2]) == below {
            join(i1, i2);
        }
        let next = (z + 1, y, x);
        i3 = i3.max(i2);
        while key(&pixels[i3]) < next && i3 < n - 1 {
            i3 += 1;
        }
        if key(&pixels[i3]) == next {
            join(i1, i3);
        }
    }
    // Roots are each set's lowest element, so numbering in order of roots follows the
    // first pixels.
    let mut label = vec![usize::MAX; n];
    let mut spots: Vec<Vec<Pixel<T>>> = Vec::new();
    for i in 0..n {
        let r = find(&mut parent, i);
        if r == i {
            label[i] = spots.len();
            spots.push(Vec::new());
        } else {
            label[i] = label[r];
        }
        spots[label[i]].push(pixels[i]);
    }
    spots
}

/// The spots `dials.find_spots` reports for labelled pixels: size filtered, measured,
/// then peak–centroid filtered, keeping the order.
pub fn dials_measure<T: Copy + Into<f64>>(
    spots: &[Vec<Pixel<T>>],
    filter: &DialsFilter,
) -> Vec<Measured> {
    spots
        .iter()
        .filter(|p| filter.size_ok(p.len()))
        .map(|p| measure(p))
        .filter(|m| filter.accepts(m))
        .collect()
}

/// The spots `dials.find_spots` reports for one still image's strong mask, in order of
/// their first pixel.
pub fn dials_spots(
    strong: &[bool],
    values: &[i32],
    width: usize,
    z: u32,
    filter: &DialsFilter,
) -> Vec<Measured> {
    dials_measure(&label_pixels(strong, values, width, z), filter)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corrected_poisson_preserves_fractional_values_and_respects_the_raw_mask() {
        let p = PoissonLocal {
            kernel_size: (1, 1),
            ..PoissonLocal::default()
        };
        let mut values = vec![0.99; 25];
        values[12] = 4.1;
        let mut valid = vec![true; 25];
        // Truncating the background to integers would make this peak strong.
        assert!(!corrected_poisson_mask(&values, &valid, 5, &p)[12]);

        values[12] = 6.5;
        let strong = corrected_poisson_mask(&values, &valid, 5, &p);
        assert!(strong[12]);
        assert_eq!(strong.iter().filter(|&&b| b).count(), 1);
        valid[12] = false;
        assert!(
            corrected_poisson_mask(&values, &valid, 5, &p)
                .iter()
                .all(|&b| !b)
        );
    }

    #[test]
    fn corrected_dispersion_preserves_fractional_values_and_respects_the_raw_mask() {
        let p = Dispersion {
            kernel_size: (1, 1),
            global_threshold: 10.25,
            ..Dispersion::default()
        };
        let mut values = vec![0.25; 25];
        values[12] = 10.5;
        let mut valid = vec![true; 25];
        for extended in [false, true] {
            let strong = corrected_dispersion_mask(&values, &valid, 5, &p, extended);
            assert!(strong[12]);
            assert_eq!(strong.iter().filter(|&&b| b).count(), 1);
        }
        valid[12] = false;
        for extended in [false, true] {
            let strong = corrected_dispersion_mask(&values, &valid, 5, &p, extended);
            assert!(strong.iter().all(|&b| !b));
        }
    }

    /// Brute-force window moments, to check the summed-area tables.
    fn brute_moments(
        values: &[i32],
        include: &[bool],
        width: usize,
        (kx, ky): (usize, usize),
    ) -> Moments {
        let height = values.len() / width;
        let mut m = Moments::default();
        for y in 0..height {
            for x in 0..width {
                let (mut n, mut s, mut q) = (0u32, 0i64, 0i64);
                for yy in y.saturating_sub(ky)..(y + ky + 1).min(height) {
                    for xx in x.saturating_sub(kx)..(x + kx + 1).min(width) {
                        let i = yy * width + xx;
                        if include[i] && values[i] < BIG {
                            let v = i64::from(values[i]);
                            n += 1;
                            s += v;
                            q += v * v;
                        }
                    }
                }
                m.n.push(n);
                m.x.push(s);
                m.y.push(q);
            }
        }
        m
    }

    /// Small deterministic pseudo-random generator for test images.
    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *seed >> 33
    }

    #[test]
    fn window_moments_match_brute_force() {
        let (w, h) = (23, 17);
        let mut seed = 1;
        let values: Vec<i32> = (0..w * h)
            .map(|i| match i % 37 {
                0 => BIG + 5,
                1 => -1,
                5 => BIG - 1,
                _ => (lcg(&mut seed) % 20) as i32,
            })
            .collect();
        let include: Vec<bool> = (0..w * h)
            .map(|_| !lcg(&mut seed).is_multiple_of(7))
            .collect();
        for k in [(1, 1), (3, 3), (5, 2), (2, 6), (30, 30)] {
            assert_eq!(
                window_moments(&values, &include, w, k, true),
                brute_moments(&values, &include, w, k),
                "kernel {k:?}"
            );
            let m = window_moments(&values, &include, w, k, false);
            assert!(m.y.is_empty());
        }
    }

    #[test]
    fn erosion_keeps_only_deep_nonbackground() {
        // A 7×7 block of non-background in a 15×15 image: with distance 3, only its
        // central 3×3 is more than 2 pixels from background.
        let w = 15;
        let mut nonbg = vec![false; w * w];
        for y in 4..11 {
            for x in 4..11 {
                nonbg[y * w + x] = true;
            }
        }
        let valid = vec![true; w * w];
        let bg = erode(&valid, &nonbg, w, 3);
        let core: Vec<usize> = (0..w * w).filter(|&i| !bg[i]).collect();
        let want: Vec<usize> = (6..9)
            .flat_map(|y| (6..9).map(move |x| y * w + x))
            .collect();
        assert_eq!(core, want);
        // Outside the image is not background: a block in the corner keeps a larger core.
        let mut nonbg = vec![false; w * w];
        for y in 0..5 {
            for x in 0..5 {
                nonbg[y * w + x] = true;
            }
        }
        let bg = erode(&valid, &nonbg, w, 3);
        assert_eq!((0..w * w).filter(|&i| !bg[i]).count(), 9);
        // Invalid pixels are never background.
        let mut valid = vec![true; w * w];
        valid[0] = false;
        assert!(!erode(&valid, &nonbg, w, 3)[0]);
    }

    #[test]
    fn dispersion_algorithms_find_a_peak() {
        let w = 31;
        let mut seed = 7;
        let mut v: Vec<i32> = (0..w * w).map(|_| (lcg(&mut seed) % 3) as i32).collect();
        for (dy, dx, a) in [
            (0, 0, 200),
            (0, 1, 120),
            (1, 0, 120),
            (1, 1, 80),
            (-1, 0, 60),
        ] {
            v[(15 + dy) as usize * w + (15 + dx) as usize] = a;
        }
        let mask = PixelMask {
            static_mask: None,
            trusted_range: (0.0, 1e6),
        };
        let p = Dispersion::default();
        for strong in [
            dispersion_mask(&v, w, &mask, &p),
            dispersion_extended_mask(&v, w, &mask, &p),
        ] {
            assert!(strong[15 * w + 15] && strong[15 * w + 16] && strong[16 * w + 15]);
            let n = strong.iter().filter(|&&s| s).count();
            assert!((4..=8).contains(&n), "{n} strong pixels");
        }
    }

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

    /// On one image, DIALS' 3D labelling of the strong pixels is the 2D labelling.
    #[test]
    fn label_3d_on_one_image_is_2d() {
        let (w, h) = (31, 27);
        let mut state = 99u64;
        for density in [20, 45, 60] {
            let strong: Vec<bool> = (0..w * h)
                .map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (state >> 33) % 100 < density
                })
                .collect();
            let values: Vec<i32> = (0..w * h).map(|i| (i % 17) as i32).collect();
            let spots = label_pixels(&strong, &values, w, 4);
            let pixels: Vec<Pixel> = spots.iter().flatten().copied().collect::<Vec<_>>();
            let mut sorted = pixels.clone();
            sorted.sort_unstable_by_key(raster_key);
            assert_eq!(label_3d(&sorted), spots);
        }
    }
}
