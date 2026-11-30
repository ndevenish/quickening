//! Row-streamed Poisson threshold for find_spots, retaining component pixels.

use crate::measure::Pixel;
use crate::{BIG, PixelMask, PoissonLocal};

#[derive(Clone, Copy, Default)]
struct Prefix {
    count: u32,
    sum: f64,
}

pub(super) type LabelledPixels = (Vec<Vec<Pixel<f32>>>, usize);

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
    let min_value = f64::from(p.min_count);
    let k2g = p.k2g();
    let corrected = |raw: i32| (f64::from(raw) - pedestal) / gain;
    let mut labels = Components::default();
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
        let top = y.saturating_sub(ky) % rows * stride;
        let bottom = (bottom + 1) % rows * stride;
        labels.start_row();
        let candidate = y % candidate_rows * width;
        for x in 0..width {
            let v = candidates[candidate + x];
            if v < min_value {
                continue;
            }
            let left = x.saturating_sub(kx);
            let right = (x + kx + 1).min(width);
            let (corner, left_edge) = (prefixes[top + left], prefixes[bottom + left]);
            let (top_edge, end) = (prefixes[top + right], prefixes[bottom + right]);
            let count = end.count + corner.count - (left_edge.count + top_edge.count);
            let sum = (corner.sum - (left_edge.sum + top_edge.sum)) + end.sum;
            let n = f64::from(count);
            let d = v * n - sum;
            if count > 0 && count >= p.min_local && d >= 0.0 && d * d >= k2g * (sum * n) {
                labels.push((x as u32, y as u32, z, v as f32));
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
}
