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

#[derive(Clone, Copy, Default)]
struct Moments {
    mean: Mean,
    squares: f64,
}

impl Moments {
    fn add(a: Self, b: Self) -> Self {
        Self {
            mean: Mean::add(a.mean, b.mean),
            squares: a.squares + b.squares,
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
    let (kx, ky) = p.kernel_size;
    let erosion = p.erosion_distance() - 1;
    let (mx, my) = p.mean_kernel();
    let value_rows = 1 + ky + erosion + my;
    let mean_rows = my + 1;
    let mut values = vec![(0.0, false); width * value_rows];
    let mut background = vec![false; width * mean_rows];
    let mut moments = Rows::new(width, ky);
    let mut erosion_counts = Rows::new(width, erosion);
    let mut means = Rows::new(width, my);
    let mut components = Components::default();
    let min_count = p.min_count();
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
                    moments.write(
                        raw_y,
                        values[row..row + width].iter().map(|&(v, valid)| {
                            if valid && v < f64::from(BIG) {
                                Moments {
                                    mean: Mean { count: 1, sum: v },
                                    squares: v * v,
                                }
                            } else {
                                Moments::default()
                            }
                        }),
                        Moments::add,
                    );
                    raw_y += 1;
                }
                let (top, bottom) = moments.window_rows(variance_y, ky, height);
                let row = variance_y % value_rows * width;
                erosion_counts.write(
                    variance_y,
                    (0..width).map(|x| {
                        if !values[row + x].1 {
                            return 0;
                        }
                        let (l, r) = (x.saturating_sub(kx), (x + kx + 1).min(width));
                        let mean =
                            Mean::window(top[l].mean, bottom[l].mean, top[r].mean, bottom[r].mean);
                        let squares = (top[l].squares - (bottom[l].squares + top[r].squares))
                            + bottom[r].squares;
                        u32::from(
                            !(mean.count >= min_count
                                && mean.sum >= 0.0
                                && p.dispersed(
                                    mean.count,
                                    mean.sum,
                                    squares,
                                    roots[mean.count as usize],
                                )),
                        )
                    }),
                    |a, b| a + b,
                );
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
        for (height, width) in [(1, 9), (7, 3), (31, 37)] {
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
