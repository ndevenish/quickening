//! Fused CPU kernels (docs/spotfinding.md §3.1): one band-streaming pass per image that
//! thresholds and labels while rows are in cache. Each must match its staged reference
//! ([`crate::reference`]) bit for bit.
//!
//! The window sums are sliding: per-column sums over a ring of `2·ky + 1` rows (add the
//! incoming row, subtract the outgoing one), then a horizontal running sum. With
//! integer counts this equals the reference's direct box sums exactly.

use crate::label::RowLabeller;
use crate::{BIG, ImageSpots, PixelMask, PoissonLocal};

/// Reusable buffers for [`poisson_local`] (no allocation per image once warm).
#[derive(Debug, Default)]
pub struct Scratch {
    /// Ring of decoded rows: dxtbx values and usability.
    values: Vec<i32>,
    valid: Vec<bool>,
    col_n: Vec<u32>,
    col_s: Vec<u32>,
    strong: Vec<bool>,
    labeller: RowLabeller,
}

/// `poisson_local` on one image of stored pixels `raw` (row-major, `width` wide), with
/// `value` mapping a stored pixel to its dxtbx value. Same result as
/// [`crate::reference::poisson_local`] on the mapped values.
pub fn poisson_local<T: Copy>(
    raw: &[T],
    width: usize,
    value: impl Fn(T) -> i32,
    mask: &PixelMask,
    p: &PoissonLocal,
    scratch: &mut Scratch,
) -> ImageSpots {
    let height = raw.len() / width;
    let (kx, ky) = p.kernel_size;
    let ring = 2 * ky + 1;
    let k2g = p.k2g();
    let Scratch {
        values,
        valid,
        col_n,
        col_s,
        strong,
        labeller,
    } = scratch;
    values.resize(ring * width, 0);
    valid.resize(ring * width, false);
    col_n.clear();
    col_n.resize(width, 0);
    col_s.clear();
    col_s.resize(width, 0);
    strong.resize(width, false);
    labeller.reset(width);

    let mut n_valid = 0usize;
    let mut n_strong = 0usize;
    let mut next_in = 0usize;
    for yo in 0..height {
        // Drop the row leaving the window, before its ring slot is reused.
        if yo > ky {
            let r = (yo - ky - 1) % ring * width;
            for x in 0..width {
                let v = values[r + x];
                if valid[r + x] && v < BIG {
                    col_n[x] -= 1;
                    col_s[x] -= v as u32;
                }
            }
        }
        // Add rows up to yo + ky.
        while next_in < height && next_in <= yo + ky {
            let r = next_in % ring * width;
            let row = &raw[next_in * width..(next_in + 1) * width];
            for x in 0..width {
                let v = value(row[x]);
                let ok = mask.valid(next_in * width + x, v);
                values[r + x] = v;
                valid[r + x] = ok;
                if ok {
                    n_valid += 1;
                    if v < BIG {
                        col_n[x] += 1;
                        col_s[x] += v as u32;
                    }
                }
            }
            next_in += 1;
        }
        // Horizontal running sums for row yo, and the strong test.
        let r = yo % ring * width;
        let (mut hn, mut hs) = (0u32, 0u32);
        for x in 0..kx.min(width) {
            hn += col_n[x];
            hs += col_s[x];
        }
        for x in 0..width {
            if x + kx < width {
                hn += col_n[x + kx];
                hs += col_s[x + kx];
            }
            if x > kx {
                hn -= col_n[x - kx - 1];
                hs -= col_s[x - kx - 1];
            }
            let s = valid[r + x] && p.is_strong(k2g, values[r + x], hn, hs);
            strong[x] = s;
            n_strong += usize::from(s);
        }
        let row_values = &values[r..r + width];
        labeller.push_row(strong, |x| row_values[x]);
    }
    ImageSpots {
        spots: labeller.finish(),
        n_strong,
        n_valid,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference;

    fn rng(seed: u64) -> impl FnMut() -> u32 {
        let mut s = seed;
        move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) as u32
        }
    }

    /// A low-background frame with spots, gaps (u16 max), hot pixels and huge values.
    fn frame(w: usize, h: usize, seed: u64) -> Vec<u16> {
        let mut r = rng(seed);
        let mut f: Vec<u16> = (0..w * h).map(|_| (r() % 4) as u16).collect();
        for _ in 0..(w * h / 40) {
            let (x, y) = (r() as usize % w, r() as usize % h);
            let peak = 5 + r() % 400;
            for (dx, dy, d) in [(0, 0, 1), (1, 0, 2), (0, 1, 2), (1, 1, 3)] {
                if x + dx < w && y + dy < h {
                    f[(y + dy) * w + x + dx] += (peak / d) as u16;
                }
            }
        }
        for x in 0..w {
            f[(h / 3) * w + x] = u16::MAX; // a module gap row
        }
        for _ in 0..5 {
            let i = r() as usize % (w * h);
            f[i] = 60000;
        }
        f
    }

    fn map(v: u16) -> i32 {
        if v == u16::MAX { -1 } else { i32::from(v) }
    }

    fn check(w: usize, h: usize, seed: u64, p: &PoissonLocal, with_static: bool) {
        let f = frame(w, h, seed);
        let mut r = rng(seed ^ 7);
        let sm: Vec<bool> = (0..w * h).map(|_| !r().is_multiple_of(50)).collect();
        let mask = PixelMask {
            static_mask: with_static.then_some(&sm[..]),
            trusted_range: (0.0, 50000.0),
        };
        let values: Vec<i32> = f.iter().map(|&v| map(v)).collect();
        let want = reference::poisson_local(&values, w, &mask, p);
        let mut scratch = Scratch::default();
        let got = poisson_local(&f, w, map, &mask, p, &mut scratch);
        assert_eq!(got, want, "{w}×{h} seed {seed} {p:?}");
        // Reusing the scratch for another image gives the same result again.
        let again = poisson_local(&f, w, map, &mask, p, &mut scratch);
        assert_eq!(again, want);
    }

    #[test]
    fn matches_reference() {
        let p = PoissonLocal::default();
        for (w, h, seed) in [(64, 48, 1), (37, 29, 2), (5, 70, 3), (90, 4, 4), (1, 9, 5)] {
            check(w, h, seed, &p, true);
            check(w, h, seed, &p, false);
        }
        assert!(
            reference::poisson_local(
                &frame(64, 48, 1).iter().map(|&v| map(v)).collect::<Vec<_>>(),
                64,
                &PixelMask {
                    static_mask: None,
                    trusted_range: (0.0, 50000.0)
                },
                &p
            )
            .spots
            .len()
                > 10
        );
    }

    #[test]
    fn matches_reference_other_parameters() {
        for kernel_size in [(0, 0), (1, 2), (5, 5), (2, 0)] {
            for (sigma_strong, gain, min_count) in [(3.0, 1.0, 2), (2.0, 1.7, 1), (6.0, 0.5, 0)] {
                let p = PoissonLocal {
                    kernel_size,
                    sigma_strong,
                    gain,
                    min_count,
                    ..Default::default()
                };
                check(41, 33, 11, &p, true);
            }
        }
    }
}
