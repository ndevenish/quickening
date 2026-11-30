//! Fused CPU kernels (docs/spotfinding.md §3.1): one band-streaming pass per image that
//! thresholds and labels while rows are in cache. Each must match its staged reference
//! ([`crate::reference`]) bit for bit.
//!
//! The window sums are sliding: per-column sums over a ring of `2·ky + 1` rows (add the
//! incoming row, subtract the outgoing one), then a horizontal running sum. With
//! integer counts this equals the reference's direct box sums exactly.
//!
//! Each row goes through simple whole-row passes (ingest, column update, window, strong
//! test) written to auto-vectorise, then the labeller, which only visits strong pixels.
//! Each pass is compiled per SIMD level and dispatched at run time
//! ([`quicken_accel::multiversion!`]).
//! The passes are `#[inline(never)]`: inlined into one loop they vectorise worse and the
//! kernel takes twice as long (M3 Pro, 2026-11-27).
//! Stored values are mapped by a [`Classifier`] (comparisons) where the value map
//! allows, else by calling the map per pixel.

mod corrected_extended;
pub use corrected_extended::corrected_extended_components;
mod poisson_components;
pub use poisson_components::poisson_components;
pub mod dispersion;

/// The row passes of the fused kernels, public only for the `criterion` benches
/// (`benches/kernels.rs`); not a stable API.
#[doc(hidden)]
pub mod passes {
    pub use super::dispersion::{
        Moments, Sum, and_along, narrow_sums, nonbackground_row,
        strong_row as dispersion_strong_row,
    };
    pub use super::{column_update, ingest_row, strong_row, window};
}

use crate::label::RowLabeller;
use crate::values::{Classifier, Pixel};
use crate::{BIG, ImageSpots, PixelMask, PoissonLocal};

/// Reusable buffers for [`poisson_local`] (no allocation per image once warm).
#[derive(Debug, Default)]
pub struct Scratch {
    /// Ring of ingested rows: dxtbx values and usability (0/1).
    values: Vec<i32>,
    valid: Vec<u8>,
    /// Column sums, padded by the half-width on both sides.
    col_n: Vec<u32>,
    col_s: Vec<i32>,
    /// Window sums of the current row.
    win_n: Vec<u32>,
    win_s: Vec<i32>,
    /// Partial window sums ([`window`]).
    pow_n: [Vec<u32>; 3],
    pow_s: [Vec<i32>; 3],
    strong: Vec<u8>,
    labeller: RowLabeller,
    /// When `Some`, [`poisson_local`] fills it with the raster indices (`y·width + x`)
    /// of the image's strong pixels, in order; `None` (the default) records nothing.
    pub strong_pixels: Option<Vec<u32>>,
}

/// Whether [`ingest_row`] takes runs of in-interval pixels without testing the special
/// values. x86-64 only: measured on Broadwell (2026-11-28); not yet on aarch64.
const INGEST_RUNS: bool = cfg!(target_arch = "x86_64");

/// How stored pixels become values: the general map, or a [`Classifier`] for it.
#[derive(Debug, Clone, Copy)]
pub enum Values<'a, F> {
    Map(F),
    Classified(&'a Classifier),
}

quicken_accel::multiversion! {
    /// Ingest one row: values and usability (static mask and trusted range). Returns the
    /// number of usable pixels.
    #[inline(never)]
    pub fn ingest_row[T: Pixel, F: Fn(T) -> i32](
        row: &[T],
        static_mask: Option<&[bool]>,
        values: &Values<F>,
        trusted: (f64, f64),
        out_v: &mut [i32],
        out_ok: &mut [u8],
    ) -> usize {
        // One length for every slice, so the loops carry no bounds checks.
        let len = row.len();
        let (out_v, out_ok) = (&mut out_v[..len], &mut out_ok[..len]);
        match values {
            Values::Map(f) => {
                for x in 0..len {
                    let v = f(row[x]);
                    let fv = f64::from(v);
                    out_v[x] = v;
                    out_ok[x] = u8::from(trusted.0 <= fv && fv <= trusted.1);
                }
            }
            Values::Classified(c) => {
                let (lo, span, empty) = (c.lo, c.hi.wrapping_sub(c.lo), c.lo > c.hi);
                // Classify the pixels `range` one by one.
                #[inline(always)]
                fn each<T: Pixel>(
                    row: &[T],
                    range: std::ops::Range<usize>,
                    c: &Classifier,
                    out_v: &mut [i32],
                    out_ok: &mut [u8],
                ) {
                    let (lo, span) = (c.lo, c.hi.wrapping_sub(c.lo));
                    let (empty, specials) = (c.lo > c.hi, c.specials);
                    let (row, out_v, out_ok) = (
                        &row[range.clone()],
                        &mut out_v[range.clone()],
                        &mut out_ok[range],
                    );
                    for x in 0..row.len() {
                        let r = row[x].get();
                        let mut v = r as i32;
                        let mut ok = !empty & (r.wrapping_sub(lo) <= span);
                        // All slots: unused ones repeat a real entry, so the loop has a
                        // fixed length and vectorises.
                        for &(sr, sv) in &specials {
                            let hit = r == sr;
                            v = if hit { sv } else { v };
                            ok |= hit;
                        }
                        out_v[x] = v;
                        out_ok[x] = u8::from(ok);
                    }
                }
                if INGEST_RUNS && !empty {
                    // Runs of pixels all inside the interval are their own values and
                    // usable: no special value lies inside it.
                    const RUN: usize = 16;
                    let mut x = 0;
                    while x + RUN <= len {
                        let (r, v, o) = (
                            &row[x..x + RUN],
                            &mut out_v[x..x + RUN],
                            &mut out_ok[x..x + RUN],
                        );
                        let r: [u32; RUN] = std::array::from_fn(|i| r[i].get());
                        // Branch-free (no early exit), so it vectorises.
                        let inside = r
                            .iter()
                            .fold(true, |a, &r| a & (r.wrapping_sub(lo) <= span));
                        if inside {
                            for i in 0..RUN {
                                v[i] = r[i] as i32;
                                o[i] = 1;
                            }
                        } else {
                            each(row, x..x + RUN, c, out_v, out_ok);
                        }
                        x += RUN;
                    }
                    each(row, x..len, c, out_v, out_ok);
                } else {
                    each(row, 0..len, c, out_v, out_ok);
                }
            }
        }
        if let Some(m) = static_mask {
            for (o, &m) in out_ok.iter_mut().zip(m) {
                *o &= u8::from(m);
            }
        }
        // Summed in u32 lanes (u64 lanes are half as wide); a row has < 2³² pixels.
        out_ok.iter().map(|&o| u32::from(o)).sum::<u32>() as usize
    }
}

quicken_accel::multiversion! {
    /// Add (`sign = 1`) or remove (`sign = −1`) a row's summed pixels (usable and below
    /// [`BIG`]) to the column sums.
    #[inline(never)]
    pub fn column_update(
        values: &[i32],
        ok: &[u8],
        col_n: &mut [u32],
        col_s: &mut [i32],
        add: bool,
    ) {
        let len = values.len();
        let (ok, col_n, col_s) = (&ok[..len], &mut col_n[..len], &mut col_s[..len]);
        for x in 0..len {
            let v = values[x];
            let summed = (ok[x] != 0) & (v < BIG);
            let (dn, ds) = (u32::from(summed), if summed { v } else { 0 });
            if add {
                col_n[x] += dn;
                col_s[x] += ds;
            } else {
                col_n[x] -= dn;
                col_s[x] -= ds;
            }
        }
    }
}

quicken_accel::multiversion! {
    /// `out[x] = Σ col[x .. x + 2k]` over a column array padded by `k` on both sides. On
    /// x86-64 summed directly for the common widths ([`dispersion::sum_windows`]); else by
    /// doubling: sums of 2, 4 and 8 neighbours (`pow`, reused), then one term per set bit of
    /// `2k + 1`. Every pass is a plain vector add; a running sum would be a serial chain.
    #[inline(never)]
    pub fn window[S: Copy + Default + std::ops::Add<Output = S> + std::ops::AddAssign](
        col: &[S],
        k: usize,
        pow: &mut [Vec<S>; 3],
        out: &mut [S],
    ) {
        let w = 2 * k + 1;
        let len = col.len();
        debug_assert!(w < 16 && len == out.len() + 2 * k);
        if dispersion::DIRECT_WINDOWS && dispersion::direct_width(w) {
            return dispersion::sum_windows(col, w, out);
        }
        // pow[0][i] = Σ col[i .. i+2], pow[1] of 4, pow[2] of 8.
        let mut span = 1;
        for level in 0..3 {
            if 2 * span > w {
                break;
            }
            let (done, rest) = pow.split_at_mut(level);
            let src: &[S] = if level == 0 { col } else { &done[level - 1] };
            let dst = &mut rest[0];
            let n = len + 1 - 2 * span;
            dst.resize(n, S::default());
            for i in 0..n {
                dst[i] = src[i] + src[i + span];
            }
            span *= 2;
        }
        // Terms from the highest bit down.
        let mut offset = 0;
        let mut first = true;
        for level in (0..4).rev() {
            let size = 1 << level;
            if w & size == 0 {
                continue;
            }
            let src: &[S] = if level == 0 { col } else { &pow[level - 1] };
            let src = &src[offset..offset + out.len()];
            if first {
                out.copy_from_slice(src);
                first = false;
            } else {
                for (o, &v) in out.iter_mut().zip(src) {
                    *o += v;
                }
            }
            offset += size;
        }
    }
}

quicken_accel::multiversion! {
    /// The strong test for one row (branchless; the same expression as
    /// [`PoissonLocal::is_strong`], in `f64` where every intermediate is exact up to the
    /// final products). Returns the number of strong pixels.
    #[inline(never)]
    pub fn strong_row(
        values: &[i32],
        ok: &[u8],
        n: &[u32],
        s: &[i32],
        p: &PoissonLocal,
        k2g: f64,
        out: &mut [u8],
    ) -> usize {
        let len = values.len();
        let (ok, n, s, out) = (&ok[..len], &n[..len], &s[..len], &mut out[..len]);
        let (min_local, min_count) = (p.min_local, p.min_count);
        for x in 0..len {
            let (v, nn, ss) = (values[x], n[x], s[x]);
            let (vf, nf, sf) = (f64::from(v), f64::from(nn), f64::from(ss));
            // v·n − s is exact in f64 (|v·n| < 2³⁹), so this equals the i64 difference.
            let d = vf * nf - sf;
            let strong = (ok[x] != 0)
                & (nn >= min_local)
                & (v >= min_count)
                & (d >= 0.0)
                & (d * d >= k2g * (sf * nf));
            out[x] = u8::from(strong);
        }
        out.iter().map(|&o| usize::from(o)).sum()
    }
}

/// `poisson_local` on one image of stored pixels `raw` (row-major, `width` wide), with
/// `values` giving their dxtbx values. Same result as [`crate::reference::poisson_local`]
/// on the mapped values.
pub fn poisson_local<T: Pixel, F: Fn(T) -> i32>(
    raw: &[T],
    width: usize,
    values: Values<F>,
    mask: &PixelMask,
    p: &PoissonLocal,
    scratch: &mut Scratch,
) -> ImageSpots {
    let height = raw.len() / width;
    let (kx, ky) = p.kernel_size;
    let ring = 2 * ky + 1;
    let k2g = p.k2g();
    let Scratch {
        values: ring_v,
        valid: ring_ok,
        col_n,
        col_s,
        win_n,
        win_s,
        pow_n,
        pow_s,
        strong,
        labeller,
        strong_pixels,
    } = scratch;
    if let Some(v) = strong_pixels.as_mut() {
        v.clear();
    }
    ring_v.resize(ring * width, 0);
    ring_ok.resize(ring * width, 0);
    col_n.clear();
    col_n.resize(width + 2 * kx, 0);
    col_s.clear();
    col_s.resize(width + 2 * kx, 0);
    win_n.resize(width, 0);
    win_s.resize(width, 0);
    strong.resize(width, 0);
    labeller.reset(width);

    let slot = |y: usize| (y % ring) * width..(y % ring + 1) * width;
    let cols = kx..kx + width;
    let mut n_valid = 0usize;
    let mut n_strong = 0usize;
    let mut next_in = 0usize;
    for yo in 0..height {
        // Drop the row leaving the window, before its ring slot is reused.
        if yo > ky {
            let r = slot(yo - ky - 1);
            column_update(
                &ring_v[r.clone()],
                &ring_ok[r],
                &mut col_n[cols.clone()],
                &mut col_s[cols.clone()],
                false,
            );
        }
        // Add rows up to yo + ky.
        while next_in < height && next_in <= yo + ky {
            let r = slot(next_in);
            let px = next_in * width..(next_in + 1) * width;
            n_valid += ingest_row(
                &raw[px.clone()],
                mask.static_mask.map(|m| &m[px]),
                &values,
                mask.trusted_range,
                &mut ring_v[r.clone()],
                &mut ring_ok[r.clone()],
            );
            column_update(
                &ring_v[r.clone()],
                &ring_ok[r],
                &mut col_n[cols.clone()],
                &mut col_s[cols.clone()],
                true,
            );
            next_in += 1;
        }
        window(col_n, kx, pow_n, win_n);
        window(col_s, kx, pow_s, win_s);
        let r = slot(yo);
        let row_v = &ring_v[r.clone()];
        let n = strong_row(row_v, &ring_ok[r], win_n, win_s, p, k2g, strong);
        n_strong += n;
        if n > 0
            && let Some(v) = strong_pixels.as_mut()
        {
            let base = (yo * width) as u32;
            v.extend(
                (0..width)
                    .filter(|&x| strong[x] != 0)
                    .map(|x| base + x as u32),
            );
        }
        labeller.push_row_flags(strong, |x| row_v[x]);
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
        let got = poisson_local(&f, w, Values::Map(map), &mask, p, &mut scratch);
        assert_eq!(got, want, "{w}×{h} seed {seed} {p:?}");
        // Reusing the scratch for another image gives the same result again.
        let again = poisson_local(&f, w, Values::Map(map), &mask, p, &mut scratch);
        assert_eq!(again, want);
        // Recording the strong pixels gives the reference's strong mask, and leaves the
        // result unchanged.
        let valid = reference::valid_mask(&values, &mask);
        let (n, s) = reference::window_sums(&values, &valid, w, p.kernel_size);
        let strong: Vec<u32> = reference::poisson_strong(&values, &valid, &n, &s, p)
            .iter()
            .enumerate()
            .filter_map(|(i, &b)| b.then_some(i as u32))
            .collect();
        scratch.strong_pixels = Some(vec![7]); // stale content is cleared
        let recorded = poisson_local(&f, w, Values::Map(map), &mask, p, &mut scratch);
        assert_eq!(recorded, want);
        assert_eq!(scratch.strong_pixels.as_deref(), Some(&strong[..]));
        scratch.strong_pixels = None;
        // Through a classifier of the map.
        let c = Classifier::new(|r| map(r as u16), u16::MAX.into(), mask.trusted_range)
            .expect("the map has the classifier shape");
        let got = poisson_local(
            &f,
            w,
            Values::<fn(u16) -> i32>::Classified(&c),
            &mask,
            p,
            &mut scratch,
        );
        assert_eq!(got, want, "classified {w}×{h} seed {seed} {p:?}");
    }

    /// Classified ingest equals ingest through the map: special values, pixels outside
    /// the trusted range, runs of usable pixels and ragged row ends.
    #[test]
    fn ingest_classified_matches_map() {
        // 65535 → −1, 65534 → −2 (sentinels), others themselves; trusted [−2, 60000].
        fn map(r: u16) -> i32 {
            match r {
                65535 => -1,
                65534 => -2,
                r => i32::from(r),
            }
        }
        let trusted = (-2.0, 60000.0);
        let c = Classifier::new(|r| map(r as u16), u16::MAX.into(), trusted).unwrap();
        assert_eq!(c.n_specials, 2);
        let mut r = rng(3);
        for len in [1, 15, 16, 17, 100, 1000, 4148] {
            for odd in [0, 2, 50] {
                let row: Vec<u16> = (0..len)
                    .map(|_| match r() % 100 {
                        k if k < odd / 2 => [65535, 65534, 60001, 65000][r() as usize % 4],
                        k if k < odd => 60000,
                        _ => (r() % 200) as u16,
                    })
                    .collect();
                let (mut v1, mut o1) = (vec![0; len], vec![0; len]);
                let (mut v2, mut o2) = (vec![0; len], vec![0; len]);
                let n1 = ingest_row(&row, None, &Values::Map(map), trusted, &mut v1, &mut o1);
                let n2 = ingest_row(
                    &row,
                    None,
                    &Values::<fn(u16) -> i32>::Classified(&c),
                    trusted,
                    &mut v2,
                    &mut o2,
                );
                assert_eq!((n1, &o1), (n2, &o2), "len {len} odd {odd}");
                for x in 0..len {
                    if o1[x] != 0 {
                        assert_eq!(v1[x], v2[x], "len {len} odd {odd} x {x}");
                    }
                }
            }
        }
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

    /// u32 data whose trusted range admits the −1 sentinels (albion): negative values
    /// are usable and summed.
    #[test]
    fn negative_usable_values() {
        let (w, h) = (53, 41);
        let mut r = rng(17);
        let mut f: Vec<u32> = frame(w, h, 17).iter().map(|&v| u32::from(v)).collect();
        for v in f.iter_mut() {
            match r() % 40 {
                0 => *v = 0x7FFF_FFFF, // bit-depth 32 sentinel → −1
                1 => *v = u32::MAX,    // wraps to −1
                2 => *v = 0x7FFF_FFFE, // → −2, untrusted
                _ => {}
            }
        }
        let map = |r: u32| -> i32 {
            let v = r as i32;
            match v {
                0x7FFF_FFFF => -1,
                0x7FFF_FFFE => -2,
                _ => v,
            }
        };
        let mask = PixelMask {
            static_mask: None,
            trusted_range: (-1.0, 50649.0),
        };
        let values: Vec<i32> = f.iter().map(|&v| map(v)).collect();
        for p in [
            PoissonLocal::default(),
            PoissonLocal {
                min_count: -1,
                ..Default::default()
            },
        ] {
            let want = reference::poisson_local(&values, w, &mask, &p);
            let mut scratch = Scratch::default();
            assert_eq!(
                poisson_local(&f, w, Values::Map(map), &mask, &p, &mut scratch),
                want
            );
            let c = Classifier::new(map, u32::MAX, mask.trusted_range).unwrap();
            assert_eq!(c.n_specials, 2);
            let got = poisson_local(
                &f,
                w,
                Values::<fn(u32) -> i32>::Classified(&c),
                &mask,
                &p,
                &mut scratch,
            );
            assert_eq!(got, want);
        }
    }
}
