//! Fused `dispersion` and `dispersion_extended` (docs/spotfinding.md §1 step 2): one
//! band-streaming pass per image, bit-identical to [`crate::reference::dispersion_mask`]
//! and [`crate::reference::dispersion_extended_mask`].
//!
//! `dispersion` is one windowed stage: column sums of the count, Σv and Σv² over a ring
//! of rows, a horizontal window, then the strong test of [`Dispersion`]. The extended
//! algorithm chains three stages, each a few rows behind the one before:
//!
//! - **A**, row `a`: moments over the `kernel_size` window → non-background flags;
//! - **B**, row `b = a − r` (`r = erosion_distance − 1`): the erosion. A non-background
//!   pixel is *core* when every pixel of its `(2r+1)²` window (clipped to the image) is
//!   non-background: an AND along each row, then down the columns, on byte flags. The
//!   background mask is valid ∧ ¬core;
//! - **C**, row `c = b − ky − 2`: count and Σv of the background over the widened mean
//!   window → the strong test, evaluated only where it can pass (valid core pixels,
//!   which are few).
//!
//! Only `O(width × rows)` is held: rings of rows and per-stage column sums. Column sums
//! slide (add the row entering and subtract the row leaving in one pass), and the
//! horizontal windows are running sums. Every row pass re-slices its inputs to one
//! length, so the loops carry no bounds checks and vectorise.
//! The sums are exact integers and the tests are the shared [`Dispersion`] methods, so
//! the result equals the staged reference exactly. Σv is `i32` where it cannot overflow
//! ([`narrow_sums`]), else `i64`; Σv² is always `i64`. The strong pixels are returned as a
//! list in raster order, ready for labelling.

use std::ops::Range;

use super::{Values, ingest_row};
use crate::measure::Pixel as SpotPixel;
use crate::values::Pixel;
use crate::{BIG, Dispersion, PixelMask};

/// Whether Σv fits `i32` for windows of `pixels` pixels when the values summed are at
/// least `lo` (the trusted range's lower bound). Summed values are below [`BIG`] = 2²⁴,
/// so with `lo ≥ −2²⁴` and at most 127 pixels (a column sum plus the row entering it is
/// at most 128) every partial sum lies in `[−2³¹, 2³¹)`.
pub fn narrow_sums(pixels: usize, lo: f64) -> bool {
    pixels <= 127 && lo >= -f64::from(BIG)
}

/// The type of the Σv sums: `i32` ([`narrow_sums`]) or `i64`.
pub trait Sum:
    Copy
    + Default
    + PartialOrd
    + From<i32>
    + Into<i64>
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::AddAssign
    + std::ops::SubAssign
    + std::fmt::Debug
{
    /// This type's stage A and C moments in `s`.
    fn moments(s: &mut Sums) -> (&mut Moments<Self>, &mut Moments<Self>);
}

impl Sum for i32 {
    fn moments(s: &mut Sums) -> (&mut Moments<i32>, &mut Moments<i32>) {
        (&mut s.a32, &mut s.c32)
    }
}

impl Sum for i64 {
    fn moments(s: &mut Sums) -> (&mut Moments<i64>, &mut Moments<i64>) {
        (&mut s.a64, &mut s.c64)
    }
}

/// Stage A and C moments of each Σv width.
#[derive(Debug, Default)]
pub struct Sums {
    a32: Moments<i32>,
    c32: Moments<i32>,
    a64: Moments<i64>,
    c64: Moments<i64>,
}

/// Reusable buffers (no allocation per image once warm).
#[derive(Debug, Default)]
pub struct Scratch {
    /// Ring of ingested rows: values and usability (0/1).
    values: Vec<i32>,
    valid: Vec<u8>,
    /// Stage A (column and window sums of the count, Σv and Σv²) and stage C (the
    /// count and Σv of the background over the mean window).
    sums: Sums,
    /// Stage A's per-row strong flags (`dispersion`).
    flag: Vec<u8>,
    /// Ring of non-background rows, and of their AND along the row over `x ± r`.
    nonbg: Vec<u8>,
    row_and: Vec<u8>,
    /// Stage B scratch: the AND down the columns.
    col_and: Vec<u8>,
    /// Ring of background rows (stage B → C).
    background: Vec<u8>,
}

/// Count, Σv and (optionally) Σv² column and window sums of one stage; column sums are
/// padded by the window half-width on both sides.
#[derive(Debug, Default)]
pub struct Moments<S> {
    col_n: Vec<u32>,
    col_x: Vec<S>,
    col_y: Vec<i64>,
    n: Vec<u32>,
    x: Vec<S>,
    y: Vec<i64>,
    /// `roots[n]` = [`Dispersion::dispersion_root`]`(n)` for every count up to the full
    /// window ([`Moments::set_roots`]; the same values, without a root per pixel).
    roots: Vec<f64>,
}

impl<S: Sum> Moments<S> {
    /// Tabulate the dispersion test's roots for windows of up to `pixels` pixels, for
    /// [`nonbackground_row`] on x86-64 (`ROOT_FREE`); without them it takes a root per
    /// pixel.
    pub fn set_roots(&mut self, pixels: u32) {
        let n = pixels as usize + 1;
        if ROOT_FREE && self.roots.len() != n {
            self.roots = (0..n as u32).map(Dispersion::dispersion_root).collect();
        }
    }

    /// The root table, if it covers windows of `pixels` pixels and the level uses it
    /// ([`root_free`]).
    #[inline(always)]
    fn roots_for(&self, pixels: u32) -> Option<&[f64]> {
        (root_free() && self.roots.len() == pixels as usize + 1).then_some(&self.roots[..])
    }

    pub fn reset(&mut self, width: usize, k: usize, squares: bool) {
        self.col_n.clear();
        self.col_x.clear();
        self.col_y.clear();
        self.col_n.resize(width + 2 * k, 0);
        self.col_x.resize(width + 2 * k, S::default());
        self.n.resize(width, 0);
        self.x.resize(width, S::default());
        if squares {
            self.col_y.resize(width + 2 * k, 0);
            self.y.resize(width, 0);
        }
    }

    /// Slide the column sums: add the pixels of row `add` and subtract those of row
    /// `sub` (each `(values, include)`), in one pass. Pixels with `include` set and below
    /// [`BIG`] are summed; Σv² only with `squares`.
    pub fn slide(&mut self, k: usize, add: Option<Row>, sub: Option<Row>, squares: bool) {
        slide(self, k, add, sub, squares)
    }

    /// Horizontal window sums of the column sums: on x86-64 summed directly for the
    /// common widths (`DIRECT_WINDOWS`), else running sums (add the column entering,
    /// subtract the one leaving), the count, Σv and Σv² chains interleaved in one loop.
    /// (Doubling, as in `poisson_local`, measured slower on aarch64: 2026-11-27.)
    pub fn window(&mut self, k: usize, squares: bool) {
        window(self, k, squares)
    }
}

quicken_accel::multiversion! {
    /// [`Moments::slide`].
    #[inline(never)]
    fn slide[S: Sum](
        m: &mut Moments<S>,
        k: usize,
        add: Option<Row>,
        sub: Option<Row>,
        squares: bool,
    ) {
        if add.is_none() && sub.is_none() {
            return;
        }
        let w = m.n.len();
        let (n, x) = (&mut m.col_n[k..k + w], &mut m.col_x[k..k + w]);
        let y: &mut [i64] = if squares {
            &mut m.col_y[k..k + w]
        } else {
            &mut []
        };
        let empty: (&[i32], &[u8]) = (&[], &[]);
        let (av, ai) = add.unwrap_or(empty);
        let (sv, si) = sub.unwrap_or(empty);
        // Contribution of one pixel: (count, v), both 0 unless summed.
        #[inline(always)]
        fn term<S: Sum>(v: i32, include: u8) -> (u32, S) {
            let summed = (include != 0) & (v < BIG);
            (u32::from(summed), S::from(if summed { v } else { 0 }))
        }
        #[inline(always)]
        fn sq<S: Sum>(x: S) -> i64 {
            let x: i64 = x.into();
            x * x
        }
        match (add.is_some(), sub.is_some(), squares) {
            (true, true, true) => {
                let (av, ai, sv, si, y) = (&av[..w], &ai[..w], &sv[..w], &si[..w], &mut y[..w]);
                for i in 0..w {
                    let (an, ax) = term::<S>(av[i], ai[i]);
                    let (sn, sx) = term::<S>(sv[i], si[i]);
                    n[i] = n[i] + an - sn;
                    x[i] = x[i] + ax - sx;
                    y[i] = y[i] + sq(ax) - sq(sx);
                }
            }
            (true, true, false) => {
                let (av, ai, sv, si) = (&av[..w], &ai[..w], &sv[..w], &si[..w]);
                for i in 0..w {
                    let (an, ax) = term::<S>(av[i], ai[i]);
                    let (sn, sx) = term::<S>(sv[i], si[i]);
                    n[i] = n[i] + an - sn;
                    x[i] = x[i] + ax - sx;
                }
            }
            (add, _, squares) => {
                // Only one row: the first and last rows of the image.
                let (v, inc, sign) = if add { (av, ai, 1) } else { (sv, si, -1) };
                let (v, inc) = (&v[..w], &inc[..w]);
                for i in 0..w {
                    let (dn, dx) = term::<S>(v[i], inc[i]);
                    if sign > 0 {
                        n[i] += dn;
                        x[i] += dx;
                        if squares {
                            y[i] += sq(dx);
                        }
                    } else {
                        n[i] -= dn;
                        x[i] -= dx;
                        if squares {
                            y[i] -= sq(dx);
                        }
                    }
                }
            }
        }
    }

    #[inline(never)]
    fn window[S: Sum](m: &mut Moments<S>, k: usize, squares: bool) {
        let w = 2 * k + 1;
        if DIRECT_WINDOWS && direct_width(w) {
            let len = m.n.len();
            sum_windows(&m.col_n, w, &mut m.n[..len]);
            sum_windows(&m.col_x, w, &mut m.x[..len]);
            if squares {
                sum_windows(&m.col_y, w, &mut m.y[..len]);
            }
            return;
        }
        let len = m.n.len();
        let (cn, cx) = (&m.col_n[..len + w - 1], &m.col_x[..len + w - 1]);
        let (on, ox) = (&mut m.n[..len], &mut m.x[..len]);
        let (mut an, mut ax) = (0u32, S::default());
        if squares {
            let (cy, oy) = (&m.col_y[..len + w - 1], &mut m.y[..len]);
            let mut ay = 0i64;
            for j in 0..w - 1 {
                an += cn[j];
                ax += cx[j];
                ay += cy[j];
            }
            for i in 0..len {
                let j = i + w - 1;
                an += cn[j];
                ax += cx[j];
                ay += cy[j];
                on[i] = an;
                ox[i] = ax;
                oy[i] = ay;
                an -= cn[i];
                ax -= cx[i];
                ay -= cy[i];
            }
        } else {
            for j in 0..w - 1 {
                an += cn[j];
                ax += cx[j];
            }
            for i in 0..len {
                let j = i + w - 1;
                an += cn[j];
                ax += cx[j];
                on[i] = an;
                ox[i] = ax;
                an -= cn[i];
                ax -= cx[i];
            }
        }
    }
}

/// Whether [`Moments::window`] sums each window directly for the common widths
/// ([`sum_window`]) rather than as running sums. x86-64 only: measured on Broadwell
/// (2026-11-28); not yet on aarch64.
pub(crate) const DIRECT_WINDOWS: bool = cfg!(target_arch = "x86_64");

/// Whether [`sum_windows`] handles windows `w` wide.
pub(crate) fn direct_width(w: usize) -> bool {
    matches!(w, 5 | 7 | 9 | 11 | 13)
}

/// [`sum_window`] for a width `w` that [`direct_width`] accepts.
#[inline(always)]
pub(crate) fn sum_windows<T: Copy + std::ops::Add<Output = T>>(c: &[T], w: usize, out: &mut [T]) {
    match w {
        5 => sum_window::<T, 5>(c, out),
        7 => sum_window::<T, 7>(c, out),
        9 => sum_window::<T, 9>(c, out),
        11 => sum_window::<T, 11>(c, out),
        13 => sum_window::<T, 13>(c, out),
        _ => unreachable!("window width {w}"),
    }
}

/// `out[i] = Σ c[i .. i + W]`, each window summed directly: `W − 1` adds a value, but
/// independent across `i`, so the loop vectorises (a running sum is a serial chain).
#[inline(always)]
fn sum_window<T: Copy + std::ops::Add<Output = T>, const W: usize>(c: &[T], out: &mut [T]) {
    let len = out.len();
    let c = &c[..len + W - 1];
    for i in 0..len {
        let w: &[T; W] = c[i..i + W].try_into().expect("W values");
        let mut s = w[0];
        for &v in &w[1..] {
            s = s + v;
        }
        out[i] = s;
    }
}

/// One row's values and inclusion flags.
pub type Row<'a> = (&'a [i32], &'a [u8]);

/// Run `f` with a copy of `p` whose `gain` is a constant in each arm, so the per-pixel
/// `match` on it folds away.
#[inline(always)]
fn with_gain<R>(p: &Dispersion, mut f: impl FnMut(&Dispersion) -> R) -> R {
    match p.gain {
        None => f(&Dispersion { gain: None, ..*p }),
        Some(g) => f(&Dispersion {
            gain: Some(g),
            ..*p
        }),
    }
}

/// Whether `dispersion`'s strong test runs root-free ([`strong_row_root_free`]) rather
/// than [`strong_row_direct`]. Both give the same flags. x86-64 `vsqrtpd` is slow
/// (Broadwell: 16 cycles per 4 lanes, two roots a pixel); the aarch64 `fsqrt` is cheap
/// and the root-free tests' extra work measured slower there (2026-11-27).
const ROOT_FREE: bool = cfg!(target_arch = "x86_64");

/// Whether [`nonbackground_row`] takes its roots from the table ([`ROOT_FREE`]): not at
/// AVX-512, where the direct test vectorises whole (8-lane `vsqrtpd`, and AVX-512DQ
/// converts the `i64` sums to `f64`): 5.7 → 3.5 µs a row on Cascade Lake (2026-12-18).
/// `sqrt` is correctly rounded, so both give the same flags. The strong test's
/// root-free form stays faster at AVX-512 (5.6 against 7.0 µs a row).
#[inline(always)]
fn root_free() -> bool {
    ROOT_FREE && !quicken_accel::avx512()
}

quicken_accel::multiversion! {
    /// `dispersion`'s strong test on one row. (Inputs are re-sliced to one length so the
    /// loops have no bounds checks and vectorise.)
    #[inline(never)]
    pub fn strong_row[S: Sum](
        values: &[i32],
        ok: &[u8],
        m: &Moments<S>,
        p: &Dispersion,
        out: &mut [u8],
    ) {
        if ROOT_FREE {
            strong_row_root_free(values, ok, m, p, out)
        } else {
            strong_row_direct(values, ok, m, p, out)
        }
    }

    /// `dispersion_extended` stage A: non-background flags of one row.
    #[inline(never)]
    pub fn nonbackground_row[S: Sum](ok: &[u8], m: &Moments<S>, p: &Dispersion, out: &mut [u8]) {
        let len = ok.len();
        let (mn, mx, my, out) = (&m.n[..len], &m.x[..len], &m.y[..len], &mut out[..len]);
        let min = p.min_count();
        if let Some(roots) = m.roots_for(p.window_pixels()) {
            // The root from the table (n ≤ the full window, so the index is in range).
            let last = roots.len() - 1;
            return with_gain(
                p,
                #[inline(always)]
                |p| {
                    for i in 0..len {
                        let (n, x, y) = (mn[i], mx[i], my[i]);
                        let root = roots[(n as usize).min(last)];
                        let dispersed = (n >= min)
                            & (x >= S::default())
                            & p.is_dispersed_root(n, x.into(), y, root);
                        out[i] = u8::from((ok[i] == 0) | dispersed);
                    }
                },
            );
        }
        with_gain(
            p,
            #[inline(always)]
            |p| {
                for i in 0..len {
                    let (n, x, y) = (mn[i], mx[i], my[i]);
                    let dispersed =
                        (n >= min) & (x >= S::default()) & p.is_dispersed(n, x.into(), y);
                    out[i] = u8::from((ok[i] == 0) | dispersed);
                }
            },
        )
    }
}

/// [`strong_row`], evaluating the shared [`Dispersion`] tests directly.
#[inline(always)]
pub fn strong_row_direct<S: Sum>(
    values: &[i32],
    ok: &[u8],
    m: &Moments<S>,
    p: &Dispersion,
    out: &mut [u8],
) {
    let len = values.len();
    let (ok, mn, mx, my, out) = (
        &ok[..len],
        &m.n[..len],
        &m.x[..len],
        &m.y[..len],
        &mut out[..len],
    );
    let min = p.min_count();
    with_gain(
        p,
        #[inline(always)]
        |p| {
            for i in 0..len {
                let (v, n, x, y) = (values[i], mn[i], mx[i], my[i]);
                let x0 = x >= S::default();
                let x: i64 = x.into();
                let s = (ok[i] != 0)
                    & (n >= min)
                    & x0
                    & p.above_global(v)
                    & p.is_dispersed(n, x, y)
                    & p.is_above_window(v, n, x);
                out[i] = u8::from(s);
            }
        },
    )
}

/// Relative margin of the root-free comparisons: far above their rounding error (a few
/// 2⁻⁵³), so a test outside it decides as the direct test does.
const MARGIN: f64 = 1.0 / (1u64 << 40) as f64;

/// [`strong_row`] without square roots, bit-identical to [`strong_row_direct`]:
///
/// - the dispersion test's root `√(2(n − 1))` is the full window's, a constant, and
///   pixels with fewer summed pixels (borders, masked neighbours) are left undecided
///   (a table lookup instead, as in [`nonbackground_row`], stops the loop vectorising);
/// - `b > σ·√q` ([`Dispersion::is_above_window`], `b` exact) becomes `b > 0 ∧ b² > σ²q`,
///   decided only when the two sides differ by more than `MARGIN` (2⁻⁴⁰); otherwise (and for
///   non-finite values) undecided.
///
/// The loop writes 2 for undecided pixels, then a second pass gives those the direct
/// test. They are few: pixels near the edges or masked pixels, and ties.
#[inline(always)]
pub fn strong_row_root_free<S: Sum>(
    values: &[i32],
    ok: &[u8],
    m: &Moments<S>,
    p: &Dispersion,
    out: &mut [u8],
) {
    let len = values.len();
    let (ok, mn, mx, my, out) = (
        &ok[..len],
        &m.n[..len],
        &m.x[..len],
        &m.y[..len],
        &mut out[..len],
    );
    let min = p.min_count();
    let full = p.window_pixels();
    let root = Dispersion::dispersion_root(full);
    let s2 = p.sigma_strong * p.sigma_strong;
    let (hi, lo) = (1.0 + MARGIN, 1.0 - MARGIN);
    with_gain(
        p,
        #[inline(always)]
        |p| {
            for i in 0..len {
                let (v, n, x, y) = (values[i], mn[i], mx[i], my[i]);
                let x0 = x >= S::default();
                let x: i64 = x.into();
                let pre = (ok[i] != 0) & (n >= min) & x0 & p.above_global(v);
                let is_full = n == full;
                let dispersed = p.is_dispersed_root(n, x, y, root);
                let (mf, xf) = (f64::from(n), x as f64);
                let b = mf * f64::from(v) - xf;
                let q = match p.gain {
                    None => xf * mf,
                    Some(g) => g * xf * mf,
                };
                let (bb, t) = (b * b, s2 * q);
                let yes = (b > 0.0) & (bb > t * hi);
                let no = (b <= 0.0) | (bb < t * lo);
                let sure = is_full & (!dispersed | yes | no);
                let r = u8::from(pre & sure & dispersed & yes) | (u8::from(pre & !sure) << 1);
                out[i] = r;
            }
        },
    );
    if out.contains(&2) {
        decide(values, mn, mx, my, p, out);
    }
}

/// The direct strong test for the pixels [`strong_row_root_free`] left undecided (2).
#[cold]
#[inline(never)]
fn decide<S: Sum>(values: &[i32], n: &[u32], x: &[S], y: &[i64], p: &Dispersion, out: &mut [u8]) {
    for (i, o) in out.iter_mut().enumerate() {
        if *o == 2 {
            let (v, n, x, y) = (values[i], n[i], x[i].into(), y[i]);
            *o = u8::from(p.is_dispersed(n, x, y) & p.is_above_window(v, n, x));
        }
    }
}

quicken_accel::multiversion! {
    /// AND of `row` over `x ± r`, clipped to the row.
    #[inline(never)]
    pub fn and_along(row: &[u8], r: usize, out: &mut [u8]) {
        out.copy_from_slice(row);
        let n = row.len();
        for d in 1..=r.min(n.saturating_sub(1)) {
            for (o, &f) in out[..n - d].iter_mut().zip(&row[d..]) {
                *o &= f;
            }
            for (o, &f) in out[d..].iter_mut().zip(&row[..n - d]) {
                *o &= f;
            }
        }
    }
}

/// Stage C, fused with collecting: the strong test where it can pass (valid core
/// pixels: valid and not background), appending strong pixels of row `y` to `out`.
/// Returns how many.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn extended_strong_row<S: Sum>(
    values: &[i32],
    ok: &[u8],
    background: &[u8],
    m: &Moments<S>,
    p: &Dispersion,
    y: usize,
    z: u32,
    out: &mut Vec<SpotPixel>,
) -> usize {
    let before = out.len();
    for i in 0..values.len() {
        if (ok[i] != 0) & (background[i] == 0) {
            let (v, n, x) = (values[i], m.n[i], m.x[i]);
            if x >= S::default() && p.above_global(v) && p.is_above_mean(v, n, x.into()) {
                out.push((i as u32, y as u32, z, v));
            }
        }
    }
    out.len() - before
}

/// Append the strong pixels of row `y` (image `z`) to `out`; returns how many.
fn collect(flags: &[u8], values: &[i32], y: usize, z: u32, out: &mut Vec<SpotPixel>) -> usize {
    let before = out.len();
    for (x, (&f, &v)) in flags.iter().zip(values).enumerate() {
        if f != 0 {
            out.push((x as u32, y as u32, z, v));
        }
    }
    out.len() - before
}

/// Counts from one image.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Counts {
    pub n_strong: usize,
    pub n_valid: usize,
}

/// `dispersion` (`extended = false`) or `dispersion_extended` on one image of stored
/// pixels `raw` (row-major, `width` wide), with `values` giving their dxtbx values.
/// Appends the strong pixels `(x, y, z, value)` to `out` in raster order: the pixels of
/// the reference's strong mask.
#[allow(clippy::too_many_arguments)]
pub fn dispersion<T: Pixel, F: Fn(T) -> i32>(
    raw: &[T],
    width: usize,
    z: u32,
    values: Values<F>,
    mask: &PixelMask,
    p: &Dispersion,
    extended: bool,
    scratch: &mut Scratch,
    out: &mut Vec<SpotPixel>,
) -> Counts {
    let height = raw.len() / width;
    dispersion_rows(
        raw,
        width,
        0..height,
        z,
        values,
        mask,
        p,
        extended,
        scratch,
        out,
    )
}

/// Rows of context a band needs on each side so that its rows come out as in the
/// whole image: the kernel's half-height, plus for `dispersion_extended` the erosion
/// radius and the mean window's half-height (stage A must be right over the erosion's
/// rows, and the erosion over the mean window's).
pub fn halo(p: &Dispersion, extended: bool) -> usize {
    let ky = p.kernel_size.1;
    if extended {
        ky + (p.erosion_distance() - 1) + p.mean_kernel().1
    } else {
        ky
    }
}

/// [`dispersion`] on the rows `rows` of the image only: the strong pixels of those rows
/// (with image `y`) and their counts, exactly as [`dispersion`] gives them for the
/// whole image. The kernel streams `rows` plus [`halo`] rows of context on each side,
/// so bands can run in parallel; their outputs, in band order, concatenate to the
/// whole image's.
#[allow(clippy::too_many_arguments)]
pub fn dispersion_rows<T: Pixel, F: Fn(T) -> i32>(
    raw: &[T],
    width: usize,
    rows: Range<usize>,
    z: u32,
    values: Values<F>,
    mask: &PixelMask,
    p: &Dispersion,
    extended: bool,
    scratch: &mut Scratch,
    out: &mut Vec<SpotPixel>,
) -> Counts {
    let height = raw.len() / width;
    assert!(
        rows.start <= rows.end && rows.end <= height,
        "rows {rows:?} of {height}"
    );
    let h = halo(p, extended);
    let sub = rows.start.saturating_sub(h)..(rows.end + h).min(height);
    let px = sub.start * width..sub.end * width;
    let mask = PixelMask {
        static_mask: mask.static_mask.map(|m| &m[px.clone()]),
        trusted_range: mask.trusted_range,
    };
    let band = Band {
        rows: rows.start - sub.start..rows.end - sub.start,
        y0: sub.start,
    };
    let raw = &raw[px];
    // The widest window: the mean window is larger than the kernel.
    let (wx, wy) = if extended {
        p.mean_kernel()
    } else {
        p.kernel_size
    };
    if narrow_sums((2 * wx + 1) * (2 * wy + 1), mask.trusted_range.0) {
        dispersion_with::<T, F, i32>(
            raw, width, &band, z, values, &mask, p, extended, scratch, out,
        )
    } else {
        dispersion_with::<T, F, i64>(
            raw, width, &band, z, values, &mask, p, extended, scratch, out,
        )
    }
}

/// The rows of a sub-image [`dispersion_with`] outputs, and the image `y` of its row 0.
#[derive(Debug)]
struct Band {
    rows: Range<usize>,
    y0: usize,
}

/// [`dispersion`] on the sub-image `raw`, with Σv sums of type `S`, counting and
/// returning only the rows `band.rows`.
#[allow(clippy::too_many_arguments)]
fn dispersion_with<T: Pixel, F: Fn(T) -> i32, S: Sum>(
    raw: &[T],
    width: usize,
    band: &Band,
    z: u32,
    values: Values<F>,
    mask: &PixelMask,
    p: &Dispersion,
    extended: bool,
    scratch: &mut Scratch,
    out: &mut Vec<SpotPixel>,
) -> Counts {
    let height = raw.len() / width;
    let (kx, ky) = p.kernel_size;
    let r = p.erosion_distance() - 1;
    let (mx, my) = p.mean_kernel();
    // Rows held: from stage C's leaving row (or A's) to the newest.
    let (lag_b, lag_c) = if extended { (r, r + my) } else { (0, 0) };
    let ring = 2 * ky + lag_c + my + 2;
    let Scratch {
        values: ring_v,
        valid: ring_ok,
        sums,
        flag,
        nonbg,
        row_and,
        col_and,
        background,
    } = scratch;
    let (a, c) = S::moments(sums);
    ring_v.resize(ring * width, 0);
    ring_ok.resize(ring * width, 0);
    a.reset(width, kx, true);
    a.set_roots(p.window_pixels());
    flag.resize(width, 0);
    let (ring_nb, ring_bg) = (2 * r + 1, 2 * my + 2);
    if extended {
        nonbg.resize(ring_nb * width, 0);
        row_and.resize(ring_nb * width, 0);
        col_and.resize(width, 0);
        background.resize(ring_bg * width, 0);
        c.reset(width, mx, false);
    }
    let rows = |ring: usize, y: usize| (y % ring) * width..(y % ring + 1) * width;
    let mut counts = Counts::default();
    let (mut next_a, mut next_c) = (0, 0);
    for t in 0..height + ky + lag_c {
        if t < height {
            let px = t * width..(t + 1) * width;
            let slot = rows(ring, t);
            let n = ingest_row(
                &raw[px.clone()],
                mask.static_mask.map(|m| &m[px]),
                &values,
                mask.trusted_range,
                &mut ring_v[slot.clone()],
                &mut ring_ok[slot.clone()],
            );
            if band.rows.contains(&t) {
                counts.n_valid += n;
            }
        }
        // Each stage's row, when it is inside the image.
        let row = |lag: usize| t.checked_sub(lag).filter(|&y| y < height);
        if let Some(ya) = row(ky) {
            let row_a = |y: usize| {
                let s = rows(ring, y);
                (&ring_v[s.clone()], &ring_ok[s])
            };
            while next_a < height && next_a < ya + ky {
                a.slide(kx, Some(row_a(next_a)), None, true);
                next_a += 1;
            }
            let add = (next_a < height && next_a == ya + ky).then(|| row_a(next_a));
            if add.is_some() {
                next_a += 1;
            }
            let sub = (ya > ky).then(|| row_a(ya - ky - 1));
            a.slide(kx, add, sub, true);
            a.window(kx, true);
            let s = rows(ring, ya);
            if extended {
                nonbackground_row(&ring_ok[s], a, p, &mut nonbg[rows(ring_nb, ya)]);
                let nb = rows(ring_nb, ya);
                and_along(&nonbg[nb.clone()], r, &mut row_and[nb]);
            } else if band.rows.contains(&ya) {
                strong_row(&ring_v[s.clone()], &ring_ok[s.clone()], a, p, flag);
                counts.n_strong += collect(flag, &ring_v[s], band.y0 + ya, z, out);
            }
        }
        if !extended {
            continue;
        }
        if let Some(yb) = row(ky + lag_b) {
            // AND of the row ANDs over yb ± r, clipped to the image.
            let (y0, y1) = (yb.saturating_sub(r), (yb + r).min(height - 1));
            {
                col_and.copy_from_slice(&row_and[rows(ring_nb, y0)]);
                for y in y0 + 1..=y1 {
                    for (o, &f) in col_and.iter_mut().zip(&row_and[rows(ring_nb, y)]) {
                        *o &= f;
                    }
                }
                let (ok, nb) = (&ring_ok[rows(ring, yb)], &nonbg[rows(ring_nb, yb)]);
                let bg = &mut background[rows(ring_bg, yb)];
                let (ok, nb, ca, bg) = (
                    &ok[..width],
                    &nb[..width],
                    &col_and[..width],
                    &mut bg[..width],
                );
                for i in 0..width {
                    let core = nb[i] & ca[i];
                    bg[i] = ok[i] & (core ^ 1);
                }
            };
        }
        if let Some(yc) = row(ky + lag_c) {
            let row_c = |y: usize| (&ring_v[rows(ring, y)], &background[rows(ring_bg, y)]);
            while next_c < height && next_c < yc + my {
                c.slide(mx, Some(row_c(next_c)), None, false);
                next_c += 1;
            }
            let add = (next_c < height && next_c == yc + my).then(|| row_c(next_c));
            if add.is_some() {
                next_c += 1;
            }
            let sub = (yc > my).then(|| row_c(yc - my - 1));
            c.slide(mx, add, sub, false);
            c.window(mx, false);
            if band.rows.contains(&yc) {
                let s = rows(ring, yc);
                counts.n_strong += extended_strong_row(
                    &ring_v[s.clone()],
                    &ring_ok[s],
                    &background[rows(ring_bg, yc)],
                    c,
                    p,
                    band.y0 + yc,
                    z,
                    out,
                );
            }
        }
    }
    counts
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

    /// A frame with background, spots, a gap row, hot and huge (≥ 2²⁴) pixels.
    fn frame(w: usize, h: usize, seed: u64) -> Vec<u32> {
        let mut r = rng(seed);
        let mut f: Vec<u32> = (0..w * h).map(|_| r() % 6).collect();
        for _ in 0..(w * h / 30) {
            let (x, y) = (r() as usize % w, r() as usize % h);
            let peak = 5 + r() % 3000;
            for (dx, dy, d) in [(0, 0, 1), (1, 0, 2), (0, 1, 2), (1, 1, 3), (2, 1, 5)] {
                if x + dx < w && y + dy < h {
                    f[(y + dy) * w + x + dx] += peak / d;
                }
            }
        }
        if h > 3 {
            for x in 0..w {
                f[(h / 3) * w + x] = u32::MAX; // gap → −1
            }
        }
        for _ in 0..4 {
            let i = r() as usize % (w * h);
            f[i] = 1 << 25; // above BIG, left out of the sums
        }
        f
    }

    fn map(v: u32) -> i32 {
        v as i32
    }

    /// Returns the number of strong pixels (both algorithms).
    fn check(
        w: usize,
        h: usize,
        seed: u64,
        p: &Dispersion,
        trusted: (f64, f64),
        with_static: bool,
    ) -> usize {
        check_frame(&frame(w, h, seed), w, seed, p, trusted, with_static)
    }

    /// [`check`] on frame `f`.
    fn check_frame(
        f: &[u32],
        w: usize,
        seed: u64,
        p: &Dispersion,
        trusted: (f64, f64),
        with_static: bool,
    ) -> usize {
        let h = f.len() / w;
        let mut total = 0;
        let mut r = rng(seed ^ 7);
        let sm: Vec<bool> = (0..w * h).map(|_| !r().is_multiple_of(40)).collect();
        let mask = PixelMask {
            static_mask: with_static.then_some(&sm[..]),
            trusted_range: trusted,
        };
        let values: Vec<i32> = f.iter().map(|&v| map(v)).collect();
        let mut scratch = Scratch::default();
        for extended in [false, true] {
            let want_mask = if extended {
                reference::dispersion_extended_mask(&values, w, &mask, p)
            } else {
                reference::dispersion_mask(&values, w, &mask, p)
            };
            let want: Vec<SpotPixel> = want_mask
                .iter()
                .enumerate()
                .filter(|(_, s)| **s)
                .map(|(i, _)| ((i % w) as u32, (i / w) as u32, 7, values[i]))
                .collect();
            total += want.len();
            for _ in 0..2 {
                // Twice: a reused scratch gives the same result.
                let mut got = Vec::new();
                let counts = dispersion(
                    f,
                    w,
                    7,
                    Values::Map(map),
                    &mask,
                    p,
                    extended,
                    &mut scratch,
                    &mut got,
                );
                assert_eq!(got, want, "{w}×{h} seed {seed} extended {extended} {p:?}");
                assert_eq!(counts.n_strong, want.len());
                let n_valid = reference::valid_mask(&values, &mask)
                    .iter()
                    .filter(|&&v| v)
                    .count();
                assert_eq!(counts.n_valid, n_valid);
            }
        }
        total
    }

    /// The root-free strong test equals the direct one, including exact ties of
    /// `b² = σ²q` (small integers, integral σ) and windows short of full; so do the
    /// non-background flags.
    #[test]
    fn root_free_matches_direct() {
        fn run<S: Sum>(seed: u64) {
            let mut r = rng(seed);
            let w = 1000;
            for p in [
                Dispersion::default(),
                Dispersion {
                    sigma_strong: 1.0,
                    sigma_background: 1.0,
                    ..Dispersion::default()
                },
                Dispersion {
                    sigma_strong: 2.0,
                    sigma_background: 0.0,
                    gain: Some(1.0),
                    min_local: 0,
                    ..Dispersion::default()
                },
                Dispersion {
                    sigma_strong: 0.0,
                    gain: Some(0.5),
                    kernel_size: (2, 1),
                    ..Dispersion::default()
                },
            ] {
                let full = p.window_pixels();
                let mut m = Moments::<S>::default();
                m.reset(w, 0, true);
                m.set_roots(full);
                let values: Vec<i32> = (0..w).map(|_| (r() % 24) as i32 - 2).collect();
                let ok: Vec<u8> = (0..w).map(|_| u8::from(!r().is_multiple_of(16))).collect();
                for i in 0..w {
                    let n = if r().is_multiple_of(4) {
                        r() % (full + 1)
                    } else {
                        full
                    };
                    let x = (r() % (n * 20 + 1)) as i32 - 3;
                    m.n[i] = n;
                    m.x[i] = S::from(x);
                    m.y[i] = i64::from(x.max(0)) * i64::from(r() % 30);
                }
                let (mut a, mut b) = (vec![0; w], vec![0; w]);
                strong_row_direct(&values, &ok, &m, &p, &mut a);
                strong_row_root_free(&values, &ok, &m, &p, &mut b);
                assert_eq!(a, b, "{p:?}");
                // The non-background flags, with the root table (x86-64) and without.
                for table in [true, false] {
                    if !table {
                        m.roots.clear();
                    }
                    nonbackground_row(&ok, &m, &p, &mut b);
                    for i in 0..w {
                        let (n, x, y) = (m.n[i], m.x[i].into(), m.y[i]);
                        let d = (n >= p.min_count()) & (x >= 0) && p.is_dispersed(n, x, y);
                        assert_eq!(b[i], u8::from((ok[i] == 0) | d), "{p:?} {i} {table}");
                    }
                }
                assert!(a.contains(&1));
            }
        }
        for seed in 0..20 {
            run::<i32>(seed);
            run::<i64>(seed);
        }
    }

    #[test]
    fn matches_reference() {
        let p = Dispersion::default();
        for (w, h, seed) in [
            (64, 48, 1),
            (37, 29, 2),
            (5, 70, 3),
            (90, 4, 4),
            (1, 9, 5),
            (3, 1, 6),
        ] {
            let n = check(w, h, seed, &p, (0.0, 1e6), true);
            check(w, h, seed, &p, (-1.0, 1e9), false);
            assert!(w * h < 1000 || n > 50, "{w}×{h}: {n} strong pixels");
        }
    }

    /// A frame of 8×8 blocks, each uniform at one of `levels` (stored values) or
    /// background with spots, so whole windows sit at the extremes.
    fn blocks(w: usize, h: usize, seed: u64, levels: &[u32]) -> Vec<u32> {
        let mut f = frame(w, h, seed);
        let mut r = rng(seed ^ 3);
        let bw = w.div_ceil(8);
        let choice: Vec<u32> = (0..bw * h.div_ceil(8)).map(|_| r()).collect();
        for y in 0..h {
            for x in 0..w {
                let c = choice[(y / 8) * bw + x / 8] as usize % (levels.len() + 1);
                if c < levels.len() {
                    f[y * w + x] = levels[c];
                }
            }
        }
        f
    }

    #[test]
    fn i32_sums_at_their_limits() {
        // Summed values span [−2²⁴, 2²⁴): the most an `i32` window can take.
        let lo = -(1i32 << 24);
        let f = blocks(97, 83, 21, &[(1 << 24) - 1, lo as u32, (1 << 24) - 2]);
        let trusted = (f64::from(lo), 1e9);
        for kernel_size in [(3, 3), (1, 20), (20, 1), (4, 4)] {
            let p = Dispersion {
                kernel_size,
                ..Default::default()
            };
            check_frame(&f, 97, 21, &p, trusted, false);
        }
        assert!(narrow_sums(121, trusted.0) && narrow_sums(123, trusted.0));
        assert!(!narrow_sums(169, trusted.0) && !narrow_sums(49, trusted.0 - 1.0));
    }

    #[test]
    fn wide_sums_when_the_trusted_range_allows_large_negatives() {
        // 11×11 windows of −2²⁵ sum below −2³¹: only `i64` holds them.
        let v = -(1i32 << 25);
        let f = blocks(64, 64, 22, &[v as u32]);
        let trusted = (f64::from(v), 1e9);
        assert!(!narrow_sums(49, trusted.0));
        check_frame(&f, 64, 22, &Dispersion::default(), trusted, false);
    }

    #[test]
    fn bands_concatenate_to_the_whole_image() {
        let (w, h) = (41, 67);
        let f = frame(w, h, 31);
        let mut r = rng(32);
        let sm: Vec<bool> = (0..w * h).map(|_| !r().is_multiple_of(40)).collect();
        let mask = PixelMask {
            static_mask: Some(&sm),
            trusted_range: (-1.0, 1e9),
        };
        let mut scratch = Scratch::default();
        for p in [
            Dispersion::default(),
            Dispersion {
                kernel_size: (2, 4),
                gain: Some(1.5),
                ..Default::default()
            },
        ] {
            for extended in [false, true] {
                let run = |rows: Range<usize>, scratch: &mut Scratch| {
                    let mut out = Vec::new();
                    let c = dispersion_rows(
                        &f,
                        w,
                        rows,
                        3,
                        Values::Map(map),
                        &mask,
                        &p,
                        extended,
                        scratch,
                        &mut out,
                    );
                    (out, c)
                };
                let (want, want_c) = run(0..h, &mut scratch);
                assert!(want.len() > 20);
                // Bands of 1 row, shorter and longer than the halo, and uneven splits.
                for step in [1, 3, 7, 10, 25, 40, 66] {
                    let (mut got, mut got_c) = (Vec::new(), Counts::default());
                    for y in (0..h).step_by(step) {
                        let (o, c) = run(y..(y + step).min(h), &mut scratch);
                        got.extend(o);
                        got_c.n_strong += c.n_strong;
                        got_c.n_valid += c.n_valid;
                    }
                    assert_eq!(got, want, "{p:?} extended {extended} step {step}");
                    assert_eq!(got_c, want_c);
                }
                assert_eq!(run(5..5, &mut scratch), (vec![], Counts::default()));
            }
        }
    }

    #[test]
    fn matches_reference_other_parameters() {
        let variants = [
            Dispersion {
                kernel_size: (1, 1),
                ..Default::default()
            },
            Dispersion {
                kernel_size: (2, 4),
                min_local: 0,
                ..Default::default()
            },
            Dispersion {
                kernel_size: (9, 6),
                sigma_background: 3.0,
                sigma_strong: 2.0,
                ..Default::default()
            },
            Dispersion {
                global_threshold: 40.0,
                gain: Some(1.5),
                ..Default::default()
            },
            Dispersion {
                gain: Some(1.0),
                min_local: 30,
                ..Default::default()
            },
        ];
        for p in &variants {
            p.validate().unwrap();
            let n =
                check(53, 41, 11, p, (0.0, 1e6), true) + check(23, 61, 12, p, (-1.0, 1e9), false);
            assert!(n > 20, "{p:?}: {n} strong pixels");
        }
    }
}
