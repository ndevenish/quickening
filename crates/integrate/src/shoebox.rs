//! Shoebox operations as DIALS does them for stills: extraction from an image, the
//! overload check, gaussian_rs bounding boxes and masks (`BBoxCalculator2D`,
//! `MaskCalculator2D`), the robust GLM background (`constant3d`), summation, the
//! foreground centroid, and the beam-divergence estimate σ_D.
//!
//! Stills shoeboxes are one image deep (`z1 − z0 = 1`). Pixel data and background are `f32`,
//! as DIALS' `Shoebox<float>`, and sums over them accumulate in `f32` where DIALS'
//! do.

use quicken_index::linalg::{V3, normalize, scale};
use quicken_reflection::table::Shoebox;

use crate::geometry::{Kabsch2d, PanelModel, Setup, angle};
use crate::radial::{RadialProfile, radial_background};
use crate::stats::{poisson_cdf, poisson_pdf};

pub const VALID: u8 = 1;
pub const BACKGROUND: u8 = 2;
pub const FOREGROUND: u8 = 4;
pub const STRONG: u8 = 8;
pub const BACKGROUND_USED: u8 = 16;
pub const OVERLAPPED: u8 = 32;

/// One panel's image, read pixel by pixel (row-major index): dxtbx's
/// `get_corrected_data` value and whether `get_mask` (static mask
/// and trusted range) lets it through.
pub trait PanelImage: Sync {
    /// `(width, height)`.
    fn size(&self) -> (usize, usize);
    fn pixel(&self, index: usize) -> (f32, bool);
    /// Copy pixels `start..start + data.len()` into `data`, OR-ing
    /// [`VALID`] into `mask` where they pass. The same values as
    /// [`PanelImage::pixel`]; images may resolve per-row work once.
    #[inline]
    fn row(&self, start: usize, data: &mut [f32], mask: &mut [u8]) {
        for (i, (d, m)) in data.iter_mut().zip(mask).enumerate() {
            let (value, valid) = self.pixel(start + i);
            *d = value;
            *m |= u8::from(valid) * VALID;
        }
    }
}

/// A [`PanelImage`] held as arrays.
#[derive(Debug, Clone)]
pub struct VecImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
    pub valid: Vec<bool>,
}

impl PanelImage for VecImage {
    fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    fn pixel(&self, index: usize) -> (f32, bool) {
        (self.data[index], self.valid[index])
    }
}

/// An empty shoebox for `bbox` on `panel`.
pub fn allocate(panel: usize, bbox: [i32; 6]) -> Shoebox {
    let mut sb = Shoebox {
        panel: panel as u64,
        bbox,
        data: Vec::new(),
        background: Vec::new(),
        mask: Vec::new(),
    };
    let n = sb.size();
    sb.data = vec![0.0; n];
    sb.background = vec![0.0; n];
    sb.mask = vec![0; n];
    sb
}

fn dims(sb: &Shoebox) -> (usize, usize) {
    let [x0, x1, y0, y1, ..] = sb.bbox;
    ((x1 - x0) as usize, (y1 - y0) as usize)
}

/// DIALS `ShoeboxExtractor::next`: copy the image's pixels inside the bbox, `Valid`
/// where the image mask is set. Pixels off the image stay 0.
pub fn extract(sb: &mut Shoebox, img: &dyn PanelImage) -> Result<(), String> {
    let [x0, x1, y0, y1, z0, z1] = sb.bbox;
    if x1 <= x0 || y1 <= y0 || z1 - z0 != 1 {
        return Err(format!("bad bounding box {:?}", sb.bbox));
    }
    let (w, h) = img.size();
    let (w, h) = (w as i32, h as i32);
    let (xs, _) = dims(sb);
    let (xb, yb) = ((-x0).max(0), (-y0).max(0));
    let (xe, ye) = (x1.min(w) - x0, y1.min(h) - y0);
    if xe <= xb || ye <= yb {
        return Err(format!("bounding box {:?} is off the image", sb.bbox));
    }
    for y in yb..ye {
        for x in xb..xe {
            let src = ((y + y0) * w + (x + x0)) as usize;
            let dst = y as usize * xs + x as usize;
            let (v, ok) = img.pixel(src);
            sb.data[dst] = v;
            sb.mask[dst] = if ok { VALID } else { 0 };
        }
    }
    Ok(())
}

/// DIALS `OverloadChecker`: pixels above the trusted maximum lose `Valid`. Returns
/// whether any did.
pub fn check_overload(sb: &mut Shoebox, trusted_max: f64) -> bool {
    let limit = f32_at_most(trusted_max);
    let mut any = 0u8;
    for (d, m) in sb.data.iter().zip(sb.mask.iter_mut()) {
        // Branch-free so it vectorises; the same test as `f64::from(*d) > trusted_max`.
        let over = u8::from(*d > limit);
        *m &= !(over * VALID);
        any |= over;
    }
    any != 0
}

/// The largest f32 not above `t` (NaN stays NaN). For every f32 `d`,
/// `d > f32_at_most(t)` exactly when `f64::from(d) > t`: each f32 is an f64,
/// and the next f32 up is above `t`.
fn f32_at_most(t: f64) -> f32 {
    let r = t as f32;
    if f64::from(r) > t { r.next_down() } else { r }
}

/// gaussian_rs `BBoxCalculator2D::single` with `δ_D = delta_d` around `s1`.
pub fn bbox_2d(setup: &Setup, panel: usize, s1: V3, delta_d: f64) -> Result<[i32; 6], String> {
    let cs = Kabsch2d::new(setup.s0, s1);
    let p = &setup.panels[panel];
    let mut xs = [0.0; 4];
    let mut ys = [0.0; 4];
    for (k, c) in [
        [-delta_d, -delta_d],
        [delta_d, -delta_d],
        [-delta_d, delta_d],
        [delta_d, delta_d],
    ]
    .into_iter()
    .enumerate()
    {
        let s = cs
            .to_beam_vector(c)
            .ok_or("bbox: beam vector off the sphere")?;
        let xy = p.ray_px(s).ok_or("bbox: ray does not meet the panel")?;
        (xs[k], ys[k]) = (xy[0], xy[1]);
    }
    let min = |v: &[f64; 4]| v.iter().copied().fold(f64::INFINITY, f64::min);
    let max = |v: &[f64; 4]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let b = [
        min(&xs).floor() as i32,
        max(&xs).ceil() as i32,
        min(&ys).floor() as i32,
        max(&ys).ceil() as i32,
        0,
        1,
    ];
    if b[1] <= b[0] || b[3] <= b[2] {
        return Err(format!("bad bounding box {b:?}"));
    }
    Ok(b)
}

/// gaussian_rs `MaskCalculator2D::single` with `δ_B = delta_b` around `s1`: a pixel is
/// foreground if a corner lies within `δ_B` of `s1`, else background.
pub fn mask_2d(setup: &Setup, sb: &mut Shoebox, s1: V3, delta_b: f64) {
    let cs = Kabsch2d::new(setup.s0, s1);
    let p = &setup.panels[sb.panel as usize];
    let s0_len = quicken_index::linalg::norm(setup.s0);
    let (xs, ys) = dims(sb);
    let [x0, _, y0, ..] = sb.bbox;
    let r2 = 1.0 / (delta_b * delta_b);
    let mut dxy = vec![0.0; (xs + 1) * (ys + 1)];
    for j in 0..=ys {
        for i in 0..=xs {
            let lab = p.pixel_lab([f64::from(x0) + i as f64, f64::from(y0) + j as f64]);
            let g = cs.from_beam_vector(scale(normalize(lab), s0_len));
            dxy[j * (xs + 1) + i] = (g[0] * g[0] + g[1] * g[1]) * r2;
        }
    }
    for j in 0..ys {
        for i in 0..xs {
            let at = |jj: usize, ii: usize| dxy[jj * (xs + 1) + ii];
            let d = at(j, i)
                .min(at(j + 1, i))
                .min(at(j, i + 1).min(at(j + 1, i + 1)));
            sb.mask[j * xs + i] |= if d <= 1.0 { FOREGROUND } else { BACKGROUND };
        }
    }
}

/// `initial_integrator`'s strong-spot merge: pixels of the spotfinding shoebox `strong`
/// with mask exactly `Valid | Foreground` become `Foreground | Strong` in `sb`.
pub fn merge_strong(sb: &mut Shoebox, strong: &Shoebox) -> Result<(), String> {
    let (oxs, oys) = dims(strong);
    let (nxs, nys) = dims(sb);
    if strong.bbox[5] - strong.bbox[4] != 1 {
        return Err("a strong spot spans more than one image".into());
    }
    for j in 0..oys {
        for i in 0..oxs {
            if strong.mask[j * oxs + i] != VALID | FOREGROUND {
                continue;
            }
            let ii = strong.bbox[0] + i as i32 - sb.bbox[0];
            let jj = strong.bbox[2] + j as i32 - sb.bbox[2];
            if ii >= 0 && jj >= 0 && (jj as usize) < nys && (ii as usize) < nxs {
                let m = &mut sb.mask[jj as usize * nxs + ii as usize];
                if *m & VALID == 0 {
                    return Err("a strong-spot pixel is not valid in the shoebox".into());
                }
                *m |= FOREGROUND | STRONG;
            }
        }
    }
    Ok(())
}

/// Background estimators supported by the stills integrator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackgroundModel {
    Simple,
    Glm,
    /// A per-image radial profile scaled to the shoebox ([`crate::radial`]). Needs the
    /// image's [`RadialProfile`].
    Radial,
}

impl BackgroundModel {
    /// Fit this model to `sb`. `radial` is the image's profile, required by `Radial`.
    pub(crate) fn fit(
        self,
        sb: &mut Shoebox,
        radial: Option<&RadialProfile>,
    ) -> Result<(), String> {
        match self {
            Self::Simple => simple_background(sb, 10).map(|_| ()),
            Self::Glm => glm_background(sb, 1.345, 100, 10),
            Self::Radial => radial_background(
                sb,
                radial.ok_or("the radial background needs the image's radial profile")?,
                10,
            ),
        }
    }
}

pub(crate) fn is_background(mask: u8) -> bool {
    let code = VALID | BACKGROUND;
    mask & code == code && mask & OVERLAPPED == 0
}

/// The GLM `constant3d` background (DIALS `GLMBackgroundCreator`, robust Poisson mean,
/// Huber tuning constant `c`, at most `max_iter` iterations): fills the background and
/// marks the pixels used. On failure the shoebox is unchanged.
pub fn glm_background(
    sb: &mut Shoebox,
    c: f64,
    max_iter: usize,
    min_pixels: usize,
) -> Result<(), String> {
    fit_background(sb, c, max_iter, min_pixels, poisson_step_ordered, false)
}

/// The rotation path: lane-summed steps, or steps over the histogram of
/// small integer counts (plan §6.4, change 1).
pub(crate) fn rotation_background(sb: &mut Shoebox) -> Result<(), String> {
    fit_background(sb, 1.345, 100, 10, poisson_step_lanes, true)
}

/// DIALS' background algorithm for rotation integration (`background.algorithm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RotationBackground {
    /// `glm`: the robust Poisson mean ([`rotation_background`]).
    Glm,
    /// `simple`, with its defaults `constant3d` and no outlier rejection
    /// ([`simple_background`]).
    Simple,
}

impl RotationBackground {
    /// DIALS' default, `Auto`: `glm` only if every panel looks like a
    /// counting detector, with a gain of exactly 1 and a type containing
    /// `PAD`; otherwise `simple`.
    pub fn auto<'a>(panels: impl IntoIterator<Item = (f64, &'a str)>) -> Self {
        let counting = panels
            .into_iter()
            .all(|(gain, kind)| gain == 1.0 && kind.contains("PAD"));
        if counting { Self::Glm } else { Self::Simple }
    }
}

/// The background columns of one shoebox, as DIALS writes them.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BackgroundStats {
    /// `background.mean`: for `glm` the modelled background, for `simple`
    /// the data, averaged over the pixels used.
    pub mean: f64,
    /// `background.mse` and `background.dispersion` (`simple` only, zero
    /// when it fails).
    pub mse: f64,
    pub dispersion: f64,
}

impl RotationBackground {
    /// Model the background of `sb` and return its columns, with whether
    /// the model succeeded (DIALS flags failures `dont_integrate`).
    pub fn apply(self, sb: &mut Shoebox) -> (bool, BackgroundStats) {
        match self {
            RotationBackground::Glm => {
                let ok = rotation_background(sb).is_ok();
                let mean = mean_background(sb);
                (
                    ok,
                    BackgroundStats {
                        mean,
                        ..Default::default()
                    },
                )
            }
            RotationBackground::Simple => {
                let fit = simple_background(sb, 10);
                let [mse, dispersion] = *fit.as_ref().unwrap_or(&[0.; 2]);
                let mean = mean_data_background(sb);
                (
                    fit.is_ok(),
                    BackgroundStats {
                        mean,
                        mse,
                        dispersion,
                    },
                )
            }
        }
    }
}

/// DIALS' `simple` background with its defaults (`SimpleBackgroundCreator`
/// with `Constant3dModeller` and no outlier rejector, the SSX default too): marks
/// the background pixels used, fills the background with their mean and
/// returns `[mse, dispersion]`. Errors where DIALS' assertions fail; the
/// pixels stay marked, and the background is filled if the mean was found.
pub fn simple_background(sb: &mut Shoebox, min_pixels: usize) -> Result<[f64; 2], String> {
    for m in &mut sb.mask {
        if is_background(*m) {
            *m |= BACKGROUND_USED;
        }
    }
    // Constant3dModeller: Welford's mean over the pixels used.
    let (mut mean, mut count) = (0.0, 0usize);
    for (&d, &m) in sb.data.iter().zip(&sb.mask) {
        if m & BACKGROUND_USED != 0 {
            count += 1;
            mean += (f64::from(d) - mean) / count as f64;
        }
    }
    if count <= 1 {
        return Err(format!("{count} background pixels"));
    }
    // The model's value is stored at the shoebox's precision, and the
    // residuals use the stored value.
    let value = mean as f32;
    sb.background.fill(value);
    let (mut m, mut s, mut mse) = (0.0, 0.0, 0.0);
    let mut n = 0usize;
    for (&d, &code) in sb.data.iter().zip(&sb.mask) {
        if code & BACKGROUND_USED != 0 {
            n += 1;
            let x = f64::from(d);
            let old = m;
            m += (x - m) / n as f64;
            s += (x - m) * (x - old);
            let residual = f64::from(value) - x;
            mse += residual * residual;
        }
    }
    if n < min_pixels {
        return Err(format!("{n} background pixels"));
    }
    let var = s / (n - 1) as f64;
    if m < 0.0 || var < 0.0 {
        return Err("negative background mean or variance".into());
    }
    let dispersion = if m > 0.0 { var / m } else { 0.0 };
    // DIALS returns both at the shoebox's precision.
    Ok([mse / n as f64, dispersion].map(|v| f64::from(v as f32)))
}

/// The mean data value over the background pixels used (DIALS'
/// `flex.shoebox.mean_background`; zero if none).
pub fn mean_data_background(sb: &Shoebox) -> f64 {
    let (mut s, mut n) = (0.0, 0usize);
    for (d, m) in sb.data.iter().zip(&sb.mask) {
        if m & BACKGROUND_USED != 0 {
            s += f64::from(*d);
            n += 1;
        }
    }
    if n > 0 { s / n as f64 } else { 0.0 }
}

/// [`rotation_background`] with the staged reference of its IRLS step.
pub fn rotation_background_reference(sb: &mut Shoebox) -> Result<(), String> {
    fit_background(sb, 1.345, 100, 10, poisson_step_reference, true)
}

/// One IRLS step `u / h` of the robust Poisson mean (see [`poisson_step_ordered`]).
type Step = fn(&[f64], f64, f64, f64, f64, f64) -> f64;

fn fit_background(
    sb: &mut Shoebox,
    c: f64,
    max_iter: usize,
    min_pixels: usize,
    step: Step,
    histogram: bool,
) -> Result<(), String> {
    thread_local! {
        /// The background pixels and their copy for the median, reused
        /// across boxes on a thread.
        static SCRATCH: std::cell::RefCell<(Vec<f64>, Vec<f64>)> = const {
            std::cell::RefCell::new((Vec::new(), Vec::new()))
        };
    }
    let mean = SCRATCH.with_borrow_mut(|(y, sorted)| {
        y.clear();
        for (d, &m) in sb.data.iter().zip(&sb.mask) {
            if is_background(m) {
                if *d < 0.0 {
                    return Err("negative background pixel".to_string());
                }
                y.push(f64::from(*d));
            }
        }
        if y.len() < min_pixels {
            return Err(format!("{} background pixels", y.len()));
        }
        if histogram && let Some(counts) = small_histogram(y) {
            let mid = y.len() / 2;
            let mut seen = 0;
            let m = counts
                .iter()
                .position(|&n| {
                    seen += n as usize;
                    seen > mid
                })
                .unwrap_or(0) as f64;
            let median = if m == 0.0 { 1.0 } else { m };
            // The distinct values and their counts, in increasing order.
            let bins: Vec<(f64, f64)> = (counts.iter().enumerate())
                .filter(|&(_, &n)| n > 0)
                .map(|(v, &n)| (v as f64, f64::from(n)))
                .collect();
            let n = y.len();
            return robust_poisson_mean(median, c, 1e-3, max_iter, |mu, svar, epsi1, b| {
                poisson_step_histogram(&bins, n, mu, svar, c, epsi1, b)
            });
        }
        let m = upper_median(y, sorted);
        let median = if m == 0.0 { 1.0 } else { m };
        robust_poisson_mean(median, c, 1e-3, max_iter, |mu, svar, epsi1, b| {
            step(y, mu, svar, c, epsi1, b)
        })
    })?;
    sb.background.fill(mean as f32);
    for m in sb.mask.iter_mut() {
        // Branch-free so it vectorises.
        *m |= u8::from(is_background(*m)) * BACKGROUND_USED;
    }
    Ok(())
}

/// The element at index `len / 2` of `y` in `f64::total_cmp` order. Small
/// non-negative integers (background counts, almost always) are counted in
/// a histogram; anything else falls back to selection on a copy in
/// `scratch`. Both give the same order statistic, up to the sign of zero.
fn upper_median(y: &[f64], scratch: &mut Vec<f64>) -> f64 {
    let mid = y.len() / 2;
    if let Some(counts) = small_histogram(y) {
        let mut seen = 0;
        for (value, &n) in counts.iter().enumerate() {
            seen += n as usize;
            if seen > mid {
                return value as f64;
            }
        }
    }
    scratch.clear();
    scratch.extend_from_slice(y);
    *scratch.select_nth_unstable_by(mid, f64::total_cmp).1
}

const BINS: usize = 256;

/// The counts of each value in `y` when every value is an integer in
/// `0..BINS`, else `None`.
fn small_histogram(y: &[f64]) -> Option<[u32; BINS]> {
    // Four histograms, so runs of one value don't serialise on one counter.
    let mut counts = [[0u32; BINS]; 4];
    let mut small = true;
    let mut add = |h: usize, v: f64| {
        // `v as usize` saturates, so the bin is in range only for 0..BINS.
        let bin = v as usize;
        small &= bin < BINS && bin as f64 == v;
        counts[h][bin.min(BINS - 1)] += 1;
    };
    let (groups, tail) = y.as_chunks::<4>();
    for g in groups {
        for (h, &v) in g.iter().enumerate() {
            add(h, v);
        }
    }
    for &v in tail {
        add(0, v);
    }
    (small && y.len() <= u32::MAX as usize)
        .then(|| std::array::from_fn(|v| counts.iter().map(|c| c[v]).sum()))
}

/// One IRLS step over the histogram of small integer counts: `Σ ψᵢ` as
/// `Σ_v n_v ψ(v)` over the distinct values in increasing order, then the
/// constant factors of [`finish_step`]. The same algebra as
/// [`poisson_step_lanes`] over the pixels; the last bits differ.
fn poisson_step_histogram(
    bins: &[(f64, f64)],
    n: usize,
    mu: f64,
    svar: f64,
    c: f64,
    epsi1: f64,
    b: f64,
) -> f64 {
    let inv = 1.0 / svar;
    let mut sum = 0.0;
    for &(v, count) in bins {
        sum += count * huber(v, mu, inv, c);
    }
    let n = n as f64;
    (sum - n * epsi1) * (mu * inv) / (n * b)
}

/// DIALS `RobustPoissonMean` (Cantoni & Ronchetti 2001, constant model).
fn robust_poisson_mean(
    mean0: f64,
    c: f64,
    tolerance: f64,
    max_iter: usize,
    step: impl Fn(f64, f64, f64, f64) -> f64,
) -> Result<f64, String> {
    let mut beta = mean0.ln();
    let mut niter = 0;
    while niter < max_iter {
        let mu = beta.exp();
        let dmu = beta.exp();
        let svar = mu.sqrt();
        let (epsi1, epsi2) = expectation(mu, svar, c);
        let b = epsi2 * dmu * dmu / svar;
        let u = step(mu, svar, epsi1, b);
        let error = (u * u / (beta * beta).max(1e-10)).sqrt();
        beta += u;
        if error < tolerance {
            break;
        }
        niter += 1;
    }
    if niter >= max_iter {
        return Err("background fit did not converge".into());
    }
    if !(beta > -300.0 && beta < 300.0) {
        return Err("background fit diverged".into());
    }
    Ok(beta.exp())
}

/// One IRLS step `u / h` with `u = Σ (ψᵢ − E[ψ])·μ/σ` and `h = Σ b`, in
/// DIALS' order, for the stills path. The rotation path
/// ([`poisson_step_lanes`]) sums ψ into [`LANES`] fixed lanes, pixel `i`
/// into lane `i % LANES`, then applies the constant factors once
/// ([`poisson_step_reference`] is its staged reference). The algebra is the
/// same; the last bits differ.
fn poisson_step_ordered(y: &[f64], mu: f64, svar: f64, c: f64, epsi1: f64, b: f64) -> f64 {
    let mut u = 0.0;
    let mut h = 0.0;
    for &yi in y {
        let res = (yi - mu) / svar;
        let psi = if res.abs() < c { res } else { res.signum() * c };
        u += (psi - epsi1) * mu / svar;
        h += b;
    }
    u / h
}

const LANES: usize = 8;

/// The fixed combination of the lanes and the constant factors.
#[inline(always)]
fn finish_step(l: [f64; LANES], n: usize, mu: f64, inv: f64, epsi1: f64, b: f64) -> f64 {
    let sum = ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]));
    let n = n as f64;
    (sum - n * epsi1) * (mu * inv) / (n * b)
}

#[inline(always)]
fn huber(yi: f64, mu: f64, inv: f64, c: f64) -> f64 {
    ((yi - mu) * inv).clamp(-c, c)
}

fn poisson_step_lanes(y: &[f64], mu: f64, svar: f64, c: f64, epsi1: f64, b: f64) -> f64 {
    let inv = 1.0 / svar;
    let (groups, tail) = y.as_chunks::<LANES>();
    let mut lanes = poisson_groups(groups, mu, inv, c);
    for (k, &yi) in tail.iter().enumerate() {
        lanes[k] += huber(yi, mu, inv, c);
    }
    finish_step(lanes, y.len(), mu, inv, epsi1, b)
}

fn poisson_groups(groups: &[[f64; LANES]], mu: f64, inv: f64, c: f64) -> [f64; LANES] {
    #[cfg(target_arch = "x86_64")]
    match quicken_accel::level() {
        // SAFETY: each dispatch arm checks the required CPU features.
        quicken_accel::Level::Avx512 => {
            return unsafe { poisson_groups_avx512(groups, mu, inv, c) };
        }
        // SAFETY: as above, for AVX2.
        quicken_accel::Level::Avx2 => return unsafe { poisson_groups_avx2(groups, mu, inv, c) },
        _ => {}
    }
    let mut lanes = [0.0; LANES];
    for group in groups {
        for k in 0..LANES {
            lanes[k] += huber(group[k], mu, inv, c);
        }
    }
    lanes
}

#[cfg(target_arch = "x86_64")]
macro_rules! poisson_groups_x86 {
    ($name:ident, $feature:literal, $width:literal, $splat:ident, $load:ident,
     $store:ident, $add:ident, $sub:ident, $mul:ident, $min:ident, $max:ident) => {
        #[target_feature(enable = $feature)]
        fn $name(groups: &[[f64; LANES]], mu: f64, inv: f64, c: f64) -> [f64; LANES] {
            use std::arch::x86_64::*;
            if !groups.is_empty() {
                assert!(-c <= c, "invalid Huber clamp bounds");
            }
            let (mu, inv, lower, upper) = ($splat(mu), $splat(inv), $splat(-c), $splat(c));
            let mut sums = [$splat(0.); LANES / $width];
            for group in groups {
                for (i, sum) in sums.iter_mut().enumerate() {
                    // SAFETY: each vector is entirely within the fixed-size array.
                    let y = unsafe { $load(group.as_ptr().add(i * $width)) };
                    let residual = $mul($sub(y, mu), inv);
                    // x86 min/max return the second operand on a tie or NaN.
                    let psi = $min(upper, $max(lower, residual));
                    *sum = $add(*sum, psi);
                }
            }
            let mut lanes = [0.; LANES];
            for (i, sum) in sums.into_iter().enumerate() {
                // SAFETY: each vector is entirely within the fixed-size array.
                unsafe { $store(lanes.as_mut_ptr().add(i * $width), sum) };
            }
            lanes
        }
    };
}

#[cfg(target_arch = "x86_64")]
poisson_groups_x86!(
    poisson_groups_avx2,
    "avx2",
    4,
    _mm256_set1_pd,
    _mm256_loadu_pd,
    _mm256_storeu_pd,
    _mm256_add_pd,
    _mm256_sub_pd,
    _mm256_mul_pd,
    _mm256_min_pd,
    _mm256_max_pd
);
#[cfg(target_arch = "x86_64")]
poisson_groups_x86!(
    poisson_groups_avx512,
    "avx512f",
    8,
    _mm512_set1_pd,
    _mm512_loadu_pd,
    _mm512_storeu_pd,
    _mm512_add_pd,
    _mm512_sub_pd,
    _mm512_mul_pd,
    _mm512_min_pd,
    _mm512_max_pd
);

/// The staged scalar reference for [`poisson_step_lanes`]: one pixel at a time.
fn poisson_step_reference(y: &[f64], mu: f64, svar: f64, c: f64, epsi1: f64, b: f64) -> f64 {
    let inv = 1.0 / svar;
    let mut lanes = [0.0; LANES];
    for (i, &yi) in y.iter().enumerate() {
        lanes[i % LANES] += huber(yi, mu, inv, c);
    }
    finish_step(lanes, y.len(), mu, inv, epsi1, b)
}

/// scitbx `glmtbx::expectation<poisson>`: `E[ψ]` and `E[ψ·(Y − μ)]/σ` terms.
fn expectation(mu: f64, svar: f64, c: f64) -> (f64, f64) {
    let j1 = (mu - c * svar).floor();
    let j2 = (mu + c * svar).floor();
    let p1 = poisson_pdf(mu, j1);
    let p2 = poisson_pdf(mu, j2);
    let p3 = poisson_cdf(mu, j1);
    let p4 = poisson_pdf(mu, j2 + 1.0);
    let p5 = poisson_cdf(mu, j2 + 1.0);
    let p6 = 1.0 - p5 + p4;
    let p7 = poisson_pdf(mu, j1 - 1.0);
    let p8 = poisson_pdf(mu, j2 - 1.0);
    let p9 = poisson_cdf(mu, j2 - 1.0);
    let p10 = p9 - p3 + p1;
    let epsi1 = c * (p6 - p3) + (mu / svar) * (p1 - p2);
    let epsi2 = c * (p1 + p2) + (mu * mu / (svar * svar * svar)) * (p10 / mu + p7 - p1 - p8 + p2);
    (epsi1, epsi2)
}

/// `mean_modelled_background`: the mean background over the pixels used.
pub fn mean_background(sb: &Shoebox) -> f64 {
    let (mut s, mut n) = (0.0, 0usize);
    for (b, m) in sb.background.iter().zip(&sb.mask) {
        if m & BACKGROUND_USED != 0 {
            s += f64::from(*b);
            n += 1;
        }
    }
    if n > 0 { s / n as f64 } else { 0.0 }
}

/// A summation-integrated intensity (DIALS `Summation<float>`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Summed {
    pub intensity: f64,
    pub variance: f64,
    pub background: f64,
    pub background_variance: f64,
    pub success: bool,
}

pub fn summation(sb: &Shoebox) -> Summed {
    let bg_code = VALID | BACKGROUND | BACKGROUND_USED;
    let (mut sum_p, mut sum_b) = (0f32, 0f32);
    let (mut n_signal, mut n_background) = (0usize, 0usize);
    let mut failed = false;
    // Selects, not branches: adding +0.0 leaves both sums unchanged, as they
    // start at +0.0 and so are never -0.0.
    for ((&d, &b), &m) in sb.data.iter().zip(&sb.background).zip(&sb.mask) {
        let foreground = m & FOREGROUND == FOREGROUND;
        let signal = foreground && m & (VALID | OVERLAPPED) == VALID;
        sum_p += if signal { d } else { 0.0 };
        sum_b += if signal { b } else { 0.0 };
        n_signal += usize::from(signal);
        failed |= foreground & !signal;
        n_background += usize::from(!foreground && m & bg_code == bg_code);
    }
    let success = !failed;
    let is = sum_p - sum_b;
    let m_n = if n_background > 0 {
        n_signal as f32 / n_background as f32
    } else {
        0.0
    };
    // `1.0` is a double literal in DIALS: the variances are evaluated in double, then
    // returned as float.
    let ib_var = f64::from(sum_b.abs()) * (1.0 + f64::from(m_n));
    Summed {
        intensity: f64::from(is),
        variance: f64::from((f64::from(is.abs()) + ib_var) as f32),
        background: f64::from(sum_b),
        background_variance: f64::from(ib_var as f32),
        success,
    }
}

/// A centroid (px) and its `mean_sq_error`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Centroid {
    pub px: V3,
    pub variance: V3,
}

/// DIALS `Shoebox::centroid_foreground_minus_background`: the background-subtracted,
/// positive, valid foreground pixels, weighted by value (`CentroidPoints`); the bbox
/// midpoint with zero variance if there are none.
pub fn centroid(sb: &Shoebox) -> Centroid {
    let code = VALID | FOREGROUND;
    let (xs, ys) = dims(sb);
    // Collect the points in (z, y, x) order into a reused per-thread buffer.
    thread_local! {
        static POINTS: std::cell::RefCell<Vec<(f32, V3)>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let [x0, x1, y0, y1, z0, z1] = sb.bbox.map(f64::from);
    let fallback = Centroid {
        px: [(x1 + x0) / 2.0, (y1 + y0) / 2.0, (z1 + z0) / 2.0],
        variance: [0.0; 3],
    };
    let zs = (sb.bbox[5] - sb.bbox[4]) as usize;
    let n_px = zs * ys * xs;
    let (data, background, mask) = (&sb.data[..n_px], &sb.background[..n_px], &sb.mask[..n_px]);
    POINTS.with_borrow_mut(|pts| {
        pts.clear();
        let mut k = 0;
        let (mut s32, mut q32) = (0f32, 0f32);
        let mut c = [0.0; 3];
        for z in 0..zs {
            for j in 0..ys {
                for i in 0..xs {
                    let v = data[k] - background[k];
                    let m = mask[k];
                    if m & code == code && m & OVERLAPPED == 0 && v > 0.0 {
                        let x = [i as f64 + 0.5, j as f64 + 0.5, z as f64 + 0.5];
                        // The sums run in point order, as over the list.
                        s32 += v;
                        q32 += v * v;
                        for a in 0..3 {
                            c[a] += f64::from(v) * x[a];
                        }
                        pts.push((v, x));
                    }
                    k += 1;
                }
            }
        }
        let (s, q) = (f64::from(s32), f64::from(q32));
        if pts.is_empty() || s <= 0.0 {
            return fallback;
        }
        let m = c.map(|c| c / s);
        let mut d = [0.0; 3];
        for (v, x) in pts.iter() {
            for a in 0..3 {
                d[a] += f64::from(*v) * ((x[a] - m[a]) * (x[a] - m[a]));
            }
        }
        let n = s * s - q;
        // `extract_centroid_object`: without an unbiased variance (one pixel), 1/12.
        let variance = if n > 0.0 {
            d.map(|d| d * s / n / s + 1.0 / 12.0)
        } else {
            [1.0 / 12.0; 3]
        };
        Centroid {
            px: [m[0] + x0, m[1] + y0, m[2] + z0],
            variance,
        }
    })
}

/// gaussian_rs `ComputeEsdBeamDivergence` over strong spots: for each spot, the
/// value-weighted variance of the angle between its pixels' beam vectors and its
/// `s1`; σ_D is the root mean of those variances. `None` if no spot qualifies.
pub fn beam_divergence(setup: &Setup, spots: &[(&Shoebox, V3)]) -> Option<f64> {
    let mut variances = Vec::new();
    for (sb, s1) in spots {
        let p: &PanelModel = &setup.panels[sb.panel as usize];
        let (xs, ys) = dims(sb);
        let (mut sv, mut sva2) = (0.0, 0.0);
        for j in 0..ys {
            for i in 0..xs {
                let k = j * xs + i;
                if sb.mask[k] == 0 {
                    continue;
                }
                let v = f64::from(sb.data[k]);
                let lab = p.pixel_lab([
                    f64::from(sb.bbox[0]) + i as f64 + 0.5,
                    f64::from(sb.bbox[2]) + j as f64 + 0.5,
                ]);
                let a = angle(lab, *s1);
                sv += v;
                sva2 += v * a * a;
            }
        }
        if sv > 1.0 {
            variances.push(sva2 / (sv - 1.0));
        }
    }
    (!variances.is_empty()).then(|| (variances.iter().sum::<f64>() / variances.len() as f64).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_median_matches_selection() {
        let select = |y: &[f64]| {
            let mut s = y.to_vec();
            let mid = s.len() / 2;
            *s.select_nth_unstable_by(mid, f64::total_cmp).1
        };
        let mut scratch = Vec::new();
        for n in [1usize, 2, 3, 10, 101, 1000] {
            for case in 0..6 {
                let y: Vec<f64> = (0..n)
                    .map(|i| {
                        let h = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
                        match case {
                            0 => (h % 4) as f64,
                            1 => (h % 256) as f64,
                            2 => (h % 300) as f64,
                            3 => (h % 7) as f64 + 0.5,
                            4 => {
                                if h.is_multiple_of(3) {
                                    -0.0
                                } else {
                                    (h % 2) as f64
                                }
                            }
                            _ => (h % 5) as f64 * 1e6,
                        }
                    })
                    .collect();
                let (got, want) = (upper_median(&y, &mut scratch), select(&y));
                // The caller maps both zeros to 1.
                assert!(got == want, "{case} {n}: {got} against {want}");
            }
        }
    }

    #[test]
    fn f32_overload_limit_matches_f64_compare() {
        let ds: Vec<f32> = [
            0.0,
            -0.0,
            1.0,
            65535.0,
            65535.5,
            65536.0,
            1e7,
            16777216.0,
            16777217.0,
            f32::MAX,
            f32::INFINITY,
            -1.0,
            f32::NAN,
            f32::MIN_POSITIVE,
        ]
        .into_iter()
        .flat_map(|d: f32| [d, d.next_up(), d.next_down()])
        .collect();
        for t in [
            0.0,
            -0.0,
            65535.0,
            65535.4,
            65535.5 + 1e-9,
            16777216.5,
            1e300,
            -1e300,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            1e-50,
            3.0e38,
            3.4028235e38 + 1e25,
        ] {
            let limit = f32_at_most(t);
            for &d in &ds {
                assert_eq!(d > limit, f64::from(d) > t, "{d} against {t}");
            }
        }
    }

    #[test]
    fn simple_background_uses_signed_values_and_excludes_masked_pixels() {
        let mut sb = allocate(0, [0, 4, 0, 1, 0, 1]);
        sb.data.copy_from_slice(&[-2.0, 8.0, 100.0, 100.0]);
        sb.mask.copy_from_slice(&[
            VALID | BACKGROUND,
            VALID | BACKGROUND,
            VALID | BACKGROUND | OVERLAPPED,
            BACKGROUND,
        ]);
        let [mse, dispersion] = simple_background(&mut sb, 2).unwrap();
        assert_eq!(sb.background, [3.0; 4]);
        assert_eq!(mean_background(&sb), 3.0);
        assert_eq!(sb.mask[2] & BACKGROUND_USED, 0);
        assert_eq!(sb.mask[3] & BACKGROUND_USED, 0);
        // Residuals -5 and 5; sample variance 50 over the mean 3.
        assert_eq!(mse, 25.0);
        assert_eq!(dispersion, f64::from((50.0f64 / 3.0) as f32));
    }

    #[test]
    fn simple_background_fails_as_dials_asserts() {
        // One pixel: the modeller fails before filling the background.
        let mut sb = allocate(0, [0, 2, 0, 1, 0, 1]);
        sb.data.copy_from_slice(&[4.0, 9.0]);
        sb.mask
            .copy_from_slice(&[VALID | BACKGROUND, VALID | FOREGROUND]);
        assert!(simple_background(&mut sb, 2).is_err());
        assert_eq!(sb.background, [0.0; 2]);
        // Below `min_pixels`: filled, pixels marked, still a failure.
        let mut sb = allocate(0, [0, 3, 0, 1, 0, 1]);
        sb.data.copy_from_slice(&[4.0, 6.0, 9.0]);
        sb.mask
            .copy_from_slice(&[VALID | BACKGROUND, VALID | BACKGROUND, VALID | FOREGROUND]);
        assert!(simple_background(&mut sb, 10).is_err());
        assert_eq!(sb.background, [5.0; 3]);
        assert_eq!(sb.mask[0] & BACKGROUND_USED, BACKGROUND_USED);
        // DIALS reports the data mean and zero statistics for the failure.
        let mut sb = allocate(0, [0, 3, 0, 1, 0, 1]);
        sb.data.copy_from_slice(&[4.0, 6.0, 9.0]);
        sb.mask
            .copy_from_slice(&[VALID | BACKGROUND, VALID | BACKGROUND, VALID | FOREGROUND]);
        let (ok, stats) = RotationBackground::Simple.apply(&mut sb);
        assert!(!ok);
        assert_eq!(
            stats,
            BackgroundStats {
                mean: 5.0,
                mse: 0.0,
                dispersion: 0.0
            }
        );
    }

    #[test]
    fn auto_background_needs_unit_gain_pads() {
        use RotationBackground::{Glm, Simple};
        assert_eq!(RotationBackground::auto([(1.0, "SENSOR_PAD")]), Glm);
        assert_eq!(
            RotationBackground::auto([(1.0, "SENSOR_PAD"), (1.0, "SENSOR_CCD")]),
            Simple
        );
        assert_eq!(RotationBackground::auto([(2.4, "SENSOR_PAD")]), Simple);
        assert_eq!(
            RotationBackground::auto([(1.0 + 1e-9, "SENSOR_PAD")]),
            Simple
        );
    }

    #[test]
    fn rotation_glm_matches_reference() {
        let pixels: Vec<_> = (0..513)
            .map(|i| match i % 7 {
                0 => 0.0,
                1 => 1000.0,
                _ => (i * 37 % 97) as f64 / 8.0,
            })
            .collect();
        for n in (10..40).chain(510..=513) {
            let y = &pixels[..n];
            for mu in [0.125_f64, 1.0, 5.0, 100.0] {
                let (s, c, e, b) = (mu.sqrt(), 1.345, 0.0123, 0.456);
                let lanes = poisson_step_lanes(y, mu, s, c, e, b);
                assert_eq!(
                    lanes.to_bits(),
                    poisson_step_reference(y, mu, s, c, e, b).to_bits()
                );
                // The same step as DIALS' order, to rounding.
                let ordered = poisson_step_ordered(y, mu, s, c, e, b);
                assert!((lanes - ordered).abs() <= 1e-12 * ordered.abs().max(1.0));
                let fit = |step: Step| {
                    robust_poisson_mean(mu, 1.345, 1e-3, 100, |m, s, e, b| {
                        step(y, m, s, 1.345, e, b)
                    })
                    .unwrap()
                };
                let (a, d) = (fit(poisson_step_lanes), fit(poisson_step_ordered));
                assert!((a - d).abs() <= 1e-9 * d, "{a} {d}");
            }
        }
    }

    #[test]
    fn histogram_step_matches_pixel_step() {
        for n in [10usize, 37, 512, 5000] {
            let y: Vec<f64> = (0..n)
                .map(|i| ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 59) as f64)
                .collect();
            let counts = small_histogram(&y).unwrap();
            let bins: Vec<(f64, f64)> = (counts.iter().enumerate())
                .filter(|&(_, &k)| k > 0)
                .map(|(v, &k)| (v as f64, f64::from(k)))
                .collect();
            for mu in [0.125_f64, 1.0, 5.0, 100.0] {
                let (s, c, e, b) = (mu.sqrt(), 1.345, 0.0123, 0.456);
                let h = poisson_step_histogram(&bins, n, mu, s, c, e, b);
                let lanes = poisson_step_lanes(&y, mu, s, c, e, b);
                assert!(
                    (h - lanes).abs() <= 1e-12 * lanes.abs().max(1.0),
                    "{h} {lanes}"
                );
            }
        }
        assert!(small_histogram(&[1.0, 2.5]).is_none());
        assert!(small_histogram(&[1.0, 256.0]).is_none());
    }

    #[test]
    fn glm_flat_background() {
        // A flat background of 3 with one hot pixel: the robust mean ignores it.
        let mut sb = allocate(0, [0, 5, 0, 5, 0, 1]);
        sb.data.fill(3.0);
        sb.data[12] = 400.0;
        sb.mask.fill(VALID | BACKGROUND);
        glm_background(&mut sb, 1.345, 100, 10).unwrap();
        assert!((sb.background[0] - 3.0).abs() < 0.2, "{}", sb.background[0]);
        assert_eq!(sb.mask[0], VALID | BACKGROUND | BACKGROUND_USED);
    }

    #[test]
    fn summation_and_centroid() {
        let mut sb = allocate(0, [10, 13, 20, 23, 0, 1]);
        sb.mask.fill(VALID | BACKGROUND | BACKGROUND_USED);
        sb.background.fill(1.0);
        sb.data.fill(1.0);
        sb.mask[4] = VALID | FOREGROUND;
        sb.data[4] = 11.0;
        let s = summation(&sb);
        assert_eq!(s.intensity, 10.0);
        assert!(s.success);
        assert!((s.variance - (10.0 + 1.0 * (1.0 + 1.0 / 8.0))).abs() < 1e-6);
        let c = centroid(&sb);
        // One pixel: its centre, and no unbiased variance.
        assert_eq!(c.px, [11.5, 21.5, 0.5]);
        assert_eq!(c.variance, [1.0 / 12.0; 3]);
    }
}
