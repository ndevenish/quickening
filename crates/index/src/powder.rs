//! Which of a few candidate cells a serial dataset has: the powder likelihood
//! (docs/indexing.md §2).
//!
//! Each spot's `q` is either on one of the candidate's powder lines or in a smooth
//! background. With `b(q)` the smoothed density of all spots and `C(q)` the candidate's
//! comb of lines normalised to a local mean of 1, a spot's density is
//! `b(q)·(1 + w·(C(q) − 1))`; `b` cancels against the null model (`w = 0`), so a spot
//! adds `ln(1 + w·(C(q) − 1))` to the log-likelihood ratio. Each frame's wavelength scale
//! `κ` (shot-to-shot jitter) is integrated out on a grid; the beam-centre offset, a
//! global q scale (distance and mean wavelength), `w` and the line width are fitted per
//! candidate.

use rayon::prelude::*;

use crate::cell::{Candidate, Lines};
use crate::geometry::Spot;

/// Model settings (docs/indexing.md §2.6).
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// The q window (Å⁻¹) of the spots used.
    pub q_min: f64,
    pub q_max: f64,
    /// q ranges (Å⁻¹) left out (ice and other rings).
    pub exclude: Vec<(f64, f64)>,
    /// Prior 1σ of the beam-centre offset (px).
    pub beam_centre_sigma: f64,
    /// Prior 1σ of the global ln q scale (distance and mean wavelength).
    pub scale_sigma: f64,
    /// Relative rms shot-to-shot wavelength jitter.
    pub jitter: f64,
    /// Relative rms bandwidth within a shot (lines widen by `q·bandwidth`).
    pub bandwidth: f64,
    /// The starting line width (Å⁻¹) from the spot-position error.
    pub sigma_q: f64,
}

impl Settings {
    /// Whether a spot at `q` is used.
    pub fn keeps(&self, q: f64) -> bool {
        q >= self.q_min && q <= self.q_max && !self.exclude.iter().any(|&(a, b)| q >= a && q <= b)
    }
}

/// The frames' spots, inside the q window.
#[derive(Debug, Clone, Default)]
pub struct Pool {
    pub frames: Vec<Vec<Spot>>,
}

impl Pool {
    pub fn n_spots(&self) -> usize {
        self.frames.iter().map(Vec::len).sum()
    }

    /// Every `n`th frame, at most `max` frames.
    fn subsample(&self, max: usize) -> Pool {
        let step = self.frames.len().div_ceil(max.max(1)).max(1);
        Pool {
            frames: self.frames.iter().step_by(step).cloned().collect(),
        }
    }
}

impl Pool {
    /// Write the pool and the settings (a debugging dump, read back by
    /// [`Pool::read`] for `examples/cells_fit.rs`): little-endian, magic `QCPOOL1\0`,
    /// 8 settings f64, the exclusion count (u32) and pairs (f64), the frame count
    /// (u32), then per frame its spot count (u32) and `q, gx, gy` (f32) per spot.
    pub fn write(&self, s: &Settings, path: &std::path::Path) -> std::io::Result<()> {
        let mut b: Vec<u8> = b"QCPOOL1\0".to_vec();
        for v in [
            s.q_min,
            s.q_max,
            s.beam_centre_sigma,
            s.scale_sigma,
            s.jitter,
            s.bandwidth,
            s.sigma_q,
            0.0,
        ] {
            b.extend(v.to_le_bytes());
        }
        b.extend((s.exclude.len() as u32).to_le_bytes());
        for &(lo, hi) in &s.exclude {
            b.extend(lo.to_le_bytes());
            b.extend(hi.to_le_bytes());
        }
        b.extend((self.frames.len() as u32).to_le_bytes());
        for f in &self.frames {
            b.extend((f.len() as u32).to_le_bytes());
            for sp in f {
                for v in [sp.q, sp.gx, sp.gy] {
                    b.extend(v.to_le_bytes());
                }
            }
        }
        std::fs::write(path, b)
    }

    /// Read a [`Pool::write`] dump.
    pub fn read(path: &std::path::Path) -> std::io::Result<(Pool, Settings)> {
        struct Cursor(Vec<u8>, usize);
        impl Cursor {
            fn take<const N: usize>(&mut self) -> std::io::Result<[u8; N]> {
                let v = self
                    .0
                    .get(self.1..self.1 + N)
                    .and_then(|v| v.try_into().ok())
                    .ok_or_else(|| std::io::Error::other("truncated pool dump"))?;
                self.1 += N;
                Ok(v)
            }
            fn f64(&mut self) -> std::io::Result<f64> {
                Ok(f64::from_le_bytes(self.take()?))
            }
            fn f32(&mut self) -> std::io::Result<f32> {
                Ok(f32::from_le_bytes(self.take()?))
            }
            fn len(&mut self) -> std::io::Result<usize> {
                Ok(u32::from_le_bytes(self.take()?) as usize)
            }
        }
        let mut c = Cursor(std::fs::read(path)?, 0);
        if &c.take::<8>()? != b"QCPOOL1\0" {
            return Err(std::io::Error::other("not a quicken pool dump"));
        }
        let mut v = [0.0; 8];
        for x in &mut v {
            *x = c.f64()?;
        }
        let n_ex = c.len()?;
        let mut exclude = Vec::with_capacity(n_ex);
        for _ in 0..n_ex {
            exclude.push((c.f64()?, c.f64()?));
        }
        let n = c.len()?;
        let mut frames = Vec::with_capacity(n);
        for _ in 0..n {
            let m = c.len()?;
            let mut f = Vec::with_capacity(m);
            for _ in 0..m {
                f.push(Spot {
                    q: c.f32()?,
                    gx: c.f32()?,
                    gy: c.f32()?,
                });
            }
            frames.push(f);
        }
        Ok((
            Pool { frames },
            Settings {
                q_min: v[0],
                q_max: v[1],
                exclude,
                beam_centre_sigma: v[2],
                scale_sigma: v[3],
                jitter: v[4],
                bandwidth: v[5],
                sigma_q: v[6],
            },
        ))
    }
}

/// The smoothed density of all spots' q, `b(q)`, on a fixed grid.
#[derive(Debug, Clone)]
pub struct Background {
    q0: f64,
    step: f64,
    density: Vec<f64>,
}

impl Background {
    const BINS: usize = 48;

    pub fn new(pool: &Pool, s: &Settings) -> Background {
        let step = (s.q_max - s.q_min) / Self::BINS as f64;
        let mut count = vec![0f64; Self::BINS];
        for sp in pool.frames.iter().flatten() {
            let b = ((f64::from(sp.q) - s.q_min) / step) as usize;
            if let Some(c) = count.get_mut(b) {
                *c += 1.0;
            }
        }
        // Per unit q, over the part of each bin that is used.
        let mut density: Vec<f64> = (0..Self::BINS)
            .map(|b| {
                let (lo, hi) = (s.q_min + b as f64 * step, s.q_min + (b + 1) as f64 * step);
                let excluded: f64 = s
                    .exclude
                    .iter()
                    .map(|&(a, c)| (c.min(hi) - a.max(lo)).max(0.0))
                    .sum();
                let used = (step - excluded).max(step * 0.05);
                count[b] / used
            })
            .collect();
        // Smooth twice with [1 2 1]/4, wide against the line spacing.
        for _ in 0..2 {
            let d = density.clone();
            for b in 0..Self::BINS {
                let l = d[b.saturating_sub(1)];
                let r = d[(b + 1).min(Self::BINS - 1)];
                density[b] = 0.25 * l + 0.5 * d[b] + 0.25 * r;
            }
        }
        Background {
            q0: s.q_min,
            step,
            density,
        }
    }

    pub fn at(&self, q: f64) -> f64 {
        let x = ((q - self.q0) / self.step - 0.5).clamp(0.0, (self.density.len() - 1) as f64);
        let i = (x as usize).min(self.density.len() - 2);
        let f = x - i as f64;
        self.density[i] * (1.0 - f) + self.density[i + 1] * f
    }
}

/// `C(q)/Z` on a grid: the candidate's comb of lines, normalised so that its mean
/// over the spots' background `b` is 1 inside the window. 1 outside the grid.
#[derive(Debug, Clone)]
struct Comb {
    q0: f64,
    inv_step: f64,
    c: Vec<f32>,
}

impl Comb {
    /// `binned`: the lines merged into bins much narrower than any line width
    /// ([`bin_lines`]), so a big cell's comb costs no more than a small one's.
    fn new(binned: &[(f64, f64)], sigma: f64, s: &Settings, bg: &Background) -> Comb {
        let (lo, hi) = (s.q_min * 0.9, s.q_max * 1.1);
        let step = (sigma / 4.0).max((hi - lo) / 400_000.0);
        let n = ((hi - lo) / step) as usize + 2;
        let mut acc = vec![0f64; n];
        let norm = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
        for &(q, m) in binned {
            let sg = sigma.hypot(q * s.bandwidth);
            let (a, b) = (q - 5.0 * sg, q + 5.0 * sg);
            if b < lo || a > hi {
                continue;
            }
            let i0 = ((a - lo) / step).max(0.0) as usize;
            let i1 = (((b - lo) / step) as usize + 1).min(n - 1);
            let h = m * norm / sg;
            for (i, v) in acc.iter_mut().enumerate().take(i1 + 1).skip(i0) {
                let z = (lo + i as f64 * step - q) / sg;
                *v += h * (-0.5 * z * z).exp();
            }
        }
        // High-pass: divide by the comb's own mean over ±HIGH_PASS line widths, so a
        // candidate gains only from spots concentrated on its lines relative to their
        // neighbourhood, never from slow changes of the spot density (masks, gaps, the
        // beamstop) that the smooth background misses. Where there are no lines, 1.
        let mut prefix = Vec::with_capacity(n + 1);
        prefix.push(0.0);
        for v in &acc {
            prefix.push(prefix.last().copied().unwrap_or(0.0) + v);
        }
        let raw = acc.clone();
        let floor = 1e-12 * h_max(&raw);
        for (i, v) in acc.iter_mut().enumerate() {
            let q = lo + i as f64 * step;
            let h = ((HIGH_PASS * sigma.hypot(q * s.bandwidth) / step) as usize).max(1);
            let (a, b) = (i.saturating_sub(h), (i + h + 1).min(n));
            let mean = (prefix[b] - prefix[a]) / (b - a) as f64;
            *v = if mean > floor { raw[i] / mean } else { 1.0 };
        }
        // Z = ∫b·C / ∫b over the window.
        let (mut num, mut den) = (0.0, 0.0);
        for (i, v) in acc.iter().enumerate() {
            let q = lo + i as f64 * step;
            if s.keeps(q) {
                let b = bg.at(q);
                num += b * v;
                den += b;
            }
        }
        let z = if num > 0.0 { num / den } else { 1.0 };
        Comb {
            q0: lo,
            inv_step: 1.0 / step,
            c: acc.iter().map(|v| (v / z) as f32).collect(),
        }
    }

    fn at(&self, q: f64) -> f64 {
        let x = (q - self.q0) * self.inv_step;
        if x.is_nan() || x < 0.0 {
            return 1.0;
        }
        let i = x as usize;
        match (self.c.get(i), self.c.get(i + 1)) {
            (Some(&a), Some(&b)) => {
                let f = x - i as f64;
                f64::from(a) * (1.0 - f) + f64::from(b) * f
            }
            _ => 1.0,
        }
    }
}

/// Fitted parameters of one candidate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Params {
    /// Beam-centre offset (px): the true centre is the header's plus this.
    pub dx: f64,
    pub dy: f64,
    /// Global q scale (the q of the header geometry times this).
    pub scale: f64,
    /// Fraction of the spots on the lines.
    pub w: f64,
    /// Line width (Å⁻¹).
    pub sigma: f64,
}

/// Bounds of the line width, ln of a multiple of [`Settings::sigma_q`].
const MIN_LN_SIGMA: f64 = -1.5;
const MAX_LN_SIGMA: f64 = 1.0;

/// Half-width of the comb's high-pass normalisation, in line widths.
const HIGH_PASS: f64 = 3.0;

fn h_max(v: &[f64]) -> f64 {
    v.iter().copied().fold(0.0, f64::max)
}

/// Merge lines into bins of `width` (multiplicity-weighted mean q, summed
/// multiplicity).
fn bin_lines(lines: &Lines, width: f64) -> Vec<(f64, f64)> {
    let mut out: Vec<(f64, f64, i64)> = Vec::new();
    for (&q, &m) in lines.q.iter().zip(&lines.multiplicity) {
        let b = (q / width) as i64;
        let m = f64::from(m);
        match out.last_mut() {
            Some(last) if last.2 == b => {
                last.0 += q * m;
                last.1 += m;
            }
            _ => out.push((q * m, m, b)),
        }
    }
    out.into_iter().map(|(qm, m, _)| (qm / m, m)).collect()
}

/// The parameters as an unconstrained vector, for the minimiser.
fn pack(p: &Params, sigma0: f64) -> [f64; 5] {
    [
        p.dx,
        p.dy,
        p.scale.ln(),
        (p.w / (1.0 - p.w)).ln(),
        (p.sigma / sigma0).ln(),
    ]
}

fn unpack(v: &[f64; 5], sigma0: f64) -> Params {
    Params {
        dx: v[0],
        dy: v[1],
        scale: v[2].exp(),
        w: 1.0 / (1.0 + (-v[3]).exp()),
        sigma: sigma0 * v[4].clamp(MIN_LN_SIGMA, MAX_LN_SIGMA).exp(),
    }
}

/// The per-frame wavelength-scale grid: `(ln weight, κ)`.
fn kappa_grid(s: &Settings, sigma: f64) -> Vec<(f64, f64)> {
    if s.jitter <= 0.0 {
        return vec![(0.0, 1.0)];
    }
    // Fine enough that a line at q_max moves by at most σ/2 between points.
    let n = ((6.0 * s.jitter * s.q_max / (0.5 * sigma)).ceil() as usize).clamp(2, 30) | 1;
    let z: Vec<f64> = (0..n)
        .map(|i| -3.0 + 6.0 * i as f64 / (n - 1) as f64)
        .collect();
    let lw: Vec<f64> = z.iter().map(|z| -0.5 * z * z).collect();
    let lse = log_sum_exp(&lw);
    z.iter()
        .zip(&lw)
        .map(|(z, l)| (l - lse, 1.0 + s.jitter * z))
        .collect()
}

fn log_sum_exp(v: &[f64]) -> f64 {
    let m = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return m;
    }
    m + v.iter().map(|x| (x - m).exp()).sum::<f64>().ln()
}

/// One frame's log-likelihood ratio against the null.
fn frame_llr(
    spots: &[Spot],
    comb: &Comb,
    p: &Params,
    kappa: &[(f64, f64)],
    buf: &mut Vec<f64>,
) -> f64 {
    buf.clear();
    for &(lw, k) in kappa {
        let ks = k * p.scale;
        let sum: f64 = spots
            .iter()
            .map(|s| (1.0 + p.w * (comb.at(ks * s.q_at(p.dx, p.dy)) - 1.0)).ln())
            .sum();
        buf.push(lw + sum);
    }
    log_sum_exp(buf)
}

/// A candidate's model over a pool.
#[derive(Debug)]
pub struct Model<'a> {
    pub lines: Lines,
    binned: Vec<(f64, f64)>,
    settings: &'a Settings,
    background: &'a Background,
}

impl<'a> Model<'a> {
    pub fn new(c: &Candidate, settings: &'a Settings, background: &'a Background) -> Model<'a> {
        // Room for the scale search and the widest lines.
        let q_max = settings.q_max * 1.15 + 20.0 * settings.sigma_q;
        let lines = Lines::new(&c.cell, &c.group, q_max);
        let binned = bin_lines(&lines, settings.sigma_q * MIN_LN_SIGMA.exp() / 8.0);
        Model {
            lines,
            binned,
            settings,
            background,
        }
    }

    fn comb(&self, sigma: f64) -> Comb {
        Comb::new(&self.binned, sigma, self.settings, self.background)
    }

    fn log_prior(&self, p: &Params) -> f64 {
        let s = self.settings;
        let bc = s.beam_centre_sigma.max(1e-3);
        let sc = s.scale_sigma.max(1e-6);
        -0.5 * ((p.dx * p.dx + p.dy * p.dy) / (bc * bc) + (p.scale.ln() / sc).powi(2))
    }

    /// Per-frame log-likelihood ratios against the null.
    pub fn per_frame(&self, pool: &Pool, p: &Params) -> Vec<f64> {
        let comb = self.comb(p.sigma);
        let kappa = kappa_grid(self.settings, p.sigma);
        pool.frames
            .par_iter()
            .map_init(Vec::new, |buf, f| frame_llr(f, &comb, p, &kappa, buf))
            .collect()
    }

    fn total(&self, pool: &Pool, comb: &Comb, kappa: &[(f64, f64)], p: &Params) -> f64 {
        pool.frames
            .par_iter()
            .map_init(Vec::new, |buf, f| frame_llr(f, comb, p, kappa, buf))
            .sum()
    }

    /// Log posterior (up to a constant) at `p`.
    pub fn objective(&self, pool: &Pool, p: &Params) -> f64 {
        let comb = self.comb(p.sigma);
        let kappa = kappa_grid(self.settings, p.sigma);
        self.total(pool, &comb, &kappa, p) + self.log_prior(p)
    }

    /// Fit the beam-centre offset, global scale, `w` and line width: a grid search on
    /// the pooled histogram of a subsample of frames, with broadened lines; then
    /// Nelder–Mead on the per-frame model from the best grid points, on the subsample
    /// and then on up to four times as many frames.
    pub fn fit(&self, pool: &Pool, search_frames: usize) -> Fit {
        self.fit_inner(pool, search_frames, None)
    }

    /// [`Model::fit`] with the beam-centre offset fixed at `(dx, dy)` (px), as for
    /// decoys fitted at their candidate's geometry.
    pub fn fit_at(&self, pool: &Pool, search_frames: usize, dx: f64, dy: f64) -> Fit {
        self.fit_inner(pool, search_frames, Some((dx, dy)))
    }

    /// Minimise the negated log posterior from `start`, over all five parameters or,
    /// with `fixed`, with the beam-centre offset held.
    fn minimise(
        &self,
        pool: &Pool,
        start: &Params,
        steps: [f64; 5],
        max_evals: usize,
        fixed: bool,
    ) -> ([f64; 5], f64) {
        let sigma0 = self.settings.sigma_q;
        let v0 = pack(start, sigma0);
        if fixed {
            let full = |v: &[f64; 3]| [v0[0], v0[1], v[0], v[1], v[2]];
            let (v, f) = nelder_mead(
                |v| -self.objective(pool, &unpack(&full(v), sigma0)),
                [v0[2], v0[3], v0[4]],
                [steps[2], steps[3], steps[4]],
                max_evals * 3 / 5,
            );
            (full(&v), f)
        } else {
            nelder_mead(
                |v| -self.objective(pool, &unpack(v, sigma0)),
                v0,
                steps,
                max_evals,
            )
        }
    }

    fn fit_inner(&self, pool: &Pool, search_frames: usize, offset: Option<(f64, f64)>) -> Fit {
        let s = self.settings;
        let sub = pool.subsample(search_frames);
        let sigma0 = s.sigma_q;
        // Lines 4× wider and widened by the jitter, so the search steps can be coarse
        // and the frames pooled.
        let wide = 4.0 * sigma0;
        let mut ws = s.clone();
        ws.bandwidth = s.bandwidth.hypot(s.jitter);
        let comb = Comb::new(&self.binned, wide, &ws, self.background);
        let grad = median_gradient(&sub);
        let scale_step = 0.5 * wide / s.q_max;
        let scale_range = (3.0 * s.scale_sigma).max(scale_step);
        let bc_step = (0.5 * wide / grad.max(1e-12)).max(0.5);
        let bc_range = 2.0 * s.beam_centre_sigma;
        let n_s = ((2.0 * scale_range / scale_step).ceil() as usize + 1).min(401);
        let n_b = ((2.0 * bc_range / bc_step).ceil() as usize + 1).clamp(1, 25);
        let axis = |n: usize, r: f64| -> Vec<f64> {
            if n <= 1 {
                vec![0.0]
            } else {
                (0..n)
                    .map(|i| -r + 2.0 * r * i as f64 / (n - 1) as f64)
                    .collect()
            }
        };
        let (ls, bs) = (axis(n_s, scale_range), axis(n_b, bc_range));
        let centres: Vec<(f64, f64)> = match offset {
            Some(o) => vec![o],
            None => bs
                .iter()
                .flat_map(|&x| bs.iter().map(move |&y| (x, y)))
                .collect(),
        };
        let h_step = wide / 4.0;
        let (h_lo, h_hi) = (s.q_min * 0.95, s.q_max * 1.05);
        let n_h = ((h_hi - h_lo) / h_step) as usize + 1;
        let w0 = 0.2;
        let mut grid: Vec<(f64, Params)> = centres
            .par_iter()
            .flat_map_iter(|&(dx, dy)| {
                let mut hist = vec![0f64; n_h];
                for sp in sub.frames.iter().flatten() {
                    let b = ((sp.q_at(dx, dy) - h_lo) / h_step) as usize;
                    if let Some(h) = hist.get_mut(b) {
                        *h += 1.0;
                    }
                }
                let comb = &comb;
                let hist = hist;
                ls.iter()
                    .map(move |&l| {
                        let sc = l.exp();
                        let v: f64 = hist
                            .iter()
                            .enumerate()
                            .filter(|(_, n)| **n > 0.0)
                            .map(|(b, n)| {
                                let q = sc * (h_lo + (b as f64 + 0.5) * h_step);
                                n * (1.0 + w0 * (comb.at(q) - 1.0)).ln()
                            })
                            .sum();
                        let p = Params {
                            dx,
                            dy,
                            scale: sc,
                            w: w0,
                            sigma: wide,
                        };
                        (v + self.log_prior(&p), p)
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        grid.sort_by(|a, b| b.0.total_cmp(&a.0));
        // The best few distinct starts.
        let mut starts: Vec<Params> = Vec::new();
        for (_, p) in &grid {
            let distinct = starts.iter().all(|q| {
                (p.scale.ln() - q.scale.ln()).abs() > 1.5 * scale_step
                    || (p.dx - q.dx).hypot(p.dy - q.dy) > 1.5 * bc_step
            });
            if distinct {
                starts.push(*p);
            }
            if starts.len() == 2 {
                break;
            }
        }
        let steps = [
            (bc_step / 2.0).min(s.beam_centre_sigma.max(0.05)),
            (bc_step / 2.0).min(s.beam_centre_sigma.max(0.05)),
            scale_step / 2.0,
            1.0,
            0.7,
        ];
        let mut best: Option<([f64; 5], f64)> = None;
        for st in starts {
            let (v, fv) = self.minimise(&sub, &st, steps, 200, offset.is_some());
            if best.is_none_or(|b| fv < b.1) {
                best = Some((v, fv));
            }
        }
        let (v, _) = best.unwrap_or((pack(&grid[0].1, sigma0), 0.0));
        let polish = pool.subsample(4 * search_frames);
        let (v, _) = self.minimise(
            &polish,
            &unpack(&v, sigma0),
            steps.map(|x| x / 3.0),
            120,
            offset.is_some(),
        );
        let params = unpack(&v, sigma0);
        let per_frame = self.per_frame(pool, &params);
        Fit {
            params,
            llr: per_frame.iter().sum(),
            log_prior: self.log_prior(&params),
            per_frame,
        }
    }
}

/// Median `|∇q|` per pixel of the spots.
fn median_gradient(pool: &Pool) -> f64 {
    let mut g: Vec<f64> = pool
        .frames
        .iter()
        .flatten()
        .map(|s| f64::from(s.gx).hypot(f64::from(s.gy)))
        .collect();
    if g.is_empty() {
        return 0.0;
    }
    let m = g.len() / 2;
    *g.select_nth_unstable_by(m, f64::total_cmp).1
}

/// A candidate's fit.
#[derive(Debug, Clone, PartialEq)]
pub struct Fit {
    pub params: Params,
    /// Log-likelihood ratio against no lattice, summed over frames.
    pub llr: f64,
    pub log_prior: f64,
    pub per_frame: Vec<f64>,
}

/// Nelder–Mead minimisation of `f` from `x0` with initial steps `step`.
fn nelder_mead<const N: usize>(
    f: impl Fn(&[f64; N]) -> f64,
    x0: [f64; N],
    step: [f64; N],
    max_evals: usize,
) -> ([f64; N], f64) {
    let mut pts: Vec<([f64; N], f64)> = Vec::with_capacity(N + 1);
    pts.push((x0, f(&x0)));
    for i in 0..N {
        let mut x = x0;
        x[i] += step[i];
        pts.push((x, f(&x)));
    }
    let mut evals = N + 1;
    while evals < max_evals {
        pts.sort_by(|a, b| a.1.total_cmp(&b.1));
        let spread = pts[N].1 - pts[0].1;
        if spread.abs() < 1e-6 * (1.0 + pts[0].1.abs()) {
            break;
        }
        let mut c = [0.0; N];
        for p in &pts[..N] {
            for i in 0..N {
                c[i] += p.0[i] / N as f64;
            }
        }
        let at = |t: f64| -> [f64; N] {
            let mut x = [0.0; N];
            for i in 0..N {
                x[i] = c[i] + t * (pts[N].0[i] - c[i]);
            }
            x
        };
        let xr = at(-1.0);
        let fr = f(&xr);
        evals += 1;
        if fr < pts[0].1 {
            let xe = at(-2.0);
            let fe = f(&xe);
            evals += 1;
            pts[N] = if fe < fr { (xe, fe) } else { (xr, fr) };
        } else if fr < pts[N - 1].1 {
            pts[N] = (xr, fr);
        } else {
            let (xc, fc) = if fr < pts[N].1 {
                let x = at(-0.5);
                (x, f(&x))
            } else {
                let x = at(0.5);
                (x, f(&x))
            };
            evals += 1;
            if fc < pts[N].1.min(fr) {
                pts[N] = (xc, fc);
            } else {
                let best = pts[0].0;
                for p in pts.iter_mut().skip(1) {
                    for i in 0..N {
                        p.0[i] = best[i] + 0.5 * (p.0[i] - best[i]);
                    }
                    p.1 = f(&p.0);
                    evals += 1;
                }
            }
        }
    }
    pts.sort_by(|a, b| a.1.total_cmp(&b.1));
    pts.swap_remove(0)
}

/// How the best candidate compares with the runner-up.
#[derive(Debug, Clone, PartialEq)]
pub struct Comparison {
    /// Indices into the fits, best first by log-likelihood ratio.
    pub order: Vec<usize>,
    /// Posterior probabilities (equal priors), per fit; overconfident when spots
    /// are not independent (see `delta_low`).
    pub posterior: Vec<f64>,
    /// ln Bayes factor of the best over the runner-up.
    pub delta: f64,
    /// Its 5th percentile over a bootstrap of frames.
    pub delta_low: f64,
}

/// Rank the fits; the bootstrap resamples whole frames (`n_boot` times).
pub fn compare(fits: &[&Fit], n_boot: usize) -> Comparison {
    let score = |f: &Fit| f.llr + f.log_prior;
    let mut order: Vec<usize> = (0..fits.len()).collect();
    order.sort_by(|&a, &b| score(fits[b]).total_cmp(&score(fits[a])));
    let scores: Vec<f64> = fits.iter().map(|f| score(f)).collect();
    let lse = log_sum_exp(&scores);
    let posterior = scores.iter().map(|s| (s - lse).exp()).collect();
    let (delta, delta_low) = match order[..] {
        [a, b, ..] => margin(fits[a], fits[b], n_boot),
        _ => (f64::INFINITY, f64::INFINITY),
    };
    Comparison {
        order,
        posterior,
        delta,
        delta_low,
    }
}

/// ln Bayes factor of `a` over `b` (log posteriors), and its 5th percentile over a
/// bootstrap of whole frames (`n_boot` times); negative when `b` scores better.
pub fn margin(a: &Fit, b: &Fit, n_boot: usize) -> (f64, f64) {
    let d: Vec<f64> = a
        .per_frame
        .iter()
        .zip(&b.per_frame)
        .map(|(x, y)| x - y)
        .collect();
    let n = d.len();
    let prior = a.log_prior - b.log_prior;
    let delta = a.llr + a.log_prior - (b.llr + b.log_prior);
    if n == 0 {
        return (delta, delta);
    }
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut sums: Vec<f64> = (0..n_boot)
        .map(|_| {
            (0..n)
                .map(|_| {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    d[(rng % n as u64) as usize]
                })
                .sum::<f64>()
        })
        .collect();
    sums.sort_by(f64::total_cmp);
    let low = sums.get(n_boot / 20).map_or(f64::NAN, |s| s + prior);
    (delta, low)
}

/// How alike two candidates' line patterns are: the largest correlation of their
/// combs (minus 1, weighted by the background) over relative q scales within ±3σ of
/// the scale prior. Near 1: this test can't tell them apart.
pub fn similarity(a: &Model, b: &Model) -> f64 {
    let s = a.settings;
    let (ca, cb) = (a.comb(s.sigma_q), b.comb(s.sigma_q));
    let n = 2000;
    let qs: Vec<f64> = (0..n)
        .map(|i| s.q_min + (s.q_max - s.q_min) * (i as f64 + 0.5) / n as f64)
        .filter(|&q| s.keeps(q))
        .collect();
    let range = (3.0 * s.scale_sigma).max(1e-4);
    let steps = ((2.0 * range * s.q_max / (0.25 * s.sigma_q)).ceil() as usize).clamp(1, 2000);
    let mut best = f64::NEG_INFINITY;
    for k in 0..=steps {
        let t = (-range + 2.0 * range * k as f64 / steps as f64).exp();
        let (mut xy, mut xx, mut yy) = (0.0, 0.0, 0.0);
        for &q in &qs {
            let w = a.background.at(q);
            let (x, y) = (ca.at(q) - 1.0, cb.at(q * t) - 1.0);
            xy += w * x * y;
            xx += w * x * x;
            yy += w * y * y;
        }
        if xx > 0.0 && yy > 0.0 {
            best = best.max(xy / (xx * yy).sqrt());
        }
    }
    best
}

/// `n` decoys of a candidate for calibration (docs/indexing.md §2.5): wrong cells of
/// the same kind. Same space group, so the same absences and multiplicities, and so
/// about as many lines; the free cell parameters of its lattice system moved. Non-cubic
/// decoys change shape at about the same volume (edges moved 6–12% apart, the
/// isotropic part removed, angles by 2–5°); a cubic cell has only its edge, which moves
/// 2.5–4.5 scale-prior σ (at least 6%), beyond what the fitted scale reaches.
/// Deterministic.
pub fn decoys(c: &Candidate, n: usize, scale_sigma: f64) -> Vec<Candidate> {
    let [a, b, cc, al, be, ga] = c.cell.params;
    let near = |x: f64, y: f64| (x - y).abs() < 1e-3 * x.max(y);
    // Which edges and angles are free; equal edges share one parameter.
    #[derive(Clone, Copy, PartialEq)]
    enum System {
        Triclinic,
        Monoclinic,
        Orthorhombic,
        Tetragonal,
        Hexagonal,
        Rhombohedral,
        Cubic,
    }
    let system = match c.group.number {
        1..=2 => System::Triclinic,
        3..=15 => System::Monoclinic,
        16..=74 => System::Orthorhombic,
        75..=142 => System::Tetragonal,
        143..=167 if near(a, b) && near(b, cc) && !near(ga, 120.0) => System::Rhombohedral,
        143..=194 => System::Hexagonal,
        _ => System::Cubic,
    };
    let mut rng = 0x2545_f491_4f6c_dd1du64;
    let mut u = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let sign = |x: f64| if x < 0.5 { -1.0 } else { 1.0 };
        // ln factors of a, b, c.
        let e: [f64; 3] = match system {
            System::Cubic => {
                let lo = (2.5 * scale_sigma).max(0.06);
                let f = sign(u()) * (lo + 0.8 * lo * u());
                [f; 3]
            }
            System::Tetragonal | System::Hexagonal => {
                // a moves t, c moves −2t: the volume is kept.
                let t = sign(u()) * (0.06 + 0.06 * u()) / 3.0;
                [t, t, -2.0 * t]
            }
            System::Rhombohedral => [0.0; 3],
            _ => {
                let mut e = [u() - 0.5, u() - 0.5, u() - 0.5];
                let mean = e.iter().sum::<f64>() / 3.0;
                e.iter_mut().for_each(|x| *x -= mean);
                let spread = h_max(&e) - e.iter().copied().fold(0.0, f64::min);
                if spread < 1e-3 {
                    continue;
                }
                let k = (0.06 + 0.06 * u()) / spread;
                e.map(|x| x * k)
            }
        };
        let mut d = |deg: f64| sign(u()) * (2.0 + 3.0 * u()) + deg;
        let angles = match system {
            System::Triclinic => [d(al), d(be), d(ga)],
            System::Monoclinic => [al, d(be), ga],
            System::Rhombohedral => {
                let x = d(al);
                [x; 3]
            }
            _ => [al, be, ga],
        };
        let p = [
            a * e[0].exp(),
            b * e[1].exp(),
            cc * e[2].exp(),
            angles[0],
            angles[1],
            angles[2],
        ];
        if let Ok(cell) = crate::cell::UnitCell::new(p) {
            out.push(Candidate {
                name: format!("{}~{}", c.name, out.len() + 1),
                cell,
                group: c.group.clone(),
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cell::UnitCell;
    use crate::geometry::FlatPanel;
    use crate::symmetry::SpaceGroup;

    struct Rng(u64);
    impl Rng {
        fn u(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn normal(&mut self) -> f64 {
            (-2.0 * self.u().max(1e-300).ln()).sqrt()
                * (2.0 * std::f64::consts::PI * self.u()).cos()
        }
    }

    /// A random rotation matrix (uniform quaternion).
    fn rotation(r: &mut Rng) -> [[f64; 3]; 3] {
        let (u1, u2, u3) = (r.u(), r.u(), r.u());
        let tau = 2.0 * std::f64::consts::PI;
        let (a, b) = ((1.0 - u1).sqrt(), u1.sqrt());
        let (x, y, z, w) = (
            a * (tau * u2).sin(),
            a * (tau * u2).cos(),
            b * (tau * u3).sin(),
            b * (tau * u3).cos(),
        );
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ],
            [
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ],
            [
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ]
    }

    /// Stills of `cell` on a 2000² detector whose true beam centre is `offset` px from
    /// the header's, with shot-to-shot wavelength jitter and 30% noise spots.
    fn stills(
        cell: &UnitCell,
        group: &SpaceGroup,
        frames: usize,
        offset: (f64, f64),
        jitter: f64,
    ) -> (FlatPanel, Pool) {
        let header = FlatPanel::normal(150.0, 0.1, (1000.0, 1000.0), 1.0);
        let q_max = 0.35;
        let b = cell.b_matrix();
        let lim = |i: usize| (q_max * cell.params[i]) as i32;
        let mut hkl = Vec::new();
        for h in -lim(0)..=lim(0) {
            for k in -lim(1)..=lim(1) {
                for l in -lim(2)..=lim(2) {
                    let r = [h, k, l];
                    if r != [0; 3] && cell.q2(r) <= q_max * q_max && !group.is_absent(r) {
                        hkl.push(r.map(f64::from));
                    }
                }
            }
        }
        let mut rng = Rng(12345);
        let mut pool = Pool::default();
        for _ in 0..frames {
            let lambda = 1.0 * (1.0 + jitter * rng.normal());
            let truth =
                FlatPanel::normal(150.0, 0.1, (1000.0 + offset.0, 1000.0 + offset.1), lambda);
            let u = rotation(&mut rng);
            let mut spots = Vec::new();
            for h in &hkl {
                let qc: Vec<f64> = (0..3)
                    .map(|i| (0..3).map(|j| b[i][j] * h[j]).sum())
                    .collect();
                let q: Vec<f64> = (0..3)
                    .map(|i| (0..3).map(|j| u[i][j] * qc[j]).sum())
                    .collect();
                let s1 = [0, 1, 2].map(|i| truth.s0[i] + q[i]);
                let k = (s1[0] * s1[0] + s1[1] * s1[1] + s1[2] * s1[2]).sqrt();
                if (k - 1.0 / lambda).abs() > 0.0006 {
                    continue;
                }
                if let Some((x, y)) = truth.project(s1)
                    && (0.0..2000.0).contains(&x)
                    && (0.0..2000.0).contains(&y)
                {
                    spots.push((x + 0.3 * rng.normal(), y + 0.3 * rng.normal()));
                }
            }
            let n_noise = spots.len() * 3 / 10;
            for _ in 0..n_noise {
                spots.push((2000.0 * rng.u(), 2000.0 * rng.u()));
            }
            pool.frames
                .push(spots.iter().map(|&(x, y)| header.spot(x, y)).collect());
        }
        (header, pool)
    }

    #[test]
    fn picks_the_true_cell_and_recovers_the_geometry() {
        let ccp = Candidate::parse("CcP: 51.7 76.6 107.4 90 90 90 P212121", "").unwrap();
        let tdo = Candidate::parse("TDO_31: 114.3 114.3 98.2 90 90 120 P3121", "").unwrap();
        let hewl = Candidate::parse("hewl: 77.4 77.4 37.5 90 90 90 P43212", "").unwrap();
        let (header, mut pool) = stills(&ccp.cell, &ccp.group, 300, (1.5, -1.0), 0.002);
        let sigma_q = 0.3 * header.spot(1500.0, 1000.0).gx.abs() as f64;
        let settings = Settings {
            q_min: 0.01,
            q_max: 0.25,
            exclude: vec![],
            beam_centre_sigma: 3.0,
            scale_sigma: 0.005,
            jitter: 0.002,
            bandwidth: 0.0,
            sigma_q,
        };
        for f in &mut pool.frames {
            f.retain(|s| settings.keeps(f64::from(s.q)));
        }
        assert!(pool.n_spots() > 10_000, "{}", pool.n_spots());
        let bg = Background::new(&pool, &settings);
        let models: Vec<Model> = [&ccp, &tdo, &hewl]
            .iter()
            .map(|c| Model::new(c, &settings, &bg))
            .collect();
        let fits: Vec<Fit> = models.iter().map(|m| m.fit(&pool, 150)).collect();
        let cmp = compare(&fits.iter().collect::<Vec<_>>(), 200);
        assert_eq!(cmp.order[0], 0, "{fits:#?}");
        assert!(cmp.delta_low > 4.6, "{cmp:?}");
        let p = fits[0].params;
        assert!(
            (p.dx - 1.5).abs() < 0.3 && (p.dy + 1.0).abs() < 0.3,
            "{p:?}"
        );
        assert!((p.scale - 1.0).abs() < 0.001, "{p:?}");
        assert!(p.w > 0.4, "{p:?}");
        assert!(similarity(&models[0], &models[1]) < 0.5);
        // Calibration: the true cell stands out from its decoys; a wrong one doesn't.
        let over_decoys = |c: &Candidate, f: &Fit| {
            let ds: Vec<Fit> = decoys(c, 4, settings.scale_sigma)
                .iter()
                .map(|d| Model::new(d, &settings, &bg).fit(&pool, 150))
                .collect();
            let top = ds
                .iter()
                .max_by(|a, b| (a.llr + a.log_prior).total_cmp(&(b.llr + b.log_prior)))
                .unwrap();
            let m = compare(&[f, top], 200);
            if m.order[0] == 0 {
                m.delta_low
            } else {
                -m.delta
            }
        };
        let ccp_low = over_decoys(&ccp, &fits[0]);
        assert!(ccp_low > 4.6, "{ccp_low}");
        let hewl_low = over_decoys(&hewl, &fits[2]);
        assert!(hewl_low < 4.6, "{hewl_low}");
    }
}

/// Which of one frame's spots lie on a ring: at least `min` spots (and 4× the frame's
/// mean density) within `width_px` pixels' worth of q. One crystal puts at most a few
/// spots on a powder line per frame; a ring (ice, salt, the sample holder, a powder)
/// puts many, and its constant q would look like a lattice line to every candidate.
pub fn ring_spots(spots: &[Spot], width_px: f64, min: usize) -> Vec<bool> {
    let n = spots.len();
    let mut on = vec![false; n];
    if n < min || min == 0 {
        return on;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| spots[a].q.total_cmp(&spots[b].q));
    let q = |i: usize| f64::from(spots[order[i]].q);
    let mut g: Vec<f64> = spots
        .iter()
        .map(|s| f64::from(s.gx).hypot(f64::from(s.gy)))
        .collect();
    let mid = n / 2;
    let grad = *g.select_nth_unstable_by(mid, f64::total_cmp).1;
    let width = width_px * grad;
    let range = (q(n - 1) - q(0)).max(width);
    let need = min.max((4.0 * n as f64 * width / range).ceil() as usize);
    let mut j = 0;
    for i in 0..n {
        while j < n && q(j) - q(i) <= width {
            j += 1;
        }
        if j - i >= need {
            for k in i..j {
                on[order[k]] = true;
            }
        }
    }
    on
}

#[cfg(test)]
mod ring_tests {
    use super::*;

    #[test]
    fn finds_a_ring_not_scattered_spots() {
        let g = 1e-3_f32;
        // 60 spots spread over q 0.02–0.32, and 12 on a ring at q 0.2022–0.2033.
        let mut spots: Vec<Spot> = (0..60)
            .map(|i| Spot {
                q: 0.02 + 0.005 * i as f32,
                gx: g,
                gy: 0.0,
            })
            .collect();
        spots.extend((0..12).map(|i| Spot {
            q: 0.2022 + 0.0001 * i as f32,
            gx: 0.0,
            gy: g,
        }));
        let on = ring_spots(&spots, 2.0, 6);
        assert_eq!(on[60..].iter().filter(|&&b| b).count(), 12);
        assert_eq!(on[..60].iter().filter(|&&b| b).count(), 0);
        assert!(ring_spots(&spots[..60], 2.0, 6).iter().all(|&b| !b));
    }
}

#[cfg(test)]
mod decoy_tests {
    use super::*;

    #[test]
    fn decoys_keep_the_lattice_system_and_change_the_pattern() {
        let cands = [
            "51.7 76.6 107.4 90 90 90 P212121",
            "77.4 77.4 37.5 90 90 90 P43212",
            "114.3 114.3 98.2 90 90 120 P3121",
            "50 50 50 80 80 80 R3:R",
            "51.0 51.0 51.0 90 90 90 I213",
            "40 50 60 90 105 90 C2",
            "40 50 60 80 95 110 P1",
        ];
        for s in cands {
            let c = Candidate::parse(s, "x").unwrap();
            let ds = decoys(&c, 8, 0.022);
            assert_eq!(ds.len(), 8);
            let [a, b, cc, al, be, ga] = c.cell.params;
            for d in &ds {
                let [da, db, dc, dal, dbe, dga] = d.cell.params;
                assert_eq!(d.group, c.group, "{s}");
                let same = |x: f64, y: f64, dx: f64, dy: f64| (x == y) == ((dx - dy).abs() < 1e-9);
                // Equal edges and fixed angles stay so.
                assert!(
                    same(a, b, da, db) && same(b, cc, db, dc),
                    "{s}: {:?}",
                    d.cell.params
                );
                for (x, dx) in [(al, dal), (be, dbe), (ga, dga)] {
                    if x == 90.0 || x == 120.0 {
                        assert_eq!(x, dx, "{s}: {:?}", d.cell.params);
                    }
                }
                // Not a rescaled copy within reach of the scale fit.
                let e = [(da / a).ln(), (db / b).ln(), (dc / cc).ln()];
                let spread = h_max(&e) - e.iter().copied().fold(f64::INFINITY, f64::min);
                let angle = (dal - al).abs().max((dbe - be).abs()).max((dga - ga).abs());
                assert!(
                    spread > 0.05 || angle >= 2.0 || e[0].abs() >= 0.06,
                    "{s}: {:?}",
                    d.cell.params
                );
            }
            // Deterministic and not all alike.
            assert_eq!(ds, decoys(&c, 8, 0.022));
            assert!(ds.windows(2).any(|w| w[0].cell != w[1].cell));
        }
    }
}
