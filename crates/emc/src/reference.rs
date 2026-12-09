//! Scalar EMC reference. Frames are scored independently, then accumulated into one
//! shard's numerator and denominator, ready for a future cross-shard reduction.

use crate::model::{Model, gather, splat};
use crate::prior::Priors;
use crate::quaternion::{M3, mat_vec, matrix};
use crate::sampling::Sampling;
use crate::store::{FrameStore, SparseFrame};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Posterior {
    pub orientation: u32,
    pub probability: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrameFit {
    /// The scale the map update uses, fitted under the Poisson likelihood.
    pub scale: f32,
    pub posterior: Vec<Posterior>,
    /// The scale orientations are scored at, when it differs from `scale`: fitted
    /// under the capped likelihood (`Options::cap`). A scale fitted under the cap
    /// ignores the strongest pixels, so it ranks orientations better and builds a worse
    /// map (docs/quicken-emc-parity.md).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score_scale: Option<f32>,
}

impl FrameFit {
    pub fn initial(frame: &SparseFrame) -> Self {
        let excess = frame.peaks.iter().map(|p| p.excess).sum::<f64>();
        let scale = if frame.peaks.is_empty() {
            1.
        } else {
            (excess / frame.peaks.len() as f64) as f32
        };
        Self {
            scale: scale.max(1e-6),
            posterior: Vec::new(),
            score_scale: None,
        }
    }

    /// The scale orientations are scored at.
    pub fn score_scale(&self) -> f32 {
        self.score_scale.unwrap_or(self.scale)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Update {
    #[default]
    ExpectedSplit,
    InterpolatedSplit,
    UniformTomograms,
    SignedTomograms,
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub d_min: f64,
    pub beta: f32,
    pub epsilon: f32,
    pub fit_scale: bool,
    pub update: Update,
    /// Most a pixel's term K·log(1 + φW/b) − c·φW may add to a score, in nats:
    /// infinite for the Poisson likelihood. One bright spot under a strong reflection
    /// otherwise outweighs the rest of a still's pattern (docs/quicken-emc-parity.md).
    pub cap: f32,
    /// Counts above this are clipped in the matrix screen's sums; infinite for none.
    pub screen_clip: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Diagnostics {
    pub relative_change: f64,
    pub information: f64,
    /// The untempered log likelihood relative to background only. For a restricted
    /// search this is a lower bound on the global marginal log likelihood.
    pub log_likelihood: f64,
    /// Per-frame entropy in store order, with absent entries for inactive frames.
    pub entropy: Vec<Option<f32>>,
    /// Per-frame log evidence against background only, log Σ_j w_j·exp(L_j) over the
    /// scored orientations, in store order with absent entries for inactive frames.
    /// A frame no orientation explains scores near or below zero.
    #[serde(default)]
    pub evidence: Vec<Option<f64>>,
    /// Number of distinct MAP samples used by the active frames.
    pub map_orientations: usize,
    pub scored_pairs: u64,
    pub photon_orientation_pairs: u64,
}

pub(crate) struct FrameData {
    pub(crate) photons: Vec<(usize, f32, f32)>,
    pub(crate) masked: Vec<usize>,
}

pub(crate) struct Scored {
    pub(crate) fit: FrameFit,
    pub(crate) likelihood: f64,
    pub(crate) information: f64,
    pub(crate) entropy: f32,
    pub(crate) pairs: u64,
}

pub(crate) struct Problem<'a> {
    pub(crate) model: &'a Model,
    pub(crate) store: &'a FrameStore,
    pub(crate) rotations: Vec<M3>,
    pub(crate) pixels: usize,
    pub(crate) signal_sum: Vec<f64>,
    pub(crate) options: Options,
}

fn background(value: f64) -> f32 {
    // A zero annular estimate is possible for finite data. Regularize the
    // background at a negligible positive count so all hypotheses have finite scores.
    (value as f32).max(1e-12)
}

fn log_ratio(signal: f32, bg: f32) -> f32 {
    libm::log1pf(signal / bg)
}

/// One photon pixel's share of the score, K·log(1 + s/b), with its net term
/// K·log(1 + s/b) − c·s held at most `cap` (`penalty` is c·s, which the integral
/// subtracts). The CUDA kernels compute the same in the same order.
pub(crate) fn photon_term(count: f32, signal: f32, bg: f32, penalty: f32, cap: f32) -> f32 {
    let term = count * log_ratio(signal, bg);
    if term - penalty > cap {
        cap + penalty
    } else {
        term
    }
}

/// Most orientations a scale fit uses.
const SCALE_ORIENTATIONS: usize = 256;

/// The orientations a frame's scale is fitted over: the most probable ones holding
/// 1 − 10⁻⁴ of the posterior mass, at most [`SCALE_ORIENTATIONS`], renormalised. The
/// fit costs orientations × photons per bisection step, and a near-dense frame with a
/// broad posterior (thousands of orientations, 5·10⁵ photon entries on galileo) took
/// hours. A broad posterior barely constrains φ, so its tail is dropped. Ties keep the
/// posterior's order; the kept set is returned in that order.
pub(crate) fn scale_support(posterior: &[Posterior]) -> std::borrow::Cow<'_, [Posterior]> {
    if posterior.len() <= 1 {
        return std::borrow::Cow::Borrowed(posterior);
    }
    let mut order: Vec<usize> = (0..posterior.len()).collect();
    order.sort_by(|&a, &b| {
        posterior[b]
            .probability
            .total_cmp(&posterior[a].probability)
            .then(a.cmp(&b))
    });
    let total: f64 = posterior.iter().map(|p| f64::from(p.probability)).sum();
    let mut mass = 0.;
    let mut kept = 0;
    for &i in &order {
        if kept == SCALE_ORIENTATIONS || mass >= (1. - 1e-4) * total {
            break;
        }
        mass += f64::from(posterior[i].probability);
        kept += 1;
    }
    if kept == posterior.len() {
        return std::borrow::Cow::Borrowed(posterior);
    }
    let mut keep = order[..kept].to_vec();
    keep.sort_unstable();
    std::borrow::Cow::Owned(
        keep.into_iter()
            .map(|i| Posterior {
                orientation: posterior[i].orientation,
                probability: (f64::from(posterior[i].probability) / mass) as f32,
            })
            .collect(),
    )
}

fn bisect(mut low: f32, mut high: f32, derivative: impl Fn(f32) -> f64) -> f32 {
    for _ in 0..32 {
        let mid = low + (high - low) * 0.5;
        if mid == low || mid == high {
            break;
        }
        if derivative(mid) > 0. {
            low = mid;
        } else {
            high = mid;
        }
    }
    low + (high - low) * 0.5
}

impl<'a> Problem<'a> {
    pub(crate) fn fixed(
        model: &'a Model,
        store: &'a FrameStore,
        sampling: &Sampling,
        d_min: f64,
    ) -> Result<Self, String> {
        let pixels = store.table.prefix_for(d_min);
        if !d_min.is_finite()
            || d_min < model.d_min
            || pixels == 0
            || store.info.d_min.is_some_and(|d| d_min < d)
        {
            return Err("invalid fixed-posterior resolution".into());
        }
        Ok(Problem {
            model,
            store,
            rotations: sampling.quats.iter().copied().map(matrix).collect(),
            pixels,
            signal_sum: Vec::new(),
            options: Options {
                d_min,
                beta: 1.,
                epsilon: 1.,
                fit_scale: false,
                update: Update::ExpectedSplit,
                cap: f32::INFINITY,
                screen_clip: f32::INFINITY,
            },
        })
    }

    /// The expected-split volumes of the included frames under their fixed posteriors and
    /// scales; with `cuda` (and the problem's sampling), from the CUDA compress pass.
    pub(crate) fn fixed_volumes(
        &self,
        fits: &[FrameFit],
        include: impl Fn(usize) -> bool + Sync,
        #[cfg(feature = "cuda")] cuda: Option<(&crate::cuda::Cuda, &Sampling)>,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        if fits.len() != self.store.frames.len()
            || fits.iter().any(|fit| {
                !fit.scale.is_finite()
                    || fit.scale < 0.
                    || fit.posterior.iter().any(|p| {
                        p.orientation as usize >= self.rotations.len()
                            || !p.probability.is_finite()
                            || p.probability < 0.
                    })
            })
        {
            return Err("invalid fixed EMC fits".into());
        }
        #[cfg(feature = "cuda")]
        if let Some((cuda, sampling)) = cuda {
            let fits: Vec<FrameFit> = fits
                .iter()
                .enumerate()
                .map(|(i, fit)| {
                    let mut fit = fit.clone();
                    if !include(i) || fit.scale <= 0. {
                        fit.posterior.clear();
                    }
                    fit
                })
                .collect();
            let searches: Vec<Option<Vec<u32>>> = fits
                .iter()
                .map(|fit| {
                    (!fit.posterior.is_empty()).then(|| {
                        let mut row: Vec<u32> =
                            fit.posterior.iter().map(|p| p.orientation).collect();
                        row.sort_unstable();
                        row
                    })
                })
                .collect();
            if searches.iter().all(Option::is_none) {
                let n = self.model.values.len();
                return Ok((vec![0.; n], vec![0.; n]));
            }
            let problem = Problem {
                model: self.model,
                store: self.store,
                rotations: self.rotations.clone(),
                pixels: self.pixels,
                signal_sum: Vec::new(),
                options: self.options,
            };
            // The compress pass scores nothing, so no orientation is needed.
            let (volumes, _) = crate::cuda::StreamFrames::new(cuda).run(
                problem,
                sampling,
                &fits,
                &searches,
                &vec![false; sampling.len()],
                &Execution::new(Pass::Compress, None),
            )?;
            return volumes.ok_or_else(|| "the CUDA compress pass returned no volumes".into());
        }
        let scored: Vec<_> = fits
            .iter()
            .enumerate()
            .map(|(i, fit)| {
                (include(i) && fit.scale > 0. && !fit.posterior.is_empty()).then(|| Scored {
                    fit: fit.clone(),
                    likelihood: 0.,
                    information: 0.,
                    entropy: 0.,
                    pairs: 0,
                })
            })
            .collect();
        let data: Vec<_> = self
            .store
            .frames
            .par_iter()
            .zip(&scored)
            .map(|(frame, fit)| fit.as_ref().map(|_| self.frame(frame)))
            .collect();
        Ok(self.split(&data, &scored, false, true))
    }

    pub(crate) fn frame(&self, f: &SparseFrame) -> FrameData {
        let end = self.pixels as u32;
        let ones = &f.ones[..f.ones.partition_point(|&i| i < end)];
        let multi = f.multi.partition_point(|&i| i < end);
        let counts = ones.iter().map(|&i| (i, 1)).chain(
            f.multi[..multi]
                .iter()
                .copied()
                .zip(f.multi_count.iter().copied()),
        );
        self.frame_from_counts(f, counts)
    }

    pub(crate) fn frame_from_counts(
        &self,
        f: &SparseFrame,
        counts: impl Iterator<Item = (u32, u32)>,
    ) -> FrameData {
        let end = self.pixels as u32;
        let masked = &f.masked[..f.masked.partition_point(|&i| i < end)];
        let photons = counts
            .filter(|&(i, _)| masked.binary_search(&i).is_err())
            .map(|(i, count)| {
                (
                    i as usize,
                    count as f32,
                    background(self.store.background_at(f, i)),
                )
            })
            .collect();
        FrameData {
            photons,
            masked: masked.iter().map(|&i| i as usize).collect(),
        }
    }

    fn w(&self, j: usize, i: usize) -> f32 {
        self.model
            .sample(mat_vec(&self.rotations[j], self.store.table.q[i]))
    }

    fn correction(&self, i: usize) -> f32 {
        self.store.table.correction[i] as f32
    }

    fn integral(&self, j: usize, data: &FrameData) -> f32 {
        let masked: f64 = data
            .masked
            .iter()
            .map(|&i| f64::from(self.correction(i) * self.w(j, i)))
            .sum();
        (self.signal_sum[j] - masked).max(0.) as f32
    }

    pub(crate) fn log_score(
        &self,
        data: &FrameData,
        scale: f32,
        index: usize,
        log_prior: f32,
    ) -> f64 {
        let cap = self.options.cap;
        let photons: f64 = data
            .photons
            .iter()
            .map(|&(i, count, bg)| {
                let signal = scale * self.w(index, i);
                let penalty = self.correction(i) * signal;
                f64::from(photon_term(count, signal, bg, penalty, cap))
            })
            .sum();
        f64::from(log_prior) + photons - f64::from(scale * self.integral(index, data))
    }

    fn score(
        &self,
        data: &FrameData,
        fit: &FrameFit,
        search: &[u32],
        weights: &[f64],
        offsets: &[f32],
    ) -> Scored {
        let scale = fit.score_scale();
        let cutoff = libm::logf(self.options.epsilon);
        let relative = |score: f64, max: f64| self.options.beta * (score - max) as f32;
        let mut max = f64::NEG_INFINITY;
        let mut marginal = 0.;
        let mut kept = Vec::new();
        for (i, &j) in search.iter().enumerate() {
            let index = j as usize;
            let log_prior =
                libm::logf(weights[index] as f32) + offsets.get(i).copied().unwrap_or(0.);
            let score = self.log_score(data, scale, index, log_prior);
            if score > max {
                marginal *= f64::from(libm::expf((max - score) as f32));
                max = score;
                kept.retain(|&(_, score, _)| relative(score, max) >= cutoff);
            }
            marginal += f64::from(libm::expf((score - max) as f32));
            if relative(score, max) >= cutoff {
                kept.push((j, score, log_prior));
            }
        }
        let mut total = 0.;
        for (_, score, _) in &mut kept {
            *score = f64::from(libm::expf(relative(*score, max)));
            total += *score;
        }
        let mut entropy = 0.;
        let mut information = 0.;
        let posterior: Vec<_> = kept
            .into_iter()
            .map(|(orientation, p, log_prior)| {
                let probability = (p / total) as f32;
                let log_p = libm::logf(probability);
                entropy -= probability * log_p;
                information += f64::from(probability * (log_p - log_prior));
                Posterior {
                    orientation,
                    probability,
                }
            })
            .collect();
        let (scale, score_scale) = if self.options.fit_scale {
            self.scales(data, &posterior)
        } else {
            (fit.scale, fit.score_scale)
        };
        Scored {
            fit: FrameFit {
                scale,
                posterior,
                score_scale,
            },
            likelihood: max + marginal.ln(),
            information,
            entropy,
            pairs: search.len() as u64,
        }
    }

    /// The Poisson scale for the map update, and the capped one to score at when the
    /// likelihood is capped.
    pub(crate) fn scales(&self, data: &FrameData, posterior: &[Posterior]) -> (f32, Option<f32>) {
        let cap = self.options.cap;
        (
            self.scale_with(data, posterior, f32::INFINITY),
            (cap < f32::INFINITY).then(|| self.scale_with(data, posterior, cap)),
        )
    }

    /// The scale fit with each pixel's net term capped at `cap` nats.
    pub(crate) fn scale_with(&self, data: &FrameData, posterior: &[Posterior], cap: f32) -> f32 {
        let posterior = scale_support(posterior);
        let posterior = &posterior[..];
        let mut integral = 0.;
        let mut terms = Vec::new();
        for p in posterior {
            let j = p.orientation as usize;
            integral += f64::from(p.probability * self.integral(j, data));
            for &(i, k, bg) in &data.photons {
                let w = self.w(j, i);
                if w > 0. {
                    terms.push((p.probability, k, bg / w, self.correction(i) * w));
                }
            }
        }
        // A pixel whose net term is capped at this scale adds nothing to the score's
        // slope: its photon term's slope is replaced by the c·W the integral takes off.
        // Each pixel's capped term is concave in φ, so the slope still falls with φ.
        let derivative = |scale: f32| {
            terms
                .iter()
                .map(|&(p, k, ratio, cw)| {
                    if cap < f32::INFINITY && k * libm::log1pf(scale / ratio) - cw * scale > cap {
                        f64::from(p * cw)
                    } else {
                        f64::from(p * k) / f64::from(scale + ratio)
                    }
                })
                .sum::<f64>()
                - integral
        };
        if integral <= 0. || derivative(0.) <= 0. {
            return 0.;
        }
        // Ignoring background gives an upper bound on the nonnegative optimum. Under a
        // cap a capped pixel's c·W can exceed K/φ there, so the fit may stop at it.
        let upper = (terms
            .iter()
            .map(|&(p, k, ..)| f64::from(p * k))
            .sum::<f64>()
            / integral) as f32;
        bisect(0., upper, derivative)
    }

    fn split(
        &self,
        data: &[Option<FrameData>],
        scored: &[Option<Scored>],
        uniform: bool,
        voxel_split: bool,
    ) -> (Vec<f32>, Vec<f32>) {
        let n = self.model.values.len();
        let mut numerator = vec![0.; n];
        let mut denominator = vec![0.; n];
        let by_orientation = self.assignments(scored);
        let exposure: Vec<f64> = by_orientation
            .iter()
            .map(|assigned| {
                assigned
                    .iter()
                    .map(|&(_, p, scale)| f64::from(p) * f64::from(scale))
                    .sum()
            })
            .collect();
        for (data, fit) in data.iter().zip(scored) {
            if let (Some(data), Some(scored)) = (data, fit) {
                let scale = scored.fit.scale;
                for p in &scored.fit.posterior {
                    let j = p.orientation as usize;
                    let weight = if uniform && exposure[j] > 0. {
                        p.probability / exposure[j] as f32
                    } else {
                        p.probability
                    };
                    for &(i, k, bg) in &data.photons {
                        let stencil = self
                            .model
                            .stencil(mat_vec(&self.rotations[j], self.store.table.q[i]));
                        let signal = scale * gather(&self.model.values, &stencil);
                        // For the exact voxel E-step, K is partitioned among the
                        // background and the eight contributing voxels. Factor
                        // out the individual old voxel values until compression.
                        let fraction = if voxel_split { scale } else { signal } / (bg + signal);
                        splat(&mut numerator, &stencil, weight * k * fraction);
                    }
                }
            }
        }
        let mut masked_exposure = vec![0.0; self.pixels];
        for (j, (&exposure, assigned)) in exposure.iter().zip(&by_orientation).enumerate() {
            if exposure == 0. {
                continue;
            }
            for &(k, p, scale) in assigned {
                for &i in &data[k].as_ref().unwrap().masked {
                    masked_exposure[i] += f64::from(p) * f64::from(scale);
                }
            }
            for (i, masked) in masked_exposure.iter_mut().enumerate() {
                let exposure_here = (exposure - *masked).max(0.);
                *masked = 0.;
                if exposure_here == 0. {
                    continue;
                }
                let weight = if uniform {
                    exposure_here / exposure
                } else {
                    exposure_here
                };
                let stencil = self
                    .model
                    .stencil(mat_vec(&self.rotations[j], self.store.table.q[i]));
                splat(
                    &mut denominator,
                    &stencil,
                    self.correction(i) * weight as f32,
                );
            }
        }
        (numerator, denominator)
    }

    fn assignments(&self, scored: &[Option<Scored>]) -> Vec<Vec<(usize, f32, f32)>> {
        let mut by_orientation = vec![Vec::new(); self.rotations.len()];
        for (k, entry) in scored.iter().enumerate() {
            if let Some(s) = entry {
                for p in &s.fit.posterior {
                    if s.fit.scale > 0. {
                        by_orientation[p.orientation as usize].push((
                            k,
                            p.probability,
                            s.fit.scale,
                        ));
                    }
                }
            }
        }
        by_orientation
    }

    fn signed(
        &self,
        data: &[Option<FrameData>],
        scored: &[Option<Scored>],
    ) -> (Vec<f32>, Vec<f32>) {
        let n = self.model.values.len();
        let mut numerator = vec![0.; n];
        let mut denominator = vec![0.; n];
        let by_orientation = self.assignments(scored);
        for (j, frames) in by_orientation
            .iter()
            .enumerate()
            .filter(|(_, f)| !f.is_empty())
        {
            let mut counts = vec![Vec::new(); self.pixels];
            for &(k, p, scale) in frames {
                for &(i, count, bg) in &data[k].as_ref().unwrap().photons {
                    counts[i].push((p * count, bg / scale));
                }
            }
            for (i, terms) in counts.iter().enumerate() {
                let stencil = self
                    .model
                    .stencil(mat_vec(&self.rotations[j], self.store.table.q[i]));
                if stencil.iter().all(|&(_, weight)| weight == 0.) {
                    continue;
                }
                let mut lower = f32::NEG_INFINITY;
                let mut exposure: f32 = 0.;
                for &(k, p, scale) in frames {
                    let frame = &self.store.frames[k];
                    if frame.masked.binary_search(&(i as u32)).is_ok() {
                        continue;
                    }
                    exposure += p * scale;
                    let bg = background(self.store.background_at(frame, i as u32));
                    lower = lower.max(-bg / scale);
                }
                let exposure = exposure * self.correction(i);
                if exposure <= 0. {
                    continue;
                }
                let derivative = |w| {
                    terms
                        .iter()
                        .map(|&(k, ratio)| f64::from(k) / f64::from(w + ratio))
                        .sum::<f64>()
                        - f64::from(exposure)
                };
                let upper = terms.iter().map(|&(k, _)| k).sum::<f32>() / exposure;
                let value = bisect(lower, upper, derivative);
                splat(&mut numerator, &stencil, value * exposure);
                splat(&mut denominator, &stencil, exposure);
            }
        }
        (numerator, denominator)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Pass {
    Evaluate,
    Iterate,
    Compress,
}

pub(crate) struct Execution<'a> {
    pub pass: Pass,
    pub priors: Option<&'a Priors>,
    pub global_len: Option<usize>,
    #[cfg(feature = "cuda")]
    pub cuda: Option<crate::cuda::StreamFrames<'a>>,
    #[cfg(not(feature = "cuda"))]
    lifetime: std::marker::PhantomData<&'a ()>,
}

impl<'a> Execution<'a> {
    pub(crate) fn new(
        pass: Pass,
        #[cfg(feature = "cuda")] cuda: Option<crate::cuda::StreamFrames<'a>>,
    ) -> Self {
        Self {
            pass,
            priors: None,
            global_len: None,
            #[cfg(feature = "cuda")]
            cuda,
            #[cfg(not(feature = "cuda"))]
            lifetime: std::marker::PhantomData,
        }
    }

    pub(crate) fn with_priors(mut self, priors: Option<&'a Priors>) -> Self {
        self.priors = priors;
        self
    }

    pub(crate) fn with_global_len(mut self, len: usize) -> Self {
        self.global_len = Some(len);
        self
    }

    pub(crate) fn scalar(pass: Pass) -> Self {
        Self::new(
            pass,
            #[cfg(feature = "cuda")]
            None,
        )
    }
}

pub(crate) fn run(
    model: &mut Model,
    store: &FrameStore,
    sampling: &Sampling,
    fits: &mut [FrameFit],
    searches: &[Option<Vec<u32>>],
    options: Options,
    execution: Execution<'_>,
) -> Result<Diagnostics, String> {
    let pass = execution.pass;
    if model.values.iter().any(|v| !v.is_finite() || *v < 0.)
        || fits.len() != store.frames.len()
        || searches.len() != fits.len()
        || !searches.iter().any(Option::is_some)
        || sampling.is_empty()
        || sampling.weights.len() != sampling.len()
        || sampling.weights.iter().any(|w| !w.is_finite() || *w <= 0.)
        || fits.iter().any(|f| !f.scale.is_finite() || f.scale < 0.)
        || searches.iter().flatten().any(|s| {
            s.iter().any(|&j| j as usize >= sampling.len()) || s.windows(2).any(|w| w[0] >= w[1])
        })
        || !(0. < options.beta
            && options.beta <= 1.
            && 0. < options.epsilon
            && options.epsilon <= 1.)
        || !options.d_min.is_finite()
        || options.d_min < model.d_min
    {
        return Err("invalid EMC iteration inputs".into());
    }
    if store.info.d_min.is_some_and(|d| options.d_min < d) {
        return Err("EMC resolution exceeds the frame store cutoff".into());
    }
    let pixels = store.table.prefix_for(options.d_min);
    if pixels == 0 {
        return Err("no detector pixels in the stage resolution range".into());
    }
    let rotations: Vec<_> = sampling.quats.iter().copied().map(matrix).collect();
    let global_len = execution.global_len.unwrap_or(sampling.len());
    let mut needed = vec![false; sampling.len()];
    if searches.iter().flatten().any(Vec::is_empty) {
        needed[..global_len].fill(true);
    }
    for search in searches.iter().flatten() {
        for &j in search {
            needed[j as usize] = true;
        }
    }
    #[cfg(feature = "cuda")]
    if let Some(stream) = execution.cuda {
        let problem = Problem {
            model,
            store,
            rotations,
            pixels,
            signal_sum: Vec::new(),
            options,
        };
        let (volumes, scored) =
            stream.run(problem, sampling, fits, searches, &needed, &execution)?;
        return Ok(finish(
            model,
            options,
            fits,
            sampling.len(),
            volumes,
            scored,
        ));
    }
    let global: Vec<u32> = (0..global_len as u32).collect();
    let signal_sum = rotations
        .par_iter()
        .zip(&needed)
        .map(|(rotation, &needed)| {
            if !needed || pass == Pass::Compress {
                return 0.;
            }
            store.table.q[..pixels]
                .iter()
                .zip(&store.table.correction)
                .map(|(&q, &c)| f64::from(model.sample(mat_vec(rotation, q)) * c as f32))
                .sum::<f64>()
        })
        .collect();
    let problem = Problem {
        model,
        store,
        rotations,
        pixels,
        signal_sum,
        options,
    };
    let data: Vec<_> = store
        .frames
        .par_iter()
        .zip(searches)
        .map(|(f, s)| s.as_ref().map(|_| problem.frame(f)))
        .collect();
    let scored: Vec<_> = data
        .par_iter()
        .zip(searches)
        .zip(fits.par_iter())
        .zip(&store.frames)
        .map(|(((data, search), fit), frame)| {
            data.as_ref().zip(search.as_ref()).map(|(data, search)| {
                if pass == Pass::Compress {
                    Scored {
                        fit: fit.clone(),
                        likelihood: 0.,
                        information: 0.,
                        entropy: 0.,
                        pairs: 0,
                    }
                } else {
                    let search = if search.is_empty() { &global } else { search };
                    let offsets = execution.priors.map_or_else(Vec::new, |p| {
                        p.offsets(
                            frame.image,
                            &model.group,
                            &sampling.quats,
                            &sampling.weights,
                            search,
                        )
                    });
                    problem.score(data, fit, search, &sampling.weights, &offsets)
                }
            })
        })
        .collect();
    let volumes = if pass == Pass::Evaluate {
        None
    } else {
        Some(match options.update {
            Update::ExpectedSplit => problem.split(&data, &scored, false, true),
            Update::InterpolatedSplit => problem.split(&data, &scored, false, false),
            Update::UniformTomograms => problem.split(&data, &scored, true, false),
            Update::SignedTomograms => problem.signed(&data, &scored),
        })
    };
    Ok(finish(
        model,
        options,
        fits,
        sampling.len(),
        volumes,
        scored
            .into_iter()
            .zip(data)
            .map(|(s, d)| s.zip(d).map(|(s, d)| (s, d.photons.len()))),
    ))
}

pub(crate) fn finish(
    model: &mut Model,
    options: Options,
    fits: &mut [FrameFit],
    orientations: usize,
    volumes: Option<(Vec<f32>, Vec<f32>)>,
    scored: impl IntoIterator<Item = Option<(Scored, usize)>>,
) -> Diagnostics {
    let mut relative_change = 0.;
    if let Some((numerator, denominator)) = volumes {
        let mut delta = 0.;
        let mut norm = 0.;
        let mut values: Vec<f32> = model
            .values
            .iter()
            .zip(numerator)
            .zip(denominator)
            .map(|((&old, n), d)| {
                if d <= 0. {
                    old
                } else if options.update == Update::ExpectedSplit {
                    old * (n / d)
                } else {
                    n / d
                }
            })
            .collect();
        values = model.symmetrized(&values);
        for (i, (value, &old)) in values.iter_mut().zip(&model.values).enumerate() {
            if crate::model::norm(model.coordinate(i)) > 1. / options.d_min {
                *value = old;
            }
            delta += f64::from(*value - old).powi(2);
            norm += f64::from(old).powi(2);
        }
        model.values = values;
        relative_change = (delta / norm.max(f64::MIN_POSITIVE)).sqrt();
    }
    let mut diagnostics = Diagnostics {
        relative_change,
        information: 0.,
        log_likelihood: 0.,
        entropy: Vec::new(),
        evidence: Vec::new(),
        map_orientations: 0,
        scored_pairs: 0,
        photon_orientation_pairs: 0,
    };
    let mut active = 0;
    let mut needed = vec![false; orientations];
    for (fit, scored) in fits.iter_mut().zip(scored) {
        if let Some((scored, photons)) = scored {
            if let Some(map) = scored
                .fit
                .posterior
                .iter()
                .max_by(|a, b| a.probability.total_cmp(&b.probability))
            {
                needed[map.orientation as usize] = true;
            }
            *fit = scored.fit;
            diagnostics.information += scored.information;
            diagnostics.log_likelihood += scored.likelihood;
            diagnostics.entropy.push(Some(scored.entropy));
            diagnostics
                .evidence
                .push((scored.pairs > 0).then_some(scored.likelihood));
            diagnostics.scored_pairs += scored.pairs;
            diagnostics.photon_orientation_pairs += scored.pairs * photons as u64;
            active += 1;
        } else {
            diagnostics.entropy.push(None);
            diagnostics.evidence.push(None);
        }
    }
    diagnostics.information /= f64::from(active);
    diagnostics.map_orientations = needed.iter().filter(|&&used| used).count();
    diagnostics
}

/// Run one E/M/C iteration on one frame shard. An empty search requests a
/// global search. A missing search excludes the frame and keeps its prior fit.
pub fn iterate(
    model: &mut Model,
    store: &FrameStore,
    sampling: &Sampling,
    fits: &mut [FrameFit],
    searches: &[Option<Vec<u32>>],
    options: Options,
) -> Result<Diagnostics, String> {
    run(
        model,
        store,
        sampling,
        fits,
        searches,
        options,
        Execution::scalar(Pass::Iterate),
    )
}

/// Re-score a model and refresh posteriors without compressing tomograms.
pub fn evaluate(
    model: &mut Model,
    store: &FrameStore,
    sampling: &Sampling,
    fits: &mut [FrameFit],
    searches: &[Option<Vec<u32>>],
    mut options: Options,
) -> Result<Diagnostics, String> {
    options.fit_scale = false;
    run(
        model,
        store,
        sampling,
        fits,
        searches,
        options,
        Execution::scalar(Pass::Evaluate),
    )
}

/// Compress at a new resolution using existing scales and posteriors. Returns
/// the relative grid change and does no orientation scoring.
pub fn compress(
    model: &mut Model,
    store: &FrameStore,
    sampling: &Sampling,
    fits: &[FrameFit],
    d_min: f64,
) -> Result<f64, String> {
    compress_with(
        model,
        store,
        sampling,
        fits,
        d_min,
        #[cfg(feature = "cuda")]
        None,
    )
}

pub(crate) fn compress_with(
    model: &mut Model,
    store: &FrameStore,
    sampling: &Sampling,
    fits: &[FrameFit],
    d_min: f64,
    #[cfg(feature = "cuda")] cuda: Option<crate::cuda::StreamFrames<'_>>,
) -> Result<f64, String> {
    let mut fits = fits.to_vec();
    let searches: Vec<_> = fits
        .iter()
        .map(|fit| {
            if fit.posterior.is_empty() {
                return None;
            }
            let mut row: Vec<_> = fit.posterior.iter().map(|p| p.orientation).collect();
            row.sort_unstable();
            Some(row)
        })
        .collect();
    let options = Options {
        d_min,
        beta: 1.,
        epsilon: 1.,
        fit_scale: false,
        update: Update::ExpectedSplit,
        cap: f32::INFINITY,
        screen_clip: f32::INFINITY,
    };
    run(
        model,
        store,
        sampling,
        &mut fits,
        &searches,
        options,
        Execution::new(
            Pass::Compress,
            #[cfg(feature = "cuda")]
            cuda,
        ),
    )
    .map(|d| d.relative_change)
}

/// Frame `frame`'s exact score (without the log prior) at each of `rotations`, with
/// its scale fitted there by the reference line search: (score, scale) per rotation.
/// A diagnostic, for comparing a frame's known orientation with the search's choice.
pub fn frame_scores(
    model: &Model,
    store: &FrameStore,
    frame: usize,
    rotations: &[M3],
    d_min: f64,
) -> Result<Vec<(f64, f32)>, String> {
    frame_scores_with(
        model,
        store,
        frame,
        rotations,
        d_min,
        Likelihood::Poisson,
        None,
    )
}

/// The per-pixel likelihood a frame is scored under, relative to background only.
/// Experimental: only [`frame_scores_with`] offers the alternatives to Poisson.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Likelihood {
    /// K·log(1 + φW/b) − c·φW per pixel.
    Poisson,
    /// The Poisson term capped at the given number of nats per pixel.
    Capped(f64),
    /// Each pixel's count is Poisson with probability 1 − ε, or drawn from an
    /// orientation-free outlier distribution P(K) = 1/((K + 1)(K + 2)) with probability
    /// ε (the value): the term is log[(1 − ε)·Pois(K; c(b + φW)) + ε·P(K)] less the same
    /// at W = 0, so a pixel neither orientation explains counts the same for both.
    Outlier(f64),
}

/// [`Likelihood::Outlier`]'s term for one pixel: count `k`, expected background `cb`
/// and signal `cs` (both times the pixel's correction), and `log_outlier`, the log of
/// ε/(1 − ε)·P(K)·K!.
fn outlier_term(k: f64, cb: f64, cs: f64, log_outlier: f64) -> f64 {
    let log_add = |a: f64, b: f64| {
        let (hi, lo) = if a > b { (a, b) } else { (b, a) };
        if lo == f64::NEG_INFINITY {
            hi
        } else {
            hi + (lo - hi).exp().ln_1p()
        }
    };
    let poisson = |mean: f64| if k > 0. { k * mean.ln() - mean } else { -mean };
    log_add(poisson(cb + cs), log_outlier) - log_add(poisson(cb), log_outlier)
}

/// [`frame_scores`] under `likelihood`, with the scale fitted under it: the capped
/// score as the EMC update does ([`Options::cap`]), the outlier mixture by golden
/// section over log φ. A given `scale` is used at every rotation instead (not with
/// the outlier mixture, which always fits its own).
pub fn frame_scores_with(
    model: &Model,
    store: &FrameStore,
    frame: usize,
    rotations: &[M3],
    d_min: f64,
    likelihood: Likelihood,
    scale: Option<f32>,
) -> Result<Vec<(f64, f32)>, String> {
    let pixels = store.table.prefix_for(d_min);
    let source = store.frames.get(frame).ok_or("no such frame")?;
    let signal_sum = rotations
        .par_iter()
        .map(|rotation| {
            store.table.q[..pixels]
                .iter()
                .zip(&store.table.correction)
                .map(|(&q, &c)| f64::from(model.sample(mat_vec(rotation, q)) * c as f32))
                .sum::<f64>()
        })
        .collect();
    let problem = Problem {
        model,
        store,
        rotations: rotations.to_vec(),
        pixels,
        signal_sum,
        options: Options {
            d_min,
            beta: 1.,
            epsilon: 1.,
            fit_scale: true,
            update: Update::ExpectedSplit,
            cap: match likelihood {
                Likelihood::Capped(cap) => cap as f32,
                _ => f32::INFINITY,
            },
            screen_clip: f32::INFINITY,
        },
    };
    let data = problem.frame(source);
    // For the robust likelihoods: each unmasked pixel's count, expected background,
    // correction and log outlier weight; NaN marks a masked pixel.
    let outlier = matches!(likelihood, Likelihood::Outlier(_));
    let dense: Vec<(f64, f64, f64, f64)> = if !outlier {
        Vec::new()
    } else {
        let weight = match likelihood {
            Likelihood::Outlier(epsilon) => (epsilon / (1. - epsilon)).ln(),
            _ => f64::NEG_INFINITY,
        };
        let mut count = vec![0f64; pixels];
        for &i in &data.masked {
            count[i] = f64::NAN;
        }
        for &(i, k, _) in &data.photons {
            count[i] = f64::from(k);
        }
        count
            .iter()
            .enumerate()
            .map(|(i, &k)| {
                let c = store.table.correction[i];
                let cb = c * f64::from(background(store.background_at(source, i as u32)));
                let log_outlier = if k > 0. {
                    weight - (k + 1.).ln() - (k + 2.).ln() + libm::lgamma(k + 1.)
                } else {
                    weight - 2f64.ln()
                };
                (k, cb, c, log_outlier)
            })
            .collect()
    };
    Ok((0..rotations.len())
        .into_par_iter()
        .map(|j| {
            let posterior = [Posterior {
                orientation: j as u32,
                probability: 1.,
            }];
            let scale =
                scale.unwrap_or_else(|| problem.scale_with(&data, &posterior, problem.options.cap));
            if !outlier {
                return (problem.log_score(&data, scale, j, 0.), scale);
            }
            // The unmasked pixels this orientation predicts signal on.
            let lit: Vec<(f64, f64, f64, f64, f64)> = dense
                .iter()
                .enumerate()
                .filter(|(_, d)| !d.0.is_nan())
                .filter_map(|(i, &(k, cb, c, log_outlier))| {
                    let w = f64::from(problem.w(j, i));
                    (w > 0.).then_some((k, cb, c * w, log_outlier, w))
                })
                .collect();
            let score = |phi: f64| -> f64 {
                lit.iter()
                    .map(|&(k, cb, cw, log_outlier, _)| outlier_term(k, cb, phi * cw, log_outlier))
                    .sum()
            };
            // Golden section over log φ, from a hundredth to ten times the Poisson fit.
            let base = f64::from(scale).max(1e-3);
            let (mut lo, mut hi) = ((base / 100.).ln(), (base * 10.).ln());
            let ratio = (5f64.sqrt() - 1.) / 2.;
            let (mut a, mut b) = (hi - ratio * (hi - lo), lo + ratio * (hi - lo));
            let (mut fa, mut fb) = (score(a.exp()), score(b.exp()));
            for _ in 0..40 {
                if fa > fb {
                    hi = b;
                    (b, fb) = (a, fa);
                    a = hi - ratio * (hi - lo);
                    fa = score(a.exp());
                } else {
                    lo = a;
                    (a, fa) = (b, fb);
                    b = lo + ratio * (hi - lo);
                    fb = score(b.exp());
                }
            }
            let (phi, best) = if fa > fb {
                (a.exp(), fa)
            } else {
                (b.exp(), fb)
            };
            // φ = 0 scores 0; never prefer a worse fit.
            if best > 0. {
                (best, phi as f32)
            } else {
                (0., 0.)
            }
        })
        .collect())
}

/// Calibrate the starting scales of unfitted frames (empty posterior, no prior) from
/// the frames with prior orientations. The initial estimate, the mean candidate-peak
/// excess, is not in the map's units: a global search from it orients almost nothing
/// (docs/quicken-emc-parity.md). Each unfitted frame's scale becomes its initial
/// estimate times the median ratio of the Poisson fit at the prior orientation to the
/// initial estimate, over up to 300 prior frames on `model`, and its score scale the
/// same with the fit under `cap` (when finite). Returns the two ratios, or None
/// without prior frames to measure them on.
pub(crate) fn calibrate_initial_scales(
    model: &Model,
    store: &FrameStore,
    fits: &mut [FrameFit],
    priors: &Priors,
    d_min: f64,
    cap: f32,
) -> Result<Option<[f32; 2]>, String> {
    let unfitted: Vec<usize> = (0..fits.len())
        .filter(|&k| {
            fits[k].posterior.is_empty()
                && !priors.orientations.contains_key(&store.frames[k].image)
        })
        .collect();
    let with_prior: Vec<(usize, M3)> = store
        .frames
        .iter()
        .enumerate()
        .filter_map(|(k, f)| priors.orientations.get(&f.image).map(|&q| (k, matrix(q))))
        .collect();
    if unfitted.is_empty() || with_prior.is_empty() {
        return Ok(None);
    }
    let step = with_prior.len().div_ceil(300);
    let ratios: Vec<[f32; 2]> = with_prior
        .iter()
        .step_by(step)
        .map(|&(k, rotation)| {
            let initial = FrameFit::initial(&store.frames[k]).scale;
            let fit = |likelihood| {
                frame_scores_with(model, store, k, &[rotation], d_min, likelihood, None)
                    .map(|s| s[0].1)
            };
            let poisson = fit(Likelihood::Poisson)?;
            let capped = if cap < f32::INFINITY {
                fit(Likelihood::Capped(f64::from(cap)))?
            } else {
                poisson
            };
            Ok([poisson / initial, capped / initial])
        })
        .collect::<Result<Vec<_>, String>>()?
        .into_iter()
        .filter(|r| r.iter().all(|x| x.is_finite() && *x > 0.))
        .collect();
    if ratios.is_empty() {
        return Ok(None);
    }
    let median = |a: usize| {
        let mut v: Vec<f32> = ratios.iter().map(|r| r[a]).collect();
        v.sort_by(f32::total_cmp);
        v[v.len() / 2]
    };
    let ratio = [median(0), median(1)];
    for k in unfitted {
        let initial = FrameFit::initial(&store.frames[k]).scale;
        fits[k].scale = initial * ratio[0];
        fits[k].score_scale = (cap < f32::INFINITY).then_some(initial * ratio[1]);
    }
    Ok(Some(ratio))
}

/// Replace each global search (an empty row) with the matrix screen's `top` best of the
/// first `len` samples of `sampling` (docs/quicken-emc-plan.md, packet 13). Rows that are
/// already restricted, or absent, are kept.
#[allow(clippy::too_many_arguments)]
pub(crate) fn screen_searches(
    model: &Model,
    store: &FrameStore,
    sampling: &Sampling,
    len: usize,
    searches: &mut [Option<Vec<u32>>],
    d_min: f64,
    top: usize,
    screen_clip: f32,
    #[cfg(feature = "cuda")] cuda: Option<crate::cuda::StreamFrames<'_>>,
) -> Result<(), String> {
    let global: Vec<usize> = searches
        .iter()
        .enumerate()
        .filter(|(_, row)| row.as_ref().is_some_and(Vec::is_empty))
        .map(|(k, _)| k)
        .collect();
    if top == 0 || global.is_empty() || top >= len {
        return Ok(());
    }
    let pixels = store.table.prefix_for(d_min);
    if pixels == 0 || len > sampling.len() {
        return Err("invalid screen resolution or sample count".into());
    }
    let problem = Problem {
        model,
        store,
        rotations: sampling.quats[..len].iter().copied().map(matrix).collect(),
        pixels,
        signal_sum: Vec::new(),
        options: Options {
            d_min,
            beta: 1.,
            epsilon: 1.,
            fit_scale: false,
            update: Update::ExpectedSplit,
            cap: f32::INFINITY,
            screen_clip,
        },
    };
    #[cfg(feature = "cuda")]
    if let Some(stream) = cuda {
        let rows = stream.screen(&problem, &sampling.weights[..len], &global, top)?;
        for (k, row) in global.into_iter().zip(rows) {
            searches[k] = Some(row);
        }
        return Ok(());
    }
    let data: Vec<FrameData> = global
        .par_iter()
        .map(|&k| problem.frame(&store.frames[k]))
        .collect();
    let frames: Vec<&FrameData> = data.iter().collect();
    let rows = crate::screen::screen(&problem, &sampling.weights[..len], len, &frames, top);
    for (k, row) in global.into_iter().zip(rows) {
        searches[k] = Some(row);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_support_keeps_the_mass() {
        let p = |orientation, probability| Posterior {
            orientation,
            probability,
        };
        let sharp = [p(3, 0.99995), p(9, 0.00005)];
        assert_eq!(&scale_support(&sharp)[..], &[p(3, 1.)]);
        let even = [p(1, 0.5), p(2, 0.5)];
        assert_eq!(&scale_support(&even)[..], &even);
        let broad: Vec<_> = (0..1000).map(|j| p(j, 0.001)).collect();
        let kept = scale_support(&broad);
        assert_eq!(kept.len(), SCALE_ORIENTATIONS);
        assert_eq!(kept[0].orientation, 0);
        assert!((kept.iter().map(|p| p.probability).sum::<f32>() - 1.).abs() < 1e-5);
    }
    /// Without outliers the term is Poisson's; with them, a count far beyond both
    /// predictions scores the same under each, and a well-predicted one still gains.
    #[test]
    fn outlier_term_reduces_to_poisson_and_bounds_bright_pixels() {
        for (k, cb, cs) in [(0f64, 2.5f64, 3f64), (3., 2.5, 0.5), (40., 1.2, 30.)] {
            let poisson = k * (cs / cb).ln_1p() - cs;
            let term = outlier_term(k, cb, cs, f64::NEG_INFINITY);
            assert!((term - poisson).abs() < 1e-9 * poisson.abs().max(1.));
        }
        let epsilon: f64 = 1e-3;
        let k = 1000f64;
        let log_outlier =
            (epsilon / (1. - epsilon)).ln() - (k + 1.).ln() - (k + 2.).ln() + libm::lgamma(k + 1.);
        let weak = outlier_term(k, 2.5, 1., log_outlier);
        let strong = outlier_term(k, 2.5, 50., log_outlier);
        assert!((weak - strong).abs() < 1e-6, "{weak} {strong}");
        let fitted = outlier_term(k, 2.5, k - 2.5, log_outlier);
        assert!(
            (10. ..25.).contains(&(fitted - strong)),
            "{fitted} {strong}"
        );
    }

    use crate::background::RadialBins;
    use crate::detector::DetectorTable;
    use crate::quaternion::IDENTITY;
    use crate::store::StoreInfo;

    #[test]
    fn expected_counts_leave_voxels_fixed_and_masked_counts_have_no_effect() {
        fixed_point(
            #[cfg(feature = "cuda")]
            None,
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a CUDA device"]
    fn cuda_expected_counts_fixed_point() {
        for mode in [
            crate::cuda::ScoreMode::OnTheFly,
            crate::cuda::ScoreMode::Materialized,
        ] {
            let cuda = crate::cuda::Cuda::new(0).unwrap().with_score_mode(mode);
            fixed_point(Some(crate::cuda::StreamFrames::new(&cuda)));
        }
    }

    fn fixed_point(#[cfg(feature = "cuda")] cuda: Option<crate::cuda::StreamFrames<'_>>) {
        let model = Model::gaussian(
            [10., 10., 10., 90., 90., 90.],
            4.,
            0.04,
            0.02,
            &[IDENTITY],
            3,
            &std::collections::BTreeMap::new(),
        )
        .unwrap();
        let table = DetectorTable::from_parts(
            [0., 0., 1.],
            [2, 1],
            vec![0, 1],
            vec![[0.11, 0., 0.], [0.19, 0., 0.]],
            vec![0.8, 0.6],
        )
        .unwrap();
        let sampling = Sampling::full(1);
        let (orientation, _) = crate::sampling::NearestIndex::new(&sampling)
            .nearest(IDENTITY)
            .unwrap();
        let scale = 20.;
        let count = 100;
        let bg = f64::from(count) / 0.8 - f64::from(scale * model.sample([0.11, 0., 0.]));
        let frame = SparseFrame {
            multi: vec![0, 1],
            multi_count: vec![count, 1_000_000],
            masked: vec![1],
            background: vec![bg],
            ..SparseFrame::default()
        };
        let store = FrameStore {
            shape: None,
            bins: RadialBins::uniform(&table, 1),
            table,
            info: StoreInfo {
                source: String::new(),
                data: String::new(),
                d_min: Some(4.),
                d_max: None,
                epsilon: 1e-5,
                peak_min_pixels: 2,
                peak_max_pixels: 200,
            },
            frames: vec![frame],
        };
        let mut after = model.clone();
        let mut fit = [FrameFit {
            scale,
            posterior: Vec::new(),
            score_scale: None,
        }];
        let diagnostic = run(
            &mut after,
            &store,
            &sampling,
            &mut fit,
            &[Some(vec![orientation])],
            Options {
                d_min: 4.,
                beta: 1.,
                epsilon: 1e-6,
                fit_scale: true,
                update: Update::ExpectedSplit,
                cap: f32::INFINITY,
                screen_clip: f32::INFINITY,
            },
            Execution::new(
                Pass::Iterate,
                #[cfg(feature = "cuda")]
                cuda,
            ),
        )
        .unwrap();
        assert!((fit[0].scale - scale).abs() < 1e-3);
        assert!(diagnostic.relative_change < 1e-5);
    }
}
