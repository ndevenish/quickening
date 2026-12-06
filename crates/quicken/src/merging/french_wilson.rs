//! Amplitudes from merged intensities, as `dials.merge` makes them
//! (merge plan, packet 6): DIALS' French–Wilson (`dials/algorithms/merging/
//! french_wilson.py`), cctbx's flat-prior fallback
//! (`miller.array.enforce_positive_amplitudes`) below `min_reflections`, and
//! the anomalous path of DIALS' `truncate` (`merge.py`): F± from the
//! anomalous intensities, F by merging F⁺ and F⁻, DANO and SIGDANO.
//!
//! Each step follows its numpy/scipy/cctbx definition to the bit where that
//! is cheap: numpy's `interp` (plain arithmetic: numpy is built without
//! contracting it into fused multiply-adds), `linspace` and `median`;
//! scipy's `binned_statistic` (right-open bins, the last closed) and
//! `interp1d` (which delegates to `np.interp`); and cctbx's C++, which GCC
//! contracts into fused multiply-adds on linux-aarch64 (as `Cell::d_star_sq`).
//!
//! - **Expected intensity** ⟨I⟩ at a reflection's d*³: the reflections are
//!   binned by d*³ into `n // max(n // 60, 20)` bins of equal counts (edges
//!   interpolated in the sorted d*³), each bin's median intensity / ln 2 is
//!   placed at the bin's centre, and ⟨I⟩ is interpolated linearly between
//!   centres (constant beyond the first and last). Every reflection takes
//!   part, rejected ones and both centric classes included; no ε factor.
//! - **h** = I/σ − |σ/⟨I⟩| (acentric), I/σ − |σ/(2⟨I⟩)| (centric). Valid where
//!   I/σ ≥ −3.7 and h ≥ −4. Below h = 3 (acentric) or 4 (centric) F and σF
//!   are cctbx's tables interpolated at h, times √σ; above, the acentric
//!   posterior is taken as normal (J = hσ, F = √J, σF = σ/(2F)) and the
//!   centric one from French & Wilson's asymptotic series with DIALS' added
//!   h⁻⁶ term.
//! - **Rejected**: σ ≤ 0 with I ≤ 0, σ < 0, ⟨I⟩ = 0, and the invalid h.
//! - **Flat prior** (`enforce_positive_amplitudes`, fewer than
//!   `min_reflections` reflections): reflections with σ > 0 and I/σ > −4;
//!   F = √((I + √(I² + 2σ²))/2) and σF = (1/F² + (I + 3√(I² + 2σ²))/σ²)^-½.
//! - **Anomalous**: amplitudes for each Friedel side; F and σF of a reflection
//!   are the inverse-variance weighted mean of its sides' (cctbx's
//!   `merge_equivalents`, the side with the lexicographically smaller index
//!   added first; one side alone is taken as it is); DANO = F⁺ − F⁻ and
//!   SIGDANO = √(σF⁺² + σF⁻²) over acentric reflections with both sides.

use quicken_index::scale_asu::Asu;
use quicken_index::symmetry::SpaceGroup;

use super::cell::Cell;
use super::french_wilson_tables as tables;
use super::state::Merged;
use super::statistics::is_centric;

/// DIALS' `max_bins`: the most bins of the expected intensities.
pub const MAX_BINS: usize = 60;
/// DIALS' `min_bin_size`: the fewest reflections per bin.
pub const MIN_BIN_SIZE: usize = 20;
/// The lowest h with a posterior (`h_min`).
pub const H_MIN: f64 = -4.0;
/// cctbx's `enforce_positive_amplitudes(i_sig_level)`.
pub const FLAT_PRIOR_I_SIG_LEVEL: f64 = -4.0;

/// Whether GCC's fused multiply-adds apply to the cctbx arithmetic ported here.
const CCTBX_FUSED: bool = cfg!(target_arch = "aarch64");

/// Amplitudes for every input reflection: F and σF where `valid`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Posterior {
    pub f: Vec<f64>,
    pub sig_f: Vec<f64>,
    pub valid: Vec<bool>,
}

/// numpy's `interp(x, xp, fp)` for one point, `xp` increasing: `fp[0]` below
/// the range, `fp[last]` above, linear between, as numpy computes it.
pub fn np_interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    if x.is_nan() {
        return x;
    }
    if x < xp[0] {
        return fp[0];
    }
    if x > xp[n - 1] {
        return fp[n - 1];
    }
    // The last j with xp[j] <= x.
    let j = xp.partition_point(|&v| v <= x) - 1;
    if j == n - 1 || xp[j] == x {
        return fp[j];
    }
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    let mut y = slope * (x - xp[j]) + fp[j];
    if y.is_nan() {
        y = slope * (x - xp[j + 1]) + fp[j + 1];
        if y.is_nan() && fp[j] == fp[j + 1] {
            y = fp[j];
        }
    }
    y
}

/// DIALS' `determine_binning_counting_sorted`: bin edges at evenly spaced
/// positions of the sorted `x` (numpy `interp` of `linspace(0, n, k + 1)`).
pub fn bin_edges(x: &[f64]) -> Result<Vec<f64>, String> {
    let n = x.len();
    let per_bin = (n / MAX_BINS).max(MIN_BIN_SIZE);
    let n_bins = n / per_bin;
    if n_bins == 0 {
        return Err(format!(
            "French-Wilson needs at least {MIN_BIN_SIZE} reflections, got {n}"
        ));
    }
    let mut sorted = x.to_vec();
    sorted.sort_by(f64::total_cmp);
    let positions: Vec<f64> = (0..n).map(|i| i as f64).collect();
    // numpy's linspace: i·step + start, the last exactly `stop`.
    let step = n as f64 / n_bins as f64;
    Ok((0..=n_bins)
        .map(|i| {
            let p = if i == n_bins {
                n as f64
            } else {
                i as f64 * step + 0.0
            };
            np_interp(p, &positions, &sorted)
        })
        .collect())
}

/// DIALS' `compute_expected_intensities` with `standardized_median`: each
/// bin's median intensity / ln 2 (scipy's `binned_statistic`: bins closed on
/// the left, the last also on the right; an empty bin is NaN), interpolated
/// linearly at `x` between the bin centres.
pub fn expected_intensities(
    x: &[f64],
    intensity: &[f64],
    edges: &[f64],
) -> Result<Vec<f64>, String> {
    let n_bins = edges.len() - 1;
    if edges.windows(2).any(|w| w[1] - w[0] == 0.0) {
        // scipy's error, which stops dials.merge.
        return Err("The smallest edge difference is numerically 0.".into());
    }
    let last = edges[n_bins];
    let mut bins: Vec<Vec<f64>> = vec![Vec::new(); n_bins];
    for (&x, &i) in x.iter().zip(intensity) {
        // np.digitize: the number of edges <= x; the last edge's points go
        // in the last bin.
        let k = edges.partition_point(|&e| e <= x);
        let k = if x >= last { n_bins } else { k };
        if (1..=n_bins).contains(&k) {
            bins[k - 1].push(i);
        }
    }
    let means: Vec<f64> = bins
        .iter_mut()
        .map(|b| median(b) / std::f64::consts::LN_2)
        .collect();
    let centres: Vec<f64> = edges.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect();
    Ok(x.iter().map(|&x| np_interp(x, &centres, &means)).collect())
}

/// numpy's `median`: the middle value, or the mean of the two middle ones;
/// NaN for none.
fn median(values: &mut [f64]) -> f64 {
    let n = values.len();
    if n == 0 {
        return f64::NAN;
    }
    values.sort_by(f64::total_cmp);
    if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    }
}

/// The tables' h: `i / 10 − 4`, as DIALS computes it.
const fn grid<const N: usize>() -> [f64; N] {
    let mut x = [0.0; N];
    let mut i = 0;
    while i < N {
        x[i] = i as f64 / 10.0 - 4.0;
        i += 1;
    }
    x
}

const ACENTRIC_H: [f64; tables::ACENTRIC_ZF.len()] = grid();
const CENTRIC_H: [f64; tables::CENTRIC_ZF.len()] = grid();

/// (F, σF, valid) of an acentric reflection (`compute_posterior_moments_acentric`).
fn acentric(i: f64, sigma: f64, expected: f64) -> (f64, f64, bool) {
    let h = i / sigma - (sigma / expected).abs();
    let valid = i / sigma >= H_MIN + 0.3 && h >= H_MIN;
    if !valid {
        return (0.0, 0.0, false);
    }
    if h < 3.0 {
        let root = sigma.sqrt();
        (
            np_interp(h, &ACENTRIC_H, &tables::ACENTRIC_ZF) * root,
            np_interp(h, &ACENTRIC_H, &tables::ACENTRIC_ZF_SD) * root,
            true,
        )
    } else {
        let j = h * sigma;
        let f = j.sqrt();
        (f, 0.5 * sigma / f, true)
    }
}

/// (F, σF, valid) of a centric reflection (`compute_posterior_moments_centric`).
fn centric(i: f64, sigma: f64, expected: f64) -> (f64, f64, bool) {
    let h = i / sigma - (sigma / (2.0 * expected)).abs();
    let valid = i / sigma >= H_MIN + 0.3 && h >= H_MIN;
    if !valid {
        return (0.0, 0.0, false);
    }
    if h < 4.0 {
        let root = sigma.sqrt();
        (
            np_interp(h, &CENTRIC_H, &tables::CENTRIC_ZF) * root,
            np_interp(h, &CENTRIC_H, &tables::CENTRIC_ZF_SD) * root,
            true,
        )
    } else {
        // French & Wilson's expansion with DIALS' added h⁻⁶ term.
        let h_2 = 1.0 / (h * h);
        let h_4 = h_2 * h_2;
        let h_6 = h_2 * h_4;
        let f = h.sqrt() * (1.0 - 0.375 * h_2 - (87.0 / 128.0) * h_4 - (2889.0 / 1024.0) * h_6);
        let sig_f = (h * (0.25 * h_2 + (15.0 / 32.0) * h_4 + (273.0 / 128.0) * h_6)).sqrt();
        let root = sigma.sqrt();
        (f * root, sig_f * root, true)
    }
}

/// DIALS' `french_wilson` on merged intensities: (I, σ, centric, d*³) per
/// reflection.
pub fn french_wilson(
    intensity: &[f64],
    sigma: &[f64],
    centric_flags: &[bool],
    d_star_cubed: &[f64],
) -> Result<Posterior, String> {
    let edges = bin_edges(d_star_cubed)?;
    let expected = expected_intensities(d_star_cubed, intensity, &edges)?;
    let n = intensity.len();
    let mut out = Posterior {
        f: vec![0.0; n],
        sig_f: vec![0.0; n],
        valid: vec![false; n],
    };
    for k in 0..n {
        let (i, s, e) = (intensity[k], sigma[k], expected[k]);
        let rejected = (s <= 0.0 && (i <= 0.0 || s < 0.0)) || e == 0.0;
        let (f, sig_f, valid) = if centric_flags[k] {
            centric(i, s, e)
        } else {
            acentric(i, s, e)
        };
        if valid && !rejected {
            out.f[k] = f;
            out.sig_f[k] = sig_f;
            out.valid[k] = true;
        }
    }
    Ok(out)
}

/// cctbx's `enforce_positive_amplitudes`: the mode of F under a flat prior on
/// I ≥ 0, for reflections with σ > 0 and I/σ > −4.
pub fn flat_prior(intensity: &[f64], sigma: &[f64]) -> Result<Posterior, String> {
    // cctbx's sigmas_are_sensible(), asserted.
    let small = sigma.iter().filter(|&&s| s <= 1e-6).count();
    if sigma.is_empty() || small as f64 / sigma.len() as f64 > 0.75 {
        return Err(format!(
            "flat-prior amplitudes: {small} of {} σ are at most 1e-6",
            sigma.len()
        ));
    }
    let n = intensity.len();
    let mut out = Posterior {
        f: vec![0.0; n],
        sig_f: vec![0.0; n],
        valid: vec![false; n],
    };
    for k in 0..n {
        let (i, s) = (intensity[k], sigma[k]);
        if !(s > 0.0 && i / s > FLAT_PRIOR_I_SIG_LEVEL) {
            continue;
        }
        // Each flex operation is its own loop: nothing is fused.
        let det = (i * i + 2.0 * s * s).sqrt();
        let f = ((i + det) / 2.0).sqrt();
        let s_saddle = 1.0 / (f * f) + (i + 3.0 * det) / (s * s);
        out.f[k] = f;
        out.sig_f[k] = (1.0 / s_saddle).sqrt();
        out.valid[k] = true;
    }
    Ok(out)
}

/// Amplitudes, or anomalous differences, with their σ: one row per index.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Amplitudes {
    pub hkl: Vec<[i32; 3]>,
    pub f: Vec<f64>,
    pub sigma: Vec<f64>,
}

impl Amplitudes {
    fn push(&mut self, hkl: [i32; 3], f: f64, sigma: f64) {
        self.hkl.push(hkl);
        self.f.push(f);
        self.sigma.push(sigma);
    }
}

/// How the amplitudes were estimated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    FrenchWilson,
    /// Fewer than `min_reflections`, with `fallback_to_flat_prior`.
    FlatPrior,
}

/// DIALS' `french_wilson.*` settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Settings {
    pub min_reflections: usize,
    pub fallback_to_flat_prior: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            min_reflections: 200,
            fallback_to_flat_prior: true,
        }
    }
}

/// DIALS' `truncate`'s result.
#[derive(Debug, Clone, PartialEq)]
pub struct Truncated {
    pub method: Method,
    /// Reflections in.
    pub n_input: usize,
    /// Reflections with no amplitude: `n_input` less the amplitudes of the
    /// array truncated (the anomalous one, with Friedel mates apart).
    pub n_rejected: usize,
    /// F and SIGF: one row per reflection.
    pub amplitudes: Amplitudes,
    /// F(+) and F(−), with Friedel mates apart: one row per Friedel side, the
    /// minus side at the negated ASU index.
    pub anomalous: Option<Amplitudes>,
    /// DANO and SIGDANO, at the ASU index.
    pub dano: Option<Amplitudes>,
}

/// DIALS' `truncate` of `merged` (anomalous if its rows have Friedel mates
/// apart: `anomalous`), d from `cell`, centric flags from `group`, the ASU
/// map from `asu`.
pub fn truncate(
    merged: &Merged,
    anomalous: bool,
    cell: &Cell,
    group: &SpaceGroup,
    asu: &Asu,
    settings: Settings,
) -> Result<Truncated, String> {
    let n = merged.hkl.len();
    let method = if n >= settings.min_reflections {
        Method::FrenchWilson
    } else if settings.fallback_to_flat_prior {
        Method::FlatPrior
    } else {
        return Err(format!(
            "Insufficient reflections for French & Wilson procedure ({n} < min_reflections={}). \
             Either set fallback_to_flat_prior=True or truncate=False.",
            settings.min_reflections
        ));
    };
    let posterior = match method {
        Method::FrenchWilson => {
            let centric: Vec<bool> = merged.hkl.iter().map(|&h| is_centric(group, h)).collect();
            let d_star_cubed: Vec<f64> = merged
                .hkl
                .iter()
                .map(|&h| cell.d_star_sq(h).powf(1.5))
                .collect();
            french_wilson(&merged.intensity, &merged.sigma, &centric, &d_star_cubed)?
        }
        Method::FlatPrior => flat_prior(&merged.intensity, &merged.sigma)?,
    };
    let mut out = Amplitudes::default();
    for k in (0..n).filter(|&k| posterior.valid[k]) {
        out.push(merged.hkl[k], posterior.f[k], posterior.sig_f[k]);
    }
    let n_rejected = n - out.hkl.len();
    if !anomalous {
        return Ok(Truncated {
            method,
            n_input: n,
            n_rejected,
            amplitudes: out,
            anomalous: None,
            dano: None,
        });
    }
    let (amplitudes, dano) = combine_friedel(&out, group, asu);
    Ok(Truncated {
        method,
        n_input: n,
        n_rejected,
        amplitudes,
        anomalous: Some(out),
        dano: Some(dano),
    })
}

/// From anomalous amplitudes: F per reflection (cctbx's `as_non_anomalous_array()
/// .merge_equivalents(use_internal_variance=False)`) and DANO
/// (`anomalous_differences()`), each in the order of the reflections' first
/// row.
fn combine_friedel(
    anomalous: &Amplitudes,
    group: &SpaceGroup,
    asu: &Asu,
) -> (Amplitudes, Amplitudes) {
    // Per ASU index: the rows of the plus and the minus side.
    let mut order: Vec<[i32; 3]> = Vec::new();
    let mut sides: std::collections::HashMap<[i32; 3], [Option<usize>; 2]> =
        std::collections::HashMap::with_capacity(anomalous.hkl.len());
    for (k, &hkl) in anomalous.hkl.iter().enumerate() {
        let (index, minus) = asu.map_friedel(hkl);
        let entry = sides.entry(index).or_insert_with(|| {
            order.push(index);
            [None, None]
        });
        entry[usize::from(minus)] = Some(k);
    }
    let mut merged = Amplitudes::default();
    let mut dano = Amplitudes::default();
    for index in order {
        let [plus, minus] = sides[&index];
        match (plus, minus) {
            (Some(p), Some(m)) => {
                // merge_equivalents sorts the rows by index, stably: the
                // lexicographically smaller of h and −h first.
                let (a, b) = if anomalous.hkl[p] <= anomalous.hkl[m] {
                    (p, m)
                } else {
                    (m, p)
                };
                let (f, sigma) = merge_pair(
                    [anomalous.f[a], anomalous.f[b]],
                    [anomalous.sigma[a], anomalous.sigma[b]],
                );
                merged.push(index, f, sigma);
                if !is_centric(group, index) {
                    let (sp, sm) = (anomalous.sigma[p], anomalous.sigma[m]);
                    let sum = if CCTBX_FUSED {
                        sp.mul_add(sp, sm * sm)
                    } else {
                        sp * sp + sm * sm
                    };
                    dano.push(index, anomalous.f[p] - anomalous.f[m], sum.sqrt());
                }
            }
            (Some(k), None) | (None, Some(k)) => {
                merged.push(index, anomalous.f[k], anomalous.sigma[k]);
            }
            (None, None) => unreachable!("every index has a row"),
        }
    }
    (merged, dano)
}

/// cctbx's `merge_equivalents_obs` of two observations, in order, without
/// the internal variance: an observation whose σ is at most 1e-6 of the
/// larger is left out (`sigma_dynamic_range`); one left is taken as it is.
fn merge_pair(values: [f64; 2], sigmas: [f64; 2]) -> (f64, f64) {
    let threshold = sigmas[0].max(sigmas[1]) * 1e-6;
    let kept: Vec<usize> = (0..2).filter(|&i| sigmas[i] > threshold).collect();
    match kept.as_slice() {
        [i] => (values[*i], sigmas[*i]),
        [_, _] => {
            let w = [1.0 / (sigmas[0] * sigmas[0]), 1.0 / (sigmas[1] * sigmas[1])];
            let sum_w = w[0] + w[1];
            let first = values[0] * w[0];
            let sum_wx = if CCTBX_FUSED {
                values[1].mul_add(w[1], first)
            } else {
                first + values[1] * w[1]
            };
            (sum_wx / sum_w, (1.0 / sum_w).sqrt())
        }
        _ => (0.0, 0.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interp_is_numpys() {
        let xp = [0.0, 1.0, 3.0];
        let fp = [10.0, 20.0, 0.0];
        assert_eq!(np_interp(-1.0, &xp, &fp), 10.0);
        assert_eq!(np_interp(0.0, &xp, &fp), 10.0);
        assert_eq!(np_interp(0.25, &xp, &fp), 12.5);
        assert_eq!(np_interp(1.0, &xp, &fp), 20.0);
        assert_eq!(np_interp(2.0, &xp, &fp), 10.0);
        assert_eq!(np_interp(3.0, &xp, &fp), 0.0);
        assert_eq!(np_interp(4.0, &xp, &fp), 0.0);
        assert!(np_interp(f64::NAN, &xp, &fp).is_nan());
    }

    #[test]
    fn bins_are_dials() {
        // 45 values: max(45 // 60, 20) = 20 per bin, 2 bins; positions 0,
        // 22.5 and 45 of 0..44 (the last beyond the range: the largest).
        let x: Vec<f64> = (0..45).rev().map(|i| f64::from(i) * 2.0).collect();
        assert_eq!(bin_edges(&x).unwrap(), [0.0, 45.0, 88.0]);
        assert!(bin_edges(&x[..19]).is_err());
        // 1,300 values: 21 per bin, 61 bins.
        let x: Vec<f64> = (0..1300).map(f64::from).collect();
        let e = bin_edges(&x).unwrap();
        assert_eq!(e.len(), 62);
        assert_eq!(e[61], 1299.0);
    }

    #[test]
    fn expected_intensities_are_bin_medians() {
        // Two bins of 20: [0, 20) and [20, 39], the last closed.
        let x: Vec<f64> = (0..40).map(f64::from).collect();
        let i: Vec<f64> = (0..40).map(|k| if k < 20 { 1.0 } else { 3.0 }).collect();
        let edges = bin_edges(&x).unwrap();
        assert_eq!(edges, [0.0, 20.0, 39.0]);
        let e = expected_intensities(&x, &i, &edges).unwrap();
        let ln2 = std::f64::consts::LN_2;
        // Centres 10 and 29.5: constant outside, linear between.
        assert_eq!(e[0], 1.0 / ln2);
        assert_eq!(e[10], 1.0 / ln2);
        assert_eq!(e[39], 3.0 / ln2);
        let slope = (3.0 / ln2 - 1.0 / ln2) / 19.5;
        assert_eq!(e[20], slope * 10.0 + 1.0 / ln2);
        assert!(expected_intensities(&x, &i, &[0.0, 1.0, 1.0]).is_err());
        let mut even = [4.0, 1.0, 3.0, 2.0];
        assert_eq!(median(&mut even), 2.5);
        assert!(median(&mut []).is_nan());
    }

    #[test]
    fn posteriors() {
        // Strong acentric: the normal approximation.
        let (f, s, v) = acentric(400.0, 4.0, 100.0);
        assert!(v);
        let h = 100.0 - 0.04;
        assert_eq!(f, (h * 4.0f64).sqrt());
        assert_eq!(s, 0.5 * 4.0 / f);
        // h = 0 exactly: the tables' 41st entry, times √σ.
        let (f, s, v) = acentric(1.0, 1.0, 1.0);
        assert!(v);
        assert_eq!(
            (f, s),
            (tables::ACENTRIC_ZF[40], tables::ACENTRIC_ZF_SD[40])
        );
        // Centric h = I/σ − σ/(2⟨I⟩) = 1: the 51st entry.
        let (f, _, v) = centric(2.0, 1.0, 0.5);
        assert!(v);
        assert_eq!(f, tables::CENTRIC_ZF[50]);
        // Too negative.
        assert!(!acentric(-3.8, 1.0, 10.0).2);
        assert!(!acentric(-3.7, 1.0, 1.0).2);
        assert!(!centric(-4.0, 1.0, 10.0).2);
        // Strong centric: the series, close to √I.
        let (f, s, v) = centric(10000.0, 1.0, 5000.0);
        assert!(v);
        assert!((f - 100.0).abs() < 1e-3 && s > 0.0 && s < 0.6);
    }

    #[test]
    fn flat_prior_is_cctbxs() {
        let p = flat_prior(&[100.0, -10.0, -5.0, 3.0], &[10.0, 2.0, 1.0, 0.0]).unwrap();
        assert_eq!(p.valid, [true, false, false, false]);
        let det = (100.0f64 * 100.0 + 2.0 * 10.0 * 10.0).sqrt();
        let f = ((100.0 + det) / 2.0).sqrt();
        assert_eq!(p.f[0], f);
        let s = 1.0 / (f * f) + (100.0 + 3.0 * det) / 100.0;
        assert_eq!(p.sig_f[0], (1.0 / s).sqrt());
        assert!(flat_prior(&[1.0], &[0.0]).is_err());
    }

    #[test]
    fn pairs_merge_as_cctbx() {
        assert_eq!(merge_pair([1.0, 3.0], [1.0, 1.0]), (2.0, 0.5f64.sqrt()));
        // σ dynamic range: the tiny σ is left out.
        assert_eq!(merge_pair([1.0, 3.0], [1.0, 1e-7]), (1.0, 1.0));
    }
}
