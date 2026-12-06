//! Merging statistics as DIALS reports them: iotbx's `dataset_statistics`
//! (normal and anomalous) as DIALS' `ExtendedDatasetStatistics` extends it,
//! computed from the per-reflection sums of pass 1 and the optional pass-2
//! deviations, never from the observations.
//!
//! Each statistic follows its iotbx/cctbx definition (ported from the source:
//! `iotbx/merging_statistics.py`, `cctbx/miller/__init__.py`,
//! `cctbx/miller/merge_equivalents.h`, DIALS `scaling_library.py`). The ones
//! with a convention worth knowing:
//!
//! - **Merged I and σ**: the inverse-variance weighted mean, σ = (Σw)^-½
//!   (`merge_equivalents(use_internal_variance=False)`), as the MTZ.
//! - **Rmerge, Rmeas, Rpim**: Σ|I − ⟨I⟩| about the *weighted* mean, over
//!   reflections with at least two observations only: singletons count in
//!   neither numerator nor denominator. The denominator is ΣI (not Σ|I|).
//!   Rmeas weights each reflection by √(n/(n−1)), Rpim by √(1/(n−1)). 0 when
//!   no reflection has two observations. They need pass 2 (`merging.r_factors`).
//! - **⟨I/σ⟩** (`i_over_sigma_mean`): the mean of merged I/σ; `i_mean_over_sigi_mean`
//!   is ⟨I⟩/⟨σ⟩; `unmerged_i_over_sigma_mean` is the mean over observations.
//! - **Completeness**: unique reflections over cctbx's complete set in the
//!   bin's d range and down to the bin's own highest-resolution reflection
//!   (absences left out of the complete set, but not out of the data).
//! - **CC½ (half dataset)**: the correlation of the two halves' weighted means
//!   over reflections with an observation in each half. The halves are
//!   quicken's (`merging.split`; merge plan, Design): by default n/2 of each
//!   group's observations each, as cctbx's random split, but fixed, so CC½,
//!   CCano, Rsplit and the weighted CC½ agree with DIALS statistically and
//!   `cc_one_half_n_refl` exactly. With `merging.split=crystal`, reflections
//!   whose observations all fall in one half drop out.
//! - **CCano**: the correlation of the halves' anomalous differences, from
//!   *unweighted* half means (cctbx splits with `weighted=False` here), over
//!   acentric reflections with both halves on both Friedel sides.
//! - **CC½ σ-τ**: Assmann et al. (2016) from the unweighted means and sample
//!   variances of reflections with at least two observations, the variance
//!   floored at 1/n as cctbx's unit-σ internal variance does.
//! - **Significance**: the critical value of a correlation over n pairs at
//!   the 1% level, t/√(n − 2 + t²) with t Student's 0.99 quantile on n − 2
//!   degrees of freedom; none for n ≤ 2. σ-τ uses n = the unique reflections.
//! - **Ranom**: Σ|I⁺ − I⁻| / Σ|Ī| over Bijvoet pairs, Ī the pair's weighted
//!   mean with each side's σ from cctbx's internal variance (the larger of the
//!   weighted sample variance over n and 1/Σw).
//! - **Rsplit**: (1/√2) Σ|I₁ − I₂| / (½ Σ(I₁ + I₂)); weighted, √2 Σ|I₁ − I₂|/v
//!   / Σ(I₁ + I₂)/v with v = σ₁² + σ₂². DIALS' half means are single precision
//!   (`float` in its `split_unmerged`); quicken's are double.
//! - **Weighted CC½** (DIALS): a correlation weighted by 1/(σ₁² + σ₂² + τ²), τ²
//!   1% of the median σ₁² + σ₂², with Kish's effective sample size.

mod binning;
mod special;

use std::collections::BTreeMap;

use quicken_index::scale_asu::Asu;
use quicken_index::symmetry::SpaceGroup;
use serde_json::{Value, json};

pub use binning::{Binning, CompleteSet, Counted, Query, d_star_sq_as_d, is_centric};
pub use special::{normal_quantile, student_t_quantile};

use super::state::{Reflection, Resolution, State, Sums};

/// The significance level of the CC½ and CCano critical values.
pub const CC_SIGNIFICANCE_LEVEL: f64 = 0.01;
/// DIALS' `variance_floor_fraction` for the weighted CC½.
pub const VARIANCE_FLOOR_FRACTION: f64 = 0.01;
/// The `expected_delta` of the second anomalous probability plot.
pub const PROBABILITY_PLOT_DELTA: f64 = 0.9;

/// Per reflection slot, Σ|I − ⟨I⟩| about the weighted mean of every
/// observation, of the Friedel-plus ones and of the Friedel-minus ones (pass 2).
pub type Deviations = [f64; 3];

/// What the statistics are asked for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Resolution shells (`merging.n_bins`).
    pub n_bins: usize,
    /// Also the anomalous statistics (`anomalous`).
    pub anomalous: bool,
    /// DIALS' `output.additional_stats`: Rsplit, the weighted CC½ and CCano,
    /// and the half datasets.
    pub additional_stats: bool,
}

/// One reflection inside the resolution range.
#[derive(Debug, Clone, Copy)]
struct Refl<'a> {
    r: &'a Reflection,
    d_star_sq: f64,
    centric: bool,
    bin: usize,
    dev: Option<&'a Deviations>,
}

impl Refl<'_> {
    /// The sums of a Friedel side, both halves, and each half.
    fn side(&self, minus: bool) -> (Sums, [Sums; 2]) {
        let i = 2 * usize::from(minus);
        let halves = [self.r.sums[i], self.r.sums[i + 1]];
        (halves[0].plus(&halves[1]), halves)
    }

    /// The merged rows of this reflection: one, or one per Friedel side
    /// observed.
    fn rows(&self, anomalous: bool, out: &mut Vec<Row>) {
        if anomalous {
            for minus in [false, true] {
                let (all, halves) = self.side(minus);
                if all.n > 0 {
                    out.push(Row {
                        all,
                        halves,
                        dev: self.dev.map(|d| d[1 + usize::from(minus)]),
                    });
                }
            }
        } else {
            let s = &self.r.sums;
            let halves = [s[0].plus(&s[2]), s[1].plus(&s[3])];
            out.push(Row {
                all: halves[0].plus(&halves[1]),
                halves,
                dev: self.dev.map(|d| d[0]),
            });
        }
    }
}

/// One merged reflection (or Friedel side).
#[derive(Debug, Clone, Copy)]
struct Row {
    all: Sums,
    halves: [Sums; 2],
    dev: Option<f64>,
}

impl Row {
    fn intensity(&self) -> f64 {
        self.all.weighted_mean()
    }
    fn sigma(&self) -> f64 {
        (1.0 / self.all.sum_w).sqrt()
    }
    /// Both halves observed.
    fn split(&self) -> bool {
        self.halves[0].n > 0 && self.halves[1].n > 0
    }
}

/// scitbx's `linear_correlation`: the coefficient, 0 where undefined.
pub fn linear_correlation(x: &[f64], y: &[f64]) -> (f64, bool) {
    let n = x.len();
    if n == 0 {
        return (0.0, false);
    }
    let mean_x = x.iter().sum::<f64>() / n as f64;
    let mean_y = y.iter().sum::<f64>() / n as f64;
    let (mut num, mut sx, mut sy) = (0.0, 0.0, 0.0);
    for (a, b) in x.iter().zip(y) {
        let (dx, dy) = (a - mean_x, b - mean_y);
        num += dx * dy;
        sx += dx * dx;
        sy += dy * dy;
    }
    let den = (sx * sy).sqrt();
    if num == 0.0 && den == 0.0 {
        (0.0, true)
    } else if den > (num * 1e-15).abs() {
        (num / den, true)
    } else {
        (0.0, false)
    }
}

/// scitbx's `linear_regression` (y = slope·x + intercept): `None` where not
/// well defined.
fn linear_regression(x: &[f64], y: &[f64]) -> Option<(f64, f64)> {
    if x.is_empty() {
        return None;
    }
    let (mut min_x, mut max_x, mut min_y, mut max_y) = (x[0], x[0], y[0], y[0]);
    let (mut sum_x, mut sum_x2, mut sum_y, mut sum_xy) = (x[0], x[0] * x[0], y[0], x[0] * y[0]);
    for i in 1..x.len() {
        min_x = min_x.min(x[i]);
        max_x = max_x.max(x[i]);
        min_y = min_y.min(y[i]);
        max_y = max_y.max(y[i]);
        sum_x += x[i];
        sum_x2 += x[i] * x[i];
        sum_y += y[i];
        sum_xy += x[i] * y[i];
    }
    let n = x.len() as f64;
    if min_x == max_x {
        return None;
    }
    if min_y == max_y {
        return Some((0.0, min_y));
    }
    let dx = (min_x - sum_x / n).abs().max((max_x - sum_x / n).abs());
    let dy = (min_y - sum_y / n).abs().max((max_y - sum_y / n).abs());
    if dx == 0.0 {
        return None;
    }
    if dy == 0.0 {
        return Some((0.0, sum_y / n));
    }
    if dx < dy * 1e-15 {
        return None;
    }
    let d = n * sum_x2 - sum_x * sum_x;
    if d == 0.0 {
        return Some((0.0, 0.0));
    }
    Some((
        (n * sum_xy - sum_x * sum_y) / d,
        (sum_x2 * sum_y - sum_x * sum_xy) / d,
    ))
}

/// The significance of a correlation `r` over `n` pairs and its critical
/// value (iotbx's `compute_cc_significance`).
pub fn cc_significance(r: f64, n: usize) -> (bool, f64) {
    if r == -1.0 || n <= 2 {
        return (false, 0.0);
    }
    let df = (n - 2) as f64;
    let t = student_t_quantile(df, 1.0 - CC_SIGNIFICANCE_LEVEL);
    let critical = t / (df + t * t).sqrt();
    (r > critical, critical)
}

fn mean(values: impl Iterator<Item = f64>) -> Option<f64> {
    let (mut sum, mut n) = (0.0, 0usize);
    for v in values {
        sum += v;
        n += 1;
    }
    (n > 0).then(|| sum / n as f64)
}

/// numpy's median (the mean of the two central values for an even count).
fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    }
}

/// One anomalous probability plot (cctbx's `anomalous_probability_plot`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProbabilityPlot {
    pub slope: Option<f64>,
    pub intercept: Option<f64>,
    pub n_pairs: Option<usize>,
    pub expected_delta: Option<f64>,
}

impl ProbabilityPlot {
    /// The normal probability plot of ΔI/σ(ΔI), sorted, against the normal
    /// quantiles of (i + ½)/n, optionally only where |quantile| < `delta`.
    fn new(mut y: Vec<f64>, delta: Option<f64>) -> Self {
        let empty = Self {
            slope: None,
            intercept: None,
            n_pairs: None,
            expected_delta: delta,
        };
        if y.is_empty() {
            return empty;
        }
        y.sort_by(f64::total_cmp);
        let n = y.len() as f64;
        let mut x: Vec<f64> = (0..y.len())
            .map(|i| normal_quantile((i as f64 + 0.5) / n))
            .collect();
        if let Some(delta) = delta {
            let keep: Vec<bool> = x.iter().map(|q| q.abs() < delta).collect();
            let mut k = keep.iter();
            x.retain(|_| *k.next().expect("same length"));
            let mut k = keep.iter();
            y.retain(|_| *k.next().expect("same length"));
        }
        match linear_regression(&x, &y) {
            Some((slope, intercept)) => Self {
                slope: Some(slope),
                intercept: Some(intercept),
                n_pairs: Some(x.len()),
                expected_delta: delta,
            },
            None => empty,
        }
    }

    fn to_json(self) -> Value {
        json!({
            "slope": self.slope,
            "intercept": self.intercept,
            "n_pairs": self.n_pairs,
            "expected_delta": self.expected_delta,
        })
    }
}

/// The statistics of one resolution shell, or of all of them (iotbx's
/// `merging_stats`). `None` where iotbx reports `None`.
#[derive(Debug, Clone, PartialEq)]
pub struct MergingStats {
    pub anomalous: bool,
    pub d_max: f64,
    pub d_min: f64,
    pub n_obs: u64,
    pub n_uniq: usize,
    pub completeness: f64,
    pub anom_completeness: Option<f64>,
    pub anom_signal: Option<f64>,
    pub delta_i_mean_over_sig_delta_i_mean: Option<f64>,
    pub anom_probability_plot_all_data: Option<ProbabilityPlot>,
    pub anom_probability_plot_expected_delta: Option<ProbabilityPlot>,
    /// Multiplicity → number of unique reflections.
    pub redundancies: BTreeMap<u64, usize>,
    pub mean_redundancy: f64,
    pub i_mean: f64,
    pub sigi_mean: f64,
    pub i_over_sigma_mean: f64,
    pub i_mean_over_sigi_mean: f64,
    pub unmerged_i_over_sigma_mean: f64,
    pub r_merge: Option<f64>,
    pub r_meas: Option<f64>,
    pub r_pim: Option<f64>,
    pub r_anom: Option<f64>,
    pub cc_one_half: f64,
    pub cc_one_half_n_refl: usize,
    pub cc_one_half_significance: Option<bool>,
    pub cc_one_half_critical_value: Option<f64>,
    pub cc_anom: f64,
    pub cc_anom_n_pairs: usize,
    pub cc_anom_significance: Option<bool>,
    pub cc_anom_critical_value: Option<f64>,
    pub cc_one_half_sigma_tau: f64,
    pub cc_one_half_sigma_tau_n_refl: usize,
    pub cc_one_half_sigma_tau_significance: Option<bool>,
    pub cc_one_half_sigma_tau_critical_value: Option<f64>,
    pub cc_star: f64,
}

/// A Bijvoet pair: the merged plus and minus rows of an acentric reflection.
struct Pair {
    plus: Row,
    minus: Row,
}

fn pairs(refls: &[Refl]) -> Vec<Pair> {
    refls
        .iter()
        .filter_map(|r| {
            let mut rows = Vec::with_capacity(2);
            r.rows(true, &mut rows);
            (rows.len() == 2).then(|| Pair {
                plus: rows[0],
                minus: rows[1],
            })
        })
        .collect()
}

/// cctbx's merged σ with internal variance (`use_internal_variance=True`):
/// the larger of the weighted sample variance over n and 1/Σw; the
/// observation's σ for a single one.
fn internal_sigma(s: &Sums) -> f64 {
    if s.n < 2 {
        return (1.0 / s.sum_w).sqrt();
    }
    let wvariance = s.sum_w / (s.sum_w * s.sum_w - s.sum_w2) * s.wm2;
    (wvariance / s.n as f64).max(1.0 / s.sum_w).sqrt()
}

/// Ranom: Σ|I⁺ − I⁻| / Σ|Ī| over Bijvoet pairs (cctbx's `r_anom`).
fn r_anom(pairs: &[Pair]) -> Option<f64> {
    let (mut num, mut den) = (0.0, 0.0);
    for p in pairs {
        let (ip, im) = (p.plus.intensity(), p.minus.intensity());
        num += (ip - im).abs();
        let (sp, sm) = (internal_sigma(&p.plus.all), internal_sigma(&p.minus.all));
        let (wp, wm) = (1.0 / (sp * sp), 1.0 / (sm * sm));
        den += ((wp * ip + wm * im) / (wp + wm)).abs();
    }
    (den > 0.0).then(|| num / den)
}

/// CCano: the correlation of the halves' anomalous differences, from
/// unweighted half means, and the number of pairs.
fn cc_anom(refls: &[Refl]) -> (f64, usize) {
    let mut x = [Vec::new(), Vec::new()];
    for r in refls {
        let s = &r.r.sums;
        if s.iter().all(|h| h.n > 0) {
            for (h, x) in x.iter_mut().enumerate() {
                x.push(s[h].mean() - s[2 + h].mean());
            }
        }
    }
    (linear_correlation(&x[0], &x[1]).0, x[0].len())
}

fn merging_stats(
    refls: &[Refl],
    anomalous: bool,
    d_range: Option<(f64, f64)>,
    complete: &CompleteSet,
    probability_plot: bool,
) -> Result<MergingStats, String> {
    let mut rows = Vec::with_capacity(refls.len() * (1 + usize::from(anomalous)));
    for r in refls {
        r.rows(anomalous, &mut rows);
    }
    let (cc_anom, cc_anom_n_pairs) = cc_anom(refls);
    let bijvoet = pairs(refls);
    let r_anom = r_anom(&bijvoet);
    let max_d_star_sq = refls.iter().map(|r| r.d_star_sq).fold(f64::NAN, f64::max);
    let min_d_star_sq = refls.iter().map(|r| r.d_star_sq).fold(f64::NAN, f64::min);
    let (d_max, d_min) =
        d_range.unwrap_or((d_star_sq_as_d(min_d_star_sq), d_star_sq_as_d(max_d_star_sq)));
    let n_obs: u64 = rows.iter().map(|r| r.all.n).sum();
    let n_uniq = rows.len();

    // The complete set: complete_set() of the merged array (down to its own
    // highest-resolution reflection), then the shell's limits.
    let filter = |q: Query| Query {
        filter_d_max: Some(d_max),
        filter_d_min: Some(d_min),
        ..q
    };
    let expected = if n_uniq > 0 {
        complete.count(&filter(Query {
            d_min: d_star_sq_as_d(max_d_star_sq),
            exact_d_min: true,
            filter_d_max: None,
            filter_d_min: None,
        }))
    } else {
        complete.count(&filter(Query {
            d_min,
            exact_d_min: false,
            filter_d_max: None,
            filter_d_min: None,
        }))
    }
    .expected(anomalous);
    if expected == 0 {
        // iotbx's StatisticsError, which fails the whole statistics call
        // (DIALS then has none, or no cut statistics).
        return Err(format!(
            "No reflections within specified resolution range ({d_max:.6} - {d_min:.6})"
        ));
    }
    let completeness = (n_uniq as f64 / expected as f64).min(1.0);

    let mut stats = MergingStats {
        anomalous,
        d_max,
        d_min,
        n_obs,
        n_uniq,
        completeness,
        anom_completeness: None,
        anom_signal: None,
        delta_i_mean_over_sig_delta_i_mean: None,
        anom_probability_plot_all_data: None,
        anom_probability_plot_expected_delta: None,
        redundancies: BTreeMap::new(),
        mean_redundancy: 0.0,
        i_mean: 0.0,
        sigi_mean: 0.0,
        i_over_sigma_mean: 0.0,
        i_mean_over_sigi_mean: 0.0,
        unmerged_i_over_sigma_mean: 0.0,
        r_merge: None,
        r_meas: None,
        r_pim: None,
        r_anom,
        cc_one_half: 0.0,
        cc_one_half_n_refl: 0,
        cc_one_half_significance: None,
        cc_one_half_critical_value: None,
        cc_anom,
        cc_anom_n_pairs,
        cc_anom_significance: None,
        cc_anom_critical_value: None,
        cc_one_half_sigma_tau: 0.0,
        cc_one_half_sigma_tau_n_refl: 0,
        cc_one_half_sigma_tau_significance: None,
        cc_one_half_sigma_tau_critical_value: None,
        cc_star: 0.0,
    };

    if anomalous {
        // anomalous_completeness: Bijvoet pairs over the acentric reflections
        // of the complete set between the shell's limits.
        stats.anom_completeness = Some(if refls.is_empty() {
            0.0
        } else {
            let acentric = complete
                .count(&Query {
                    d_min,
                    exact_d_min: false,
                    filter_d_max: Some(d_max),
                    filter_d_min: None,
                })
                .acentric;
            if acentric == 0 {
                0.0
            } else {
                (bijvoet.len() as f64 / acentric as f64).min(1.0)
            }
        });
        // anomalous_signal: on amplitudes √I of pairs with both I > 0.
        let positive: Vec<(f64, f64)> = bijvoet
            .iter()
            .map(|p| (p.plus.intensity(), p.minus.intensity()))
            .filter(|&(a, b)| a > 0.0 && b > 0.0)
            .map(|(a, b)| (a.sqrt(), b.sqrt()))
            .collect();
        stats.anom_signal = Some(if positive.is_empty() {
            0.0
        } else {
            let n = positive.len() as f64;
            let sq_diff = positive.iter().map(|(a, b)| (a - b) * (a - b)).sum::<f64>() / n;
            let sum_sq = positive.iter().map(|(a, b)| a * a + b * b).sum::<f64>() / n;
            (2.0 * sq_diff / sum_sq).sqrt()
        });
        // ΔI and σ(ΔI) of the pairs.
        let dano: Vec<(f64, f64)> = bijvoet
            .iter()
            .map(|p| {
                let (sp, sm) = (p.plus.sigma(), p.minus.sigma());
                (
                    p.plus.intensity() - p.minus.intensity(),
                    (sp * sp + sm * sm).sqrt(),
                )
            })
            .filter(|&(_, s)| s > 0.0)
            .collect();
        if !dano.is_empty() {
            let mean_abs = mean(dano.iter().map(|d| d.0.abs())).expect("pairs");
            let mean_sigma = mean(dano.iter().map(|d| d.1)).expect("pairs");
            stats.delta_i_mean_over_sig_delta_i_mean = Some(mean_abs / mean_sigma);
        }
        if probability_plot {
            let y: Vec<f64> = dano.iter().map(|(d, s)| d / s).collect();
            stats.anom_probability_plot_all_data = Some(ProbabilityPlot::new(y.clone(), None));
            stats.anom_probability_plot_expected_delta =
                Some(ProbabilityPlot::new(y, Some(PROBABILITY_PLOT_DELTA)));
        }
    }

    for r in &rows {
        *stats.redundancies.entry(r.all.n).or_default() += 1;
    }
    if n_uniq == 0 {
        return Ok(stats);
    }
    stats.mean_redundancy = mean(rows.iter().map(|r| r.all.n as f64)).expect("rows");
    stats.i_mean = mean(rows.iter().map(Row::intensity)).expect("rows");
    stats.sigi_mean = mean(rows.iter().map(Row::sigma)).expect("rows");
    stats.i_over_sigma_mean = mean(
        rows.iter()
            .filter(|r| r.sigma() > 0.0)
            .map(|r| r.intensity() / r.sigma()),
    )
    .unwrap_or(f64::NAN);
    stats.i_mean_over_sigi_mean = stats.i_mean / stats.sigi_mean;
    stats.unmerged_i_over_sigma_mean =
        rows.iter().map(|r| r.all.sum_i_over_sigma).sum::<f64>() / n_obs as f64;

    // R factors, where pass 2 ran.
    if rows.iter().all(|r| r.dev.is_some()) {
        let (mut num, mut den, mut meas, mut pim) = (0.0, 0.0, 0.0, 0.0);
        for r in rows.iter().filter(|r| r.all.n > 1) {
            let n = r.all.n as f64;
            let dev = r.dev.expect("checked");
            num += dev;
            den += r.all.sum_i;
            meas += (n / (n - 1.0)).sqrt() * dev;
            pim += (1.0 / (n - 1.0)).sqrt() * dev;
        }
        let ratio = |x: f64| if den == 0.0 { 0.0 } else { x / den };
        stats.r_merge = Some(ratio(num));
        stats.r_meas = Some(ratio(meas));
        stats.r_pim = Some(ratio(pim));
    }

    // CC½ from the half datasets.
    let (x, y): (Vec<f64>, Vec<f64>) = rows
        .iter()
        .filter(|r| r.split())
        .map(|r| (r.halves[0].weighted_mean(), r.halves[1].weighted_mean()))
        .unzip();
    stats.cc_one_half = linear_correlation(&x, &y).0;
    stats.cc_one_half_n_refl = x.len();

    // CC½ σ-τ: unweighted means and unit-σ internal variances.
    let multiple: Vec<(f64, f64)> = rows
        .iter()
        .filter(|r| r.all.n > 1)
        .map(|r| {
            let n = r.all.n as f64;
            let variance = n / (n * n - n) * r.all.m2;
            let sigma = (variance / n).max(1.0 / n).sqrt();
            (r.all.mean(), sigma * sigma)
        })
        .collect();
    stats.cc_one_half_sigma_tau_n_refl = multiple.len();
    if multiple.len() > 1 {
        let n = multiple.len() as f64;
        let m = multiple.iter().map(|v| v.0).sum::<f64>() / n;
        let var_y = multiple.iter().map(|v| (v.0 - m) * (v.0 - m)).sum::<f64>() / (n - 1.0);
        let var_e = 2.0 * (multiple.iter().map(|v| v.1).sum::<f64>() / n);
        stats.cc_one_half_sigma_tau = (var_y - 0.5 * var_e) / (var_y + 0.5 * var_e);
    }

    let (s, c) = cc_significance(stats.cc_one_half, stats.cc_one_half_n_refl);
    stats.cc_one_half_significance = Some(s);
    stats.cc_one_half_critical_value = Some(c);
    let (s, c) = cc_significance(stats.cc_anom, stats.cc_anom_n_pairs);
    stats.cc_anom_significance = Some(s);
    stats.cc_anom_critical_value = Some(c);
    let (s, c) = cc_significance(stats.cc_one_half_sigma_tau, n_uniq);
    stats.cc_one_half_sigma_tau_significance = Some(s);
    stats.cc_one_half_sigma_tau_critical_value = Some(c);
    let cc = stats.cc_one_half;
    stats.cc_star = if cc == 0.0 {
        0.0
    } else if cc < -0.999 {
        f64::NEG_INFINITY
    } else {
        cc.signum() * (2.0 * cc.abs() / (1.0 + cc)).sqrt()
    };
    Ok(stats)
}

impl MergingStats {
    /// The values in the layout of the DIALS captures (`merge_pal.py`, the
    /// attributes of an iotbx `merging_stats`).
    pub fn to_json(&self) -> Value {
        let plot = |p: &Option<ProbabilityPlot>| p.map_or(Value::Null, ProbabilityPlot::to_json);
        let redundancies: serde_json::Map<String, Value> = self
            .redundancies
            .iter()
            .map(|(n, count)| (n.to_string(), json!(count)))
            .collect();
        json!({
            "d_max": self.d_max,
            "d_min": self.d_min,
            "n_obs": self.n_obs,
            "n_uniq": self.n_uniq,
            "completeness": self.completeness,
            "anom_completeness": self.anom_completeness,
            "anom_signal": self.anom_signal,
            "delta_i_mean_over_sig_delta_i_mean": self.delta_i_mean_over_sig_delta_i_mean,
            "anom_probability_plot_all_data": plot(&self.anom_probability_plot_all_data),
            "anom_probability_plot_expected_delta": plot(&self.anom_probability_plot_expected_delta),
            "redundancies": redundancies,
            "mean_redundancy": self.mean_redundancy,
            "i_mean": self.i_mean,
            "sigi_mean": self.sigi_mean,
            "i_over_sigma_mean": self.i_over_sigma_mean,
            "i_mean_over_sigi_mean": self.i_mean_over_sigi_mean,
            "unmerged_i_over_sigma_mean": self.unmerged_i_over_sigma_mean,
            "r_merge": self.r_merge,
            "r_meas": self.r_meas,
            "r_pim": self.r_pim,
            "r_anom": self.r_anom,
            "cc_one_half": self.cc_one_half,
            "cc_one_half_n_refl": self.cc_one_half_n_refl,
            "cc_one_half_significance": self.cc_one_half_significance,
            "cc_one_half_critical_value": self.cc_one_half_critical_value,
            "cc_anom": self.cc_anom,
            "cc_anom_n_pairs": self.cc_anom_n_pairs,
            "cc_anom_significance": self.cc_anom_significance,
            "cc_anom_critical_value": self.cc_anom_critical_value,
            "cc_one_half_sigma_tau": self.cc_one_half_sigma_tau,
            "cc_one_half_sigma_tau_n_refl": self.cc_one_half_sigma_tau_n_refl,
            "cc_one_half_sigma_tau_significance": self.cc_one_half_sigma_tau_significance,
            "cc_one_half_sigma_tau_critical_value": self.cc_one_half_sigma_tau_critical_value,
            "cc_star": self.cc_star,
            "cc_one_half_method": "half_dataset",
            "n_neg_sigmas": 0,
            "n_zero_sigmas": 0,
            "n_rejected_before_merge": 0,
            "n_rejected_after_merge": 0,
        })
    }
}

/// A statistic overall and per shell, as DIALS' `MergingStatistic`.
#[derive(Debug, Clone, PartialEq)]
pub struct Binned {
    pub value: Option<f64>,
    pub value_binned: Vec<Option<f64>>,
    /// Kish's effective sample size, for the weighted correlations.
    pub neff: Option<f64>,
    pub neff_binned: Option<Vec<Option<f64>>>,
}

impl Binned {
    /// The critical value of each shell's correlation, from its effective
    /// sample size rounded up (DIALS' `compute_cc_significance_levels`).
    pub fn critical_values(&self) -> Vec<Option<f64>> {
        match &self.neff_binned {
            None => vec![None; self.value_binned.len()],
            Some(neff) => self
                .value_binned
                .iter()
                .zip(neff)
                .map(|(cc, n)| match (cc, n) {
                    (Some(cc), Some(n)) => Some(cc_significance(*cc, n.ceil() as usize).1),
                    _ => None,
                })
                .collect(),
        }
    }

    fn to_json(&self) -> Value {
        json!({
            "value": self.value,
            "value_binned": self.value_binned,
            "neff": self.neff,
            "neff_binned": self.neff_binned,
            "significance_critical_values": self.critical_values(),
        })
    }
}

/// A merged half-dataset pair of one reflection (or Friedel side).
#[derive(Debug, Clone, Copy)]
struct Halves {
    i: [f64; 2],
    sigma: [f64; 2],
}

impl Halves {
    fn new(halves: &[Sums; 2]) -> Self {
        Self {
            i: halves.map(|h| h.weighted_mean()),
            sigma: halves.map(|h| (1.0 / h.sum_w).sqrt()),
        }
    }
}

/// Rsplit over half-dataset pairs (DIALS' `calc_rsplit`).
fn r_split(pairs: &[Halves], weighted: bool) -> f64 {
    if pairs.is_empty() {
        return 0.0;
    }
    if weighted {
        let (mut num, mut den) = (0.0, 0.0);
        for p in pairs {
            let v = p.sigma[0] * p.sigma[0] + p.sigma[1] * p.sigma[1];
            num += (p.i[0] - p.i[1]).abs() / v;
            den += (p.i[0] + p.i[1]) / v;
        }
        if den == 0.0 {
            -1.0
        } else {
            std::f64::consts::SQRT_2 * num / den
        }
    } else {
        let den = 0.5 * pairs.iter().map(|p| p.i[0] + p.i[1]).sum::<f64>();
        if den == 0.0 {
            -1.0
        } else {
            (1.0 / std::f64::consts::SQRT_2)
                * pairs.iter().map(|p| (p.i[0] - p.i[1]).abs()).sum::<f64>()
                / den
        }
    }
}

/// DIALS' `weighted_cchalf`: the correlation of the halves weighted by
/// 1/(σ₁² + σ₂² + τ²), and Kish's effective sample size. `None` for fewer
/// than two pairs or no spread.
fn weighted_cc(pairs: &[Halves]) -> (Option<f64>, f64) {
    match pairs.len() {
        0 => return (None, 0.0),
        1 => return (None, 1.0),
        _ => {}
    }
    let v: Vec<f64> = pairs
        .iter()
        .map(|p| p.sigma[0] * p.sigma[0] + p.sigma[1] * p.sigma[1])
        .collect();
    let tausq = VARIANCE_FLOOR_FRACTION * median(&mut v.clone());
    let w: Vec<f64> = v.iter().map(|v| 1.0 / (v + tausq)).collect();
    let sum_w: f64 = w.iter().sum();
    let w: Vec<f64> = w.iter().map(|w| w / sum_w).collect();
    let xbar: f64 = pairs.iter().zip(&w).map(|(p, w)| p.i[0] * w).sum();
    let ybar: f64 = pairs.iter().zip(&w).map(|(p, w)| p.i[1] * w).sum();
    let (mut sxy, mut sx, mut sy) = (0.0, 0.0, 0.0);
    for (p, w) in pairs.iter().zip(&w) {
        let (dx, dy) = (p.i[0] - xbar, p.i[1] - ybar);
        sxy += dx * dy * w;
        sx += dx * dx * w;
        sy += dy * dy * w;
    }
    if sx == 0.0 || sy == 0.0 {
        return (None, 1.0);
    }
    let neff = 1.0 / w.iter().map(|w| w * w).sum::<f64>();
    (Some(sxy / (sx * sy).sqrt()), neff)
}

/// The anomalous differences of the two halves, weighted means (DIALS'
/// `weighted_anom_correlation` input), of reflections with both halves on
/// both Friedel sides.
fn dano_halves(refls: &[Refl]) -> Vec<Halves> {
    refls
        .iter()
        .filter(|r| r.r.sums.iter().all(|h| h.n > 0))
        .map(|r| {
            let plus = Halves::new(&[r.r.sums[0], r.r.sums[1]]);
            let minus = Halves::new(&[r.r.sums[2], r.r.sums[3]]);
            Halves {
                i: [0, 1].map(|h| plus.i[h] - minus.i[h]),
                sigma: [0, 1].map(|h| {
                    (plus.sigma[h] * plus.sigma[h] + minus.sigma[h] * minus.sigma[h]).sqrt()
                }),
            }
        })
        .collect()
}

/// The merged half datasets of the reflections with at least two
/// observations, as `IHALF1/2`, `SIGIHALF1/2` and `NHALF1/2` (DIALS'
/// `merge_half_datasets`, non-anomalous). A half with no observation (with
/// `merging.split=crystal`, all of a reflection's observations can come from
/// crystals of one half) has no intensity.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HalfDatasets {
    pub hkl: Vec<[i32; 3]>,
    pub intensity: [Vec<Option<f64>>; 2],
    pub sigma: [Vec<Option<f64>>; 2],
    pub n: [Vec<u64>; 2],
}

/// The statistics of one data set, normal or anomalous (iotbx's
/// `dataset_statistics` with DIALS' additions).
#[derive(Debug, Clone, PartialEq)]
pub struct DatasetStatistics {
    pub overall: MergingStats,
    pub bins: Vec<MergingStats>,
    /// The bins' CC½, weighted by their `cc_one_half_n_refl`.
    pub cc_one_half_overall: Option<f64>,
    pub cc_one_half_sigma_tau_overall: Option<f64>,
    pub r_split: Option<Binned>,
    pub weighted_r_split: Option<Binned>,
    pub weighted_cc_data: Option<Binned>,
    pub weighted_cc_anom_data: Option<Binned>,
}

impl DatasetStatistics {
    pub fn to_json(&self) -> Value {
        let binned = |b: &Option<Binned>| b.as_ref().map_or(Value::Null, Binned::to_json);
        json!({
            "overall": self.overall.to_json(),
            "bins": self.bins.iter().map(MergingStats::to_json).collect::<Vec<_>>(),
            "anom_extra": if self.overall.anomalous { "" } else { " (non-anomalous)" },
            "cc_one_half_overall": self.cc_one_half_overall,
            "cc_one_half_sigma_tau_overall": self.cc_one_half_sigma_tau_overall,
            "r_split": binned(&self.r_split),
            "weighted_r_split": binned(&self.weighted_r_split),
            "weighted_cc_data": binned(&self.weighted_cc_data),
            "weighted_cc_anom_data": binned(&self.weighted_cc_anom_data),
            "variance_floor_fraction": VARIANCE_FLOOR_FRACTION,
        })
    }
}

/// The normal and (with `anomalous`) anomalous statistics of a merge, the
/// shells they share, and the half datasets.
#[derive(Debug, Clone, PartialEq)]
pub struct Statistics {
    pub binning: Binning,
    pub normal: DatasetStatistics,
    /// `None` without `anomalous`, or where no reflection has two observations
    /// on one Friedel side (DIALS warns and skips them).
    pub anomalous: Option<DatasetStatistics>,
    /// With `additional_stats`.
    pub half_datasets: Option<HalfDatasets>,
}

impl Statistics {
    pub fn to_json(&self) -> Value {
        json!({
            "stats": self.normal.to_json(),
            "anom_stats": self.anomalous.as_ref().map_or(Value::Null, DatasetStatistics::to_json),
            "bin_limits_d_star_sq": self.binning.limits,
        })
    }
}

/// A weighted mean over the bins, `None` where the weights sum to zero
/// (`flex.mean_weighted` gives NaN).
fn mean_weighted(values: impl Iterator<Item = (f64, usize)>) -> Option<f64> {
    let (mut num, mut den) = (0.0, 0.0);
    for (v, w) in values {
        num += v * w as f64;
        den += w as f64;
    }
    (den != 0.0).then(|| num / den)
}

fn dataset_statistics(
    refls: &[Refl],
    binning: &Binning,
    anomalous: bool,
    additional: bool,
    complete: &CompleteSet,
) -> Result<DatasetStatistics, String> {
    let n_bins = binning.n_bins();
    let mut by_bin: Vec<Vec<Refl>> = vec![Vec::new(); n_bins + 2];
    for r in refls {
        by_bin[r.bin].push(*r);
    }
    let overall = merging_stats(refls, anomalous, None, complete, true)?;
    let bins: Vec<MergingStats> = (1..=n_bins)
        .map(|i| {
            merging_stats(
                &by_bin[i],
                anomalous,
                Some(binning.bin_d_range(i)),
                complete,
                false,
            )
        })
        .collect::<Result<_, _>>()?;
    let cc_one_half_overall =
        mean_weighted(bins.iter().map(|b| (b.cc_one_half, b.cc_one_half_n_refl)));
    let cc_one_half_sigma_tau_overall = mean_weighted(
        bins.iter()
            .map(|b| (b.cc_one_half_sigma_tau, b.cc_one_half_sigma_tau_n_refl)),
    );
    let mut stats = DatasetStatistics {
        overall,
        bins,
        cc_one_half_overall,
        cc_one_half_sigma_tau_overall,
        r_split: None,
        weighted_r_split: None,
        weighted_cc_data: None,
        weighted_cc_anom_data: None,
    };
    if !additional {
        return Ok(stats);
    }
    // The half datasets of the reflections (or Friedel sides) with an
    // observation in each half.
    let halves = |refls: &[Refl]| -> Vec<Halves> {
        let mut rows = Vec::new();
        for r in refls {
            r.rows(anomalous, &mut rows);
        }
        rows.iter()
            .filter(|r| r.split())
            .map(|r| Halves::new(&r.halves))
            .collect()
    };
    let all = halves(refls);
    let shells: Vec<Vec<Halves>> = (1..=n_bins).map(|i| halves(&by_bin[i])).collect();
    let plain = |weighted: bool| Binned {
        value: Some(r_split(&all, weighted)),
        value_binned: shells.iter().map(|p| Some(r_split(p, weighted))).collect(),
        neff: None,
        neff_binned: None,
    };
    stats.r_split = Some(plain(false));
    stats.weighted_r_split = Some(plain(true));
    let correlated =
        |overall: (Option<f64>, f64), shells: Vec<(Option<f64>, Option<f64>)>| Binned {
            value: overall.0,
            value_binned: shells.iter().map(|s| s.0).collect(),
            neff: Some(overall.1),
            neff_binned: Some(shells.iter().map(|s| s.1).collect()),
        };
    stats.weighted_cc_data = Some(correlated(
        weighted_cc(&all),
        shells
            .iter()
            .map(|p| {
                let (cc, neff) = weighted_cc(p);
                (cc, Some(neff))
            })
            .collect(),
    ));
    stats.weighted_cc_anom_data = Some(correlated(
        weighted_cc(&dano_halves(refls)),
        (1..=n_bins)
            .map(|i| {
                if by_bin[i].is_empty() {
                    (None, None)
                } else {
                    let (cc, neff) = weighted_cc(&dano_halves(&by_bin[i]));
                    (cc, Some(neff))
                }
            })
            .collect(),
    ));
    Ok(stats)
}

/// The merging statistics of `state` inside `resolution`, with the R factors
/// where `deviations` (pass 2, one per reflection slot) are given.
pub fn statistics(
    state: &State,
    asu: &Asu,
    resolution: Resolution,
    deviations: Option<&[Deviations]>,
    settings: Settings,
) -> Result<Statistics, String> {
    let cell = state.cell()?;
    let group = SpaceGroup::from_name(&format!("hall:{}", state.space_group_hall))?;
    let reflections = state.table.reflections();
    if let Some(d) = deviations
        && d.len() != reflections.len()
    {
        return Err(format!(
            "{} deviations for {} reflections",
            d.len(),
            reflections.len()
        ));
    }
    let mut refls: Vec<Refl> = reflections
        .iter()
        .enumerate()
        .filter_map(|(slot, r)| {
            let d_star_sq = cell.d_star_sq(r.asu);
            resolution
                .contains(d_star_sq_as_d(d_star_sq))
                .then(|| Refl {
                    r,
                    d_star_sq,
                    centric: false,
                    bin: 0,
                    dev: deviations.map(|d| &d[slot]),
                })
        })
        .collect();
    if refls.is_empty() {
        return Err("no reflections inside the resolution limits".into());
    }
    // iotbx sorts by packed index; the order changes nothing but rounding.
    refls.sort_by_key(|r| r.r.asu);
    // The shells span the d*² of the unmerged indices, as cctbx's binner
    // over the unmerged array. Where the resolution limits leave reflections
    // out, the observed range of the rest is not kept: the ASU indices' range
    // stands in, which can differ in the last bit (a cell with its symmetry
    // broken by rounding).
    let ranged = reflections.iter().filter(|r| r.all().n > 0).count() == refls.len();
    let (min, max) = match state.observed_d_star_sq {
        Some([lo, hi]) if ranged => (lo, hi),
        _ => (
            refls
                .iter()
                .map(|r| r.d_star_sq)
                .fold(f64::INFINITY, f64::min),
            refls.iter().map(|r| r.d_star_sq).fold(0.0, f64::max),
        ),
    };
    let binning = Binning::new(settings.n_bins, min, max)?;
    for r in &mut refls {
        r.bin = binning.bin(r.d_star_sq);
        r.centric = is_centric(&group, r.r.asu);
    }
    // The complete set down to the smaller of the data's d_min and the last
    // shell's limit.
    let last = d_star_sq_as_d(*binning.limits.last().expect("limits"));
    let complete = CompleteSet::new(
        &cell,
        &group,
        asu,
        last.min(d_star_sq_as_d(max)) * (1.0 - 1e-5),
    )?;
    if refls.iter().all(|r| r.r.all().n < 2) {
        return Err(
            "Dataset contains no equivalent reflections, merging statistics cannot be calculated"
                .into(),
        );
    }
    let normal = dataset_statistics(
        &refls,
        &binning,
        false,
        settings.additional_stats,
        &complete,
    )?;
    let anomalous = if settings.anomalous
        && refls
            .iter()
            .any(|r| r.r.friedel(false).n > 1 || r.r.friedel(true).n > 1)
    {
        Some(dataset_statistics(
            &refls,
            &binning,
            true,
            settings.additional_stats,
            &complete,
        )?)
    } else {
        None
    };
    let half_datasets = settings.additional_stats.then(|| {
        let mut h = HalfDatasets::default();
        for r in refls.iter().filter(|r| r.r.all().n > 1) {
            let s = &r.r.sums;
            let halves = [s[0].plus(&s[2]), s[1].plus(&s[3])];
            h.hkl.push(r.r.asu);
            for (k, half) in halves.iter().enumerate() {
                let observed = half.n > 0;
                h.intensity[k].push(observed.then(|| half.weighted_mean()));
                h.sigma[k].push(observed.then(|| (1.0 / half.sum_w).sqrt()));
                h.n[k].push(half.n);
            }
        }
        h
    });
    Ok(Statistics {
        binning,
        normal,
        anomalous,
        half_datasets,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn correlation_and_regression() {
        let (cc, ok) = linear_correlation(&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.5]);
        assert!(ok && cc > 0.99 && cc < 1.0);
        assert_eq!(linear_correlation(&[], &[]), (0.0, false));
        assert_eq!(linear_correlation(&[1.0, 1.0], &[2.0, 3.0]), (0.0, true));
        let (slope, intercept) = linear_regression(&[0.0, 1.0, 2.0], &[1.0, 3.0, 5.0]).unwrap();
        assert!((slope - 2.0).abs() < 1e-15 && (intercept - 1.0).abs() < 1e-15);
        assert_eq!(linear_regression(&[1.0, 1.0], &[0.0, 1.0]), None);
        assert_eq!(
            linear_regression(&[0.0, 1.0], &[4.0, 4.0]),
            Some((0.0, 4.0))
        );
    }

    #[test]
    fn significance() {
        assert_eq!(cc_significance(0.5, 2), (false, 0.0));
        assert_eq!(cc_significance(-1.0, 100), (false, 0.0));
        // DIALS: compute_cc_significance(0.3, 47, 0.01) is (False, 0.3383670677816557).
        let (s, c) = cc_significance(0.3, 47);
        assert!(!s && (c - 0.3383670677816557).abs() < 1e-15, "{c}");
        assert!(cc_significance(0.34, 47).0);
    }

    #[test]
    fn r_split_and_weighted_cc() {
        let p = |a: f64, b: f64, s: f64| Halves {
            i: [a, b],
            sigma: [s, s],
        };
        let pairs = [p(10.0, 12.0, 1.0), p(20.0, 18.0, 2.0), p(5.0, 5.0, 1.0)];
        let r = r_split(&pairs, false);
        assert!((r - (4.0 / std::f64::consts::SQRT_2) / 35.0).abs() < 1e-15);
        assert_eq!(r_split(&[], false), 0.0);
        assert_eq!(r_split(&[p(1.0, -1.0, 1.0)], false), -1.0);
        let (cc, neff) = weighted_cc(&pairs);
        assert!(cc.unwrap() > 0.9 && neff > 1.0 && neff < 3.0);
        assert_eq!(weighted_cc(&pairs[..1]), (None, 1.0));
        assert_eq!(weighted_cc(&[]), (None, 0.0));
    }
}
