//! Packet 5b: the error-model refinement port.
//!
//! A faithful port of the DIALS basic error model (`BasicErrorModel`) for the
//! stills path:
//!
//! - the stills filter (`filter_unsuitable_reflections_stills`): partiality,
//!   I/sigma, scaled-Ih, normalised-deviation and multiplicity stages;
//! - `ErrorModelBinner`: log-spaced intensity bins with a nudge for sparse
//!   bins, deletion of bins below `min_per_bin - 5`, means and bin variances;
//! - `calculate_sorted_deviations`: the central-bulk cutoff for the
//!   norm-deviation fit (the a-parameter target);
//! - `ErrorModelRefinery`: the sequential a/b refinement (50 cycles, a-value
//!   convergence at 1%, the extra a-refine when `a > 0.4` and the fixed-a
//!   `[1.0, 0.02]` fallback), each component a separate LBFGS run with
//!   DIALS' stopping rules;
//! - the final-stage residual/variance updates (`update_variances`, the
//!   output-side variance adjustment).
//!
//! The normal CDF uses libm's `erfc` (Φ = ½·erfc(−x/√2)); the inverse CDF is
//! Acklam's rational approximation with one Newton refinement, matching scipy
//! to ~1e-12.

use std::collections::HashMap;

use rayon::prelude::*;

use quicken_index::lbfgs::{self, Error as LbfgsError, Settings as LbfgsSettings};

// ────────────────────────────────────────────────────────────────────────────
// Standard normal distribution
// ────────────────────────────────────────────────────────────────────────────

/// Φ(x), the standard normal CDF (identical form to scipy's `norm.cdf`).
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * libm::erfc(-x / std::f64::consts::SQRT_2)
}

/// φ(x), the standard normal pdf.
fn norm_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

/// Φ⁻¹(p): Acklam's rational approximation, then one Newton refinement.
pub fn norm_ppf(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383_577_518_672_69e2,
        -3.066479806298116e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;
    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p > P_HIGH {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    };
    // One Newton refinement for ~1e-16 accuracy.
    let delta = norm_cdf(x) - p;
    let phi = norm_pdf(x);
    if phi > 0.0 {
        x -= delta / phi;
    }
    x
}

// ────────────────────────────────────────────────────────────────────────────
// Captured input (the error-pass input JSON)
// ────────────────────────────────────────────────────────────────────────────

/// The per-pass fresh Ih-table input, as captured by `capture5b`.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct InputData {
    pub n_rows: usize,
    pub n_groups: usize,
    pub min_partiality: f64,
    pub use_stills_filtering: bool,
    pub n_bins: usize,
    #[serde(rename = "min_Isigma")]
    pub min_isigma: f64,
    pub min_multiplicity: usize,
    #[serde(rename = "min_Ih")]
    pub min_ih: f64,
    pub initial_a: f64,
    pub initial_b: f64,
    pub key_pair: Vec<i64>,
    pub key_source: Vec<i64>,
    pub group: Vec<i64>,
    pub intensity: Vec<f64>,
    pub variance: Vec<f64>,
    /// Model scale factors (inverse_scale_factor).
    pub g: Vec<f64>,
    /// Per-row expected intensity.
    pub ih: Vec<f64>,
    pub partiality: Option<Vec<f64>>,
}

// ────────────────────────────────────────────────────────────────────────────
// Filtered table
// ────────────────────────────────────────────────────────────────────────────

/// A reflection table that passed the stills filter.
#[derive(Debug, Clone)]
pub struct FilteredTable {
    /// Input row indices (ascending) that passed the filter.
    pub row_idx: Vec<usize>,
    /// Per-row original group id.
    pub group: Vec<i64>,
    pub intensity: Vec<f64>,
    pub variance: Vec<f64>,
    /// Model scale factors.
    pub g: Vec<f64>,
    /// Per-row expected intensity.
    pub ih: Vec<f64>,
    pub partiality: Option<Vec<f64>>,
    /// Multiplicity of each row's group within the filtered table.
    pub n_h: Vec<f64>,
    /// Internal group id (position of the original group among kept groups).
    pub internal_group: Vec<usize>,
}

impl FilteredTable {
    pub fn size(&self) -> usize {
        self.row_idx.len()
    }

    /// `calc_sigmaprime(x, Ih_table)`.
    pub fn sigmaprime(&self, a: f64, b: f64) -> Vec<f64> {
        (0..self.size())
            .into_par_iter()
            .map(|i| a * (self.variance[i] + (b * self.intensity[i]).powi(2)).sqrt() / self.g[i])
            .collect()
    }

    /// `calc_deltahl(Ih_table, n_h, sigmaprime)`.
    pub fn delta_hl(&self, sigmaprime: &[f64]) -> Vec<f64> {
        (0..self.size())
            .into_par_iter()
            .map(|i| {
                let prefactor = ((self.n_h[i] - 1.0) / self.n_h[i]).sqrt();
                prefactor * ((self.intensity[i] / self.g[i]) - self.ih[i]) / sigmaprime[i]
            })
            .collect()
    }
}

/// `filter_unsuitable_reflections_stills` — returns the filtered table, or a
/// `ValueError`-equivalent error message.
pub fn filter_stills(input: &InputData) -> Result<FilteredTable, String> {
    if !input.use_stills_filtering {
        return Err("non-stills reflection filtering is not implemented".into());
    }
    let n = input.intensity.len();
    if n != input.variance.len()
        || n != input.g.len()
        || n != input.ih.len()
        || n != input.group.len()
        || n != input.key_pair.len()
        || n != input.key_source.len()
    {
        return Err("input arrays have inconsistent lengths".into());
    }

    // Steps 1–3, per row: partiality > min_partiality (strict; only if
    // partiality present), I / sqrt(variance) >= min_Isigma (strict >=), and
    // Ih * g * partiality > min_Ih (strict).
    if let Some(p) = &input.partiality
        && p.len() != n
    {
        return Err("partiality length mismatch".into());
    }
    let idx1: Vec<usize> = (0..n)
        .into_par_iter()
        .filter(|&i| {
            if let Some(p) = &input.partiality {
                // Not `<=`: a NaN partiality fails the test.
                let keep = p[i] > input.min_partiality;
                if !keep {
                    return false;
                }
            }
            let isigma = input.intensity[i] / input.variance[i].sqrt();
            if isigma < input.min_isigma {
                return false;
            }
            let mut ih = input.ih[i] * input.g[i];
            if let Some(p) = &input.partiality {
                ih *= p[i];
            }
            ih > input.min_ih
        })
        .collect();

    let counter = GroupCounter::new(&input.group);
    // Step 4: |delta_hl| < 6.0 (strict) with sigmaprime [1.0, 0.0].
    let counts = counter.count(&idx1);
    let table1 = FilteredTable {
        row_idx: idx1.clone(),
        group: idx1.par_iter().map(|&i| input.group[i]).collect(),
        intensity: idx1.par_iter().map(|&i| input.intensity[i]).collect(),
        variance: idx1.par_iter().map(|&i| input.variance[i]).collect(),
        g: idx1.par_iter().map(|&i| input.g[i]).collect(),
        ih: idx1.par_iter().map(|&i| input.ih[i]).collect(),
        partiality: input
            .partiality
            .as_ref()
            .map(|p| idx1.par_iter().map(|&i| p[i]).collect()),
        n_h: idx1
            .par_iter()
            .map(|&i| counts.get(input.group[i]) as f64)
            .collect(),
        internal_group: Vec::new(),
    };
    let sigmaprime = table1.sigmaprime(1.0, 0.0);
    let delta = table1.delta_hl(&sigmaprime);
    let idx2: Vec<usize> = (0..table1.size())
        .into_par_iter()
        .filter(|&j| delta[j].abs() < 6.0)
        .map(|j| table1.row_idx[j])
        .collect();
    drop(table1);

    // Step 5: multiplicity (recomputed) >= min_multiplicity (strict >=).
    let counts2 = counter.count(&idx2);
    let idx3: Vec<usize> = idx2
        .par_iter()
        .copied()
        .filter(|&i| counts2.get(input.group[i]) as f64 >= input.min_multiplicity as f64)
        .collect();

    finish_filter(input, idx3)
}

fn finish_filter(input: &InputData, idx3: Vec<usize>) -> Result<FilteredTable, String> {
    let counter = GroupCounter::new(&input.group);
    // Step 6: minimum reflection count.
    let min_reflections_required = 250usize;
    if idx3.len() < min_reflections_required {
        return Err(format!(
            "Insufficient reflections ({} < {}) to perform error modelling.",
            idx3.len(),
            min_reflections_required
        ));
    }

    // Final table: n_h (counts within the filtered table) + internal group ids
    // (each group's position among the kept groups in ascending id order).
    let counts3 = counter.count(&idx3);
    let positions = counts3.positions();

    Ok(FilteredTable {
        row_idx: idx3.clone(),
        group: idx3.par_iter().map(|&i| input.group[i]).collect(),
        intensity: idx3.par_iter().map(|&i| input.intensity[i]).collect(),
        variance: idx3.par_iter().map(|&i| input.variance[i]).collect(),
        g: idx3.par_iter().map(|&i| input.g[i]).collect(),
        ih: idx3.par_iter().map(|&i| input.ih[i]).collect(),
        partiality: input
            .partiality
            .as_ref()
            .map(|p| idx3.par_iter().map(|&i| p[i]).collect()),
        n_h: idx3
            .par_iter()
            .map(|&i| counts3.get(input.group[i]) as f64)
            .collect(),
        internal_group: idx3
            .par_iter()
            .map(|&i| positions.get(input.group[i]))
            .collect(),
    })
}

/// Rotation data use a group signal/background screen and an internal
/// variance screen. Ih is held at the value before filtering.
pub fn filter_rotation(t: &InputData) -> Result<FilteredTable, String> {
    let n = t.intensity.len();
    if [t.g.len(), t.group.len(), t.variance.len(), t.ih.len()]
        .iter()
        .any(|&k| k != n)
        || t.partiality.as_ref().is_some_and(|p| p.len() != n)
        || t.group.iter().any(|&g| g < 0 || g as usize >= t.n_groups)
    {
        return Err("inconsistent rotation error model input".into());
    }
    let mut stats = vec![(0usize, 0., 0.); t.n_groups];
    let mut rows: Vec<_> = (0..n)
        .filter(|&i| {
            t.partiality
                .as_ref()
                .is_none_or(|p| p[i] > t.min_partiality)
        })
        .collect();
    for &i in &rows {
        let s = &mut stats[t.group[i] as usize];
        s.0 += 1;
        s.1 += t.intensity[i] / t.variance[i];
    }
    rows.retain(|&i| {
        let (count, sum, _) = stats[t.group[i] as usize];
        count > 1
            && sum / count as f64 > 0.85
            && t.ih[i] * t.g[i] > t.min_ih
            && t.intensity[i] > 0.001
    });
    stats.fill((0, 0., 0.));
    for &i in &rows {
        let s = &mut stats[t.group[i] as usize];
        s.0 += 1;
        s.1 += (t.intensity[i] / t.g[i] - t.ih[i]).powi(2);
        s.2 += t.variance[i] / t.g[i].powi(2);
    }
    let limit = rows
        .iter()
        .filter(|&&i| stats[t.group[i] as usize].0 > 1)
        .map(|&i| t.ih[i] / 40.)
        .fold(50., f64::max);
    rows.retain(|&i| {
        let (n, ss, v) = stats[t.group[i] as usize];
        n > 1 && ss / (n - 1) as f64 / (v / n as f64) < limit
    });
    finish_filter(t, rows)
}

/// Counts rows per group id: in an array when the ids are small
/// non-negative integers (quicken's group ids), else in a map (ids from a
/// DIALS capture may be anything).
struct GroupCounter<'a> {
    groups: &'a [i64],
    /// `Some(n)`: every id is in `0..n`.
    dense: Option<usize>,
}

/// Per-group row counts from [`GroupCounter::count`].
enum GroupCounts {
    Dense(Vec<usize>),
    Sparse(HashMap<i64, usize>),
}

impl GroupCounts {
    fn get(&self, group: i64) -> usize {
        match self {
            GroupCounts::Dense(v) => v[group as usize],
            GroupCounts::Sparse(m) => m[&group],
        }
    }

    /// Each counted group's position among the counted groups, in ascending id order.
    fn positions(&self) -> GroupCounts {
        match self {
            GroupCounts::Dense(v) => {
                let mut next = 0;
                GroupCounts::Dense(
                    v.iter()
                        .map(|&c| {
                            let p = next;
                            next += usize::from(c > 0);
                            p
                        })
                        .collect(),
                )
            }
            GroupCounts::Sparse(m) => {
                let mut kept: Vec<i64> = m.keys().copied().collect();
                kept.sort_unstable();
                GroupCounts::Sparse(kept.into_iter().enumerate().map(|(p, g)| (g, p)).collect())
            }
        }
    }
}

impl<'a> GroupCounter<'a> {
    fn new(groups: &'a [i64]) -> Self {
        let (min, max) = groups
            .par_iter()
            .fold(
                || (i64::MAX, i64::MIN),
                |(lo, hi), &g| (lo.min(g), hi.max(g)),
            )
            .reduce(|| (i64::MAX, i64::MIN), |a, b| (a.0.min(b.0), a.1.max(b.1)));
        let dense = if groups.is_empty() {
            Some(0)
        } else if min >= 0 && (max as u64) < 4 * groups.len() as u64 + 1024 {
            Some(max as usize + 1)
        } else {
            None
        };
        Self { groups, dense }
    }

    /// The row count of each group over `rows` (indices into the group ids).
    fn count(&self, rows: &[usize]) -> GroupCounts {
        let groups = self.groups;
        match self.dense {
            Some(n) => GroupCounts::Dense(
                rows.par_chunks(1 << 16)
                    .fold(
                        || vec![0usize; n],
                        |mut counts, chunk| {
                            for &i in chunk {
                                counts[groups[i] as usize] += 1;
                            }
                            counts
                        },
                    )
                    .reduce(
                        || vec![0usize; n],
                        |mut a, b| {
                            for (x, y) in a.iter_mut().zip(b) {
                                *x += y;
                            }
                            a
                        },
                    ),
            ),
            None => {
                let mut counts = HashMap::new();
                for &i in rows {
                    *counts.entry(groups[i]).or_insert(0) += 1;
                }
                GroupCounts::Sparse(counts)
            }
        }
    }
}

// ────────────────────────────────────────────────────────────────────────────
// ErrorModelBinner
// ────────────────────────────────────────────────────────────────────────────

/// The binned summation structure for the error model.
#[derive(Debug, Clone)]
pub struct Binner {
    /// Per-kept-bin member row indices (filtered-table indices).
    pub members: Vec<Vec<u32>>,
    /// Final bin boundaries (kept upper bounds + the final lower bound).
    pub bin_boundaries: Vec<f64>,
    /// Per-kept-bin reflection counts (post-nudge, trimmed).
    pub refl_per_bin: Vec<usize>,
    /// Per-kept-bin mean intensities (weights).
    pub mean_intensities: Vec<f64>,
    /// Initial bin variances (at sigmaprime [1.0, 0.0]).
    pub initial_variances: Vec<f64>,
}

impl Binner {
    /// Scaled Ih used for binning (`Ih_values * inverse_scale_factor * partiality`).
    fn scaled_ih(filtered: &FilteredTable) -> Vec<f64> {
        (0..filtered.size())
            .map(|i| {
                let mut ih = filtered.ih[i] * filtered.g[i];
                if let Some(p) = &filtered.partiality {
                    ih *= p[i];
                }
                ih
            })
            .collect()
    }

    /// The binner's `__init__` (including bin variance calculation at
    /// sigmaprime [1.0, 0.0]).
    pub fn build(
        filtered: &FilteredTable,
        min_reflections_required: usize,
        n_bins: usize,
    ) -> Binner {
        let n = filtered.size();
        let ih = Self::scaled_ih(filtered);

        // `size_order`: row indices sorted by scaled Ih descending.
        let mut size_order: Vec<usize> = (0..n).collect();
        size_order.par_sort_by(|&a, &b| ih[b].total_cmp(&ih[a]));

        let i_max = ih.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let min_ih = ih.iter().cloned().fold(f64::INFINITY, f64::min);
        let i_min = min_ih.max(1.0);
        let spacing = (i_max.ln() - i_min.ln()) / n_bins as f64;
        let mut boundaries = vec![i_max];
        for i in 1..=n_bins {
            boundaries.push((i_max.ln() - i as f64 * spacing).exp());
        }
        boundaries[n_bins] = min_ih - 0.01;

        let mut min_refs = min_reflections_required;
        if n > 100 * min_refs {
            min_refs = (n as f64 / 100.0) as usize;
        }
        let min_per_bin = min_refs.min((n as f64 / (3.0 * n_bins as f64)) as usize);

        // Assign rows to bins, with the nudge for sparse bins.
        let mut refl_per_bin: Vec<usize> = Vec::new();
        let mut members: Vec<Vec<u32>> = Vec::new();
        let mut n_cumul = 0usize;
        for i in 0..n_bins {
            let maximum = boundaries[i];
            let mut minimum = boundaries[i + 1];
            let mut sel: Vec<bool> = (0..n)
                .into_par_iter()
                .map(|j| ih[j] <= maximum && ih[j] > minimum)
                .collect();
            let mut n_in_bin = sel.par_iter().filter(|&&s| s).count();
            if n_in_bin < min_per_bin {
                let m = n_cumul + min_per_bin;
                if m < n {
                    let idx = size_order[m];
                    let intensity = ih[idx];
                    boundaries[i + 1] = intensity;
                    minimum = boundaries[i + 1];
                    sel = (0..n)
                        .into_par_iter()
                        .map(|j| ih[j] <= maximum && ih[j] > minimum)
                        .collect();
                    n_in_bin = sel.par_iter().filter(|&&s| s).count();
                }
            }
            refl_per_bin.push(n_in_bin);
            let bin_members = (0..n)
                .into_par_iter()
                .filter(|&j| sel[j])
                .map(|j| j as u32)
                .collect();
            members.push(bin_members);
            n_cumul += n_in_bin;
        }

        // Deletion: drop bins with fewer members than min_per_bin - 5.
        let kept: Vec<usize> = (0..n_bins)
            .filter(|&i| members[i].len() >= min_per_bin.saturating_sub(5))
            .collect();

        let (kept_members, kept_bounds, kept_counts, kept_means);
        if kept.len() == n_bins {
            // No deletion: means over the post-nudge original bins.
            kept_means = (0..n_bins)
                .into_par_iter()
                .map(|i| {
                    let maximum = boundaries[i];
                    let minimum = boundaries[i + 1];
                    let (mut sum, mut count) = (0.0, 0usize);
                    for &value in ih.iter().take(n) {
                        if value <= maximum && value > minimum {
                            sum += value;
                            count += 1;
                        }
                    }
                    sum / count as f64
                })
                .collect();
            kept_members = members;
            kept_bounds = boundaries;
            kept_counts = refl_per_bin;
        } else {
            kept_members = kept.iter().map(|&i| members[i].clone()).collect();
            let mut new_bounds: Vec<f64> = kept.iter().map(|&i| boundaries[i]).collect();
            new_bounds.push(boundaries[n_bins]);
            kept_bounds = new_bounds.clone();
            kept_counts = kept.iter().map(|&i| refl_per_bin[i]).collect();
            // Means over the new bounds.
            kept_means = (0..kept_bounds.len() - 1)
                .into_par_iter()
                .map(|j| {
                    let maximum = kept_bounds[j];
                    let minimum = kept_bounds[j + 1];
                    let (mut sum, mut count) = (0.0, 0usize);
                    for &value in ih.iter().take(n) {
                        if value <= maximum && value > minimum {
                            sum += value;
                            count += 1;
                        }
                    }
                    sum / count as f64
                })
                .collect();
        }

        // Initial bin variances at sigmaprime [1.0, 0.0].
        let initial_sigmaprime = filtered.sigmaprime(1.0, 0.0);
        let initial_delta = filtered.delta_hl(&initial_sigmaprime);
        let initial_variances =
            Self::calc_bin_variances(&initial_delta, &kept_members, &kept_counts);

        Binner {
            members: kept_members,
            bin_boundaries: kept_bounds,
            refl_per_bin: kept_counts,
            mean_intensities: kept_means,
            initial_variances,
        }
    }

    /// `calculate_bin_variances` for the given delta_hl.
    fn calc_bin_variances(
        delta_hl: &[f64],
        members: &[Vec<u32>],
        refl_per_bin: &[usize],
    ) -> Vec<f64> {
        members
            .par_iter()
            .enumerate()
            .map(|(j, bin_members)| {
                let sum_deltasq: f64 = bin_members
                    .iter()
                    .map(|&row| delta_hl[row as usize].powi(2))
                    .sum();
                let sum_delta: f64 = bin_members.iter().map(|&row| delta_hl[row as usize]).sum();
                let n_in_bin = refl_per_bin[j] as f64;
                sum_deltasq / n_in_bin - sum_delta.powi(2) / (n_in_bin * n_in_bin)
            })
            .collect()
    }

    /// `binner.update(parameters)` — recompute sigmaprime, delta and
    /// bin_variances for the given model parameters.
    pub fn update(
        members: &[Vec<u32>],
        refl_per_bin: &[usize],
        filtered: &FilteredTable,
        a: f64,
        b: f64,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let sigmaprime = filtered.sigmaprime(a, b);
        let delta = filtered.delta_hl(&sigmaprime);
        let bin_variances = Self::calc_bin_variances(&delta, members, refl_per_bin);
        (sigmaprime, delta, bin_variances)
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Model state
// ────────────────────────────────────────────────────────────────────────────

/// The model's fitted state after (or before) the refinement loop.
#[derive(Debug, Clone)]
pub struct ModelState {
    pub filtered: FilteredTable,
    pub binner: Binner,
    pub a: f64,
    /// Raw b (the optimizer may drive it negative mid-run; the setter
    /// abs-strips on every `update`).
    pub b: f64,
    pub sortedx: Vec<f64>,
    pub sortedy: Vec<f64>,
    pub bin_variances: Vec<f64>,
}

impl ModelState {
    fn parameters(&self) -> (f64, f64) {
        (self.a, self.b.abs())
    }

    /// `binner.update(parameters)` and `calculate_sorted_deviations(parameters)`
    /// at the current parameters: sigmaprime, delta, the bin variances, and the
    /// central-bulk cutoff for the norm-deviation fit. Both use the same
    /// sigmaprime and delta, so they are computed once.
    fn refresh(&mut self) {
        let (a, b) = self.parameters();
        let sigmaprime = self.filtered.sigmaprime(a, b);
        let delta = self.filtered.delta_hl(&sigmaprime);
        self.bin_variances =
            Binner::calc_bin_variances(&delta, &self.binner.members, &self.binner.refl_per_bin);
        self.calculate_sorted_deviations(delta);
    }

    /// `calculate_sorted_deviations(parameters)` from the current delta.
    fn calculate_sorted_deviations(&mut self, delta: Vec<f64>) {
        let n = delta.len();
        let mut sortedy = delta;
        // Under total_cmp, equal elements are identical, so the unstable sort
        // gives the stable sort's result.
        sortedy.par_sort_unstable_by(|x, y| x.total_cmp(y));
        let v1 = norm_cdf(-1.5);
        let v2 = norm_cdf(1.5);
        let idx_min = (v1 * n as f64 - 0.5).ceil() as usize;
        let idx_max = (v2 * n as f64 - 0.5).ceil() as usize;
        let central_n = idx_max.saturating_sub(idx_min);
        // sortedx depends only on n, which is fixed for the model.
        if self.sortedx.len() != central_n || central_n == 0 {
            // numpy.linspace(start, stop, endpoint=False, num=central_n): v_i =
            // start + i * (stop - start) / central_n.
            let start = (idx_min as f64 + 0.5) / n as f64;
            let stop = (idx_max as f64 + 0.5) / n as f64;
            let step = if central_n > 0 {
                (stop - start) / central_n as f64
            } else {
                0.0
            };
            self.sortedx = (0..central_n)
                .into_par_iter()
                .map(|i| norm_ppf(start + i as f64 * step))
                .collect();
        }
        sortedy.truncate(idx_max.min(n));
        sortedy.drain(..idx_min.min(sortedy.len()));
        self.sortedy = sortedy;
    }

    /// `model.update(parameters)` — setter + binner update + sorted deviations.
    fn update(&mut self) {
        let (a, b) = self.parameters();
        // The setter stores the raw b; a fresh setter always sees abs(b) via
        // the getter, so this is exactly DIALS' behavior.
        self.a = a;
        self.b = b;
        self.refresh();
    }
}

// ────────────────────────────────────────────────────────────────────────────
// The refineries
// ────────────────────────────────────────────────────────────────────────────

fn lbfgs_settings() -> LbfgsSettings {
    LbfgsSettings {
        max_iterations: Some(100),
        ..LbfgsSettings::default()
    }
}

/// The A component refinery: LBFGS over [0.0, a_old] with DIALS'
/// rmsd-convergence rule; returns the resolved a (a_old * x[1]).
fn refine_a(sortedy: &[f64], sortedx: &[f64], a_old: f64) -> Result<f64, String> {
    let n = sortedy.len();
    let fg = |x: &[f64]| -> Result<(f64, Vec<f64>), LbfgsError> {
        let mut f = 0.0;
        let mut g0 = 0.0;
        let mut g1 = 0.0;
        for i in 0..n {
            let r = sortedy[i] - (x[1] * sortedx[i]) - x[0];
            f += r * r;
            g0 -= 2.0 * r;
            g1 -= 2.0 * r * sortedx[i];
        }
        Ok((f, vec![g0, g1]))
    };
    let mut history: Vec<f64> = Vec::new();
    let on_step = |_x: &[f64], f: f64, _g: &[f64]| -> bool {
        let rmsd = (f / n as f64).sqrt();
        history.push(rmsd);
        if history.len() >= 2 {
            let curr = history[history.len() - 1];
            let prev = history[history.len() - 2];
            if prev <= 0.0 {
                return true;
            }
            if (prev - curr).abs() / prev < 0.0001 {
                return true;
            }
        }
        false
    };
    let x0 = [0.0, a_old];
    let outcome =
        lbfgs::minimise(&x0, fg, &lbfgs_settings(), on_step).map_err(|e| e.to_string())?;
    Ok(a_old * outcome.x[1])
}

/// The B component refinery: LBFGS over [b_old] with DIALS' rmsd rule;
/// returns the resolved (raw) b value.
fn refine_b(
    filtered: &FilteredTable,
    members: &[Vec<u32>],
    weights: &[f64],
    counts: &[usize],
    a: f64,
    b_old: f64,
) -> Result<f64, String> {
    let nb = members.len();
    let weights_sum: f64 = weights.iter().sum();
    let n = filtered.size();
    // Per-row scratch, reused across evaluations.
    let mut delta = vec![0.0f64; n];
    let mut deriv = vec![0.0f64; n];
    let fg = |x: &[f64]| -> Result<(f64, Vec<f64>), LbfgsError> {
        let b_raw = x[0];
        let b = b_raw.abs();
        // sigmaprime, delta_hl, dσ/dc and the derivative of each row, as
        // `FilteredTable::sigmaprime` and `delta_hl` compute them.
        delta
            .par_iter_mut()
            .zip(deriv.par_iter_mut())
            .enumerate()
            .for_each(|(r, (delta, deriv))| {
                let i = filtered.intensity[r];
                let g = filtered.g[r];
                let sigmaprime = a * (filtered.variance[r] + (b * i).powi(2)).sqrt() / g;
                let prefactor = ((filtered.n_h[r] - 1.0) / filtered.n_h[r]).sqrt();
                *delta = prefactor * ((i / g) - filtered.ih[r]) / sigmaprime;
                let dsig_dc = b_raw * i * i * (a * a) / (sigmaprime * g * g);
                *deriv = (-*delta / sigmaprime) * dsig_dc;
            });
        // Per kept bin, in member order: the bin variance sums and the gradient sums.
        let (delta, deriv) = (&delta, &deriv);
        let bins: Vec<(f64, [f64; 3])> = members
            .par_iter()
            .enumerate()
            .map(|(j, m)| {
                let (mut sum_deltasq, mut sum_delta) = (0.0, 0.0);
                let (mut term1, mut term2a, mut term2b) = (0.0, 0.0, 0.0);
                for &row in m {
                    let r = row as usize;
                    let d = delta[r];
                    sum_deltasq += d * d;
                    sum_delta += d;
                    term1 += 2.0 * delta[r] * deriv[r];
                    term2a += delta[r];
                    term2b += deriv[r];
                }
                let cnt = counts[j] as f64;
                (
                    sum_deltasq / cnt - sum_delta * sum_delta / (cnt * cnt),
                    [term1, term2a, term2b],
                )
            })
            .collect();
        // Residuals over kept bins.
        let mut f = 0.0;
        for (j, &(v, _)) in bins.iter().enumerate() {
            f += ((0.5 - v) * (0.5 - v) + 1.0 / v - 1.25) * weights[j] / weights_sum;
        }
        // Gradient.
        let grad_per_bin: Vec<f64> = bins
            .iter()
            .enumerate()
            .map(|(j, &(v, [term1, term2a, term2b]))| {
                let dphi = -2.0 * (0.5 - v + 1.0 / (2.0 * v * v));
                let cnt = counts[j] as f64;
                dphi * (term1 / cnt - 2.0 * term2a * term2b / (cnt * cnt))
            })
            .collect();
        let grad: f64 = grad_per_bin
            .iter()
            .zip(weights.iter())
            .map(|(gr, w)| gr * w)
            .sum::<f64>()
            / weights_sum;
        Ok((f, vec![grad]))
    };
    let x0 = [b_old];
    let mut history: Vec<f64> = Vec::new();
    let on_step = |_x: &[f64], f: f64, _g: &[f64]| -> bool {
        let rmsd = (f / nb as f64).sqrt();
        history.push(rmsd);
        if history.len() >= 2 {
            let curr = history[history.len() - 1];
            let prev = history[history.len() - 2];
            if prev <= 0.0 {
                return true;
            }
            if (prev - curr).abs() / prev < 0.0001 {
                return true;
            }
        }
        false
    };
    let outcome =
        lbfgs::minimise(&x0, fg, &lbfgs_settings(), on_step).map_err(|e| e.to_string())?;
    Ok(outcome.x[0])
}

// ────────────────────────────────────────────────────────────────────────────
// Assembly
// ────────────────────────────────────────────────────────────────────────────

/// The result of the whole refinement (fit) for the 5b capture.
#[derive(Debug, Clone)]
pub struct FitOutcome {
    pub status: &'static str,
    pub error: Option<String>,
    pub final_a: f64,
    pub final_b: f64,
    /// Refinement cycles run (each an `a` then a `b` refinement; at most 50).
    pub cycles: usize,
    /// Whether the cycles converged in `a`; if not, `a` is reset to 1.0 and
    /// only `b` is refined (DIALS' fallback).
    pub converged: bool,
    pub n_filtered: Option<usize>,
    pub bin_boundaries: Vec<f64>,
    pub refl_per_bin: Vec<f64>,
    pub mean_intensities: Vec<f64>,
    pub bin_variances: Vec<f64>,
    pub initial_variances: Vec<f64>,
    pub sortedx: Vec<f64>,
    pub sortedy: Vec<f64>,
    /// Input row indices (ascending); empty for a failed pass.
    pub filtered_rows: Vec<usize>,
    /// Internal group id per filtered row.
    pub filtered_internal_group: Vec<usize>,
}

fn fail_outcome(msg: &str, a: f64, b: f64) -> FitOutcome {
    FitOutcome {
        status: "failed",
        error: Some(msg.to_string()),
        final_a: a,
        final_b: b.abs(),
        cycles: 0,
        converged: false,
        n_filtered: None,
        bin_boundaries: Vec::new(),
        refl_per_bin: Vec::new(),
        mean_intensities: Vec::new(),
        bin_variances: Vec::new(),
        initial_variances: Vec::new(),
        sortedx: Vec::new(),
        sortedy: Vec::new(),
        filtered_rows: Vec::new(),
        filtered_internal_group: Vec::new(),
    }
}

/// Filter + binner init + sorted deviations + the refinement loop.
pub fn fit_error_model(input: &InputData) -> FitOutcome {
    let filter = if input.use_stills_filtering {
        filter_stills
    } else {
        filter_rotation
    };
    let filtered = match filter(input) {
        Ok(t) => t,
        Err(msg) => return fail_outcome(&msg, input.initial_a, input.initial_b),
    };

    let binner = Binner::build(&filtered, 250usize, input.n_bins);
    let mut model = ModelState {
        filtered,
        binner,
        a: input.initial_a,
        b: input.initial_b,
        sortedx: Vec::new(),
        sortedy: Vec::new(),
        bin_variances: Vec::new(),
    };

    // configure_for_refinement: sorted deviations + binner update.
    model.refresh();

    // The refinement loop (50 cycles; a-value convergence at 1%).
    let mut avals: Vec<f64> = Vec::new();
    let mut converged = false;
    let mut failed_msg: Option<String> = None;

    let mut cycles = 0;
    for _cycle in 0..50 {
        cycles += 1;
        // A refine
        let a_new = match refine_a(&model.sortedy, &model.sortedx, model.a) {
            Ok(v) => v,
            Err(e) => {
                failed_msg = Some(e);
                break;
            }
        };
        model.a = a_new;
        avals.push(model.a);
        model.update();

        // B refine
        let b_new = match refine_b(
            &model.filtered,
            &model.binner.members,
            &model.binner.mean_intensities,
            &model.binner.refl_per_bin,
            model.a,
            model.b,
        ) {
            Ok(v) => v,
            Err(e) => {
                failed_msg = Some(e);
                break;
            }
        };
        model.b = b_new;
        model.update();

        // test_value_convergence
        if avals.len() >= 2 {
            let r1 = avals[avals.len() - 1];
            let r2 = avals[avals.len() - 2];
            let converged_this_cycle = if r2 > 0.0 {
                (r2 - r1).abs() / r2 < 0.01
            } else {
                true
            };
            if converged_this_cycle {
                converged = true;
                break;
            }
        }
    }

    if let Some(msg) = failed_msg {
        return fail_outcome(&msg, model.a, model.b);
    }

    let converged = converged && avals.last().copied().unwrap_or(0.0) > 0.4;
    if converged {
        // Extra a-refine, then update.
        match refine_a(&model.sortedy, &model.sortedx, model.a) {
            Ok(v) => {
                model.a = v;
                avals.push(model.a);
                model.update();
            }
            Err(e) => return fail_outcome(&e, model.a, model.b),
        }
    } else {
        // Fallback: fixed a=1.0, b=0.02 then b refine + update.
        model.a = 1.0;
        model.b = 0.02;
        match refine_b(
            &model.filtered,
            &model.binner.members,
            &model.binner.mean_intensities,
            &model.binner.refl_per_bin,
            model.a,
            model.b,
        ) {
            Ok(v) => {
                model.b = v;
                model.update();
            }
            Err(e) => return fail_outcome(&e, model.a, model.b),
        }
    }

    FitOutcome {
        status: "ok",
        error: None,
        final_a: model.a,
        final_b: model.b.abs(),
        cycles,
        converged,
        n_filtered: Some(model.filtered.size()),
        bin_boundaries: model.binner.bin_boundaries.clone(),
        refl_per_bin: model
            .binner
            .refl_per_bin
            .iter()
            .map(|&v| v as f64)
            .collect(),
        mean_intensities: model.binner.mean_intensities.clone(),
        bin_variances: model.bin_variances.clone(),
        initial_variances: model.binner.initial_variances.clone(),
        sortedx: model.sortedx.clone(),
        sortedy: model.sortedy.clone(),
        filtered_rows: model.filtered.row_idx.clone(),
        filtered_internal_group: model.filtered.internal_group.clone(),
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Output side
// ────────────────────────────────────────────────────────────────────────────

/// `update_variances` for the output-side table (the final model, all rows):
/// `a^2 * (v + (b*I)^2)`, plus the fractional-error adjustment when the
/// crystal has a nonzero variance-covariance matrix.
pub fn output_adjusted_variance(
    a: f64,
    b: f64,
    variance_before: &[f64],
    intensity: &[f64],
    isfv: &[f64],
    g: &[f64],
    var_cov_non_zeroes: usize,
) -> Vec<f64> {
    let mut variance: Vec<f64> = (0..variance_before.len())
        .map(|i| a * a * (variance_before[i] + (b * intensity[i]).powi(2)))
        .collect();
    if var_cov_non_zeroes > 0 {
        for i in 0..variance.len() {
            let fractional_error = isfv[i].sqrt() / g[i];
            variance[i] *= 1.0 + fractional_error;
        }
    }
    variance
}

// ────────────────────────────────────────────────────────────────────────────
// Tests
// ────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_input() -> InputData {
        InputData {
            n_rows: 4,
            n_groups: 1,
            min_partiality: 0.4,
            use_stills_filtering: true,
            n_bins: 10,
            min_isigma: 2.0,
            min_multiplicity: 4,
            min_ih: 25.0,
            initial_a: 1.0,
            initial_b: 0.02,
            key_pair: vec![0, 0, 0, 0],
            key_source: vec![10, 11, 12, 13],
            group: vec![0, 0, 0, 0],
            intensity: vec![100.0, 100.0, 100.0, 100.0],
            variance: vec![1.0, 1.0, 1.0, 1.0],
            g: vec![1.0, 1.0, 1.0, 1.0],
            ih: vec![100.0, 100.0, 100.0, 100.0],
            partiality: Some(vec![1.0, 1.0, 1.0, 1.0]),
        }
    }

    #[test]
    fn norm_cdf_is_symmetric() {
        assert!((norm_cdf(0.0) - 0.5).abs() < 1e-15);
        assert!((norm_cdf(1.96) - 0.975).abs() < 1e-4);
        assert!((norm_cdf(-1.96) - (1.0 - 0.975)).abs() < 1e-4);
    }

    #[test]
    fn output_adjusted_variance_matches_formula() {
        let variance_before = vec![4.0, 9.0];
        let intensity = vec![3.0, 5.0];
        let out = output_adjusted_variance(2.0, 0.5, &variance_before, &intensity, &[], &[], 0);
        assert!((out[0] - 4.0 * (4.0 + 1.5_f64.powi(2))).abs() < 1e-12);
        assert!((out[1] - 4.0 * (9.0 + 2.5_f64.powi(2))).abs() < 1e-12);
    }

    #[test]
    fn output_adjusted_variance_applies_fractional_error() {
        let variance_before = vec![4.0];
        let intensity = vec![3.0];
        // sqrt(isfv)/g = 0.5 -> variance *= 1.5
        let out =
            output_adjusted_variance(2.0, 0.5, &variance_before, &intensity, &[0.25], &[1.0], 1);
        assert!((out[0] - 4.0 * (4.0 + 2.25) * 1.5).abs() < 1e-12);
    }

    #[test]
    fn filter_stills_reports_minimum_reflection_error() {
        let input = minimal_input();
        let err = filter_stills(&input).unwrap_err();
        assert_eq!(
            err,
            "Insufficient reflections (4 < 250) to perform error modelling."
        );
    }

    #[test]
    fn filter_stills_rejects_when_partiality_below_cutoff() {
        let mut input = minimal_input();
        input.min_partiality = 0.9;
        let err = filter_stills(&input).unwrap_err();
        // 4 rows * (0.9 < 1.0) pass; 250 minimum still fails.
        assert!(err.starts_with("Insufficient reflections"));
        input.min_partiality = 1.1;
        let err = filter_stills(&input).unwrap_err();
        assert!(err.starts_with("Insufficient reflections (0 < 250)"));
    }

    #[test]
    fn fit_error_model_fails_on_tiny_input() {
        let input = minimal_input();
        let outcome = fit_error_model(&input);
        assert_eq!(outcome.status, "failed");
        assert_eq!(
            outcome.error.as_deref(),
            Some("Insufficient reflections (4 < 250) to perform error modelling.")
        );
        assert!(outcome.n_filtered.is_none());
        assert!(outcome.sortedx.is_empty());
        assert!(outcome.filtered_rows.is_empty());
        assert_eq!(outcome.final_a, input.initial_a);
        assert_eq!(outcome.final_b, input.initial_b.abs());
    }
}
