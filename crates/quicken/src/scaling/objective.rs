//! The joint KB scaling objective and its analytic gradient (packet 4a).
//!
//! The fit table is the DIALS `IhTable` layout: the fit rows of every dataset
//! are stably sorted by their asymmetric-unit (ASU) index, the joint ASU set is
//! split lexicographically into equal-count blocks, and each block's rows carry
//! the column of their value's home block. `Ih` is the weighted group intensity
//! `sum(g·I·w) / sum(g²·w)` per (block, column). The objective is
//! `sum w·(I − g·Ih)²` over all fit rows and the gradient follows the DIALS
//! `ScalingTarget.calculate_gradients` identity
//!
//! ```text
//! grad[p] = Σ_r (−2w(I − Ih·g))·Ih·∂g_r/∂p
//!        + Σ_c (Σ_{r∈c} (−2w(I − Ih·g))·g_r)
//!              · (Σ_{r∈c} (I − 2·Ih·g)·w·∂g_r/∂p / sumgsq_c)
//! ```
//!
//! where `c` runs over columns. The KB model is `g = k·exp(B/(2d²))` with
//! `∂g/∂k = exp(B/(2d²))` and `∂g/∂B = (exp(B/(2d²))/(2d²))·k`.
//!
//! Parameter order is `[k₀, B₀, k₁, B₁, …]` in dataset order; `nproc` (8 in the
//! parity fixtures) is the DIALS `scaling_options.nproc` block count.

use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;

use super::groups::{self, Groups, NO_GROUP};
use super::{Observation, Prepared, SourceRow};

/// Rows per parallel work item in [`KbObjective::evaluate`]. The chunking
/// never changes a result: every sum keeps the serial order.
const ROW_CHUNK: usize = 1 << 14;

/// The joint KB objective over the prepared observations.
#[derive(Debug)]
pub struct KbObjective {
    /// Total fit rows.
    pub n_rows: usize,
    /// Block count, `min(nproc, n_unique)`.
    pub n_blocks: usize,
    /// Dataset count.
    pub n_datasets: usize,
    /// The source row of each fit row, in block order.
    pub source: Vec<SourceRow>,
    /// The ASU index of each fit row.
    pub asu: Vec<[i32; 3]>,
    /// The corrected intensity of each fit row.
    pub intensity: Vec<f64>,
    /// The corrected variance of each fit row.
    pub variance: Vec<f64>,
    /// The weight `1/(variance + (0.02·I)²)` of each fit row.
    pub weight: Vec<f64>,
    /// The model scale `g` of each row, set by [`KbObjective::evaluate`].
    pub g: Vec<f64>,
    /// The `Ih` of each row's group, set by [`KbObjective::evaluate`].
    pub ih: Vec<f64>,
    /// The residual `I − g·Ih` of each row, set by [`KbObjective::evaluate`].
    pub residual: Vec<f64>,
    /// The ASU index of each group, in DIALS (block, column) order.
    pub group_asu: Vec<[i32; 3]>,
    /// `Σ g·I·w` per group, set by [`KbObjective::evaluate`].
    pub group_sum_gi: Vec<f64>,
    /// `Σ g²·w` per group, set by [`KbObjective::evaluate`].
    pub group_sum_gsq: Vec<f64>,
    /// `d²` of each row.
    d2: Vec<f64>,
    /// The dataset of each row.
    dataset: Vec<u32>,
    /// The group (joint ASU position) of each row.
    group: Vec<u32>,
    /// CSR: group `c`'s members are `group_rows[group_offsets[c]..+1]` in row
    /// (ascending) order.
    group_offsets: Vec<u32>,
    group_rows: Vec<u32>,
    /// The rows of dataset `j` in block `b` are
    /// `chunk_starts[b·n_datasets + j]..chunk_starts[b·n_datasets + j + 1]`.
    chunk_starts: Vec<u32>,
    /// Per-group state, set by [`KbObjective::evaluate`].
    group_ih: Vec<f64>,
    /// Scratch for [`KbObjective::evaluate`]: `∂g/∂k` and the objective term
    /// of each row.
    dgdk: Vec<f64>,
    terms: Vec<f64>,
}

impl KbObjective {
    /// Build the fit-table layout from the prepared observations, grouping
    /// them first. See [`KbObjective::from_groups`].
    pub fn build(prepared: &Prepared, anomalous: bool, nproc: usize) -> Result<Self, String> {
        Self::from_groups(prepared, &groups::build(prepared, anomalous)?, nproc)
    }

    /// Build the fit-table layout from the prepared observations and their
    /// groups (which fix the anomalous setting).
    ///
    /// The rows are the fit observations of every dataset (see
    /// [`Observation::fit`]) in the DIALS `IhTable` order: block-major, then
    /// dataset order, then stable ASU order within each dataset's block chunk.
    /// The fit groups are the groups with a fit member, renumbered in ASU
    /// order; the blocks split them into `min(nproc, n)` equal-count ranges.
    pub fn from_groups(prepared: &Prepared, groups: &Groups, nproc: usize) -> Result<Self, String> {
        if nproc == 0 {
            return Err("objective requires at least one block".into());
        }
        let mut starts = Vec::with_capacity(prepared.datasets.len());
        let mut start = 0usize;
        for dataset in &prepared.datasets {
            starts.push(start);
            start += dataset.observations.len();
        }
        let observation =
            |j: usize, flat: u32| &prepared.datasets[j].observations[flat as usize - starts[j]];
        let n_datasets = prepared.datasets.len();
        // Each dataset's fit rows in stable ASU order: the fit subset of its
        // group-sorted suitable rows (fit rows are suitable).
        let per_dataset: Vec<Vec<u32>> = (0..n_datasets)
            .into_par_iter()
            .map(|j| {
                groups
                    .dataset_sorted(j)
                    .iter()
                    .copied()
                    .filter(|&flat| observation(j, flat).fit())
                    .collect()
            })
            .collect();
        // The fit groups, renumbered in id (ASU) order.
        let used: Vec<AtomicBool> = (0..groups.group_asu.len())
            .map(|_| AtomicBool::new(false))
            .collect();
        per_dataset.par_iter().for_each(|rows| {
            for &flat in rows {
                used[groups.obs_group[flat as usize] as usize].store(true, Ordering::Relaxed);
            }
        });
        let mut fit_group = vec![NO_GROUP; used.len()];
        let mut group_asu = Vec::new();
        for (g, u) in used.iter().enumerate() {
            if u.load(Ordering::Relaxed) {
                fit_group[g] = group_asu.len() as u32;
                group_asu.push(groups.group_asu[g]);
            }
        }
        let n_unique = group_asu.len();
        if n_unique == 0 {
            return Err("objective has no fit rows".into());
        }
        let fit_group_of = |flat: u32| fit_group[groups.obs_group[flat as usize] as usize];
        let n_blocks = nproc.min(n_unique);
        // DIALS: int(i * n_unique / n_blocks) for i in 0..n_blocks, plus the end.
        // Block b holds the fit groups in bounds[b]..bounds[b + 1]; group ids
        // are in ASU order, so comparing ids is DIALS' comparison of ASU
        // indices against the boundary values (and n_unique its sentinel).
        let bounds: Vec<usize> = (0..=n_blocks)
            .map(|i| (i as u64 * n_unique as u64 / n_blocks as u64) as usize)
            .collect();
        // `splits[j][b]..splits[j][b + 1]` is dataset `j`'s part of block `b`
        // (positions in `per_dataset[j]`).
        let splits: Vec<Vec<usize>> = per_dataset
            .par_iter()
            .map(|rows| {
                let mut split = vec![0; n_blocks + 1];
                let mut lo = 0;
                for b in 0..n_blocks {
                    let end = bounds[b + 1] as u32;
                    lo += rows[lo..].partition_point(|&flat| fit_group_of(flat) < end);
                    split[b + 1] = lo;
                }
                split
            })
            .collect();
        // The rows are block-major, then in dataset order.
        let mut chunk_starts = Vec::with_capacity(n_blocks * n_datasets + 1);
        chunk_starts.push(0u32);
        for b in 0..n_blocks {
            for split in &splits {
                let last = *chunk_starts.last().unwrap();
                chunk_starts.push(last + (split[b + 1] - split[b]) as u32);
            }
        }
        // (flat, dataset) of each row, in row order.
        let rows: Vec<(u32, u32)> = (0..n_blocks * n_datasets)
            .into_par_iter()
            .flat_map_iter(|bj| {
                let (b, j) = (bj / n_datasets, bj % n_datasets);
                per_dataset[j][splits[j][b]..splits[j][b + 1]]
                    .iter()
                    .map(move |&flat| (flat, j as u32))
            })
            .collect();
        drop(per_dataset);
        let n_rows = rows.len();
        let obs_of = |&(flat, j): &(u32, u32)| -> &Observation { observation(j as usize, flat) };
        let source: Vec<SourceRow> = rows.par_iter().map(|r| obs_of(r).source).collect();
        let group_of: Vec<u32> = rows.par_iter().map(|&(f, _)| fit_group_of(f)).collect();
        let asu_rows: Vec<[i32; 3]> = group_of
            .par_iter()
            .map(|&c| group_asu[c as usize])
            .collect();
        let intensity: Vec<f64> = rows.par_iter().map(|r| obs_of(r).intensity).collect();
        let variance_rows: Vec<f64> = rows.par_iter().map(|r| obs_of(r).variance).collect();
        // DIALS error model: (a²)·(variance + (b·I)²) with a = 1, b = 0.02.
        let weight: Vec<f64> = rows
            .par_iter()
            .map(|r| {
                let obs = obs_of(r);
                let sigmaprimesq =
                    1.0 * (obs.variance + (0.02 * obs.intensity) * (0.02 * obs.intensity));
                1.0 / sigmaprimesq
            })
            .collect();
        let d2: Vec<f64> = rows
            .par_iter()
            .map(|r| {
                let d = obs_of(r).d;
                d * d
            })
            .collect();
        let dataset_of: Vec<u32> = rows.par_iter().map(|&(_, j)| j).collect();
        drop(rows);
        // Group CSR: the rows sorted by (group, row). The keys are distinct, so
        // the parallel sort gives one order.
        let mut keys: Vec<u64> = group_of
            .par_iter()
            .enumerate()
            .map(|(r, &c)| ((c as u64) << 32) | r as u64)
            .collect();
        keys.par_sort_unstable();
        let group_offsets: Vec<u32> = (0..=n_unique)
            .into_par_iter()
            .map(|c| keys.partition_point(|&k| ((k >> 32) as usize) < c) as u32)
            .collect();
        let group_rows: Vec<u32> = keys.par_iter().map(|&k| k as u32).collect();
        drop(keys);
        Ok(Self {
            n_rows,
            n_blocks,
            n_datasets,
            source,
            asu: asu_rows,
            intensity,
            variance: variance_rows,
            weight,
            g: vec![0.0; n_rows],
            ih: vec![0.0; n_rows],
            residual: vec![0.0; n_rows],
            group_asu,
            group_sum_gi: vec![0.0; n_unique],
            group_sum_gsq: vec![0.0; n_unique],
            d2,
            dataset: dataset_of,
            group: group_of,
            group_offsets,
            group_rows,
            chunk_starts,
            group_ih: vec![0.0; n_unique],
            dgdk: vec![0.0; n_rows],
            terms: vec![0.0; n_rows],
        })
    }
    /// The fit rows of group `c`, in ascending row order.
    pub fn group_members(&self, c: usize) -> &[u32] {
        &self.group_rows[self.group_offsets[c] as usize..self.group_offsets[c + 1] as usize]
    }

    /// Set the error model (`a`, `b`) and recompute every weight as
    /// `1 / (a²·(variance + (b·I)²))`. Called after an error-model pass with
    /// the fitted parameters (and before the first pass with the initial
    /// `[1.0, 0.02]`).
    pub fn set_error_model(&mut self, a: f64, b: f64) {
        let a_sq = a * a;
        self.weight
            .par_iter_mut()
            .zip(self.intensity.par_iter().zip(&self.variance))
            .for_each(|(w, (&i, &v))| {
                let sigmaprimesq = a_sq * (v + (b * i) * (b * i));
                *w = 1.0 / sigmaprimesq;
            });
    }

    /// Set inverse-variance weights, `1 / variance`.
    pub fn set_inverse_variance(&mut self) {
        self.weight
            .par_iter_mut()
            .zip(self.variance.par_iter())
            .for_each(|(w, &v)| *w = 1.0 / v);
    }

    /// Dataset `j`'s rows, in row order, as one range per block.
    fn dataset_ranges(&self, j: usize) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
        (0..self.n_blocks).map(move |b| {
            let i = b * self.n_datasets + j;
            self.chunk_starts[i] as usize..self.chunk_starts[i + 1] as usize
        })
    }

    /// Evaluate the objective and its analytic gradient at the parameter
    /// vector `[k₀, B₀, k₁, B₁, …]`.
    ///
    /// The work runs in parallel over rows, groups and datasets, and every sum
    /// keeps the order of the serial definition (DIALS' C++ loops), so the
    /// result does not depend on the thread count: `f` and each row term in row
    /// order, each group sum in member order, and each dataset's gradient its
    /// rows' first terms in row order, then the `∂Ih/∂p` terms group by group.
    pub fn evaluate(&mut self, x: &[f64]) -> (f64, Vec<f64>) {
        assert_eq!(
            x.len(),
            2 * self.n_datasets,
            "expected one k and B per dataset"
        );
        // g and ∂g/∂k per row.
        let mut s = std::mem::take(&mut self.dgdk);
        {
            let (dataset, d2) = (&self.dataset, &self.d2);
            s.par_chunks_mut(ROW_CHUNK)
                .zip(self.g.par_chunks_mut(ROW_CHUNK))
                .enumerate()
                .for_each(|(chunk, (s, g))| {
                    let start = chunk * ROW_CHUNK;
                    for (i, (s, g)) in s.iter_mut().zip(g.iter_mut()).enumerate() {
                        let r = start + i;
                        let j = dataset[r] as usize;
                        let decay = x[2 * j + 1] / (2.0 * d2[r]);
                        let sd = decay.exp();
                        *s = sd;
                        *g = x[2 * j] * sd;
                    }
                });
        }
        // Weighted group intensities.
        let sums: Vec<(f64, f64)> = (0..self.group_asu.len())
            .into_par_iter()
            .map(|c| {
                let (mut sum_gi, mut sum_gsq) = (0.0f64, 0.0f64);
                for &r in self.group_members(c) {
                    let r = r as usize;
                    let gr = self.g[r];
                    sum_gsq += gr * gr * self.weight[r];
                    sum_gi += gr * self.intensity[r] * self.weight[r];
                }
                (sum_gi, sum_gsq)
            })
            .collect();
        for (c, &(sum_gi, sum_gsq)) in sums.iter().enumerate() {
            self.group_sum_gsq[c] = sum_gsq;
            self.group_sum_gi[c] = sum_gi;
            self.group_ih[c] = sum_gi / sum_gsq;
        }
        drop(sums);
        // Per-row Ih, residual and objective term.
        {
            let (group, group_ih, g, intensity, weight) = (
                &self.group,
                &self.group_ih,
                &self.g,
                &self.intensity,
                &self.weight,
            );
            self.ih
                .par_chunks_mut(ROW_CHUNK)
                .zip(self.residual.par_chunks_mut(ROW_CHUNK))
                .zip(self.terms.par_chunks_mut(ROW_CHUNK))
                .enumerate()
                .for_each(|(chunk, ((ih, residual), terms))| {
                    let start = chunk * ROW_CHUNK;
                    for (i, ((ih, residual), term)) in ih
                        .iter_mut()
                        .zip(residual.iter_mut())
                        .zip(terms.iter_mut())
                        .enumerate()
                    {
                        let r = start + i;
                        let ihc = group_ih[group[r] as usize];
                        let resid = intensity[r] - ihc * g[r];
                        *ih = ihc;
                        *residual = resid;
                        *term = (resid * resid) * weight[r];
                    }
                });
        }
        // The objective, summed in row order.
        let mut f = 0.0f64;
        for &t in &self.terms {
            f += t;
        }
        // Σ pref·g per group, in member order (pref = −2·w·residual).
        let group_pref: Vec<f64> = (0..self.group_asu.len())
            .into_par_iter()
            .map(|c| {
                let mut sum = 0.0f64;
                for &r in self.group_members(c) {
                    let r = r as usize;
                    let pref = -2.0 * self.weight[r] * self.residual[r];
                    sum += pref * self.g[r];
                }
                sum
            })
            .collect();
        // The gradient, one dataset at a time. DIALS' C++ adds the first term
        // row by row, then the dIh/∂p term per group: d_ih_by_dpi[c][p] =
        // Σ_{r∈c} (dIh_r · ∂g_r/∂p) / sumgsq_c in member order, and
        // grad[p] += (Σ_{r∈c} pref_r · g_r) · d_ih_by_dpi[c][p] in group order.
        // A dataset's rows in row order are sorted by group, ties in row
        // order, so its rows of one group are one run.
        let grad_pairs: Vec<[f64; 2]> = (0..self.n_datasets)
            .into_par_iter()
            .map(|j| {
                let k = x[2 * j];
                let (mut gk, mut gb) = (0.0f64, 0.0f64);
                for range in self.dataset_ranges(j) {
                    for r in range {
                        let ihc = self.ih[r];
                        let pref = -2.0 * self.weight[r] * self.residual[r];
                        let dgdk = s[r];
                        let dgdb = (s[r] / (2.0 * self.d2[r])) * k;
                        gk += pref * ihc * dgdk;
                        gb += pref * ihc * dgdb;
                    }
                }
                let mut run: Option<(usize, f64, f64)> = None;
                for range in self.dataset_ranges(j) {
                    for r in range {
                        let c = self.group[r] as usize;
                        if let Some((prev, dk, db)) = run
                            && prev != c
                        {
                            gk += group_pref[prev] * dk;
                            gb += group_pref[prev] * db;
                            run = None;
                        }
                        let sumgsq = self.group_sum_gsq[c];
                        let dih = (self.intensity[r] - self.group_ih[c] * 2.0 * self.g[r])
                            * self.weight[r];
                        let (_, dk, db) = run.get_or_insert((c, 0.0, 0.0));
                        *dk += (dih * s[r]) / sumgsq;
                        *db += (dih * ((s[r] / (2.0 * self.d2[r])) * x[2 * j])) / sumgsq;
                    }
                }
                if let Some((prev, dk, db)) = run {
                    gk += group_pref[prev] * dk;
                    gb += group_pref[prev] * db;
                }
                [gk, gb]
            })
            .collect();
        self.dgdk = s;
        let grad = grad_pairs.into_iter().flatten().collect();
        (f, grad)
    }
}
/// One crystal's KB objective against fixed reference intensities: DIALS'
/// `ScalingTargetFixedIH` on a `TargetScaler` Ih table. The residual is
/// `I − g·Ih` with `Ih` the reference's, so the gradient has no `∂Ih/∂p` term:
/// `grad[p] = Σ_r (−2w(I − Ih·g)·Ih)·∂g_r/∂p`. The rows are summed per block
/// (DIALS' `scaling_options.nproc` blocks of the crystal's ASU indices), and the
/// blocks in order.
#[derive(Debug)]
pub struct FixedIhObjective {
    /// The source row of each fit row, in Ih-table order.
    pub source: Vec<SourceRow>,
    pub intensity: Vec<f64>,
    pub variance: Vec<f64>,
    pub weight: Vec<f64>,
    /// The reference `Ih` of each row.
    pub ih: Vec<f64>,
    d2: Vec<f64>,
    /// Row ranges of the blocks: block `b` is `block_starts[b]..block_starts[b + 1]`.
    block_starts: Vec<usize>,
}

impl FixedIhObjective {
    /// The fit table from rows in Ih-table order, with the block boundaries.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        source: Vec<SourceRow>,
        intensity: Vec<f64>,
        variance: Vec<f64>,
        weight: Vec<f64>,
        ih: Vec<f64>,
        d: &[f64],
        block_starts: Vec<usize>,
    ) -> Self {
        let n = source.len();
        assert!(
            [
                intensity.len(),
                variance.len(),
                weight.len(),
                ih.len(),
                d.len()
            ]
            .iter()
            .all(|&m| m == n)
        );
        assert_eq!(block_starts.last(), Some(&n));
        Self {
            source,
            intensity,
            variance,
            weight,
            ih,
            d2: d.iter().map(|d| d * d).collect(),
            block_starts,
        }
    }

    pub fn n_rows(&self) -> usize {
        self.source.len()
    }

    /// The objective and gradient at `[k, B]`.
    pub fn evaluate(&mut self, x: &[f64]) -> (f64, Vec<f64>) {
        assert_eq!(x.len(), 2, "expected one k and one B");
        let (k, b) = (x[0], x[1]);
        let mut f = 0.0f64;
        let mut grad = vec![0.0f64; 2];
        for w in self.block_starts.windows(2) {
            let (mut fb, mut gk, mut gb) = (0.0f64, 0.0f64, 0.0f64);
            for r in w[0]..w[1] {
                let sd = (b / (2.0 * self.d2[r])).exp();
                let g = k * sd;
                let resid = self.intensity[r] - self.ih[r] * g;
                fb += (resid * resid) * self.weight[r];
                let pref = -2.0 * resid * self.weight[r] * self.ih[r];
                gk += pref * sd;
                gb += pref * ((sd / (2.0 * self.d2[r])) * k);
            }
            f += fb;
            grad[0] += gk;
            grad[1] += gb;
        }
        (f, grad)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::super::{Dataset, Observation, Prepared, SourceRow};
    use super::KbObjective;

    fn obs(
        pair: usize,
        row: usize,
        hkl: [i32; 3],
        intensity: f64,
        variance: f64,
        d: f64,
    ) -> Observation {
        Observation {
            source: SourceRow { pair, row },
            hkl,
            flags: 0,
            intensity,
            variance,
            d,
            inverse_scale: 1.0,
            partiality: 1.0,
            outlier: false,
            selected: true,
        }
    }

    fn prepared() -> Prepared {
        Prepared {
            space_group_hall_symbol: "P 1".into(),
            files: 2,
            datasets: vec![
                Dataset {
                    identifier: "a".into(),
                    k: 1.0,
                    b: 0.0,
                    warm: false,
                    space_group_hall_symbol: "P 1".into(),
                    unit_cell: [40.0, 50.0, 60.0, 90.0, 90.0, 90.0],
                    observations: {
                        // The non-selected row makes the fit-row positions
                        // differ from the observation indices.
                        let mut extra = obs(0, 4, [3, 3, 1], 5.0, 1.0, 1.1);
                        extra.selected = false;
                        vec![
                            obs(0, 0, [1, 1, 1], 120.0, 16.0, 2.24),
                            obs(0, 1, [1, 1, 2], 40.0, 4.0, 1.8),
                            obs(0, 2, [1, 2, 2], 90.0, 9.0, 1.73),
                            extra,
                            obs(0, 5, [2, 2, 1], 25.0, 4.0, 1.87),
                        ]
                    },
                    combined_partials: HashMap::new(),
                },
                Dataset {
                    identifier: "b".into(),
                    k: 0.8,
                    b: -0.1,
                    warm: false,
                    space_group_hall_symbol: "P 1".into(),
                    unit_cell: [40.0, 50.0, 60.0, 90.0, 90.0, 90.0],
                    observations: vec![
                        obs(1, 0, [1, 1, 1], 135.0, 25.0, 2.24),
                        obs(1, 1, [1, 1, 2], 60.0, 9.0, 1.8),
                        obs(1, 2, [2, 1, 1], 55.0, 16.0, 2.0),
                        obs(1, 3, [2, 2, 2], 10.0, 1.0, 1.44),
                    ],
                    combined_partials: HashMap::new(),
                },
            ],
            dropped: Vec::new(),
            sum_intensity_means: Vec::new(),
            min_d: None,
        }
    }

    #[test]
    fn analytic_gradient_matches_finite_differences() {
        let mut obj = KbObjective::build(&prepared(), false, 8).unwrap();
        let x = vec![1.0, 0.05, 0.8, -0.1];
        let (f, grad) = obj.evaluate(&x);
        for p in 0..x.len() {
            let h = 1e-5 * x[p].abs().max(1.0);
            let mut xp = x.clone();
            xp[p] += h;
            let mut xm = x.clone();
            xm[p] -= h;
            let fd = (obj.evaluate(&xp).0 - obj.evaluate(&xm).0) / (2.0 * h);
            let err = (grad[p] - fd).abs();
            assert!(
                err < 1e-5 * (1.0 + fd.abs()),
                "parameter {p}: grad {} finite-difference {fd} (f = {f})",
                grad[p]
            );
        }
    }

    #[test]
    fn exact_data_has_zero_objective_and_gradient_at_any_relative_scale() {
        // I_r = g_true(r)·C for the group of r: Ih equals C/c at any global
        // scale c·k, so the objective and gradient vanish at c·k_true, B_true.
        let k_true = [1.3, 0.7];
        let b_true = [0.05, -0.03];
        let c = 1.7;
        let hkl0: [[i32; 3]; 3] = [[1, 0, 0], [0, 2, 0], [0, 0, 3]];
        let rows0: Vec<([i32; 3], f64)> = hkl0.into_iter().zip([2.0, 1.5, 3.0]).collect();
        let c0 = [100.0, 250.0, 75.0];
        let hkl1: [[i32; 3]; 3] = [[2, 0, 0], [0, 1, 0], [0, 3, 0]];
        let rows1: Vec<([i32; 3], f64)> = hkl1.into_iter().zip([2.5, 1.8, 2.2]).collect();
        let c1 = [180.0, 300.0, 40.0];
        let observations = |pair: usize, rows: &[([i32; 3], f64)], cvec: &[f64], k: f64, b: f64| {
            rows.iter()
                .enumerate()
                .map(|(row, &(hkl, d))| {
                    let g = k * (b / (2.0 * d * d)).exp();
                    obs(pair, row, hkl, g * cvec[row], 1.0, d)
                })
                .collect()
        };
        let prepared = Prepared {
            space_group_hall_symbol: "P 1".into(),
            files: 2,
            datasets: vec![
                Dataset {
                    identifier: "a".into(),
                    k: 1.0,
                    b: 0.0,
                    warm: false,
                    space_group_hall_symbol: "P 1".into(),
                    unit_cell: [40.0, 50.0, 60.0, 90.0, 90.0, 90.0],
                    observations: observations(0, &rows0, &c0, k_true[0], b_true[0]),
                    combined_partials: HashMap::new(),
                },
                Dataset {
                    identifier: "b".into(),
                    k: 1.0,
                    b: 0.0,
                    warm: false,
                    space_group_hall_symbol: "P 1".into(),
                    unit_cell: [40.0, 50.0, 60.0, 90.0, 90.0, 90.0],
                    observations: observations(1, &rows1, &c1, k_true[1], b_true[1]),
                    combined_partials: HashMap::new(),
                },
            ],
            dropped: Vec::new(),
            sum_intensity_means: Vec::new(),
            min_d: None,
        };
        let mut obj = KbObjective::build(&prepared, false, 8).unwrap();
        let x = [c * k_true[0], b_true[0], c * k_true[1], b_true[1]];
        let (f, grad) = obj.evaluate(&x);
        assert!(f < 1e-18, "f = {f}");
        assert!(grad.iter().all(|g| g.abs() < 1e-9), "grad = {grad:?}");
    }
}
