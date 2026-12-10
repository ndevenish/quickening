//! The joint KB scaling pass sequence of `dials.ssx_scale` (stills, KB model).
//!
//! Pipeline (warm input uses the same passes without the cold-start round;
//! every dataset starts with no outliers, as DIALS' `prepare_input` clears the
//! input `outlier_in_scaling` flags):
//!
//! 1. Cold-start outlier pass (cold datasets only, basic-formula weights).
//!    [`ColdStart::Dataset`] runs one pass per cold dataset over that
//!    dataset's own suitable rows, unit cell and ASU entry (DIALS parity);
//!    [`ColdStart::Joint`] runs one pass over all suitable rows (all-cold
//!    input only).
//! 2. Pass 1: fit (basic error-model weights).
//! 3. Expand & reject (inverse-variance weights), reselect.
//! 4. Pass 2: fit (basic error-model weights).
//! 5. Expand & reject (inverse-variance weights).
//! 6. Error-model fit. DIALS then reweights the global Ih table with the
//!    scaling model's error model **whether or not the fit succeeded**
//!    (`perform_error_optimisation`, `update_Ih=True`); after a failed fit
//!    that is the reset default `(1.0, 0.02)`.
//! 7. Pass 3: fit (error-model weights). The objective is built from scratch
//!    on every pass (`clear_Ih_table()` is implicit).
//! 8. Expand & reject (error-model weights).
//! 9. Error-model fit (final), seeded from step 6's model.
//!
//! The caller writes the outputs from the returned fits, error model and the
//! updated outlier masks on the prepared observations.

use std::collections::HashMap;

use rayon::prelude::*;

use super::{Observation, Prepared, SourceRow, error_model, groups, objective, outlier, refinery};
use crate::reference::ReferenceTable;

/// The values of the error-model parameters quicken implements (the
/// dials.ssx_scale defaults). `validate()` refuses any other PHIL value; the
/// pipeline itself reads `ErrorModelSettings`, built from the validated params.
pub const MIN_PARTIALITY: f64 = 0.25;
pub const ERROR_MODEL_MIN_ISIGMA: f64 = 2.0;
pub const ERROR_MODEL_MIN_MULTIPLICITY: usize = 4;
pub const ERROR_MODEL_MIN_IH: f64 = 25.0;
pub const ERROR_MODEL_N_BINS: usize = 10;
/// The basic error model DIALS starts from: `BasicErrorModel` hard-codes
/// a=1.0, b=0.02 when the PHIL `a`/`b` are unset (they are refused if set), and
/// `ErrorModelRegressionRefiner` hard-codes `[1.0, 0.02]` for its failed-fit reset. No PHIL
/// starting-value parameter backs either, so this stays a constant.
pub const DEFAULT_ERROR_MODEL: (f64, f64) = (1.0, 0.02);

/// How the cold-start outlier pass is applied to cold datasets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColdStart {
    /// One pass per cold dataset (DIALS' `SingleScaler` semantics).
    Dataset,
    /// One pass over all suitable rows (all-cold input only).
    Joint,
}

/// The error-model selection and binning parameters
/// (`reflection_selection.min_partiality`, `weighting.error_model.basic.*`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErrorModelSettings {
    pub min_partiality: f64,
    pub n_bins: usize,
    pub min_isigma: f64,
    pub min_multiplicity: usize,
    pub min_ih: f64,
}

impl Default for ErrorModelSettings {
    fn default() -> Self {
        ErrorModelSettings {
            min_partiality: MIN_PARTIALITY,
            n_bins: ERROR_MODEL_N_BINS,
            min_isigma: ERROR_MODEL_MIN_ISIGMA,
            min_multiplicity: ERROR_MODEL_MIN_MULTIPLICITY,
            min_ih: ERROR_MODEL_MIN_IH,
        }
    }
}

/// The algorithm settings the pipeline reads.
#[derive(Debug, Clone)]
pub struct Settings {
    pub anomalous: bool,
    /// DIALS `scaling_options.nproc`: the Ih-table block count. It sets the
    /// fit-row order, and so the summation order; it is not a thread count.
    pub ih_blocks: usize,
    pub zmax: f64,
    pub emax: f64,
    pub error_model: ErrorModelSettings,
    pub cold_start: ColdStart,
}

/// Weight policy for a fit pass or an outlier pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WeightPolicy {
    /// Inverse-variance weights: `1 / variance`.
    InvVar,
    /// A basic error model: `1 / (a²·(variance + (b·I)²))`.
    ErrorModel(f64, f64),
}

impl WeightPolicy {
    /// The default basic error model, `(1.0, 0.02)`.
    pub const BASIC: WeightPolicy =
        WeightPolicy::ErrorModel(DEFAULT_ERROR_MODEL.0, DEFAULT_ERROR_MODEL.1);

    pub fn row_weight(self, intensity: f64, variance: f64) -> f64 {
        match self {
            WeightPolicy::InvVar => 1.0 / variance,
            WeightPolicy::ErrorModel(a, b) => {
                1.0 / (a * a * (variance + (b * intensity) * (b * intensity)))
            }
        }
    }
}

/// A flat index over all prepared observations: dataset position plus position
/// within the dataset, plus the suitable rows in input order.
#[derive(Debug)]
pub struct Layout {
    pub dataset_of: Vec<usize>,
    pub pos_in_dataset: Vec<usize>,
    /// Flat indices of the suitable rows, in input order.
    pub suitable: Vec<usize>,
    pub total: usize,
}

impl Layout {
    pub fn new(prepared: &Prepared) -> Self {
        let mut dataset_of = Vec::new();
        let mut pos_in_dataset = Vec::new();
        let mut suitable = Vec::new();
        for (d, dataset) in prepared.datasets.iter().enumerate() {
            for (pos, obs) in dataset.observations.iter().enumerate() {
                let flat = dataset_of.len();
                dataset_of.push(d);
                pos_in_dataset.push(pos);
                if obs.suitable() {
                    suitable.push(flat);
                }
            }
        }
        let total = dataset_of.len();
        Self {
            dataset_of,
            pos_in_dataset,
            suitable,
            total,
        }
    }

    pub fn obs<'a>(&self, prepared: &'a Prepared, flat: usize) -> &'a Observation {
        &prepared.datasets[self.dataset_of[flat]].observations[self.pos_in_dataset[flat]]
    }
}

/// The KB model prediction `g = k·exp(B/(2d²))`.
pub fn kb_scale(d: f64, (k, b): (f64, f64)) -> f64 {
    k * (b / (2.0 * d * d)).exp()
}

/// Flat `[k, B, k, B, ...]` vector from per-dataset fits.
fn flat_params(fitted: &[(f64, f64)]) -> Vec<f64> {
    fitted.iter().flat_map(|&(k, b)| [k, b]).collect()
}

/// One refinement pass, recorded for parity checks.
#[derive(Debug)]
pub struct FitTrace {
    /// The crystal of a per-crystal fit against a reference; `None` for a joint fit.
    pub dataset: Option<usize>,
    pub policy: WeightPolicy,
    pub initial: Vec<f64>,
    /// The fit rows in DIALS Ih-table (block) order.
    pub source: Vec<SourceRow>,
    pub intensity: Vec<f64>,
    pub variance: Vec<f64>,
    pub weight: Vec<f64>,
    /// The fixed reference `Ih` of each row (against a reference only).
    pub ih: Vec<f64>,
    pub refinement: refinery::Refinement,
}

/// The scope of an outlier round.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutlierScope {
    /// The cold-start pass of one dataset (its position in `Prepared::datasets`).
    Dataset(usize),
    /// A joint round over every suitable row.
    Joint,
    /// A round against the reference over every active crystal's suitable rows.
    Target,
}

/// One outlier round, recorded for parity checks.
#[derive(Debug)]
pub struct OutlierTrace {
    pub scope: OutlierScope,
    pub policy: WeightPolicy,
    /// The round's rows, in input order.
    pub source: Vec<SourceRow>,
    pub intensity: Vec<f64>,
    pub g: Vec<f64>,
    pub weight: Vec<f64>,
    /// The union of the norm-dev and E² masks.
    pub outlier: Vec<bool>,
}

/// One error-model fit, recorded for parity checks.
#[derive(Debug)]
pub struct ErrorFitTrace {
    pub seed: (f64, f64),
    pub outcome: error_model::FitOutcome,
}

/// Per-pass state, filled when a trace is requested.
#[derive(Debug, Default)]
pub struct Trace {
    pub fits: Vec<FitTrace>,
    pub outliers: Vec<OutlierTrace>,
    pub error_fits: Vec<ErrorFitTrace>,
}

/// The pipeline result. The final outlier masks are left on the prepared
/// observations (`Observation::outlier`).
#[derive(Debug)]
pub struct Scaled {
    /// Per-dataset `(k, B)` after the last fit.
    pub fitted: Vec<(f64, f64)>,
    /// The final error model `(a, b)`.
    pub error_model: (f64, f64),
    /// Datasets removed during scaling (no rows left to fit), ascending; the
    /// caller drops them from the output.
    pub removed: Vec<usize>,
}

/// The scoped rows of one outlier round.
struct PassData {
    flats: Vec<usize>,
    intensities: Vec<f64>,
    weights: Vec<f64>,
    g: Vec<f64>,
    /// Scoped group ids, contiguous from 0 (as `build_row_csr` requires).
    group_of: Vec<u32>,
    asu: Vec<[i32; 3]>,
}

impl PassData {
    fn build(
        prepared: &Prepared,
        layout: &Layout,
        flats: Vec<usize>,
        group_of: Vec<u32>,
        asu: Vec<[i32; 3]>,
        fitted: &[(f64, f64)],
        policy: WeightPolicy,
    ) -> Self {
        let obs = |&flat: &usize| layout.obs(prepared, flat);
        let intensities = flats.par_iter().map(|f| obs(f).intensity).collect();
        let weights = flats
            .par_iter()
            .map(|f| {
                let o = obs(f);
                policy.row_weight(o.intensity, o.variance)
            })
            .collect();
        let g = flats
            .par_iter()
            .map(|f| kb_scale(obs(f).d, fitted[layout.dataset_of[*f]]))
            .collect();
        Self {
            flats,
            intensities,
            weights,
            g,
            group_of,
            asu,
        }
    }

    fn norm_dev(&self, zmax: f64) -> Vec<bool> {
        let (offsets, members) = outlier::build_row_csr(&self.group_of);
        outlier::norm_dev_outliers(
            &self.intensities,
            &self.g,
            &self.weights,
            &offsets,
            &members,
            zmax,
        )
    }

    /// The E² mask against the given unit cell and ASU entry; DIALS builds
    /// the miller array from the unscaled intensities `I/g`.
    fn e2(
        &self,
        emax: f64,
        unit_cell: [f64; 6],
        asu: &quicken_index::scale_asu::Asu,
    ) -> Result<Vec<bool>, String> {
        let unscaled: Vec<f64> = self
            .intensities
            .par_iter()
            .zip(&self.g)
            .map(|(i, g)| i / g)
            .collect();
        outlier::e2_outliers(&self.asu, &unscaled, unit_cell, asu, emax)
    }
}

/// The pipeline state shared by its passes.
struct Run<'a> {
    prepared: &'a mut Prepared,
    layout: Layout,
    groups: groups::Groups,
    settings: &'a Settings,
    trace: Option<&'a mut Trace>,
    /// Whether each dataset is still being scaled (all, for joint scaling).
    active: Vec<bool>,
}

impl Run<'_> {
    fn asu_entry(hall: &str) -> Result<&'static quicken_index::scale_asu::Asu, String> {
        quicken_index::scale_asu::entry(hall)
            .ok_or_else(|| format!("no asymmetric unit for {hall}"))
    }

    /// Record a round and set `outlier` on its rows.
    fn apply(
        &mut self,
        scope: OutlierScope,
        policy: WeightPolicy,
        data: PassData,
        mask: Vec<bool>,
    ) {
        // The flats are ascending, so each dataset's are one run.
        debug_assert!(data.flats.is_sorted());
        let (flats, layout) = (&data.flats, &self.layout);
        self.prepared
            .datasets
            .par_iter_mut()
            .enumerate()
            .for_each(|(d, dataset)| {
                let lo = flats.partition_point(|&f| layout.dataset_of[f] < d);
                let hi = lo + flats[lo..].partition_point(|&f| layout.dataset_of[f] == d);
                for (&flat, &m) in flats[lo..hi].iter().zip(&mask[lo..hi]) {
                    dataset.observations[layout.pos_in_dataset[flat]].outlier = m;
                }
            });
        if let Some(trace) = self.trace.as_deref_mut() {
            trace.outliers.push(OutlierTrace {
                scope,
                policy,
                source: data
                    .flats
                    .iter()
                    .map(|&f| self.layout.obs(self.prepared, f).source)
                    .collect(),
                intensity: data.intensities,
                g: data.g,
                weight: data.weights,
                outlier: mask,
            });
        }
    }

    /// One joint round over the suitable rows: norm-dev plus E². The E²
    /// path uses the first dataset's unit cell, as DIALS passes
    /// `active_scalers[0].experiment`.
    fn joint_round(&mut self, fitted: &[(f64, f64)], policy: WeightPolicy) -> Result<(), String> {
        let flats = self.layout.suitable.clone();
        if flats.is_empty() {
            return Ok(());
        }
        let asu_entry = Self::asu_entry(&self.prepared.space_group_hall_symbol)?;
        let unit_cell = self.prepared.datasets[0].unit_cell;
        let group_of = flats
            .par_iter()
            .map(|&f| self.groups.obs_group[f])
            .collect();
        let asu = flats.par_iter().map(|&f| self.groups.obs_asu[f]).collect();
        let data = PassData::build(
            self.prepared,
            &self.layout,
            flats,
            group_of,
            asu,
            fitted,
            policy,
        );
        let nd = data.norm_dev(self.settings.zmax);
        let e2 = data.e2(self.settings.emax, unit_cell, asu_entry)?;
        let mask = nd.par_iter().zip(&e2).map(|(a, b)| *a || *b).collect();
        self.apply(OutlierScope::Joint, policy, data, mask);
        Ok(())
    }

    /// The cold-start round of one dataset over its own suitable rows, with
    /// groups scoped to the dataset and its own unit cell and ASU entry. Like
    /// DIALS' `determine_Esq_outlier_index_arrays`, an E² failure keeps the
    /// norm-dev mask rather than aborting the run.
    fn dataset_round(
        &mut self,
        dataset: usize,
        fitted: &[(f64, f64)],
        policy: WeightPolicy,
    ) -> Result<(), String> {
        // The suitable rows are in dataset order, so the dataset's are one range.
        let suitable = &self.layout.suitable;
        let dataset_of = &self.layout.dataset_of;
        let lo = suitable.partition_point(|&f| dataset_of[f] < dataset);
        let hi = lo + suitable[lo..].partition_point(|&f| dataset_of[f] == dataset);
        let flats = suitable[lo..hi].to_vec();
        if flats.is_empty() {
            return Ok(());
        }
        let asu: Vec<[i32; 3]> = flats.iter().map(|&f| self.groups.obs_asu[f]).collect();
        // The dataset's own groups, renumbered in ASU order.
        let scoped = groups::compact(
            self.groups
                .dataset_sorted(dataset)
                .iter()
                .map(|&f| self.groups.obs_group[f as usize]),
        );
        let group_of = flats
            .iter()
            .map(|&f| scoped.binary_search(&self.groups.obs_group[f]).unwrap() as u32)
            .collect();
        let d = &self.prepared.datasets[dataset];
        let (unit_cell, identifier) = (d.unit_cell, d.identifier.clone());
        let asu_entry = Self::asu_entry(&d.space_group_hall_symbol)?;
        let data = PassData::build(
            self.prepared,
            &self.layout,
            flats,
            group_of,
            asu,
            fitted,
            policy,
        );
        let nd = data.norm_dev(self.settings.zmax);
        let e2 = data
            .e2(self.settings.emax, unit_cell, asu_entry)
            .unwrap_or_else(|e| {
                tracing::debug!("cold-start pass for {identifier}: E² failed ({e}); norm-dev only");
                vec![false; nd.len()]
            });
        let mask = nd.iter().zip(&e2).map(|(a, b)| *a || *b).collect();
        self.apply(OutlierScope::Dataset(dataset), policy, data, mask);
        Ok(())
    }

    /// One LBFGS pass from `initial` under the weight policy.
    fn fit(&mut self, initial: &[f64], policy: WeightPolicy) -> Result<Vec<(f64, f64)>, String> {
        let mut obj = objective::KbObjective::from_groups(
            self.prepared,
            &self.groups,
            self.settings.ih_blocks,
        )?;
        match policy {
            WeightPolicy::InvVar => obj.set_inverse_variance(),
            WeightPolicy::ErrorModel(a, b) => obj.set_error_model(a, b),
        }
        let refined = refinery::refine(&mut obj, initial, refinery::RMSD_TOLERANCE)
            .map_err(|e| format!("scaling refinement failed: {e}"))?;
        let fitted = refined
            .x
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[k, b]| (k, b))
            .collect();
        if let Some(trace) = self.trace.as_deref_mut() {
            trace.fits.push(FitTrace {
                dataset: None,
                policy,
                initial: initial.to_vec(),
                source: obj.source,
                intensity: obj.intensity,
                variance: obj.variance,
                weight: obj.weight,
                ih: Vec::new(),
                refinement: refined,
            });
        }
        Ok(fitted)
    }

    /// Fit the error model over the population (suitable ∧ ¬outlier), with
    /// `Ih` from a fresh anomalous Ih table with inverse-variance weights, as
    /// DIALS' `perform_error_optimisation` builds it. On failure the seed is
    /// kept, as DIALS leaves the scaling model's error model unchanged.
    fn error_fit(&mut self, fitted: &[(f64, f64)], seed: (f64, f64)) -> Result<(f64, f64), String> {
        let flats = self.active_suitable();
        let input = error_model_input(
            self.prepared,
            &self.layout,
            &self.groups,
            &flats,
            &self.active,
            fitted,
            &self.settings.error_model,
            seed,
        );
        let outcome = error_model::fit_error_model(&input);
        let result = (outcome.final_a, outcome.final_b);
        tracing::info!(
            "error model fit: {} cycles, {}: a = {}, b = {}",
            outcome.cycles,
            if outcome.converged {
                "converged"
            } else {
                "not converged (a reset to 1.0)"
            },
            outcome.final_a,
            outcome.final_b
        );
        if outcome.status != "ok" {
            tracing::info!(
                "error model fit failed ({}): keeping ({}, {})",
                outcome.error.as_deref().unwrap_or("unknown"),
                seed.0,
                seed.1
            );
        }
        if let Some(trace) = self.trace.as_deref_mut() {
            trace.error_fits.push(ErrorFitTrace { seed, outcome });
        }
        Ok(result)
    }
}

/// The reference as DIALS' target Ih table holds it, by ASU index: the
/// weighted (inverse-variance) mean `Ih` of the reference rows with that index,
/// and the variance of the last of them in table order, which is what
/// `TargetedOutlierRejection`'s dictionary keeps.
#[derive(Debug)]
pub struct Target {
    by_asu: HashMap<[i32; 3], (f64, f64)>,
}

impl Target {
    /// Map the reference rows to the data's ASU (in the data's space group and
    /// anomalous setting) and merge each group as `IhTable.calc_Ih` does with
    /// unit scales: `Σ(1·I)·w / Σ(1·1)·w`, `w = 1/σ²` (σ² = 1 for a model).
    pub fn build(reference: &ReferenceTable, hall: &str, anomalous: bool) -> Result<Self, String> {
        let asu = quicken_index::scale_asu::entry(hall)
            .ok_or_else(|| format!("no asymmetric unit for {hall}"))?;
        let mapped: Vec<[i32; 3]> = reference
            .hkl
            .iter()
            .map(|&h| asu.map(h, anomalous))
            .collect();
        let mut order: Vec<usize> = (0..mapped.len()).collect();
        order.sort_by_key(|&i| mapped[i]);
        let mut by_asu = HashMap::with_capacity(order.len());
        let mut start = 0;
        while start < order.len() {
            let h = mapped[order[start]];
            let end = start + order[start..].partition_point(|&i| mapped[i] == h);
            let (mut sum_gi, mut sum_gsq) = (0.0f64, 0.0f64);
            for &i in &order[start..end] {
                let w = 1.0 / reference.variance_of(i);
                sum_gi += (1.0 * reference.intensity[i]) * w;
                sum_gsq += (1.0 * 1.0) * w;
            }
            by_asu.insert(h, (sum_gi / sum_gsq, reference.variance_of(order[end - 1])));
            start = end;
        }
        Ok(Self { by_asu })
    }

    /// The reference `Ih` and variance for an ASU index, if the reference has
    /// it with a non-zero `Ih` (DIALS drops rows whose `Ih` is 0).
    pub fn get(&self, asu: [i32; 3]) -> Option<(f64, f64)> {
        self.by_asu.get(&asu).copied().filter(|(ih, _)| *ih != 0.0)
    }
}

/// DIALS' `small_scale_cutoff=Auto` against a reference:
/// `round(1e-5 / (⟨I_ref⟩ / ⟨I_data⟩), 12)`, `⟨I_ref⟩` the plain mean of the
/// reference intensities and `⟨I_data⟩` the row-count-weighted mean of each
/// input experiment's mean `intensity.sum.value`.
pub fn reference_small_scale_cutoff(reference: &ReferenceTable, prepared: &Prepared) -> f64 {
    let mut sum_ref = 0.0;
    for &i in &reference.intensity {
        sum_ref += i;
    }
    let mean_ref = sum_ref / reference.intensity.len() as f64;
    let (mut num, mut den) = (0.0f64, 0usize);
    for &(mean, n) in &prepared.sum_intensity_means {
        num += n as f64 * mean;
        den += n;
    }
    let ratio = mean_ref / (num / den as f64);
    // Python's round(x, 12): the correctly rounded 12-decimal value.
    format!("{:.12}", 1e-5 / ratio).parse().unwrap()
}

impl Run<'_> {
    /// The suitable rows of the active datasets, in input order.
    fn active_suitable(&self) -> Vec<usize> {
        self.layout
            .suitable
            .par_iter()
            .copied()
            .filter(|&f| self.active[self.layout.dataset_of[f]])
            .collect()
    }

    /// DIALS' `make_ready_for_scaling`: a dataset with no rows to fit is removed.
    fn remove_empty(&mut self) {
        for (j, dataset) in self.prepared.datasets.iter().enumerate() {
            if self.active[j] && !dataset.observations.iter().any(Observation::fit) {
                tracing::info!(
                    "removing {}: no reflections left to fit",
                    dataset.identifier
                );
                self.active[j] = false;
            }
        }
    }

    /// One round against the reference (`TargetedOutlierRejection`): each
    /// suitable row of an active crystal whose ASU index the reference has is an
    /// outlier if `|I − g·Ih| / √(σ² + g²·σ²_ref) > zmax`; then the joint E²
    /// test, on the first active crystal's cell.
    fn target_round(&mut self, target: &Target, fitted: &[(f64, f64)]) -> Result<(), String> {
        let flats = self.active_suitable();
        if flats.is_empty() {
            return Ok(());
        }
        let asu_entry = Self::asu_entry(&self.prepared.space_group_hall_symbol)?;
        let first = (0..self.active.len()).find(|&j| self.active[j]).unwrap();
        let unit_cell = self.prepared.datasets[first].unit_cell;
        let group_of = flats.iter().map(|&f| self.groups.obs_group[f]).collect();
        let asu: Vec<[i32; 3]> = flats.iter().map(|&f| self.groups.obs_asu[f]).collect();
        let data = PassData::build(
            self.prepared,
            &self.layout,
            flats,
            group_of,
            asu,
            fitted,
            WeightPolicy::InvVar,
        );
        let zmax = self.settings.zmax;
        let mut mask: Vec<bool> = (0..data.flats.len())
            .map(|r| match target.get(data.asu[r]) {
                None => false,
                Some((ih, var_ref)) => {
                    let obs = self.layout.obs(self.prepared, data.flats[r]);
                    let g = data.g[r];
                    let norm_dev =
                        (obs.intensity - g * ih) / (obs.variance + (g * g) * var_ref).sqrt();
                    norm_dev.abs() > zmax
                }
            })
            .collect();
        let e2 = data.e2(self.settings.emax, unit_cell, asu_entry)?;
        for (m, e) in mask.iter_mut().zip(&e2) {
            *m |= *e;
        }
        self.apply(OutlierScope::Target, WeightPolicy::InvVar, data, mask);
        Ok(())
    }

    /// One fixed-Ih L-BFGS fit per active crystal (DIALS' `TargetScaler.perform_scaling`),
    /// from `previous`. The crystals are independent, so they run in parallel;
    /// each result does not depend on the thread count.
    fn fit_targeted(
        &mut self,
        target: &Target,
        previous: &[(f64, f64)],
        policy: WeightPolicy,
    ) -> Result<Vec<(f64, f64)>, String> {
        let blocks = self.settings.ih_blocks.max(1);
        let this = &*self;
        let results: Vec<Result<Option<FitTrace>, String>> = (0..this.prepared.datasets.len())
            .into_par_iter()
            .map(|j| {
                if !this.active[j] {
                    return Ok(None);
                }
                let dataset = &this.prepared.datasets[j];
                let start: usize = this.prepared.datasets[..j]
                    .iter()
                    .map(|d| d.observations.len())
                    .sum();
                // The crystal's fit rows in ASU order (block order for one dataset).
                let rows: Vec<usize> = this
                    .groups
                    .dataset_sorted(j)
                    .iter()
                    .map(|&f| f as usize)
                    .filter(|&f| dataset.observations[f - start].fit())
                    .collect();
                // Blocks split the crystal's ASU indices before the reference match.
                let groups: Vec<u32> = rows.iter().map(|&f| this.groups.obs_group[f]).collect();
                let unique = groups::compact(groups.iter().copied());
                let n_blocks = blocks.min(unique.len().max(1));
                let bound = |b: usize| (b as u64 * unique.len() as u64 / n_blocks as u64) as usize;
                let (mut source, mut intensity, mut variance, mut weight, mut ih, mut d) =
                    (vec![], vec![], vec![], vec![], vec![], vec![]);
                let mut block_starts = vec![0];
                let mut r = 0;
                for b in 0..n_blocks {
                    let end_group = if b + 1 == n_blocks {
                        u32::MAX
                    } else {
                        unique[bound(b + 1)]
                    };
                    while r < rows.len() && groups[r] < end_group {
                        let f = rows[r];
                        r += 1;
                        let Some((ih_ref, _)) = target.get(this.groups.obs_asu[f]) else {
                            continue;
                        };
                        let obs = &dataset.observations[f - start];
                        source.push(obs.source);
                        intensity.push(obs.intensity);
                        variance.push(obs.variance);
                        weight.push(policy.row_weight(obs.intensity, obs.variance));
                        ih.push(ih_ref);
                        d.push(obs.d);
                    }
                    block_starts.push(source.len());
                }
                let initial = [previous[j].0, previous[j].1];
                if source.is_empty() {
                    tracing::warn!(
                        "{}: no fit reflections match the reference; keeping k = {}, B = {}",
                        dataset.identifier,
                        initial[0],
                        initial[1]
                    );
                    return Ok(None);
                }
                let mut obj = objective::FixedIhObjective::new(
                    source,
                    intensity,
                    variance,
                    weight,
                    ih,
                    &d,
                    block_starts,
                );
                let refined = refinery::refine(&mut obj, &initial, refinery::RMSD_TOLERANCE)
                    .map_err(|e| {
                        format!("{}: scaling refinement failed: {e}", dataset.identifier)
                    })?;
                Ok(Some(FitTrace {
                    dataset: Some(j),
                    policy,
                    initial: initial.to_vec(),
                    source: obj.source,
                    intensity: obj.intensity,
                    variance: obj.variance,
                    weight: obj.weight,
                    ih: obj.ih,
                    refinement: refined,
                }))
            })
            .collect();
        let mut fitted = previous.to_vec();
        for result in results {
            let Some(fit) = result? else { continue };
            let j = fit.dataset.unwrap();
            fitted[j] = (fit.refinement.x[0], fit.refinement.x[1]);
            if let Some(trace) = self.trace.as_deref_mut() {
                trace.fits.push(fit);
            }
        }
        Ok(fitted)
    }
}

/// The pass sequence against a reference (DIALS' `TargetScaler` with
/// `targeted_scaling_algorithm`, entered through `ScalingAlgorithm.scale`):
/// the cold-start rounds, then fit, reject, fit, reject, error model, fit,
/// reject, error model, where every fit is one fixed-Ih fit per crystal and
/// every outlier round is against the reference. Crystals left with no rows to
/// fit are removed (reported in [`Scaled::removed`]).
pub fn scale_against_reference(
    prepared: &mut Prepared,
    settings: &Settings,
    target: &Target,
    trace: Option<&mut Trace>,
    stage: &mut dyn FnMut(&str),
) -> Result<Scaled, String> {
    if prepared.datasets.is_empty() {
        return Err("no crystals with observations to scale".into());
    }
    let layout = Layout::new(prepared);
    let groups = groups::build(prepared, settings.anomalous)?;
    let n = prepared.datasets.len();
    let mut run = Run {
        prepared,
        layout,
        groups,
        settings,
        trace,
        active: vec![true; n],
    };
    let null_model = vec![(1.0, 0.0); n];
    for j in 0..n {
        if !run.prepared.datasets[j].warm {
            run.dataset_round(j, &null_model, WeightPolicy::BASIC)?;
        }
    }
    stage("cold-start");
    let initial: Vec<(f64, f64)> = run.prepared.datasets.iter().map(|d| (d.k, d.b)).collect();
    let fitted1 = run.fit_targeted(target, &initial, WeightPolicy::BASIC)?;
    stage("pass 1");
    run.target_round(target, &fitted1)?;
    run.remove_empty();
    stage("outliers 1");
    let fitted2 = run.fit_targeted(target, &fitted1, WeightPolicy::BASIC)?;
    stage("pass 2");
    run.target_round(target, &fitted2)?;
    stage("outliers 2");
    let (a1, b1) = run.error_fit(&fitted2, DEFAULT_ERROR_MODEL)?;
    run.remove_empty();
    stage("error-fit 1");
    let fitted3 = run.fit_targeted(target, &fitted2, WeightPolicy::ErrorModel(a1, b1))?;
    stage("pass 3");
    run.target_round(target, &fitted3)?;
    stage("outliers 3");
    let error_model = run.error_fit(&fitted3, (a1, b1))?;
    stage("error-fit 2");
    let removed = (0..n).filter(|&j| !run.active[j]).collect();
    Ok(Scaled {
        fitted: fitted3,
        error_model,
        removed,
    })
}

/// Run the pass sequence. `stage` is called after each named stage.
pub fn scale(
    prepared: &mut Prepared,
    settings: &Settings,
    trace: Option<&mut Trace>,
    stage: &mut dyn FnMut(&str),
) -> Result<Scaled, String> {
    if prepared.datasets.is_empty() {
        return Err("no crystals with observations to scale".into());
    }
    let layout = Layout::new(prepared);
    let groups = groups::build(prepared, settings.anomalous)?;
    let mut run = Run {
        prepared,
        layout,
        groups,
        settings,
        trace,
        active: Vec::new(),
    };
    let n = run.prepared.datasets.len();
    run.active = vec![true; n];

    // Cold-start round(s) at the null model, basic error-model weights.
    let null_model = vec![(1.0, 0.0); n];
    match settings.cold_start {
        ColdStart::Dataset => {
            for j in 0..n {
                if !run.prepared.datasets[j].warm {
                    run.dataset_round(j, &null_model, WeightPolicy::BASIC)?;
                }
            }
        }
        ColdStart::Joint => {
            if run.prepared.datasets.iter().all(|d| !d.warm) {
                run.joint_round(&null_model, WeightPolicy::BASIC)?;
            }
        }
    }
    stage("cold-start");

    let initial: Vec<f64> = run
        .prepared
        .datasets
        .iter()
        .flat_map(|d| [d.k, d.b])
        .collect();
    let fitted1 = run.fit(&initial, WeightPolicy::BASIC)?;
    stage("pass 1");
    // The global Ih table has inverse-variance weights until the first
    // error-model optimisation reweights it.
    run.joint_round(&fitted1, WeightPolicy::InvVar)?;
    stage("outliers 1");
    let fitted2 = run.fit(&flat_params(&fitted1), WeightPolicy::BASIC)?;
    stage("pass 2");
    run.joint_round(&fitted2, WeightPolicy::InvVar)?;
    stage("outliers 2");
    // reset_error_model=True: the mid fit starts from the default model.
    let (a1, b1) = run.error_fit(&fitted2, DEFAULT_ERROR_MODEL)?;
    stage("error-fit 1");
    let fitted3 = run.fit(&flat_params(&fitted2), WeightPolicy::ErrorModel(a1, b1))?;
    stage("pass 3");
    // DIALS reweights the global table with the current error model even if
    // the fit failed (then it is the reset default).
    run.joint_round(&fitted3, WeightPolicy::ErrorModel(a1, b1))?;
    stage("outliers 3");
    let error_model = run.error_fit(&fitted3, (a1, b1))?;
    stage("error-fit 2");
    Ok(Scaled {
        fitted: fitted3,
        error_model,
        removed: Vec::new(),
    })
}

/// The error-model input: the population (suitable ∧ ¬outlier) with per-row
/// `Ih` over the population. The groups are the anomalous ones, as DIALS
/// always builds the error-model Ih table with `anomalous=True`.
#[allow(clippy::too_many_arguments)]
fn error_model_input(
    prepared: &Prepared,
    layout: &Layout,
    groups: &groups::Groups,
    suitable: &[usize],
    active: &[bool],
    fitted: &[(f64, f64)],
    em: &ErrorModelSettings,
    (initial_a, initial_b): (f64, f64),
) -> error_model::InputData {
    let group_of = &groups.anomalous_group;
    let population: Vec<usize> = suitable
        .par_iter()
        .copied()
        .filter(|&f| !layout.obs(prepared, f).outlier)
        .collect();
    let g: Vec<f64> = population
        .par_iter()
        .map(|&flat| {
            kb_scale(
                layout.obs(prepared, flat).d,
                fitted[layout.dataset_of[flat]],
            )
        })
        .collect();
    // Σ g·I·w and Σ g²·w per group over its population members, in flat
    // (population) order. A suitable flat is in the population if it is not an
    // outlier and its dataset is active (`suitable` holds the active datasets'
    // suitable flats, and every group member is suitable).
    let in_population =
        |flat: usize| active[layout.dataset_of[flat]] && !layout.obs(prepared, flat).outlier;
    let sums: Vec<(f64, f64)> = (0..groups.anomalous_groups)
        .into_par_iter()
        .map(|grp| {
            let (mut sum_gi, mut sum_gsq) = (0.0f64, 0.0f64);
            for &flat in groups.anomalous_members(grp) {
                let flat = flat as usize;
                if !in_population(flat) {
                    continue;
                }
                let obs = layout.obs(prepared, flat);
                let g = kb_scale(obs.d, fitted[layout.dataset_of[flat]]);
                let w = WeightPolicy::InvVar.row_weight(obs.intensity, obs.variance);
                sum_gi += g * obs.intensity * w;
                sum_gsq += g * g * w;
            }
            (sum_gi, sum_gsq)
        })
        .collect();
    let n_groups = population
        .par_iter()
        .map(|&f| group_of[f] as usize + 1)
        .max()
        .unwrap_or(0);
    let n = population.len();
    let obs = |&flat: &usize| layout.obs(prepared, flat);
    error_model::InputData {
        n_rows: n,
        n_groups,
        min_partiality: em.min_partiality,
        use_stills_filtering: true,
        n_bins: em.n_bins,
        min_isigma: em.min_isigma,
        min_multiplicity: em.min_multiplicity,
        min_ih: em.min_ih,
        initial_a,
        initial_b,
        key_pair: population
            .par_iter()
            .map(|f| obs(f).source.pair as i64)
            .collect(),
        key_source: population
            .par_iter()
            .map(|f| obs(f).source.row as i64)
            .collect(),
        group: population.par_iter().map(|&f| group_of[f] as i64).collect(),
        intensity: population.par_iter().map(|f| obs(f).intensity).collect(),
        variance: population.par_iter().map(|f| obs(f).variance).collect(),
        ih: population
            .par_iter()
            .map(|&f| {
                let (sum_gi, sum_gsq) = sums[group_of[f] as usize];
                sum_gi / sum_gsq
            })
            .collect(),
        g,
        partiality: Some(population.par_iter().map(|f| obs(f).partiality).collect()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scaling::Dataset;

    /// Per dataset: warm, then `(hkl, intensity)` rows.
    type Synth = Vec<(bool, Vec<([i32; 3], f64)>)>;

    fn synth_prepared(datasets: Synth) -> Prepared {
        let datasets = datasets
            .into_iter()
            .enumerate()
            .map(|(i, (warm, rows))| Dataset {
                identifier: format!("crystal-{i}"),
                k: 1.0,
                b: 0.0,
                warm,
                space_group_hall_symbol: "P 2ac 2ab".into(),
                unit_cell: [40.0, 50.0, 60.0, 90.0, 90.0, 90.0],
                observations: rows
                    .into_iter()
                    .enumerate()
                    .map(|(row, (hkl, intensity))| Observation {
                        source: SourceRow { pair: i, row },
                        hkl,
                        flags: 0,
                        intensity,
                        variance: intensity.abs().max(1.0),
                        d: 2.0 + (row % 7) as f64 * 0.3,
                        inverse_scale: 1.0,
                        partiality: 1.0,
                        outlier: false,
                        selected: true,
                    })
                    .collect(),
                combined_partials: Default::default(),
            })
            .collect();
        Prepared {
            space_group_hall_symbol: "P 2ac 2ab".into(),
            files: 1,
            datasets,
            dropped: vec![],
            sum_intensity_means: vec![],
            min_d: None,
        }
    }

    fn settings() -> Settings {
        Settings {
            anomalous: false,
            ih_blocks: 2,
            zmax: 4.0,
            emax: 10.0,
            error_model: ErrorModelSettings::default(),
            cold_start: ColdStart::Dataset,
        }
    }

    #[test]
    fn dataset_round_scopes_to_one_dataset() {
        let mut prepared = synth_prepared(vec![
            (
                false,
                vec![([1, 1, 1], 10.0), ([2, 2, 2], 10.0), ([3, 3, 3], 10.0)],
            ),
            (false, vec![([1, 1, 1], 10.0), ([2, 2, 2], 10.0)]),
        ]);
        let s = settings();
        let mut trace = Trace::default();
        let mut run = Run {
            layout: Layout::new(&prepared),
            groups: groups::build(&prepared, false).unwrap(),
            prepared: &mut prepared,
            settings: &s,
            trace: Some(&mut trace),
            active: vec![true; 2],
        };
        run.dataset_round(0, &[(1.0, 0.0); 2], WeightPolicy::BASIC)
            .unwrap();
        run.dataset_round(1, &[(1.0, 0.0); 2], WeightPolicy::BASIC)
            .unwrap();
        let rows = |t: &OutlierTrace| t.source.iter().map(|s| (s.pair, s.row)).collect::<Vec<_>>();
        assert_eq!(trace.outliers[0].scope, OutlierScope::Dataset(0));
        assert_eq!(rows(&trace.outliers[0]), [(0, 0), (0, 1), (0, 2)]);
        assert_eq!(rows(&trace.outliers[1]), [(1, 0), (1, 1)]);
    }

    #[test]
    fn dataset_round_on_an_empty_dataset_records_nothing() {
        let mut prepared = synth_prepared(vec![(false, vec![]), (false, vec![([1, 1, 1], 10.0)])]);
        let s = settings();
        let mut trace = Trace::default();
        let mut run = Run {
            layout: Layout::new(&prepared),
            groups: groups::build(&prepared, false).unwrap(),
            prepared: &mut prepared,
            settings: &s,
            trace: Some(&mut trace),
            active: vec![true; 2],
        };
        run.dataset_round(0, &[(1.0, 0.0); 2], WeightPolicy::BASIC)
            .unwrap();
        assert!(trace.outliers.is_empty());
    }

    /// The pass sequence gives bit-identical results on any thread count: the
    /// parallel work keeps every sum in its serial order.
    #[test]
    fn results_do_not_depend_on_the_thread_count() {
        // 60 crystals of 400 rows: more rows than one objective work item.
        let data: Synth = (0..60)
            .map(|c| {
                let scale = 0.7 + 0.01 * c as f64;
                let rows = (0..400)
                    .map(|r| {
                        let hkl: [i32; 3] =
                            [1 + (r * 7 + c) % 23, 1 + (r * 3) % 17, (r * 5 + c) % 11];
                        let noise = ((r * 37 + c * 11) % 19) as f64 - 9.0;
                        (hkl, scale * (200.0 + 13.0 * hkl[0] as f64) + noise)
                    })
                    .collect();
                (false, rows)
            })
            .collect();
        let run = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let mut prepared = synth_prepared(data.clone());
                let scaled = scale(&mut prepared, &settings(), None, &mut |_| {}).unwrap();
                let outliers: Vec<bool> = prepared
                    .datasets
                    .iter()
                    .flat_map(|d| d.observations.iter().map(|o| o.outlier))
                    .collect();
                (scaled.fitted, scaled.error_model, outliers)
            })
        };
        let one = run(1);
        for threads in [2, 4, 7] {
            let many = run(threads);
            let bits = |v: &[(f64, f64)]| -> Vec<(u64, u64)> {
                v.iter().map(|(k, b)| (k.to_bits(), b.to_bits())).collect()
            };
            assert_eq!(bits(&one.0), bits(&many.0), "{threads} threads: fits");
            assert_eq!(
                (one.1.0.to_bits(), one.1.1.to_bits()),
                (many.1.0.to_bits(), many.1.1.to_bits()),
                "{threads} threads: error model"
            );
            assert_eq!(one.2, many.2, "{threads} threads: outliers");
        }
    }

    /// A small data set whose error-model fits fail (< 250 rows): the third
    /// joint round must still use the default error-model weights, not
    /// inverse-variance ones (DIALS reweights the global table either way).
    #[test]
    fn third_round_uses_default_error_model_after_a_failed_fit() {
        let hkls: Vec<[i32; 3]> = (1..=12).map(|h| [h, 1, 2]).collect();
        let rows = |scale: f64| {
            hkls.iter()
                .map(|&hkl| (hkl, scale * (100.0 + 10.0 * hkl[0] as f64)))
                .collect::<Vec<_>>()
        };
        let mut prepared = synth_prepared(vec![
            (false, rows(1.0)),
            (false, rows(1.3)),
            (false, rows(0.8)),
        ]);
        let mut trace = Trace::default();
        let scaled = scale(&mut prepared, &settings(), Some(&mut trace), &mut |_| {}).unwrap();
        assert_eq!(trace.error_fits.len(), 2);
        assert!(trace.error_fits.iter().all(|e| e.outcome.status != "ok"));
        assert_eq!(scaled.error_model, DEFAULT_ERROR_MODEL);
        let joint: Vec<_> = trace
            .outliers
            .iter()
            .filter(|t| t.scope == OutlierScope::Joint)
            .collect();
        assert_eq!(joint.len(), 3);
        assert_eq!(joint[0].policy, WeightPolicy::InvVar);
        assert_eq!(joint[1].policy, WeightPolicy::InvVar);
        assert_eq!(joint[2].policy, WeightPolicy::BASIC);
        for t in &joint[2..] {
            for (w, (i, flat)) in t.weight.iter().zip(t.intensity.iter().zip(&t.source)) {
                let obs = &prepared.datasets[flat.pair].observations[flat.row];
                assert_eq!(*w, 1.0 / (obs.variance + (0.02 * i) * (0.02 * i)));
            }
        }
        assert_eq!(
            trace.fits.iter().map(|f| f.policy).collect::<Vec<_>>(),
            [WeightPolicy::BASIC; 3]
        );
    }
}
