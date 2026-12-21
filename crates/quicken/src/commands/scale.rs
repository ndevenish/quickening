//! `quicken scale`: joint KB scaling of stills, as `dials.ssx_scale`.
//!
//! The pass sequence is [`quicken::scaling::pipeline`]; this command reads the
//! inputs, validates the settings, and writes the outputs: adjusted variances,
//! `_set_outliers`, `clean_reflection_table` (SCALED flags), `remove_bad_data`
//! (inverse scale < 0.001 → EXCLUDED_FOR_SCALING), `update_imageset_ids`.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use dx2rs::ExperimentList;
use dx2rs::serialize::history::append_with_flags;
use phil_rs::Auto;
use quicken::scaling::error_model;
use quicken::scaling::pipeline::{
    self, ERROR_MODEL_MIN_IH, ERROR_MODEL_MIN_ISIGMA, ERROR_MODEL_MIN_MULTIPLICITY,
    ERROR_MODEL_N_BINS, Layout, MIN_PARTIALITY, kb_scale,
};
use quicken_reflection::refl;
use quicken_reflection::table::{Column, ReflectionTable, flags};
use rayon::prelude::*;
use tracing::{info, warn};

use super::CommandResult;
use super::machine;
use super::scale_checkpoint as checkpoint;
use super::scale_timing::{self, Results as TimingResults, Tally};
use crate::params::scale::Params;

/// `bad_for_scaling`: the union of the scaled-out flags.
const BAD_FOR_SCALING: u64 =
    flags::USER_EXCLUDED_IN_SCALING | flags::OUTLIER_IN_SCALING | flags::EXCLUDED_FOR_SCALING;

/// Rows with an inverse scale below this are excluded for scaling.
const SMALL_SCALE_CUTOFF: f64 = 0.001;
/// `scaling_options.nproc=Auto` (the refinement block count) for joint scaling
/// and against a reference, as xia2 runs them (it sets 8 for joint scaling only).
const JOINT_IH_BLOCKS: usize = 8;
const REFERENCE_IH_BLOCKS: usize = 1;

/// The `cut_data.min_isigi` quicken implements (the dials.ssx_scale default).
const DEFAULT_MIN_ISINGI: f64 = -5.0;

/// Input columns the output rewrites. Every other input column is kept, as
/// DIALS' `clean_reflection_table` keeps the scaler's `_initial_keys`.
const REWRITTEN_COLUMNS: &[&str] = &[
    "flags",
    "id",
    "imageset_id",
    "original_index",
    "inverse_scale_factor",
    "inverse_scale_factor_variance",
    "intensity.scale.value",
    "intensity.scale.variance",
];

/// The alternating-pairs loader: `(.expt, .refl)` pairs, two files each.
fn load_pairs(inputs: &[PathBuf]) -> Result<Vec<(PathBuf, PathBuf)>, String> {
    if inputs.is_empty() {
        return Err("scale needs at least one input .expt/.refl pair".into());
    }
    if !inputs.len().is_multiple_of(2) {
        return Err(format!(
            "scale needs an even number of input files (one .expt and one .refl per pair), got {}",
            inputs.len()
        ));
    }
    let mut pairs = Vec::with_capacity(inputs.len() / 2);
    for chunk in inputs.chunks(2) {
        let [expt, refl] = chunk else {
            unreachable!("chunks(2) yields at least two elements")
        };
        if !expt
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("expt"))
        {
            return Err(format!("{}: expected a .expt file", expt.display()));
        }
        if !refl
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("refl"))
        {
            return Err(format!("{}: expected a .refl file", refl.display()));
        }
        pairs.push((expt.clone(), refl.clone()));
    }
    Ok(pairs)
}

/// Options quicken does not implement, rejected up front (the params file
/// already rejects anything unsupported by the PHIL resolver).
fn validate(params: &Params) -> Result<(), String> {
    if params.model != "KB" && params.model != "automatic" {
        return Err(format!(
            "model={}: quicken implements the KB scaling model only",
            params.model
        ));
    }
    let rs = &params.reflection_selection;
    if rs.method != "intensity_ranges" {
        return Err(format!(
            "reflection_selection.method={}: quicken implements intensity_ranges only",
            rs.method
        ));
    }
    if rs.intensity_choice != "sum" {
        return Err(format!(
            "reflection_selection.intensity_choice={}: quicken implements sum only",
            rs.intensity_choice
        ));
    }
    if rs.e2_range != [0.8, 5.0] {
        return Err(format!(
            "reflection_selection.E2_range=[{:?}]: quicken implements the default [0.8, 5.0] only",
            rs.e2_range
        ));
    }
    if rs.isigma_range != [2.0, 0.0] {
        return Err(format!(
            "reflection_selection.Isigma_range=[{:?}]: quicken implements the default [2.0, 0.0] only",
            rs.isigma_range
        ));
    }
    if rs.min_partiality != MIN_PARTIALITY {
        return Err(format!(
            "reflection_selection.min_partiality={}: quicken implements the default {MIN_PARTIALITY} only",
            rs.min_partiality
        ));
    }
    if params.kb.analytical_correction {
        return Err(
            "KB.analytical_correction=True: quicken does not implement the analytical correction"
                .into(),
        );
    }
    if params.overwrite_existing_models {
        return Err("overwrite_existing_models=True: quicken refines the existing models".into());
    }
    let w = &params.weighting;
    if w.weighting_scheme != "invvar" {
        return Err(format!(
            "weighting.weighting_scheme={}: quicken implements invvar only",
            w.weighting_scheme
        ));
    }
    let em = &w.error_model;
    if em.error_model != "basic" {
        return Err(format!(
            "weighting.error_model.error_model={}: quicken implements BasicErrorModel only",
            em.error_model
        ));
    }
    if em.grouping != "combined" {
        return Err(format!(
            "weighting.error_model.grouping={}: quicken implements combined only",
            em.grouping
        ));
    }
    if em.basic.minimisation != "individual" {
        return Err(format!(
            "weighting.error_model.basic.minimisation={}: quicken implements individual only",
            em.basic.minimisation
        ));
    }
    if em.basic.a.is_some() || em.basic.b.is_some() {
        return Err(
            "fixed weighting.error_model.basic.a/b: quicken refines the error-model parameters"
                .into(),
        );
    }
    if em.basic.stills.min_isigma != ERROR_MODEL_MIN_ISIGMA {
        return Err(format!(
            "weighting.error_model.basic.stills.min_Isigma={}: quicken implements the default {ERROR_MODEL_MIN_ISIGMA} only",
            em.basic.stills.min_isigma
        ));
    }
    if em.basic.stills.min_multiplicity != ERROR_MODEL_MIN_MULTIPLICITY {
        return Err(format!(
            "weighting.error_model.basic.stills.min_multiplicity={}: quicken implements the default {ERROR_MODEL_MIN_MULTIPLICITY} only",
            em.basic.stills.min_multiplicity
        ));
    }
    if em.basic.min_ih != ERROR_MODEL_MIN_IH {
        return Err(format!(
            "weighting.error_model.basic.min_Ih={}: quicken implements the default {ERROR_MODEL_MIN_IH} only",
            em.basic.min_ih
        ));
    }
    if em.basic.n_bins != ERROR_MODEL_N_BINS {
        return Err(format!(
            "weighting.error_model.basic.n_bins={}: quicken implements the default {ERROR_MODEL_N_BINS} only",
            em.basic.n_bins
        ));
    }
    if !em.reset_error_model {
        return Err(
            "weighting.error_model.reset_error_model=False: quicken always resets the error model"
                .into(),
        );
    }
    let cut = &params.cut_data;
    if cut.partiality_cutoff != MIN_PARTIALITY {
        return Err(format!(
            "cut_data.partiality_cutoff={}: quicken implements the default {MIN_PARTIALITY} only",
            cut.partiality_cutoff
        ));
    }
    if cut.min_isigi != DEFAULT_MIN_ISINGI {
        return Err(format!(
            "cut_data.min_isigi={}: quicken implements the default {DEFAULT_MIN_ISINGI} only",
            cut.min_isigi
        ));
    }
    if cut.small_scale_cutoff != Some(Auto::Auto) {
        return Err("cut_data.small_scale_cutoff: quicken implements the Auto default only".into());
    }
    if let Some(Auto::Value(0)) = params.scaling_options.nproc {
        return Err("scaling_options.nproc must be at least 1".into());
    }
    let so = &params.scaling_options;
    if so.full_matrix {
        return Err(
            "scaling_options.full_matrix=True: quicken does not implement full-matrix scaling"
                .into(),
        );
    }
    if so.outlier_rejection != "simple" {
        return Err(format!(
            "scaling_options.outlier_rejection={}: quicken implements simple only",
            so.outlier_rejection
        ));
    }
    match params.cold_start_mode.as_str() {
        "dataset" | "joint" => {}
        other => {
            return Err(format!(
                "cold_start_mode={other}: quicken implements dataset and joint only"
            ));
        }
    }
    Ok(())
}

/// The scaled flags for one row: the prep flags (SCALED/OUTLIER stripped)
/// with the OUTLIER bit re-set from the current mask, the EXCLUDED_FOR_SCALING
/// bit set when the inverse scale is below the cutoff (and the SCALED bit
/// unset for any bad row).
fn scaled_flags(obs_flags: u64, suitable: bool, outlier: bool, isf: f64, cutoff: f64) -> u64 {
    let mut f = obs_flags & !flags::OUTLIER_IN_SCALING;
    if suitable && outlier {
        f |= flags::OUTLIER_IN_SCALING;
    }
    if isf < cutoff {
        f |= flags::EXCLUDED_FOR_SCALING;
    }
    f &= !flags::SCALED;
    if f & BAD_FOR_SCALING == 0 {
        f |= flags::SCALED;
    }
    f
}

/// A fresh KB scaling model JSON for the final fits, matching DIALS's
/// serialized KB format (scale and decay each carrying one parameter).
fn kb_scaling_model(k: f64, b: f64, a: f64, b_err: f64) -> serde_json::Value {
    serde_json::json!({
        "__id__": "KB",
        "scale": {
            "n_parameters": 1,
            "parameters": [k],
            "null_parameter_value": 1.0,
        },
        "decay": {
            "n_parameters": 1,
            "parameters": [b],
            "null_parameter_value": 0.0,
        },
        "configuration_parameters": {
            "corrections": ["decay", "scale"],
            "error_model_type": "BasicErrorModel",
            "error_model_parameters": [a, b_err],
        },
    })
}

/// Build the scaled `.expt`: one scaling model per experiment (re-interned
/// crystals/profiles/scaling models with dense global indices), per-pair
/// beams/detectors/goniometers/imagesets/scans, the concatenated history and
/// the new `quicken.scale` line.
fn build_expt(
    lists: &[ExperimentList],
    prepared: &quicken::scaling::Prepared,
    fitted: &[(f64, f64)],
    error_a: f64,
    error_b: f64,
) -> Result<ExperimentList, String> {
    let mut out = ExperimentList::default();
    for list in lists {
        out.history.extend(list.history.iter().cloned());
    }
    append_with_flags(
        &mut out.history,
        "quicken.scale",
        crate::VERSION,
        &["scaled"],
    );

    struct PairOff {
        imageset_off: usize,
        beam_off: usize,
        detector_off: usize,
        goniometer_off: usize,
        scan_off: usize,
    }
    let mut offs = Vec::with_capacity(lists.len());
    for list in lists {
        let off = PairOff {
            imageset_off: out.imagesets.len(),
            beam_off: out.beams.len(),
            detector_off: out.detectors.len(),
            goniometer_off: out.goniometers.len(),
            scan_off: out.scans.len(),
        };
        out.imagesets.extend(list.imagesets.iter().cloned());
        out.beams.extend(list.beams.iter().cloned());
        out.detectors.extend(list.detectors.iter().cloned());
        out.goniometers.extend(list.goniometers.iter().cloned());
        out.scans.extend(list.scans.iter().cloned());
        offs.push(off);
    }

    let mut expt_by_id: HashMap<&str, (usize, usize)> = HashMap::new();
    for (p, list) in lists.iter().enumerate() {
        for (i, e) in list.experiments.iter().enumerate() {
            expt_by_id.insert(e.identifier.as_str(), (p, i));
        }
    }

    for (j, dataset) in prepared.datasets.iter().enumerate() {
        let (p, idx) = expt_by_id
            .get(dataset.identifier.as_str())
            .copied()
            .ok_or_else(|| format!("{}: no input experiment", dataset.identifier))?;
        let list = &lists[p];
        let src = &list.experiments[idx];
        let off = &offs[p];
        let mut exp = src.clone();
        exp.beam = src.beam.map(|i| off.beam_off + i);
        exp.detector = src.detector.map(|i| off.detector_off + i);
        exp.goniometer = src.goniometer.map(|i| off.goniometer_off + i);
        exp.scan = src.scan.map(|i| off.scan_off + i);
        exp.imageset = src.imageset.map(|i| off.imageset_off + i);
        let crystal_idx = src
            .crystal
            .ok_or_else(|| format!("{}: missing crystal", dataset.identifier))?;
        let profile_idx = src
            .profile
            .ok_or_else(|| format!("{}: missing profile", dataset.identifier))?;
        exp.crystal = Some(out.crystals.len());
        out.crystals
            .push(list.crystals.get(crystal_idx).cloned().ok_or_else(|| {
                format!(
                    "{}: crystal index {crystal_idx} out of range",
                    dataset.identifier
                )
            })?);
        exp.profile = Some(out.profiles.len());
        out.profiles
            .push(list.profiles.get(profile_idx).cloned().ok_or_else(|| {
                format!(
                    "{}: profile index {profile_idx} out of range",
                    dataset.identifier
                )
            })?);
        exp.scaling_model = Some(out.scaling_models.len());
        let (k, b) = fitted[j];
        out.scaling_models
            .push(kb_scaling_model(k, b, error_a, error_b));
        out.experiments.push(exp);
    }
    Ok(out)
}

/// Write each combined partial's summed values into its representative row of
/// `part` (the output rows of `flats`, selected from the pair's `input`), as
/// DIALS' `sum_partial_reflections` does: plain sums of `intensity.sum.*` and
/// `partiality` (representative first), and `intensity.prf.*` weighted by
/// (I/σ)², or a zero intensity and summed variance when the weights sum to 0.
fn sum_partials(
    part: &mut ReflectionTable,
    input: &ReflectionTable,
    prepared: &quicken::scaling::Prepared,
    layout: &Layout,
    flats: std::ops::Range<usize>,
) -> Result<(), String> {
    // (output row, [representative, absorbed...] input rows)
    let combined: Vec<(usize, Vec<usize>)> = flats
        .enumerate()
        .filter_map(|(k, f)| {
            let row = layout.obs(prepared, f).source.row;
            let parts = prepared.datasets[layout.dataset_of[f]]
                .combined_partials
                .get(&row)?;
            Some((
                k,
                std::iter::once(row).chain(parts.iter().copied()).collect(),
            ))
        })
        .collect();
    if combined.is_empty() {
        return Ok(());
    }
    let column = |name: &str| match input.get(name) {
        Some(Column::Double(v)) => Ok(Some(v.as_slice())),
        Some(_) => Err(format!("{name}: expected a double column")),
        None => Ok(None),
    };
    let mut patch = |name: &str, values: Vec<(usize, f64)>| -> Result<(), String> {
        let Some(Column::Double(mut out)) = part.remove(name) else {
            return Err(format!("{name}: expected a double column"));
        };
        for (k, v) in values {
            out[k] = v;
        }
        part.insert(name, Column::Double(out))
    };
    for name in [
        "intensity.sum.value",
        "intensity.sum.variance",
        "partiality",
    ] {
        let values = column(name)?.ok_or_else(|| format!("{name}: missing"))?;
        let sums = combined
            .iter()
            .map(|(k, rows)| {
                (
                    *k,
                    rows[1..]
                        .iter()
                        .fold(values[rows[0]], |a, &r| a + values[r]),
                )
            })
            .collect();
        patch(name, sums)?;
    }
    if let (Some(value), Some(variance)) = (
        column("intensity.prf.value")?,
        column("intensity.prf.variance")?,
    ) {
        let (mut values, mut variances) = (Vec::new(), Vec::new());
        for (k, rows) in &combined {
            let weight = |r: usize| value[r] * value[r] / variance[r];
            let w = weight(rows[0]);
            let (mut v, mut var, mut total) = (value[rows[0]] * w, variance[rows[0]] * w, w);
            for &r in &rows[1..] {
                let w = weight(r);
                v += w * value[r];
                var += w * variance[r];
                total += w;
            }
            if total != 0.0 {
                values.push((*k, v / total));
                variances.push((*k, var / total));
            } else {
                let summed = rows[1..]
                    .iter()
                    .fold(variance[rows[0]], |a, &r| a + variance[r]);
                values.push((*k, 0.0));
                variances.push((*k, summed));
            }
        }
        patch("intensity.prf.value", values)?;
        patch("intensity.prf.variance", variances)?;
    }
    Ok(())
}

/// `(dataset, input row)` → `original_index`: the row's position among its
/// experiment's input rows, absorbed partials included (DIALS numbers the
/// rows before combining partials and keeps the numbers after), for the
/// datasets of `flats`.
fn experiment_row_ranks(
    prepared: &quicken::scaling::Prepared,
    layout: &Layout,
    flats: std::ops::Range<usize>,
) -> HashMap<(usize, usize), usize> {
    let mut ranks = HashMap::new();
    let mut previous = None;
    for f in flats {
        let d = layout.dataset_of[f];
        if previous == Some(d) {
            continue;
        }
        previous = Some(d);
        let dataset = &prepared.datasets[d];
        let mut rows: Vec<usize> = dataset.observations.iter().map(|o| o.source.row).collect();
        rows.extend(dataset.combined_partials.values().flatten().copied());
        rows.sort_unstable();
        ranks.extend(rows.into_iter().enumerate().map(|(i, r)| ((d, r), i)));
    }
    ranks
}

/// Write the scaled `.refl`: every input column except [`REWRITTEN_COLUMNS`]
/// verbatim, plus the rewritten ones. Rows are in prepared order (dataset
/// order, then input order), so each input pair's rows are contiguous: the
/// pairs are re-read one at a time and streamed to the file.
///
/// As DIALS' `sum_partial_reflections`, the representative row of a combined
/// partial carries the summed `intensity.sum.*`, the total `partiality` and,
/// when present, the profile-weighted `intensity.prf.*`; the absorbed rows are
/// not written. `original_index` is the row's position among its experiment's
/// input rows, absorbed rows included (DIALS sets it before combining).
#[allow(clippy::too_many_arguments)]
fn write_refl(
    path: &Path,
    refls: &[PathBuf],
    prepared: &quicken::scaling::Prepared,
    layout: &Layout,
    per_dataset_imageset: &[usize],
    fitted: &[(f64, f64)],
    (error_a, error_b): (f64, f64),
    cutoff: f64,
    rotation_var: Option<&[f64]>,
) -> Result<usize, String> {
    let identifiers: BTreeMap<u64, String> = prepared
        .datasets
        .iter()
        .enumerate()
        .map(|(j, d)| (j as u64, d.identifier.clone()))
        .collect();
    let mut writer =
        refl::TableWriter::create(path, layout.total, &identifiers).map_err(|e| e.to_string())?;
    // Each pair's flats: the contiguous run whose observations come from it.
    let mut ranges = Vec::new();
    let mut flat = 0;
    for (pair, refl_path) in refls.iter().enumerate() {
        let first = flat;
        while flat < layout.total && layout.obs(prepared, flat).source.pair == pair {
            flat += 1;
        }
        if flat > first {
            ranges.push((refl_path, first..flat));
        }
    }
    if flat != layout.total {
        return Err("prepared observations are not grouped by input pair".into());
    }
    if let Some(variance) = rotation_var {
        for (path, range) in ranges {
            let reader = refl::TableReader::open(path, |key| {
                !REWRITTEN_COLUMNS.contains(&key) && key != "shoebox"
            })
            .map_err(|e| e.to_string())?;
            let names: Vec<&str> = reader.names().collect();
            let window = reader.aligned_rows(65536);
            let mut start = range.start;
            while start < range.end {
                let dataset = layout.dataset_of[start];
                let d = &prepared.datasets[dataset];
                let mut absorbed: Vec<_> =
                    d.combined_partials.values().flatten().copied().collect();
                absorbed.sort_unstable();
                // A split can straddle any chunk. Only the five additive or
                // weighted columns need random access to absorbed rows.
                let mut partials = ReflectionTable::new();
                if !absorbed.is_empty() {
                    for name in [
                        "intensity.sum.value",
                        "intensity.sum.variance",
                        "intensity.prf.value",
                        "intensity.prf.variance",
                        "partiality",
                    ] {
                        if reader.has(name) {
                            partials.insert(
                                name,
                                reader
                                    .read(name, 0..reader.nrows())
                                    .map_err(|e| e.to_string())?,
                            )?;
                        }
                    }
                }
                let base = start;
                let mut skip = 0;
                while start < range.end && layout.dataset_of[start] == dataset {
                    let first = layout.obs(prepared, start).source.row;
                    // Windows end on multiples of the aligned length.
                    let limit = (first / window + 1) * window;
                    let mut rows = Vec::new();
                    let mut ranks = Vec::new();
                    while start < range.end && layout.dataset_of[start] == dataset {
                        let row = layout.obs(prepared, start).source.row;
                        if row >= limit {
                            break;
                        }
                        while skip < absorbed.len() && absorbed[skip] < row {
                            skip += 1;
                        }
                        ranks.push((start - base + skip) as u64);
                        rows.push(row - first);
                        start += 1;
                    }
                    let flats = start - rows.len()..start;
                    let end = first + rows.last().unwrap() + 1;
                    let mut part = ReflectionTable::new();
                    for &name in &names {
                        let column = reader.read(name, first..end).map_err(|e| e.to_string())?;
                        part.insert(
                            name,
                            if column.len() == rows.len() {
                                column
                            } else {
                                column.select(&rows)
                            },
                        )?;
                    }
                    sum_partials(&mut part, &partials, prepared, layout, flats.clone())?;
                    let part = finish_part(
                        part,
                        prepared,
                        layout,
                        per_dataset_imageset,
                        fitted,
                        (error_a, error_b),
                        cutoff,
                        Some(variance),
                        flats,
                        ranks,
                    )?;
                    writer.append(&part).map_err(|e| e.to_string())?;
                }
            }
        }
        writer.finish().map_err(|e| e.to_string())?;
        return Ok(layout.total);
    }
    // Build a window of pairs' output rows in parallel, and append them in
    // order while the next window is built. The window bounds the decoded
    // input tables held at once.
    let window = rayon::current_num_threads().clamp(1, MAX_PAIRS_IN_FLIGHT);
    let build =
        |chunk: &[(&PathBuf, std::ops::Range<usize>)]| -> Vec<Result<ReflectionTable, String>> {
            chunk
                .par_iter()
                .map(|(refl_path, flats)| {
                    output_part(
                        refl_path,
                        prepared,
                        layout,
                        per_dataset_imageset,
                        fitted,
                        (error_a, error_b),
                        cutoff,
                        flats.clone(),
                    )
                    .map_err(|e| format!("{}: {e}", refl_path.display()))
                })
                .collect()
        };
    let append = |writer: &mut refl::TableWriter,
                  chunk: &[(&PathBuf, std::ops::Range<usize>)],
                  parts: Vec<Result<ReflectionTable, String>>|
     -> Result<(), String> {
        for ((refl_path, _), part) in chunk.iter().zip(parts) {
            writer
                .append(&part?)
                .map_err(|e| format!("{}: {e}", refl_path.display()))?;
        }
        Ok(())
    };
    let chunks: Vec<_> = ranges.chunks(window).collect();
    if let Some((first, rest)) = chunks.split_first() {
        let mut current = (*first, build(first));
        for &next in rest {
            let (appended, built) = rayon::join(
                || append(&mut writer, current.0, std::mem::take(&mut current.1)),
                || build(next),
            );
            appended?;
            current = (next, built);
        }
        append(&mut writer, current.0, current.1)?;
    }
    writer.finish().map_err(|e| e.to_string())?;
    Ok(layout.total)
}

/// The output rows of one input pair: its observations `flats`.
#[allow(clippy::too_many_arguments)]
fn output_part(
    refl_path: &Path,
    prepared: &quicken::scaling::Prepared,
    layout: &Layout,
    per_dataset_imageset: &[usize],
    fitted: &[(f64, f64)],
    (error_a, error_b): (f64, f64),
    cutoff: f64,
    flats: std::ops::Range<usize>,
) -> Result<ReflectionTable, String> {
    let input = refl::read_table(refl_path, |name| {
        !REWRITTEN_COLUMNS.contains(&name) && name != "shoebox"
    })
    .map_err(|e| e.to_string())?;
    let rows: Vec<usize> = flats
        .clone()
        .map(|f| layout.obs(prepared, f).source.row)
        .collect();
    let mut part = ReflectionTable::new();
    for (name, column) in input.columns() {
        part.insert(name, column.select(&rows))?;
    }
    sum_partials(&mut part, &input, prepared, layout, flats.clone())?;
    drop(input);
    let experiment_rows = experiment_row_ranks(prepared, layout, flats.clone());

    let ranks = flats
        .clone()
        .map(|f| {
            experiment_rows[&(layout.dataset_of[f], layout.obs(prepared, f).source.row)] as u64
        })
        .collect();
    finish_part(
        part,
        prepared,
        layout,
        per_dataset_imageset,
        fitted,
        (error_a, error_b),
        cutoff,
        None,
        flats,
        ranks,
    )
}

#[allow(clippy::too_many_arguments)]
fn finish_part(
    mut part: ReflectionTable,
    prepared: &quicken::scaling::Prepared,
    layout: &Layout,
    per_dataset_imageset: &[usize],
    fitted: &[(f64, f64)],
    (error_a, error_b): (f64, f64),
    cutoff: f64,
    rotation_var: Option<&[f64]>,
    flats: std::ops::Range<usize>,
    original_index: Vec<u64>,
) -> Result<ReflectionTable, String> {
    let n = flats.len();
    let scale_var = rotation_var.map_or_else(|| vec![0.; n], |v| v[flats.clone()].to_vec());
    let mut variances = Vec::with_capacity(n);
    let mut intensities = Vec::with_capacity(n);
    let mut id = Vec::with_capacity(n);
    let mut imageset_id = Vec::with_capacity(n);

    let mut inverse_scale = Vec::with_capacity(n);
    let mut flags_v = Vec::with_capacity(n);
    let mut next = layout.suitable.partition_point(|&i| i < flats.start);
    for f in flats {
        let dataset = layout.dataset_of[f];
        let obs = layout.obs(prepared, f);
        let prep_excluded =
            obs.flags & (flags::USER_EXCLUDED_IN_SCALING | flags::EXCLUDED_FOR_SCALING) != 0;
        let isf = if prep_excluded || rotation_var.is_some() {
            obs.inverse_scale
        } else {
            kb_scale(obs.d, fitted[dataset])
        };
        variances.push(obs.variance);
        intensities.push(obs.intensity);
        id.push(dataset as i32);
        imageset_id.push(per_dataset_imageset[dataset] as i32);

        inverse_scale.push(isf);
        // DIALS marks rows SCALED before applying the automatic resolution
        // cut. A later USER_EXCLUDED flag leaves that original bit intact.
        let suitable = layout.suitable.get(next) == Some(&f);
        next += usize::from(suitable);
        let mut output_flags = scaled_flags(obs.flags, suitable, obs.outlier, isf, cutoff);
        if rotation_var.is_some() && suitable && !obs.outlier && isf >= cutoff {
            output_flags |= flags::SCALED;
        }
        flags_v.push(output_flags);
    }
    let adjusted = error_model::output_adjusted_variance(
        error_a,
        error_b,
        &variances,
        &intensities,
        &scale_var,
        &inverse_scale,
        usize::from(rotation_var.is_some()),
    );
    part.insert("flags", Column::SizeT(flags_v))?;
    part.insert("id", Column::Int(id))?;
    part.insert("imageset_id", Column::Int(imageset_id))?;
    part.insert("original_index", Column::SizeT(original_index))?;
    part.insert("inverse_scale_factor", Column::Double(inverse_scale))?;
    part.insert("inverse_scale_factor_variance", Column::Double(scale_var))?;
    part.insert("intensity.scale.value", Column::Double(intensities))?;
    part.insert("intensity.scale.variance", Column::Double(adjusted))?;
    Ok(part)
}

/// The most input pairs whose output rows are built at once while writing.
const MAX_PAIRS_IN_FLIGHT: usize = 8;

/// The `quicken scale` command.
pub fn run(params: &Params, inputs: &[PathBuf], nproc: Option<usize>) -> CommandResult {
    let nproc = nproc.or(match params.nproc {
        Some(Auto::Value(n)) => Some(n),
        _ => None,
    });
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(nproc.unwrap_or(0))
        .build()
        .map_err(|e| e.to_string())?;
    pool.install(|| run_in_pool(params, inputs))
}

fn run_rotation(
    params: &Params,
    lists: &[ExperimentList],
    pairs: &[(PathBuf, PathBuf)],
    started: std::time::Instant,
    mut tally: Tally,
) -> CommandResult {
    let refls: Vec<PathBuf> = pairs.iter().map(|(_, refl)| refl.clone()).collect();
    let refls = refls.as_slice();
    use quicken::scaling::rotation::{input, pipeline};
    if params.model != "automatic" {
        return Err("rotation data require automatic model selection".into());
    }
    if params.scaling_options.reference.is_some() {
        return Err("reference scaling is unsupported for rotation sweeps".into());
    }
    if params.anomalous || !params.output.checkpoints.is_empty() {
        return Err(
            "rotation scaling does not support anomalous refinement or stills checkpoints".into(),
        );
    }
    let (auto, cut) = match params.d_min {
        None => (false, None),
        Some(Auto::Auto) => (true, None),
        Some(Auto::Value(d)) => (false, Some(d)),
    };
    let (mut data, sweeps) = input::prepare(lists, refls)?;
    // A fixed d_min excludes the rows beyond it before scaling, as dials.scale's
    // prepare_input does: they are neither fitted nor used for outliers or the error
    // model. Like DIALS, d comes from the Miller index and the best cell (the median
    // of the experiments' cells, recalculated ones first), not from the d column.
    if let Some(d_min) = cut {
        let mut cells = Vec::new();
        for (expt, _) in pairs {
            cells.extend(quicken::merging::crystals::read(expt)?.cells);
        }
        let best = quicken::merging::cell::Cell::new(quicken::merging::cell::median_cell(&cells))?;
        let mut n = 0;
        for o in data.datasets.iter_mut().flat_map(|d| &mut d.observations) {
            if best.d(o.hkl) < d_min {
                o.flags |= flags::USER_EXCLUDED_IN_SCALING;
                o.selected = false;
                n += 1;
            }
        }
        info!("Excluded {n} observations beyond d_min {d_min} Å");
    }
    let layout = Layout::new(&data);
    tally.stage("prepare");
    info!(
        "Rotation scaling: {} sweeps, {} suitable observations",
        sweeps.len(),
        layout.suitable.len()
    );
    let result = pipeline::scale(
        &mut data,
        &sweeps,
        &layout,
        auto,
        params.reflection_selection.best_unit_cell.as_deref(),
        &mut |name| tally.stage(name),
    )?;
    drop(sweeps);
    let [a, b] = result.error;
    info!(
        "Imid {}, error model a={a} b={b}, resolution {:?}",
        result.imid, result.limit
    );
    let fitted = vec![(1., 0.); data.datasets.len()];
    let mut out = build_expt(lists, &data, &fitted, a, b)?;
    out.scaling_models = result.models;
    let imagesets: Vec<_> = out
        .experiments
        .iter()
        .enumerate()
        .map(|(i, e)| e.imageset.unwrap_or(i))
        .collect();
    write_refl(
        Path::new(&params.output.reflections),
        refls,
        &data,
        &layout,
        &imagesets,
        &fitted,
        (a, b),
        SMALL_SCALE_CUTOFF,
        Some(&result.variances),
    )?;
    let file = std::fs::File::create(&params.output.experiments).map_err(|e| e.to_string())?;
    dx2rs::serialize::to_writer(&out, file).map_err(|e| e.to_string())?;
    tally.stage("write-outputs");
    write_timing(
        &params.output.timing,
        started,
        &tally,
        pairs,
        scale_timing::Data {
            n_input_pairs: pairs.len(),
            n_datasets: data.datasets.len(),
            n_observations: data.datasets.iter().map(|d| d.observations.len()).sum(),
        },
    )
}

fn run_in_pool(params: &Params, inputs: &[PathBuf]) -> CommandResult {
    let started = std::time::Instant::now();
    let timing_file = &params.output.timing;
    let mut tally = Tally::new(!timing_file.is_empty());
    validate(params)?;
    let reference = params.scaling_options.reference.as_deref().map(Path::new);
    let pairs = load_pairs(inputs)?;

    let lists: Vec<ExperimentList> = pairs
        .iter()
        .map(|(expt, _)| {
            dx2rs::serialize::read(expt).map_err(|e| format!("{}: {e}", expt.display()))
        })
        .collect::<Result<_, _>>()?;
    tally.stage("load");
    let refls: Vec<PathBuf> = pairs.iter().map(|(_, refl)| refl.clone()).collect();
    let rotation = lists
        .iter()
        .flat_map(|list| {
            list.experiments.iter().map(move |e| {
                e.scan
                    .and_then(|i| list.scans.get(i))
                    .is_some_and(|s| s.oscillation_width() != 0.)
            })
        })
        .filter(|&v| v)
        .count();
    if rotation > 0 {
        if rotation != lists.iter().map(ExperimentList::len).sum::<usize>() {
            return Err("cannot mix stills and rotation sweeps".into());
        }
        return run_rotation(params, &lists, &pairs, started, tally);
    }
    if params.d_min.is_some() {
        return Err("d_min is only supported for rotation sweeps".into());
    }
    let mut prepared = match reference {
        None => quicken::scaling::prepare(&lists, &refls)?,
        Some(_) => quicken::scaling::prepare_for_reference(&lists, &refls)?,
    };
    let n_datasets = prepared.datasets.len();
    let total: usize = prepared.datasets.iter().map(|d| d.observations.len()).sum();
    info!(
        "Scale: {} input pair(s), {} crystal(s), {total} observations",
        pairs.len(),
        n_datasets
    );
    if !prepared.dropped.is_empty() {
        warn!(
            "dropped {} crystal(s): {}",
            prepared.dropped.len(),
            prepared.dropped.join(", ")
        );
    }

    tally.stage("prepare");

    let reference_target = match reference {
        None => None,
        Some(path) => {
            // DIALS: the mean beam wavelength over the experiments, and the
            // smallest d in the data (no cut_data.d_min in quicken).
            let wavelengths: Vec<f64> = lists
                .iter()
                .flat_map(|list| {
                    list.experiments
                        .iter()
                        .filter_map(|e| e.beam.map(|b| list.beams[b].wavelength))
                })
                .collect();
            let model = quicken::reference::ModelOptions {
                wavelength: quicken::reference::mean_wavelength(&wavelengths),
                d_min: prepared.min_d.ok_or("no reflections to scale")?,
                k_sol: params.scaling_options.reference_model.k_sol,
                b_sol: params.scaling_options.reference_model.b_sol,
            };
            if path.extension().is_some_and(|e| e == "pdb") {
                info!(
                    "Scale: computing model intensities to d_min {} at wavelength {}",
                    model.d_min, model.wavelength
                );
            }
            let table = quicken::reference::reference_table(path, params.anomalous, &model)?;
            info!(
                "Scale: {} reference intensities from {}",
                table.len(),
                path.display()
            );
            let target = pipeline::Target::build(
                &table,
                &prepared.space_group_hall_symbol,
                params.anomalous,
            )?;
            let cutoff = pipeline::reference_small_scale_cutoff(&table, &prepared);
            if !params.output.checkpoints.is_empty() {
                checkpoint::write_reference(Path::new(&params.output.checkpoints), &table, &model)?;
            }
            tally.stage("reference");
            Some((target, cutoff))
        }
    };
    let cutoff = reference_target
        .as_ref()
        .map_or(SMALL_SCALE_CUTOFF, |r| r.1);

    let settings = pipeline::Settings {
        anomalous: params.anomalous,
        ih_blocks: match params.scaling_options.nproc {
            Some(Auto::Value(n)) => n,
            _ if reference.is_some() => REFERENCE_IH_BLOCKS,
            _ => JOINT_IH_BLOCKS,
        },
        zmax: params.scaling_options.outlier_zmax,
        emax: params.scaling_options.emax,
        error_model: pipeline::ErrorModelSettings {
            min_partiality: params.reflection_selection.min_partiality,
            n_bins: params.weighting.error_model.basic.n_bins,
            min_isigma: params.weighting.error_model.basic.stills.min_isigma,
            min_multiplicity: params.weighting.error_model.basic.stills.min_multiplicity,
            min_ih: params.weighting.error_model.basic.min_ih,
        },
        cold_start: match params.cold_start_mode.as_str() {
            "dataset" => pipeline::ColdStart::Dataset,
            "joint" => pipeline::ColdStart::Joint,
            _ => unreachable!("validate() rejects unknown cold_start_mode values"),
        },
    };
    let checkpoints = &params.output.checkpoints;
    let mut trace = (!checkpoints.is_empty()).then(pipeline::Trace::default);
    let scaled = match &reference_target {
        None => pipeline::scale(&mut prepared, &settings, trace.as_mut(), &mut |name| {
            tally.stage(name)
        })?,
        Some((target, _)) => pipeline::scale_against_reference(
            &mut prepared,
            &settings,
            target,
            trace.as_mut(),
            &mut |name| tally.stage(name),
        )?,
    };
    if let Some(trace) = &trace {
        checkpoint::write(
            Path::new(checkpoints),
            &prepared,
            trace,
            reference_target.as_ref().map(|r| r.1),
        )?;
        info!("Scale: wrote checkpoints to {checkpoints}");
    }
    let mut fitted3 = scaled.fitted;
    // Crystals removed during scaling leave the output, as DIALS removes them.
    for &j in scaled.removed.iter().rev() {
        let dataset = prepared.datasets.remove(j);
        fitted3.remove(j);
        warn!(
            "removed {} during scaling: no reflections left",
            dataset.identifier
        );
        prepared.dropped.push(dataset.identifier);
    }
    let n_datasets = prepared.datasets.len();
    let layout = Layout::new(&prepared);
    let (af, bf) = scaled.error_model;

    // The output .refl.
    let mut pair_iset_start = vec![0usize; lists.len()];
    {
        let mut n = 0usize;
        for (p, list) in lists.iter().enumerate() {
            pair_iset_start[p] = n;
            n += list.imagesets.len();
        }
    }
    let mut expt_by_id: HashMap<&str, (usize, usize)> = HashMap::new();
    for (p, list) in lists.iter().enumerate() {
        for (i, e) in list.experiments.iter().enumerate() {
            expt_by_id.insert(e.identifier.as_str(), (p, i));
        }
    }
    let mut per_dataset_imageset = Vec::with_capacity(n_datasets);
    for dataset in &prepared.datasets {
        let (p, idx) = expt_by_id
            .get(dataset.identifier.as_str())
            .copied()
            .ok_or_else(|| format!("{}: no input experiment", dataset.identifier))?;
        let src = &lists[p].experiments[idx];
        let iset = src
            .imageset
            .ok_or_else(|| format!("{}: missing imageset", dataset.identifier))?;
        per_dataset_imageset.push(pair_iset_start[p] + iset);
    }

    let out_expt = build_expt(&lists, &prepared, &fitted3, af, bf)?;

    // Warning: rows re-excluded for scaling that were not already bad.
    let mut newly_excluded = 0usize;
    for flat in 0..layout.total {
        let obs = layout.obs(&prepared, flat);
        let prep_excluded =
            obs.flags & (flags::USER_EXCLUDED_IN_SCALING | flags::EXCLUDED_FOR_SCALING) != 0;
        if !prep_excluded && !(obs.suitable() && obs.outlier) {
            let isf = kb_scale(obs.d, fitted3[layout.dataset_of[flat]]);
            if isf < cutoff {
                newly_excluded += 1;
            }
        }
    }
    if newly_excluded > 0 {
        warn!("{newly_excluded} row(s) excluded for scaling below inverse_scale_factor {cutoff}");
    }
    tally.stage("output-build");

    let out_refl_path = PathBuf::from(&params.output.reflections);
    let out_expt_path = PathBuf::from(&params.output.experiments);
    let n_rows = write_refl(
        &out_refl_path,
        &refls,
        &prepared,
        &layout,
        &per_dataset_imageset,
        &fitted3,
        (af, bf),
        cutoff,
        None,
    )
    .map_err(|e| format!("{}: {e}", out_refl_path.display()))?;
    let file = std::fs::File::create(&out_expt_path)
        .map_err(|e| format!("{}: {e}", out_expt_path.display()))?;
    dx2rs::serialize::to_writer(&out_expt, file)
        .map_err(|e| format!("{}: {e}", out_expt_path.display()))?;

    tally.stage("write-outputs");
    info!(
        "Scale: wrote {} ({} rows) and {} ({} experiments) in {:?}",
        params.output.reflections,
        n_rows,
        params.output.experiments,
        out_expt.experiments.len(),
        started.elapsed()
    );

    write_timing(
        timing_file,
        started,
        &tally,
        &pairs,
        scale_timing::Data {
            n_input_pairs: pairs.len(),
            n_datasets,
            n_observations: total,
        },
    )?;
    Ok(())
}

/// Writes the `output.timing` report when it is requested.
fn write_timing(
    timing_file: &str,
    started: std::time::Instant,
    tally: &Tally,
    pairs: &[(PathBuf, PathBuf)],
    data: scale_timing::Data,
) -> CommandResult {
    if timing_file.is_empty() {
        return Ok(());
    }
    let results = TimingResults {
        schema_id: scale_timing::SCHEMA_ID,
        schema: scale_timing::SCHEMA_VERSION,
        timestamp: dx2rs::serialize::history::iso8601(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs() as i64),
        ),
        command: "quicken",
        source: pairs
            .iter()
            .map(|(e, r)| format!("{}/{}", e.display(), r.display()))
            .collect::<Vec<_>>()
            .join(", "),
        machine: machine::machine(),
        build: machine::build(),
        simd: quicken_accel::level().name().into(),
        data,
        wall_seconds: started.elapsed().as_secs_f64(),
        peak_rss_mb: machine::peak_rss_mb(),
        stages: tally.stages(),
    };
    let text = serde_json::to_string_pretty(&results).map_err(|e| format!("timing JSON: {e}"))?;
    std::fs::write(timing_file, text + "\n").map_err(|e| format!("{timing_file}: {e}"))?;
    info!("Scale: wrote timing report {timing_file}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::scale::Params;

    fn default_params() -> Params {
        let r = crate::params::scale::MASTER.resolve(&[], &[]).unwrap();
        Params::from_value(&r.value).unwrap()
    }

    fn path(s: &str) -> PathBuf {
        PathBuf::from(s)
    }

    #[test]
    fn loader_alternating_pairs() {
        let inputs = vec![
            path("a.expt"),
            path("a.refl"),
            path("b.expt"),
            path("b.refl"),
        ];
        let pairs = load_pairs(&inputs).unwrap();
        assert_eq!(
            pairs,
            vec![
                (path("a.expt"), path("a.refl")),
                (path("b.expt"), path("b.refl"))
            ]
        );
    }

    #[test]
    fn loader_requires_even_number_of_inputs() {
        let e = load_pairs(&[path("a.expt"), path("a.refl"), path("b.expt")]).unwrap_err();
        assert!(e.contains("even number"), "{e}");
    }

    #[test]
    fn loader_requires_expt_then_refl() {
        let e = load_pairs(&[path("a.refl"), path("a.expt")]).unwrap_err();
        assert!(e.contains("expected a .expt file"), "{e}");
        let e = load_pairs(&[path("a.expt"), path("a.expt")]).unwrap_err();
        assert!(e.contains("expected a .refl file"), "{e}");
        let e = load_pairs(&[
            path("a.expt"),
            path("a.expt"),
            path("b.expt"),
            path("b.refl"),
        ])
        .unwrap_err();
        assert!(e.contains("expected a .refl file"), "{e}");
    }

    #[test]
    fn loader_rejects_empty_inputs() {
        let e = load_pairs(&[]).unwrap_err();
        assert!(e.contains("at least one"), "{e}");
    }

    #[test]
    fn validation_accepts_defaults() {
        validate(&default_params()).unwrap();
    }

    #[test]
    fn validation_accepts_joint_cold_start_mode() {
        let mut p = default_params();
        p.cold_start_mode = "joint".into();
        validate(&p).unwrap();
    }

    #[test]
    fn validation_rejects_unsupported_model() {
        let mut p = default_params();
        p.model = "DRAGON".into();
        let e = validate(&p).unwrap_err();
        assert!(e.contains("KB scaling model"), "{e}");
    }

    #[test]
    fn validation_rejects_unsupported_options() {
        type Mutate = fn(&mut Params);
        let cases: Vec<(&str, Mutate)> = vec![
            ("method", |p| {
                p.reflection_selection.method = "d_range".into()
            }),
            ("intensity_choice", |p| {
                p.reflection_selection.intensity_choice = "combine".into()
            }),
            ("e2_range", |p| p.reflection_selection.e2_range = [0.5, 4.0]),
            ("isigma_range", |p| {
                p.reflection_selection.isigma_range = [3.0, 0.0]
            }),
            ("min_partiality", |p| {
                p.reflection_selection.min_partiality = 0.5
            }),
            ("analytical_correction", |p| {
                p.kb.analytical_correction = true
            }),
            ("overwrite_existing_models", |p| {
                p.overwrite_existing_models = true
            }),
            ("weighting_scheme", |p| {
                p.weighting.weighting_scheme = "invscale".into()
            }),
            ("error_model", |p| {
                p.weighting.error_model.error_model = "binned".into()
            }),
            ("grouping", |p| {
                p.weighting.error_model.grouping = "pair".into()
            }),
            ("minimisation", |p| {
                p.weighting.error_model.basic.minimisation = "joint".into()
            }),
            ("fixed_a", |p| p.weighting.error_model.basic.a = Some(1.5)),
            ("fixed_b", |p| p.weighting.error_model.basic.b = Some(0.03)),
            ("min_isigma", |p| {
                p.weighting.error_model.basic.stills.min_isigma = 3.0
            }),
            ("min_multiplicity", |p| {
                p.weighting.error_model.basic.stills.min_multiplicity = 8
            }),
            ("min_ih", |p| p.weighting.error_model.basic.min_ih = 50.0),
            ("n_bins", |p| p.weighting.error_model.basic.n_bins = 20),
            ("reset_error_model", |p| {
                p.weighting.error_model.reset_error_model = false
            }),
            ("partiality_cutoff", |p| p.cut_data.partiality_cutoff = 0.5),
            ("min_isigi", |p| p.cut_data.min_isigi = 0.0),
            ("small_scale_cutoff", |p| {
                p.cut_data.small_scale_cutoff = Some(Auto::Value(0.5))
            }),
            ("full_matrix", |p| p.scaling_options.full_matrix = true),
            ("outlier_rejection", |p| {
                p.scaling_options.outlier_rejection = "extreme".into()
            }),
            ("cold_start_mode", |p| p.cold_start_mode = "bogus".into()),
        ];
        for (name, mutate) in cases {
            let mut p = default_params();
            mutate(&mut p);
            let e = validate(&p).unwrap_err();
            assert!(!e.is_empty(), "{name}: expected rejection");
        }
    }

    #[test]
    fn scaled_flags_set_scaled_on_unbad() {
        let is = flags::INTEGRATED_SUM;
        let f = scaled_flags(is, true, false, 1.0, SMALL_SCALE_CUTOFF);
        assert_eq!(f & flags::SCALED, flags::SCALED);
        assert_eq!(f & flags::OUTLIER_IN_SCALING, 0);
    }

    #[test]
    fn scaled_flags_set_outlier_and_unset_scaled() {
        let is = flags::INTEGRATED_SUM;
        let f = scaled_flags(is, true, true, 1.0, SMALL_SCALE_CUTOFF);
        assert_eq!(f & flags::OUTLIER_IN_SCALING, flags::OUTLIER_IN_SCALING);
        assert_eq!(f & flags::SCALED, 0);
    }

    #[test]
    fn scaled_flags_excludes_and_keeps_scaled_bit_off() {
        // isf below the cutoff → EXCLUDED_FOR_SCALING, no SCALED.
        let is = flags::INTEGRATED_SUM;
        let f = scaled_flags(is, true, false, 0.0001, SMALL_SCALE_CUTOFF);
        assert_eq!(f & flags::EXCLUDED_FOR_SCALING, flags::EXCLUDED_FOR_SCALING);
        assert_eq!(f & flags::SCALED, 0);
        // An already-excluded row keeps its EX bit and gets no SCALED.
        let f = scaled_flags(
            is | flags::EXCLUDED_FOR_SCALING,
            false,
            false,
            1.0,
            SMALL_SCALE_CUTOFF,
        );
        assert_eq!(f & flags::EXCLUDED_FOR_SCALING, flags::EXCLUDED_FOR_SCALING);
        assert_eq!(f & flags::SCALED, 0);
    }
}
