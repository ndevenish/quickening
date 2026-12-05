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

/// The `cut_data.min_isigi` quicken implements (the dials.ssx_scale default).
const DEFAULT_MIN_ISINGI: f64 = -5.0;

/// Columns kept verbatim from the input reflection table. flags, id and
/// imageset_id are rewritten (not kept); anything not in this list is
/// dropped, matching `clean_reflection_table`'s deletion of everything not in
/// `_initial_keys`.
const KEEP_COLUMNS: &[&str] = &[
    "background.mean",
    "background.sum.value",
    "background.sum.variance",
    "bbox",
    "d",
    "entering",
    "intensity.sum.value",
    "intensity.sum.variance",
    "lp",
    "miller_index",
    "panel",
    "parity_pair",
    "parity_source_row",
    "partiality",
    "partiality.inv.variance",
    "qe",
    "s1",
    "s2",
    "xyzcal.mm",
    "xyzcal.px",
    "xyzobs.mm.value",
    "xyzobs.mm.variance",
    "xyzobs.px.value",
    "xyzobs.px.variance",
];

/// Columns whose input values are replaced by the output's rewritten values.
const REWRITTEN_COLUMNS: &[&str] = &["flags", "id", "imageset_id"];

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
    if params.model != "KB" {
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
fn scaled_flags(obs_flags: u64, suitable: bool, outlier: bool, isf: f64) -> u64 {
    let mut f = obs_flags & !flags::OUTLIER_IN_SCALING;
    if suitable && outlier {
        f |= flags::OUTLIER_IN_SCALING;
    }
    if isf < SMALL_SCALE_CUTOFF {
        f |= flags::EXCLUDED_FOR_SCALING;
    }
    f &= !flags::SCALED;
    if f & BAD_FOR_SCALING == 0 {
        f |= flags::SCALED;
    }
    f
}

/// A type-erased cell for the verbatim columns (the source table's column
/// type is recovered from the first cell).
#[derive(Clone, Debug)]
enum Cell {
    Int(i32),
    U64(u64),
    F64(f64),
    V3([f64; 3]),
    I6([i32; 6]),
    Miller([i32; 3]),
    Bool(bool),
}

fn cell_of(col: &Column, row: usize) -> Cell {
    match col {
        Column::Int(v) => Cell::Int(v[row]),
        Column::SizeT(v) => Cell::U64(v[row]),
        Column::Double(v) => Cell::F64(v[row]),
        Column::Vec3Double(v) => Cell::V3(v[row]),
        Column::Int6(v) => Cell::I6(v[row]),
        Column::MillerIndex(v) => Cell::Miller(v[row]),
        Column::Bool(v) => Cell::Bool(v[row]),
        Column::Shoebox(_) => panic!("unsupported column type: Shoebox"),
    }
}

fn cells_to_column(cells: Vec<Cell>) -> Result<Column, String> {
    let column = match cells.first() {
        Some(Cell::Int(_)) => Column::Int(
            cells
                .into_iter()
                .map(|c| match c {
                    Cell::Int(v) => v,
                    _ => unreachable!(),
                })
                .collect(),
        ),
        Some(Cell::U64(_)) => Column::SizeT(
            cells
                .into_iter()
                .map(|c| match c {
                    Cell::U64(v) => v,
                    _ => unreachable!(),
                })
                .collect(),
        ),
        Some(Cell::F64(_)) => Column::Double(
            cells
                .into_iter()
                .map(|c| match c {
                    Cell::F64(v) => v,
                    _ => unreachable!(),
                })
                .collect(),
        ),
        Some(Cell::V3(_)) => Column::Vec3Double(
            cells
                .into_iter()
                .map(|c| match c {
                    Cell::V3(v) => v,
                    _ => unreachable!(),
                })
                .collect(),
        ),
        Some(Cell::I6(_)) => Column::Int6(
            cells
                .into_iter()
                .map(|c| match c {
                    Cell::I6(v) => v,
                    _ => unreachable!(),
                })
                .collect(),
        ),
        Some(Cell::Miller(_)) => Column::MillerIndex(
            cells
                .into_iter()
                .map(|c| match c {
                    Cell::Miller(v) => v,
                    _ => unreachable!(),
                })
                .collect(),
        ),
        Some(Cell::Bool(_)) => Column::Bool(
            cells
                .into_iter()
                .map(|c| match c {
                    Cell::Bool(v) => v,
                    _ => unreachable!(),
                })
                .collect(),
        ),
        None => Column::Double(Vec::new()),
    };
    Ok(column)
}

/// Copy one verbatim column across every dataset's observations. `Ok(None)` if
/// no input table has the column; an error if a single pair is missing it.
fn collect_verbatim(
    tables: &[ReflectionTable],
    name: &str,
    prepared: &quicken::scaling::Prepared,
    layout: &Layout,
) -> Result<Option<Vec<Cell>>, String> {
    if !tables.iter().any(|t| t.get(name).is_some()) {
        return Ok(None);
    }
    let mut cells = Vec::with_capacity(layout.total);
    for flat in 0..layout.total {
        let obs = layout.obs(prepared, flat);
        let (pair, row) = (obs.source.pair, obs.source.row);
        let col = tables[pair]
            .get(name)
            .ok_or_else(|| format!("{name:?} is missing from pair {pair}'s reflection table"))?;
        cells.push(cell_of(col, row));
    }
    Ok(Some(cells))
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

/// Build the scaled `.refl` table: input columns preserved verbatim (flags,
/// id and imageset_id rewritten) plus the five output columns. Row order is
/// the prepared order (dataset order, then input order); `original_index` is
/// the dense per-experiment 0-based position.
fn build_refl(
    tables: &[ReflectionTable],
    prepared: &quicken::scaling::Prepared,
    layout: &Layout,
    per_dataset_imageset: &[usize],
    fitted: &[(f64, f64)],
    error_a: f64,
    error_b: f64,
) -> Result<ReflectionTable, String> {
    let mut table = ReflectionTable::new();

    // Verbatim columns.
    for &name in KEEP_COLUMNS {
        if REWRITTEN_COLUMNS.contains(&name) {
            continue;
        }
        if let Some(cells) = collect_verbatim(tables, name, prepared, layout)? {
            let col = cells_to_column(cells)?;
            table.insert(name, col)?;
        }
    }

    let total = layout.total;
    let n_datasets = prepared.datasets.len();

    let variances: Vec<f64> = (0..total)
        .map(|flat| layout.obs(prepared, flat).variance)
        .collect();
    let intensities: Vec<f64> = (0..total)
        .map(|flat| layout.obs(prepared, flat).intensity)
        .collect();
    let adjusted = error_model::output_adjusted_variance(
        error_a,
        error_b,
        &variances,
        &intensities,
        &[],
        &[],
        0,
    );

    let mut id: Vec<i32> = Vec::with_capacity(total);
    let mut imageset_id: Vec<i32> = Vec::with_capacity(total);
    let mut original_index: Vec<u64> = Vec::with_capacity(total);
    let mut scaled_value: Vec<f64> = Vec::with_capacity(total);
    let mut scaled_variance: Vec<f64> = Vec::with_capacity(total);
    let mut inverse_scale: Vec<f64> = Vec::with_capacity(total);
    let mut inverse_scale_variance: Vec<f64> = Vec::with_capacity(total);
    let mut flags_v: Vec<u64> = Vec::with_capacity(total);

    let mut identifiers = BTreeMap::new();
    let mut pos_in_dataset = vec![0usize; n_datasets];
    for flat in 0..total {
        let dataset_idx = layout.dataset_of[flat];
        let obs = layout.obs(prepared, flat);
        let dataset = &prepared.datasets[dataset_idx];
        let prep_excluded =
            obs.flags & (flags::USER_EXCLUDED_IN_SCALING | flags::EXCLUDED_FOR_SCALING) != 0;
        let isf = if prep_excluded {
            obs.inverse_scale
        } else {
            kb_scale(obs.d, fitted[dataset_idx])
        };
        let f = scaled_flags(obs.flags, obs.suitable(), obs.outlier, isf);
        id.push(dataset_idx as i32);
        imageset_id.push(per_dataset_imageset[dataset_idx] as i32);
        original_index.push(pos_in_dataset[dataset_idx] as u64);
        pos_in_dataset[dataset_idx] += 1;
        scaled_value.push(obs.intensity);
        scaled_variance.push(adjusted[flat]);
        inverse_scale.push(isf);
        inverse_scale_variance.push(0.0);
        flags_v.push(f);
        let _ = identifiers
            .entry(dataset_idx as u64)
            .or_insert_with(|| dataset.identifier.clone());
    }

    table.insert("flags", Column::SizeT(flags_v))?;
    table.insert("id", Column::Int(id))?;
    table.insert("imageset_id", Column::Int(imageset_id))?;
    table.insert("original_index", Column::SizeT(original_index))?;
    table.insert("inverse_scale_factor", Column::Double(inverse_scale))?;
    table.insert(
        "inverse_scale_factor_variance",
        Column::Double(inverse_scale_variance),
    )?;
    table.insert("intensity.scale.value", Column::Double(scaled_value))?;
    table.insert("intensity.scale.variance", Column::Double(scaled_variance))?;
    table.identifiers = identifiers;

    Ok(table)
}

/// The `quicken scale` command.
pub fn run(params: &Params, inputs: &[PathBuf]) -> CommandResult {
    let started = std::time::Instant::now();
    let timing_file = &params.output.timing;
    let mut tally = Tally::new(!timing_file.is_empty());
    validate(params)?;
    let pairs = load_pairs(inputs)?;

    let lists: Vec<ExperimentList> = pairs
        .iter()
        .map(|(expt, _)| {
            dx2rs::serialize::read(expt).map_err(|e| format!("{}: {e}", expt.display()))
        })
        .collect::<Result<_, _>>()?;
    let refl_tables: Vec<ReflectionTable> = pairs
        .iter()
        .map(|(_, refl)| {
            let mut tables = refl::read(refl).map_err(|e| format!("{}: {e}", refl.display()))?;
            if tables.len() != 1 {
                return Err(format!("{}: expected one reflection table", refl.display()));
            }
            Ok(tables.pop().unwrap())
        })
        .collect::<Result<_, _>>()?;

    tally.stage("load");
    let mut prepared = quicken::scaling::prepare_pairs(&pairs)?;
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

    let layout = Layout::new(&prepared);
    tally.stage("prepare");

    let settings = pipeline::Settings {
        anomalous: params.anomalous,
        ih_blocks: params.scaling_options.nproc,
        zmax: params.scaling_options.outlier_zmax,
        emax: params.scaling_options.emax,
        cold_start: match params.cold_start_mode.as_str() {
            "dataset" => pipeline::ColdStart::Dataset,
            "joint" => pipeline::ColdStart::Joint,
            _ => unreachable!("validate() rejects unknown cold_start_mode values"),
        },
    };
    let checkpoints = &params.output.checkpoints;
    let mut trace = (!checkpoints.is_empty()).then(pipeline::Trace::default);
    let scaled = pipeline::scale(&mut prepared, &settings, trace.as_mut(), &mut |name| {
        tally.stage(name)
    })?;
    if let Some(trace) = &trace {
        checkpoint::write(Path::new(checkpoints), &prepared, trace)?;
        info!("Scale: wrote checkpoints to {checkpoints}");
    }
    let fitted3 = scaled.fitted;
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

    let out_table = build_refl(
        &refl_tables,
        &prepared,
        &layout,
        &per_dataset_imageset,
        &fitted3,
        af,
        bf,
    )?;
    let out_expt = build_expt(&lists, &prepared, &fitted3, af, bf)?;

    // Warning: rows re-excluded for scaling that were not already bad.
    let mut newly_excluded = 0usize;
    for flat in 0..layout.total {
        let obs = layout.obs(&prepared, flat);
        let prep_excluded =
            obs.flags & (flags::USER_EXCLUDED_IN_SCALING | flags::EXCLUDED_FOR_SCALING) != 0;
        if !prep_excluded && !(obs.suitable() && obs.outlier) {
            let isf = kb_scale(obs.d, fitted3[layout.dataset_of[flat]]);
            if isf < SMALL_SCALE_CUTOFF {
                newly_excluded += 1;
            }
        }
    }
    if newly_excluded > 0 {
        warn!(
            "{newly_excluded} row(s) excluded for scaling below inverse_scale_factor {SMALL_SCALE_CUTOFF}"
        );
    }
    tally.stage("output-build");

    let out_refl_path = PathBuf::from(&params.output.reflections);
    let out_expt_path = PathBuf::from(&params.output.experiments);
    let n_rows = out_table.nrows();
    refl::write(&out_refl_path, &[out_table])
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

    if !timing_file.is_empty() {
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
            data: scale_timing::Data {
                n_input_pairs: pairs.len(),
                n_datasets,
                n_observations: total,
            },
            wall_seconds: started.elapsed().as_secs_f64(),
            peak_rss_mb: machine::peak_rss_mb(),
            stages: tally.stages(),
        };
        let text =
            serde_json::to_string_pretty(&results).map_err(|e| format!("timing JSON: {e}"))?;
        std::fs::write(timing_file, text + "\n").map_err(|e| format!("{timing_file}: {e}"))?;
        info!("Scale: wrote timing report {timing_file}");
    }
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
        let f = scaled_flags(is, true, false, 1.0);
        assert_eq!(f & flags::SCALED, flags::SCALED);
        assert_eq!(f & flags::OUTLIER_IN_SCALING, 0);
    }

    #[test]
    fn scaled_flags_set_outlier_and_unset_scaled() {
        let is = flags::INTEGRATED_SUM;
        let f = scaled_flags(is, true, true, 1.0);
        assert_eq!(f & flags::OUTLIER_IN_SCALING, flags::OUTLIER_IN_SCALING);
        assert_eq!(f & flags::SCALED, 0);
    }

    #[test]
    fn scaled_flags_excludes_and_keeps_scaled_bit_off() {
        // isf below the cutoff → EXCLUDED_FOR_SCALING, no SCALED.
        let is = flags::INTEGRATED_SUM;
        let f = scaled_flags(is, true, false, 0.0001);
        assert_eq!(f & flags::EXCLUDED_FOR_SCALING, flags::EXCLUDED_FOR_SCALING);
        assert_eq!(f & flags::SCALED, 0);
        // An already-excluded row keeps its EX bit and gets no SCALED.
        let f = scaled_flags(is | flags::EXCLUDED_FOR_SCALING, false, false, 1.0);
        assert_eq!(f & flags::EXCLUDED_FOR_SCALING, flags::EXCLUDED_FOR_SCALING);
        assert_eq!(f & flags::SCALED, 0);
    }
}
