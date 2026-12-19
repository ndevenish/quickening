//! Python-free static refinement. All row indices refer to the original table.
use super::CommandResult;
use dx2rs::{ExperimentKind, ExperimentList};
use phil_rs::Value;
use quicken_index::{
    crystal::{Crystal, RefinedCrystal},
    linalg::*,
    static_fit::{self, Model, NAMES, Observation, Prediction, SLOTS, State},
};
use quicken_reflection::{
    refl,
    table::{Column, ReflectionTable, flags},
};
use rayon::prelude::*;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::Instant,
};
mod params;
mod selection;
pub(crate) use params::{Options, supported_refinement_path, unsupported_path};
pub(crate) use selection::Rows;

fn matrix(flat: [f64; 9]) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| flat[3 * i + j]))
}

fn build(
    list: &ExperimentList,
    id: usize,
    options: &Options,
    columns: &mut BTreeMap<String, usize>,
) -> Result<Model, String> {
    let e = &list.experiments[id];
    let beam = list.beam(e).ok_or("missing beam")?;
    let det = list.detector(e).ok_or("missing detector")?;
    if det.panels.len() != 1 {
        return Err("native static refinement requires one detector panel".into());
    }
    let panel = super::index::detector_geometry(det, beam.s0())?
        .panels
        .remove(0);
    let cid = e.crystal.ok_or("missing crystal")?;
    let raw = &list.crystals[cid];
    let crystal = RefinedCrystal::from_json(raw)?;
    if !crystal.a_at_scan_points.is_empty()
        || !beam.s0_at_scan_points.is_empty()
        || list
            .goniometer(e)
            .is_some_and(|g| !g.setting_rotation_at_scan_points.is_empty())
    {
        return Err("static refinement needs input without scan-point models".into());
    }
    let hall = raw["space_group_hall_symbol"]
        .as_str()
        .ok_or("missing crystal symmetry")?;
    let metric = static_fit::metric_basis(hall)?;
    let still = list.kind(e) == ExperimentKind::Still
        || (options.boolean("refinement.parameterisation.treat_single_image_as_still")
            && list.scan(e).is_some_and(|s| s.num_images() == 1));
    let (axis, fixed, setting) = if still {
        (None, IDENTITY, IDENTITY)
    } else {
        let g = list
            .goniometer(e)
            .ok_or("missing goniometer for rotation scan")?;
        (
            Some(normalize(g.rotation_axis)),
            matrix(g.fixed_rotation),
            matrix(g.setting_rotation),
        )
    };
    let mut map = [None; SLOTS];
    for (range, name, index) in [
        (0..3, "Beam", e.beam),
        (3..9, "Detector", e.detector),
        (9..11, "Goniometer", e.goniometer),
        (11..14, "Crystal", Some(cid)),
        (14..14 + metric.len(), "Crystal", Some(cid)),
    ] {
        if range.start == 9 && still {
            continue;
        }
        let prefix = format!("{name}{}", index.unwrap() + 1);
        for i in options.free(range, &prefix) {
            let count = columns.len();
            map[i] = Some(
                *columns
                    .entry(format!("{prefix}{}", NAMES[i]))
                    .or_insert(count),
            );
        }
    }
    if map[9..11].iter().any(Option::is_some)
        && list.goniometer(e).is_some_and(|g| g.multi_axis.is_some())
    {
        return Err("multi-axis goniometers require goniometer.fix=all".into());
    }
    Ok(Model {
        crystal: crystal.basis,
        metric,
        panel,
        beam: beam.s0(),
        polarization_normal: beam.polarization_normal,
        axis,
        fixed,
        setting,
        columns: map,
    })
}

fn apply(
    list: &mut ExperimentList,
    id: usize,
    model: &Model,
    state: &State,
    cov: &[f64],
    n: usize,
) -> CommandResult {
    let e = &list.experiments[id];
    let free = |range: std::ops::Range<usize>| model.columns[range].iter().any(Option::is_some);
    if free(0..3) {
        let beam = &mut list.beams[e.beam.unwrap()];
        beam.direction = scale(normalize(state.beam), -1.);
        beam.polarization_normal = state.polarization_normal;
        if model.columns[2].is_some() {
            beam.wavelength = 1. / norm(state.beam);
        }
    }
    if free(3..9) {
        let panel = &mut list.detectors[e.detector.unwrap()].panels[0];
        panel.fast_axis = state.panel.fast;
        panel.slow_axis = state.panel.slow;
        panel.origin = state.panel.origin;
    }
    if free(9..11) {
        list.goniometers[e.goniometer.unwrap()].setting_rotation =
            std::array::from_fn(|i| state.setting[i / 3][i % 3]);
    }
    if free(11..20) {
        RefinedCrystal {
            basis: Crystal::from_a_matrix(&state.a).ok_or("invalid refined basis")?,
            a_at_scan_points: Vec::new(),
            b_covariance: state.covariance(cov, n),
        }
        .write_into(&mut list.crystals[e.crystal.unwrap()])?;
    }
    Ok(())
}

fn groups(list: &ExperimentList, separate: bool) -> Vec<Vec<usize>> {
    if !separate {
        return vec![(0..list.len()).collect()];
    }
    let mut sets: Vec<Vec<usize>> = Vec::new();
    let mut owner = BTreeMap::new();
    for (i, e) in list.experiments.iter().enumerate() {
        let mut group = sets.len();
        sets.push(vec![i]);
        for (kind, index) in [e.beam, e.detector, e.goniometer, e.crystal]
            .into_iter()
            .enumerate()
        {
            let Some(index) = index else {
                continue;
            };
            let prev = *owner.entry((kind, index)).or_insert(group);
            if prev != group {
                let from = prev.max(group);
                group = prev.min(group);
                let merged = std::mem::take(&mut sets[from]);
                sets[group].extend(merged);
                for v in owner.values_mut() {
                    if *v == from {
                        *v = group;
                    }
                }
            }
        }
    }
    sets.into_iter().filter(|v| !v.is_empty()).collect()
}

fn selected(table: &ReflectionTable, rows: &[usize]) -> Result<ReflectionTable, String> {
    let mut result = ReflectionTable::new();
    result.identifiers = table.identifiers.clone();
    for (k, c) in table.columns() {
        result.insert(k, c.select(rows))?;
    }
    Ok(result)
}

/// One static fit of a connected set of experiments.
pub(crate) struct Fitted {
    pub observations: usize,
    pub parameters: Vec<String>,
    pub fit: static_fit::ResultFit,
}

impl Fitted {
    /// The final RMSDs (mm, mm, rad).
    pub fn rmsd(&self) -> V3 {
        *self.fit.history.last().unwrap()
    }
}

/// Select observations, fit the experiments `ids` jointly, write the refined
/// models into `list` and, if `predict`, the predictions into `results`.
pub(crate) fn fit_component(
    list: &mut ExperimentList,
    ids: &[usize],
    opt: &Options,
    rows: &Rows,
    results: &mut [Outcome],
    predict: bool,
) -> Result<Fitted, String> {
    let mut names = BTreeMap::new();
    let models = ids
        .iter()
        .map(|&id| build(list, id, opt, &mut names))
        .collect::<Result<Vec<_>, _>>()?;
    let n = names.len();
    if models
        .iter()
        .any(|m| m.axis.is_some() != models[0].axis.is_some())
    {
        return Err("cannot refine a mixture of stills and scans".into());
    }
    let mut obs = Vec::new();
    for (k, (&id, model)) in ids.iter().zip(&models).enumerate() {
        rows.prepare(list, id, k, model, opt, results, &mut obs)?;
    }
    let min = opt.int(
        "refinement.parameterisation.auto_reduction.min_nref_per_parameter",
        5,
    );
    if !opt.boolean("refinement.parameterisation.auto_reduction.ignore") {
        let mut counts = vec![0usize; n];
        let mut per = vec![0; models.len()];
        for o in &obs {
            per[o.model] += 1;
        }
        for (m, count) in models.iter().zip(per) {
            for &i in m.columns.iter().flatten() {
                counts[i] += count;
            }
        }
        if let Some((name, _)) = names.iter().find(|(_, i)| counts[**i] < min) {
            return Err(format!("too few reflections to refine {name}"));
        }
    }
    let frac = opt.number("refinement.target.bin_size_fraction", 0.);
    let mut cutoff = if opt.text("refinement.target.rmsd_cutoff") == Some("absolute") {
        opt.triple("refinement.target.absolute_cutoffs")
            .ok_or("absolute_cutoffs requires three values")?
    } else {
        let [x, y] = models[0].panel.pixel_size;
        let width = list
            .scan(&list.experiments[ids[0]])
            .map_or(0., |s| s.oscillation_width().abs().to_radians());
        scale([x, y, width], frac)
    };
    if models[0].axis.is_none() {
        cutoff[2] = f64::INFINITY;
    }
    let fit = static_fit::fit(
        &models,
        &obs,
        n,
        opt.int("refinement.refinery.max_iterations", 100),
        cutoff,
    )?;
    for (k, &id) in ids.iter().enumerate() {
        let state = &fit.states[k];
        apply(list, id, &models[k], state, &fit.covariance, n)?;
        if predict {
            rows.predict(id, k, state, list, results);
        }
    }
    let mut parameters = vec![String::new(); n];
    for (name, &i) in &names {
        parameters[i] = name.clone();
    }
    Ok(Fitted {
        observations: obs.len(),
        parameters,
        fit,
    })
}

pub fn run(inputs: &[PathBuf], value: &Value, workers: Option<usize>) -> CommandResult {
    let start = Instant::now();
    let opt = Options::new(value);
    opt.validate()?;
    let (ep, rp) = super::index::inputs_of(inputs)?;
    let mut list = dx2rs::serialize::read(ep).map_err(|e| e.to_string())?;
    if list.is_empty() {
        return Err("empty experiment list".into());
    }
    let threads = workers.unwrap_or_else(|| opt.int("refinement.mp.nproc", 1));
    if threads == 0 {
        return Err("nproc must be positive".into());
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| e.to_string())?;
    let mut tables = pool.install(|| refl::read(rp)).map_err(|e| e.to_string())?;
    if tables.len() != 1 {
        return Err("expected one reflection table".into());
    }
    let mut table = tables.remove(0);
    let read_time = start.elapsed();
    let mut log = String::new();
    let mut journal = Vec::new();
    let components = groups(&list, opt.boolean("separate_independent_sets"));
    let rows = Rows::read(&table, &list)?;
    let mut results = vec![
        Outcome {
            status: selection::EXCLUDED,
            ..Outcome::default()
        };
        table.nrows()
    ];
    let fit_cycles = || -> CommandResult {
        for cycle in 0..opt.int("n_static_macrocycles", 1) {
            for ids in &components {
                let fitted = fit_component(&mut list, ids, &opt, &rows, &mut results, true)?;
                let summary = format!(
                    "Static cycle {} experiments {ids:?}: {} observations, {} free parameters, {} steps, RMSDs (mm, mm, rad) {:?}\n",
                    cycle + 1,
                    fitted.observations,
                    fitted.parameters.len(),
                    fitted.fit.history.len() - 1,
                    fitted.rmsd()
                );
                tracing::info!("{}", summary.trim_end());
                log.push_str(&summary);
                log.push_str(&format!(
                    "Free parameters: {}\n",
                    fitted.parameters.join(", ")
                ));
                journal.push(serde_json::json!({"experiments":ids,"rmsd":fitted.fit.history,"objective":fitted.fit.objective,"num_reflections":fitted.observations,"parameters":fitted.parameters}));
            }
        }
        Ok(())
    };
    pool.install(fit_cycles)?;
    let fitted = start.elapsed();
    let keep = rows.write(&mut table, &results)?;
    drop(results);
    if !opt.boolean("output.include_unused_reflections") {
        table = selected(&table, &keep)?;
    } else if components.len() > 1 {
        // DIALS rejoins independent sets without unassigned rows.
        let assigned = components
            .iter()
            .flatten()
            .flat_map(|&id| rows.by_id[id].iter().copied())
            .collect::<Vec<_>>();
        table = selected(&table, &assigned)?;
    }
    if let Some(path) = opt.text("output.experiments") {
        dx2rs::serialize::write(&mut list, Path::new(path), "quicken.refine", crate::VERSION)
            .map_err(|e| e.to_string())?;
    }
    if let Some(path) = opt.text("output.reflections") {
        pool.install(|| refl::write(Path::new(path), &[table]))
            .map_err(|e| e.to_string())?;
    }
    if let Some(path) = opt.text("output.history") {
        std::fs::write(path, serde_json::to_vec_pretty(&journal).unwrap())
            .map_err(|e| e.to_string())?;
    }
    let elapsed = start.elapsed();
    let timing = format!(
        "Native static refinement read {read_time:.3?}, fit and predict {:.3?}, output {:.3?}, total {elapsed:.3?}",
        fitted - read_time,
        elapsed - fitted
    );
    tracing::info!("{timing}");
    if let Some(path) = opt.text("output.log") {
        std::fs::write(path, log + &timing).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// The refinement outcome of one reflection row.
#[derive(Clone, Copy, Default)]
pub(crate) struct Outcome {
    pub status: u64,
    pub pred: Option<Prediction>,
    pub px: V3,
    pub still: bool,
}

impl Outcome {
    pub fn excluded() -> Self {
        Self {
            status: selection::EXCLUDED,
            ..Self::default()
        }
    }
    pub fn used(&self) -> bool {
        self.status & flags::USED_IN_REFINEMENT != 0
    }
    pub fn outlier(&self) -> bool {
        self.status & selection::OUTLIER != 0
    }
}
