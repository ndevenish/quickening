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
mod varying;
pub(crate) use params::{Options, supported_refinement_path, unsupported_path};
pub(crate) use selection::Rows;

fn matrix(flat: [f64; 9]) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| flat[3 * i + j]))
}

/// A scan-varying parameter set: model slot, smoother and sample columns.
type SampleSet = (usize, quicken_index::smoother::Smoother, Vec<usize>);

fn build(
    list: &ExperimentList,
    id: usize,
    options: &Options,
    columns: &mut BTreeMap<String, usize>,
    smoothers: Option<&varying::Smoothers>,
) -> Result<(Model, Vec<SampleSet>), String> {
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
    // A scan-varying fit replaces existing crystal scan points.
    if (smoothers.is_none() && !crystal.a_at_scan_points.is_empty())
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
    let mut sets = Vec::new();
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
        let smoother = smoothers.and_then(|s| {
            if range.start == 11 {
                s.orientation.as_ref()
            } else if range.start == 14 {
                s.cell.as_ref()
            } else {
                None
            }
        });
        if let Some(smoother) = smoother {
            for i in options.free(range, &prefix) {
                let samples = (0..smoother.num_values())
                    .map(|j| {
                        let count = columns.len();
                        *columns
                            .entry(format!("{prefix}{}_sample{j}", NAMES[i]))
                            .or_insert(count)
                    })
                    .collect();
                sets.push((i, smoother.clone(), samples));
            }
            continue;
        }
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
    Ok((
        Model {
            crystal: crystal.basis,
            metric,
            panel,
            beam: beam.s0(),
            polarization_normal: beam.polarization_normal,
            axis,
            fixed,
            setting,
            columns: map,
            varying: Vec::new(),
        },
        sets,
    ))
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

/// `ScanVaryingRefiner._update_models`: the crystal setting at every image
/// boundary of the scan. The static crystal keeps its static parameters.
fn write_scan_points(
    list: &mut ExperimentList,
    id: usize,
    part: &Composition,
    parameters: &[f64],
) -> CommandResult {
    let e = &list.experiments[id];
    let scan = list.scan(e).ok_or("missing scan")?;
    let points = ((scan.image_range[0] - 1)..=scan.image_range[1])
        .map(|t| {
            part.at(t as f64)
                .compose(parameters)
                .map(|s| s.a)
                .ok_or("invalid scan-varying crystal")
        })
        .collect::<Result<Vec<_>, _>>()?;
    let crystal = list.crystals[e.crystal.ok_or("missing crystal")?]
        .as_object_mut()
        .ok_or("expected crystal object")?;
    crystal.insert(
        "A_at_scan_points".into(),
        points
            .iter()
            .map(|m| serde_json::Value::from(m.as_flattened().to_vec()))
            .collect(),
    );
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

/// One experiment's composed models: a single static model, or one per
/// scan-varying block.
struct Composition {
    base: Model,
    sets: Vec<SampleSet>,
    blocks: Option<varying::Blocks>,
    first: usize,
}

impl Composition {
    fn count(&self) -> usize {
        self.blocks.as_ref().map_or(1, |b| b.frames.len())
    }
    fn block(&self, phi: f64) -> usize {
        self.blocks.as_ref().and_then(|b| b.of(phi)).unwrap_or(0)
    }
    fn at(&self, frame: f64) -> Model {
        let mut m = self.base.clone();
        m.varying = varying::weights(&self.sets, frame);
        m
    }
}

/// Select observations, fit the experiments `ids` jointly, write the refined
/// models into `list` and, if `predict`, the predictions into `results`.
/// With `scan_varying`, crystals of scans vary smoothly over the scan.
pub(crate) fn fit_component(
    list: &mut ExperimentList,
    ids: &[usize],
    opt: &Options,
    rows: &mut Rows,
    results: &mut [Outcome],
    predict: bool,
    scan_varying: bool,
) -> Result<Fitted, String> {
    let mut names = BTreeMap::new();
    let mut parts = Vec::new();
    let mut models = Vec::new();
    for &id in ids {
        let scan = list
            .scan(&list.experiments[id])
            .filter(|s| !s.is_still() && s.num_images() > 1);
        let smoothers = match scan {
            Some(_) if scan_varying => Some(varying::smoothers(list, id, opt)?),
            _ => None,
        };
        let (base, sets) = build(list, id, opt, &mut names, smoothers.as_ref())?;
        let blocks = match scan {
            Some(s) if !sets.is_empty() => Some(varying::Blocks::new(
                s,
                opt.number("refinement.parameterisation.block_width", 1.),
            )?),
            _ => None,
        };
        let part = Composition {
            base,
            sets,
            blocks,
            first: models.len(),
        };
        match &part.blocks {
            Some(b) => models.extend(b.frames.iter().map(|&t| part.at(t))),
            None => models.push(part.base.clone()),
        }
        parts.push(part);
    }
    let n = names.len();
    if models
        .iter()
        .any(|m| m.axis.is_some() != models[0].axis.is_some())
    {
        return Err("cannot refine a mixture of stills and scans".into());
    }
    let mut obs = Vec::new();
    for (&id, part) in ids.iter().zip(&parts) {
        let from = obs.len();
        rows.prepare(list, id, part.first, &part.base, opt, results, &mut obs)?;
        if part.blocks.is_some() {
            for o in &mut obs[from..] {
                o.model = part.first + part.block(o.mm[2]);
            }
        }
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
            for (_, w) in &m.varying {
                for &(i, x) in w {
                    if x > 0. {
                        counts[i] += count;
                    }
                }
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
            .and_then(varying::oscillation_rad)
            .map_or(0., |(_, w)| w.abs());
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
    for (&id, part) in ids.iter().zip(&parts) {
        let states = &fit.states[part.first..part.first + part.count()];
        if part.blocks.is_none() {
            apply(list, id, &part.base, &states[0], &fit.covariance, n)?;
        } else {
            let state = part
                .base
                .compose(&fit.parameters)
                .ok_or("invalid refined geometry")?;
            apply(list, id, &part.base, &state, &fit.covariance, n)?;
            write_scan_points(list, id, part, &fit.parameters)?;
        }
        if predict {
            rows.predict(
                id,
                part.first,
                states,
                &|phi| part.block(phi),
                list,
                results,
            );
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

/// Why native refinement cannot run these inputs and settings, if it cannot:
/// the caller then uses the DIALS adapter.
pub fn unsupported(value: &Value, inputs: &[PathBuf]) -> Option<String> {
    let opt = Options::new(value);
    if let Err(e) = opt.validate() {
        return Some(e);
    }
    let list = match super::index::inputs_of(inputs)
        .and_then(|(ep, _)| dx2rs::serialize::read(ep).map_err(|e| e.to_string()))
    {
        Ok(l) => l,
        Err(e) => return Some(e),
    };
    for e in &list.experiments {
        if list.detector(e).is_none_or(|d| d.panels.len() != 1) {
            return Some("multi-panel detectors".into());
        }
        if list
            .beam(e)
            .is_some_and(|b| !b.s0_at_scan_points.is_empty())
            || list
                .goniometer(e)
                .is_some_and(|g| !g.setting_rotation_at_scan_points.is_empty())
        {
            return Some("scan-varying beam or goniometer input".into());
        }
    }
    if opt.get("refinement.parameterisation.scan_varying") != &Value::Bool(false) {
        return varying::unsupported(&opt, &list);
    }
    None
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
    // Shoeboxes are only passed through: leave them in the input file and
    // copy them to the output as stored.
    let (mut table, deferred) = pool
        .install(|| refl::read_deferring(rp, |name| name == "shoebox"))
        .map_err(|e| e.to_string())?;
    // Output row i is input row source[i]; all rows in order when None.
    let mut source: Option<Vec<usize>> = None;
    let read_time = start.elapsed();
    let mut log = String::new();
    let mut journal = Vec::new();
    let components = groups(&list, opt.boolean("separate_independent_sets"));
    let mut rows = Rows::read(&table, &list)?;
    // dials.refine: Auto runs the static macrocycles then one scan-varying
    // cycle; True makes every macrocycle scan-varying. Stills stay static.
    let scans = list.experiments.iter().any(|e| {
        list.scan(e).is_some_and(|s| {
            !s.is_still()
                && !(s.num_images() == 1
                    && opt.boolean("refinement.parameterisation.treat_single_image_as_still"))
        })
    });
    let static_cycles = opt.int("n_static_macrocycles", 1);
    let cycles: Vec<bool> = match opt.get("refinement.parameterisation.scan_varying") {
        Value::Bool(true) if scans => vec![true; static_cycles],
        Value::Auto if scans => (0..=static_cycles).map(|c| c == static_cycles).collect(),
        _ => vec![false; static_cycles],
    };
    if cycles.contains(&true)
        && let Some(reason) = varying::unsupported(&opt, &list)
    {
        return Err(format!(
            "unsupported native scan-varying refinement: {reason}"
        ));
    }
    let mut results = vec![
        Outcome {
            status: selection::EXCLUDED,
            ..Outcome::default()
        };
        table.nrows()
    ];
    let fit_cycles = || -> CommandResult {
        for (cycle, &scan_varying) in cycles.iter().enumerate() {
            if cycle > 0 {
                rows.update_s1(&results);
            }
            if scan_varying && opt.boolean("refinement.parameterisation.trim_scan_to_observations")
            {
                varying::trim_scans(&mut list, &table, deferred.contains("shoebox"), &rows)?;
            }
            for ids in &components {
                let fitted = fit_component(
                    &mut list,
                    ids,
                    &opt,
                    &mut rows,
                    &mut results,
                    true,
                    scan_varying,
                )?;
                let summary = format!(
                    "{} cycle {} experiments {ids:?}: {} observations, {} free parameters, {} steps, RMSDs (mm, mm, rad) {:?}\n",
                    if scan_varying {
                        "Scan-varying"
                    } else {
                        "Static"
                    },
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
        source = Some(keep);
    } else if components.len() > 1 {
        // DIALS rejoins independent sets without unassigned rows.
        let assigned = components
            .iter()
            .flatten()
            .flat_map(|&id| rows.by_id[id].iter().copied())
            .collect::<Vec<_>>();
        table = selected(&table, &assigned)?;
        source = Some(assigned);
    }
    if let Some(path) = opt.text("output.experiments") {
        dx2rs::serialize::write(&mut list, Path::new(path), "quicken.refine", crate::VERSION)
            .map_err(|e| e.to_string())?;
    }
    if let Some(path) = opt.text("output.reflections") {
        pool.install(|| {
            refl::write_with_deferred(Path::new(path), table, &deferred, source.as_deref())
        })
        .map_err(|e| e.to_string())?;
    }
    if let Some(path) = opt.text("output.history") {
        std::fs::write(path, serde_json::to_vec_pretty(&journal).unwrap())
            .map_err(|e| e.to_string())?;
    }
    let elapsed = start.elapsed();
    let timing = format!(
        "Native refinement read {read_time:.3?}, fit and predict {:.3?}, output {:.3?}, total {elapsed:.3?}",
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
