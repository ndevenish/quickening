//! `quicken merge`: merge scaled intensities, as `dials.merge`
//! (docs/quicken-merge-plan.md).
//!
//! Like `dials.merge`, the command reads the crystals' cells, streams the
//! reflections once and logs the merged intensities' counts and the
//! statistics; `output.checkpoints` writes the arrays, the statistics and the
//! amplitudes. A dataset with more than one wavelength is grouped by
//! wavelength and each group is merged on its own, as
//! `dials.split_experiments` by wavelength and `dials.merge` on each part
//! would, with its own MTZ, JSON entry, checkpoint dir and statistics.

use std::path::{Path, PathBuf};
use std::time::Instant;

use quicken::merging::cell::{Cell, median_cell};
use quicken::merging::french_wilson::{self, Method, Truncated};
use quicken::merging::report;
use quicken::merging::resolution::{self, CC_HALF_LIMIT, Fit, Shell};
use quicken::merging::rfree;
use quicken::merging::source::{GroupSource, ScaledSource, Source, Wave};
use quicken::merging::state::{Merged, Resolution, STATE_VERSION, Selection, Split, State};
use quicken::merging::statistics::{self, CompleteSet, Query, Settings, Statistics};
use quicken::merging::{Accumulated, Kept, accumulate, crystals, deviations, wilson};
use quicken_index::scale_asu;
use quicken_index::symmetry::SpaceGroup;
use quicken_reflection::mtz::MtzDataset;
use serde_json::{Value, json};
use tracing::{info, warn};

use super::CommandResult;
use super::machine;
use super::merge_checkpoint as checkpoint;
use super::merge_output;
use crate::params::merge::{FrenchWilsonImplementation, Params, SplitMethod};

fn has_extension(path: &Path, extension: &str) -> bool {
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case(extension))
}

/// Pair the inputs: the n-th `.expt` with the n-th `.refl`, in any order on
/// the command line (as `dials.merge` takes them).
fn pair_inputs(inputs: &[PathBuf]) -> Result<Vec<(PathBuf, PathBuf)>, String> {
    let mut expts = Vec::new();
    let mut refls = Vec::new();
    for input in inputs {
        if has_extension(input, "expt") {
            expts.push(input.clone());
        } else if has_extension(input, "refl") {
            refls.push(input.clone());
        } else {
            return Err(format!(
                "{}: merge takes .expt and .refl files",
                input.display()
            ));
        }
    }
    if expts.is_empty() || expts.len() != refls.len() {
        return Err(format!(
            "merge needs one .refl for each .expt, at least one pair: got {} .expt and {} .refl",
            expts.len(),
            refls.len()
        ));
    }
    Ok(expts.into_iter().zip(refls).collect())
}

/// The first identifier that appears twice, if any. Empty identifiers are
/// not compared.
fn duplicate(identifiers: &[String]) -> Option<&str> {
    let mut sorted: Vec<&str> = identifiers
        .iter()
        .map(String::as_str)
        .filter(|i| !i.is_empty())
        .collect();
    sorted.sort_unstable();
    sorted.windows(2).find(|w| w[0] == w[1]).map(|w| w[0])
}

/// Settings quicken does not implement, and values that make no sense.
fn validate(params: &Params) -> Result<Resolution, String> {
    if params.assess_space_group {
        return Err(
            "assess_space_group=True: quicken does not implement the space group assessment".into(),
        );
    }
    if params.r_free_flags.generate && params.r_free_flags.use_dataman_shells {
        return Err(
            "r_free_flags.use_dataman_shells=True: CCP4 convention not available when \
                    generating R-free flags in resolution shells (as dials.merge)"
                .into(),
        );
    }
    if params.truncate && params.french_wilson.implementation == FrenchWilsonImplementation::Cctbx {
        return Err(
            "french_wilson.implementation=cctbx: known dials.merge setting, not supported \
                    by quicken (it implements dials)"
                .into(),
        );
    }
    let positive = |name: &str, value: Option<f64>| match value {
        Some(v) if !(v.is_finite() && v > 0.0) => Err(format!("{name}={v}: expected a positive d")),
        _ => Ok(()),
    };
    positive("d_min", params.d_min)?;
    positive("d_max", params.d_max)?;
    if let (Some(d_min), Some(d_max)) = (params.d_min, params.d_max)
        && d_min >= d_max
    {
        return Err(format!("d_min={d_min} is not below d_max={d_max}"));
    }
    if !params.partiality_threshold.is_finite() {
        return Err(format!(
            "partiality_threshold={}: expected a number",
            params.partiality_threshold
        ));
    }
    Ok(Resolution {
        d_min: params.d_min,
        d_max: params.d_max,
    })
}

/// The per-wave paths a merge wrote. Read by the `xia2` driver (not the CLI).
#[derive(Debug)]
#[allow(dead_code)]
pub struct MergeWave {
    /// The wave's wavelength (Å), [`dataset_wavelength`] of its experiments;
    /// it names the wave's outputs and JSON entry.
    pub wavelength: f64,
    /// The crystals in the wave, in file order.
    pub identifiers: Vec<String>,
    /// The per-wave `.mtz`, as written (relative to the stage's cwd), if any.
    pub mtz: Option<PathBuf>,
    /// The per-wave checkpoint dir, as written (relative to the stage's cwd),
    /// if any.
    pub checkpoints: Option<PathBuf>,
}

/// The result of a merge, for drivers.
#[derive(Debug)]
#[allow(dead_code)]
pub struct MergeResult {
    /// One entry per wavelength group, lowest wavelength first.
    pub waves: Vec<MergeWave>,
    /// The combined JSON path, as written (relative to the stage's cwd), if any.
    pub json: Option<PathBuf>,
}

/// `output.mtz` for one wave: `<stem>_<wavelength>.<ext>` for more than one
/// wave (one `.mtz` per wave, as `dials.split_experiments` + `dials.merge`
/// makes), otherwise the configured path itself.
fn wave_mtz_path(configured: &Path, wavelength: f64, multi: bool) -> PathBuf {
    if !multi {
        return configured.to_owned();
    }
    let stem = configured
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "merged".into());
    let ext = configured
        .extension()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "mtz".into());
    let dir = configured.parent().unwrap_or_else(|| Path::new("."));
    dir.join(format!("{stem}_{wavelength:.5}.{ext}"))
}

/// `output.checkpoints` for one wave: `<dir>/<wavelength>` for more than one
/// wave, otherwise the configured dir itself.
fn wave_checkpoint_dir(configured: &Path, wavelength: f64, multi: bool) -> PathBuf {
    if !multi {
        return configured.to_owned();
    }
    configured.join(format!("{wavelength:.5}"))
}

/// Fail when two waves would be written under one name: the wavelengths name
/// the outputs to 5 decimals.
fn check_wave_labels(wavelengths: &[f64]) -> Result<(), String> {
    let labels: Vec<String> = wavelengths.iter().map(|w| format!("{w:.5}")).collect();
    match duplicate(&labels) {
        Some(label) => Err(format!(
            "two wavelength groups are both {label} Å to 5 decimals, which names their outputs: \
             raise wavelength_tolerance"
        )),
        None => Ok(()),
    }
}

/// The MTZ crystal or dataset name of each wave, the waves being in
/// first-appearance order. As `dials.merge`, one name per wavelength is taken
/// in that order; a single name serves every wave, as it would the parts of a
/// split; any other number gives the default.
fn wave_names(given: &[String], waves: usize, default: &str, what: &str) -> Vec<String> {
    if waves > 1 && given.len() == waves {
        return given.to_vec();
    }
    if waves > 1 && given.len() > 1 {
        warn!(
            "{} {what} names for {waves} wavelengths, using {default}",
            given.len()
        );
        return vec![default.into(); waves];
    }
    let name = given.first().cloned().unwrap_or_else(|| default.into());
    vec![name; waves]
}

/// What one wave's merge leaves for its outputs, which are written once every
/// wave has merged: the R-free flags are chosen from all of them.
struct Merge {
    state: State,
    kept: Vec<Kept>,
    stats: Option<Statistics>,
    estimate: Option<CutEstimate>,
    truncated: Option<Truncated>,
    merged_normal: Merged,
    merged_anom: Option<Merged>,
    wilson_b: Result<f64, String>,
    table_1: Option<String>,
}

/// `quicken merge`: merge scaled intensities, as `dials.merge`.
pub fn run(params: &Params, inputs: &[PathBuf], nproc: Option<usize>) -> CommandResult {
    run_impl(params, inputs, nproc).map(|_| ())
}

/// The full merge, plus the per-wave result for drivers.
fn run_impl(
    params: &Params,
    inputs: &[PathBuf],
    nproc: Option<usize>,
) -> Result<MergeResult, String> {
    let resolution = validate(params)?;
    let pairs = pair_inputs(inputs)?;
    let threads = nproc
        .filter(|&n| n > 0)
        .or_else(|| std::thread::available_parallelism().ok().map(usize::from))
        .unwrap_or(1);
    let start = Instant::now();

    // The crystals: identifiers, cells, one space group and the wavelengths.
    let mut identifiers = Vec::new();
    let mut per_pair = Vec::with_capacity(pairs.len());
    let mut cells = Vec::new();
    let mut wavelengths = Vec::new();
    let mut hall: Option<String> = None;
    for (expt, _) in &pairs {
        let summary = crystals::read(expt)?;
        match &hall {
            Some(h) if *h != summary.space_group_hall => {
                return Err(format!(
                    "{}: space group {:?} differs from {h:?} of the first input",
                    expt.display(),
                    summary.space_group_hall
                ));
            }
            Some(_) => {}
            None => hall = Some(summary.space_group_hall.clone()),
        }
        cells.extend_from_slice(&summary.cells);
        wavelengths.extend_from_slice(&summary.wavelengths);
        identifiers.extend(summary.identifiers.iter().cloned());
        per_pair.push(summary.identifiers);
    }
    let hall = hall.expect("at least one pair");
    if let Some(twice) = duplicate(&identifiers) {
        return Err(format!("crystal {twice:?} is in the input more than once"));
    }

    // DIALS never merges across wavelengths: it groups the experiments by
    // wavelength and merges each group on its own (split_experiments, then
    // one merge per wave). quicken does the same in memory.
    let assignments = crystals::wavelength_group_assignments(
        wavelengths.iter().copied(),
        params.wavelength_tolerance,
    );
    let mut first_wavelengths: Vec<f64> = Vec::new();
    let mut members: Vec<Vec<usize>> = Vec::new();
    for (i, &g) in assignments.iter().enumerate() {
        if first_wavelengths.len() <= g {
            first_wavelengths.push(wavelengths[i]);
            members.push(Vec::new());
        }
        members[g].push(i);
    }
    // The splits go low to high, as DIALS' do (split_0 is the shortest wave).
    let mut order: Vec<usize> = (0..members.len()).collect();
    order.sort_by(|&a, &b| first_wavelengths[a].total_cmp(&first_wavelengths[b]));

    // Each wave's wavelength, which also names its outputs.
    let labels: Vec<f64> = members
        .iter()
        .map(|m| dataset_wavelength(&m.iter().map(|&i| wavelengths[i]).collect::<Vec<_>>()))
        .collect();
    check_wave_labels(&labels)?;
    let crystal_names = wave_names(
        &params.output.crystal_names,
        members.len(),
        "XTAL",
        "crystal",
    );
    let dataset_names = wave_names(
        &params.output.dataset_names,
        members.len(),
        "NATIVE",
        "dataset",
    );

    let asu = scale_asu::entry(&hall)
        .ok_or_else(|| format!("space group {hall:?}: no asymmetric unit table"))?;
    let group = SpaceGroup::from_name(&format!("hall:{hall}"))?;
    let multi = members.len() > 1;
    if multi {
        let ws: Vec<String> = order.iter().map(|&g| format!("{:.5}", labels[g])).collect();
        info!(
            "{} crystals in {} input pair(s), space group {hall}, wavelengths {} Å",
            identifiers.len(),
            pairs.len(),
            ws.join(", ")
        );
    } else {
        info!(
            "{} crystals in {} input pair(s), space group {hall}, wavelength {:.5} Å",
            identifiers.len(),
            pairs.len(),
            labels[order[0]]
        );
    }

    let selection = Selection {
        partiality_threshold: params.partiality_threshold,
        combine_partials: params.combine_partials,
        split: match params.merging.split {
            SplitMethod::Balanced => Split::Balanced,
            SplitMethod::Crystal => Split::Crystal,
        },
        split_seed: params.merging.split_seed,
    };
    let block_rows = params.merging.block_rows;
    let keep = !params.output.checkpoints.is_empty();

    // Nothing is written until every wave has merged: a failure leaves no
    // outputs behind.
    let mut merges: Vec<Merge> = Vec::with_capacity(order.len());

    for (position, &g) in order.iter().enumerate() {
        let loop_start = Instant::now();
        let wave_members = &members[g];
        let wave_cells: Vec<[f64; 6]> = wave_members.iter().map(|&i| cells[i]).collect();
        let wave_wavelengths: Vec<f64> = wave_members.iter().map(|&i| wavelengths[i]).collect();
        let wave_identifiers: Vec<String> = wave_members
            .iter()
            .map(|&i| identifiers[i].clone())
            .collect();
        let wavelength = labels[g];
        // The wave's crystals, for the source filter. The .expt guard still
        // sees the pair's full identifier list.
        let wave_ids: std::collections::HashSet<String> =
            wave_identifiers.iter().cloned().collect();

        // As DIALS, the wave's cell is the median of the wave's cells (or the
        // given `best_unit_cell`), symmetrized as crystal.symmetry does.
        let cell = match &params.best_unit_cell {
            Some(text) => Cell::parse(text).map_err(|e| format!("best_unit_cell: {e}"))?,
            None => {
                let cell = Cell::new(median_cell(&wave_cells))?;
                if wave_cells.len() > 1 {
                    info!(
                        "Using median unit cell across experiments: {}",
                        cell.params.map(|p| format!("{p:.4}")).join(", ")
                    );
                }
                cell
            }
        };
        let cell = cell.symmetrized(&group)?;
        let crystals_s = loop_start.elapsed().as_secs_f64();
        if multi {
            info!(
                "Wavelength {wavelength:.5} Å: {} experiments",
                wave_identifiers.len()
            );
        }

        // The observation stream.
        let open = Instant::now();
        let mut sources: Vec<Box<dyn Source>> = Vec::with_capacity(pairs.len());
        for (ordinal, ((_, refl), pair_identifiers)) in pairs.iter().zip(&per_pair).enumerate() {
            sources.push(if GroupSource::matches(refl)? {
                if multi {
                    return Err(format!(
                        "{}: a merge group table carries no crystal identifiers, so a \
                         multi-wavelength input cannot be split by wavelength",
                        refl.display()
                    ));
                }
                Box::new(GroupSource::open(
                    refl,
                    ordinal,
                    block_rows,
                    params.merging.split_seed,
                )?)
            } else {
                Box::new(ScaledSource::open(
                    refl,
                    pair_identifiers,
                    selection,
                    block_rows,
                    multi.then_some(Wave {
                        identifiers: &wave_ids,
                        unassigned: position == 0,
                    }),
                )?)
            });
        }
        let open_s = open.elapsed().as_secs_f64();
        let pass = Instant::now();
        let retain = params
            .merging
            .r_factors
            .then(|| params.merging.retain_limit.unwrap_or(usize::MAX));
        let Accumulated {
            table,
            counts,
            observed_d_star_sq,
            kept,
            retained,
            shard_slots,
            timing,
        } = accumulate(
            &sources,
            asu,
            &cell,
            (selection.split == Split::Balanced).then_some(selection.split_seed),
            threads,
            keep,
            retain,
        )?;
        let pass_s = pass.elapsed().as_secs_f64();
        info!(
            "First pass {pass_s:.2} s: reading {:.2} s, mapping {:.2} s, adding {:.2} s, waiting or \
             helping {:.2} s (summed over {threads} thread(s)); keeping {:.2} s, ordering {:.2} s",
            timing.read_s,
            timing.map_s,
            timing.add_s,
            timing.wait_s,
            timing.keep_s,
            timing.finish_s
        );

        let state = State {
            version: STATE_VERSION,
            unit_cell: cell.params,
            space_group_hall: hall.clone(),
            anomalous: params.anomalous,
            selection,
            identifiers: wave_identifiers.clone(),
            wavelength: wave_wavelengths[0],
            counts,
            observed_d_star_sq,
            table,
        };
        let c = &state.counts;
        info!("Read {} reflections", c.rows);
        for (n, what) in [
            (c.unassigned, "not assigned to an experiment"),
            (c.bad_for_scaling, "excluded from or outliers in scaling"),
            (
                c.nonpositive_scale,
                "with zero or negative inverse scale factors",
            ),
            (c.nonpositive_variance, "with zero or negative variance"),
            (c.zero_partiality, "with zero partiality"),
            (
                c.combined_partials,
                "partial reflections combined with other partials",
            ),
            (c.below_partiality, "below the partiality threshold"),
        ] {
            if n > 0 {
                info!("  {n} {what}");
            }
        }
        if c.observations == 0 {
            return Err(format!(
                "no reflections remain after filtering for wavelength {wavelength:.5} Å"
            ));
        }
        let normal = state.merged(false, resolution)?;
        info!(
            "Merged {} observations into {} unique reflections",
            c.observations,
            state.table.len()
        );
        if resolution != Resolution::default() {
            let inside: u64 = normal.n.iter().sum();
            info!(
                "  {} observations of {} unique reflections inside the resolution limits",
                inside,
                normal.hkl.len()
            );
        }
        if state.anomalous {
            info!(
                "  {} unique reflections with Friedel mates apart",
                state.merged(true, resolution)?.hkl.len()
            );
        }
        let beyond = state.dynamic_range_reflections();
        if beyond > 0 {
            warn!(
                "{beyond} reflections have observations with σ a million times smaller than \
                 another's: DIALS (cctbx's sigma_dynamic_range) leaves those out of the mean, \
                 quicken includes them"
            );
        }

        // Pass 2, for the R factors.
        let pass2 = Instant::now();
        let pass2_how = match &retained {
            Some(r) => format!("from {:.1} MB kept by the first", r.bytes() as f64 / 1e6),
            None => "reading the input again".into(),
        };
        let devs = if params.merging.r_factors {
            let d = deviations(
                &sources,
                asu,
                &state.table,
                &shard_slots,
                retained.as_ref(),
                threads,
            )?;
            info!(
                "R factors: second pass {pass2_how}, {:.2} s",
                pass2.elapsed().as_secs_f64()
            );
            Some(d)
        } else {
            None
        };
        let pass2_s = pass2.elapsed().as_secs_f64();
        drop(retained);
        drop(sources);

        let stats_start = Instant::now();
        let settings = Settings {
            n_bins: params.merging.n_bins,
            anomalous: state.anomalous,
            additional_stats: params.output.additional_stats,
        };
        let stats = match statistics::statistics(&state, asu, resolution, devs.as_deref(), settings)
        {
            Ok(s) => Some(s),
            Err(e) => {
                warn!("Merging statistics: {e}");
                None
            }
        };
        // The resolution estimate and the statistics cut at it.
        let estimate = stats.as_ref().map(|s| {
            let estimate = CutEstimate::new(s, resolution.d_min, params.merging.cut_d_min);
            estimate.log();
            estimate.cut(s, |d_min| {
                let cut = Resolution {
                    d_min: Some(d_min),
                    d_max: resolution.d_max,
                };
                let mut c = statistics::statistics(&state, asu, cut, devs.as_deref(), settings)
                    .inspect_err(|e| warn!("Merging statistics at {d_min:.2} Å: {e}"))?;
                // As DIALS: no anomalous cut statistics in a centric group.
                if group.is_centric() {
                    c.anomalous = None;
                }
                Ok(c)
            })
        });
        let stats_s = stats_start.elapsed().as_secs_f64();

        // Amplitudes (DIALS' truncate).
        let fw_start = Instant::now();
        let truncated = if params.truncate {
            Some(truncate(&state, &group, asu, resolution, params)?)
        } else {
            None
        };
        let fw_s = fw_start.elapsed().as_secs_f64();

        let outputs = Instant::now();
        // The Wilson B, of the intensities French–Wilson took.
        let cell = state.cell()?;
        let merged_normal = state.merged(false, resolution)?;
        let merged_anom = if state.anomalous {
            Some(state.merged(true, resolution)?)
        } else {
            None
        };
        let wilson_b = wilson::wilson_b(
            merged_anom.as_ref().unwrap_or(&merged_normal),
            &cell,
            &group,
            params.n_residues,
        );
        match &wilson_b {
            Ok(b) => info!("Wilson B (maximum likelihood, isotropic): {b:.2} Å²"),
            Err(e) => info!("No Wilson B: {e}"),
        }

        // The merging statistics and table 1, as DIALS logs them.
        let cut = estimate.as_ref().and_then(|e| e.cut.as_ref());
        let table_1 = stats.as_ref().map(|s| {
            let t = report::table_1_stats(
                &s.normal,
                s.anomalous.as_ref(),
                cut.map(|c| &c.normal),
                cut.and_then(|c| c.anomalous.as_ref()),
                wilson_b.as_ref().ok().copied(),
            );
            let mut text = report::merging_statistics_summary(&s.normal);
            if let Some(c) = cut {
                text.push_str(&report::suggested_limit_line(&c.normal));
            }
            text.push_str(&report::table_1_summary(&t));
            for line in text.lines() {
                info!("{line}");
            }
            report::format_statistics(&t)
        });

        info!(
            "Time: crystals {crystals_s:.2} s, opening {open_s:.2} s, first pass {pass_s:.2} s and \
             second pass {pass2_s:.2} s on {threads} thread(s), statistics {stats_s:.2} s, \
             amplitudes {fw_s:.2} s, Wilson B {:.2} s",
            outputs.elapsed().as_secs_f64()
        );
        merges.push(Merge {
            state,
            kept,
            stats,
            estimate,
            truncated,
            merged_normal,
            merged_anom,
            wilson_b,
            table_1,
        });
    }

    // One set of R-free flags for all the waves, so that a reflection is in
    // the test set of every wave's file or of none.
    let outputs = Instant::now();
    let r_free = if params.r_free_flags.generate {
        let cell = match &params.best_unit_cell {
            Some(text) => Cell::parse(text).map_err(|e| format!("best_unit_cell: {e}"))?,
            None => Cell::new(median_cell(&cells))?,
        }
        .symmetrized(&group)?;
        let mut hkl: Vec<[i32; 3]> = merges
            .iter()
            .flat_map(|m| m.merged_normal.hkl.iter().copied())
            .collect();
        hkl.sort_unstable();
        hkl.dedup();
        Some(FreeSet::new(&hkl, &cell, &group, asu, params)?)
    } else {
        None
    };

    let mut waves: Vec<MergeWave> = Vec::with_capacity(order.len());
    // The merged `output.json`, one entry per wave.
    let mut json_keys: serde_json::Map<String, Value> = serde_json::Map::new();

    for (&g, merge) in order.iter().zip(&merges) {
        let Merge {
            state,
            kept,
            stats,
            estimate,
            truncated,
            merged_normal,
            merged_anom,
            wilson_b,
            table_1,
        } = merge;
        let wavelength = labels[g];
        let cell = state.cell()?;
        let cut = estimate.as_ref().and_then(|e| e.cut.as_ref());
        let free = r_free.as_ref().map(|set| set.flags(&merged_normal.hkl));
        let wave_mtz = params
            .output
            .mtz
            .as_ref()
            .map(|p| wave_mtz_path(Path::new(p), wavelength, multi));
        if let Some(path) = &wave_mtz {
            let date = dx2rs::serialize::history::iso8601(
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_secs() as i64),
            );
            let (day, time) = date
                .trim_end_matches('Z')
                .split_once('T')
                .unwrap_or((&date, ""));
            let mtz = merge_output::build_mtz(&merge_output::MtzContents {
                title: "From quicken merge".into(),
                history: vec![format!(
                    "From quicken {}, run on {day} at {time} GMT",
                    crate::VERSION
                )],
                cell: cell.params,
                hall: &state.space_group_hall,
                dataset: MtzDataset {
                    project: params
                        .output
                        .project_name
                        .clone()
                        .unwrap_or_else(|| "AUTOMATIC".into()),
                    crystal: crystal_names[g].clone(),
                    dataset: dataset_names[g].clone(),
                    wavelength,
                },
                normal: merged_normal,
                anomalous: merged_anom.as_ref(),
                truncated: truncated.as_ref(),
                half_datasets: stats.as_ref().and_then(|s| s.half_datasets.as_ref()),
                free: free.as_ref().map(|f| f.flags.as_slice()),
            })?;
            mtz.write_to_file(path)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            info!(
                "Wrote {} reflections, {} columns, to {}",
                mtz.hkl.len(),
                mtz.columns.len() + 3,
                path.display()
            );
        }
        let extra = json!({
            "resolution": estimate.as_ref().map_or(Value::Null, CutEstimate::to_json),
            "cut_merging_stats": cut.map_or(Value::Null, |c| report::as_dict(&c.normal)),
            "cut_merging_stats_anom": cut
                .and_then(|c| c.anomalous.as_ref())
                .map_or(Value::Null, report::as_dict),
            "wilson_b": wilson_b.as_ref().ok(),
            "wilson_b_error": wilson_b.as_ref().err(),
            "r_free_flags": free.as_ref().map(|f| json!({
                "flag_max": f.flag_max,
                "n_set": f.n_set,
                "n_free": f.flags.iter().filter(|&&x| x == 0).count(),
                "lattice_symmetry_order": f.lattice_order,
                "seed": params.r_free_flags.seed,
            })),
            "version": crate::VERSION,
        });
        let wave_json = merge_output::merged_json(
            wavelength,
            stats.as_ref(),
            table_1.as_deref(),
            group.is_centric(),
            extra,
        );
        if !multi {
            // One wave: the JSON is written where the single-wavelength merge
            // always wrote it, before the checkpoints.
            if let Some(path) = &params.output.json {
                checkpoint::write_json(Path::new(path), &wave_json)?;
                info!("Wrote the merging statistics to {path}");
            }
        } else {
            if let Value::Object(obj) = wave_json {
                for (k, v) in obj {
                    json_keys.insert(k, v);
                }
            }
        }
        // The per-wave checkpoint dir, written once per wave.
        let wave_checkpoints = keep
            .then(|| wave_checkpoint_dir(Path::new(&params.output.checkpoints), wavelength, multi));
        if let Some(dir) = &wave_checkpoints {
            let names: Vec<String> = pairs
                .iter()
                .map(|(_, refl)| refl.display().to_string())
                .collect();
            checkpoint::write(
                dir,
                &names,
                state,
                kept,
                resolution,
                block_rows,
                stats.as_ref().map(|s| {
                    let resolution = estimate.as_ref().map_or(Value::Null, CutEstimate::to_json);
                    (s, resolution)
                }),
                truncated.as_ref(),
                &checkpoint::Extra {
                    wilson_b: wilson_b.as_ref().ok().copied(),
                    free: free.as_ref().map(|f| checkpoint::Free {
                        hkl: &merged_normal.hkl,
                        flags: &f.flags,
                        classes: &f.classes,
                        flag_max: f.flag_max,
                        n_set: f.n_set,
                        lattice_order: f.lattice_order,
                    }),
                },
            )?;
            info!("Checkpoints written to {}", dir.display());
        }
        waves.push(MergeWave {
            wavelength,
            identifiers: state.identifiers.clone(),
            mtz: wave_mtz,
            checkpoints: wave_checkpoints,
        });
    }

    info!(
        "R-free flags and outputs {:.2} s; total {:.2} s{}",
        outputs.elapsed().as_secs_f64(),
        start.elapsed().as_secs_f64(),
        machine::peak_rss_mb().map_or(String::new(), |mb| format!("; peak RSS {mb:.0} MB"))
    );
    if multi && let Some(path) = &params.output.json {
        checkpoint::write_json(Path::new(path), &Value::Object(json_keys))?;
        info!("Wrote the merging statistics to {path}");
    }
    Ok(MergeResult {
        waves,
        json: params.output.json.clone().map(PathBuf::from),
    })
}

/// French–Wilson amplitudes of the merged intensities, anomalous with
/// `anomalous`, as DIALS' `truncate`.
fn truncate(
    state: &State,
    group: &SpaceGroup,
    asu: &scale_asu::Asu,
    resolution: Resolution,
    params: &Params,
) -> Result<Truncated, String> {
    info!("Performing French-Wilson treatment of scaled intensities");
    let merged = state.merged(state.anomalous, resolution)?;
    let settings = french_wilson::Settings {
        min_reflections: params.french_wilson.min_reflections,
        fallback_to_flat_prior: params.french_wilson.fallback_to_flat_prior,
    };
    let t = french_wilson::truncate(
        &merged,
        state.anomalous,
        &state.cell()?,
        group,
        asu,
        settings,
    )?;
    if t.method == Method::FlatPrior {
        info!(
            "Insufficient reflections for French & Wilson procedure ({} < {}), falling back to \
             assumption of a flat, positive prior, i.e.: |F| = sqrt((Io+sqrt(Io**2 +2sigma**2))/2.0)",
            t.n_input, settings.min_reflections
        );
    }
    info!("Total number of rejected intensities {}", t.n_rejected);
    info!(
        "  {} amplitudes{}",
        t.amplitudes.hkl.len(),
        match (&t.anomalous, &t.dano) {
            (Some(a), Some(d)) => format!(
                ", {} with Friedel mates apart, {} anomalous differences",
                a.hkl.len(),
                d.hkl.len()
            ),
            _ => String::new(),
        }
    );
    Ok(t)
}

/// The R-free flags of the merged reflections, and how they were made.
struct Free {
    /// One per merged reflection.
    flags: Vec<i32>,
    /// Each reflection's class (`rfree::Classes::class`).
    classes: Vec<[i32; 3]>,
    flag_max: i64,
    /// The size of the set the fraction applies to.
    n_set: usize,
    lattice_order: usize,
}

/// The choices of DIALS' `generate_r_free_flags` (`rfree`): the largest flag
/// and the lattice-symmetry classes, from which the flags of any reflections
/// follow.
struct FreeSet {
    classes: rfree::Classes,
    flag_max: i64,
    fraction: f64,
    /// The size of the set the fraction applies to.
    n_set: usize,
    seed: u64,
}

impl FreeSet {
    /// For the merged reflections `hkl`, with `relative_to_complete_set`
    /// counting the complete set in their d range.
    fn new(
        hkl: &[[i32; 3]],
        cell: &Cell,
        group: &SpaceGroup,
        asu: &scale_asu::Asu,
        params: &Params,
    ) -> Result<Self, String> {
        let f = &params.r_free_flags;
        let n_set = if f.relative_to_complete_set {
            let (mut d_max, mut d_min) = hkl
                .iter()
                .map(|&h| cell.d(h))
                .fold((0.0f64, f64::INFINITY), |(hi, lo), d| {
                    (hi.max(d), lo.min(d))
                });
            // As DIALS: `if params.r_free_flags.d_max:` (so 0 is no limit).
            if let Some(x) = f.d_max.filter(|x| *x != 0.0) {
                d_max = d_max.max(x);
            }
            if let Some(x) = f.d_min.filter(|x| *x != 0.0) {
                d_min = d_min.min(x);
            }
            let generator_d_min = d_min - f.d_eps;
            CompleteSet::new(cell, group, asu, generator_d_min)?
                .count(&Query {
                    d_min: generator_d_min,
                    exact_d_min: false,
                    filter_d_max: Some(d_max + f.d_eps),
                    filter_d_min: None,
                })
                .all
        } else {
            hkl.len()
        };
        let (flag_max, fraction) = rfree::flag_max(n_set, f.fraction, f.max_free)?;
        let classes = rfree::Classes::new(
            cell,
            group,
            f.use_lattice_symmetry,
            f.lattice_symmetry_max_delta,
        )?;
        Ok(Self {
            classes,
            flag_max,
            fraction,
            n_set,
            seed: f.seed,
        })
    }

    fn flags(&self, hkl: &[[i32; 3]]) -> Free {
        let class: Vec<[i32; 3]> = hkl.iter().map(|&h| self.classes.class(h)).collect();
        let flags: Vec<i32> = class
            .iter()
            .map(|&c| rfree::flag(c, self.seed, self.flag_max))
            .collect();
        info!(
            "R-free flags: {} of {} reflections in the test set (flags 0 to {}, fraction \
             {:.4} of {}), lattice symmetry of order {}",
            flags.iter().filter(|&&x| x == 0).count(),
            flags.len(),
            self.flag_max,
            self.fraction,
            self.n_set,
            self.classes.lattice_order
        );
        Free {
            flags,
            classes: class,
            flag_max: self.flag_max,
            n_set: self.n_set,
            lattice_order: self.classes.lattice_order,
        }
    }
}

/// The MTZ dataset's wavelength: the crystals' common wavelength, or their
/// mean. (`dials.merge` weights each crystal by its integrated reflections,
/// xia2's merge does not; the two differ only where the wavelengths do, by
/// at most `wavelength_tolerance`.)
fn dataset_wavelength(wavelengths: &[f64]) -> f64 {
    let first = wavelengths[0];
    if wavelengths.iter().all(|&w| w == first) {
        first
    } else {
        wavelengths.iter().sum::<f64>() / wavelengths.len() as f64
    }
}

/// How the resolution limit was chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LimitSource {
    /// The CC½ fit (DIALS' `resolution_cc_half(limit=0.3)`).
    Fit,
    /// `d_min` given: DIALS uses it as the limit and fits nothing.
    DMin,
    /// `merging.cut_d_min`.
    CutDMin,
}

/// The resolution limit after the merging statistics, and the statistics
/// cut at it (merge plan, packet 5; [`resolution`]).
struct CutEstimate {
    source: LimitSource,
    /// The fit, or why it failed (DIALS logs and goes on); `None` unless
    /// `source` is the fit.
    fit: Option<Result<Fit, String>>,
    d_min: Option<f64>,
    /// The statistics at `d_min`, where it lies more than 0.005 Å inside
    /// the data.
    cut: Option<Statistics>,
    /// Why there are none although it does (DIALS goes on without them).
    cut_error: Option<String>,
}

impl CutEstimate {
    fn new(stats: &Statistics, d_min: Option<f64>, cut_d_min: Option<f64>) -> Self {
        let (source, given) = match (d_min, cut_d_min) {
            (Some(d), _) => (LimitSource::DMin, Some(d)),
            (None, Some(d)) => (LimitSource::CutDMin, Some(d)),
            (None, None) => (LimitSource::Fit, None),
        };
        let fit = (source == LimitSource::Fit).then(|| {
            let shells: Vec<Shell> = stats
                .normal
                .bins
                .iter()
                .map(|b| Shell {
                    d_min: b.d_min,
                    cc_one_half: b.cc_one_half,
                    n_refl: b.cc_one_half_n_refl as u64,
                })
                .collect();
            resolution::resolution_cc_half(&shells, CC_HALF_LIMIT)
        });
        let d_min = given.or_else(|| fit.as_ref().and_then(|f| f.as_ref().ok()?.d_min));
        CutEstimate {
            source,
            fit,
            d_min,
            cut: None,
            cut_error: None,
        }
    }

    fn log(&self) {
        match (&self.fit, self.d_min) {
            (Some(Err(e)), _) => info!("CC½ resolution fit failed: {e}"),
            (Some(Ok(_)), None) => {
                info!("CC½ resolution fit: CC½ does not fall to {CC_HALF_LIMIT} inside the data")
            }
            (Some(Ok(_)), Some(d)) => {
                info!(
                    "CC½ resolution fit: suggested resolution limit {d:.2} Å (CC½ = {CC_HALF_LIMIT})"
                )
            }
            (None, _) => {}
        }
    }

    /// Add the cut statistics, from `cut_at(d_min)`, where the limit lies
    /// inside the data.
    fn cut(
        mut self,
        stats: &Statistics,
        cut_at: impl FnOnce(f64) -> Result<Statistics, String>,
    ) -> Self {
        let last = stats.normal.bins.last().map(|b| b.d_min);
        if let (Some(d), Some(last)) = (self.d_min, last)
            && resolution::cut_applies(d, last)
        {
            match cut_at(d) {
                Ok(c) => self.cut = Some(c),
                Err(e) => self.cut_error = Some(e),
            }
        }
        self
    }

    fn to_json(&self) -> Value {
        let fit = match &self.fit {
            None => Value::Null,
            Some(Err(e)) => json!({"error": e}),
            Some(Ok(f)) => json!({
                "d_star_sq": f.d_star_sq,
                "y_obs": f.y_obs,
                "y_fit": f.y_fit,
                "params": f.params,
                "info": f.info,
                "nfev": f.nfev,
                "d_min": f.d_min,
            }),
        };
        json!({
            "source": match self.source {
                LimitSource::Fit => "cc_half_fit",
                LimitSource::DMin => "d_min",
                LimitSource::CutDMin => "cut_d_min",
            },
            "fit": fit,
            "d_min": self.d_min,
            "cut": self.cut.as_ref().map_or(Value::Null, Statistics::to_json),
            "cut_error": self.cut_error,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::merge::MASTER;

    fn params(assignments: &[&str]) -> Params {
        let a: Vec<String> = assignments.iter().map(|s| s.to_string()).collect();
        Params::from_value(&MASTER.resolve(&[], &a).unwrap().value).unwrap()
    }

    #[test]
    fn inputs_pair_in_order() {
        let paths = |names: &[&str]| names.iter().map(PathBuf::from).collect::<Vec<_>>();
        let pairs = pair_inputs(&paths(&["a.refl", "a.expt", "b.expt", "b.refl"])).unwrap();
        assert_eq!(
            pairs,
            [
                ("a.expt".into(), "a.refl".into()),
                ("b.expt".into(), "b.refl".into())
            ]
        );
        assert!(pair_inputs(&paths(&["a.expt"])).is_err());
        assert!(pair_inputs(&paths(&[])).is_err());
        assert!(pair_inputs(&paths(&["a.expt", "a.refl", "x.nxs"])).is_err());
    }

    #[test]
    fn settings_are_validated() {
        assert_eq!(validate(&params(&[])).unwrap(), Resolution::default());
        let r = validate(&params(&["d_min=1.5", "d_max=40"])).unwrap();
        assert_eq!((r.d_min, r.d_max), (Some(1.5), Some(40.0)));
        assert!(validate(&params(&["assess_space_group=True"])).is_err());
        let e = validate(&params(&["french_wilson.implementation=cctbx"])).unwrap_err();
        assert!(e.contains("not supported by quicken"), "{e}");
        assert!(
            validate(&params(&[
                "french_wilson.implementation=cctbx",
                "truncate=False"
            ]))
            .is_ok()
        );
        assert!(validate(&params(&["d_min=0"])).is_err());
        assert!(validate(&params(&["d_min=3", "d_max=2"])).is_err());
    }

    #[test]
    fn duplicates_are_found() {
        let ids = |names: &[&str]| names.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(duplicate(&ids(&["a", "b", "c"])), None);
        assert_eq!(duplicate(&ids(&["b", "a", "b"])), Some("b"));
        assert_eq!(duplicate(&ids(&["", ""])), None);
    }

    #[test]
    fn waves_need_distinct_labels() {
        assert!(check_wave_labels(&[0.97951, 0.97953]).is_ok());
        let e = check_wave_labels(&[1.000001, 1.000004]).unwrap_err();
        assert!(e.contains("1.00000"), "{e}");
    }

    #[test]
    fn names_are_taken_per_wave() {
        let names = |given: &[&str], waves| {
            let given: Vec<String> = given.iter().map(|s| s.to_string()).collect();
            wave_names(&given, waves, "NATIVE", "dataset")
        };
        assert_eq!(names(&["PEAK", "INFL"], 2), ["PEAK", "INFL"]);
        assert_eq!(names(&["X"], 2), ["X", "X"]);
        assert_eq!(names(&["A", "B"], 3), ["NATIVE", "NATIVE", "NATIVE"]);
        assert_eq!(names(&["A", "B"], 1), ["A"]);
        assert_eq!(names(&[], 2), ["NATIVE", "NATIVE"]);
    }

    /// Two crystals at 1.2 Å and 1.0 Å and one unassigned row, merged; with
    /// `second_bad` every row of the 1.2 Å crystal is a scaling outlier.
    fn merge_two_waves(name: &str, second_bad: bool) -> (PathBuf, Result<MergeResult, String>) {
        use quicken_reflection::{Column, ReflectionTable, flags};
        let dir = std::env::temp_dir().join(format!("quicken-waves-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let crystal = json!({
            "real_space_a": [50.0, 0.0, 0.0],
            "real_space_b": [0.0, 60.0, 0.0],
            "real_space_c": [0.0, 0.0, 70.0],
            "space_group_hall_symbol": " P 1",
        });
        let expt = json!({
            "__id__": "ExperimentList",
            "experiment": [
                {"identifier": "a", "crystal": 0, "beam": 0},
                {"identifier": "b", "crystal": 0, "beam": 1},
            ],
            "crystal": [crystal],
            "beam": [{"wavelength": 1.2}, {"wavelength": 1.0}],
        });
        std::fs::write(dir.join("in.expt"), expt.to_string()).unwrap();

        const ROWS: i32 = 60;
        let n = 2 * ROWS as usize + 1;
        let mut id = vec![-1];
        id.extend((0..2 * ROWS).map(|i| i / ROWS));
        let row_flags = id
            .iter()
            .map(|&i| {
                if second_bad && i == 0 {
                    flags::OUTLIER_IN_SCALING
                } else {
                    0
                }
            })
            .collect();
        // The second crystal's rows reach further, so each wave on its own
        // would count a different complete set.
        let hkl = (0..n as i32)
            .map(|i| {
                let reach = if i > ROWS { 2 } else { 1 };
                [1 + i % 3, i % 4, reach * (1 + i % 5)]
            })
            .collect();
        let value = (0..n).map(|i| 100.0 + (i % 7) as f64).collect();
        let mut t = ReflectionTable::new();
        t.insert("id", Column::Int(id)).unwrap();
        t.insert("flags", Column::SizeT(row_flags)).unwrap();
        t.insert("miller_index", Column::MillerIndex(hkl)).unwrap();
        t.insert("intensity.scale.value", Column::Double(value))
            .unwrap();
        t.insert("intensity.scale.variance", Column::Double(vec![4.0; n]))
            .unwrap();
        t.insert("inverse_scale_factor", Column::Double(vec![1.0; n]))
            .unwrap();
        t.identifiers = [(0, "a".to_string()), (1, "b".to_string())].into();
        quicken_reflection::refl::write(&dir.join("in.refl"), &[t]).unwrap();

        let at = |file: &str| dir.join(file).display().to_string();
        let p = params(&[
            "truncate=False",
            &format!("output.mtz={}", at("merged.mtz")),
            &format!("output.json={}", at("merged.json")),
            "output.dataset_names=PEAK INFL",
        ]);
        let inputs = [dir.join("in.expt"), dir.join("in.refl")];
        let result = run_impl(&p, &inputs, Some(1));
        (dir, result)
    }

    #[test]
    fn two_wavelengths_are_merged_apart() {
        let (dir, result) = merge_two_waves("ok", false);
        let waves = result.unwrap().waves;
        assert_eq!(
            waves.iter().map(|w| w.wavelength).collect::<Vec<_>>(),
            [1.0, 1.2]
        );
        assert!(dir.join("merged_1.00000.mtz").is_file());
        assert!(dir.join("merged_1.20000.mtz").is_file());
        let text = std::fs::read_to_string(dir.join("merged.json")).unwrap();
        let json: Value = serde_json::from_str(&text).unwrap();
        let free = |w: &str| json[w]["quicken"]["r_free_flags"].clone();
        for key in ["flag_max", "n_set"] {
            assert!(free("1.00000")[key].is_u64());
            assert_eq!(free("1.00000")[key], free("1.20000")[key], "{key}");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_failed_wave_leaves_no_mtz_or_json() {
        // The shorter wavelength merges first; the longer then has nothing.
        let (dir, result) = merge_two_waves("bad", true);
        let e = result.unwrap_err();
        assert!(e.contains("no reflections remain"), "{e}");
        assert!(!dir.join("merged_1.00000.mtz").exists());
        assert!(!dir.join("merged.json").exists());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
