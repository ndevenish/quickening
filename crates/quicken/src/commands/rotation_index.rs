//! Native `quicken index` for rotation sweeps, as `dials.index` with the FFT3D
//! search (docs/indexing.md §4.5): map the strong spots to reciprocal space,
//! estimate `max_cell`, search for basis vectors, score candidate crystals with
//! short static fits, then refine in shells of increasing resolution. Unsupported
//! settings fall back to the DIALS adapter (`refinement.rs`).

use std::path::{Path, PathBuf};
use std::time::Instant;

use dx2rs::{ExperimentKind, ExperimentList};
use phil_rs::Value;
use quicken_index::assign::assign_rotation;
use quicken_index::combinations::candidate_crystals;
use quicken_index::crystal::{Crystal, RefinedCrystal};
use quicken_index::linalg::{M3, V3, norm};
use quicken_index::max_cell::ice_ring_flags;
use quicken_index::rotation::{fft3d, max_cell, non_primitive, rank, sweep::Sweep};
use quicken_reflection::refl;
use quicken_reflection::table::{Column, ReflectionTable, flags};
use rayon::prelude::*;
use tracing::{info, warn};

use super::CommandResult;
use super::refinement::ROTATION_INDEX;
use super::static_refine::{
    Options, Outcome, Rows, fit_component, supported_refinement_path, unsupported_path,
};

const CENTROID_OUTLIER: u64 = 1 << 17;

/// `indexing` and `output` paths the native driver implements when changed.
fn supported_index_path(path: &str) -> bool {
    matches!(
        path,
        "indexing.nproc"
            | "indexing.min_cell_volume"
            | "indexing.min_cell"
            | "indexing.max_cell"
            | "indexing.index_assignment.simple.hkl_tolerance"
            | "indexing.refinement_protocol.n_macro_cycles"
            | "indexing.refinement_protocol.d_min_step"
            | "indexing.refinement_protocol.d_min_start"
            | "indexing.refinement_protocol.d_min_final"
            | "indexing.refinement_protocol.disable_unit_cell_volume_sanity_check"
            | "indexing.basis_vector_combinations.max_refine"
            | "indexing.basis_vector_combinations.sys_absent_threshold"
            | "indexing.basis_vector_combinations.xy_rmsd_threshold"
            | "indexing.basis_vector_combinations.n_indexed_threshold"
            | "indexing.fft3d.b_iso"
            | "indexing.fft3d.rmsd_cutoff"
            | "indexing.fft3d.peak_volume_cutoff"
            | "indexing.fft3d.reciprocal_space_grid.n_points"
            | "indexing.fft3d.reciprocal_space_grid.d_min"
            | "indexing.joint_indexing"
            | "indexing.known_symmetry.relative_length_tolerance"
            | "indexing.known_symmetry.absolute_angle_tolerance"
            | "indexing.known_symmetry.max_delta"
            | "indexing.multiple_lattice_search.recycle_unindexed_reflections_cutoff"
            | "indexing.multiple_lattice_search.minimum_angular_separation"
            | "output.experiments"
            | "output.reflections"
            | "output.log"
    ) || path.starts_with("indexing.max_cell_estimation.")
        || path.starts_with("indexing.basis_vector_combinations.weighted.")
        || supported_refinement_path(path)
}

/// Why the native driver cannot run these inputs, if it cannot.
pub fn unsupported(value: &Value, inputs: &[PathBuf]) -> Option<String> {
    let base = match ROTATION_INDEX.resolve(&[], &[]) {
        Ok(r) => r.value,
        Err(e) => return Some(e.to_string()),
    };
    if let Some(path) = unsupported_path(value, &base, &supported_index_path) {
        return Some(format!("option {path}"));
    }
    let opt = Options::new(value);
    let (ep, _) = match super::index::inputs_of(inputs) {
        Ok(p) => p,
        Err(e) => return Some(e),
    };
    let list = match dx2rs::serialize::read(ep) {
        Ok(l) => l,
        Err(e) => return Some(e.to_string()),
    };
    if list.len() > 1 && opt.get("indexing.joint_indexing") == &Value::Bool(true) {
        return Some("joint_indexing=True".into());
    }
    let mut imagesets = std::collections::BTreeSet::new();
    for e in &list.experiments {
        if list.kind(e) != ExperimentKind::Rotation {
            return Some("still experiments".into());
        }
        if e.crystal.is_some() {
            return Some("input crystal models".into());
        }
        if list.detector(e).is_none_or(|d| d.panels.len() != 1) {
            return Some("multi-panel detectors".into());
        }
        if list.goniometer(e).is_none() || list.beam(e).is_none() {
            return Some("experiments without beam or goniometer".into());
        }
        if !imagesets.insert(e.imageset) {
            return Some("several experiments per imageset".into());
        }
    }
    None
}

fn matrix(flat: [f64; 9]) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| flat[3 * i + j]))
}

pub(super) fn sweep_of(list: &ExperimentList, k: usize) -> Result<Sweep, String> {
    let e = &list.experiments[k];
    let beam = list.beam(e).ok_or("missing beam")?;
    let det = list.detector(e).ok_or("missing detector")?;
    let g = list.goniometer(e).ok_or("missing goniometer")?;
    let scan = list.scan(e).ok_or("missing scan")?;
    let panel = super::index::detector_geometry(det, beam.s0())?
        .panels
        .remove(0);
    Ok(Sweep {
        panel,
        s0: beam.s0(),
        axis: g.rotation_axis,
        fixed: matrix(g.fixed_rotation),
        setting: matrix(g.setting_rotation),
        osc_start: *scan
            .oscillation()
            .and_then(|v| v.first())
            .ok_or("missing oscillation")?,
        osc_width: scan.oscillation_width(),
        array_start: (scan.image_range[0] - 1) as f64,
        num_images: scan.num_images(),
    })
}

/// A list holding experiment `k` alone, with its own copies of the models.
pub(crate) fn single(list: &ExperimentList, k: usize) -> ExperimentList {
    let e = &list.experiments[k];
    let mut l = ExperimentList {
        imagesets: list.imagesets.clone(),
        ..Default::default()
    };
    let mut x = e.clone();
    x.beam = e.beam.map(|i| {
        l.beams.push(list.beams[i].clone());
        0
    });
    x.detector = e.detector.map(|i| {
        l.detectors.push(list.detectors[i].clone());
        0
    });
    x.goniometer = e.goniometer.map(|i| {
        l.goniometers.push(list.goniometers[i].clone());
        0
    });
    x.scan = e.scan.map(|i| {
        l.scans.push(list.scans[i].clone());
        0
    });
    x.crystal = None;
    x.profile = None;
    x.scaling_model = None;
    l.experiments.push(x);
    l
}

/// The strong spots of one sweep, in job order (rows of the input table).
struct Spots {
    rows: Vec<usize>,
    mm: Vec<V3>,
    var: Vec<V3>,
    s1: Vec<V3>,
    rlp: Vec<V3>,
    entering: Vec<bool>,
}

impl Spots {
    fn d(&self, i: usize) -> f64 {
        1. / norm(self.rlp[i])
    }

    fn remap(&mut self, sweep: &Sweep) {
        let (s1, rlp): (Vec<V3>, Vec<V3>) = self.mm.par_iter().map(|&m| sweep.rlp(m)).unzip();
        self.s1 = s1;
        self.rlp = rlp;
    }
}

/// The result of one sweep: its experiment list and per-spot outcome.
pub(super) struct Indexed {
    pub(super) list: ExperimentList,
    spots: Spots,
    pub(super) hkl: Vec<Option<[i32; 3]>>,
    outcome: Vec<Outcome>,
    /// `s1` and `rlp` when the last macro-cycle selected its reflections.
    s1: Vec<V3>,
    rlp: Vec<V3>,
    /// The last macro-cycle's RMSDs (mm, mm, rad).
    pub(super) rmsd: [f64; 3],
}

struct Settings<'a> {
    value: &'a Value,
    opt: Options<'a>,
}

impl Settings<'_> {
    fn number(&self, k: &str, default: f64) -> f64 {
        self.opt.number(k, default)
    }
    fn optional(&self, k: &str) -> Option<f64> {
        self.opt.optional(k)
    }

    /// `ModelEvaluation`'s refinement settings for candidate fits.
    fn candidate_options(&self) -> Options<'_> {
        let rpd = match self
            .opt
            .get("refinement.reflections.reflections_per_degree")
        {
            Value::Auto => 20.,
            _ => self
                .number("refinement.reflections.reflections_per_degree", 20.)
                .min(20.),
        };
        let mut o = self
            .shell_options()
            .with("refinement.refinery.max_iterations", Value::Int(4))
            .with(
                "refinement.reflections.reflections_per_degree",
                Value::Float(rpd),
            );
        if self.opt.get("refinement.reflections.outlier.block_width") == &Value::Auto {
            let iqr = self.number("refinement.reflections.outlier.tukey.iqr_multiplier", 1.5);
            o = o
                .with(
                    "refinement.reflections.outlier.separate_blocks",
                    Value::Bool(false),
                )
                .with(
                    "refinement.reflections.outlier.tukey.iqr_multiplier",
                    Value::Float(2. * iqr),
                );
        }
        o
    }

    /// Refinement settings in `refine_shells`: Tukey outliers for scans.
    fn shell_options(&self) -> Options<'_> {
        let o = Options::new(self.value);
        match self.opt.text("refinement.reflections.outlier.algorithm") {
            Some("auto") | None => o.with(
                "refinement.reflections.outlier.algorithm",
                Value::Str("tukey".into()),
            ),
            _ => o,
        }
    }
}

fn crystal_list(base: &ExperimentList, c: &Crystal) -> ExperimentList {
    let mut l = base.clone();
    l.crystals = vec![c.to_json()];
    l.experiments[0].crystal = Some(0);
    l
}

fn crystal_of(l: &ExperimentList) -> Result<Crystal, String> {
    Ok(RefinedCrystal::from_json(&l.crystals[0])?.basis)
}

/// Index one sweep (`Indexer.index` with `max_lattices=1`).
fn index_sweep(
    set: &Settings,
    base: ExperimentList,
    mut spots: Spots,
    bbox: Option<Vec<[i32; 6]>>,
    cell_limit: &mut Option<f64>,
) -> Result<Indexed, String> {
    let n = spots.rows.len();
    if n == 0 {
        return Err("No reflections left to index!".into());
    }
    let sweep = sweep_of(&base, 0)?;
    let phi: Vec<f64> = spots.mm.iter().map(|m| m[2]).collect();

    // max_cell
    let max_cell = match cell_limit.or_else(|| set.optional("indexing.max_cell")) {
        Some(v) => v,
        None => {
            let e = "indexing.max_cell_estimation";
            let mut keep: Vec<usize> = (0..n).collect();
            if set.opt.boolean(&format!("{e}.filter_ice")) {
                let ice = ice_ring_flags(&spots.rlp);
                keep.retain(|&i| !ice[i]);
                if keep.is_empty() {
                    return Err(
                        "No spots left for max cell analysis after ice-ring filtering".into(),
                    );
                }
            }
            if set.opt.boolean(&format!("{e}.filter_overlaps"))
                && let Some(b) = &bbox
            {
                let boxes: Vec<[i32; 6]> = keep.iter().map(|&i| b[i]).collect();
                let border = set.opt.int(&format!("{e}.overlaps_border"), 0) as i32;
                let overlap = max_cell::overlap_flags(&vec![0; boxes.len()], &boxes, border);
                keep = keep
                    .into_iter()
                    .zip(overlap)
                    .filter_map(|(i, o)| (!o).then_some(i))
                    .collect();
            }
            let options = max_cell::Options {
                multiplier: set.number(&format!("{e}.multiplier"), 1.3),
                step_size: set.number(&format!("{e}.step_size"), 45.),
                nn_per_bin: set.opt.int(&format!("{e}.nn_per_bin"), 5),
                max_height_fraction: set.number(&format!("{e}.max_height_fraction"), 0.25),
                log_binning: set.opt.text(&format!("{e}.histogram_binning")) != Some("linear"),
                percentile: set.optional(&format!("{e}.nearest_neighbor_percentile")),
            };
            let data = (
                keep.iter().map(|&i| spots.rlp[i]).collect(),
                keep.iter().map(|&i| phi[i].to_degrees()).collect(),
                keep.iter().map(|&i| spots.entering[i]).collect(),
            );
            let v = max_cell::max_cell(&[data], &options)?;
            info!("Found max_cell: {v:.1} Angstrom");
            v
        }
    };

    *cell_limit = Some(max_cell);
    // Basis vectors.
    let d_min_start = set.optional("indexing.refinement_protocol.d_min_start");
    let searched: Vec<usize> = (0..n)
        .filter(|&i| d_min_start.is_none_or(|d| spots.d(i) > d))
        .collect();
    let f = "indexing.fft3d";
    let mut fo = fft3d::Options::new(max_cell);
    fo.n_points = set
        .opt
        .int(&format!("{f}.reciprocal_space_grid.n_points"), 256);
    fo.d_min = set.optional(&format!("{f}.reciprocal_space_grid.d_min"));
    fo.b_iso = set.optional(&format!("{f}.b_iso"));
    fo.rmsd_cutoff = set.number(&format!("{f}.rmsd_cutoff"), 15.);
    fo.peak_volume_cutoff = set.number(&format!("{f}.peak_volume_cutoff"), 0.15);
    fo.min_cell = set.number("indexing.min_cell", 3.);
    let rlps: Vec<V3> = searched.iter().map(|&i| spots.rlp[i]).collect();
    let search = fft3d::search(&rlps, &fo)?;
    let mut d_min = d_min_start.unwrap_or_else(|| {
        searched
            .iter()
            .zip(&search.used)
            .filter(|(_, u)| **u)
            .map(|(&i, _)| spots.d(i))
            .fold(f64::INFINITY, f64::min)
    });
    info!("{} candidate basis vectors", search.vectors.len());

    // Candidate crystals.
    let tolerance = set.number("indexing.index_assignment.simple.hkl_tolerance", 0.3);
    let (start, end) = sweep.range();
    let first_turn =
        |i: usize| end - start <= std::f64::consts::TAU || phi[i] <= start + std::f64::consts::TAU;
    let pool_rows: Vec<usize> = (0..n)
        .filter(|&i| spots.d(i) > d_min && first_turn(i))
        .collect();
    let pool_rlp: Vec<V3> = pool_rows.iter().map(|&i| spots.rlp[i]).collect();
    let pool_phi: Vec<f64> = pool_rows.iter().map(|&i| phi[i]).collect();
    let max_refine = set
        .opt
        .int("indexing.basis_vector_combinations.max_refine", 50);
    let threshold = set.number(
        "indexing.basis_vector_combinations.sys_absent_threshold",
        0.9,
    );
    let min_volume = set.number("indexing.min_cell_volume", 25.);
    let mut prepared: Vec<(Crystal, Vec<Option<[i32; 3]>>)> = Vec::new();
    'candidates: for mut c in candidate_crystals(&search.vectors) {
        let assign = |c: &Crystal| -> Vec<Option<[i32; 3]>> {
            assign_rotation(&pool_rlp, Some(&pool_phi), &[*c], tolerance)
                .into_iter()
                .map(|a| a.map(|(_, h)| h))
                .collect()
        };
        let mut hkl = assign(&c);
        if hkl.iter().all(Option::is_none) {
            continue;
        }
        if threshold > 0. {
            loop {
                let indexed: Vec<[i32; 3]> = hkl.iter().flatten().copied().collect();
                if indexed.is_empty() {
                    break;
                }
                let Some(t) = non_primitive::detect(&indexed, threshold) else {
                    break;
                };
                c = match non_primitive::apply(&c, t) {
                    Some(c) => c,
                    None => continue 'candidates,
                };
                hkl = assign(&c);
            }
            if hkl.iter().all(Option::is_none) || c.volume() < min_volume {
                continue;
            }
        }
        prepared.push((c, hkl));
        if prepared.len() == max_refine {
            break;
        }
    }

    // Score the candidates with short static fits.
    let candidate_options = set.candidate_options();
    let n_indexed_threshold = set
        .opt
        .int("indexing.basis_vector_combinations.n_indexed_threshold", 5);
    let xy_threshold = set
        .optional("indexing.basis_vector_combinations.xy_rmsd_threshold")
        .unwrap_or(6.);
    let pixel = sweep.panel.pixel_size[0];
    let evaluated: Vec<Option<rank::Solution>> = prepared
        .par_iter()
        .map(|(c, hkl)| {
            let idx: Vec<usize> = (0..hkl.len()).filter(|&k| hkl[k].is_some()).collect();
            if idx.len() < n_indexed_threshold {
                return None;
            }
            let mut rows = Rows::from_parts(
                vec![(0..idx.len()).collect()],
                idx.iter().map(|&k| hkl[k].unwrap()).collect(),
                idx.iter().map(|&k| spots.mm[pool_rows[k]]).collect(),
                idx.iter().map(|&k| spots.var[pool_rows[k]]).collect(),
                idx.iter().map(|&k| spots.s1[pool_rows[k]]).collect(),
            );
            let mut l = crystal_list(&base, c);
            let mut results = vec![Outcome::excluded(); idx.len()];
            let fitted = fit_component(
                &mut l,
                &[0],
                &candidate_options,
                &mut rows,
                &mut results,
                false,
                false,
            )
            .ok()?;
            let r = fitted.rmsd();
            let xy = r[0].hypot(r[1]);
            (xy / pixel <= xy_threshold).then_some(rank::Solution {
                volume: c.volume(),
                rmsd_xy: xy,
                fraction_indexed: idx.len() as f64 / hkl.len() as f64,
            })
        })
        .collect();
    let kept: Vec<(usize, rank::Solution)> = evaluated
        .into_iter()
        .enumerate()
        .filter_map(|(i, s)| s.map(|s| (i, s)))
        .collect();
    if kept.is_empty() {
        return Err("No suitable lattice could be found.".into());
    }
    let w = "indexing.basis_vector_combinations.weighted";
    let weights = rank::Weights {
        power: set.opt.int(&format!("{w}.power"), 1) as i32,
        volume: set.number(&format!("{w}.volume_weight"), 1.),
        n_indexed: set.number(&format!("{w}.n_indexed_weight"), 1.),
        rmsd: set.number(&format!("{w}.rmsd_weight"), 1.),
    };
    let solutions: Vec<rank::Solution> = kept.iter().map(|(_, s)| *s).collect();
    let scores = rank::scores(&solutions, &weights);
    let best = rank::best(&solutions, &weights).unwrap();
    for ((i, s), score) in kept.iter().zip(&scores) {
        let p = prepared[*i].0.unit_cell();
        tracing::debug!(
            "candidate {:.2} {:.2} {:.2} {:.1} {:.1} {:.1}: volume {:.0}, {:.0}% indexed, rmsd_xy {:.3}, score {score:.2}",
            p[0],
            p[1],
            p[2],
            p[3],
            p[4],
            p[5],
            s.volume,
            100. * s.fraction_indexed,
            s.rmsd_xy
        );
    }
    let crystal = prepared[kept[best].0].0;
    info!(
        "Best of {} candidate solutions: {:.2?}",
        kept.len(),
        crystal.unit_cell()
    );

    // refine_shells
    let n_cycles = set
        .opt
        .int("indexing.refinement_protocol.n_macro_cycles", 5);
    let d_min_final = set.optional("indexing.refinement_protocol.d_min_final");
    let d_min_all = (0..n).map(|i| spots.d(i)).fold(f64::INFINITY, f64::min);
    let step = match set.opt.get("indexing.refinement_protocol.d_min_step") {
        Value::Auto | Value::None if n_cycles <= 1 => 0.,
        Value::Auto | Value::None => (d_min - d_min_all) / (n_cycles - 1) as f64,
        _ => set.number("indexing.refinement_protocol.d_min_step", 0.),
    };
    let shell_options = set.shell_options();
    let remap = !(set
        .opt
        .words("refinement.parameterisation.beam.fix")
        .contains(&"all")
        && set
            .opt
            .words("refinement.parameterisation.detector.fix")
            .contains(&"all"));
    let check_volume = !set
        .opt
        .boolean("indexing.refinement_protocol.disable_unit_cell_volume_sanity_check");
    let mut list = crystal_list(&base, &crystal);
    let mut last = None;
    for cycle in 0..n_cycles {
        if cycle > 0 && step > 0. {
            let mut d = (d_min - step).max(0.);
            if let Some(f) = d_min_final {
                d = d.max(f);
            }
            d_min = d;
            info!("Increasing resolution to {d_min:.2} Angstrom");
        }
        let inside: Vec<usize> = (0..n).filter(|&i| spots.d(i) > d_min).collect();
        let rl: Vec<V3> = inside.iter().map(|&i| spots.rlp[i]).collect();
        let ph: Vec<f64> = inside.iter().map(|&i| phi[i]).collect();
        let before = crystal_of(&list)?;
        let mut hkl = vec![None; n];
        for (k, a) in assign_rotation(&rl, Some(&ph), &[before], tolerance)
            .into_iter()
            .enumerate()
        {
            hkl[inside[k]] = a.map(|(_, h)| h);
        }
        let indexed: Vec<usize> = (0..n).filter(|&i| hkl[i].is_some()).collect();
        let mut rows = Rows::from_parts(
            vec![indexed.clone()],
            hkl.iter().map(|h| h.unwrap_or([0; 3])).collect(),
            spots.mm.clone(),
            spots.var.clone(),
            spots.s1.clone(),
        );
        let mut outcome = vec![Outcome::excluded(); n];
        let fitted = fit_component(
            &mut list,
            &[0],
            &shell_options,
            &mut rows,
            &mut outcome,
            true,
            false,
        )?;
        let after = crystal_of(&list)?;
        let change = (before.volume() - after.volume()).abs() / before.volume();
        if check_volume && change > 0.5 {
            return Err(format!(
                "Unrealistic unit cell volume increase during refinement of {:.1}%.",
                100. * change
            ));
        }
        info!(
            "Macro-cycle {}: {} indexed to {d_min:.2} Å, {} used, RMSDs {:.4?}; cell {:.3?}",
            cycle + 1,
            indexed.len(),
            fitted.observations,
            fitted.rmsd(),
            after.unit_cell()
        );
        let snapshot = (spots.s1.clone(), spots.rlp.clone());
        if remap {
            spots.remap(&sweep_of(&list, 0)?);
        }
        last = Some((hkl, outcome, snapshot, fitted.rmsd()));
        if cycle >= 2 && d_min_final == Some(d_min) {
            break;
        }
    }
    let (hkl, outcome, (s1, rlp), rmsd) = last.ok_or("None of the experiments could refine.")?;
    Ok(Indexed {
        list,
        spots,
        hkl,
        outcome,
        s1,
        rlp,
        rmsd,
    })
}

/// The spots `rows` of the single sweep in `base`, mapped to reciprocal space.
/// `may_enter[r]`: whether row `r` can be flagged entering (DIALS: `id == 0`).
fn spots_of(
    sweep: &Sweep,
    rows: Vec<usize>,
    px: &[V3],
    px_var: &[V3],
    may_enter: impl Fn(usize) -> bool,
) -> Spots {
    let (mm, var): (Vec<V3>, Vec<V3>) = rows
        .iter()
        .map(|&r| sweep.centroid_mm(px[r], px_var[r]))
        .unzip();
    let mut spots = Spots {
        entering: Vec::new(),
        s1: Vec::new(),
        rlp: Vec::new(),
        mm,
        var,
        rows,
    };
    spots.remap(sweep);
    spots.entering = spots
        .rows
        .iter()
        .zip(&spots.s1)
        .map(|(&r, &s1)| may_enter(r) && sweep.entering(s1))
        .collect();
    spots
}

/// Assign all strong spots to an already refined candidate. Use the same
/// fractional-index tolerance and duplicate handling as the shell fits.
pub(super) fn assign_spots(
    value: &Value,
    list: &ExperimentList,
    rows: &[usize],
    px: &[V3],
    var: &[V3],
) -> Result<Vec<Option<[i32; 3]>>, String> {
    let sweep = sweep_of(list, 0)?;
    let crystal = crystal_of(list)?;
    let (rlp, phi): (Vec<_>, Vec<_>) = rows
        .par_iter()
        .map(|&r| {
            let (mm, _) = sweep.centroid_mm(px[r], var[r]);
            (sweep.rlp(mm).1, mm[2])
        })
        .unzip();
    let settings = Settings {
        value,
        opt: Options::new(value),
    };
    let tolerance = settings.number("indexing.index_assignment.simple.hkl_tolerance", 0.3);
    Ok(assign_rotation(&rlp, Some(&phi), &[crystal], tolerance)
        .into_iter()
        .map(|a| a.map(|(_, h)| h))
        .collect())
}

/// Index the strong spots `rows` (pixel centroids `px`, variances `px_var`) of the
/// single sweep in `base` (its experiment 0) as native rotation indexing does, with
/// the rotation-index parameters `value`: the check by indexing of
/// `search_beam_position`. `hkl` follows `rows`.
pub(super) fn index_spots(
    value: &Value,
    base: ExperimentList,
    rows: Vec<usize>,
    px: &[V3],
    px_var: &[V3],
    boxes: Option<Vec<[i32; 6]>>,
    cell_limit: &mut Option<f64>,
) -> Result<Indexed, String> {
    let set = Settings {
        value,
        opt: Options::new(value),
    };
    let sweep = sweep_of(&base, 0)?;
    let spots = spots_of(&sweep, rows, px, px_var, |_| true);
    index_sweep(&set, base, spots, boxes, cell_limit)
}

fn col<'a>(t: &'a ReflectionTable, name: &str) -> Result<&'a Column, String> {
    t.get(name)
        .ok_or_else(|| format!("the reflections have no {name} column"))
}

pub fn run(value: &Value, inputs: &[PathBuf], workers: Option<usize>) -> CommandResult {
    run_checked(value, inputs, workers, None)
}

/// The one-sweep driver can verify the full indexing before writing it.
pub(super) fn run_checked(
    value: &Value,
    inputs: &[PathBuf],
    workers: Option<usize>,
    mut beam: Option<(
        &crate::params::search_beam_position::Params,
        &mut Option<super::beam_search_file::SweepSearch>,
    )>,
) -> CommandResult {
    let started = Instant::now();
    let opt = Options::new(value);
    let (ep, rp) = super::index::inputs_of(inputs)?;
    let list = dx2rs::serialize::read(ep).map_err(|e| format!("{}: {e}", ep.display()))?;
    if list.len() > 1 && opt.get("indexing.joint_indexing") != &Value::Bool(false) {
        return Err("Unable to set joint_indexing automatically: set 'joint_indexing=True' for multi-axis data from a single crystal or 'joint_indexing=False' for data from multiple samples".into());
    }
    let threads = workers.unwrap_or_else(|| opt.int("indexing.nproc", 1));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| e.to_string())?;
    // Shoeboxes are only carried to the output, so they are decoded there,
    // once, for the output order.
    let (table, deferred) = pool
        .install(|| refl::read_deferring(rp, |name| name == "shoebox"))
        .map_err(|e| e.to_string())?;
    let (Column::Int(ids), Column::Vec3Double(px), Column::Vec3Double(px_var)) = (
        col(&table, "id")?,
        col(&table, "xyzobs.px.value")?,
        col(&table, "xyzobs.px.variance")?,
    ) else {
        return Err("unexpected column types in the reflections".into());
    };
    let input_flags = match table.get("flags") {
        Some(Column::SizeT(v)) => v.clone(),
        _ => vec![flags::STRONG; table.nrows()],
    };
    let any_strong = input_flags.iter().any(|f| f & flags::STRONG != 0);
    let imageset_id: Vec<i32> = match table.get("imageset_id") {
        Some(Column::Int(v)) => v.clone(),
        _ => ids.clone(),
    };
    let bbox = match table.get("bbox") {
        Some(Column::Int6(b)) => Some(b),
        _ => None,
    };
    let set = Settings {
        value,
        opt: Options::new(value),
    };
    let mut results = Vec::new();
    for k in 0..list.len() {
        let base = single(&list, k);
        let index_from = |base: ExperimentList, cell_limit: &mut Option<f64>| {
            pool.install(|| {
                let sweep = sweep_of(&base, 0)?;
                let rows: Vec<usize> = (0..table.nrows())
                    .filter(|&r| {
                        imageset_id[r] == k as i32
                            && (!any_strong || input_flags[r] & flags::STRONG != 0)
                    })
                    .collect();
                // DIALS flags entering by `id == experiment index` within each job, so
                // spots of later sweeps never enter.
                let spots = spots_of(&sweep, rows, px, px_var, |r| ids[r] == 0);
                let boxes = bbox.map(|b| spots.rows.iter().map(|&r| b[r]).collect());
                index_sweep(&set, base, spots, boxes, cell_limit)
            })
        };
        if list.len() > 1 {
            info!("Indexing imageset id {k} ({}/{})", k + 1, list.len());
        }
        let header_start = Instant::now();
        let mut cell_limit = None;
        let mut result = index_from(base, &mut cell_limit);
        if let Some((params, report)) = &mut beam {
            use super::beam_search_file::Confidence;
            let data = super::beam_search::table_spots(&table)?;
            let decision = pool.install(|| {
                super::beam_search::search_sweep(
                    params,
                    value,
                    &list,
                    k,
                    &data,
                    Some((&result, header_start, cell_limit)),
                )
            })?;
            let confidence = decision.report.confidence;
            info!("Beam centre: {confidence:?}");
            **report = Some(decision.report);
            match confidence {
                Confidence::Failed => return Err("no beam centre passed verification".into()),
                Confidence::HeaderVerified | Confidence::Unverified => {}
                Confidence::Single | Confidence::Agreed => {
                    let mut corrected = single(&list, k);
                    let chosen = decision.chosen.expect("verified candidate");
                    corrected.beams = chosen.beams;
                    corrected.detectors = chosen.detectors;
                    result = index_from(corrected, &mut None);
                }
            }
        }
        match result {
            Ok(r) => results.push((k, r)),
            Err(e) if list.len() > 1 => warn!("{e}"),
            Err(e) => return Err(e),
        }
    }
    if results.is_empty() {
        return Err("No suitable lattice could be found.".into());
    }

    // Combine: one experiment per sweep; indexed rows then unindexed per sweep.
    let mut out = ExperimentList {
        history: list.history.clone(),
        imagesets: list.imagesets.clone(),
        ..Default::default()
    };
    let mut order = Vec::new();
    let mut new_id = Vec::new();
    let mut hkl_out = Vec::new();
    let mut flags_out = Vec::new();
    let mut iset_out = Vec::new();
    let (mut mm_out, mut var_out, mut s1_out, mut rlp_out) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut cal_mm, mut cal_px, mut entering_out) = (Vec::new(), Vec::new(), Vec::new());
    let mut identifiers = std::collections::BTreeMap::new();
    for (k, r) in &results {
        let l = &r.list;
        let mut e = l.experiments[0].clone();
        e.identifier = dx2rs::identifier::new();
        let id = out.len() as i32;
        identifiers.insert(id as u64, e.identifier.clone());
        out.beams.push(l.beams[0].clone());
        e.beam = Some(out.beams.len() - 1);
        out.detectors.push(l.detectors[0].clone());
        e.detector = Some(out.detectors.len() - 1);
        out.goniometers.push(l.goniometers[0].clone());
        e.goniometer = Some(out.goniometers.len() - 1);
        out.scans.push(l.scans[0].clone());
        e.scan = Some(out.scans.len() - 1);
        out.crystals.push(l.crystals[0].clone());
        e.crystal = Some(out.crystals.len() - 1);
        out.experiments.push(e);
        let n = r.spots.rows.len();
        let indexed = (0..n).filter(|&i| r.hkl[i].is_some());
        let unindexed = (0..n).filter(|&i| r.hkl[i].is_none());
        for i in indexed.chain(unindexed) {
            let row = r.spots.rows[i];
            order.push(row);
            let o = &r.outcome[i];
            let mut f =
                input_flags[row] & !(flags::INDEXED | flags::USED_IN_REFINEMENT | CENTROID_OUTLIER);
            iset_out.push(*k as i32);
            mm_out.push(r.spots.mm[i]);
            var_out.push(r.spots.var[i]);
            s1_out.push(r.s1[i]);
            rlp_out.push(r.rlp[i]);
            match r.hkl[i] {
                Some(h) => {
                    f |= flags::INDEXED;
                    if o.used() {
                        f |= flags::USED_IN_REFINEMENT;
                    }
                    if o.outlier() {
                        f |= CENTROID_OUTLIER;
                    }
                    new_id.push(id);
                    hkl_out.push(h);
                    let (cal, entering) = o
                        .pred
                        .map_or(([0.; 3], r.spots.entering[i]), |p| (p.value, p.entering));
                    cal_mm.push(cal);
                    cal_px.push(if o.pred.is_some() { o.px } else { [0.; 3] });
                    entering_out.push(entering);
                }
                None => {
                    new_id.push(-1);
                    hkl_out.push([0; 3]);
                    cal_mm.push([0.; 3]);
                    cal_px.push([0.; 3]);
                    entering_out.push(r.spots.entering[i]);
                }
            }
            flags_out.push(f);
        }
    }
    let mut t = ReflectionTable::new();
    for (name, c) in table.columns() {
        t.insert(name, c.select(&order))?;
    }
    t.insert("id", Column::Int(new_id))?;
    t.insert("miller_index", Column::MillerIndex(hkl_out))?;
    t.insert("flags", Column::SizeT(flags_out))?;
    t.insert("imageset_id", Column::Int(iset_out))?;
    t.insert("xyzobs.mm.value", Column::Vec3Double(mm_out))?;
    t.insert("xyzobs.mm.variance", Column::Vec3Double(var_out))?;
    t.insert("s1", Column::Vec3Double(s1_out))?;
    t.insert("rlp", Column::Vec3Double(rlp_out))?;
    t.insert("entering", Column::Bool(entering_out))?;
    t.insert("xyzcal.mm", Column::Vec3Double(cal_mm))?;
    t.insert("xyzcal.px", Column::Vec3Double(cal_px))?;
    t.identifiers = identifiers;
    let assigned = t.get("id").map_or(0, |c| match c {
        Column::Int(v) => v.iter().filter(|&&i| i >= 0).count(),
        _ => 0,
    });
    info!(
        "Indexed {assigned} of {} reflections in {} experiments ({:.2} s)",
        t.nrows(),
        out.len(),
        started.elapsed().as_secs_f64()
    );
    for (i, c) in out.crystals.iter().enumerate() {
        if let Ok(c) = RefinedCrystal::from_json(c) {
            info!("Experiment {i}: unit cell {:.3?}", c.basis.unit_cell());
        }
    }
    if let Some(path) = opt.text("output.experiments") {
        dx2rs::serialize::write(&mut out, Path::new(path), "quicken.index", crate::VERSION)
            .map_err(|e| format!("{path}: {e}"))?;
        info!("Saved indexed experiments to {path}");
    }
    if let Some(path) = opt.text("output.reflections") {
        pool.install(|| refl::write_with_deferred(Path::new(path), t, &deferred, Some(&order)))
            .map_err(|e| e.to_string())?;
        info!("Saved indexed reflections to {path}");
    }
    Ok(())
}
