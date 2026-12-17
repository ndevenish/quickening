//! Observation preparation for joint KB scaling of stills.

pub mod error_model;
pub mod groups;
pub mod objective;
pub mod outlier;
pub mod pipeline;
pub mod refinery;
pub mod rotation;

use std::collections::{HashMap, HashSet};
use std::path::Path;

use dx2rs::ExperimentList;
use dx2rs::model::ExperimentKind;
use quicken_reflection::{Column, ReflectionTable, flags};

const EXCLUDED: u64 = flags::USER_EXCLUDED_IN_SCALING | flags::EXCLUDED_FOR_SCALING;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceRow {
    pub pair: usize,
    pub row: usize,
}

#[derive(Debug, Clone)]
pub struct Observation {
    pub source: SourceRow,
    pub hkl: [i32; 3],
    pub flags: u64,
    pub intensity: f64,
    pub variance: f64,
    pub d: f64,
    pub inverse_scale: f64,
    /// The (summed, if combined) partiality of the row, as used by the error-model
    /// "stills" filter — the representative row's partiality.
    pub partiality: f64,
    /// The current outlier mask: false at preparation (DIALS clears the
    /// input flags), then each rejection round's result.
    pub outlier: bool,
    /// Intensity-range selection before the outlier mask.
    pub selected: bool,
}

impl Observation {
    pub fn suitable(&self) -> bool {
        self.flags & EXCLUDED == 0
    }

    pub fn fit(&self) -> bool {
        self.selected && !self.outlier
    }
}

#[derive(Debug)]
pub struct Dataset {
    pub identifier: String,
    pub k: f64,
    pub b: f64,
    pub warm: bool,
    /// The per-crystal space group hall symbol (shared across datasets).
    pub space_group_hall_symbol: String,
    /// The per-crystal unit cell as `(a, b, c, alpha, beta, gamma)` in degrees,
    /// reconstructed from the crystal's real-space vectors the way dxtbx does
    /// (unclamped `acos`, `rad_as_deg` conversion).
    pub unit_cell: [f64; 6],
    pub observations: Vec<Observation>,
    /// Additional source rows for combined partials, keyed by representative row in this pair.
    pub combined_partials: HashMap<usize, Vec<usize>>,
}

/// Reconstruct the double6 unit cell parameters from the crystal's
/// `real_space_a/b/c` vectors, matching the dxtbx C++ `Crystal::set_unit_cell`
/// chain bit-for-bit: `a, b, c` are the vector lengths and the angles are
/// `rad_as_deg(std::acos(dot / (|u| |v|)))`, unclamped.
fn unit_cell_parameters(crystal: &serde_json::Value) -> Result<[f64; 6], String> {
    let read_vec = |key: &str| -> Result<[f64; 3], String> {
        let arr = crystal
            .get(key)
            .and_then(|v| v.as_array())
            .filter(|a| a.len() == 3)
            .ok_or_else(|| format!("missing {key} (a 3-element vector)"))?;
        let mut out = [0.0; 3];
        for (i, v) in arr.iter().enumerate() {
            out[i] = v.as_f64().ok_or_else(|| format!("bad {key}[{i}]"))?;
        }
        Ok(out)
    };
    Ok(unit_cell_from_vectors(
        read_vec("real_space_a")?,
        read_vec("real_space_b")?,
        read_vec("real_space_c")?,
    ))
}

/// The unit cell parameters of real-space vectors `a, b, c`, as dxtbx's
/// `Crystal::set_unit_cell` computes them: the vector lengths, and the angles
/// as `rad_as_deg(acos(dot / (|u| |v|)))`, unclamped. The dot products are the
/// plain left-to-right sums (an x86-64 dxtbx); [`dxtbx_unit_cell_from_vectors`]
/// follows the platform.
pub fn unit_cell_from_vectors(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 6] {
    cell_from_vectors(a, b, c, false)
}

/// [`unit_cell_from_vectors`] as dxtbx computes it on this platform: scitbx's
/// `vec3` dot product (`result += lhs[i] * rhs[i]` from zero) is contracted by
/// GCC into `fma(z, z', fma(y, y', x·x'))` on linux-aarch64, so the lengths and
/// angles can differ from the plain sums in the last bit (merge parity record,
/// packets 2 and 6). The merge uses this: French–Wilson's bins are sensitive
/// to the median cell's last bit.
pub fn dxtbx_unit_cell_from_vectors(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 6] {
    cell_from_vectors(a, b, c, cfg!(target_arch = "aarch64"))
}

fn cell_from_vectors(a: [f64; 3], b: [f64; 3], c: [f64; 3], fused: bool) -> [f64; 6] {
    let pi_180 = f64::atan(1.0) / 45.0;
    let dot = |u: [f64; 3], v: [f64; 3]| -> f64 {
        if fused {
            u[2].mul_add(v[2], u[1].mul_add(v[1], u[0] * v[0]))
        } else {
            u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
        }
    };
    let length = |v: [f64; 3]| dot(v, v).sqrt();
    let angle = |u: [f64; 3], v: [f64; 3]| -> f64 {
        f64::acos(dot(u, v) / (length(u) * length(v))) / pi_180
    };
    [
        length(a),
        length(b),
        length(c),
        angle(b, c),
        angle(c, a),
        angle(a, b),
    ]
}

#[derive(Debug, Default)]
pub struct Prepared {
    pub space_group_hall_symbol: String,
    /// Number of input file pairs read.
    pub files: usize,
    pub datasets: Vec<Dataset>,
    pub dropped: Vec<String>,
    /// Every input experiment's mean `intensity.sum.value` over its
    /// `integrated_sum` rows and its row count, in input order (dropped ones
    /// included): DIALS' input to `small_scale_cutoff=Auto` against a reference.
    pub sum_intensity_means: Vec<(f64, usize)>,
    /// The smallest `d` over every input experiment's rows (dropped ones
    /// included): the resolution DIALS computes a model reference to.
    pub min_d: Option<f64>,
}

/// The reflection columns preparation reads; the rest are not decoded.
pub const PREPARE_COLUMNS: &[&str] = &[
    "id",
    "flags",
    "miller_index",
    "intensity.sum.value",
    "intensity.sum.variance",
    "d",
    "lp",
    "qe",
    "dqe",
    "partiality",
    "partiality.inv.variance",
    "partial_id",
    "intensity.prf.variance",
    "intensity.scale.variance",
    "inverse_scale_factor",
];

/// Read the experiment lists, then [`prepare`] the pairs.
pub fn prepare_pairs(pairs: &[(impl AsRef<Path>, impl AsRef<Path>)]) -> Result<Prepared, String> {
    let lists = pairs
        .iter()
        .map(|(expt, _)| {
            let expt = expt.as_ref();
            dx2rs::serialize::read(expt).map_err(|e| format!("{}: {e}", expt.display()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let refls: Vec<&Path> = pairs.iter().map(|(_, refl)| refl.as_ref()).collect();
    prepare(&lists, &refls)
}

/// Prepare the observations of paired experiment lists and reflection files,
/// reading one reflection file at a time and only [`PREPARE_COLUMNS`]. Numeric
/// reflection IDs are local to the pair.
pub fn prepare(
    lists: &[ExperimentList],
    refls: &[impl AsRef<Path> + Sync],
) -> Result<Prepared, String> {
    prepare_inputs(lists, refls, false)
}

/// [`prepare`] for scaling against a reference, where scaled (warm) and
/// unscaled (cold) KB models may be mixed: each crystal is fitted alone.
pub fn prepare_for_reference(
    lists: &[ExperimentList],
    refls: &[impl AsRef<Path> + Sync],
) -> Result<Prepared, String> {
    prepare_inputs(lists, refls, true)
}

/// One input experiment as [`prepare_pair`] leaves it: the checks that span
/// pairs (identifiers, space group, warm or cold) are made when the pairs are
/// merged, in input order.
struct PreparedExperiment {
    name: String,
    space_group: String,
    warm: bool,
    sum_intensity_mean: (f64, usize),
    min_d: Option<f64>,
    /// `None` if the experiment has no rows to fit (it is dropped).
    dataset: Option<Dataset>,
}

/// Read one pair's reflections and prepare each of its experiments.
fn prepare_pair(
    pair: usize,
    list: &ExperimentList,
    refl: &Path,
) -> Result<Vec<PreparedExperiment>, String> {
    let table = quicken_reflection::refl::read_table(refl, |name| PREPARE_COLUMNS.contains(&name))
        .map_err(|e| e.to_string())?;
    let columns = Input::new(&table).map_err(|e| format!("{}: {e}", refl.display()))?;
    let mut rows = HashMap::<u64, Vec<usize>>::new();
    for (row, &id) in columns.id.iter().enumerate() {
        if id == -1 {
            continue;
        }
        if id < 0 || !table.identifiers.contains_key(&(id as u64)) {
            return Err(format!("{} row {row} has unmapped id {id}", refl.display()));
        }
        rows.entry(id as u64).or_default().push(row);
    }
    let ids: HashMap<_, _> = table
        .identifiers
        .iter()
        .map(|(&id, name)| (name.as_str(), id))
        .collect();
    if ids.len() != table.identifiers.len() || ids.len() != list.len() {
        return Err(format!(
            "{} and its experiment list (pair {pair}) have inconsistent identifier maps",
            refl.display()
        ));
    }
    let mut out = Vec::with_capacity(list.experiments.len());
    for experiment in &list.experiments {
        let name = &experiment.identifier;
        let Some(id) = ids.get(name.as_str()) else {
            return Err(format!(
                "{} has no reflection ID for {name:?}",
                refl.display()
            ));
        };
        if name.is_empty() {
            return Err(format!("empty or duplicate experiment identifier {name:?}"));
        }
        if list.kind(experiment) != ExperimentKind::Still {
            return Err(format!("{name}: only stills are supported"));
        }
        let Some(crystal) = experiment.crystal.and_then(|i| list.crystals.get(i)) else {
            return Err(format!("{name}: missing crystal"));
        };
        let group = crystal["space_group_hall_symbol"]
            .as_str()
            .ok_or_else(|| format!("{name}: missing crystal space group"))?;
        let unit_cell = unit_cell_parameters(crystal).map_err(|e| format!("{name}: {e}"))?;
        let (k, b, warm) = match experiment.scaling_model {
            Some(i) => {
                let model = &list.scaling_models[i];
                if model["__id__"] != "KB" {
                    return Err(format!("{name}: only KB scaling models are supported"));
                }
                let parameter = |component: &str| {
                    model[component]["parameters"]
                        .as_array()
                        .filter(|p| p.len() == 1)
                        .and_then(|p| p[0].as_f64())
                        .ok_or_else(|| format!("{name}: expected one KB {component} parameter"))
                };
                (parameter("scale")?, parameter("decay")?, true)
            }
            None => (1.0, 0.0, false),
        };
        let mut dataset = Dataset {
            identifier: name.clone(),
            k,
            b,
            warm,
            space_group_hall_symbol: group.to_owned(),
            unit_cell,
            observations: Vec::new(),
            combined_partials: HashMap::new(),
        };
        let rows = rows.remove(id).unwrap_or_default();
        let sum_intensity_mean = columns.sum_intensity_mean(&rows);
        let mut min_d: Option<f64> = None;
        for &row in &rows {
            let d = columns.d[row];
            min_d = Some(min_d.map_or(d, |m| m.min(d)));
        }
        columns
            .prepare(pair, rows, &mut dataset)
            .map_err(|e| format!("{name}: {e}"))?;
        let fit = dataset.observations.iter().any(Observation::fit);
        out.push(PreparedExperiment {
            name: name.clone(),
            space_group: group.to_owned(),
            warm,
            sum_intensity_mean,
            min_d,
            dataset: fit.then_some(dataset),
        });
    }
    Ok(out)
}

fn prepare_inputs(
    lists: &[ExperimentList],
    refls: &[impl AsRef<Path> + Sync],
    allow_mixed: bool,
) -> Result<Prepared, String> {
    use rayon::prelude::*;
    if lists.is_empty() {
        return Err("scaling requires at least one input pair".into());
    }
    if lists.len() != refls.len() {
        return Err("expected one reflection file per experiment list".into());
    }
    // The pairs are independent: prepare them in parallel, then merge them in
    // input order, so the result does not depend on the thread count.
    let pairs: Vec<Result<Vec<PreparedExperiment>, String>> = lists
        .par_iter()
        .zip(refls.par_iter())
        .enumerate()
        .map(|(pair, (list, refl))| prepare_pair(pair, list, refl.as_ref()))
        .collect();
    let mut prepared = Prepared {
        files: lists.len(),
        ..Default::default()
    };
    let mut seen = HashSet::new();
    let mut space_group: Option<String> = None;
    let mut warm_state = None;
    for experiments in pairs {
        for experiment in experiments? {
            let name = experiment.name;
            if !seen.insert(name.clone()) {
                return Err(format!("empty or duplicate experiment identifier {name:?}"));
            }
            if *space_group.get_or_insert_with(|| experiment.space_group.clone())
                != experiment.space_group
            {
                return Err(format!("{name}: inconsistent crystal space group"));
            }
            if !allow_mixed && *warm_state.get_or_insert(experiment.warm) != experiment.warm {
                return Err("mixed scaled and unscaled KB inputs require targeted scaling".into());
            }
            prepared
                .sum_intensity_means
                .push(experiment.sum_intensity_mean);
            if let Some(d) = experiment.min_d {
                prepared.min_d = Some(prepared.min_d.map_or(d, |m| m.min(d)));
            }
            match experiment.dataset {
                Some(dataset) => prepared.datasets.push(dataset),
                None => prepared.dropped.push(name),
            }
        }
    }
    prepared.space_group_hall_symbol =
        space_group.ok_or("scaling requires at least one crystal")?;
    Ok(prepared)
}

struct Input<'a> {
    id: &'a [i32],
    flags: &'a [u64],
    hkl: &'a [[i32; 3]],
    intensity: &'a [f64],
    variance: &'a [f64],
    d: &'a [f64],
    lp: Option<&'a [f64]>,
    qe: Option<&'a [f64]>,
    partiality: Option<&'a [f64]>,
    partiality_inv_var: Option<&'a [f64]>,
    partial_id: Option<&'a [u64]>,
    prf_var: Option<&'a [f64]>,
    scale_var: Option<&'a [f64]>,
    inverse_scale: Option<&'a [f64]>,
}

impl<'a> Input<'a> {
    fn new(table: &'a ReflectionTable) -> Result<Self, String> {
        macro_rules! required {
            ($kind:ident, $name:literal) => {
                match table.get($name) {
                    Some(Column::$kind(values)) => values,
                    _ => return Err(format!("expected {} column {}", stringify!($kind), $name)),
                }
            };
        }
        macro_rules! optional {
            ($kind:ident, $name:literal) => {
                if table.get($name).is_some() {
                    Some(required!($kind, $name).as_slice())
                } else {
                    None
                }
            };
        }
        Ok(Self {
            id: required!(Int, "id"),
            flags: required!(SizeT, "flags"),
            hkl: required!(MillerIndex, "miller_index"),
            intensity: required!(Double, "intensity.sum.value"),
            variance: required!(Double, "intensity.sum.variance"),
            d: required!(Double, "d"),
            lp: optional!(Double, "lp"),
            qe: if table.get("qe").is_some() {
                optional!(Double, "qe")
            } else {
                optional!(Double, "dqe")
            },
            partiality: optional!(Double, "partiality"),
            partiality_inv_var: optional!(Double, "partiality.inv.variance"),
            partial_id: optional!(SizeT, "partial_id"),
            prf_var: optional!(Double, "intensity.prf.variance"),
            scale_var: optional!(Double, "intensity.scale.variance"),
            inverse_scale: optional!(Double, "inverse_scale_factor"),
        })
    }

    /// `flex.mean` of `intensity.sum.value` over the `integrated_sum` rows (NaN
    /// if there are none), and the row count.
    fn sum_intensity_mean(&self, rows: &[usize]) -> (f64, usize) {
        let mut sum = 0.0;
        let mut n = 0usize;
        for &row in rows {
            if self.flags[row] & flags::INTEGRATED_SUM != 0 {
                sum += self.intensity[row];
                n += 1;
            }
        }
        (if n == 0 { f64::NAN } else { sum / n as f64 }, rows.len())
    }

    fn prepare(&self, pair: usize, rows: Vec<usize>, dataset: &mut Dataset) -> Result<(), String> {
        let value = |column: Option<&[f64]>, row, default| column.map_or(default, |c| c[row]);
        let mut partials = HashMap::<u64, Vec<usize>>::new();
        if let (Some(partiality), Some(ids)) = (self.partiality, self.partial_id) {
            for &row in &rows {
                if partiality[row] < 0.99
                    && self.variance[row] > 0.0
                    && value(self.prf_var, row, 1.0) > 0.0
                    && value(self.scale_var, row, 1.0) > 0.0
                {
                    partials.entry(ids[row]).or_default().push(row);
                }
            }
        }
        let mut absorbed = HashSet::new();
        for parts in partials.into_values().filter(|parts| parts.len() > 1) {
            absorbed.extend(parts[1..].iter().copied());
            dataset
                .combined_partials
                .insert(parts[0], parts[1..].to_vec());
        }
        let reset_inverse_scale = rows
            .iter()
            .filter(|r| !absorbed.contains(r))
            .all(|&r| value(self.inverse_scale, r, 0.0) == 0.0);
        dataset.observations.reserve(rows.len() - absorbed.len());
        let mut any_passes_cut = false;
        for row in rows {
            let lp = value(self.lp, row, 1.0);
            let qe = value(self.qe, row, 1.0);
            let mut partiality = value(self.partiality, row, 1.0);
            let mut raw = self.intensity[row];
            let mut raw_var = self.variance[row];
            // DIALS' `prepare_input` unsets `bad_for_scaling` (which includes
            // `outlier_in_scaling`) on every input row, so a scaled (warm)
            // model starts with no outliers either: the input flag is dropped.
            let mut row_flags =
                self.flags[row] & !(EXCLUDED | flags::OUTLIER_IN_SCALING | flags::SCALED);
            if partiality < 0.25 {
                row_flags |= flags::USER_EXCLUDED_IN_SCALING;
            }
            // Export filtering uses division, then the scaler applies its own corrections.
            let cut_correction = (1.0 / qe) * lp / partiality;
            let cut_isigi = (raw * cut_correction) / (raw_var * cut_correction.powi(2)).sqrt();
            if row_flags & flags::INTEGRATED_SUM == 0
                || raw_var <= 0.0
                || qe <= 0.0
                || partiality < 0.25
                || cut_isigi < -5.0
            {
                row_flags |= flags::EXCLUDED_FOR_SCALING;
            } else {
                any_passes_cut = true;
            }
            if absorbed.contains(&row) {
                continue;
            }
            if let Some(parts) = dataset.combined_partials.get(&row) {
                for &part in parts {
                    raw += self.intensity[part];
                    raw_var += self.variance[part];
                    partiality += self.partiality.unwrap()[part];
                }
            }
            let prescale = lp * if qe > 0.0 { 1.0 / qe } else { 1.0 };
            let inv_partiality = if partiality > 0.0 {
                1.0 / partiality
            } else {
                1.0
            };
            let observed_partiality = partiality;
            let intensity = raw * prescale * inv_partiality;
            let mut variance = if self.partiality.is_some() {
                raw_var * (prescale * inv_partiality).powi(2)
            } else {
                raw_var * prescale * prescale
            };
            if let Some(inv_var) = self
                .partiality_inv_var
                .filter(|_| self.partiality.is_some())
            {
                variance += (raw * prescale).powi(2) * inv_var[row];
            }
            let suitable = row_flags & EXCLUDED == 0;
            dataset.observations.push(Observation {
                source: SourceRow { pair, row },
                hkl: self.hkl[row],
                flags: row_flags,
                intensity,
                variance,
                d: self.d[row],
                inverse_scale: if reset_inverse_scale {
                    1.0
                } else {
                    value(self.inverse_scale, row, 1.0)
                },
                partiality: observed_partiality,
                outlier: false,
                selected: suitable && partiality > 0.25 && intensity / variance.sqrt() > 2.0,
            });
        }
        if !any_passes_cut {
            dataset.observations.clear();
        }
        if dataset.observations.iter().filter(|o| o.suitable()).count() > 10_000 {
            return Err(
                "E² normalisation for more than 10,000 suitable rows per crystal is unsupported"
                    .into(),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dxtbx_cell_follows_the_platform() {
        // A length whose fused and plain sums of squares differ in the last bit.
        let a = [-83.8520582344, 32.3665579884, 88.3308737144];
        let (b, c) = ([0.0, 50.0, 0.0], [0.0, 0.0, 60.0]);
        assert_eq!(unit_cell_from_vectors(a, b, c)[0], 126.0202562975927);
        let want = if cfg!(target_arch = "aarch64") {
            126.02025629759268
        } else {
            126.0202562975927
        };
        assert_eq!(dxtbx_unit_cell_from_vectors(a, b, c)[0], want);
        assert_eq!(dxtbx_unit_cell_from_vectors(b, c, a)[1], 60.0);
    }

    #[test]
    fn cuts_precede_partial_combination_and_fit_selection() {
        let integrated = flags::INTEGRATED_SUM;
        let input = Input {
            id: &[0; 7],
            flags: &[
                integrated | flags::SCALED | flags::OUTLIER_IN_SCALING,
                integrated,
                integrated,
                integrated,
                integrated,
                0,
                integrated,
            ],
            hkl: &[[1, 0, 0]; 7],
            intensity: &[10.0, 20.0, 10.0, 10.0, -20.0, 10.0, 10.0],
            variance: &[4.0, 4.0, 4.0, 4.0, 4.0, 4.0, -1.0],
            d: &[1.5; 7],
            lp: Some(&[2.0; 7]),
            qe: Some(&[0.5, 0.5, 0.5, 0.0, 0.5, 0.5, 0.5]),
            partiality: Some(&[0.5, 0.2, 0.25, 1.0, 1.0, 1.0, 1.0]),
            partiality_inv_var: None,
            partial_id: Some(&[4, 4, 5, 6, 7, 8, 9]),
            prf_var: None,
            scale_var: None,
            inverse_scale: Some(&[0.0; 7]),
        };
        let mut dataset = Dataset {
            identifier: "test".into(),
            k: 1.0,
            b: 0.0,
            warm: true,
            space_group_hall_symbol: "P 1".into(),
            unit_cell: [40.0, 50.0, 60.0, 90.0, 90.0, 90.0],
            observations: Vec::new(),
            combined_partials: HashMap::new(),
        };
        input.prepare(3, (0..7).collect(), &mut dataset).unwrap();
        assert_eq!(dataset.combined_partials[&0], [1]);
        let rows = &dataset.observations;
        assert_eq!(
            rows.iter().map(|o| o.source.row).collect::<Vec<_>>(),
            [0, 2, 3, 4, 5, 6]
        );
        assert_eq!(rows[0].source.pair, 3);
        assert_eq!(rows[0].flags, integrated);
        assert_eq!(rows[0].intensity, 120.0 * (1.0 / 0.7));
        assert_eq!(rows[0].variance, 8.0 * (4.0_f64 / 0.7).powi(2));
        assert_eq!(rows[0].inverse_scale, 1.0);
        // The input OUTLIER_IN_SCALING flag is dropped, as DIALS' prepare_input does.
        assert!(!rows[0].outlier);
        assert!(rows[0].fit());
        assert!(rows[1].suitable() && !rows[1].fit());
        assert!(rows[2..].iter().all(|o| !o.suitable() && !o.fit()));
    }
}
