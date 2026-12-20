//! Read only scaling columns. Keep per-experiment offsets into the original
//! table until output so that a split observation has a stable identity.
use super::Model;
use crate::scaling::{
    Dataset, EXCLUDED, Input, Observation, Prepared, SourceRow, unit_cell_parameters,
};
use dx2rs::{ExperimentList, geometry::*, model::Goniometer};
use quicken_reflection::{Column, ReflectionTable, flags, refl};
use std::{
    collections::{HashMap, HashSet},
    path::PathBuf,
};

#[derive(Debug)]
pub struct Sweep {
    pub model: Model,
    pub images: [i64; 2],
    pub osc: [f64; 2],
    pub axis: Goniometer,
    pub source: Vec3,
    pub z: Vec<f64>,
    /// Scattered beam vectors; emptied by `tabulate` once `cells` holds the
    /// harmonic lookup cells they map to.
    pub s1: Vec<Vec3>,
    pub cells: Vec<[u32; 2]>,
    pub sum: Vec<f64>,
    pub sum_var: Vec<f64>,
    pub profile: Vec<f64>,
    pub profile_var: Vec<f64>,
    pub correction: Vec<f64>,
}

impl Sweep {
    pub fn directions(&self, i: usize) -> [Vec3; 2] {
        let axis = &self.axis;
        let phi = self.osc[0] + (self.z[i] - (self.images[0] - 1) as f64) * self.osc[1];
        let r = mat_mul(
            axis.setting_rotation,
            mat_mul(axis_angle(axis.rotation_axis, phi), axis.fixed_rotation),
        );
        let inverse = [r[0], r[3], r[6], r[1], r[4], r[7], r[2], r[5], r[8]];
        if length(self.s1[i]) == 0. {
            return [[0.; 3]; 2];
        }
        [
            mat_vec(inverse, self.source),
            mat_vec(inverse, normalize(self.s1[i])),
        ]
    }

    pub fn combined(&self, i: usize, flags: u64, mid: f64) -> (f64, f64) {
        let w = if self.profile.is_empty() || flags & flags::INTEGRATED_PRF == 0 {
            0.
        } else if flags & flags::INTEGRATED_SUM == 0 {
            1.
        } else {
            profile_weight(self.sum[i], mid)
        };
        if w == 0. {
            mix(w, self.sum[i], self.sum_var[i], 0., 0., self.correction[i])
        } else {
            mix(
                w,
                self.sum[i],
                self.sum_var[i],
                self.profile[i],
                self.profile_var[i],
                self.correction[i],
            )
        }
    }
}

/// The profile weight of a row with both intensities at the candidate `mid`
/// (0 selects profile fitting, 1 summation).
pub fn profile_weight(sum: f64, mid: f64) -> f64 {
    if mid == 0. {
        1.
    } else if mid == 1. {
        0.
    } else {
        1. / (1. + (sum.max(0.) / mid).powi(3))
    }
}

/// The corrected combined intensity and variance at profile weight `w`.
#[inline]
pub fn mix(w: f64, sum: f64, sum_var: f64, prf: f64, prf_var: f64, c: f64) -> (f64, f64) {
    let m = |sum: f64, prf: f64| {
        if w == 0. {
            sum
        } else {
            w * prf + (1. - w) * sum
        }
    };
    (m(sum, prf) * c, m(sum_var, prf_var) * c * c)
}

/// Input rows decoded at a time, before alignment to the file's chunks. Much
/// smaller batches are slower with many threads: the serial pass then reads
/// columns still held in the decoding cores' caches.
const CHUNK_ROWS: usize = 1 << 20;

/// The raw values of one row that are summed when partials are combined.
#[derive(Clone, Copy)]
struct Raw {
    intensity: f64,
    variance: f64,
    partiality: f64,
    profile: (f64, f64),
}

/// Streaming state of one experiment.
struct Pending {
    id: u64,
    dataset: Dataset,
    sweep: Sweep,
    width: f64,
    images: usize,
    rows: usize,
    min_cos: f64,
    first: HashMap<u64, usize>,
    /// Rows that may absorb later partials: their position and raw values.
    representatives: HashMap<usize, (usize, Raw)>,
    /// Absorbed rows' raw values by representative row, in row order.
    parts: HashMap<usize, Vec<Raw>>,
}

/// Read each pair in chunks of about [`CHUNK_ROWS`] and prepare its sweeps. A row that
/// later partials are combined into is first prepared alone, then recomputed
/// with its parts, summed in row order, once the table has been read.
pub fn prepare(
    lists: &[ExperimentList],
    paths: &[PathBuf],
) -> Result<(Prepared, Vec<Sweep>), String> {
    prepare_impl(lists, paths, true)
}

/// Symmetry needs the same partial combination and corrections, but no
/// spherical harmonic lookup tables or automatic scaling model.
pub fn prepare_symmetry(
    lists: &[ExperimentList],
    paths: &[PathBuf],
) -> Result<(Prepared, Vec<Sweep>), String> {
    prepare_impl(lists, paths, false)
}

fn prepare_impl(
    lists: &[ExperimentList],
    paths: &[PathBuf],
    scaling: bool,
) -> Result<(Prepared, Vec<Sweep>), String> {
    use rayon::prelude::*;
    let mut prepared = Prepared {
        files: paths.len(),
        ..Default::default()
    };
    let mut sweeps = Vec::new();
    let mut names = HashSet::new();
    for (pair, (list, path)) in lists.iter().zip(paths).enumerate() {
        let reader = refl::TableReader::open(path, |n| {
            super::super::PREPARE_COLUMNS.contains(&n)
                || matches!(n, "s1" | "xyzobs.px.value" | "intensity.prf.value")
        })
        .map_err(|e| e.to_string())?;
        let columns: Vec<String> = reader.names().map(String::from).collect();
        let mut pending = Vec::new();
        for exp in &list.experiments {
            let name = &exp.identifier;
            if !names.insert(name.clone()) {
                return Err(format!("duplicate identifier {name}"));
            }
            let (&id, _) = reader
                .identifiers
                .iter()
                .find(|(_, v)| *v == name)
                .ok_or_else(|| format!("missing identifier {name}"))?;
            let scan = exp
                .scan
                .and_then(|i| list.scans.get(i))
                .ok_or("missing rotation scan")?;
            let crystal = exp
                .crystal
                .and_then(|i| list.crystals.get(i))
                .ok_or("missing crystal")?;
            let source = exp
                .beam
                .and_then(|i| list.beams.get(i))
                .ok_or("missing beam")?
                .direction;
            let axis = exp
                .goniometer
                .and_then(|i| list.goniometers.get(i))
                .ok_or("missing goniometer")?
                .clone();
            let hall = crystal["space_group_hall_symbol"]
                .as_str()
                .ok_or("missing space group")?;
            if !(sweeps.is_empty() && pending.is_empty())
                && prepared.space_group_hall_symbol != hall
            {
                return Err("inconsistent space groups".into());
            }
            prepared.space_group_hall_symbol = hall.into();
            let width = scan.oscillation_width();
            pending.push(Pending {
                id,
                dataset: Dataset {
                    identifier: name.clone(),
                    space_group_hall_symbol: hall.into(),
                    unit_cell: unit_cell_parameters(crystal)?,
                    k: 1.,
                    b: 0.,
                    warm: false,
                    observations: Vec::new(),
                    combined_partials: HashMap::new(),
                },
                sweep: Sweep {
                    model: Model::Kb,
                    images: scan.image_range,
                    osc: [
                        *scan
                            .oscillation()
                            .and_then(|v| v.first())
                            .ok_or("missing oscillation")?,
                        width,
                    ],
                    source,
                    axis,
                    z: vec![],
                    s1: vec![],
                    cells: vec![],
                    sum: vec![],
                    sum_var: vec![],
                    profile: vec![],
                    profile_var: vec![],
                    correction: vec![],
                },
                width,
                images: scan.num_images(),
                rows: 0,
                min_cos: 1.,
                first: HashMap::new(),
                representatives: HashMap::new(),
                parts: HashMap::new(),
            });
        }
        let slot: HashMap<u64, usize> =
            pending.iter().enumerate().map(|(k, e)| (e.id, k)).collect();
        let mut unmatched = false;
        let n = reader.nrows();
        let step = reader.aligned_rows(CHUNK_ROWS);
        for start in (0..n).step_by(step) {
            let range = start..(start + step).min(n);
            let decoded: Vec<Column> = columns
                .par_iter()
                .map(|name| reader.read(name, range.clone()))
                .collect::<Result<_, _>>()
                .map_err(|e| e.to_string())?;
            let mut table = ReflectionTable::new();
            for (name, column) in columns.iter().zip(decoded) {
                table.insert(name.as_str(), column)?;
            }
            let input = Input::new(&table)?;
            let vectors = |name: &str| match table.get(name) {
                Some(Column::Vec3Double(v)) => Ok(v),
                _ => Err(format!("expected vec3 column {name}")),
            };
            let xyz = vectors("xyzobs.px.value")?;
            let s1 = vectors("s1")?;
            let prf = match (table.get("intensity.prf.value"), input.prf_var) {
                (Some(Column::Double(v)), Some(var)) => Some((v, var)),
                (None, None) => None,
                _ => return Err("incomplete profile intensities".into()),
            };
            let p = |c: usize| input.partiality.map_or(1., |v| v[c]);
            for c in 0..range.len() {
                let i = start + c;
                let id = input.id[c];
                if id == -1 {
                    continue;
                }
                if !reader.identifiers.contains_key(&(id as u64)) {
                    return Err(format!("unmapped id {id} at row {i}"));
                }
                let Some(&k) = slot.get(&(id as u64)) else {
                    unmatched = true;
                    continue;
                };
                let e = &mut pending[k];
                e.rows += 1;
                let raw = Raw {
                    intensity: input.intensity[c],
                    variance: input.variance[c],
                    partiality: p(c),
                    profile: prf.map_or((0., 0.), |(v, u)| (v[c], u[c])),
                };
                let mut representative = false;
                if let Some(ids) = input.partial_id
                    && p(c) < 0.99
                    && input.variance[c] > 0.
                    && prf.is_none_or(|(_, v)| v[c] > 0.)
                    && input.scale_var.is_none_or(|v| v[c] > 0.)
                {
                    let r = *e.first.entry(ids[c]).or_insert(i);
                    if r != i {
                        e.dataset.combined_partials.entry(r).or_default().push(i);
                        e.parts.entry(r).or_default().push(raw);
                        continue;
                    }
                    representative = true;
                }
                let mut f =
                    input.flags[c] & !(EXCLUDED | flags::OUTLIER_IN_SCALING | flags::SCALED);
                let qe = input.qe.map_or(1., |v| v[c]);
                let lp = input.lp.map_or(1., |v| v[c]);
                if p(c) < 0.25 {
                    f |= flags::USER_EXCLUDED_IN_SCALING;
                }
                let valid = |v: f64, var: f64, flag: u64| {
                    // A NaN ratio (0 / 0) is not below -5, so it passes.
                    (var > 0. || f & flag == 0)
                        && (v / var.sqrt()).partial_cmp(&-5.) != Some(std::cmp::Ordering::Less)
                };
                if f & (flags::INTEGRATED_SUM | flags::INTEGRATED_PRF) == 0
                    || qe <= 0.
                    || p(c) < 0.25
                    || !valid(input.intensity[c], input.variance[c], flags::INTEGRATED_SUM)
                    || prf.is_some_and(|(v, var)| !valid(v[c], var[c], flags::INTEGRATED_PRF))
                {
                    f |= flags::EXCLUDED_FOR_SCALING;
                }
                let pos = e.dataset.observations.len();
                if representative {
                    e.representatives.insert(i, (pos, raw));
                }
                let sweep = &mut e.sweep;
                if prf.is_some() {
                    sweep.profile.push(raw.profile.0);
                    sweep.profile_var.push(raw.profile.1);
                }
                let inv = if raw.partiality > 0. {
                    1. / raw.partiality
                } else {
                    1.
                };
                sweep.sum.push(raw.intensity * inv);
                sweep.sum_var.push(raw.variance * inv * inv);
                sweep
                    .correction
                    .push(lp * if qe > 0. { 1. / qe } else { 1. });
                sweep.z.push(xyz[c][2]);
                sweep.s1.push(s1[c]);
                if length(s1[c]) > 0. {
                    e.min_cos = e.min_cos.min(-dot(sweep.source, normalize(s1[c])));
                }
                let (intensity, variance) = sweep.combined(pos, f, 0.);
                e.dataset.observations.push(Observation {
                    source: SourceRow { pair, row: i },
                    hkl: input.hkl[c],
                    flags: f,
                    intensity,
                    variance,
                    d: input.d[c],
                    inverse_scale: 1.,
                    partiality: raw.partiality,
                    outlier: false,
                    selected: f & EXCLUDED == 0
                        && raw.partiality > 0.25
                        && intensity / variance.sqrt() > 2.,
                });
            }
        }
        for mut e in pending {
            if e.rows == 0 {
                return Err(format!("no observations for {}", e.dataset.identifier));
            }
            let has_profile = !e.sweep.profile.is_empty();
            for (r, parts) in e.parts {
                let (pos, raw) = e.representatives[&r];
                let (mut sum, mut var, mut partiality) =
                    (raw.intensity, raw.variance, raw.partiality);
                for q in &parts {
                    sum += q.intensity;
                    var += q.variance;
                    partiality += q.partiality;
                }
                let sweep = &mut e.sweep;
                if has_profile {
                    let (mut w, mut x, mut y, mut total) = (0., 0., 0., 0.);
                    for q in std::iter::once(&raw).chain(&parts) {
                        let (v, u) = q.profile;
                        let t = v * v / u;
                        w += t;
                        x += v * t;
                        y += u * t;
                        total += u;
                    }
                    (sweep.profile[pos], sweep.profile_var[pos]) =
                        if w > 0. { (x / w, y / w) } else { (0., total) };
                }
                let inv = if partiality > 0. { 1. / partiality } else { 1. };
                sweep.sum[pos] = sum * inv;
                sweep.sum_var[pos] = var * inv * inv;
                let o = &mut e.dataset.observations[pos];
                let (intensity, variance) = sweep.combined(pos, o.flags, 0.);
                o.intensity = intensity;
                o.variance = variance;
                o.partiality = partiality;
                o.selected = o.flags & EXCLUDED == 0
                    && partiality > 0.25
                    && intensity / variance.sqrt() > 2.;
            }
            if scaling {
                e.sweep.model =
                    Model::automatic(e.width, e.images, e.min_cos.clamp(-1., 1.).acos())
                        .ok_or("expected rotation data")?;
                e.sweep.tabulate();
            }
            prepared.datasets.push(e.dataset);
            sweeps.push(e.sweep);
        }
        if unmatched {
            return Err("unmatched experiment identifiers".into());
        }
    }
    Ok((prepared, sweeps))
}
