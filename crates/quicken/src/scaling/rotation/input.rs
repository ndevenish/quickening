//! Read only scaling columns. Keep per-experiment offsets into the original
//! table until output so that a split observation has a stable identity.
use super::Model;
use crate::scaling::{
    Dataset, EXCLUDED, Input, Observation, Prepared, SourceRow, unit_cell_parameters,
};
use dx2rs::{ExperimentList, geometry::*, model::Goniometer};
use quicken_reflection::{Column, flags, refl};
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
    pub s1: Vec<Vec3>,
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

pub fn prepare(
    lists: &[ExperimentList],
    paths: &[PathBuf],
) -> Result<(Prepared, Vec<Sweep>), String> {
    let mut prepared = Prepared {
        files: paths.len(),
        ..Default::default()
    };
    let mut sweeps = Vec::new();
    let mut names = HashSet::new();
    for (pair, (list, path)) in lists.iter().zip(paths).enumerate() {
        let table = refl::read_table(path, |n| {
            super::super::PREPARE_COLUMNS.contains(&n)
                || matches!(n, "s1" | "xyzobs.px.value" | "intensity.prf.value")
        })
        .map_err(|e| e.to_string())?;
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
        let mut rows = HashMap::<u64, Vec<usize>>::new();
        for (i, &id) in input.id.iter().enumerate() {
            if id == -1 {
                continue;
            }
            if !table.identifiers.contains_key(&(id as u64)) {
                return Err(format!("unmapped id {id} at row {i}"));
            }
            rows.entry(id as u64).or_default().push(i);
        }
        for exp in &list.experiments {
            let name = &exp.identifier;
            if !names.insert(name.clone()) {
                return Err(format!("duplicate identifier {name}"));
            }
            let (&id, _) = table
                .identifiers
                .iter()
                .find(|(_, v)| *v == name)
                .ok_or_else(|| format!("missing identifier {name}"))?;
            let indices = rows
                .remove(&id)
                .ok_or_else(|| format!("no observations for {name}"))?;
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
            if !sweeps.is_empty() && prepared.space_group_hall_symbol != hall {
                return Err("inconsistent space groups".into());
            }
            prepared.space_group_hall_symbol = hall.into();
            let mut dataset = Dataset {
                identifier: name.clone(),
                space_group_hall_symbol: hall.into(),
                unit_cell: unit_cell_parameters(crystal)?,
                k: 1.,
                b: 0.,
                warm: false,
                observations: Vec::with_capacity(indices.len()),
                combined_partials: HashMap::new(),
            };
            let width = scan.oscillation_width();
            let mut sweep = Sweep {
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
                sum: vec![],
                sum_var: vec![],
                profile: vec![],
                profile_var: vec![],
                correction: vec![],
            };
            let mut absorbed = HashSet::new();
            let p = |i: usize| input.partiality.map_or(1., |v| v[i]);
            if let Some(ids) = input.partial_id {
                let mut first = HashMap::new();
                for &i in &indices {
                    if p(i) < 0.99
                        && input.variance[i] > 0.
                        && prf.is_none_or(|(_, v)| v[i] > 0.)
                        && input.scale_var.is_none_or(|v| v[i] > 0.)
                    {
                        let r = *first.entry(ids[i]).or_insert(i);
                        if r != i {
                            dataset.combined_partials.entry(r).or_default().push(i);
                            absorbed.insert(i);
                        }
                    }
                }
            }
            let mut min_cos = 1_f64;
            for i in indices {
                if absorbed.contains(&i) {
                    continue;
                }
                let mut f =
                    input.flags[i] & !(EXCLUDED | flags::OUTLIER_IN_SCALING | flags::SCALED);
                let qe = input.qe.map_or(1., |v| v[i]);
                let lp = input.lp.map_or(1., |v| v[i]);
                if p(i) < 0.25 {
                    f |= flags::USER_EXCLUDED_IN_SCALING;
                }
                let valid = |v: f64, var: f64, flag: u64| {
                    // A NaN ratio (0 / 0) is not below -5, so it passes.
                    (var > 0. || f & flag == 0)
                        && (v / var.sqrt()).partial_cmp(&-5.) != Some(std::cmp::Ordering::Less)
                };
                if f & (flags::INTEGRATED_SUM | flags::INTEGRATED_PRF) == 0
                    || qe <= 0.
                    || p(i) < 0.25
                    || !valid(input.intensity[i], input.variance[i], flags::INTEGRATED_SUM)
                    || prf.is_some_and(|(v, var)| !valid(v[i], var[i], flags::INTEGRATED_PRF))
                {
                    f |= flags::EXCLUDED_FOR_SCALING;
                }
                let mut sum = input.intensity[i];
                let mut var = input.variance[i];
                let mut partiality = p(i);
                let parts = dataset
                    .combined_partials
                    .get(&i)
                    .map_or(&[][..], Vec::as_slice);
                for &j in parts {
                    sum += input.intensity[j];
                    var += input.variance[j];
                    partiality += p(j);
                }
                if let Some((v, u)) = prf {
                    let (mut a, mut b) = (v[i], u[i]);
                    if !parts.is_empty() {
                        let (mut w, mut x, mut y, mut total) = (0., 0., 0., 0.);
                        for j in std::iter::once(i).chain(parts.iter().copied()) {
                            let t = v[j] * v[j] / u[j];
                            w += t;
                            x += v[j] * t;
                            y += u[j] * t;
                            total += u[j];
                        }
                        (a, b) = if w > 0. { (x / w, y / w) } else { (0., total) };
                    }
                    sweep.profile.push(a);
                    sweep.profile_var.push(b);
                }
                let inv = if partiality > 0. { 1. / partiality } else { 1. };
                sweep.sum.push(sum * inv);
                sweep.sum_var.push(var * inv * inv);
                sweep
                    .correction
                    .push(lp * if qe > 0. { 1. / qe } else { 1. });
                sweep.z.push(xyz[i][2]);
                sweep.s1.push(s1[i]);
                if length(s1[i]) > 0. {
                    min_cos = min_cos.min(-dot(source, normalize(s1[i])));
                }
                let (intensity, variance) = sweep.combined(dataset.observations.len(), f, 0.);
                dataset.observations.push(Observation {
                    source: SourceRow { pair, row: i },
                    hkl: input.hkl[i],
                    flags: f,
                    intensity,
                    variance,
                    d: input.d[i],
                    inverse_scale: 1.,
                    partiality,
                    outlier: false,
                    selected: f & EXCLUDED == 0
                        && partiality > 0.25
                        && intensity / variance.sqrt() > 2.,
                });
            }
            sweep.model = Model::automatic(width, scan.num_images(), min_cos.clamp(-1., 1.).acos())
                .ok_or("expected rotation data")?;
            prepared.datasets.push(dataset);
            sweeps.push(sweep);
        }
        if !rows.is_empty() {
            return Err("unmatched experiment identifiers".into());
        }
    }
    Ok((prepared, sweeps))
}
