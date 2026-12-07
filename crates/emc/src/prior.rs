//! DIALS orientation priors, matched by the zero-based frame IDs in the store.

use std::{collections::BTreeMap, path::Path};

use quicken_index::crystal::Crystal;
use serde::{Deserialize, Serialize};

use crate::quaternion::{Quat, dot, from_matrix, mul, norm, transpose};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PriorMode {
    Fixed,
    VonMisesFisher { concentration: f64 },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Priors {
    pub mode: PriorMode,
    pub orientations: BTreeMap<u32, Quat>,
}

/// Read still experiment orientations. Multiple distinct lattices on a frame
/// are ambiguous and are left to the EMC search.
pub fn indexed_orientations(path: &Path) -> Result<BTreeMap<u32, Quat>, String> {
    let list = dx2rs::serialize::read(path).map_err(|e| e.to_string())?;
    orientation_rows(&list, |_| true)
}

/// Read indexed orientations from the same image file as the source, mapping
/// file image numbers to positions in the source imageset.
pub fn indexed_orientations_for(
    path: &Path,
    source: &dx2rs::ExperimentList,
) -> Result<BTreeMap<u32, Quat>, String> {
    let list = dx2rs::serialize::read(path).map_err(|e| e.to_string())?;
    let [imageset] = source.imagesets.as_slice() else {
        return Err("orientation priors require one source imageset".into());
    };
    let data = std::fs::canonicalize(&imageset.template).map_err(|e| e.to_string())?;
    let matching: Vec<_> = list
        .imagesets
        .iter()
        .map(|imageset| std::fs::canonicalize(&imageset.template).is_ok_and(|path| path == data))
        .collect();
    let mut rows = orientation_rows(&list, |e| e.imageset.is_some_and(|i| matching[i]))?;
    if let Some(indices) = &imageset.single_file_indices {
        rows = indices
            .iter()
            .enumerate()
            .filter_map(|(position, &physical)| {
                let q = rows.get(&u32::try_from(physical).ok()?)?;
                Some((u32::try_from(position).ok()?, *q))
            })
            .collect();
    }
    Ok(rows)
}

fn orientation_rows(
    list: &dx2rs::ExperimentList,
    include: impl Fn(&dx2rs::Experiment) -> bool,
) -> Result<BTreeMap<u32, Quat>, String> {
    let mut rows = BTreeMap::new();
    let mut ambiguous = std::collections::BTreeSet::new();
    for expt in list.experiments.iter().filter(|e| include(e)) {
        let Some(crystal) = expt.crystal.map(|i| &list.crystals[i]) else {
            continue;
        };
        let scan = list
            .scan(expt)
            .filter(|s| s.is_still())
            .ok_or("indexed experiment needs a single still scan")?;
        let image = scan.image_range[0]
            .checked_sub(1)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or("invalid indexed scan image")?;
        let vector = |name: &str| {
            serde_json::from_value::<[f64; 3]>(crystal[name].clone())
                .map_err(|e| format!("invalid {name}: {e}"))
        };
        let crystal = Crystal::new(
            vector("real_space_a")?,
            vector("real_space_b")?,
            vector("real_space_c")?,
        );
        if !crystal.volume().is_finite() || crystal.volume() <= 0. {
            return Err(format!(
                "invalid indexed crystal on image {}",
                u64::from(image) + 1
            ));
        }
        let q = from_matrix(&transpose(&crystal.u_matrix()));
        if rows
            .insert(image, q)
            .is_some_and(|old| crate::quaternion::angle(old, q) > 1e-8)
        {
            ambiguous.insert(image);
        }
    }
    rows.retain(|image, _| !ambiguous.contains(image));
    Ok(rows)
}

impl Priors {
    pub(crate) fn validate(&self) -> Result<(), String> {
        if self
            .orientations
            .values()
            .any(|&q| !norm(q).is_finite() || (norm(q) - 1.).abs() > 1e-8)
            || matches!(self.mode, PriorMode::VonMisesFisher { concentration } if !concentration.is_finite() || !(0. ..= f32::MAX as f64).contains(&concentration))
        {
            return Err("invalid EMC orientation prior".into());
        }
        Ok(())
    }

    pub(crate) fn offsets(
        &self,
        image: u32,
        group: &[Quat],
        quats: &[Quat],
        weights: &[f64],
        search: &[u32],
    ) -> Vec<f32> {
        let Some(&center) = self.orientations.get(&image) else {
            return Vec::new();
        };
        if matches!(self.mode, PriorMode::Fixed) {
            return vec![-weights[search[0] as usize].ln() as f32];
        }
        let PriorMode::VonMisesFisher { concentration } = self.mode else {
            unreachable!()
        };
        if concentration == 0. {
            return Vec::new();
        }
        let orbit: Vec<_> = group.iter().map(|&g| mul(g, center)).collect();
        // Sum the antipodal modes at all Laue-equivalent orientations in
        // quaternion space. Normalize against the active quadrature weights.
        let mut similarities = Vec::with_capacity(orbit.len());
        let mut offsets: Vec<_> = search
            .iter()
            .map(|&j| {
                similarities.clear();
                similarities.extend(
                    orbit
                        .iter()
                        .map(|&q| dot(q, quats[j as usize]).abs().min(1.)),
                );
                let max = similarities.iter().copied().fold(0., f64::max);
                let mass: f64 = similarities
                    .iter()
                    .map(|&s| {
                        (concentration * (s - max)).exp() + (concentration * (-s - max)).exp()
                    })
                    .sum();
                concentration * (max - 1.) + mass.ln()
            })
            .collect();
        let max = offsets.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = offsets
            .iter()
            .zip(search)
            .map(|(&offset, &j)| weights[j as usize] * (offset - max).exp())
            .sum();
        let normalizer = total.ln();
        offsets
            .iter_mut()
            .for_each(|x| *x = (*x - max - normalizer).max(-(f32::MAX as f64)));
        offsets.into_iter().map(|x| x as f32).collect()
    }
}
