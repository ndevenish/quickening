//! Integration of the EMC intensity model into the crystallographic ASU.

use std::path::Path;

use quicken_index::{scale_asu, symmetry::SpaceGroup};
use quicken_reflection::mtz::{Mtz, MtzColumn, MtzDataset, MtzSymmetry};
use serde::{Deserialize, Serialize};

use crate::{
    model::{Model, norm},
    quaternion::{inverse, mat_vec},
    symmetry::b_matrix,
};

/// Integration semi-axes in the model's Cartesian frame, in Å⁻¹.
/// The background shell uses these same axes, scaled by the two factors.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Window {
    pub axes: [f64; 3],
    pub shell: [f64; 2],
}

impl Window {
    pub fn for_model(model: &Model) -> Self {
        Self {
            axes: [model.radius * 0.8; 3],
            shell: [1.2, 2.0],
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Reflection {
    pub hkl: [i32; 3],
    pub d: f64,
    pub intensity: f64,
    pub sigma: Option<f64>,
}

struct Aperture {
    hkl: [i32; 3],
    d: f64,
    weights: Vec<(usize, f64)>,
}

fn apertures(
    model: &Model,
    group: &SpaceGroup,
    d_min: f64,
    window: Window,
    covered: impl Fn(usize) -> bool,
) -> Result<Vec<Aperture>, String> {
    let [inner, outer] = window.shell;
    if !d_min.is_finite()
        || d_min < model.d_min
        || window
            .axes
            .iter()
            .any(|&a| !a.is_finite() || a <= 0. || a > model.radius)
        || !outer.is_finite()
        || !(1. < inner && inner < outer)
    {
        return Err("invalid EMC integration window or resolution".into());
    }
    let asu = scale_asu::entry(&group.hall).ok_or("space group has no reciprocal ASU")?;
    let b = b_matrix(model.cell)?;
    let inv = inverse(&b).ok_or("singular reciprocal cell")?;
    let q_max = 1. / d_min;
    let limit = inv.map(|row| (norm(row) * q_max).ceil() as i32);
    let half = (model.side / 2) as f64;
    let reach = window.axes.map(|a| a * outer);
    let mut out = Vec::new();
    for h in -limit[0]..=limit[0] {
        for k in -limit[1]..=limit[1] {
            for l in -limit[2]..=limit[2] {
                let hkl = [h, k, l];
                if hkl == [0; 3] || !asu.is_inside(hkl) || group.is_absent(hkl) {
                    continue;
                }
                let q = mat_vec(&b, hkl.map(f64::from));
                let length = norm(q);
                if length > q_max {
                    continue;
                }
                let lower = std::array::from_fn::<_, 3, _>(|i| {
                    ((q[i] - reach[i]) / model.step + half).ceil() as isize
                });
                let upper = std::array::from_fn::<_, 3, _>(|i| {
                    ((q[i] + reach[i]) / model.step + half).floor() as isize
                });
                if (0..3).any(|i| lower[i] < 0 || upper[i] >= model.side as isize) {
                    continue;
                }
                let mut peak = Vec::new();
                let mut shell = Vec::new();
                let mut partial = false;
                for z in lower[2]..=upper[2] {
                    for y in lower[1]..=upper[1] {
                        for x in lower[0]..=upper[0] {
                            let index = model.index(x as usize, y as usize, z as usize);
                            let pos = model.coordinate(index);
                            let offset = std::array::from_fn(|i| pos[i] - q[i]);
                            let r = norm(std::array::from_fn(|i| offset[i] / window.axes[i]));
                            if r <= 1. {
                                partial |= norm(pos) > q_max || !covered(index);
                                peak.push(index);
                            } else if (inner..=outer).contains(&r)
                                && norm(pos) <= q_max
                                && covered(index)
                                && (!model.mask[index] || norm(offset) <= model.radius)
                            {
                                // Off-lattice voxels are fixed zero. Lattice voxels
                                // outside this patch may belong to a neighbouring peak.
                                shell.push(index);
                            }
                        }
                    }
                }
                if partial || peak.is_empty() || shell.is_empty() {
                    continue;
                }
                let background = -(peak.len() as f64) / shell.len() as f64;
                let weights = peak
                    .into_iter()
                    .map(|i| (i, 1.))
                    .chain(shell.into_iter().map(|i| (i, background)))
                    .collect();
                out.push(Aperture {
                    hkl,
                    d: length.recip(),
                    weights,
                });
            }
        }
    }
    Ok(out)
}

/// Integrate a fully represented map, such as synthetic truth.
pub fn integrate_model(
    model: &Model,
    group: &SpaceGroup,
    d_min: f64,
    window: Window,
) -> Result<Vec<Reflection>, String> {
    Ok(apertures(model, group, d_min, window, |_| true)?
        .into_iter()
        .map(|a| Reflection {
            hkl: a.hkl,
            d: a.d,
            intensity: a
                .weights
                .into_iter()
                .map(|(i, w)| w * f64::from(model.values[i]))
                .sum(),
            sigma: None,
        })
        .collect())
}

pub fn write_mtz(
    path: &Path,
    model: &Model,
    group: &SpaceGroup,
    wavelength: f64,
    reflections: &[Reflection],
) -> Result<(), String> {
    if wavelength <= 0. || !wavelength.is_finite() || reflections.is_empty() {
        return Err("MTZ requires a positive wavelength and integrated reflections".into());
    }
    let symmetry = group
        .ccp4_symmetry()
        .ok_or("space group has no CCP4 setting")?;
    let column = |label: &str, kind, values| MtzColumn {
        label: label.into(),
        kind,
        dataset: 1,
        values,
    };
    Mtz {
        title: "quicken EMC integrated intensities".into(),
        history: Vec::new(),
        cell: model.cell,
        symmetry: MtzSymmetry {
            number: symmetry.number,
            lattice_type: symmetry.lattice_type,
            hm: symmetry.hm,
            point_group: symmetry.point_group,
            n_primitive: symmetry.n_primitive,
            symops: symmetry.ops.iter().map(|o| o.triplet()).collect(),
        },
        datasets: vec![MtzDataset {
            project: "quicken".into(),
            crystal: "EMC".into(),
            dataset: "EMC".into(),
            wavelength,
        }],
        hkl: reflections.iter().map(|r| r.hkl).collect(),
        columns: vec![
            column(
                "IMEAN",
                'J',
                reflections.iter().map(|r| r.intensity as f32).collect(),
            ),
            column(
                "SIGIMEAN",
                'Q',
                reflections
                    .iter()
                    .map(|r| r.sigma.unwrap_or(f64::NAN) as f32)
                    .collect(),
            ),
        ],
    }
    .write_to_file(path)
    .map_err(|e| e.to_string())
}
