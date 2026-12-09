//! Integration of the EMC intensity model into the crystallographic ASU.

use std::{collections::HashMap, path::Path};

use quicken_index::{scale_asu, symmetry::SpaceGroup};
use quicken_reflection::mtz::{Mtz, MtzColumn, MtzDataset, MtzSymmetry};
use serde::{Deserialize, Serialize};

use crate::{
    model::{Model, Storage, gather, norm},
    quaternion::{M3, inverse, mat_vec, matrix},
    reference::{FrameFit, Problem},
    rng::Rng,
    sampling::Sampling,
    store::{FrameStore, SparseFrame},
    symmetry::b_matrix,
};
use rayon::prelude::*;

/// Integration semi-axes in the model's Cartesian frame, in Å⁻¹, at |q| = 0; each
/// reflection scales them by its patch radius over the model's base radius. The
/// background shell uses these same axes, scaled by the two factors.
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
                // The window grows with the patch radius.
                let radius = model.radius_at(length);
                let axes = window.axes.map(|a| a * radius / model.radius);
                let reach = axes.map(|a| a * outer);
                let lower = std::array::from_fn::<_, 3, _>(|i| {
                    ((q[i] - reach[i]) / model.step).ceil() as i64
                });
                let upper = std::array::from_fn::<_, 3, _>(|i| {
                    ((q[i] + reach[i]) / model.step).floor() as i64
                });
                let dense = model.storage() == Storage::Dense;
                let mut peak = Vec::new();
                let mut shell = Vec::new();
                // Shell voxels patch storage does not hold: off-lattice, fixed zero.
                let mut unstored = 0usize;
                let mut partial = false;
                for z in lower[2]..=upper[2] {
                    for y in lower[1]..=upper[1] {
                        for x in lower[0]..=upper[0] {
                            let g = [x, y, z];
                            let pos = g.map(|v| v as f64 * model.step);
                            let offset = std::array::from_fn(|i| pos[i] - q[i]);
                            let r = norm(std::array::from_fn(|i| offset[i] / axes[i]));
                            let index = model.voxel(g);
                            if index.is_none() && (dense || r <= 1.) {
                                // Outside the dense cube, or a peak voxel outside its
                                // brick: the window does not fit the model.
                                partial = true;
                                continue;
                            }
                            if r <= 1. {
                                let index = index.expect("checked above");
                                partial |= norm(pos) > q_max || !covered(index);
                                peak.push(index);
                            } else if (inner..=outer).contains(&r) && norm(pos) <= q_max {
                                match index {
                                    None => unstored += 1,
                                    Some(index)
                                        if covered(index)
                                            && (!model.mask[index] || norm(offset) <= radius) =>
                                    {
                                        // Off-lattice voxels are fixed zero. Lattice voxels
                                        // outside this patch may belong to a neighbouring
                                        // peak.
                                        shell.push(index);
                                    }
                                    Some(_) => (),
                                }
                            }
                        }
                    }
                }
                if partial || peak.is_empty() || shell.len() + unstored == 0 {
                    continue;
                }
                let background = -(peak.len() as f64) / (shell.len() + unstored) as f64;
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

/// One range of equal width in 1/d². A correlation needs two reflections
/// and nonzero intensity variance in both halves.
#[derive(Clone, Debug, Serialize)]
pub struct HalfShell {
    pub d_star_sq: [f64; 2],
    pub pairs: usize,
    pub cc_half: Option<f64>,
}

#[derive(Debug, Serialize)]
pub struct MapOutput {
    pub reflections: Vec<Reflection>,
    pub half_shells: Vec<HalfShell>,
}

struct FixedMap<'a> {
    model: &'a Model,
    numerator: Vec<f32>,
    denominator: Vec<f32>,
    rotations: Vec<M3>,
}

impl<'a> FixedMap<'a> {
    fn new(
        problem: &Problem<'a>,
        fits: &[FrameFit],
        include: impl Fn(usize) -> bool + Sync,
        #[cfg(feature = "cuda")] cuda: Option<(&crate::cuda::Cuda, &Sampling)>,
    ) -> Result<Self, String> {
        let (numerator, denominator) = problem.fixed_volumes(
            fits,
            include,
            #[cfg(feature = "cuda")]
            cuda,
        )?;
        Ok(Self {
            model: problem.model,
            numerator,
            denominator,
            rotations: problem.model.group.iter().copied().map(matrix).collect(),
        })
    }

    /// Linear weights from the exposed raw voxels to one symmetrized voxel.
    /// Missing tomograms do not contribute their starting values.
    fn symmetry_weights(&self, index: usize) -> Vec<(usize, f64)> {
        let mut weights = Vec::new();
        let q = self.model.coordinate(index);
        for rotation in &self.rotations {
            let rotated = mat_vec(rotation, q);
            for sign in [1., -1.] {
                weights.extend(
                    self.model
                        .stencil(rotated.map(|v| sign * v))
                        .into_iter()
                        .filter(|&(i, w)| w > 1e-6 && self.denominator[i] > 0.)
                        .map(|(i, w)| (i, f64::from(w))),
                );
            }
        }
        let total: f64 = weights.iter().map(|&(_, w)| w).sum();
        for (_, w) in &mut weights {
            *w /= total;
        }
        weights
    }

    fn covers(&self, index: usize) -> bool {
        !self.model.mask[index] || !self.symmetry_weights(index).is_empty()
    }

    fn integrate(
        &self,
        apertures: &[Aperture],
        uncertainty: Option<(&Problem<'_>, &[FrameFit])>,
    ) -> Vec<Reflection> {
        let mut adjoint = HashMap::<usize, Vec<(usize, f64)>>::new();
        let mut reflections: Vec<_> = apertures
            .iter()
            .enumerate()
            .map(|(row, a)| {
                let mut intensity = 0.;
                for &(i, aperture) in a.weights.iter().filter(|&&(i, _)| self.model.mask[i]) {
                    for (j, w) in self.symmetry_weights(i) {
                        let coefficient = aperture * w * f64::from(self.model.values[j])
                            / f64::from(self.denominator[j]);
                        intensity += coefficient * f64::from(self.numerator[j]);
                        if uncertainty.is_some() && coefficient != 0. {
                            let entries = adjoint.entry(j).or_default();
                            if let Some(last) = entries.last_mut().filter(|(i, _)| *i == row) {
                                last.1 += coefficient;
                            } else {
                                entries.push((row, coefficient));
                            }
                        }
                    }
                }
                Reflection {
                    hkl: a.hkl,
                    d: a.d,
                    intensity,
                    sigma: None,
                }
            })
            .collect();
        if let Some((problem, fits)) = uncertainty {
            let variances = photon_variances(problem, fits, &adjoint, reflections.len());
            for (row, variance) in reflections.iter_mut().zip(variances) {
                row.sigma = Some(variance.sqrt());
            }
        }
        reflections
    }
}

/// Propagate Poisson counts through the frozen voxel-split update. Combine all
/// coefficients of the same detector count before squaring, including when
/// posterior assignments or symmetrization reuse that count.
fn photon_variances(
    problem: &Problem<'_>,
    fits: &[FrameFit],
    adjoint: &HashMap<usize, Vec<(usize, f64)>>,
    rows: usize,
) -> Vec<f64> {
    // Each frame's sparse contributions in parallel, summed in frame order so the
    // result does not depend on the thread count.
    let per_frame: Vec<Vec<(usize, f64)>> = problem
        .store
        .frames
        .par_iter()
        .zip(fits)
        .map(|(frame, fit)| frame_variances(problem, frame, fit, adjoint, rows))
        .collect();
    let mut variances = vec![0.; rows];
    for contributions in per_frame {
        for (row, variance) in contributions {
            variances[row] += variance;
        }
    }
    variances
}

/// One frame's variance contributions, by reflection row.
fn frame_variances(
    problem: &Problem<'_>,
    frame: &SparseFrame,
    fit: &FrameFit,
    adjoint: &HashMap<usize, Vec<(usize, f64)>>,
    rows: usize,
) -> Vec<(usize, f64)> {
    if fit.scale == 0. || fit.posterior.is_empty() {
        return Vec::new();
    }
    let mut variances = vec![0.; rows];
    let mut derivatives = vec![0.; rows];
    let mut touched = Vec::new();
    let mut seen = vec![false; rows];
    for (i, count, background) in problem.frame(frame).photons {
        for p in &fit.posterior {
            let rotation = &problem.rotations[p.orientation as usize];
            let stencil = problem
                .model
                .stencil(mat_vec(rotation, problem.store.table.q[i]));
            let signal = fit.scale * gather(&problem.model.values, &stencil);
            let derivative =
                f64::from(p.probability) * f64::from(fit.scale / (background + signal));
            for (j, w) in stencil.into_iter().filter(|&(_, w)| w > 0.) {
                if let Some(entries) = adjoint.get(&j) {
                    for &(row, coefficient) in entries {
                        if !seen[row] {
                            seen[row] = true;
                            touched.push(row);
                        }
                        derivatives[row] += derivative * f64::from(w) * coefficient;
                    }
                }
            }
        }
        for row in touched.drain(..) {
            variances[row] += f64::from(count) * derivatives[row].powi(2);
            derivatives[row] = 0.;
            seen[row] = false;
        }
    }
    variances
        .into_iter()
        .enumerate()
        .filter(|&(_, v)| v != 0.)
        .collect()
}

#[derive(Clone, Copy, Debug)]
pub struct MapOptions {
    pub d_min: f64,
    pub window: Window,
    pub shells: usize,
}

/// Reconstruct the full map and two half maps from the same starting model,
/// with converged orientation posteriors and scales frozen.
pub fn integrate_fixed(
    model: &Model,
    store: &FrameStore,
    sampling: &Sampling,
    fits: &[FrameFit],
    group: &SpaceGroup,
    options: MapOptions,
) -> Result<MapOutput, String> {
    integrate_fixed_with(
        model,
        store,
        sampling,
        fits,
        group,
        options,
        #[cfg(feature = "cuda")]
        None,
    )
}

/// [`integrate_fixed`] with the full and half-map volumes from the CUDA compress pass.
#[cfg(feature = "cuda")]
pub fn integrate_fixed_cuda(
    model: &Model,
    store: &FrameStore,
    sampling: &Sampling,
    fits: &[FrameFit],
    group: &SpaceGroup,
    options: MapOptions,
    cuda: &crate::cuda::Cuda,
) -> Result<MapOutput, String> {
    integrate_fixed_with(model, store, sampling, fits, group, options, Some(cuda))
}

fn integrate_fixed_with(
    model: &Model,
    store: &FrameStore,
    sampling: &Sampling,
    fits: &[FrameFit],
    group: &SpaceGroup,
    options: MapOptions,
    #[cfg(feature = "cuda")] cuda: Option<&crate::cuda::Cuda>,
) -> Result<MapOutput, String> {
    #[cfg(feature = "cuda")]
    let cuda = cuda.map(|cuda| (cuda, sampling));
    let MapOptions {
        d_min,
        window,
        shells,
    } = options;
    if shells == 0 {
        return Err("use at least one resolution shell".into());
    }
    let mut clock = std::time::Instant::now();
    let mut lap = |what: &str| {
        let now = std::time::Instant::now();
        tracing::debug!(seconds = (now - clock).as_secs_f64(), "EMC map {what}");
        clock = now;
    };
    let problem = Problem::fixed(model, store, sampling, d_min)?;
    let reflections = {
        let full = FixedMap::new(
            &problem,
            fits,
            |_| true,
            #[cfg(feature = "cuda")]
            cuda,
        )?;
        lap("full volumes");
        let apertures = apertures(model, group, d_min, window, |i| full.covers(i))?;
        lap("full apertures");
        full.integrate(&apertures, Some((&problem, fits)))
    };
    lap("full integration");
    let mut assignment = vec![false; fits.len()];
    let mut frame_ids: Vec<_> = fits
        .iter()
        .enumerate()
        .filter(|(_, f)| f.scale > 0. && !f.posterior.is_empty())
        .map(|(i, _)| i)
        .collect();
    let mut rng = Rng::new(0x454d43);
    for i in (1..frame_ids.len()).rev() {
        let j = (rng.next_u64() % (i + 1) as u64) as usize;
        frame_ids.swap(i, j);
    }
    for &i in frame_ids.iter().step_by(2) {
        assignment[i] = true;
    }
    let half_a = FixedMap::new(
        &problem,
        fits,
        |i| assignment[i],
        #[cfg(feature = "cuda")]
        cuda,
    )?;
    let half_b = FixedMap::new(
        &problem,
        fits,
        |i| !assignment[i],
        #[cfg(feature = "cuda")]
        cuda,
    )?;
    lap("half volumes");
    let common = apertures(model, group, d_min, window, |i| {
        half_a.covers(i) && half_b.covers(i)
    })?;
    lap("half apertures");
    let half_a = half_a.integrate(&common, None);
    let half_b = half_b.integrate(&common, None);
    lap("half integration");
    let max = d_min.recip().powi(2);
    let width = max / shells as f64;
    let mut pairs = vec![Vec::new(); shells];
    for (a, b) in half_a.into_iter().zip(half_b) {
        let shell = ((a.d.recip().powi(2) / width) as usize).min(shells - 1);
        pairs[shell].push([a.intensity, b.intensity]);
    }
    let half_shells = pairs
        .into_iter()
        .enumerate()
        .map(|(i, points)| HalfShell {
            d_star_sq: [i as f64 * width, (i + 1) as f64 * width],
            pairs: points.len(),
            cc_half: correlation(&points),
        })
        .collect();
    Ok(MapOutput {
        reflections,
        half_shells,
    })
}

pub fn correlation(pairs: &[[f64; 2]]) -> Option<f64> {
    if pairs.len() < 2 {
        return None;
    }
    let n = pairs.len() as f64;
    let mean = std::array::from_fn::<_, 2, _>(|i| pairs.iter().map(|x| x[i]).sum::<f64>() / n);
    let mut xx = 0.;
    let mut yy = 0.;
    let mut xy = 0.;
    for &[x, y] in pairs {
        let (x, y) = (x - mean[0], y - mean[1]);
        xx += x * x;
        yy += y * y;
        xy += x * y;
    }
    (xx > 0. && yy > 0.).then(|| (xy / (xx * yy).sqrt()).clamp(-1., 1.))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        background::RadialBins,
        detector::DetectorTable,
        quaternion::IDENTITY,
        reference::Posterior,
        store::{SparseFrame, StoreInfo},
    };
    use std::collections::BTreeMap;

    #[test]
    fn shot_noise_combines_reused_photons_before_squaring() {
        let model = Model::gaussian(
            [10., 10., 10., 90., 90., 90.],
            4.,
            0.03,
            0.015,
            &[IDENTITY],
            7,
            &BTreeMap::from([([1, 0, 0], 1.), ([-1, 0, 0], 1.)]),
        )
        .unwrap();
        let q = [0.1, 0., 0.];
        let table =
            DetectorTable::from_parts([0., 0., 1.], [1, 1], vec![0], vec![q], vec![1.]).unwrap();
        let store = FrameStore {
            shape: None,
            bins: RadialBins::uniform(&table, 1),
            table,
            frames: vec![SparseFrame {
                multi: vec![0],
                multi_count: vec![9],
                background: vec![1.],
                ..SparseFrame::default()
            }],
            info: StoreInfo {
                source: String::new(),
                data: String::new(),
                d_min: None,
                d_max: None,
                epsilon: 1e-5,
                peak_min_pixels: 2,
                peak_max_pixels: 200,
            },
        };
        let mut sampling = Sampling::full(1);
        sampling.quats[..2].fill(IDENTITY);
        let problem = Problem::fixed(&model, &store, &sampling, 4.).unwrap();
        let fits = [FrameFit {
            scale: 2.,
            posterior: vec![
                Posterior {
                    orientation: 0,
                    probability: 0.25,
                },
                Posterior {
                    orientation: 1,
                    probability: 0.75,
                },
            ],
            score_scale: None,
        }];
        let (voxel, weight) = model.stencil(q)[0];
        assert_eq!(weight, 1.);
        let adjoint = HashMap::from([(voxel, vec![(0, 1.)])]);
        let result = photon_variances(&problem, &fits, &adjoint, 1);
        let expected = 9. * f64::from(2. / (1. + 2. * model.sample(q))).powi(2);
        assert!((result[0] - expected).abs() < 1e-12);
    }

    #[test]
    fn patch_storage_integrates_as_dense() {
        let group = SpaceGroup::from_name("P222").unwrap();
        let build = |storage| {
            crate::seed::from_cell_with_step(
                [21., 23., 26., 90., 90., 90.],
                &group,
                3.,
                0.006,
                0.003,
                Some(0.0015),
                storage,
                2,
                None,
            )
            .unwrap()
        };
        let dense = build(Storage::Dense);
        let patches = build(Storage::Patches);
        let window = Window::for_model(&dense);
        let a = integrate_model(&dense, &group, 3.2, window).unwrap();
        let b = integrate_model(&patches, &group, 3.2, window).unwrap();
        assert!(a.len() > 50);
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(&b) {
            assert_eq!(a.hkl, b.hkl);
            assert!(
                (a.intensity - b.intensity).abs() <= 1e-12 * a.intensity.abs().max(1.),
                "{:?}: {} vs {}",
                a.hkl,
                a.intensity,
                b.intensity
            );
        }
    }
}
