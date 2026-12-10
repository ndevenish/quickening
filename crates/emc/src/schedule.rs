//! Checkpointable resolution and temperature schedule with hierarchical searches.

use std::{collections::BTreeMap, path::Path};

use quicken_h5io::hdf5::File;
use serde::{Deserialize, Serialize};

use crate::model::{Model, Storage};
use crate::prior::{PriorMode, Priors};
use crate::quaternion::Quat;
use crate::reference::{self, Diagnostics, FrameFit, Options, Update};
use crate::sampling::{NearestIndex, Sampling, parents};
use crate::store::{FrameStore, read_1d, write_1d};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Stage {
    pub d_min: f64,
    /// Coarsest through finest orders. A single order gives a global search.
    pub orders: Vec<u32>,
    /// Annealing levels in ascending order, each held until a plateau or the cap.
    pub betas: Vec<f32>,
    pub min_iterations: u32,
    pub max_iterations: u32,
    pub hold_scale: u32,
    /// Compress once at the new resolution with the previous stage's fixed
    /// posteriors and scales before this stage begins scoring.
    #[serde(default)]
    pub fixed_posterior_step: bool,
    /// Uniform draws for the Voronoi volumes of inexact zones (0 uses the
    /// original quadrature weights).
    #[serde(default)]
    pub monte_carlo_weights: usize,
    /// Keep only each frame's best `screen` orientations of a global search, ranked by
    /// the matrix screen, and score those exactly. Zero scores every orientation.
    #[serde(default)]
    pub screen: usize,
    /// Period in iterations for restarting the local search from a global coarse
    /// scan. Zero disables periodic rescans.
    pub rescan_every: u32,
    pub map_tolerance: f64,
    pub information_tolerance: f64,
    /// Advance to the next orientation order on small relative likelihood gain.
    pub likelihood_tolerance: f64,
}

impl Stage {
    fn sampling(&self, n: u32, group: &[Quat]) -> Sampling {
        let mut sampling = Sampling::zone(n, group);
        sampling.calibrate_weights(self.monte_carlo_weights, 0xabc);
        sampling
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Schedule {
    pub epsilon: f32,
    pub stages: Vec<Stage>,
    /// [`Options::cap`]: the most one pixel adds to a frame's score, in nats. None for
    /// the Poisson likelihood.
    #[serde(default)]
    pub cap: Option<f32>,
    /// [`Options::screen_clip`]: counts above it are clipped in the matrix screen.
    #[serde(default)]
    pub screen_clip: Option<f32>,
}

/// Candidate indices use the Hilbert order of this sampling order and the
/// model's fundamental zone. A frame with an empty list joins after bootstrap.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Candidates {
    pub order: u32,
    pub indices: Vec<Vec<u32>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Record {
    pub stage: usize,
    pub iteration: u32,
    pub beta: f32,
    pub diagnostics: Diagnostics,
    pub fixed_posterior_change: Option<f64>,
    /// Before this iteration, unfitted frames' starting scales were calibrated by these
    /// ratios (map, score) to the prior frames' fits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale_calibration: Option<[f32; 2]>,
}

#[derive(Debug, Serialize, Deserialize)]
struct Progress {
    schedule: Schedule,
    candidates: Option<Candidates>,
    #[serde(default)]
    priors: Option<Priors>,
    fits: Vec<FrameFit>,
    images: Vec<u32>,
    stage: usize,
    iteration: u32,
    temperature: usize,
    temperature_iterations: u32,
    bootstrapping: bool,
    history: Vec<Record>,
}

#[derive(Debug)]
pub struct Reconstruction {
    pub model: Model,
    progress: Progress,
    levels: Option<Levels>,
}

#[derive(Debug)]
struct Levels {
    samples: Vec<Sampling>,
    parents: Vec<Vec<u32>>,
    children: Vec<Vec<Vec<u32>>>,
    fixed_indices: BTreeMap<u32, u32>,
    global_len: usize,
    candidates: Option<Vec<Vec<u32>>>,
}

impl Levels {
    fn new(model: &Model, stage: &Stage, candidates: Option<&Candidates>) -> Result<Self, String> {
        let samples: Vec<_> = stage
            .orders
            .iter()
            .map(|&n| stage.sampling(n, &model.group))
            .collect();
        let parents: Vec<_> = samples
            .windows(2)
            .map(|s| parents(&s[1], &s[0]).ok_or("a fine sample has no coarse parent"))
            .collect::<Result<_, _>>()?;
        let children = parents
            .iter()
            .zip(&samples)
            .map(|(map, sample)| {
                let mut children = vec![Vec::new(); sample.len()];
                for (j, &i) in map.iter().enumerate() {
                    children[i as usize].push(j as u32);
                }
                children
            })
            .collect();
        let candidates = candidates
            .map(|c| {
                let source = Sampling::zone(c.order, &model.group);
                let target = NearestIndex::new(&samples[0]);
                c.indices
                    .iter()
                    .map(|row| {
                        let mut projected = Vec::with_capacity(row.len());
                        for &j in row {
                            let &q = source
                                .quats
                                .get(j as usize)
                                .ok_or("candidate index out of range")?;
                            let (i, _) =
                                target.nearest(q).ok_or("candidate has no coarse sample")?;
                            projected.push(i);
                        }
                        projected.sort_unstable();
                        projected.dedup();
                        Ok(projected)
                    })
                    .collect::<Result<_, String>>()
            })
            .transpose()?;
        Ok(Self {
            samples,
            parents,
            children,
            fixed_indices: BTreeMap::new(),
            global_len: 0,
            candidates,
        })
    }

    fn children_of(&self, level: usize, fit: &FrameFit) -> Vec<u32> {
        let mut next: Vec<_> = fit
            .posterior
            .iter()
            .flat_map(|p| self.children[level][p.orientation as usize].iter().copied())
            .collect();
        next.sort_unstable();
        next
    }

    fn ancestors(&self, orientations: &[u32]) -> Vec<u32> {
        let mut row: Vec<_> = orientations
            .iter()
            .map(|&orientation| {
                self.parents
                    .iter()
                    .rev()
                    .fold(orientation, |j, parent| parent[j as usize])
            })
            .collect();
        row.sort_unstable();
        row.dedup();
        row
    }
}

impl Reconstruction {
    pub fn new(
        model: Model,
        store: &FrameStore,
        schedule: Schedule,
        candidates: Option<Candidates>,
    ) -> Result<Self, String> {
        validate(&model, &schedule, store)?;
        if candidates
            .as_ref()
            .is_some_and(|c| c.order == 0 || c.indices.len() != store.frames.len())
        {
            return Err("invalid candidate sampling or frame count".into());
        }
        let bootstrapping = candidates.as_ref().is_some_and(|c| {
            c.indices.iter().any(Vec::is_empty) && c.indices.iter().any(|r| !r.is_empty())
        });
        Ok(Self {
            model,
            levels: None,
            progress: Progress {
                schedule,
                candidates,
                priors: None,
                bootstrapping,
                fits: store.frames.iter().map(FrameFit::initial).collect(),
                images: store.frames.iter().map(|f| f.image).collect(),
                stage: 0,
                iteration: 0,
                temperature: 0,
                temperature_iterations: 0,
                history: Vec::new(),
            },
        })
    }

    fn append_fixed(sampling: &mut Sampling, progress: &Progress) -> BTreeMap<u32, u32> {
        let mut indices = BTreeMap::new();
        if let Some(priors) = progress
            .priors
            .as_ref()
            .filter(|p| matches!(p.mode, PriorMode::Fixed))
        {
            for &image in &progress.images {
                if let Some(&q) = priors.orientations.get(&image) {
                    indices.insert(image, sampling.len() as u32);
                    sampling.quats.push(q);
                    sampling.weights.push(1.);
                }
            }
        }
        indices
    }

    pub fn with_priors(mut self, priors: Priors) -> Result<Self, String> {
        priors.validate()?;
        if !self.progress.history.is_empty() {
            return Err("set orientation priors before running EMC".into());
        }
        self.progress.priors = Some(priors);
        Ok(self)
    }

    pub fn fits(&self) -> &[FrameFit] {
        &self.progress.fits
    }

    /// The orientation priors, keyed by store image.
    pub fn priors(&self) -> Option<&Priors> {
        self.progress.priors.as_ref()
    }

    pub fn history(&self) -> &[Record] {
        &self.progress.history
    }

    /// Extend a running or completed reconstruction at the allocated grid resolution.
    pub fn extend(&mut self, store: &FrameStore, stages: Vec<Stage>) -> Result<(), String> {
        let mut schedule = self.progress.schedule.clone();
        schedule.stages.extend(stages);
        validate(&self.model, &schedule, store)?;
        self.progress.schedule = schedule;
        Ok(())
    }

    pub fn posterior_resolution(&self) -> Option<f64> {
        let record = self.progress.history.last()?;
        Some(self.progress.schedule.stages[record.stage].d_min)
    }

    /// Sampling of the most recently recorded posteriors, including after a stage
    /// transition or a reload.
    pub fn posterior_sampling(&self) -> Option<Sampling> {
        let record = self.progress.history.last()?;
        let stage = &self.progress.schedule.stages[record.stage];
        let mut sampling = stage.sampling(*stage.orders.last()?, &self.model.group);
        Self::append_fixed(&mut sampling, &self.progress);
        Some(sampling)
    }

    /// Execute one iteration. Returns false once the schedule is finished.
    pub fn step(&mut self, store: &FrameStore) -> Result<bool, String> {
        self.step_with(
            store,
            #[cfg(feature = "cuda")]
            None,
        )
    }

    /// Execute one iteration with the CUDA backend. Checkpoints can be resumed
    /// with either backend.
    #[cfg(feature = "cuda")]
    pub fn step_cuda(
        &mut self,
        store: &FrameStore,
        cuda: &crate::cuda::Cuda,
    ) -> Result<bool, String> {
        self.step_with(store, Some(crate::cuda::StreamFrames::new(cuda)))
    }

    /// Execute a CUDA step using delta-coded photon lists held in host memory.
    #[cfg(feature = "cuda")]
    pub fn step_cuda_packed(
        &mut self,
        store: &crate::cuda::PackedFrameStore,
        cuda: &crate::cuda::Cuda,
    ) -> Result<bool, String> {
        self.step_with(
            &store.store,
            Some(crate::cuda::StreamFrames {
                cuda,
                packed: Some(&store.photons),
            }),
        )
    }

    fn step_with(
        &mut self,
        store: &FrameStore,
        #[cfg(feature = "cuda")] cuda: Option<crate::cuda::StreamFrames<'_>>,
    ) -> Result<bool, String> {
        let p = &mut self.progress;
        let Some(stage) = p.schedule.stages.get(p.stage) else {
            return Ok(false);
        };
        if !p
            .images
            .iter()
            .copied()
            .eq(store.frames.iter().map(|f| f.image))
        {
            return Err("checkpoint and store frame IDs differ".into());
        }
        if self.levels.is_none() {
            let candidates = if p.stage == 0 {
                p.candidates.as_ref()
            } else {
                None
            };
            let mut levels = Levels::new(&self.model, stage, candidates)?;
            let final_level = levels.samples.last_mut().unwrap();
            levels.global_len = final_level.len();
            levels.fixed_indices = Self::append_fixed(final_level, p);
            self.levels = Some(levels);
        }
        let levels = self.levels.as_ref().unwrap();
        let rescan = stage.rescan_every != 0
            && p.iteration > 0
            && p.iteration.is_multiple_of(stage.rescan_every);
        let final_level = levels.samples.last().unwrap();
        let previous = if p.iteration == 0
            && p.stage > 0
            && (levels.samples.len() > 1 || stage.fixed_posterior_step)
        {
            let previous = &p.schedule.stages[p.stage - 1];
            let mut sampling =
                previous.sampling(*previous.orders.last().unwrap(), &self.model.group);
            Self::append_fixed(&mut sampling, p);
            Some(sampling)
        } else {
            None
        };
        let incumbent = if let Some(old) = previous.as_ref().filter(|_| levels.samples.len() > 1) {
            let base = &levels.samples[0];
            // The final-level index must exclude extra, frame-local samples.
            let final_grid;
            let target = if levels.fixed_indices.is_empty() {
                final_level
            } else {
                final_grid = stage.sampling(*stage.orders.last().unwrap(), &base.group);
                &final_grid
            };
            let index = NearestIndex::new(target);
            p.fits
                .iter()
                .zip(&p.images)
                .map(|(fit, image)| {
                    if levels.fixed_indices.contains_key(image) {
                        return Vec::new();
                    }
                    fit.posterior
                        .iter()
                        .filter_map(|entry| {
                            index
                                .nearest(old.quats[entry.orientation as usize])
                                .map(|(j, _)| j)
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        } else {
            p.fits
                .iter()
                .zip(&p.images)
                .map(|(fit, image)| {
                    if levels.fixed_indices.contains_key(image) {
                        return Vec::new();
                    }
                    fit.posterior.iter().map(|p| p.orientation).collect()
                })
                .collect()
        };
        let mut searches: Vec<_> = p
            .fits
            .iter()
            .enumerate()
            .map(|(k, _)| {
                if levels.fixed_indices.contains_key(&p.images[k]) {
                    return None;
                }
                if let Some(c) = &levels.candidates {
                    let row = &c[k];
                    return if p.bootstrapping && row.is_empty() {
                        None
                    } else if rescan && !p.bootstrapping && p.iteration > 0 {
                        Some(Vec::new())
                    } else {
                        Some(row.clone())
                    };
                }
                Some(if !rescan && levels.samples.len() > 1 {
                    levels.ancestors(&incumbent[k])
                } else {
                    Vec::new()
                })
            })
            .collect();
        let include_prior_modes = |sampling: &Sampling, searches: &mut [Option<Vec<u32>>]| {
            let Some(priors) = p.priors.as_ref().filter(|p| {
                !p.orientations.is_empty() && matches!(p.mode, PriorMode::VonMisesFisher { concentration } if concentration > 0.)
            }) else {
                return;
            };
            let nearest = NearestIndex::new(sampling);
            for (&image, row) in p.images.iter().zip(searches) {
                let Some(&q) = priors.orientations.get(&image) else {
                    continue;
                };
                if row.as_ref().is_some_and(Vec::is_empty) {
                    continue;
                }
                let j = nearest.nearest(q).unwrap().0;
                let row = row.get_or_insert_with(Vec::new);
                if let Err(at) = row.binary_search(&j) {
                    row.insert(at, j);
                }
            }
        };
        let beta = stage.betas[p.temperature];
        let options = Options {
            beta,
            d_min: stage.d_min,
            epsilon: p.schedule.epsilon,
            fit_scale: p.iteration >= stage.hold_scale,
            update: Update::ExpectedSplit,
            cap: p.schedule.cap.unwrap_or(f32::INFINITY),
            screen_clip: p.schedule.screen_clip.unwrap_or(f32::INFINITY),
        };
        let mut transition = previous
            .as_ref()
            .filter(|_| stage.fixed_posterior_step)
            .map(|sampling| (self.model.clone(), sampling));
        let fixed_posterior_change = transition
            .as_mut()
            .map(|(model, sampling)| {
                reference::compress_with(
                    model,
                    store,
                    sampling,
                    &p.fits,
                    stage.d_min,
                    #[cfg(feature = "cuda")]
                    cuda,
                )
            })
            .transpose()?;
        // Commit a stage transition only after its first full iteration succeeds.
        let model = transition
            .as_mut()
            .map_or(&mut self.model, |(model, _)| model);
        let mut fit = p.fits.clone();
        let scale_calibration = match &p.priors {
            Some(priors) => reference::calibrate_initial_scales(
                model,
                store,
                &mut fit,
                priors,
                stage.d_min,
                options.cap,
            )?,
            None => None,
        };
        let mut scored_pairs = 0;
        let mut photon_orientation_pairs = 0;
        for (level, sampling) in levels.samples.iter().enumerate().take(levels.parents.len()) {
            reference::screen_searches(
                model,
                store,
                sampling,
                sampling.len(),
                &mut searches,
                stage.d_min,
                stage.screen,
                options.screen_clip,
                #[cfg(feature = "cuda")]
                cuda,
            )?;
            include_prior_modes(sampling, &mut searches);
            if !searches.iter().any(Option::is_some) {
                break;
            }
            let d = reference::run(
                model,
                store,
                sampling,
                &mut fit,
                &searches,
                Options {
                    fit_scale: false,
                    ..options
                },
                reference::Execution::new(
                    reference::Pass::Evaluate,
                    #[cfg(feature = "cuda")]
                    cuda,
                )
                .with_priors(p.priors.as_ref()),
            )?;
            scored_pairs += d.scored_pairs;
            photon_orientation_pairs += d.photon_orientation_pairs;
            for (search, fit) in searches.iter_mut().zip(&fit) {
                if search.is_some() {
                    *search = Some(levels.children_of(level, fit));
                }
            }
        }
        if levels.samples.len() > 1 {
            // A coarse sample can score poorly even when one of its fine
            // children scores well. Always recheck retained fine hypotheses.
            for (row, previous) in searches.iter_mut().zip(incumbent) {
                if let Some(row) = row {
                    row.extend(previous);
                    row.sort_unstable();
                    row.dedup();
                }
            }
        }
        reference::screen_searches(
            model,
            store,
            final_level,
            levels.global_len,
            &mut searches,
            stage.d_min,
            stage.screen,
            p.schedule.screen_clip.unwrap_or(f32::INFINITY),
            #[cfg(feature = "cuda")]
            cuda,
        )?;
        include_prior_modes(final_level, &mut searches);
        for (&image, row) in p.images.iter().zip(&mut searches) {
            if let Some(&j) = levels.fixed_indices.get(&image) {
                *row = Some(vec![j]);
            }
        }
        let mut diagnostics = reference::run(
            model,
            store,
            final_level,
            &mut fit,
            &searches,
            options,
            reference::Execution::new(
                reference::Pass::Iterate,
                #[cfg(feature = "cuda")]
                cuda,
            )
            .with_priors(p.priors.as_ref())
            .with_global_len(levels.global_len),
        )?;
        if let Some((model, _)) = transition {
            self.model = model;
        }
        diagnostics.scored_pairs += scored_pairs;
        diagnostics.photon_orientation_pairs += photon_orientation_pairs;
        let previous = p
            .history
            .last()
            .filter(|r| r.stage == p.stage && r.beta == beta && p.temperature_iterations > 0);
        let plateau = previous.is_some_and(|r| {
            (diagnostics.information - r.diagnostics.information).abs()
                <= stage.information_tolerance
        });
        let stable = plateau && diagnostics.relative_change <= stage.map_tolerance;
        let next_order = p
            .schedule
            .stages
            .get(p.stage + 1)
            .is_some_and(|next| next.orders.last() > stage.orders.last());
        let small_gain = next_order
            && previous.is_some_and(|r| {
                let old = r.diagnostics.log_likelihood;
                (diagnostics.log_likelihood - old).abs() <= stage.likelihood_tolerance * old.abs()
            });
        p.fits = fit;
        p.history.push(Record {
            stage: p.stage,
            iteration: p.iteration,
            beta,
            diagnostics,
            fixed_posterior_change,
            scale_calibration,
        });
        p.iteration += 1;
        p.temperature_iterations += 1;
        let capped = p.temperature_iterations >= stage.max_iterations;
        if p.temperature_iterations >= stage.min_iterations
            && (capped || stable || plateau && p.temperature + 1 < stage.betas.len() || small_gain)
        {
            p.temperature_iterations = 0;
            if p.temperature + 1 < stage.betas.len() {
                p.temperature += 1;
            } else if p.bootstrapping {
                p.bootstrapping = false;
            } else {
                p.stage += 1;
                p.iteration = 0;
                p.temperature = 0;
                self.levels = None;
            }
        }
        Ok(true)
    }

    /// Atomically replace an HDF5 checkpoint with the current grid and progress.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let metadata = Checkpoint {
            version: 1,
            cell: self.model.cell,
            d_min: self.model.d_min,
            radius: self.model.radius,
            growth: self.model.growth,
            sigma: self.model.sigma,
            step: Some(self.model.step()),
            storage: self.model.storage(),
            group: self.model.group.clone(),
            progress: &self.progress,
        };
        let name = path
            .file_name()
            .ok_or("checkpoint needs a filename")?
            .to_string_lossy();
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let temp = path.with_file_name(format!(".{name}.{}.{id}.tmp", std::process::id()));
        let file = File::create_excl(&temp).map_err(|e| e.to_string())?;
        let result = (|| {
            let root = file.group("/").map_err(|e| e.to_string())?;
            write_1d(
                &root,
                "state_json",
                &serde_json::to_vec(&metadata).map_err(|e| e.to_string())?,
            )?;
            write_1d(&root, "model", self.model.values())?;
            drop(root);
            file.close().map_err(|e| e.to_string())?;
            std::fs::rename(&temp, path).map_err(|e| e.to_string())
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(temp);
        }
        result
    }

    pub fn load(path: &Path, store: &FrameStore) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| e.to_string())?;
        let root = file.group("/").map_err(|e| e.to_string())?;
        let meta: Checkpoint<Progress> =
            serde_json::from_slice(&read_1d::<u8>(&root, "state_json")?)
                .map_err(|e| e.to_string())?;
        if meta.version != 1 {
            return Err("unsupported EMC checkpoint version".into());
        }
        let mut model = Model::gaussian_with(
            meta.cell,
            meta.d_min,
            crate::model::Radius {
                base: meta.radius,
                growth: meta.growth,
            },
            meta.sigma,
            meta.step.unwrap_or_else(|| Model::default_step(meta.cell)),
            meta.storage,
            &meta.group,
            |_| 0.,
        )?;
        let values: Vec<f32> = read_1d(&root, "model")?;
        if values.len() != model.values.len() || values.iter().any(|x| !x.is_finite() || *x < 0.) {
            return Err("invalid checkpoint grid".into());
        }
        model.values = values;
        validate(&model, &meta.progress.schedule, store)?;
        if !meta
            .progress
            .images
            .iter()
            .copied()
            .eq(store.frames.iter().map(|f| f.image))
            || meta.progress.fits.len() != store.frames.len()
            || meta.progress.stage > meta.progress.schedule.stages.len()
        {
            return Err("checkpoint and store or schedule differ".into());
        }
        if let Some(priors) = &meta.progress.priors {
            priors.validate()?;
        }
        Ok(Self {
            model,
            progress: meta.progress,
            levels: None,
        })
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct Checkpoint<P> {
    version: u32,
    cell: [f64; 6],
    d_min: f64,
    radius: f64,
    /// The radius growth with |q|, absent (zero) before it existed.
    #[serde(default)]
    growth: f64,
    sigma: f64,
    /// The voxel, absent from checkpoints before patch storage (the default voxel).
    #[serde(default)]
    step: Option<f64>,
    #[serde(default)]
    storage: Storage,
    group: Vec<Quat>,
    progress: P,
}

fn validate(model: &Model, schedule: &Schedule, store: &FrameStore) -> Result<(), String> {
    if schedule.stages.is_empty()
        || store.frames.is_empty()
        || !(0. < schedule.epsilon && schedule.epsilon <= 1.)
    {
        return Err("schedule requires stages, frames and posterior epsilon in (0, 1]".into());
    }
    for stage in &schedule.stages {
        if store.info.d_min.is_some_and(|d| stage.d_min < d) {
            return Err("EMC stage resolution exceeds the frame store cutoff".into());
        }
        if !stage.d_min.is_finite()
            || stage.d_min < model.d_min
            || store.table.prefix_for(stage.d_min) == 0
            || stage.orders.is_empty()
            || stage.orders[0] == 0
            || stage.orders.windows(2).any(|w| w[0] >= w[1])
            || stage.betas.is_empty()
            || stage.betas.iter().any(|&b| !(0. < b && b <= 1.))
            || stage.betas.windows(2).any(|w| w[0] >= w[1])
            || stage.min_iterations == 0
            || stage.max_iterations < stage.min_iterations
            || [
                stage.map_tolerance,
                stage.information_tolerance,
                stage.likelihood_tolerance,
            ]
            .iter()
            .any(|&v| !v.is_finite() || v < 0.)
        {
            return Err("invalid EMC stage".into());
        }
    }
    if schedule.stages[0].fixed_posterior_step {
        return Err("a fixed posterior step needs a previous stage".into());
    }
    if schedule.stages.windows(2).any(|w| w[0].d_min < w[1].d_min) {
        return Err("schedule must run in ascending resolution".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detector::DetectorTable;
    use crate::quaternion::IDENTITY;
    use crate::synthetic::{self, Settings};

    #[test]
    fn resume_repeats_hierarchical_trajectory() {
        let model = Model::gaussian(
            [10., 11., 12., 90., 90., 90.],
            4.,
            0.032,
            0.015,
            &[IDENTITY],
            7,
            &BTreeMap::new(),
        )
        .unwrap();
        let table = DetectorTable::from_parts(
            [0., 0., 1.],
            [3, 1],
            vec![0, 1, 2],
            vec![[0.1, 0., 0.], [0., 0.18, 0.], [0., 0., 0.24]],
            vec![0.8, 0.9, 1.],
        )
        .unwrap();
        let data = synthetic::generate(
            &model,
            table,
            Settings {
                frames: 4,
                seed: 1,
                background_ratio: 20.,
                scale: 20.,
                scale_variation: 0.1,
            },
            Some(&[IDENTITY; 4]),
        )
        .unwrap();
        let stage = Stage {
            d_min: 4.2,
            orders: vec![1],
            betas: vec![0.2, 1.],
            min_iterations: 1,
            max_iterations: 1,
            hold_scale: 1,
            fixed_posterior_step: false,
            monte_carlo_weights: 0,
            screen: 0,
            rescan_every: 1,
            map_tolerance: 0.,
            information_tolerance: 0.,
            likelihood_tolerance: 0.,
        };
        let fine = Stage {
            d_min: 4.,
            orders: vec![1, 2, 3],
            betas: vec![1.],
            max_iterations: 4,
            map_tolerance: f64::MAX,
            information_tolerance: f64::MAX,
            fixed_posterior_step: true,
            ..stage.clone()
        };
        let schedule = Schedule {
            epsilon: 1e-3,
            cap: None,
            screen_clip: None,
            stages: vec![stage, fine],
        };
        let candidates = Candidates {
            order: 1,
            indices: vec![vec![0], vec![], vec![0], vec![]],
        };
        let exact = crate::quaternion::normalize([1., 0.013, 0.02, 0.04]);
        let mut original = Reconstruction::new(model, &data.store, schedule, Some(candidates))
            .unwrap()
            .with_priors(Priors {
                mode: PriorMode::Fixed,
                orientations: BTreeMap::from([(2, exact)]),
            })
            .unwrap();
        assert!(original.step(&data.store).unwrap());
        assert!(original.fits()[1].posterior.is_empty());
        let file =
            std::env::temp_dir().join(format!("quicken-emc-state-{}.h5", std::process::id()));
        original.save(&file).unwrap();
        let mut resumed = Reconstruction::load(&file, &data.store).unwrap();
        while original.step(&data.store).unwrap() {
            assert!(resumed.step(&data.store).unwrap());
            assert_eq!(original.model.values(), resumed.model.values());
            assert_eq!(original.fits(), resumed.fits());
        }
        assert!(!resumed.step(&data.store).unwrap());
        assert_eq!(resumed.history().len(), 5);
        assert!(resumed.history()[3].fixed_posterior_change.is_some());
        assert!(resumed.fits().iter().all(|f| !f.posterior.is_empty()));
        let sampling = resumed.posterior_sampling().unwrap();
        let fixed = &resumed.fits()[2].posterior;
        assert_eq!(fixed.len(), 1);
        assert_eq!(fixed[0].probability, 1.);
        for (a, b) in sampling.quats[fixed[0].orientation as usize]
            .iter()
            .zip(exact)
        {
            assert!((a - b).abs() < 1e-15);
        }
        assert!(
            resumed
                .fits()
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != 2)
                .all(|(_, f)| f
                    .posterior
                    .iter()
                    .all(|p| (p.orientation as usize) < sampling.len() - 1))
        );
        std::fs::remove_file(file).unwrap();
    }
}
