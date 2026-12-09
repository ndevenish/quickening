//! Patch-only scoring on the GPU (docs/quicken-emc-plan.md, packet 12): the
//! background-free score of each frame–orientation pair over the orientation's
//! lattice-patch pixels, found on the device from a [`PatchIndex`].

use super::*;
use crate::{model::Storage, patches::PatchIndex, quaternion::matrix};
use std::time::Instant;

/// The device copy of a [`PatchIndex`].
pub(super) struct DevicePatches {
    centers: CudaSlice<f64>,
    centers_len: u32,
    starts: CudaSlice<u32>,
    entries: CudaSlice<u32>,
    low: [f64; 3],
    dims: [u32; 3],
    cell: f64,
    reach: f64,
    s0: [f64; 3],
}

macro_rules! patch_args {
    ($launch:expr, $p:expr) => {
        $launch
            .arg(&$p.centers)
            .arg(&$p.centers_len)
            .arg(&$p.starts)
            .arg(&$p.entries)
            .arg(&$p.low[0])
            .arg(&$p.low[1])
            .arg(&$p.low[2])
            .arg(&$p.dims[0])
            .arg(&$p.dims[1])
            .arg(&$p.dims[2])
            .arg(&$p.cell)
            .arg(&$p.reach)
            .arg(&$p.s0[0])
            .arg(&$p.s0[1])
            .arg(&$p.s0[2])
    };
}

impl DevicePatches {
    /// The patches of a patch-stored model, or `None` for dense storage, which keeps the
    /// full-detector kernels.
    pub(super) fn for_model(
        stream: &Arc<CudaStream>,
        model: &Model,
        table: &crate::detector::DetectorTable,
        pixels: usize,
    ) -> Result<Option<Self>, String> {
        if model.storage() != Storage::Patches {
            return Ok(None);
        }
        Self::upload(stream, &PatchIndex::new(model, table, pixels)?).map(Some)
    }

    fn upload(stream: &Arc<CudaStream>, index: &PatchIndex) -> Result<Self, String> {
        let dims = index
            .dims
            .map(|d| u32::try_from(d).map_err(|_| "patch index too large"));
        Ok(Self {
            centers: stream
                .clone_htod(
                    &index
                        .centers
                        .iter()
                        .zip(&index.reaches)
                        .flat_map(|(c, &r)| [c[0], c[1], c[2], r])
                        .collect::<Vec<_>>(),
                )
                .map_err(cuda_error)?,
            centers_len: u32::try_from(index.centers.len()).map_err(|_| "too many reflections")?,
            starts: stream.clone_htod(&index.starts).map_err(cuda_error)?,
            entries: stream.clone_htod(&index.entries).map_err(cuda_error)?,
            low: index.low,
            dims: [dims[0]?, dims[1]?, dims[2]?],
            cell: index.cell,
            reach: index.reach,
            s0: index.s0,
        })
    }
}

/// A tile's frames as dense per-row arrays over the table entries.
pub(super) struct DenseTile {
    counts: CudaSlice<f32>,
    backgrounds: CudaSlice<f32>,
    masked: CudaSlice<u8>,
}

impl DenseTile {
    pub(super) fn build(
        cuda: &Cuda,
        tile: &DeviceTile,
        rows: usize,
        pixels: u32,
    ) -> Result<Self, String> {
        let stream = &cuda.stream;
        let len = rows * pixels as usize;
        let mut dense = Self {
            counts: stream.alloc_zeros(len).map_err(cuda_error)?,
            backgrounds: stream.alloc_zeros(len).map_err(cuda_error)?,
            masked: stream.alloc_zeros(len).map_err(cuda_error)?,
        };
        let mut launch = stream.launch_builder(&cuda.densify);
        launch
            .arg(&tile.photons.device)
            .arg(&tile.masks.device)
            .arg(&tile.rows.device)
            .arg(&pixels)
            .arg(&mut dense.counts)
            .arg(&mut dense.backgrounds)
            .arg(&mut dense.masked);
        // Each block writes its own row.
        unsafe { launch.launch(blocks(rows as u32, 1)) }.map_err(cuda_error)?;
        Ok(dense)
    }
}

/// Measured rates of the patch score against the full score on the same pairs.
#[derive(Clone, Copy, Debug)]
pub struct PatchRate {
    pub pairs: usize,
    /// Mean patch pixels per pair (the visited entries within reach).
    pub patch_fraction: f64,
    pub patch_seconds: f64,
    pub full_seconds: f64,
    /// Largest |patch − full| / max(|full|, 1) over the pairs.
    pub max_relative_difference: f64,
}

impl Cuda {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn patch_scores(
        &self,
        grid: &Grid,
        patches: &DevicePatches,
        prior: &CudaSlice<f32>,
        dense: &DenseTile,
        tile: &DeviceTile,
        pairs: &[Pair],
        cap: f32,
    ) -> Result<CudaSlice<f64>, String> {
        let stream = &self.stream;
        // Group the pairs by orientation, at most one per row (the kernel's group_max).
        let mut order: Vec<u32> = (0..pairs.len() as u32).collect();
        order.sort_by_key(|&k| (pairs[k as usize].orientation, pairs[k as usize].row));
        let mut starts = vec![0u32];
        for (n, w) in order.windows(2).enumerate() {
            let (a, b) = (&pairs[w[0] as usize], &pairs[w[1] as usize]);
            let size = n as u32 + 1 - starts.last().unwrap();
            if a.orientation != b.orientation || size == TILE_FRAMES as u32 {
                starts.push(n as u32 + 1);
            }
        }
        starts.push(order.len() as u32);
        let groups = starts.len() - 1;
        let starts = stream.clone_htod(&starts).map_err(cuda_error)?;
        let order = stream.clone_htod(&order).map_err(cuda_error)?;
        let mut scores = unsafe { stream.alloc(pairs.len()) }.map_err(cuda_error)?;
        let mut launch = stream.launch_builder(&self.patch_score);
        grid_args!(launch, grid);
        patch_args!(launch, patches);
        launch
            .arg(prior)
            .arg(&dense.counts)
            .arg(&dense.backgrounds)
            .arg(&dense.masked)
            .arg(&tile.rows.device)
            .arg(&tile.pairs.device)
            .arg(&starts)
            .arg(&order)
            .arg(&cap)
            .arg(&mut scores);
        // Each block writes its group's scores, and every pair is in one group.
        unsafe { launch.launch(blocks(groups as u32, 1)) }.map_err(cuda_error)?;
        Ok(scores)
    }

    /// S_j over the patch pixels of each of `orientations`, into `signal`.
    pub(super) fn patch_integrate(
        &self,
        grid: &Grid,
        patches: &DevicePatches,
        orientations: &CudaSlice<u32>,
        count: usize,
        signal: &mut CudaSlice<f64>,
    ) -> Result<(), DriverError> {
        if count == 0 {
            return Ok(());
        }
        let mut launch = self.stream.launch_builder(&self.patch_integrate);
        grid_args!(launch, grid);
        patch_args!(launch, patches);
        launch.arg(orientations).arg(signal);
        // Each block writes its own orientation's S_j.
        unsafe { launch.launch(blocks(count as u32, 1)) }?;
        Ok(())
    }

    /// Each tile row's scale, fitted on the device to its posterior (reference.rs,
    /// `Problem::scale`, over the patch pixels).
    pub(super) fn patch_scales(
        &self,
        grid: &Grid,
        patches: &DevicePatches,
        dense: &DenseTile,
        posterior: &[Vec<Posterior>],
        cap: f32,
    ) -> Result<Vec<f32>, DriverError> {
        let stream = &self.stream;
        let rows = posterior.len();
        let assigned: Vec<Assignment> = posterior
            .iter()
            .enumerate()
            .flat_map(|(r, p)| {
                crate::reference::scale_support(p)
                    .iter()
                    .map(move |p| Assignment {
                        row: r as u32,
                        orientation: p.orientation,
                        probability: p.probability,
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        if assigned.is_empty() {
            return Ok(vec![0.; rows]);
        }
        let assigned_device = stream.clone_htod(&assigned)?;
        let mut integrals = stream.alloc_zeros::<f64>(rows)?;
        let mut cursors = stream.alloc_zeros::<u32>(rows)?;
        let null = 0u64;
        let launch_terms = |integrals: &mut CudaSlice<f64>,
                            cursors: &mut CudaSlice<u32>,
                            terms: Option<&mut CudaSlice<[f32; 4]>>|
         -> Result<(), DriverError> {
            let mut launch = stream.launch_builder(&self.scale_terms);
            grid_args!(launch, grid);
            patch_args!(launch, patches);
            launch
                .arg(&dense.counts)
                .arg(&dense.backgrounds)
                .arg(&dense.masked)
                .arg(&assigned_device)
                .arg(integrals)
                .arg(cursors);
            match terms {
                Some(terms) => launch.arg(terms),
                None => launch.arg(&null),
            };
            // Terms go to slots claimed with atomicAdd; integrals add atomically.
            unsafe { launch.launch(blocks(assigned.len() as u32, 1)) }?;
            Ok(())
        };
        launch_terms(&mut integrals, &mut cursors, None)?;
        let counts = stream.clone_dtoh(&cursors)?;
        let mut offsets = vec![0u32];
        for &c in &counts {
            offsets.push(offsets.last().unwrap() + c);
        }
        let total = *offsets.last().unwrap() as usize;
        let mut terms = stream.alloc_zeros::<[f32; 4]>(total.max(1))?;
        let mut cursors = stream.clone_htod(&offsets[..rows])?;
        let mut unused = stream.alloc_zeros::<f64>(rows)?;
        launch_terms(&mut unused, &mut cursors, Some(&mut terms))?;
        let offsets = stream.clone_htod(&offsets)?;
        let mut scales = stream.alloc_zeros::<f32>(rows)?;
        let mut launch = stream.launch_builder(&self.scale_bisect);
        launch
            .arg(&terms)
            .arg(&offsets)
            .arg(&integrals)
            .arg(&cap)
            .arg(&mut scales);
        // One block per row writes its own scale.
        unsafe { launch.launch(blocks(rows as u32, 1)) }?;
        stream.clone_dtoh(&scales)
    }

    /// The numerator splat of `assigned` over patch pixels.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn patch_numerator(
        &self,
        grid: &Grid,
        patches: &DevicePatches,
        dense: &DenseTile,
        rows: &CudaSlice<Row>,
        assigned: &CudaSlice<Assignment>,
        count: usize,
        volume: &mut CudaSlice<f32>,
    ) -> Result<(), DriverError> {
        let mut launch = self.stream.launch_builder(&self.patch_numerator);
        grid_args!(launch, grid);
        patch_args!(launch, patches);
        launch
            .arg(&dense.counts)
            .arg(&dense.backgrounds)
            .arg(rows)
            .arg(assigned)
            .arg(volume);
        // Concurrent writes to the volume use atomicAdd.
        unsafe { launch.launch(blocks(count as u32, 1)) }?;
        Ok(())
    }

    /// The denominator splat of `exposures` over patch pixels.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn patch_denominator(
        &self,
        grid: &Grid,
        patches: &DevicePatches,
        exposures: &CudaSlice<Exposure>,
        count: usize,
        masked_pixels: &CudaSlice<u32>,
        masked_values: &CudaSlice<f64>,
        volume: &mut CudaSlice<f32>,
    ) -> Result<(), DriverError> {
        if count == 0 {
            return Ok(());
        }
        let mut launch = self.stream.launch_builder(&self.patch_denominator);
        grid_args!(launch, grid);
        patch_args!(launch, patches);
        launch
            .arg(exposures)
            .arg(masked_pixels)
            .arg(masked_values)
            .arg(volume);
        // Concurrent writes to the volume use atomicAdd.
        unsafe { launch.launch(blocks(count as u32, 1)) }?;
        Ok(())
    }

    /// Score every frame of `store` against every sample of `sampling` with both the
    /// patch kernel and the full on-the-fly kernel, at the given scales, and compare.
    /// The model must use patch storage.
    pub fn patch_rate(
        &self,
        model: &Model,
        store: &FrameStore,
        sampling: &Sampling,
        scales: &[f32],
        d_min: f64,
    ) -> Result<PatchRate, String> {
        if model.storage() != Storage::Patches {
            return Err("the patch score needs patch storage".into());
        }
        if scales.len() != store.frames.len() || sampling.is_empty() {
            return Err("patch rate needs one scale per frame and nonempty sampling".into());
        }
        let pixels = store.table.prefix_for(d_min);
        let rotations: Vec<_> = sampling.quats.iter().copied().map(matrix).collect();
        let index = PatchIndex::new(model, &store.table, pixels)?;
        let problem = Problem {
            model,
            store,
            signal_sum: Vec::new(),
            rotations,
            pixels,
            options: Options {
                d_min,
                beta: 1.,
                epsilon: 1e-6,
                fit_scale: false,
                update: Update::ExpectedSplit,
                cap: f32::INFINITY,
                screen_clip: f32::INFINITY,
            },
        };
        let grid = Grid::upload(&self.stream, model, store, &problem.rotations, pixels)?;
        let patches = DevicePatches::upload(&self.stream, &index)?;
        let orientations: Vec<_> = (0..sampling.len() as u32).collect();
        let started = Instant::now();
        let full = DeviceScore::prepare(
            self,
            &grid,
            &orientations,
            &sampling.weights,
            ScoreMode::OnTheFly,
            None,
        )?;
        self.stream.synchronize().map_err(cuda_error)?;
        let mut full_seconds = started.elapsed().as_secs_f64();
        let mut device = DeviceTile::new(&self.transfer).map_err(cuda_error)?;
        let (mut patch_seconds, mut max_difference, mut pairs) = (0., 0f64, 0);
        for start in (0..scales.len()).step_by(TILE_FRAMES) {
            let end = (start + TILE_FRAMES).min(scales.len());
            let mut tile = Tile::default();
            for (k, &scale) in (start..end).zip(&scales[start..end]) {
                tile.push(k, problem.frame(&store.frames[k]), &orientations, scale);
            }
            device.upload(&self.transfer, &tile).map_err(cuda_error)?;
            self.transfer.synchronize().map_err(cuda_error)?;
            let count = tile.pairs.len();
            let started = Instant::now();
            let dense = DenseTile::build(self, &device, tile.rows.len(), grid.pixels)?;
            let patch = self.patch_scores(
                &grid,
                &patches,
                &full.prior,
                &dense,
                &device,
                &tile.pairs,
                problem.options.cap,
            )?;
            self.stream.synchronize().map_err(cuda_error)?;
            patch_seconds += started.elapsed().as_secs_f64();
            let started = Instant::now();
            let reference = full
                .score(self, &grid, &device, count, problem.options.cap)
                .map_err(cuda_error)?;
            self.stream.synchronize().map_err(cuda_error)?;
            full_seconds += started.elapsed().as_secs_f64();
            let patch = self.stream.clone_dtoh(&patch).map_err(cuda_error)?;
            let reference = self.stream.clone_dtoh(&reference).map_err(cuda_error)?;
            for (a, b) in patch.iter().zip(&reference) {
                max_difference = max_difference.max((a - b).abs() / b.abs().max(1.));
            }
            pairs += count;
        }
        // The mean patch size, from the CPU index over a sample of orientations.
        let step = (sampling.len() / 64).max(1);
        let mut list = Vec::new();
        let (mut total, mut counted) = (0usize, 0usize);
        for rotation in problem.rotations.iter().step_by(step) {
            index.pixels(&store.table, rotation, &mut list);
            total += list.len();
            counted += 1;
        }
        Ok(PatchRate {
            pairs,
            patch_fraction: total as f64 / (counted * pixels) as f64,
            patch_seconds,
            full_seconds,
            max_relative_difference: max_difference,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With each pixel's term capped (reference.rs, `Options::cap`), the GPU scores
    /// (dense on the fly, materialized, and patch) match the scalar reference, and the
    /// device scale fit matches `Problem::scale`. The cap is small enough to bite here.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn capped_scores_and_scales_match_scalar() {
        let cuda = Cuda::new(0).unwrap();
        let sampling = Sampling::full(2);
        let scales = [4., 8., 2.];
        for storage in [Storage::Dense, Storage::Patches] {
            let (model, store) = bench::fixture_shaped([160, 128], 3, storage, 0.).unwrap();
            let modes: &[ScoreMode] = match storage {
                Storage::Dense => &[ScoreMode::OnTheFly, ScoreMode::Materialized],
                Storage::Patches => &[ScoreMode::OnTheFly],
            };
            for &mode in modes {
                for cap in [f32::INFINITY, 0.5] {
                    let error = cuda
                        .max_score_error(&model, &store, &sampling, &scales, 4., mode, cap)
                        .unwrap();
                    assert!(error < 1e-3, "{storage:?} {mode:?} cap {cap}: {error}");
                }
            }
        }
        // The device scale fit, over three orientations per frame.
        let (model, mut store) =
            bench::fixture_shaped([160, 128], 3, Storage::Patches, 0.).unwrap();
        let pixels = store.table.prefix_for(4.);
        let rotations: Vec<_> = sampling.quats.iter().copied().map(matrix).collect();
        // Frames with signal: about 30·W counts at frame k's own orientation k, and a
        // few bright outliers for the cap to hold.
        for (k, frame) in store.frames.iter_mut().enumerate() {
            frame.ones.clear();
            frame.multi.clear();
            frame.multi_count.clear();
            for (i, &q) in store.table.q[..pixels].iter().enumerate() {
                let w = model.sample(crate::quaternion::mat_vec(&rotations[k], q));
                let count = (30. * w).round() as u32 + if i % 97 == 0 { 300 } else { 0 };
                match count {
                    0 => {}
                    1 => frame.ones.push(i as u32),
                    _ => {
                        frame.multi.push(i as u32);
                        frame.multi_count.push(count);
                    }
                }
            }
        }
        let signal_sum: Vec<f64> = rotations
            .iter()
            .map(|r| {
                store.table.q[..pixels]
                    .iter()
                    .zip(&store.table.correction)
                    .map(|(&q, &c)| {
                        f64::from(model.sample(crate::quaternion::mat_vec(r, q)) * c as f32)
                    })
                    .sum()
            })
            .collect();
        let index = PatchIndex::new(&model, &store.table, pixels).unwrap();
        let grid = Grid::upload(&cuda.stream, &model, &store, &rotations, pixels).unwrap();
        let patches = DevicePatches::upload(&cuda.stream, &index).unwrap();
        let posterior: Vec<Vec<Posterior>> = (0..3u32)
            .map(|k| {
                [(k, 0.5), (k + 5, 0.3), (k + 11, 0.2)]
                    .map(|(orientation, probability)| Posterior {
                        orientation,
                        probability,
                    })
                    .to_vec()
            })
            .collect();
        let mut fitted = Vec::new();
        for cap in [f32::INFINITY, 2., 0.5] {
            let problem = Problem {
                model: &model,
                store: &store,
                rotations: rotations.clone(),
                pixels,
                signal_sum: signal_sum.clone(),
                options: Options {
                    d_min: 4.,
                    beta: 1.,
                    epsilon: 1e-6,
                    fit_scale: true,
                    update: Update::ExpectedSplit,
                    cap,
                    screen_clip: f32::INFINITY,
                },
            };
            let data: Vec<_> = store.frames.iter().map(|f| problem.frame(f)).collect();
            // At the scales the score check uses, the cap changes the scores.
            let changed: f64 = data
                .iter()
                .zip(scales)
                .flat_map(|(data, scale)| {
                    let problem = &problem;
                    (0..sampling.len()).map(move |j| {
                        let poisson = Problem {
                            options: Options {
                                cap: f32::INFINITY,
                                ..problem.options
                            },
                            rotations: problem.rotations.clone(),
                            signal_sum: problem.signal_sum.clone(),
                            ..*problem
                        };
                        poisson.log_score(data, scale, j, 0.)
                            - problem.log_score(data, scale, j, 0.)
                    })
                })
                .sum();
            assert_eq!(cap == f32::INFINITY, changed == 0., "cap {cap}: {changed}");
            let mut tile = Tile::default();
            for (k, data) in data.iter().enumerate() {
                tile.push(k, problem.frame(&store.frames[k]), &[0], 1.);
                assert!(!data.photons.is_empty());
            }
            let mut device = DeviceTile::new(&cuda.transfer).unwrap();
            device.upload(&cuda.transfer, &tile).unwrap();
            let dense = DenseTile::build(&cuda, &device, tile.rows.len(), grid.pixels).unwrap();
            let gpu = cuda
                .patch_scales(&grid, &patches, &dense, &posterior, cap)
                .unwrap();
            for ((data, p), gpu) in data.iter().zip(&posterior).zip(gpu) {
                let cpu = problem.scale_with(data, p, cap);
                assert!(cpu > 0.);
                fitted.push(cpu);
                assert!(
                    (gpu - cpu).abs() <= 1e-4 * cpu,
                    "cap {cap}: GPU {gpu} CPU {cpu}"
                );
            }
        }
        // The cap moves every frame's fit.
        assert!((0..3).all(|k| fitted[k] != fitted[6 + k]), "{fitted:?}");
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn patch_score_matches_full_score() {
        for growth in [0., 0.005] {
            let (model, store) =
                bench::fixture_shaped([160, 128], 3, Storage::Patches, growth).unwrap();
            let sampling = Sampling::full(2);
            let rate = Cuda::new(0)
                .unwrap()
                .patch_rate(&model, &store, &sampling, &[1., 2., 0.5], 4.)
                .unwrap();
            assert!(rate.patch_fraction < 0.5, "{rate:?}");
            assert!(rate.max_relative_difference < 1e-5, "{rate:?}");
        }
    }
}
