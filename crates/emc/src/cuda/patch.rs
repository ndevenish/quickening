//! Patch-only scoring on the GPU (docs/quicken-emc-plan.md, packet 12): the
//! background-free score of each frame–orientation pair over the orientation's
//! lattice-patch pixels, found on the device from a [`PatchIndex`].

use super::*;
use crate::{model::Storage, patches::PatchIndex, quaternion::matrix};
use std::time::Instant;

/// The device copy of a [`PatchIndex`].
struct DevicePatches {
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
    fn upload(stream: &Arc<CudaStream>, index: &PatchIndex) -> Result<Self, String> {
        let dims = index
            .dims
            .map(|d| u32::try_from(d).map_err(|_| "patch index too large"));
        Ok(Self {
            centers: stream
                .clone_htod(index.centers.as_flattened())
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
struct DenseTile {
    counts: CudaSlice<f32>,
    backgrounds: CudaSlice<f32>,
    masked: CudaSlice<u8>,
}

impl DenseTile {
    fn build(cuda: &Cuda, tile: &DeviceTile, rows: usize, pixels: u32) -> Result<Self, String> {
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
    fn patch_scores(
        &self,
        grid: &Grid,
        patches: &DevicePatches,
        prior: &CudaSlice<f32>,
        dense: &DenseTile,
        tile: &DeviceTile,
        pairs: &[Pair],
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
            .arg(&mut scores);
        // Each block writes its group's scores, and every pair is in one group.
        unsafe { launch.launch(blocks(groups as u32, 1)) }.map_err(cuda_error)?;
        Ok(scores)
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
            let patch =
                self.patch_scores(&grid, &patches, &full.prior, &dense, &device, &tile.pairs)?;
            self.stream.synchronize().map_err(cuda_error)?;
            patch_seconds += started.elapsed().as_secs_f64();
            let started = Instant::now();
            let reference = full
                .score(self, &grid, &device, count)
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

    #[test]
    #[ignore = "requires a CUDA device"]
    fn patch_score_matches_full_score() {
        let (model, store) = bench::fixture_with([160, 128], 3, Storage::Patches).unwrap();
        let sampling = Sampling::full(2);
        let rate = Cuda::new(0)
            .unwrap()
            .patch_rate(&model, &store, &sampling, &[1., 2., 0.5], 4.)
            .unwrap();
        assert!(rate.patch_fraction < 0.5, "{rate:?}");
        assert!(rate.max_relative_difference < 1e-5, "{rate:?}");
    }
}
