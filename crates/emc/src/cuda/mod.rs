//! CUDA kernels for the expected-split EMC iteration.

mod bench;
mod check;
mod packed;
pub use bench::{Benchmark, Rate};
pub use packed::PackedFrameStore;
use packed::PackedPhotons;

use rayon::prelude::*;

use std::{collections::BTreeMap, sync::Arc};

use quicken_accel::cuda::driver::{
    CudaFunction, CudaSlice, CudaStream, DeviceRepr, DriverError, LaunchConfig, PinnedHostSlice,
    PushKernelArg, ValidAsZeroBits,
};

use crate::{
    model::Model,
    quaternion::M3,
    reference::{
        self, Diagnostics, Execution, FrameData, FrameFit, Options, Pass, Posterior, Problem,
        Scored, Update,
    },
    sampling::Sampling,
    store::FrameStore,
};

const THREADS: u32 = 128;
const PIXELS_PER_BLOCK: u32 = THREADS * 8;
const PHOTONS_PER_BLOCK: u32 = THREADS * 8;
const TILE_FRAMES: usize = 16;
/// Photon, mask and pair entries per tile: room for 16 near-dense frames (galileo has
/// ~1.2·10⁶ photon entries per frame to 4 Å), so the patch score shares each
/// orientation's walk across a full tile.
const TILE_ENTRIES: usize = 32 * 1024 * 1024;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScoreMode {
    #[default]
    OnTheFly,
    Materialized,
}

#[derive(Debug)]
pub struct Cuda {
    mode: ScoreMode,
    stream: Arc<CudaStream>,
    transfer: Arc<CudaStream>,
    integrate: CudaFunction,
    score: CudaFunction,
    posterior: CudaFunction,
    compact: CudaFunction,
    numerator: CudaFunction,
    denominator: CudaFunction,
    densify: CudaFunction,
    patch_score: CudaFunction,
    patch_integrate: CudaFunction,
    scale_terms: CudaFunction,
    scale_bisect: CudaFunction,
    patch_numerator: CudaFunction,
    patch_denominator: CudaFunction,
    screen_init: CudaFunction,
    screen_scatter: CudaFunction,
    screen_w: CudaFunction,
    screen_select: CudaFunction,
}

impl Cuda {
    pub fn new(device: usize) -> Result<Self, String> {
        let (ctx, module) = quicken_accel::cuda::load(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/emc.fatbin")),
        )?;
        let load = || -> Result<Self, DriverError> {
            Ok(Self {
                mode: ScoreMode::default(),
                stream: ctx.new_stream()?,
                transfer: ctx.new_stream()?,
                integrate: module.load_function("integrate")?,
                score: module.load_function("score")?,
                posterior: module.load_function("posterior")?,
                compact: module.load_function("compact")?,
                numerator: module.load_function("numerator")?,
                denominator: module.load_function("denominator")?,
                densify: module.load_function("densify")?,
                patch_score: module.load_function("patch_score")?,
                patch_integrate: module.load_function("patch_integrate")?,
                scale_terms: module.load_function("scale_terms")?,
                scale_bisect: module.load_function("scale_bisect")?,
                patch_numerator: module.load_function("patch_numerator")?,
                patch_denominator: module.load_function("patch_denominator")?,
                screen_init: module.load_function("screen_init")?,
                screen_scatter: module.load_function("screen_scatter")?,
                screen_w: module.load_function("screen_w")?,
                screen_select: module.load_function("screen_select")?,
            })
        };
        load().map_err(cuda_error)
    }

    /// Select the score variant used by iterations and scheduled reconstruction.
    pub fn with_score_mode(mut self, mode: ScoreMode) -> Self {
        self.mode = mode;
        self
    }
}

fn cuda_error(error: DriverError) -> String {
    format!("EMC CUDA: {error}")
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Photon {
    pixel: u32,
    count: f32,
    background: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Row {
    photon_begin: u32,
    photon_end: u32,
    mask_begin: u32,
    mask_end: u32,
    pair_begin: u32,
    pair_end: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Pair {
    row: u32,
    orientation: u32,
    prior_offset: f32,
}

// These records consist exclusively of 32-bit scalars, matching kernels.cu.
unsafe impl DeviceRepr for Photon {}
unsafe impl DeviceRepr for Row {}
unsafe impl DeviceRepr for Pair {}
unsafe impl ValidAsZeroBits for Photon {}
unsafe impl ValidAsZeroBits for Row {}
unsafe impl ValidAsZeroBits for Pair {}

struct Grid {
    values: CudaSlice<f32>,
    mask: CudaSlice<u8>,
    q: CudaSlice<f64>,
    rotations: CudaSlice<f64>,
    correction: CudaSlice<f32>,
    bricks: CudaSlice<u32>,
    origins: CudaSlice<i32>,
    fractional: CudaSlice<f64>,
    bounds: CudaSlice<i32>,
    step: f64,
    side: u32,
    half: u32,
    n: u32,
    pixels: u32,
}

macro_rules! grid_args {
    ($launch:expr, $grid:expr) => {
        $launch
            .arg(&$grid.values)
            .arg(&$grid.mask)
            .arg(&$grid.q)
            .arg(&$grid.rotations)
            .arg(&$grid.correction)
            .arg(&$grid.bricks)
            .arg(&$grid.origins)
            .arg(&$grid.fractional)
            .arg(&$grid.bounds)
            .arg(&$grid.step)
            .arg(&$grid.side)
            .arg(&$grid.half)
            .arg(&$grid.n)
            .arg(&$grid.pixels)
    };
}

// After grid_args!, which it uses.
mod patch;
pub use patch::PatchRate;
mod screen;

fn blocks(x: u32, y: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (x, y, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl Grid {
    fn upload(
        stream: &Arc<CudaStream>,
        model: &Model,
        store: &FrameStore,
        rotations: &[M3],
        pixels: usize,
    ) -> Result<Self, String> {
        // Dense storage uploads one-element placeholders for the brick arrays.
        let (side, n, bricks, origins, fractional, bounds) = match &model.layout {
            crate::model::Layout::Dense { side } => (
                *side as u32,
                0,
                vec![u32::MAX],
                vec![0i32; 3],
                vec![0.; 9],
                vec![0i32; 3],
            ),
            crate::model::Layout::Bricks(b) => {
                let origins = b
                    .origin
                    .iter()
                    .flatten()
                    .map(|&o| i32::try_from(o).map_err(|_| "brick origin exceeds i32"))
                    .collect::<Result<Vec<_>, _>>()?;
                (
                    0,
                    u32::try_from(b.n).map_err(|_| "brick edge exceeds u32")?,
                    b.table.clone(),
                    origins,
                    b.to_fractional.as_flattened().to_vec(),
                    b.bounds.to_vec(),
                )
            }
        };
        if model.values.len() > u32::MAX as usize || pixels > i32::MAX as usize {
            return Err("EMC CUDA grid or detector exceeds kernel index range".into());
        }
        let q: &[[f64; 3]] = &store.table.q[..pixels];
        let correction: Vec<_> = store.table.correction[..pixels]
            .iter()
            .map(|&c| c as f32)
            .collect();
        let mask: Vec<_> = model.mask.iter().copied().map(u8::from).collect();
        Ok(Self {
            values: stream.clone_htod(&model.values).map_err(cuda_error)?,
            mask: stream.clone_htod(&mask).map_err(cuda_error)?,
            q: stream.clone_htod(q.as_flattened()).map_err(cuda_error)?,
            rotations: stream
                .clone_htod(rotations.as_flattened().as_flattened())
                .map_err(cuda_error)?,
            correction: stream.clone_htod(&correction).map_err(cuda_error)?,
            bricks: stream.clone_htod(&bricks).map_err(cuda_error)?,
            origins: stream.clone_htod(&origins).map_err(cuda_error)?,
            fractional: stream.clone_htod(&fractional).map_err(cuda_error)?,
            bounds: stream.clone_htod(&bounds).map_err(cuda_error)?,
            step: model.step,
            side,
            half: u32::try_from(model.half).map_err(|_| "model grid exceeds u32")?,
            n,
            pixels: pixels as u32,
        })
    }
}

struct DeviceScore {
    signal: CudaSlice<f64>,
    tomograms: Option<CudaSlice<f32>>,
    prior: CudaSlice<f32>,
}

impl DeviceScore {
    fn prepare(
        cuda: &Cuda,
        grid: &Grid,
        needed: &[u32],
        weights: &[f64],
        mode: ScoreMode,
        patches: Option<&patch::DevicePatches>,
    ) -> Result<Self, String> {
        let stream = &cuda.stream;
        let mut signal = stream.alloc_zeros(weights.len()).map_err(cuda_error)?;
        let prior: Vec<_> = weights.iter().map(|&w| libm::logf(w as f32)).collect();
        let prior = stream.clone_htod(&prior).map_err(cuda_error)?;
        if let Some(patches) = patches {
            // Patch-only: S_j over each orientation's patch pixels; the patch score sums
            // its own S over the frame's unmasked patch pixels.
            let indices = stream.clone_htod(needed).map_err(cuda_error)?;
            cuda.patch_integrate(grid, patches, &indices, needed.len(), &mut signal)
                .map_err(cuda_error)?;
            return Ok(Self {
                signal,
                tomograms: None,
                prior,
            });
        }
        let mut tomograms = match mode {
            ScoreMode::OnTheFly => None,
            ScoreMode::Materialized => {
                let len = weights
                    .len()
                    .checked_mul(grid.pixels as usize)
                    .filter(|&n| n <= 128 * 1024 * 1024)
                    .ok_or("EMC materialized tomograms exceed the 512 MiB limit")?;
                // Each needed orientation is filled by integrate before score reads it.
                Some(unsafe { stream.alloc(len) }.map_err(cuda_error)?)
            }
        };
        let null = 0u64;
        let indices = stream.clone_htod(needed).map_err(cuda_error)?;
        for start in (0..needed.len()).step_by(65535) {
            let end = (start + 65535).min(needed.len());
            let indices = indices.slice(start..end);
            let mut launch = stream.launch_builder(&cuda.integrate);
            grid_args!(launch, grid).arg(&indices).arg(&mut signal);
            if let Some(table) = tomograms.as_mut() {
                launch.arg(table);
            } else {
                launch.arg(&null);
            }
            // Each block integrates its own pixel range and atomically adds to S_j.
            unsafe {
                launch.launch(blocks(
                    grid.pixels.div_ceil(PIXELS_PER_BLOCK),
                    (end - start) as u32,
                ))
            }
            .map_err(cuda_error)?;
        }
        Ok(Self {
            signal,
            tomograms,
            prior,
        })
    }

    fn score(
        &self,
        cuda: &Cuda,
        grid: &Grid,
        tile: &DeviceTile,
        count: usize,
        cap: f32,
    ) -> Result<CudaSlice<f64>, DriverError> {
        let stream = &cuda.stream;
        let mut scores = unsafe { stream.alloc(count) }?;
        let null = 0u64;
        let mut launch = stream.launch_builder(&cuda.score);
        grid_args!(launch, grid);
        if let Some(table) = &self.tomograms {
            launch.arg(table);
        } else {
            launch.arg(&null);
        }
        launch
            .arg(&self.signal)
            .arg(&self.prior)
            .arg(&tile.photons.device)
            .arg(&tile.masks.device)
            .arg(&tile.rows.device)
            .arg(&tile.pairs.device)
            .arg(&cap)
            .arg(&mut scores);
        // Each block writes exactly one score for its pair.
        unsafe { launch.launch(blocks(count as u32, 1)) }?;
        Ok(scores)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        background::RadialBins,
        detector::DetectorTable,
        quaternion::{IDENTITY, matrix},
        store::StoreInfo,
    };

    #[test]
    #[ignore = "requires a CUDA device"]
    fn integrates_and_scores_both_modes() {
        let cuda = Cuda::new(0).unwrap();
        let model = Model::gaussian(
            [10., 10., 10., 90., 90., 90.],
            4.,
            0.04,
            0.02,
            &[IDENTITY],
            3,
            &Default::default(),
        )
        .unwrap();
        let table = DetectorTable::from_parts(
            [0., 0., 1.],
            [2, 1],
            vec![0, 1],
            vec![[0.11, 0., 0.], [0.19, 0., 0.]],
            vec![0.8, 0.6],
        )
        .unwrap();
        let store = FrameStore {
            shape: None,
            bins: RadialBins::uniform(&table, 1),
            table,
            info: StoreInfo {
                source: String::new(),
                data: String::new(),
                d_min: Some(4.),
                d_max: None,
                epsilon: 1e-5,
                peak_min_pixels: 2,
                peak_max_pixels: 200,
            },
            frames: vec![],
        };
        let grid = Grid::upload(&cuda.stream, &model, &store, &[matrix(IDENTITY)], 2).unwrap();
        let stream = &cuda.stream;
        let mut tile = Tile::default();
        tile.push(
            0,
            FrameData {
                photons: vec![(0, 100., 1.)],
                masked: vec![1],
            },
            &[0],
            20.,
        );
        let mut device_tile = DeviceTile::new(&cuda.transfer).unwrap();
        device_tile.upload(&cuda.transfer, &tile).unwrap();
        let w = model.sample(store.table.q[0]);
        let expected_signal = f64::from(w * 0.8) + f64::from(model.sample(store.table.q[1]) * 0.6);
        let expected_score = f64::from(100. * libm::log1pf(20. * w) - 20. * (0.8 * w));
        for mode in [ScoreMode::OnTheFly, ScoreMode::Materialized] {
            let device = DeviceScore::prepare(&cuda, &grid, &[0], &[1.], mode, None).unwrap();
            let signal = stream.clone_dtoh(&device.signal).unwrap()[0];
            let scores = device
                .score(&cuda, &grid, &device_tile, 1, f32::INFINITY)
                .unwrap();
            let score = stream.clone_dtoh(&scores).unwrap()[0];
            assert!((signal - expected_signal).abs() < 1e-7);
            assert!((score - expected_score).abs() < 1e-3);
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Probability {
    orientation: u32,
    probability: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Assignment {
    row: u32,
    orientation: u32,
    probability: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Exposure {
    total: f64,
    orientation: u32,
    mask_begin: u32,
    mask_end: u32,
    reserved: u32,
}

// These layouts match the CUDA records, with a fully initialized reserved field.
unsafe impl DeviceRepr for Probability {}
unsafe impl ValidAsZeroBits for Probability {}
unsafe impl DeviceRepr for Assignment {}
unsafe impl DeviceRepr for Exposure {}

#[derive(Default)]
struct Tile {
    frames: Vec<(usize, FrameData)>,
    photons: Vec<Photon>,
    masks: Vec<u32>,
    rows: Vec<Row>,
    pairs: Vec<Pair>,
}

impl Tile {
    fn push(&mut self, frame: usize, data: FrameData, search: &[u32], scale: f32) {
        let photon_begin = self.photons.len() as u32;
        let mask_begin = self.masks.len() as u32;
        let pair_begin = self.pairs.len() as u32;
        self.photons
            .extend(data.photons.iter().map(|&(i, count, background)| Photon {
                pixel: i as u32,
                count,
                background,
            }));
        self.masks.extend(data.masked.iter().map(|&i| i as u32));
        self.pairs.extend(search.iter().map(|&orientation| Pair {
            prior_offset: 0.,
            row: self.rows.len() as u32,
            orientation,
        }));
        self.rows.push(Row {
            photon_begin,
            photon_end: self.photons.len() as u32,
            mask_begin,
            mask_end: self.masks.len() as u32,
            pair_begin,
            pair_end: self.pairs.len() as u32,
            scale,
        });
        self.frames.push((frame, data));
    }
}

struct Transfer<T> {
    host: Option<PinnedHostSlice<T>>,
    device: CudaSlice<T>,
}

impl<T: Copy + DeviceRepr + ValidAsZeroBits> Transfer<T> {
    fn new(stream: &Arc<CudaStream>) -> Result<Self, DriverError> {
        Ok(Self {
            host: None,
            device: stream.null()?,
        })
    }

    fn upload(&mut self, stream: &Arc<CudaStream>, source: &[T]) -> Result<(), DriverError> {
        if source.is_empty() {
            return Ok(());
        }
        if self
            .host
            .as_ref()
            .is_none_or(|host| host.len() < source.len())
        {
            let capacity = source.len().next_power_of_two();
            // The host slice is initialized below before it is passed to CUDA.
            self.host = Some(unsafe { stream.context().alloc_pinned(capacity) }?);
            self.device = unsafe { stream.alloc(capacity) }?;
        }
        let host = self.host.as_mut().unwrap();
        let buffer = host.as_mut_slice()?;
        buffer[..source.len()].copy_from_slice(source);
        // PinnedHostSlice is uploaded in full. Ensure the unused tail is initialized.
        // All participating record types permit a zero bit pattern.
        buffer[source.len()..].fill(unsafe { std::mem::zeroed() });
        stream.memcpy_htod(host, &mut self.device)
    }
}

struct DeviceTile {
    photons: Transfer<Photon>,
    masks: Transfer<u32>,
    rows: Transfer<Row>,
    pairs: Transfer<Pair>,
}

impl DeviceTile {
    fn new(stream: &Arc<CudaStream>) -> Result<Self, DriverError> {
        Ok(Self {
            photons: Transfer::new(stream)?,
            masks: Transfer::new(stream)?,
            rows: Transfer::new(stream)?,
            pairs: Transfer::new(stream)?,
        })
    }

    fn upload(&mut self, stream: &Arc<CudaStream>, tile: &Tile) -> Result<(), DriverError> {
        self.photons.upload(stream, &tile.photons)?;
        self.masks.upload(stream, &tile.masks)?;
        self.rows.upload(stream, &tile.rows)?;
        self.pairs.upload(stream, &tile.pairs)
    }
}

struct PendingPosterior {
    packed: CudaSlice<Probability>,
    lengths: CudaSlice<u32>,
    likelihood: CudaSlice<f64>,
}

impl PendingPosterior {
    fn download(self, stream: &Arc<CudaStream>) -> Result<PosteriorRows, DriverError> {
        let lengths = stream.clone_dtoh(&self.lengths)?;
        let likelihood = stream.clone_dtoh(&self.likelihood)?;
        let count: usize = lengths.iter().map(|&len| len as usize).sum();
        let packed = stream.clone_dtoh(&self.packed.slice(..count))?;
        let mut entries = packed.into_iter();
        let posterior = lengths
            .into_iter()
            .map(|len| {
                entries
                    .by_ref()
                    .take(len as usize)
                    .map(|entry| Posterior {
                        orientation: entry.orientation,
                        probability: entry.probability,
                    })
                    .collect()
            })
            .collect();
        Ok((posterior, likelihood))
    }
}

type PosteriorRows = (Vec<Vec<Posterior>>, Vec<f64>);

struct UpdateVolumes {
    numerator: CudaSlice<f32>,
    denominator: CudaSlice<f32>,
    exposure: Vec<f64>,
    masked: BTreeMap<(u32, u32), f64>,
}

impl UpdateVolumes {
    fn new(cuda: &Cuda, size: usize, orientations: usize) -> Result<Self, DriverError> {
        Ok(Self {
            numerator: cuda.stream.alloc_zeros(size)?,
            denominator: cuda.stream.alloc_zeros(size)?,
            exposure: vec![0.; orientations],
            masked: BTreeMap::new(),
        })
    }

    fn splat(
        &mut self,
        cuda: &Cuda,
        grid: &Grid,
        patch: Option<(&patch::DevicePatches, &patch::DenseTile)>,
        tile: &mut Tile,
        device: &mut DeviceTile,
        fits: &[FrameFit],
    ) -> Result<(), DriverError> {
        let mut assigned = Vec::new();
        let mut changed = false;
        let mut max_photons = 0;
        for (r, (fit, row)) in fits.iter().zip(&mut tile.rows).enumerate() {
            changed |= row.scale != fit.scale;
            row.scale = fit.scale;
            if fit.scale == 0. {
                continue;
            }
            max_photons = max_photons.max(row.photon_end - row.photon_begin);
            for p in &fit.posterior {
                assigned.push(Assignment {
                    row: r as u32,
                    orientation: p.orientation,
                    probability: p.probability,
                });
                let weight = f64::from(p.probability) * f64::from(fit.scale);
                self.exposure[p.orientation as usize] += weight;
                for &i in &tile.masks[row.mask_begin as usize..row.mask_end as usize] {
                    *self.masked.entry((p.orientation, i)).or_default() += weight;
                }
            }
        }
        if assigned.is_empty() {
            return Ok(());
        }
        let stream = &cuda.stream;
        if max_photons == 0 {
            return Ok(());
        }
        if changed {
            stream.memcpy_htod(&tile.rows, &mut device.rows.device)?;
        }
        let count = assigned.len() as u32;
        let assigned = stream.clone_htod(&assigned)?;
        if let Some((patches, dense)) = patch {
            return cuda.patch_numerator(
                grid,
                patches,
                dense,
                &device.rows.device,
                &assigned,
                count as usize,
                &mut self.numerator,
            );
        }
        let mut launch = stream.launch_builder(&cuda.numerator);
        grid_args!(launch, grid)
            .arg(&device.photons.device)
            .arg(&device.rows.device)
            .arg(&assigned)
            .arg(&mut self.numerator);
        // Concurrent writes to the volume use atomicAdd.
        let tiles = max_photons.div_ceil(PHOTONS_PER_BLOCK).min(65535);
        unsafe { launch.launch(blocks(count, tiles)) }?;
        Ok(())
    }

    fn splat_exposure(
        &mut self,
        cuda: &Cuda,
        grid: &Grid,
        patches: Option<&patch::DevicePatches>,
    ) -> Result<(), DriverError> {
        let stream = &cuda.stream;
        let mut exposed = Vec::new();
        let mut pixels = Vec::new();
        let mut values = Vec::new();
        let mut masks = std::mem::take(&mut self.masked).into_iter().peekable();
        for (j, total) in self
            .exposure
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, w)| w > 0.)
        {
            let begin = pixels.len() as u32;
            while let Some(((_, pixel), value)) = masks.next_if(|((k, _), _)| *k as usize == j) {
                pixels.push(pixel);
                values.push(value);
            }
            exposed.push(Exposure {
                total,
                orientation: j as u32,
                mask_begin: begin,
                mask_end: pixels.len() as u32,
                reserved: 0,
            });
        }
        let pixels = stream.clone_htod(&pixels)?;
        let values = stream.clone_htod(&values)?;
        let device = stream.clone_htod(&exposed)?;
        if let Some(patches) = patches {
            return cuda.patch_denominator(
                grid,
                patches,
                &device,
                exposed.len(),
                &pixels,
                &values,
                &mut self.denominator,
            );
        }
        for start in (0..exposed.len()).step_by(65535) {
            let end = (start + 65535).min(exposed.len());
            let chunk = device.slice(start..end);
            let mut launch = stream.launch_builder(&cuda.denominator);
            grid_args!(launch, grid)
                .arg(&chunk)
                .arg(&pixels)
                .arg(&values)
                .arg(&mut self.denominator);
            // Concurrent writes to the volume use atomicAdd.
            unsafe {
                launch.launch(blocks(
                    grid.pixels.div_ceil(PIXELS_PER_BLOCK),
                    (end - start) as u32,
                ))
            }?;
        }
        Ok(())
    }

    fn finish(
        mut self,
        cuda: &Cuda,
        grid: &Grid,
        patches: Option<&patch::DevicePatches>,
    ) -> Result<Volumes, DriverError> {
        self.splat_exposure(cuda, grid, patches)?;
        let stream = &cuda.stream;
        Ok((
            stream.clone_dtoh(&self.numerator)?,
            stream.clone_dtoh(&self.denominator)?,
        ))
    }
}

#[derive(Clone, Copy)]
pub(crate) struct StreamFrames<'a> {
    pub(crate) cuda: &'a Cuda,
    pub(crate) packed: Option<&'a [PackedPhotons]>,
}

impl<'a> StreamFrames<'a> {
    pub(crate) fn new(cuda: &'a Cuda) -> Self {
        Self { cuda, packed: None }
    }
}

type Volumes = (Vec<f32>, Vec<f32>);
type Scores = Vec<Option<(Scored, usize)>>;

impl Cuda {
    /// Run an expected-split E/M/C iteration with the selected score kernel.
    pub fn iterate(
        &self,
        model: &mut Model,
        store: &FrameStore,
        sampling: &Sampling,
        fits: &mut [FrameFit],
        searches: &[Option<Vec<u32>>],
        options: Options,
    ) -> Result<Diagnostics, String> {
        reference::run(
            model,
            store,
            sampling,
            fits,
            searches,
            options,
            Execution::new(Pass::Iterate, Some(StreamFrames::new(self))),
        )
    }
}

impl StreamFrames<'_> {
    pub(crate) fn run(
        &self,
        mut problem: Problem<'_>,
        sampling: &Sampling,
        fits: &[FrameFit],
        searches: &[Option<Vec<u32>>],
        needed: &[bool],
        execution: &crate::reference::Execution<'_>,
    ) -> Result<(Option<Volumes>, Scores), String> {
        if problem.options.update != Update::ExpectedSplit {
            return Err("EMC CUDA requires the expected-split update".into());
        }
        let pass = execution.pass;
        let weights = &sampling.weights;
        let cuda = self.cuda;
        let stream = &cuda.stream;
        let started = std::time::Instant::now();
        let mut clock = started;
        let mut lap = || {
            let now = std::time::Instant::now();
            let seconds = (now - clock).as_secs_f64();
            clock = now;
            seconds
        };
        let grid = Grid::upload(
            stream,
            problem.model,
            problem.store,
            &problem.rotations,
            problem.pixels,
        )?;
        let patches = patch::DevicePatches::for_model(
            stream,
            problem.model,
            &problem.store.table,
            problem.pixels,
        )?;
        tracing::debug!(seconds = lap(), "EMC CUDA grid and patch index");
        let global: Vec<u32> = (0..execution.global_len.unwrap_or(weights.len()) as u32).collect();
        let needed: Vec<_> = needed
            .iter()
            .enumerate()
            .filter_map(|(j, &used)| used.then_some(j as u32))
            .collect();
        let score = if pass == Pass::Compress {
            None
        } else {
            Some(DeviceScore::prepare(
                cuda,
                &grid,
                &needed,
                weights,
                cuda.mode,
                patches.as_ref(),
            )?)
        };
        if problem.options.fit_scale {
            problem.signal_sum = stream
                .clone_dtoh(&score.as_ref().unwrap().signal)
                .map_err(cuda_error)?;
        }
        tracing::debug!(seconds = lap(), "EMC CUDA score preparation");
        let mut volumes = (pass != Pass::Evaluate)
            .then(|| UpdateVolumes::new(cuda, problem.model.values.len(), weights.len()))
            .transpose()
            .map_err(cuda_error)?;
        let mut scored: Scores = (0..fits.len()).map(|_| None).collect();
        let mut active = searches
            .iter()
            .enumerate()
            .filter_map(|(k, search)| search.as_ref().map(|s| (k, s)))
            .peekable();
        let mut next_tile = || {
            let mut tile = Tile::default();
            // Unpack the frames the tile can take in parallel; the tile then takes them in
            // order under the entry limits, and drops any it has no room for.
            let mut built = active
                .clone()
                .take(TILE_FRAMES)
                .collect::<Vec<_>>()
                .into_par_iter()
                .map(|(k, _)| {
                    let frame = &problem.store.frames[k];
                    self.packed.map_or_else(
                        || problem.frame(frame),
                        |photons| photons[k].frame(&problem, frame),
                    )
                })
                .collect::<Vec<_>>()
                .into_iter();
            for _ in 0..TILE_FRAMES {
                let Some(&(k, search)) = active.peek() else {
                    break;
                };
                let search = if pass == Pass::Compress {
                    &[][..]
                } else if search.is_empty() {
                    global.as_slice()
                } else {
                    search
                };
                let frame = &problem.store.frames[k];
                let packed = self.packed.map(|photons| &photons[k]);
                let entries = packed.map_or_else(|| frame.entries(), |p| p.entries);
                if !tile.rows.is_empty()
                    && (tile.photons.len() + entries > TILE_ENTRIES
                        || tile.masks.len() + frame.masked.len() > TILE_ENTRIES
                        || tile.pairs.len() + search.len() > TILE_ENTRIES)
                {
                    break;
                }
                active.next();
                let data = built.next().unwrap();
                let begin = tile.pairs.len();
                // Rows score at the score scale; `splat` switches them to the map's.
                tile.push(k, data, search, fits[k].score_scale());
                if let Some(priors) = execution.priors.filter(|_| pass != Pass::Compress) {
                    let offsets = priors.offsets(
                        frame.image,
                        &problem.model.group,
                        &sampling.quats,
                        weights,
                        search,
                    );
                    for (pair, offset) in tile.pairs[begin..].iter_mut().zip(offsets) {
                        pair.prior_offset = offset;
                    }
                }
            }
            (!tile.rows.is_empty()).then_some(tile)
        };
        let transfer = &cuda.transfer;
        let mut current = DeviceTile::new(transfer).map_err(cuda_error)?;
        let mut spare = DeviceTile::new(transfer).map_err(cuda_error)?;
        let mut tile = next_tile().unwrap();
        current.upload(transfer, &tile).map_err(cuda_error)?;
        let mut times = [0f64; 4];
        let mut tiles = 0;
        loop {
            tiles += 1;
            let mut lap = {
                let mut clock = std::time::Instant::now();
                move || {
                    let now = std::time::Instant::now();
                    let seconds = (now - clock).as_secs_f64();
                    clock = now;
                    seconds
                }
            };
            let dense = patches
                .as_ref()
                .map(|_| patch::DenseTile::build(cuda, &current, tile.rows.len(), grid.pixels))
                .transpose()?;
            let pending = match (&score, &patches, &dense) {
                (None, ..) => None,
                (Some(score), Some(patches), Some(dense)) => {
                    let scores = cuda.patch_scores(
                        &grid,
                        patches,
                        &score.prior,
                        dense,
                        &current,
                        &tile.pairs,
                        problem.options.cap,
                    )?;
                    Some(
                        cuda.prune(&tile, &current, problem.options, &scores)
                            .map_err(cuda_error)?,
                    )
                }
                (Some(score), ..) => Some(
                    cuda.posteriors(&grid, score, &tile, &current, problem.options)
                        .map_err(cuda_error)?,
                ),
            };
            // Score runs on the compute stream while the next tile crosses C2C.
            // cudarc tracks the buffer dependencies between both streams.
            let next = next_tile();
            if let Some(next) = &next {
                spare.upload(transfer, next).map_err(cuda_error)?;
            }
            times[0] += lap();
            let (posterior, likelihood) = if let Some(pending) = pending {
                pending.download(stream).map_err(cuda_error)?
            } else {
                (
                    tile.frames
                        .iter()
                        .map(|(k, _)| fits[*k].posterior.clone())
                        .collect(),
                    vec![0.; tile.rows.len()],
                )
            };
            times[1] += lap();
            // The Poisson scale for the map, and the capped one to score at.
            let cap = problem.options.cap;
            let scales: Vec<(f32, Option<f32>)> = if let (true, Some(patches), Some(dense)) =
                (problem.options.fit_scale, &patches, &dense)
            {
                let map = cuda
                    .patch_scales(&grid, patches, dense, &posterior, f32::INFINITY)
                    .map_err(cuda_error)?;
                if cap < f32::INFINITY {
                    let score = cuda
                        .patch_scales(&grid, patches, dense, &posterior, cap)
                        .map_err(cuda_error)?;
                    map.into_iter().zip(score.into_iter().map(Some)).collect()
                } else {
                    map.into_iter().map(|m| (m, None)).collect()
                }
            } else if problem.options.fit_scale {
                tile.frames
                    .par_iter()
                    .zip(posterior.par_iter())
                    .map(|((_, data), p)| problem.scales(data, p))
                    .collect()
            } else {
                tile.frames
                    .iter()
                    .map(|(k, _)| (fits[*k].scale, fits[*k].score_scale))
                    .collect()
            };
            times[2] += lap();
            let mut updated = Vec::with_capacity(tile.rows.len());
            for (((p, likelihood), scale), ((k, data), row)) in posterior
                .into_iter()
                .zip(likelihood)
                .zip(scales)
                .zip(tile.frames.iter().zip(&tile.rows))
            {
                let fit = FrameFit {
                    scale: scale.0,
                    posterior: p,
                    score_scale: scale.1,
                };
                let mut entropy = 0.;
                let mut information = 0.;
                if pass != Pass::Compress {
                    let mut pairs =
                        tile.pairs[row.pair_begin as usize..row.pair_end as usize].iter();
                    for p in &fit.posterior {
                        let pair = pairs
                            .find(|pair| pair.orientation == p.orientation)
                            .unwrap();
                        let log_p = libm::logf(p.probability);
                        let log_prior =
                            libm::logf(weights[p.orientation as usize] as f32) + pair.prior_offset;
                        entropy -= p.probability * log_p;
                        information += f64::from(p.probability * (log_p - log_prior));
                    }
                }
                updated.push(fit.clone());
                scored[*k] = Some((
                    Scored {
                        fit,
                        likelihood,
                        information,
                        entropy,
                        pairs: u64::from(row.pair_end - row.pair_begin),
                    },
                    data.photons.len(),
                ));
            }
            if let Some(volumes) = &mut volumes {
                let patch = patches.as_ref().zip(dense.as_ref());
                volumes
                    .splat(cuda, &grid, patch, &mut tile, &mut current, &updated)
                    .map_err(cuda_error)?;
            }
            times[3] += lap();
            let Some(next) = next else { break };
            tile = next;
            std::mem::swap(&mut current, &mut spare);
        }
        let volumes = volumes
            .map(|v| v.finish(cuda, &grid, patches.as_ref()))
            .transpose()
            .map_err(cuda_error)?;
        // Launches are asynchronous: each phase's time includes the kernels the
        // following download waited for.
        tracing::debug!(
            tiles,
            queue_and_next_tile = times[0],
            score_download = times[1],
            scales = times[2],
            splat = times[3],
            finish = lap(),
            total = started.elapsed().as_secs_f64(),
            "EMC CUDA pass"
        );
        Ok((volumes, scored))
    }
}

impl Cuda {
    fn posteriors(
        &self,
        grid: &Grid,
        score: &DeviceScore,
        tile: &Tile,
        device: &DeviceTile,
        options: Options,
    ) -> Result<PendingPosterior, DriverError> {
        let scores = score.score(self, grid, device, tile.pairs.len(), options.cap)?;
        self.prune(tile, device, options, &scores)
    }

    fn prune(
        &self,
        tile: &Tile,
        device: &DeviceTile,
        options: Options,
        scores: &CudaSlice<f64>,
    ) -> Result<PendingPosterior, DriverError> {
        let stream = &self.stream;
        let mut result = unsafe { stream.alloc::<Probability>(tile.pairs.len()) }?;
        let mut packed = unsafe { stream.alloc::<Probability>(tile.pairs.len()) }?;
        let mut lengths = unsafe { stream.alloc::<u32>(tile.rows.len()) }?;
        let mut likelihood = unsafe { stream.alloc::<f64>(tile.rows.len()) }?;
        let cutoff = libm::logf(options.epsilon);
        let mut launch = stream.launch_builder(&self.posterior);
        launch
            .arg(&device.rows.device)
            .arg(&device.pairs.device)
            .arg(scores)
            .arg(&options.beta)
            .arg(&cutoff)
            .arg(&mut result)
            .arg(&mut lengths)
            .arg(&mut likelihood);
        // Rows own disjoint output slices and write both statistics in every block.
        unsafe { launch.launch(blocks(tile.rows.len() as u32, 1)) }?;
        let mut launch = stream.launch_builder(&self.compact);
        launch
            .arg(&device.rows.device)
            .arg(&lengths)
            .arg(&result)
            .arg(&mut packed);
        // Each block copies only the initialized prefix of its row.
        unsafe { launch.launch(blocks(tile.rows.len() as u32, 1)) }?;
        Ok(PendingPosterior {
            packed,
            lengths,
            likelihood,
        })
    }
}
