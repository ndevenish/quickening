//! CUDA kernels for the expected-split EMC iteration.

use std::{collections::BTreeMap, sync::Arc};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DeviceRepr, DriverError, LaunchConfig,
    PushKernelArg, ValidAsZeroBits,
};

use crate::{
    model::Model,
    quaternion::M3,
    reference::{
        self, Diagnostics, FrameData, FrameFit, Options, Pass, Posterior, Problem, Scored, Update,
    },
    sampling::Sampling,
    store::FrameStore,
};

const THREADS: u32 = 128;
const PIXELS_PER_BLOCK: u32 = THREADS * 8;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScoreMode {
    #[default]
    OnTheFly,
    Materialized,
}

#[derive(Debug)]
pub struct Cuda {
    stream: Arc<CudaStream>,
    integrate: CudaFunction,
    score: CudaFunction,
    posterior: CudaFunction,
    numerator: CudaFunction,
    denominator: CudaFunction,
}

impl Cuda {
    pub fn new(device: usize) -> Result<Self, String> {
        Self::load(device).map_err(cuda_error)
    }

    fn load(device: usize) -> Result<Self, DriverError> {
        let ctx = CudaContext::new(device)?;
        let module = ctx.load_module(include_str!(concat!(env!("OUT_DIR"), "/emc.ptx")).into())?;
        Ok(Self {
            stream: ctx.new_stream()?,
            integrate: module.load_function("integrate")?,
            score: module.load_function("score")?,
            posterior: module.load_function("posterior")?,
            numerator: module.load_function("numerator")?,
            denominator: module.load_function("denominator")?,
        })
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
}

// These records consist exclusively of 32-bit scalars, matching kernels.cu.
unsafe impl DeviceRepr for Photon {}
unsafe impl DeviceRepr for Row {}
unsafe impl DeviceRepr for Pair {}

struct Grid {
    values: CudaSlice<f32>,
    mask: CudaSlice<u8>,
    q: CudaSlice<f64>,
    rotations: CudaSlice<f64>,
    correction: CudaSlice<f32>,
    step: f64,
    side: u32,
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
            .arg(&$grid.step)
            .arg(&$grid.side)
            .arg(&$grid.pixels)
    };
}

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
            step: model.step,
            side: model.side as u32,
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
    ) -> Result<Self, String> {
        let stream = &cuda.stream;
        let mut signal = stream.alloc_zeros(weights.len()).map_err(cuda_error)?;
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
        let prior: Vec<_> = weights.iter().map(|&w| libm::logf(w as f32)).collect();
        Ok(Self {
            signal,
            tomograms,
            prior: stream.clone_htod(&prior).map_err(cuda_error)?,
        })
    }

    fn score(
        &self,
        cuda: &Cuda,
        grid: &Grid,
        photons: &CudaSlice<Photon>,
        masks: &CudaSlice<u32>,
        rows: &CudaSlice<Row>,
        pairs: &CudaSlice<Pair>,
    ) -> Result<CudaSlice<f64>, DriverError> {
        let stream = &cuda.stream;
        let mut scores = unsafe { stream.alloc(pairs.len()) }?;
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
            .arg(photons)
            .arg(masks)
            .arg(rows)
            .arg(pairs)
            .arg(&mut scores);
        // Each block writes exactly one score for its pair.
        unsafe { launch.launch(blocks(pairs.len() as u32, 1)) }?;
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
        let photons = stream
            .clone_htod(&[Photon {
                pixel: 0,
                count: 100.,
                background: 1.,
            }])
            .unwrap();
        let masks = stream.clone_htod(&[1u32]).unwrap();
        let rows = stream
            .clone_htod(&[Row {
                photon_begin: 0,
                photon_end: 1,
                mask_begin: 0,
                mask_end: 1,
                pair_begin: 0,
                pair_end: 1,
                scale: 20.,
            }])
            .unwrap();
        let pairs = stream
            .clone_htod(&[Pair {
                row: 0,
                orientation: 0,
            }])
            .unwrap();
        let w = model.sample(store.table.q[0]);
        let expected_signal = f64::from(w * 0.8) + f64::from(model.sample(store.table.q[1]) * 0.6);
        let expected_score = f64::from(100. * libm::log1pf(20. * w) - 20. * (0.8 * w));
        for mode in [ScoreMode::OnTheFly, ScoreMode::Materialized] {
            let device = DeviceScore::prepare(&cuda, &grid, &[0], &[1.], mode).unwrap();
            let signal = stream.clone_dtoh(&device.signal).unwrap()[0];
            let scores = device
                .score(&cuda, &grid, &photons, &masks, &rows, &pairs)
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

struct DeviceTile {
    photons: CudaSlice<Photon>,
    masks: CudaSlice<u32>,
    rows: CudaSlice<Row>,
    pairs: CudaSlice<Pair>,
}

impl DeviceTile {
    fn upload(stream: &Arc<CudaStream>, tile: &Tile) -> Result<Self, DriverError> {
        Ok(Self {
            photons: stream.clone_htod(&tile.photons)?,
            masks: stream.clone_htod(&tile.masks)?,
            rows: stream.clone_htod(&tile.rows)?,
            pairs: stream.clone_htod(&tile.pairs)?,
        })
    }
}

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
        tile: &mut Tile,
        device: &mut DeviceTile,
        fits: &[FrameFit],
    ) -> Result<(), DriverError> {
        let mut assigned = Vec::new();
        for (r, (fit, row)) in fits.iter().zip(&mut tile.rows).enumerate() {
            row.scale = fit.scale;
            if fit.scale == 0. {
                continue;
            }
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
        stream.memcpy_htod(&tile.rows, &mut device.rows)?;
        let count = assigned.len() as u32;
        let assigned = stream.clone_htod(&assigned)?;
        let mut launch = stream.launch_builder(&cuda.numerator);
        grid_args!(launch, grid)
            .arg(&device.photons)
            .arg(&device.rows)
            .arg(&assigned)
            .arg(&mut self.numerator);
        // Concurrent writes to the volume use atomicAdd.
        unsafe { launch.launch(blocks(count, 1)) }?;
        Ok(())
    }

    fn finish(mut self, cuda: &Cuda, grid: &Grid) -> Result<Volumes, DriverError> {
        let stream = &cuda.stream;
        let mut exposed = Vec::new();
        let mut pixels = Vec::new();
        let mut values = Vec::new();
        let mut masks = self.masked.into_iter().peekable();
        for (j, total) in self
            .exposure
            .into_iter()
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
        Ok((
            stream.clone_dtoh(&self.numerator)?,
            stream.clone_dtoh(&self.denominator)?,
        ))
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
        mode: ScoreMode,
    ) -> Result<Diagnostics, String> {
        reference::run(
            model,
            store,
            sampling,
            fits,
            searches,
            options,
            Pass::Iterate,
            Some((self, mode)),
        )
    }

    pub(crate) fn run(
        &self,
        mut problem: Problem<'_>,
        sampling: &Sampling,
        fits: &[FrameFit],
        searches: &[Option<Vec<u32>>],
        global: &[u32],
        needed: &[bool],
        pass: Pass,
        mode: ScoreMode,
    ) -> Result<(Option<Volumes>, Scores), String> {
        if problem.options.update != Update::ExpectedSplit {
            return Err("EMC CUDA requires the expected-split update".into());
        }
        let stream = &self.stream;
        let grid = Grid::upload(
            stream,
            problem.model,
            problem.store,
            &problem.rotations,
            problem.pixels,
        )?;
        let needed: Vec<_> = global
            .iter()
            .zip(needed)
            .filter_map(|(&j, &used)| used.then_some(j))
            .collect();
        let score = if pass == Pass::Compress {
            None
        } else {
            Some(DeviceScore::prepare(
                self,
                &grid,
                &needed,
                &sampling.weights,
                mode,
            )?)
        };
        if problem.options.fit_scale {
            problem.signal_sum = stream
                .clone_dtoh(&score.as_ref().unwrap().signal)
                .map_err(cuda_error)?;
        }
        let mut volumes = (pass != Pass::Evaluate)
            .then(|| UpdateVolumes::new(self, problem.model.values.len(), sampling.len()))
            .transpose()
            .map_err(cuda_error)?;
        let mut scored: Scores = (0..fits.len()).map(|_| None).collect();
        let mut active = searches
            .iter()
            .enumerate()
            .filter_map(|(k, search)| search.as_ref().map(|s| (k, s)))
            .peekable();
        while active.peek().is_some() {
            let mut tile = Tile::default();
            for _ in 0..16 {
                let Some((k, search)) = active.next() else {
                    break;
                };
                let search = if pass == Pass::Compress {
                    &[][..]
                } else if search.is_empty() {
                    global
                } else {
                    search
                };
                tile.push(
                    k,
                    problem.frame(&problem.store.frames[k]),
                    search,
                    fits[k].scale,
                );
            }
            let mut device = DeviceTile::upload(stream, &tile).map_err(cuda_error)?;
            let (posterior, likelihood) = if let Some(score) = &score {
                self.posteriors(&grid, score, &tile, &device, problem.options)
                    .map_err(cuda_error)?
            } else {
                (
                    tile.frames
                        .iter()
                        .map(|(k, _)| fits[*k].posterior.clone())
                        .collect(),
                    vec![0.; tile.rows.len()],
                )
            };
            let mut updated = Vec::with_capacity(tile.rows.len());
            for ((p, likelihood), ((k, data), row)) in posterior
                .into_iter()
                .zip(likelihood)
                .zip(tile.frames.iter().zip(&tile.rows))
            {
                let fit = FrameFit {
                    scale: if problem.options.fit_scale {
                        problem.scale(data, &p)
                    } else {
                        row.scale
                    },
                    posterior: p,
                };
                let mut entropy = 0.;
                let mut information = 0.;
                if pass != Pass::Compress {
                    for p in &fit.posterior {
                        let log_p = libm::logf(p.probability);
                        let log_prior = libm::logf(sampling.weights[p.orientation as usize] as f32);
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
                volumes
                    .splat(self, &grid, &mut tile, &mut device, &updated)
                    .map_err(cuda_error)?;
            }
        }
        let volumes = volumes
            .map(|v| v.finish(self, &grid))
            .transpose()
            .map_err(cuda_error)?;
        Ok((volumes, scored))
    }

    fn posteriors(
        &self,
        grid: &Grid,
        score: &DeviceScore,
        tile: &Tile,
        device: &DeviceTile,
        options: Options,
    ) -> Result<(Vec<Vec<Posterior>>, Vec<f64>), DriverError> {
        let stream = &self.stream;
        let scores = score.score(
            self,
            grid,
            &device.photons,
            &device.masks,
            &device.rows,
            &device.pairs,
        )?;
        let mut result = stream.alloc_zeros::<Probability>(tile.pairs.len())?;
        let mut lengths = unsafe { stream.alloc::<u32>(tile.rows.len()) }?;
        let mut likelihood = unsafe { stream.alloc::<f64>(tile.rows.len()) }?;
        let cutoff = libm::logf(options.epsilon);
        let mut launch = stream.launch_builder(&self.posterior);
        launch
            .arg(&device.rows)
            .arg(&device.pairs)
            .arg(&scores)
            .arg(&options.beta)
            .arg(&cutoff)
            .arg(&mut result)
            .arg(&mut lengths)
            .arg(&mut likelihood);
        // Rows own disjoint output slices and write both statistics in every block.
        unsafe { launch.launch(blocks(tile.rows.len() as u32, 1)) }?;
        let lengths = stream.clone_dtoh(&lengths)?;
        let likelihood = stream.clone_dtoh(&likelihood)?;
        let result = stream.clone_dtoh(&result)?;
        let posterior = tile
            .rows
            .iter()
            .zip(lengths)
            .map(|(row, len)| {
                result[row.pair_begin as usize..(row.pair_begin + len) as usize]
                    .iter()
                    .map(|p| Posterior {
                        orientation: p.orientation,
                        probability: p.probability,
                    })
                    .collect()
            })
            .collect();
        Ok((posterior, likelihood))
    }
}
