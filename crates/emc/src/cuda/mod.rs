//! CUDA kernels for the expected-split EMC iteration.

use std::sync::Arc;

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DeviceRepr, DriverError, LaunchConfig,
    PushKernelArg,
};

use crate::{model::Model, quaternion::M3, store::FrameStore};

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
