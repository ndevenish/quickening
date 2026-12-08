//! The matrix screen on the GPU (docs/quicken-emc-plan.md, packet 13; the scalar
//! reference is [`crate::screen`]).
//!
//! For a tile of frames, D = K/b − c and Y = K/b² are dense bf16 rows over the
//! detector table. For each tile of orientations, W and W² are dense bf16 rows. Then
//! A − S = W·Dᵀ and B = W²·Yᵀ come from cuBLAS with f32 accumulation (tensor cores), and
//! `screen_select` keeps each frame's best `top`.

use super::*;
use quicken_accel::cuda::cublas::{CudaBlas, result as blas, sys as blas_sys};
use quicken_accel::cuda::driver::{DevicePtr, DevicePtrMut};

/// Entries in each frame's candidate buffer (`screen_capacity` in kernels.cu).
const CAPACITY: usize = 4096;
/// Frames whose photon lists cross to the device at once.
const BATCH: usize = 64;
/// Device bytes for the D and Y tiles, and for the W and W² tiles.
const FRAME_BYTES: usize = 12 << 30;
const ORIENTATION_BYTES: usize = 12 << 30;

impl StreamFrames<'_> {
    /// The screen's `top` best of the first `weights.len()` samples of
    /// `problem.rotations` for each store frame in `frames`, ascending.
    pub(crate) fn screen(
        &self,
        problem: &Problem<'_>,
        weights: &[f64],
        frames: &[usize],
        top: usize,
    ) -> Result<Vec<Vec<u32>>, String> {
        let len = weights.len();
        if top == 0 || top > CAPACITY / 2 {
            return Err(format!(
                "the CUDA screen keeps 1 to {} orientations per frame",
                CAPACITY / 2
            ));
        }
        let cuda = self.cuda;
        let stream = &cuda.stream;
        let pixels = problem.pixels;
        let grid = Grid::upload(
            stream,
            problem.model,
            problem.store,
            &problem.rotations[..len],
            pixels,
        )?;
        let log_weight: Vec<f64> = weights.iter().map(|w| w.ln()).collect();
        let log_weight = stream.clone_htod(&log_weight).map_err(cuda_error)?;
        let per_row = 4 * pixels;
        let orientations = (CAPACITY - top)
            .min(ORIENTATION_BYTES / per_row)
            .min(len)
            .max(1);
        let tile_frames = (FRAME_BYTES / per_row).min(frames.len()).max(1);
        let alloc = |n: usize| unsafe { stream.alloc::<u16>(n) }.map_err(cuda_error);
        let (mut w, mut w2) = (alloc(orientations * pixels)?, alloc(orientations * pixels)?);
        let (mut d, mut y) = (alloc(tile_frames * pixels)?, alloc(tile_frames * pixels)?);
        let products = orientations * tile_frames;
        let mut difference = unsafe { stream.alloc::<f32>(products) }.map_err(cuda_error)?;
        let mut quadratic = unsafe { stream.alloc::<f32>(products) }.map_err(cuda_error)?;
        let mut best_score =
            unsafe { stream.alloc::<f32>(tile_frames * CAPACITY) }.map_err(cuda_error)?;
        let mut best_index =
            unsafe { stream.alloc::<u32>(tile_frames * CAPACITY) }.map_err(cuda_error)?;
        let blas = CudaBlas::new(stream.clone()).map_err(|e| format!("cuBLAS: {e}"))?;
        let mut device = DeviceTile::new(&cuda.transfer).map_err(cuda_error)?;
        let spread = (pixels as u32).div_ceil(THREADS * 16).max(1);
        let top_u32 = top as u32;
        let mut out = Vec::with_capacity(frames.len());
        for chunk in frames.chunks(tile_frames) {
            let rows = chunk.len();
            let mut launch = stream.launch_builder(&cuda.screen_init);
            launch
                .arg(&grid.correction)
                .arg(&grid.pixels)
                .arg(&mut d)
                .arg(&mut y);
            // Each block row writes its own frame row.
            unsafe { launch.launch(blocks(spread, rows as u32)) }.map_err(cuda_error)?;
            for (batch, offset) in chunk.chunks(BATCH).zip((0..).step_by(BATCH)) {
                let data: Vec<FrameData> = batch
                    .par_iter()
                    .map(|&k| {
                        let frame = &problem.store.frames[k];
                        self.packed.map_or_else(
                            || problem.frame(frame),
                            |photons| photons[k].frame(problem, frame),
                        )
                    })
                    .collect();
                let mut tile = Tile::default();
                for (&k, data) in batch.iter().zip(data) {
                    tile.push(k, data, &[], 1.);
                }
                device.upload(&cuda.transfer, &tile).map_err(cuda_error)?;
                let first = offset as u32;
                let mut launch = stream.launch_builder(&cuda.screen_scatter);
                launch
                    .arg(&device.photons.device)
                    .arg(&device.masks.device)
                    .arg(&device.rows.device)
                    .arg(&grid.correction)
                    .arg(&grid.pixels)
                    .arg(&first)
                    .arg(&problem.options.screen_clip)
                    .arg(&mut d)
                    .arg(&mut y);
                // Each block writes its own frame row.
                unsafe { launch.launch(blocks(batch.len() as u32, 1)) }.map_err(cuda_error)?;
            }
            let mut best_count = stream.alloc_zeros::<u32>(rows).map_err(cuda_error)?;
            let mut threshold = stream
                .clone_htod(&vec![f32::NEG_INFINITY; rows])
                .map_err(cuda_error)?;
            for first in (0..len).step_by(orientations) {
                let count = orientations.min(len - first);
                let first = first as u32;
                let mut launch = stream.launch_builder(&cuda.screen_w);
                grid_args!(launch, grid)
                    .arg(&first)
                    .arg(&mut w)
                    .arg(&mut w2);
                // Each block row writes its own orientation row.
                unsafe { launch.launch(blocks(spread, count as u32)) }.map_err(cuda_error)?;
                gemm(&blas, stream, count, rows, pixels, &w, &d, &mut difference)?;
                gemm(&blas, stream, count, rows, pixels, &w2, &y, &mut quadratic)?;
                select(
                    cuda,
                    &difference,
                    &quadratic,
                    &log_weight,
                    (first, count as u32, top_u32),
                    rows,
                    (&mut best_score, &mut best_index),
                    (&mut best_count, &mut threshold),
                )?;
            }
            // A last compaction with no new scores.
            select(
                cuda,
                &difference,
                &quadratic,
                &log_weight,
                (0, 0, top_u32),
                rows,
                (&mut best_score, &mut best_index),
                (&mut best_count, &mut threshold),
            )?;
            let counts = stream.clone_dtoh(&best_count).map_err(cuda_error)?;
            let indices = stream
                .clone_dtoh(&best_index.slice(..rows * CAPACITY))
                .map_err(cuda_error)?;
            for (r, &n) in counts.iter().enumerate() {
                let n = (n as usize).min(top);
                let mut row = indices[r * CAPACITY..r * CAPACITY + n].to_vec();
                row.sort_unstable();
                out.push(row);
            }
        }
        Ok(out)
    }
}

/// C (`rows` × `count`, row-major, ldc = count) = Bᵀ·A in cuBLAS's column-major terms:
/// A holds `count` rows of `pixels`, B holds `rows` rows of `pixels`, so
/// C[r][j] = Σ_i A[j][i]·B[r][i]. bf16 inputs, f32 accumulation and output.
#[allow(clippy::too_many_arguments)]
fn gemm(
    blas: &CudaBlas,
    stream: &Arc<CudaStream>,
    count: usize,
    rows: usize,
    pixels: usize,
    a: &CudaSlice<u16>,
    b: &CudaSlice<u16>,
    c: &mut CudaSlice<f32>,
) -> Result<(), String> {
    let int = |n: usize| i32::try_from(n).map_err(|_| "screen tile exceeds cuBLAS's range");
    let (m, n, k) = (int(count)?, int(rows)?, int(pixels)?);
    let (alpha, beta) = (1f32, 0f32);
    let (a, _a) = a.device_ptr(stream);
    let (b, _b) = b.device_ptr(stream);
    let (c, _c) = c.device_ptr_mut(stream);
    unsafe {
        blas::gemm_ex(
            *blas.handle(),
            blas_sys::cublasOperation_t::CUBLAS_OP_T,
            blas_sys::cublasOperation_t::CUBLAS_OP_N,
            m,
            n,
            k,
            (&alpha) as *const f32 as *const _,
            a as *const _,
            blas_sys::cudaDataType_t::CUDA_R_16BF,
            k,
            b as *const _,
            blas_sys::cudaDataType_t::CUDA_R_16BF,
            k,
            (&beta) as *const f32 as *const _,
            c as *mut _,
            blas_sys::cudaDataType_t::CUDA_R_32F,
            m,
            blas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            blas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
        )
    }
    .map_err(|e| format!("cuBLAS GEMM: {e}"))
}

#[allow(clippy::too_many_arguments)]
fn select(
    cuda: &Cuda,
    difference: &CudaSlice<f32>,
    quadratic: &CudaSlice<f32>,
    log_weight: &CudaSlice<f64>,
    (first, count, top): (u32, u32, u32),
    rows: usize,
    (best_score, best_index): (&mut CudaSlice<f32>, &mut CudaSlice<u32>),
    (best_count, threshold): (&mut CudaSlice<u32>, &mut CudaSlice<f32>),
) -> Result<(), String> {
    let ld = count.max(1);
    let mut launch = cuda.stream.launch_builder(&cuda.screen_select);
    launch
        .arg(difference)
        .arg(quadratic)
        .arg(&ld)
        .arg(log_weight)
        .arg(&first)
        .arg(&count)
        .arg(&top)
        .arg(best_score)
        .arg(best_index)
        .arg(best_count)
        .arg(threshold);
    // Each block owns one frame's buffer, count and threshold.
    unsafe { launch.launch(blocks(rows as u32, 1)) }.map_err(cuda_error)?;
    Ok(())
}

impl Cuda {
    /// Each frame's `top` best orientations of `sampling` by the GPU screen, ascending:
    /// [`crate::screen::top_orientations`] on the device.
    pub fn top_orientations(
        &self,
        model: &crate::model::Model,
        store: &crate::store::FrameStore,
        sampling: &crate::sampling::Sampling,
        d_min: f64,
        top: usize,
        screen_clip: f32,
    ) -> Result<Vec<Vec<u32>>, String> {
        let mut searches = vec![Some(Vec::new()); store.frames.len()];
        crate::reference::screen_searches(
            model,
            store,
            sampling,
            sampling.len(),
            &mut searches,
            d_min,
            top,
            screen_clip,
            Some(StreamFrames::new(self)),
        )?;
        Ok(searches
            .into_iter()
            .map(Option::unwrap_or_default)
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::{Options, Update};
    use crate::sampling::Sampling;

    /// The GPU screen's picks against the scalar screen's scores: bf16 inputs move each
    /// score by well under 1 % here. So every pick must score within 1 % of the spread
    /// above the CPU's `top`-th best, and a frame's best must always be picked.
    #[test]
    fn screen_matches_scalar() {
        let Ok(cuda) = Cuda::new(0) else {
            eprintln!("no CUDA device");
            return;
        };
        let (model, mut store) =
            super::super::bench::fixture_shaped([160, 128], 6, crate::model::Storage::Dense, 0.)
                .unwrap();
        store.frames[1].masked = (0..store.table.len() as u32).step_by(7).collect();
        // Order 5 has 6,300 samples: more than one orientation tile.
        let sampling = Sampling::full(5);
        let len = sampling.len();
        let problem = Problem {
            model: &model,
            store: &store,
            rotations: sampling
                .quats
                .iter()
                .copied()
                .map(crate::quaternion::matrix)
                .collect(),
            pixels: store.table.prefix_for(4.),
            signal_sum: Vec::new(),
            options: Options {
                d_min: 4.,
                beta: 1.,
                epsilon: 1.,
                fit_scale: false,
                update: Update::ExpectedSplit,
                cap: f32::INFINITY,
                screen_clip: f32::INFINITY,
            },
        };
        let frames: Vec<usize> = (0..store.frames.len()).collect();
        let data: Vec<_> = frames
            .iter()
            .map(|&k| problem.frame(&store.frames[k]))
            .collect();
        let refs: Vec<_> = data.iter().collect();
        let scores: Vec<Vec<f64>> = (0..len)
            .map(|j| {
                let log_weight = sampling.weights[j].ln();
                crate::screen::screen_sums(&problem, &problem.rotations[j], &refs)
                    .into_iter()
                    .map(|[a, b, s]| crate::screen::screen_score(a, b, s, log_weight))
                    .collect()
            })
            .collect();
        for top in [1, 5, 40] {
            let gpu = StreamFrames::new(&cuda)
                .screen(&problem, &sampling.weights, &frames, top)
                .unwrap();
            for (k, picks) in gpu.iter().enumerate() {
                assert_eq!(picks.len(), top);
                let mut column: Vec<f64> = (0..len).map(|j| scores[j][k]).collect();
                let best = (0..len)
                    .max_by(|&a, &b| column[a].total_cmp(&column[b]))
                    .unwrap();
                column.sort_by(|a, b| b.total_cmp(a));
                let (high, cut) = (column[0], column[top - 1]);
                let slack = 0.01 * (high - column[len - 1]).max(1e-9);
                for &j in picks {
                    assert!(
                        scores[j as usize][k] >= cut - slack,
                        "frame {k} top {top}: pick {j} scores {} below {cut}",
                        scores[j as usize][k]
                    );
                }
                assert!(
                    picks.contains(&(best as u32)),
                    "frame {k} top {top} misses {best}"
                );
            }
        }
    }
}
