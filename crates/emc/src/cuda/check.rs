use super::*;
use crate::quaternion::matrix;

impl Cuda {
    /// Evaluate the maximum absolute score error across a full search, each pixel's
    /// net term capped at `cap` ([`Options::cap`]). Use small
    /// reference fixtures: this deliberately evaluates every pair on the CPU. A
    /// patch-stored model is scored over its patch pixels (`mode` is then unused).
    #[allow(clippy::too_many_arguments)]
    pub fn max_score_error(
        &self,
        model: &Model,
        store: &FrameStore,
        sampling: &Sampling,
        scales: &[f32],
        d_min: f64,
        mode: ScoreMode,
        cap: f32,
    ) -> Result<f64, String> {
        if scales.len() != store.frames.len() || sampling.is_empty() {
            return Err("score check requires one scale per frame and nonempty sampling".into());
        }
        let pixels = store.table.prefix_for(d_min);
        if pixels == 0 {
            return Err("score check has no detector pixels".into());
        }
        let rotations: Vec<_> = sampling.quats.iter().copied().map(matrix).collect();
        let integral = |rotation: &M3| {
            store.table.q[..pixels]
                .iter()
                .zip(&store.table.correction)
                .map(|(&q, &c)| {
                    f64::from(model.sample(crate::quaternion::mat_vec(rotation, q)) * c as f32)
                })
                .sum()
        };
        let problem = Problem {
            model,
            store,
            signal_sum: rotations.iter().map(integral).collect(),
            rotations,
            pixels,
            options: Options {
                d_min,
                beta: 1.,
                epsilon: 1e-6,
                fit_scale: false,
                update: Update::ExpectedSplit,
                cap,
                screen_clip: f32::INFINITY,
            },
        };
        let grid = Grid::upload(&self.stream, model, store, &problem.rotations, pixels)?;
        let orientations: Vec<_> = (0..sampling.len() as u32).collect();
        let patches =
            super::patch::DevicePatches::for_model(&self.stream, model, &store.table, pixels)?;
        let score = DeviceScore::prepare(
            self,
            &grid,
            &orientations,
            &sampling.weights,
            mode,
            patches.as_ref(),
        )?;
        let mut device = DeviceTile::new(&self.transfer).map_err(cuda_error)?;
        let mut maximum = 0f64;
        for start in (0..scales.len()).step_by(TILE_FRAMES) {
            let end = (start + TILE_FRAMES).min(scales.len());
            let mut tile = Tile::default();
            for (k, &scale) in (start..end).zip(&scales[start..end]) {
                tile.push(k, problem.frame(&store.frames[k]), &orientations, scale);
            }
            device.upload(&self.transfer, &tile).map_err(cuda_error)?;
            let scores = if let Some(patches) = &patches {
                let dense =
                    super::patch::DenseTile::build(self, &device, tile.rows.len(), grid.pixels)?;
                self.patch_scores(
                    &grid,
                    patches,
                    &score.prior,
                    &dense,
                    &device,
                    &tile.pairs,
                    cap,
                )?
            } else {
                score
                    .score(self, &grid, &device, tile.pairs.len(), cap)
                    .map_err(cuda_error)?
            };
            let values = self.stream.clone_dtoh(&scores).map_err(cuda_error)?;
            use rayon::prelude::*;
            let error = values
                .par_iter()
                .zip(&tile.pairs)
                .map(|(&value, pair)| {
                    let row = pair.row as usize;
                    let j = pair.orientation as usize;
                    let expected = problem.log_score(
                        &tile.frames[row].1,
                        tile.rows[row].scale,
                        j,
                        libm::logf(sampling.weights[j] as f32),
                    );
                    (value - expected).abs()
                })
                .reduce(|| 0., f64::max);
            maximum = maximum.max(error);
        }
        Ok(maximum)
    }
}
