use super::*;
use crate::quaternion::matrix;

impl Cuda {
    /// Evaluate the maximum absolute score error across a full search. Use small
    /// reference fixtures: this deliberately evaluates every pair on the CPU.
    pub fn max_score_error(
        &self,
        model: &Model,
        store: &FrameStore,
        sampling: &Sampling,
        scales: &[f32],
        d_min: f64,
        mode: ScoreMode,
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
            },
        };
        let grid = Grid::upload(&self.stream, model, store, &problem.rotations, pixels)?;
        let orientations: Vec<_> = (0..sampling.len() as u32).collect();
        let score =
            DeviceScore::prepare(self, &grid, &orientations, &sampling.weights, mode, None)?;
        let mut device = DeviceTile::new(&self.transfer).map_err(cuda_error)?;
        let mut maximum = 0f64;
        for start in (0..scales.len()).step_by(TILE_FRAMES) {
            let end = (start + TILE_FRAMES).min(scales.len());
            let mut tile = Tile::default();
            for (k, &scale) in (start..end).zip(&scales[start..end]) {
                tile.push(k, problem.frame(&store.frames[k]), &orientations, scale);
            }
            device.upload(&self.transfer, &tile).map_err(cuda_error)?;
            let scores = score
                .score(self, &grid, &device, tile.pairs.len())
                .map_err(cuda_error)?;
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
