//! CUDA event timings on a reproducible flat detector with sparse frame counts.

use serde::Serialize;

use super::*;
use crate::{
    background::RadialBins,
    detector::DetectorTable,
    quaternion::{IDENTITY, matrix},
    rng::Rng,
    store::{SparseFrame, StoreInfo},
};

#[derive(Debug, Serialize)]
pub struct Rate {
    pub seconds: f64,
    pub entries: u64,
    pub entries_per_second: f64,
}

#[derive(Debug, Serialize)]
pub struct Benchmark {
    pub device: String,
    pub shape: [usize; 2],
    pub detector_pixels: usize,
    pub frames: usize,
    pub orientations: usize,
    pub score_on_the_fly: Rate,
    pub score_materialized: Option<Rate>,
    pub materialize_and_integrate: Option<Rate>,
    pub posterior: Rate,
    pub photon_numerator: Rate,
    pub detector_integral: Rate,
    pub detector_denominator: Rate,
}

fn fixture(shape: [usize; 2], frames: usize) -> Result<(Model, FrameStore), String> {
    fixture_with(shape, frames, crate::model::Storage::Dense)
}

/// [`fixture`] with the model in `storage`; patch storage needs a finer voxel than the
/// default one, 0.002 Å⁻¹.
pub(crate) fn fixture_with(
    shape: [usize; 2],
    frames: usize,
    storage: crate::model::Storage,
) -> Result<(Model, FrameStore), String> {
    fixture_shaped(shape, frames, storage, 0.)
}

/// [`fixture_with`] with the patch radius growing with |q| (patch storage only).
pub(crate) fn fixture_shaped(
    shape: [usize; 2],
    frames: usize,
    storage: crate::model::Storage,
    growth: f64,
) -> Result<(Model, FrameStore), String> {
    let [width, height] = shape;
    let len = width
        .checked_mul(height)
        .filter(|&n| n <= 20_000_000)
        .ok_or("EMC benchmark detector must have at most 20 million pixels")?;
    if !(1..=TILE_FRAMES).contains(&frames) || width == 0 || height == 0 {
        return Err(format!(
            "EMC benchmark requires 1 to {TILE_FRAMES} frames and a nonempty detector"
        ));
    }
    let model = match storage {
        crate::model::Storage::Dense => Model::gaussian(
            [51., 51., 51., 90., 90., 90.],
            4.,
            0.0045,
            0.0025,
            &[IDENTITY],
            7,
            &Default::default(),
        )?,
        crate::model::Storage::Patches => {
            let mut rng = crate::rng::Rng::new(7);
            Model::gaussian_with(
                [51., 51., 51., 90., 90., 90.],
                4.,
                crate::model::Radius {
                    base: 0.0045,
                    growth,
                },
                0.0025,
                0.002,
                storage,
                &[IDENTITY],
                |_| (0.1 + rng.uniform()) as f32,
            )?
        }
    };
    let mut entries = Vec::with_capacity(len);
    for y in 0..height {
        for x in 0..width {
            let u = (2. * (x as f64 + 0.5) / width as f64 - 1.) * 0.26;
            let v = (2. * (y as f64 + 0.5) / height as f64 - 1.) * 0.26;
            let r = (1. + u * u + v * v).sqrt();
            let q = [u / r, v / r, 1. / r - 1.];
            let norm = crate::model::norm(q);
            if (0.025..=0.25).contains(&norm) {
                entries.push((norm, (y * width + x) as u32, q, r.powi(-3)));
            }
        }
    }
    entries.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let table = DetectorTable::from_parts(
        [0., 0., 1.],
        shape,
        entries.iter().map(|e| e.1).collect(),
        entries.iter().map(|e| e.2).collect(),
        entries.iter().map(|e| e.3).collect(),
    )?;
    let bins = RadialBins::uniform(&table, 16);
    let mut rng = Rng::new(51);
    let frames = (0..frames)
        .map(|k| {
            let mut frame = SparseFrame {
                image: k as u32,
                background: vec![0.15; bins.len()],
                ..SparseFrame::default()
            };
            for i in 0..table.len() as u32 {
                if rng.uniform() < 0.12 {
                    if rng.uniform() < 0.075 {
                        frame.multi.push(i);
                        frame.multi_count.push(2);
                    } else {
                        frame.ones.push(i);
                    }
                }
            }
            frame
        })
        .collect();
    let store = FrameStore {
        shape: None,
        info: StoreInfo {
            source: "synthetic CUDA benchmark".into(),
            data: String::new(),
            d_min: Some(4.),
            d_max: None,
            epsilon: 1e-5,
            peak_min_pixels: 2,
            peak_max_pixels: 200,
        },
        table,
        bins,
        frames,
    };
    Ok((model, store))
}

impl Cuda {
    fn measure<T>(
        &self,
        entries: u64,
        mut run: impl FnMut() -> Result<T, String>,
    ) -> Result<(Rate, T), String> {
        let stream = &self.stream;
        run()?;
        stream.synchronize().map_err(cuda_error)?;
        let mut samples = Vec::new();
        let mut last = None;
        for _ in 0..5 {
            let start = stream
                .record_event(Some(
                    quicken_accel::cuda::driver::sys::CUevent_flags::CU_EVENT_DEFAULT,
                ))
                .map_err(cuda_error)?;
            last = Some(run()?);
            let end = stream
                .record_event(Some(
                    quicken_accel::cuda::driver::sys::CUevent_flags::CU_EVENT_DEFAULT,
                ))
                .map_err(cuda_error)?;
            samples.push(f64::from(start.elapsed_ms(&end).map_err(cuda_error)?) / 1000.);
        }
        samples.sort_by(f64::total_cmp);
        let seconds = samples[samples.len() / 2];
        Ok((
            Rate {
                seconds,
                entries,
                entries_per_second: entries as f64 / seconds,
            },
            last.unwrap(),
        ))
    }

    /// Measure score pairs and full-detector interpolation rates on synthetic data.
    pub fn benchmark(&self, shape: [usize; 2], frames: usize) -> Result<Benchmark, String> {
        let (model, store) = fixture(shape, frames)?;
        let sampling = Sampling::full(1);
        let orientations: Vec<_> = (0..sampling.len() as u32).collect();
        let problem = Problem {
            model: &model,
            store: &store,
            rotations: sampling.quats.iter().copied().map(matrix).collect(),
            pixels: store.table.len(),
            signal_sum: vec![],
            options: Options {
                d_min: 4.,
                beta: 1.,
                epsilon: 1e-6,
                fit_scale: false,
                update: Update::ExpectedSplit,
                cap: f32::INFINITY,
                screen_clip: f32::INFINITY,
            },
        };
        let grid = Grid::upload(
            &self.stream,
            &model,
            &store,
            &problem.rotations,
            problem.pixels,
        )?;
        let mut tile = Tile::default();
        for (k, frame) in store.frames.iter().enumerate() {
            tile.push(k, problem.frame(frame), &orientations, 1.);
        }
        let mut device = DeviceTile::new(&self.transfer).map_err(cuda_error)?;
        device.upload(&self.transfer, &tile).map_err(cuda_error)?;
        self.transfer.synchronize().map_err(cuda_error)?;
        let full_work = problem.pixels as u64 * orientations.len() as u64;
        let score_work = tile.photons.len() as u64 * orientations.len() as u64;
        let measure_integral = |mode| {
            self.measure(full_work, || {
                DeviceScore::prepare(self, &grid, &orientations, &sampling.weights, mode, None)
            })
        };
        let measure_score = |score: &DeviceScore| {
            self.measure(score_work, || {
                score
                    .score(self, &grid, &device, tile.pairs.len(), problem.options.cap)
                    .map_err(cuda_error)
            })
            .map(|(rate, _)| rate)
        };
        let (detector_integral, score) = measure_integral(ScoreMode::OnTheFly)?;
        let score_on_the_fly = measure_score(&score)?;
        let (materialize_and_integrate, score_materialized) = if full_work <= 128 * 1024 * 1024 {
            let (rate, score) = measure_integral(ScoreMode::Materialized)?;
            (Some(rate), Some(measure_score(&score)?))
        } else {
            (None, None)
        };
        let scores = score
            .score(self, &grid, &device, tile.pairs.len(), problem.options.cap)
            .map_err(cuda_error)?;
        let (posterior, _) = self.measure(tile.pairs.len() as u64, || {
            self.prune(&tile, &device, problem.options, &scores)
                .map_err(cuda_error)
        })?;
        let fits = (0..frames)
            .map(|k| FrameFit {
                scale: 1.,
                posterior: vec![Posterior {
                    orientation: k as u32,
                    probability: 1.,
                }],
                score_scale: None,
            })
            .collect::<Vec<_>>();
        let (photon_numerator, _) = self.measure(tile.photons.len() as u64, || {
            let mut update =
                UpdateVolumes::new(self, model.values.len(), sampling.len()).map_err(cuda_error)?;
            update
                .splat(self, &grid, None, &mut tile, &mut device, &fits)
                .map_err(cuda_error)?;
            Ok(update)
        })?;
        let (detector_denominator, _) = self.measure(full_work, || {
            let mut update =
                UpdateVolumes::new(self, model.values.len(), sampling.len()).map_err(cuda_error)?;
            update.exposure.fill(1.);
            update
                .splat_exposure(self, &grid, None)
                .map_err(cuda_error)?;
            Ok(update)
        })?;
        Ok(Benchmark {
            device: self.stream.context().name().map_err(cuda_error)?,
            shape,
            detector_pixels: problem.pixels,
            frames,
            orientations: orientations.len(),
            score_on_the_fly,
            score_materialized,
            materialize_and_integrate,
            posterior,
            photon_numerator,
            detector_integral,
            detector_denominator,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a CUDA device"]
    fn multi_block_splat_matches_scalar() {
        iteration_matches_scalar(crate::model::Storage::Dense, false);
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn scale_fit_matches_scalar() {
        iteration_matches_scalar(crate::model::Storage::Dense, true);
        iteration_matches_scalar(crate::model::Storage::Patches, true);
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn patch_storage_iteration_matches_scalar() {
        iteration_matches_scalar(crate::model::Storage::Patches, false);
        // A radius growing with |q|: per-reflection reaches and wider bricks.
        iteration_matches_scalar_shaped(crate::model::Storage::Patches, 0.005, true);
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn fixed_volumes_match_scalar() {
        let cuda = Cuda::new(0).unwrap();
        for storage in [crate::model::Storage::Dense, crate::model::Storage::Patches] {
            let (model, mut store) = fixture_with([160, 128], 3, storage).unwrap();
            store.frames[1].masked = (0..store.table.len() as u32).step_by(7).collect();
            let sampling = Sampling::full(1);
            let mut fits = vec![
                FrameFit {
                    scale: 1.,
                    posterior: vec![],
                    score_scale: None,
                };
                store.frames.len()
            ];
            let options = Options {
                d_min: 4.,
                beta: 0.1,
                epsilon: 1e-6,
                fit_scale: false,
                update: Update::ExpectedSplit,
                cap: f32::INFINITY,
                screen_clip: f32::INFINITY,
            };
            let searches = vec![Some((0..sampling.len() as u32).collect()); fits.len()];
            let mut fitted = model.clone();
            reference::iterate(
                &mut fitted,
                &store,
                &sampling,
                &mut fits,
                &searches,
                options,
            )
            .unwrap();
            let problem = reference::Problem::fixed(&model, &store, &sampling, 4.).unwrap();
            let halves: [&(dyn Fn(usize) -> bool + Sync); 2] = [&|_| true, &|i| i != 1];
            for include in halves {
                let expected = problem.fixed_volumes(&fits, include, None).unwrap();
                let actual = problem
                    .fixed_volumes(&fits, include, Some((&cuda, &sampling)))
                    .unwrap();
                for (expected, actual) in [(&expected.0, &actual.0), (&expected.1, &actual.1)] {
                    let peak = expected.iter().copied().fold(0., f32::max);
                    assert!(peak > 0.);
                    let error = expected
                        .iter()
                        .zip(actual)
                        .map(|(a, b)| (a - b).abs() / peak)
                        .fold(0., f32::max);
                    assert!(
                        error <= 1e-5,
                        "{storage:?}: max relative volume error {error}"
                    );
                }
            }
        }
    }

    /// With the per-pixel cap, the iteration fits a Poisson map scale and a capped
    /// score scale per frame, on the GPU as on the CPU.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn capped_iteration_matches_scalar() {
        for storage in [crate::model::Storage::Dense, crate::model::Storage::Patches] {
            iteration_matches_scalar_capped(storage, 0., true, 0.5);
        }
    }

    fn iteration_matches_scalar(storage: crate::model::Storage, fit_scale: bool) {
        iteration_matches_scalar_shaped(storage, 0., fit_scale);
    }

    fn iteration_matches_scalar_shaped(
        storage: crate::model::Storage,
        growth: f64,
        fit_scale: bool,
    ) {
        iteration_matches_scalar_capped(storage, growth, fit_scale, f32::INFINITY);
    }

    fn iteration_matches_scalar_capped(
        storage: crate::model::Storage,
        growth: f64,
        fit_scale: bool,
        cap: f32,
    ) {
        let (model, mut store) = fixture_shaped([160, 128], 3, storage, growth).unwrap();
        // Exercise the frame masks in the score, the scale fit and the denominator.
        store.frames[1].masked = (0..store.table.len() as u32).step_by(7).collect();
        assert!(
            store
                .frames
                .iter()
                .all(|f| f.entries() > PHOTONS_PER_BLOCK as usize)
        );
        let sampling = Sampling::full(1);
        if cap < f32::INFINITY {
            // Frames with signal at one searched orientation each, and bright outliers,
            // so both scale fits are positive and the cap moves the score scale.
            let pixels = store.table.prefix_for(4.);
            for (k, frame) in store.frames.iter_mut().enumerate() {
                let rotation = crate::quaternion::matrix(sampling.quats[[0, 15, 30][k % 3]]);
                frame.ones.clear();
                frame.multi.clear();
                frame.multi_count.clear();
                for (i, &q) in store.table.q[..pixels].iter().enumerate() {
                    let w = model.sample(crate::quaternion::mat_vec(&rotation, q));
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
        }
        let initial = vec![
            FrameFit {
                scale: 1.,
                posterior: vec![],
                score_scale: None,
            };
            store.frames.len()
        ];
        let searches = vec![Some(vec![0, 15, 30]); initial.len()];
        let options = Options {
            d_min: 4.,
            beta: 0.1,
            epsilon: 1e-6,
            fit_scale,
            update: Update::ExpectedSplit,
            cap,
            screen_clip: f32::INFINITY,
        };
        let mut expected = model.clone();
        let mut expected_fits = initial.clone();
        reference::iterate(
            &mut expected,
            &store,
            &sampling,
            &mut expected_fits,
            &searches,
            options,
        )
        .unwrap();
        let mut actual = model;
        let mut actual_fits = initial.clone();
        Cuda::new(0)
            .unwrap()
            .iterate(
                &mut actual,
                &store,
                &sampling,
                &mut actual_fits,
                &searches,
                options,
            )
            .unwrap();
        let peak = expected.values().iter().copied().fold(0., f32::max);
        let error = expected
            .values()
            .iter()
            .zip(actual.values())
            .map(|(a, b)| (a - b).abs() / peak)
            .fold(0., f32::max);
        assert!(error <= 1e-5, "max relative voxel error {error}");
        for (a, b) in expected_fits.iter().zip(&actual_fits) {
            assert!(
                (a.scale - b.scale).abs() <= 1e-5 * a.scale.abs().max(1.),
                "scale {} vs {}",
                a.scale,
                b.scale
            );
            if fit_scale {
                assert!(a.scale != 1., "the scale was not fitted");
            }
            assert_eq!(a.score_scale.is_some(), cap < f32::INFINITY && fit_scale);
            if let (Some(x), Some(y)) = (a.score_scale, b.score_scale) {
                assert!(
                    (x - y).abs() <= 1e-5 * x.abs().max(1.),
                    "score scale {x} vs {y}"
                );
                assert!(x > 0. && x != a.scale, "map {} score {x}", a.scale);
            }
        }
    }
}
