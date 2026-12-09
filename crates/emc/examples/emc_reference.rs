//! Reproduce EMC measurements on the small synthetic fixture.

use std::{collections::BTreeMap, path::Path, time::Instant};

use quicken_emc::{
    detector::DetectorTable,
    model::Model,
    output::{self, MapOptions, Window},
    quaternion::{Quat, angle, mul},
    reference::{self, FrameFit, Options, Update},
    rng::Rng,
    sampling::{Sampling, delta_theta},
    schedule::{Reconstruction, Schedule, Stage},
    symmetry::{b_matrix, laue_rotations},
    synthetic::{self, Settings},
};
use quicken_index::symmetry::SpaceGroup;

fn check_outputs(
    run: &Reconstruction,
    truth: &Model,
    data: &synthetic::Synthetic,
    group: &SpaceGroup,
    path: &Path,
) -> Result<(), String> {
    let sampling = run.posterior_sampling().ok_or("no final sampling")?;
    let d_min = run.posterior_resolution().ok_or("no final resolution")?;
    let window = Window::for_model(&run.model);
    let map = output::integrate_fixed(
        &run.model,
        &data.store,
        &sampling,
        run.fits(),
        group,
        MapOptions {
            d_min,
            window,
            shells: 5,
        },
    )?;
    let expected: BTreeMap<_, _> = output::integrate_model(truth, group, d_min, window)?
        .into_iter()
        .map(|r| (r.hkl, r.intensity))
        .collect();
    let pairs: Vec<_> = map
        .reflections
        .iter()
        .map(|row| [row.intensity, expected[&row.hkl]])
        .collect();
    let scale = pairs.iter().map(|[x, y]| x * y).sum::<f64>()
        / pairs.iter().map(|[x, _]| x * x).sum::<f64>();
    let r = pairs
        .iter()
        .map(|[x, y]| (scale * x - y).abs())
        .sum::<f64>()
        / pairs.iter().map(|[_, y]| y.abs()).sum::<f64>();
    let cc = output::correlation(&pairs).ok_or("insufficient integrated reflections")?;
    let positive_sigmas = map
        .reflections
        .iter()
        .filter(|r| r.sigma.is_some_and(|s| s > 0. && s.is_finite()))
        .count();
    println!(
        "Synthetic output: {} / {} reflections, R {:.5}, CC {:.5}, {} positive sigmas",
        pairs.len(),
        expected.len(),
        r,
        cc,
        positive_sigmas
    );
    for shell in map.half_shells {
        println!(
            "half-map shell {:?}, {} pairs, CC {:?}",
            shell.d_star_sq, shell.pairs, shell.cc_half
        );
    }
    output::write_mtz(path, &run.model, group, 1., &map.reflections)
}

fn detector() -> Result<DetectorTable, String> {
    let width = 28;
    let s0 = [0., 0., 1.];
    let mut entries = Vec::new();
    for y in 0..width {
        for x in 0..width {
            let u = (x as f64 + 0.5 - width as f64 / 2.) * 0.018;
            let v = (y as f64 + 0.5 - width as f64 / 2.) * 0.018;
            let r = (1. + u * u + v * v).sqrt();
            let q = [u / r, v / r, 1. / r - 1.];
            let length = q.iter().map(|x| x * x).sum::<f64>().sqrt();
            if (0.05..=0.25).contains(&length) {
                entries.push((length, y * width + x, q, r.powi(-3)));
            }
        }
    }
    entries.sort_by(|a, b| a.0.total_cmp(&b.0));
    DetectorTable::from_parts(
        s0,
        [width as usize; 2],
        entries.iter().map(|e| e.1).collect(),
        entries.iter().map(|e| e.2).collect(),
        entries.iter().map(|e| e.3).collect(),
    )
}

fn cc(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len() as f64;
    let ma = a.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
    let mb = b.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
    let (mut cross, mut va, mut vb) = (0., 0., 0.);
    for (&x, &y) in a.iter().zip(b) {
        let x = f64::from(x) - ma;
        let y = f64::from(y) - mb;
        cross += x * y;
        va += x * x;
        vb += y * y;
    }
    cross / (va * vb).sqrt()
}

fn map_cc(model: &Model, truth: &Model) -> f64 {
    let (a, b): (Vec<_>, Vec<_>) = truth
        .values()
        .iter()
        .enumerate()
        .filter_map(|(i, &w)| {
            let q = truth.coordinate(i);
            (w > 0. && q.iter().map(|x| x * x).sum::<f64>() <= 0.25_f64.powi(2))
                .then(|| (model.sample(q), w))
        })
        .unzip();
    cc(&a, &b)
}

fn truth_heights(
    group: &SpaceGroup,
    cell: [f64; 6],
    observed: Option<&BTreeMap<[i32; 3], f32>>,
) -> BTreeMap<[i32; 3], f32> {
    let mut rng = Rng::new(7);
    let mut heights = BTreeMap::new();
    let limits = cell[..3]
        .iter()
        .map(|&a| ((0.29 * a).ceil() as i32).max(8))
        .collect::<Vec<_>>();
    for h in -limits[0]..=limits[0] {
        for k in -limits[1]..=limits[1] {
            for l in -limits[2]..=limits[2] {
                let hkl = [h, k, l];
                let mates: Vec<_> = group
                    .ops
                    .iter()
                    .flat_map(|op| {
                        [-1, 1].map(|sign| {
                            std::array::from_fn(|i| {
                                sign * (0..3).map(|j| op.r[j][i] * hkl[j]).sum::<i32>()
                            })
                        })
                    })
                    .collect();
                let mut height = if rng.uniform() < 0.25 {
                    0.04
                } else {
                    (0.35 + 1.4 * rng.uniform()) as f32
                };
                if let Some(observed) = observed {
                    height = mates
                        .iter()
                        .find_map(|mate| observed.get(mate))
                        .copied()
                        .unwrap_or(0.);
                }
                if group.is_absent(hkl) {
                    height = 0.;
                }
                for mate in mates {
                    heights.entry(mate).or_insert(height);
                }
            }
        }
    }
    heights
}

fn stage(d_min: f64, orders: Vec<u32>, betas: Vec<f32>, iterations: u32, mc_draws: usize) -> Stage {
    Stage {
        d_min,
        orders,
        betas,
        min_iterations: iterations,
        max_iterations: iterations,
        hold_scale: 1,
        fixed_posterior_step: false,
        monte_carlo_weights: mc_draws,
        screen: 0,
        rescan_every: 5,
        map_tolerance: 0.005,
        information_tolerance: 0.005,
        likelihood_tolerance: 0.01,
    }
}

fn schedule_run(
    seed: &Model,
    data: &synthetic::Synthetic,
    stages: Vec<Stage>,
    label: &str,
) -> Result<Reconstruction, String> {
    let mut run = Reconstruction::new(
        seed.clone(),
        &data.store,
        Schedule {
            epsilon: 0.001,
            cap: None,
            screen_clip: None,
            stages,
        },
        None,
    )?;
    let start = Instant::now();
    while run.step(&data.store)? {}
    let work: u64 = run
        .history()
        .iter()
        .map(|r| r.diagnostics.photon_orientation_pairs)
        .sum();
    let elapsed = start.elapsed().as_secs_f64();
    println!(
        "{label}: {elapsed:.3} s, {work} photon-orientation pairs ({:.3e}/s)",
        work as f64 / elapsed
    );
    Ok(run)
}

fn accuracy(fits: &[FrameFit], truth: &[Quat], sampling: &Sampling) -> Vec<bool> {
    fits.iter()
        .zip(truth)
        .map(|(fit, &q)| {
            let best = fit
                .posterior
                .iter()
                .max_by(|a, b| a.probability.total_cmp(&b.probability))
                .unwrap();
            let r = sampling.quats[best.orientation as usize];
            sampling
                .group
                .iter()
                .any(|&g| angle(q, mul(g, r)) <= delta_theta(sampling.n))
        })
        .collect()
}

/// The exact MAP of each frame (global search, β = 1, the given scales) against the
/// matrix screen's top N.
fn report_screen(
    label: &str,
    model: &Model,
    data: &synthetic::Synthetic,
    sampling: &Sampling,
    scales: &[f32],
) -> Result<(), String> {
    let mut fits: Vec<_> = scales
        .iter()
        .map(|&scale| FrameFit {
            scale,
            posterior: Vec::new(),
            score_scale: None,
        })
        .collect();
    let searches = vec![Some(Vec::new()); fits.len()];
    let mut scratch = model.clone();
    reference::iterate(
        &mut scratch,
        &data.store,
        sampling,
        &mut fits,
        &searches,
        Options {
            d_min: 4.,
            beta: 1.,
            epsilon: 1e-6,
            fit_scale: false,
            update: Update::ExpectedSplit,
            cap: f32::INFINITY,
            screen_clip: f32::INFINITY,
        },
    )?;
    let maps: Vec<u32> = fits
        .iter()
        .map(|fit| {
            fit.posterior
                .iter()
                .max_by(|a, b| a.probability.total_cmp(&b.probability))
                .map_or(u32::MAX, |p| p.orientation)
        })
        .collect();
    let mut line = format!("{label}, {} samples:", sampling.len());
    for top in [1, 3, 10, 30] {
        let rows = quicken_emc::screen::top_orientations(
            model,
            &data.store,
            sampling,
            4.,
            top,
            f32::INFINITY,
        )?;
        let recalled = rows
            .iter()
            .zip(&maps)
            .filter(|(row, map)| row.binary_search(map).is_ok())
            .count();
        line += &format!(
            " top {top} holds the exact MAP for {recalled}/{};",
            maps.len()
        );
    }
    println!("{line}");
    Ok(())
}

fn report(
    label: &str,
    run: &Reconstruction,
    truth: &Model,
    data: &synthetic::Synthetic,
) -> Result<f64, String> {
    let sampling = run.posterior_sampling().ok_or("no posteriors")?;
    let mut model = run.model.clone();
    let mut fits = run.fits().to_vec();
    let searches = vec![Some(Vec::new()); fits.len()];
    let diagnostics = reference::evaluate(
        &mut model,
        &data.store,
        &sampling,
        &mut fits,
        &searches,
        Options {
            d_min: 4.,
            beta: 1.,
            epsilon: 0.001,
            fit_scale: false,
            update: Update::ExpectedSplit,
            cap: f32::INFINITY,
            screen_clip: f32::INFINITY,
        },
    )?;
    let recovered = accuracy(&fits, &data.orientations, &sampling);
    let map = fit_metrics(run.fits(), &data.orientations, &sampling);
    println!(
        "{label}: local MAP {}/{}; rescored MAP {}/{}; occupied {}; CC {:.5}; full log L {:.3}",
        map.0,
        recovered.len(),
        recovered.iter().filter(|&&b| b).count(),
        recovered.len(),
        map.1,
        map_cc(&run.model, truth),
        diagnostics.log_likelihood
    );
    Ok(diagnostics.log_likelihood)
}

fn fit_metrics(fits: &[FrameFit], quats: &[Quat], sampling: &Sampling) -> (usize, usize) {
    let good = accuracy(fits, quats, sampling)
        .into_iter()
        .filter(|&x| x)
        .count();
    let occupied = fits
        .iter()
        .filter_map(|f| {
            f.posterior
                .iter()
                .max_by(|a, b| a.probability.total_cmp(&b.probability))
        })
        .map(|p| p.orientation)
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    (good, occupied)
}

fn near_boundary(q: Quat, group: &[Quat], n: u32) -> bool {
    let q = if q[0] < 0. {
        quicken_emc::quaternion::neg(q)
    } else {
        q
    };
    group.iter().skip(1).any(|&g| {
        // The signed distance on S³ to the bisector of each signed image.
        [g, quicken_emc::quaternion::neg(g)].iter().any(|g| {
            let identity = quicken_emc::quaternion::IDENTITY;
            let normal =
                quicken_emc::quaternion::normalize(std::array::from_fn(|i| identity[i] - g[i]));
            2. * quicken_emc::quaternion::dot(q, normal).abs().min(1.).asin() <= delta_theta(n)
        })
    })
}

#[cfg(feature = "cuda")]
fn cuda_check(
    model: &Model,
    data: &synthetic::Synthetic,
    sampling: &Sampling,
    searches: &[Option<Vec<u32>>],
) -> Result<(), String> {
    use quicken_emc::cuda::{Cuda, ScoreMode};

    let fits: Vec<_> = data
        .scales
        .iter()
        .map(|&scale| FrameFit {
            scale,
            posterior: vec![],
            score_scale: None,
        })
        .collect();
    let mut backends = Vec::new();
    for mode in [ScoreMode::OnTheFly, ScoreMode::Materialized] {
        let cuda = Cuda::new(0)?.with_score_mode(mode);
        let score = cuda.max_score_error(
            model,
            &data.store,
            sampling,
            &data.scales,
            4.,
            mode,
            f32::INFINITY,
        )?;
        backends.push((mode, cuda, score));
    }
    for beta in [0.0001, 1.] {
        let options = Options {
            d_min: 4.,
            beta,
            epsilon: 1e-6,
            fit_scale: true,
            update: Update::ExpectedSplit,
            cap: f32::INFINITY,
            screen_clip: f32::INFINITY,
        };
        let mut expected_map = model.clone();
        let mut expected_fits = fits.clone();
        reference::iterate(
            &mut expected_map,
            &data.store,
            sampling,
            &mut expected_fits,
            searches,
            options,
        )?;
        for (mode, cuda, score) in &backends {
            let mut actual_map = model.clone();
            let mut actual_fits = fits.clone();
            cuda.iterate(
                &mut actual_map,
                &data.store,
                sampling,
                &mut actual_fits,
                searches,
                options,
            )?;
            let mut probability = 0f32;
            let mut differing = 0;
            for (a, b) in actual_fits.iter().zip(&expected_fits) {
                if !a
                    .posterior
                    .iter()
                    .map(|p| p.orientation)
                    .eq(b.posterior.iter().map(|p| p.orientation))
                {
                    differing += 1;
                    continue;
                }
                for (a, b) in a.posterior.iter().zip(&b.posterior) {
                    probability = probability.max((a.probability - b.probability).abs());
                }
            }
            let peak = expected_map.values().iter().copied().fold(0., f32::max);
            let voxel = actual_map
                .values()
                .iter()
                .zip(expected_map.values())
                .map(|(a, b)| (a - b).abs() / peak)
                .fold(0., f32::max);
            println!(
                "{mode:?}, β={beta}: max score error {score:.6e}, max posterior error {probability:.6e}, differing rows {differing}, max voxel error / peak {voxel:.6e}"
            );
            if *score > 1e-3 || probability > 1e-4 || differing != 0 || voxel > 1e-5 {
                return Err(format!("{mode:?} exceeds the one-iteration tolerance"));
            }
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_schedule_check(
    seed: &Model,
    truth: &Model,
    data: &synthetic::Synthetic,
    order: u32,
    mc_draws: usize,
) -> Result<(), String> {
    let stages = vec![
        stage(4.6, vec![order], vec![0.0001, 0.01], 2, mc_draws),
        Stage {
            fixed_posterior_step: true,
            ..stage(4., vec![1, order], vec![1.], 12, mc_draws)
        },
    ];
    let scalar = schedule_run(seed, data, stages.clone(), "scalar schedule")?;
    report("scalar schedule", &scalar, truth, data)?;
    let cuda = quicken_emc::cuda::Cuda::new(0)?;
    let mut run = Reconstruction::new(
        seed.clone(),
        &data.store,
        Schedule {
            epsilon: 0.001,
            cap: None,
            screen_clip: None,
            stages,
        },
        None,
    )?;
    let packed = quicken_emc::cuda::PackedFrameStore::new(data.store.clone())?;
    let entries = data.store.frames.iter().map(|f| f.entries()).sum::<usize>();
    println!(
        "Packed host photons: {:.2} bytes per entry",
        packed.photon_bytes() as f64 / entries as f64
    );
    let start = Instant::now();
    while run.step_cuda_packed(&packed, &cuda)? {}
    println!("CUDA schedule: {:.3} s", start.elapsed().as_secs_f64());
    report("CUDA schedule", &run, truth, data)?;
    Ok(())
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut expt = None;
    let mut observed = None;
    let mut tetragonal = false;
    let mut continuous = false;
    let mut output = None;
    let mut specified_order = None;
    let mut specified_cell = None;
    let mut specified_group = None;
    let mut mc_draws = 0;
    let mut radius_check = false;
    let mut screen_check = false;
    let mut output_check = None;
    #[cfg(feature = "cuda")]
    let mut check_cuda = false;
    #[cfg(feature = "cuda")]
    let mut patches = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--expt" => expt = Some(args.next().ok_or("missing experiment list")?),
            "--mtz" => {
                let path = args.next().ok_or("missing MTZ path")?;
                let label = args.next().ok_or("missing MTZ column label")?;
                observed = Some(synthetic::mtz_heights(Path::new(&path), &label)?);
            }
            "--tetragonal" => tetragonal = true,
            "--continuous" => continuous = true,
            "--radius-check" => radius_check = true,
            "--screen-check" => screen_check = true,
            "--output-check" => output_check = Some(args.next().ok_or("missing output MTZ path")?),
            #[cfg(feature = "cuda")]
            "--check-cuda" => check_cuda = true,
            #[cfg(feature = "cuda")]
            "--patches" => {
                let values = args.next().ok_or("missing patch radius,step,growth")?;
                let values = values
                    .split(',')
                    .map(str::parse::<f64>)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| "invalid patch radius,step,growth")?;
                patches = Some(
                    <[f64; 3]>::try_from(values).map_err(|_| "need patch radius,step,growth")?,
                );
            }
            "--mc-weights" => {
                mc_draws = args
                    .next()
                    .ok_or("missing Monte Carlo draw count")?
                    .parse::<usize>()
                    .map_err(|_| "invalid Monte Carlo draw count")?;
            }
            "--write-store" => output = Some(args.next().ok_or("missing output store path")?),
            "--order" => {
                specified_order = Some(
                    args.next()
                        .ok_or("missing sampling order")?
                        .parse::<u32>()
                        .ok()
                        .filter(|&n| n > 1)
                        .ok_or("sampling order must be at least 2")?,
                );
            }
            "--cell" => {
                let values = args.next().ok_or("missing cell")?;
                let cell = values
                    .split(',')
                    .map(str::parse::<f64>)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| "invalid unit cell")?;
                specified_cell =
                    Some(<[f64; 6]>::try_from(cell).map_err(|_| "need six cell parameters")?);
            }
            "--space-group" => specified_group = Some(args.next().ok_or("missing space group")?),
            _ => return Err(format!("unknown argument {arg}")),
        }
    }
    let (space_group, cell) = if tetragonal {
        ("P43212", [13., 13., 10., 90., 90., 90.])
    } else {
        ("P1", [12., 14., 16., 81., 97., 108.])
    };
    let cell = specified_cell.unwrap_or(cell);
    let space_group = SpaceGroup::from_name(specified_group.as_deref().unwrap_or(space_group))?;
    let group = laue_rotations(&space_group, &b_matrix(cell)?)?;
    let radius = 0.035;
    let sigma = 0.017;
    let order = specified_order.unwrap_or(if tetragonal { 4 } else { 2 });
    let table = if let Some(path) = expt {
        synthetic::detector_from_expt(Path::new(&path), 4.)?
    } else {
        detector()?
    };
    let heights = truth_heights(&space_group, cell, observed.as_ref());
    let truth = Model::gaussian(cell, 4., radius, sigma, &group, 7, &heights)?;
    let seed = Model::gaussian(cell, 4., radius, sigma, &group, 11, &BTreeMap::new())?;
    let sampling = Sampling::zone(order, &group);
    let mut rng = Rng::new(67);
    let selected: Vec<_> = (0..96)
        .map(|_| (rng.next_u64() % sampling.len() as u64) as u32)
        .collect();
    let quats: Vec<_> = selected
        .iter()
        .map(|&i| sampling.quats[i as usize])
        .collect();
    let settings = Settings {
        frames: quats.len() as u32,
        seed: 27,
        scale: 1200.,
        scale_variation: 0.2,
        background_ratio: 20.,
    };
    // Repeat one abundant-data step on orientations that exactly match the scoring
    // grid, then measure the effect of orientation discretization separately.
    let fixed = synthetic::generate(&truth, table.clone(), settings, Some(&quats))?;
    let fixed_fits: Vec<_> = fixed
        .scales
        .iter()
        .map(|&scale| FrameFit {
            scale,
            posterior: Vec::new(),
            score_scale: None,
        })
        .collect();
    let searches: Vec<_> = selected.iter().map(|&j| Some(vec![j])).collect();
    for update in [
        Update::ExpectedSplit,
        Update::InterpolatedSplit,
        Update::SignedTomograms,
    ] {
        let mut model = truth.clone();
        let mut fits = fixed_fits.clone();
        let diagnostics = reference::iterate(
            &mut model,
            &fixed.store,
            &sampling,
            &mut fits,
            &searches,
            Options {
                d_min: 4.,
                beta: 1.,
                epsilon: 1e-6,
                fit_scale: false,
                update,
                cap: f32::INFINITY,
                screen_clip: f32::INFINITY,
            },
        )?;
        let weak: Vec<_> = heights
            .iter()
            .filter(|&(_, &h)| h > 0. && h < 0.05)
            .map(|(&hkl, _)| {
                quicken_emc::quaternion::mat_vec(&b_matrix(cell).unwrap(), hkl.map(f64::from))
            })
            .filter(|q| q.iter().map(|x| x * x).sum::<f64>() < 0.24_f64.powi(2))
            .collect();
        let bias = weak
            .iter()
            .map(|&q| f64::from(model.sample(q) - truth.sample(q)))
            .sum::<f64>()
            / weak.len() as f64;
        println!(
            "{update:?}: truth step CC {:.5}, relative change {:.5}, weak-peak bias {bias:+.5} ({} peaks)",
            map_cc(&model, &truth),
            diagnostics.relative_change,
            weak.len()
        );
    }
    let data = synthetic::generate(
        &truth,
        table,
        settings,
        (!continuous).then_some(quats.as_slice()),
    )?;
    if let Some(path) = output {
        data.store.write(Path::new(&path))?;
    }
    println!(
        "{} frames, {:.0} expected Bragg photons/frame, {:.0} expected background/frame",
        data.store.frames.len(),
        data.bragg_photons / f64::from(settings.frames),
        data.background_photons / f64::from(settings.frames)
    );
    let dense = vec![Some(Vec::new()); data.store.frames.len()];
    #[cfg(feature = "cuda")]
    if let (true, Some([base, step, growth])) = (check_cuda, patches) {
        // The same truth and seed heights in patch storage, the radius growing with |q|.
        let stored = |heights: &BTreeMap<[i32; 3], f32>, seed: u64| {
            let mut rng = Rng::new(seed);
            Model::gaussian_with(
                cell,
                4.,
                quicken_emc::model::Radius { base, growth },
                sigma,
                step,
                quicken_emc::model::Storage::Patches,
                &group,
                |hkl| {
                    heights
                        .get(&hkl)
                        .copied()
                        .unwrap_or_else(|| (0.1 + rng.uniform()) as f32)
                },
            )
        };
        let truth = stored(&heights, 7)?;
        let seed = stored(&BTreeMap::new(), 11)?;
        println!(
            "patch storage: radius {base} + {growth}·|q|, voxel {step}, {} voxels",
            truth.values().len()
        );
        cuda_check(&truth, &fixed, &sampling, &searches)?;
        return cuda_check(&seed, &data, &sampling, &dense);
    }
    #[cfg(feature = "cuda")]
    if check_cuda {
        cuda_check(&truth, &fixed, &sampling, &searches)?;
        cuda_check(&seed, &data, &sampling, &dense)?;
        return cuda_schedule_check(&seed, &truth, &data, order, mc_draws);
    }
    if screen_check {
        report_screen(
            "truth model, true scales",
            &truth,
            &data,
            &sampling,
            &data.scales,
        )?;
        let learned = schedule_run(
            &seed,
            &data,
            vec![stage(4., vec![order], vec![1.], 40, mc_draws)],
            "global β=1",
        )?;
        let scales: Vec<f32> = learned.fits().iter().map(|f| f.scale).collect();
        return report_screen(
            "learned model (global β=1), fitted scales",
            &learned.model,
            &data,
            &sampling,
            &scales,
        );
    }
    let mut comparison = Vec::new();
    for update in [Update::InterpolatedSplit, Update::UniformTomograms] {
        let mut model = seed.clone();
        let mut fits: Vec<_> = data
            .scales
            .iter()
            .map(|&scale| FrameFit {
                scale,
                posterior: Vec::new(),
                score_scale: None,
            })
            .collect();
        let diagnostics = reference::iterate(
            &mut model,
            &data.store,
            &Sampling::zone(1, &group),
            &mut fits,
            &dense,
            Options {
                d_min: 4.,
                beta: 1e-6,
                epsilon: 1e-12,
                fit_scale: false,
                update,
                cap: f32::INFINITY,
                screen_clip: f32::INFINITY,
            },
        )?;
        println!(
            "{update:?}: dense C-step CC {:.5}, ΔW {:.5}",
            map_cc(&model, &truth),
            diagnostics.relative_change
        );
        comparison.push(model);
    }
    println!(
        "dense weighted vs. equal-tomogram CC {:.6}",
        cc(comparison[0].values(), comparison[1].values())
    );
    let full = schedule_run(
        &seed,
        &data,
        vec![stage(4., vec![order], vec![1.], 40, mc_draws)],
        "global β=1",
    )?;
    let full_l = report("global β=1", &full, &truth, &data)?;
    let annealed = schedule_run(
        &seed,
        &data,
        vec![
            stage(4., vec![order], vec![0.0001, 0.01], 2, mc_draws),
            stage(4., vec![order], vec![1.], 36, mc_draws),
        ],
        "global annealed",
    )?;
    report("global annealed", &annealed, &truth, &data)?;
    let local = schedule_run(
        &seed,
        &data,
        vec![
            stage(4.6, vec![order], vec![1.], 2, mc_draws),
            Stage {
                fixed_posterior_step: true,
                ..stage(4., vec![1, order], vec![1.], 38, mc_draws)
            },
        ],
        "local",
    )?;
    let local_l = report("local", &local, &truth, &data)?;
    if let Some(path) = output_check {
        return check_outputs(&local, &truth, &data, &space_group, Path::new(&path));
    }
    let work = |run: &Reconstruction| {
        run.history()
            .iter()
            .map(|r| r.diagnostics.photon_orientation_pairs)
            .sum::<u64>() as f64
    };
    println!(
        "full Eq. 10 scoring work / local scoring work: {:.2}×",
        work(&full) / work(&local)
    );
    let min_occupied = |run: &Reconstruction| {
        run.history()
            .iter()
            .map(|r| r.diagnostics.map_orientations)
            .min()
            .unwrap()
    };
    println!(
        "minimum MAP occupancy: β=1 {}, annealed {}, local {}",
        min_occupied(&full),
        min_occupied(&annealed),
        min_occupied(&local)
    );
    println!(
        "globally evaluated likelihood gap {:.3}%",
        100. * (full_l - local_l).abs() / full_l.abs()
    );
    if radius_check {
        for patch_radius in [0.025, 0.045] {
            let seed =
                Model::gaussian(cell, 4., patch_radius, sigma, &group, 11, &BTreeMap::new())?;
            let label = format!("patch radius {patch_radius}");
            let fit = schedule_run(
                &seed,
                &data,
                vec![stage(4., vec![order], vec![1.], 40, mc_draws)],
                &label,
            )?;
            report(&label, &fit, &truth, &data)?;
        }
    }
    if tetragonal {
        for boundary in [true, false] {
            let sample = full.posterior_sampling().unwrap();
            let recovery = accuracy(full.fits(), &data.orientations, &sample);
            let indices: Vec<_> = data
                .orientations
                .iter()
                .enumerate()
                .filter(|&(_, &q)| near_boundary(sample.reduce(q), &group, order) == boundary)
                .map(|(i, _)| i)
                .collect();
            if indices.is_empty() {
                continue;
            }
            let mut subset = synthetic::Synthetic {
                store: data.store.clone(),
                orientations: indices.iter().map(|&i| data.orientations[i]).collect(),
                scales: indices.iter().map(|&i| data.scales[i]).collect(),
                bragg_photons: 0.,
                background_photons: 0.,
            };
            subset.store.frames = indices
                .iter()
                .map(|&i| data.store.frames[i].clone())
                .collect();
            let fit = schedule_run(
                &seed,
                &subset,
                vec![stage(4., vec![order], vec![1.], 40, mc_draws)],
                &format!("boundary={boundary} (independent fit)"),
            )?;
            let independent = fit_metrics(fit.fits(), &subset.orientations, &sample).0;
            println!(
                "boundary={boundary}: pooled recovery {}/{}, independent recovery {}/{}, independent map CC {:.5}",
                indices.iter().filter(|&&i| recovery[i]).count(),
                indices.len(),
                independent,
                indices.len(),
                map_cc(&fit.model, &truth)
            );
        }
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("emc_reference: {error}");
        std::process::exit(1);
    }
}
