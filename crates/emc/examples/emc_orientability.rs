//! Can a global search orient frames with real background and few Bragg photons?
//! (docs/quicken-emc-plan.md, packet 12 feasibility; parity record, galileo.)
//!
//!   emc_orientability --cell a,b,c,al,be,ga --space-group SG --mtz MERGED.mtz
//!                     [--order N] [--d-min D] [--frames F] [--targets T1,T2,...]
//!                     [--truth-sigma S] [--truth-step S] [--seed N]
//!                     [--rescore N] [--bf16] [--screen-only] [--screen N] <frames.h5>
//!
//! Synthetic frames on a real store's detector table: each takes a real frame's radial
//! background profile and mask, in store order, plus Poisson Bragg photons from a
//! sharp truth model (Gaussian peaks of width `--truth-sigma` on a `--truth-step`
//! grid, heights from the MTZ) at a random orientation, scaled to `--targets` expected
//! Bragg photons on the table. Each frame is scored against every sample of the Laue
//! group's zone at `--order`, with the model `quicken emc` seeds from the same MTZ
//! (default radius and width) and the scale that matches the target. Reports the
//! frames whose MAP orientation lies within δθ of the truth (modulo the Laue group),
//! and the posterior mass within 2δθ.
//!
//! Then the matrix screen: with log(1+x) ≈ x − x²/2 the score is
//! log w_j + φ·A_jk − ½φ²·B_jk − φ·S_jk, where A = Σ K·W/b, B = Σ K·W²/b² and
//! S = Σ c·W over the frame's unmasked pixels: two products of an orientation × pixel
//! matrix of W with a pixel × frame matrix, which each W value serves for every frame.
//! The screen ranks every sample with φ at the oracle scale or at its closed-form
//! optimum (A − S)/B, and rescores its top `--rescore` samples with the exact score at
//! the oracle scale. `--bf16` rounds W, W², K/b and K/b² to bf16 and accumulates in f32
//! blocks, as tensor cores would. `--screen-only` skips the full exact search.
//!
//! `--screen N` also runs the production path: the same iteration with the GPU screen
//! keeping N orientations per frame (with φ at its closed-form optimum) and the exact
//! score over those, at the exact run's scales. It reports the frames whose MAP equals the exact search's and lies within δθ.

#[cfg(feature = "cuda")]
fn run() -> Result<(), String> {
    use quicken_emc::{
        cuda::Cuda,
        model::Storage,
        peaks::Peak,
        quaternion::{mat_vec, matrix},
        rng::Rng,
        sampling::{Sampling, delta_theta},
        schedule::{Reconstruction, Schedule, Stage},
        seed::from_cell_with_step,
        store::{FrameStore, SparseFrame},
        symmetry::{b_matrix, laue_rotations},
    };
    use quicken_index::symmetry::SpaceGroup;
    use rayon::prelude::*;
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    let floats = |v: Option<String>| -> Vec<f64> {
        v.unwrap_or_default()
            .split(',')
            .filter_map(|x| x.parse().ok())
            .collect()
    };
    let mut args = std::env::args().skip(1);
    let mut cell = None;
    let mut sg = None;
    let mut mtz: Option<PathBuf> = None;
    let mut order = 38u32;
    let mut d_min = 4.0;
    let mut frames = 16usize;
    let mut targets = vec![300., 1000., 3000., 10000.];
    let mut truth_sigma = 3.2e-4;
    let mut truth_step = 5e-4;
    let mut seed = 1u64;
    let mut rescore = 1000usize;
    let mut bf = false;
    let mut screen_only = false;
    let mut production = 0usize;
    let mut input = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--cell" => cell = <[f64; 6]>::try_from(floats(args.next())).ok(),
            "--space-group" => sg = args.next(),
            "--mtz" => mtz = args.next().map(PathBuf::from),
            "--order" => order = floats(args.next())[0] as u32,
            "--d-min" => d_min = floats(args.next())[0],
            "--frames" => frames = floats(args.next())[0] as usize,
            "--targets" => targets = floats(args.next()),
            "--truth-sigma" => truth_sigma = floats(args.next())[0],
            "--truth-step" => truth_step = floats(args.next())[0],
            "--seed" => seed = floats(args.next())[0] as u64,
            "--rescore" => rescore = floats(args.next())[0] as usize,
            "--bf16" => bf = true,
            "--screen-only" => screen_only = true,
            "--screen" => production = floats(args.next())[0] as usize,
            _ if !arg.starts_with("--") => input = Some(PathBuf::from(arg)),
            _ => return Err(format!("unknown option {arg}")),
        }
    }
    let (Some(cell), Some(sg), Some(mtz), Some(input)) = (cell, sg, mtz, input) else {
        return Err(
            "usage: emc_orientability --cell a,b,c,al,be,ga --space-group SG \
                    --mtz MERGED.mtz [options] <frames.h5>"
                .into(),
        );
    };
    let group = SpaceGroup::from_name(&sg)?;
    let rotations = laue_rotations(&group, &b_matrix(cell)?)?;
    let mut store = FrameStore::read(Path::new(&input))?;
    let pixels = store.table.prefix_for(d_min);
    let real = std::mem::take(&mut store.frames);
    if real.len() < frames || pixels == 0 || frames > 64 {
        return Err("store has too few frames or no pixels to d_min, or frames > 64".into());
    }
    let longest = cell[..3].iter().copied().fold(0., f64::max);
    let mtz = Some((mtz.as_path(), "IMEAN"));
    let started = Instant::now();
    let truth = from_cell_with_step(
        cell,
        &group,
        d_min,
        4. * truth_sigma,
        truth_sigma,
        Some(truth_step),
        Storage::Patches,
        seed,
        mtz,
    )?;
    let radius = 0.35 / longest;
    let scoring = from_cell_with_step(
        cell,
        &group,
        d_min,
        radius,
        radius / 2.,
        None,
        Storage::Dense,
        seed,
        mtz,
    )?;
    eprintln!(
        "models built in {:.1} s; {} pixels to {d_min} Å",
        started.elapsed().as_secs_f64(),
        pixels
    );
    let sampling = Sampling::zone(order, &rotations);
    let delta = delta_theta(order);
    let table = &store.table;
    let bins = &store.bins;
    let mut rng = Rng::new(seed + 17);
    let orientations: Vec<_> = (0..frames).map(|_| rng.quaternion()).collect();
    let seeds: Vec<_> = (0..frames).map(|_| rng.next_u64()).collect();
    // Bragg sums under both models at each truth orientation, on the unmasked pixels.
    let sums: Vec<(f64, f64)> = orientations
        .par_iter()
        .zip(&real)
        .map(|(&q, frame)| {
            let r = matrix(q);
            let mut truth_sum = 0.;
            let mut scoring_sum = 0.;
            for i in 0..pixels {
                if frame.masked.binary_search(&(i as u32)).is_ok() {
                    continue;
                }
                let rq = mat_vec(&r, table.q[i]);
                truth_sum += table.correction[i] * f64::from(truth.sample(rq));
                scoring_sum += table.correction[i] * f64::from(scoring.sample(rq));
            }
            (truth_sum, scoring_sum)
        })
        .collect();
    let cuda = Cuda::new(0)?;
    println!(
        "{} with {} frames, order {order} ({} zone samples, δθ = {:.1} mrad), {d_min} Å",
        input.display(),
        frames,
        sampling.len(),
        delta * 1e3
    );
    println!();
    println!(
        "| Bragg photons, target | realised mean | background photons, mean | MAP within δθ | posterior mass within 2δθ, median | time (s) |"
    );
    println!("|---|---|---|---|---|---|");
    let mut screen_rows = Vec::new();
    let mut screened = Vec::new();
    for &target in &targets {
        let started = Instant::now();
        let synthetic: Vec<(SparseFrame, f64, f64)> = (0..frames)
            .into_par_iter()
            .map(|k| {
                let source = &real[k];
                let r = matrix(orientations[k]);
                let scale = target / sums[k].0;
                let mut rng = Rng::new(seeds[k] ^ target.to_bits());
                let mut frame = SparseFrame {
                    image: k as u32,
                    background: source.background.clone(),
                    masked: source
                        .masked
                        .iter()
                        .copied()
                        .take_while(|&i| (i as usize) < pixels)
                        .collect(),
                    ..SparseFrame::default()
                };
                let (mut bragg, mut background) = (0., 0.);
                for i in 0..pixels {
                    if frame.masked.binary_search(&(i as u32)).is_ok() {
                        continue;
                    }
                    let c = table.correction[i];
                    let w = scale * f64::from(truth.sample(mat_vec(&r, table.q[i])));
                    let b = frame.background[bins.bin_of(i as u32)];
                    bragg += c * w;
                    background += c * b;
                    match rng.poisson(c * (b + w)) {
                        0 => (),
                        1 => frame.ones.push(i as u32),
                        n => {
                            frame.multi.push(i as u32);
                            frame.multi_count.push(n as u32);
                        }
                    }
                }
                // FrameFit::initial takes the mean peak excess as the starting scale.
                frame.peaks = vec![Peak {
                    xy: [0.; 2],
                    q: [0.; 3],
                    counts: 0,
                    excess: target / sums[k].1,
                    pixels: 0,
                }];
                (frame, bragg, background)
            })
            .collect();
        let realised = synthetic.iter().map(|s| s.1).sum::<f64>() / frames as f64;
        let background = synthetic.iter().map(|s| s.2).sum::<f64>() / frames as f64;
        store.frames = synthetic.into_iter().map(|s| s.0).collect();
        let schedule = |screen| Schedule {
            epsilon: 0.001,
            cap: None,
            screen_clip: None,
            stages: vec![Stage {
                d_min,
                orders: vec![order],
                betas: vec![1.],
                min_iterations: 1,
                max_iterations: 1,
                hold_scale: 1,
                fixed_posterior_step: false,
                monte_carlo_weights: 0,
                screen,
                rescan_every: 0,
                map_tolerance: 0.,
                information_tolerance: 0.,
                likelihood_tolerance: 0.,
            }],
        };
        let scales: Vec<f64> = (0..frames)
            .map(|k| f64::from((target / sums[k].1) as f32))
            .collect();
        let mut exact_maps = None;
        if screen_only {
            println!("| {target:.0} | {realised:.0} | {background:.0} | – | – | – |");
        } else {
            let mut run = Reconstruction::new(scoring.clone(), &store, schedule(0), None)?;
            run.step_cuda(&store, &cuda)?;
            let mut recovered = 0;
            let mut masses = Vec::new();
            let mut maps = Vec::new();
            for (fit, &truth) in run.fits().iter().zip(&orientations) {
                let map = fit
                    .posterior
                    .iter()
                    .max_by(|a, b| a.probability.total_cmp(&b.probability))
                    .ok_or("empty posterior")?;
                maps.push(map.orientation);
                recovered +=
                    usize::from(near(&sampling, &rotations, map.orientation, truth, delta));
                masses.push(
                    fit.posterior
                        .iter()
                        .filter(|p| near(&sampling, &rotations, p.orientation, truth, 2. * delta))
                        .map(|p| f64::from(p.probability))
                        .sum::<f64>(),
                );
            }
            masses.sort_by(f64::total_cmp);
            println!(
                "| {target:.0} | {realised:.0} | {background:.0} | {recovered}/{frames} | {:.3} | {:.0} |",
                masses[masses.len() / 2],
                started.elapsed().as_secs_f64()
            );
            if production > 0 {
                let started = Instant::now();
                let mut run =
                    Reconstruction::new(scoring.clone(), &store, schedule(production), None)?;
                run.step_cuda(&store, &cuda)?;
                let (mut same, mut near_truth) = (0, 0);
                for ((fit, &truth), &exact) in run.fits().iter().zip(&orientations).zip(&maps) {
                    let map = fit
                        .posterior
                        .iter()
                        .max_by(|a, b| a.probability.total_cmp(&b.probability))
                        .ok_or("empty posterior")?
                        .orientation;
                    same += usize::from(map == exact);
                    near_truth += usize::from(near(&sampling, &rotations, map, truth, delta));
                }
                screened.push(format!(
                    "| {target:.0} | {same}/{frames} | {near_truth}/{frames} | {recovered}/{frames} | {:.0} |",
                    started.elapsed().as_secs_f64()
                ));
            }
            exact_maps = Some(maps);
        }
        let started = Instant::now();
        let inputs = Inputs::new(&store, pixels, frames, bf);
        let sums3 = screen_sums(&scoring, table, &sampling, &inputs, bf);
        let screen_time = started.elapsed().as_secs_f64();
        let log_w: Vec<f64> = sampling.weights.iter().map(|w| w.ln()).collect();
        for fitted in [false, true] {
            let started = Instant::now();
            let f = frames;
            let rows: Vec<_> = (0..frames)
                .map(|k| {
                    let scores: Vec<f64> = sums3
                        .par_chunks(3 * f)
                        .zip(&log_w)
                        .map(|(s, &lw)| {
                            let (a, b, s) = (s[k], s[f + k], s[2 * f + k]);
                            let phi = if !fitted {
                                scales[k]
                            } else if b > 0. {
                                ((a - s) / b).max(0.)
                            } else {
                                0.
                            };
                            lw + phi * a - 0.5 * phi * phi * b - phi * s
                        })
                        .collect();
                    let truth = orientations[k];
                    let best_near = (0..scores.len())
                        .into_par_iter()
                        .filter(|&j| near(&sampling, &rotations, j as u32, truth, delta))
                        .map(|j| scores[j])
                        .reduce(|| f64::NEG_INFINITY, f64::max);
                    let rank = |v: f64| 1 + scores.par_iter().filter(|&&s| s > v).count();
                    let truth_rank = rank(best_near);
                    let map_rank = exact_maps.as_ref().map(|m| rank(scores[m[k] as usize]));
                    let mut top: Vec<u32> = (0..scores.len() as u32).collect();
                    let n = rescore.min(top.len());
                    top.select_nth_unstable_by(n - 1, |&a, &b| {
                        scores[b as usize].total_cmp(&scores[a as usize])
                    });
                    top.truncate(n);
                    let best = top
                        .par_iter()
                        .map(|&j| {
                            let r = matrix(sampling.quats[j as usize]);
                            let phi = scales[k];
                            let photons: f64 = inputs.photons[k]
                                .iter()
                                .map(|&(i, count, bg)| {
                                    let w = scoring.sample(mat_vec(&r, table.q[i as usize]));
                                    f64::from(count) * (phi * f64::from(w) / f64::from(bg)).ln_1p()
                                })
                                .sum();
                            let s = sums3[j as usize * 3 * f + 2 * f + k];
                            (j, log_w[j as usize] + photons - phi * s)
                        })
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                        .map(|(j, _)| j)
                        .unwrap_or(0);
                    (truth_rank, map_rank, best)
                })
                .collect();
            let within = |limit: usize| rows.iter().filter(|r| r.0 <= limit).count();
            let maps_kept = exact_maps.as_ref().map_or("–".to_string(), |_| {
                let n = rows
                    .iter()
                    .filter(|r| r.1.is_some_and(|m| m <= rescore))
                    .count();
                format!("{n}/{frames}")
            });
            let rescored = (0..frames)
                .filter(|&k| near(&sampling, &rotations, rows[k].2, orientations[k], delta))
                .count();
            let agree = exact_maps.as_ref().map_or("–".to_string(), |m| {
                let n = (0..frames).filter(|&k| rows[k].2 == m[k]).count();
                format!("{n}/{frames}")
            });
            screen_rows.push(format!(
                "| {target:.0} | {} | {}/{frames} | {}/{frames} | {}/{frames} | {}/{frames} | {maps_kept} | {rescored}/{frames} | {agree} | {screen_time:.0} | {:.0} |",
                if fitted { "fitted" } else { "oracle" },
                within(1),
                within(10),
                within(100),
                within(rescore),
                started.elapsed().as_secs_f64(),
            ));
        }
    }
    let pairs = sampling.len() as f64 * pixels as f64 * frames as f64;
    println!();
    println!(
        "Matrix screen{}: {} pairs per target; top {rescore} rescored exactly at the oracle scale.",
        if bf { " (bf16 inputs)" } else { "" },
        pairs
    );
    println!();
    println!(
        "| Bragg photons, target | φ | truth rank 1 | ≤ 10 | ≤ 100 | ≤ {rescore} | exact MAP in top {rescore} | rescored MAP within δθ | rescored MAP = exact MAP | screen (s) | rank and rescore (s) |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|");
    for row in screen_rows {
        println!("{row}");
    }
    if !screened.is_empty() {
        println!();
        println!("Production path: the GPU screen's top {production}, then the exact score.");
        println!();
        println!(
            "| Bragg photons, target | MAP = exact MAP | MAP within δθ | exact MAP within δθ | time (s) |"
        );
        println!("|---|---|---|---|---|");
        for row in screened {
            println!("{row}");
        }
    }
    Ok(())
}

/// Whether sample `j` lies within `limit` of `truth`, modulo the Laue group.
#[cfg(feature = "cuda")]
fn near(
    sampling: &quicken_emc::sampling::Sampling,
    rotations: &[[f64; 4]],
    j: u32,
    truth: [f64; 4],
    limit: f64,
) -> bool {
    use quicken_emc::quaternion::{angle, mul};
    let q = sampling.quats[j as usize];
    rotations.iter().any(|&g| angle(truth, mul(g, q)) <= limit)
}

/// Round to bf16, nearest even.
#[cfg(feature = "cuda")]
fn bf16(v: f32) -> f32 {
    let bits = v.to_bits();
    f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}

/// The pixel × frame inputs of the screen, pixel-major: K/b and K/b², the unmasked
/// frames per pixel as bits, and each frame's photons (pixel, count, background).
#[cfg(feature = "cuda")]
struct Inputs {
    frames: usize,
    x: Vec<f32>,
    y: Vec<f32>,
    open: Vec<u64>,
    photons: Vec<Vec<(u32, f32, f32)>>,
}

#[cfg(feature = "cuda")]
impl Inputs {
    fn new(store: &quicken_emc::store::FrameStore, pixels: usize, frames: usize, bf: bool) -> Self {
        let f = frames;
        let mut x = vec![0f32; pixels * f];
        let mut y = vec![0f32; pixels * f];
        let mut open = vec![u64::MAX >> (64 - f); pixels];
        let mut photons = vec![Vec::new(); f];
        for (k, frame) in store.frames.iter().take(f).enumerate() {
            for &i in frame.masked.iter().take_while(|&&i| (i as usize) < pixels) {
                open[i as usize] &= !(1u64 << k);
            }
            let counts = frame.ones.iter().map(|&i| (i, 1u32)).chain(
                frame
                    .multi
                    .iter()
                    .copied()
                    .zip(frame.multi_count.iter().copied()),
            );
            for (i, n) in counts {
                let i = i as usize;
                if i >= pixels || open[i] >> k & 1 == 0 {
                    continue;
                }
                let b = (frame.background[store.bins.bin_of(i as u32)] as f32).max(1e-12);
                let n = n as f32;
                let (xv, yv) = (n / b, n / (b * b));
                x[i * f + k] = if bf { bf16(xv) } else { xv };
                y[i * f + k] = if bf { bf16(yv) } else { yv };
                photons[k].push((i as u32, n, b));
            }
        }
        Inputs {
            frames,
            x,
            y,
            open,
            photons,
        }
    }
}

/// A, B and S for every sample and frame, laid out [j][A frames, B frames, S frames].
/// S always uses W at full precision: it is a separate pass in production.
#[cfg(feature = "cuda")]
fn screen_sums(
    model: &quicken_emc::model::Model,
    table: &quicken_emc::detector::DetectorTable,
    sampling: &quicken_emc::sampling::Sampling,
    inputs: &Inputs,
    bf: bool,
) -> Vec<f64> {
    use quicken_emc::quaternion::{mat_vec, matrix};
    use rayon::prelude::*;
    const BLOCK: usize = 1024;
    let f = inputs.frames;
    let pixels = inputs.open.len();
    let mut sums = vec![0f64; sampling.len() * 3 * f];
    sums.par_chunks_mut(3 * f)
        .zip(sampling.quats.par_iter())
        .for_each(|(out, &q)| {
            let r = matrix(q);
            let mut acc = vec![0f32; 3 * f];
            for start in (0..pixels).step_by(BLOCK) {
                for i in start..(start + BLOCK).min(pixels) {
                    let w = model.sample(mat_vec(&r, table.q[i]));
                    if w == 0. {
                        continue;
                    }
                    let c = table.correction[i] as f32;
                    let (wx, wy) = if bf {
                        (bf16(w), bf16(w * w))
                    } else {
                        (w, w * w)
                    };
                    let open = inputs.open[i];
                    let xs = &inputs.x[i * f..(i + 1) * f];
                    let ys = &inputs.y[i * f..(i + 1) * f];
                    for k in 0..f {
                        acc[k] += xs[k] * wx;
                        acc[f + k] += ys[k] * wy;
                        if open >> k & 1 == 1 {
                            acc[2 * f + k] += c * w;
                        }
                    }
                }
                for (o, a) in out.iter_mut().zip(&mut acc) {
                    *o += f64::from(*a);
                    *a = 0.;
                }
            }
        });
    sums
}

fn main() {
    #[cfg(feature = "cuda")]
    if let Err(error) = run() {
        eprintln!("emc_orientability: {error}");
        std::process::exit(1);
    }
    #[cfg(not(feature = "cuda"))]
    {
        eprintln!("emc_orientability requires --features cuda");
        std::process::exit(1);
    }
}
