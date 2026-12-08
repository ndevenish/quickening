//! Orientation recovery on binomially thinned albion stills.
#[cfg(feature = "cuda")]
fn run() -> Result<(), String> {
    use quicken_emc::{
        cuda::Cuda,
        prior::{PriorMode, Priors, indexed_orientations},
        quaternion::{angle, mul},
        rng::Rng,
        sampling::Sampling,
        schedule::{Reconstruction, Schedule, Stage},
        seed::from_cell,
        store::FrameStore,
        symmetry::{b_matrix, laue_rotations},
    };
    use quicken_index::symmetry::SpaceGroup;
    use std::{collections::BTreeMap, path::Path};

    let args: Vec<_> = std::env::args().skip(1).collect();
    let [store, indexed] = args.as_slice() else {
        return Err("usage: emc_thinned ALBION.h5 INDEXED.expt".into());
    };
    let mut store = FrameStore::read(Path::new(store))?;
    let indexed = indexed_orientations(Path::new(indexed))?;
    let cell = [51.07, 51.07, 51.07, 90., 90., 90.];
    let group = SpaceGroup::from_name("I23")?;
    let rotations = laue_rotations(&group, &b_matrix(cell)?)?;
    let d_min = 5.;
    let order = 24;
    let cutoff = store.table.prefix_for(d_min) as u32;
    store.frames.retain(|f| indexed.contains_key(&f.image));
    let all_frames = std::mem::take(&mut store.frames);
    if all_frames.len() < 48 {
        return Err("need at least 48 uniquely indexed frames".into());
    }
    let selected: Vec<_> = (0..48)
        .map(|i| all_frames[i * all_frames.len() / 48].clone())
        .collect();
    let mut selected = selected.into_iter();
    let held: Vec<_> = selected.by_ref().take(16).collect();
    store.frames = selected.collect();
    drop(all_frames);
    let schedule = |iterations, hold_scale| Schedule {
        epsilon: 0.001,
        cap: None,
        screen_clip: None,
        stages: vec![Stage {
            d_min,
            orders: vec![order],
            betas: vec![1.],
            min_iterations: iterations,
            max_iterations: iterations,
            hold_scale,
            fixed_posterior_step: false,
            monte_carlo_weights: 0,
            screen: 0,
            rescan_every: 0,
            map_tolerance: 0.,
            information_tolerance: 0.,
            likelihood_tolerance: 0.,
        }],
    };
    let cuda = Cuda::new(0)?;
    let model = from_cell(cell, &group, d_min, 0.006, 0.003, 29, None)?;
    let mut train =
        Reconstruction::new(model, &store, schedule(3, 1), None)?.with_priors(Priors {
            mode: PriorMode::Fixed,
            orientations: indexed.clone(),
        })?;
    while train.step_cuda(&store, &cuda)? {}
    let ratio = train
        .fits()
        .iter()
        .zip(&store.frames)
        .map(|(fit, frame)| {
            let initial = quicken_emc::reference::FrameFit::initial(frame).scale;
            f64::from(fit.scale / initial)
        })
        .sum::<f64>()
        / store.frames.len() as f64;
    eprintln!(
        "mean fitted to initial scale ratio: {ratio:.4}, model maximum: {:.4}",
        train.model.values().iter().copied().fold(0., f32::max)
    );
    let model = train.model;
    let delta = 0.944 / f64::from(order);
    println!("| target N | mean photons | no prior | κ=2500 | κ=100000 |");
    println!("|---:|---:|---:|---:|---:|");
    for target in [100., 1000., 5000., 20000.] {
        let mut total = 0;
        store.frames = held.clone();
        for frame in &mut store.frames {
            let counts: Vec<_> = frame
                .counts()
                .into_iter()
                .take_while(|&(i, _)| i < cutoff)
                .filter(|&(i, _)| frame.masked.binary_search(&i).is_err())
                .collect();
            let n: u64 = counts.iter().map(|&(_, n)| u64::from(n)).sum();
            let keep = (target / n as f64).min(1.);
            let mut rng = Rng::new(u64::from(frame.image) + 629);
            frame.ones.clear();
            frame.multi.clear();
            frame.multi_count.clear();
            for (i, n) in counts {
                let draw = (0..n).filter(|_| rng.uniform() < keep).count() as u32;
                total += u64::from(draw);
                match draw {
                    0 => (),
                    1 => frame.ones.push(i),
                    _ => {
                        frame.multi.push(i);
                        frame.multi_count.push(draw);
                    }
                }
            }
            for value in &mut frame.background {
                *value *= keep;
            }
            for peak in &mut frame.peaks {
                peak.excess *= keep * ratio;
            }
        }
        let sampling = Sampling::zone(order, &rotations);
        let recovery = |concentration: Option<f64>| -> Result<usize, String> {
            let mut run = Reconstruction::new(model.clone(), &store, schedule(1, 1), None)?;
            if let Some(concentration) = concentration {
                let orientations: BTreeMap<_, _> = store
                    .frames
                    .iter()
                    .map(|f| (f.image, indexed[&f.image]))
                    .collect();
                run = run.with_priors(Priors {
                    mode: PriorMode::VonMisesFisher { concentration },
                    orientations,
                })?;
            }
            run.step_cuda(&store, &cuda)?;
            Ok(run
                .fits()
                .iter()
                .zip(&store.frames)
                .filter(|(fit, frame)| {
                    let map = fit
                        .posterior
                        .iter()
                        .max_by(|a, b| a.probability.total_cmp(&b.probability))
                        .unwrap();
                    let q = sampling.quats[map.orientation as usize];
                    rotations
                        .iter()
                        .any(|&g| angle(q, mul(g, indexed[&frame.image])) <= delta)
                })
                .count())
        };
        println!(
            "| {target:.0} | {:.0} | {}/16 | {}/16 | {}/16 |",
            total as f64 / 16.,
            recovery(None)?,
            recovery(Some(2500.))?,
            recovery(Some(100000.))?
        );
    }
    Ok(())
}

fn main() {
    #[cfg(feature = "cuda")]
    if let Err(error) = run() {
        eprintln!("emc_thinned: {error}");
        std::process::exit(1);
    }
    #[cfg(not(feature = "cuda"))]
    {
        eprintln!("emc_thinned requires --features cuda");
        std::process::exit(1);
    }
}
