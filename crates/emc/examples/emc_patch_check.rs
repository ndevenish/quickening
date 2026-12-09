//! One iteration with patch storage on the GPU against the scalar reference over every
//! pixel, on a real frame store (docs/quicken-emc-plan.md, packet 12).
//!
//!   emc_patch_check --cell a,b,c,al,be,ga --space-group SG --d-min D --radius R
//!                   [--growth G] [--step S] [--order 4] [--frames 32] <frames.h5>
//!
//! A seeded patch-stored model, a global search over the Laue zone at `--order` for the
//! store's first frames, and the plan's one-iteration tolerances (Design §Numerics):
//! scores within 10⁻³ nats, posteriors within 10⁻⁴, the same pruned sets, voxels within
//! 10⁻⁵ of the peak, and (as the CUDA tests use) scales within 10⁻⁵·max(φ, 1). Two temperatures, with the scale fit.

use quicken_emc::{
    cuda::{Cuda, ScoreMode},
    model::{Radius, Storage},
    reference::{self, FrameFit, Options, Update},
    sampling::Sampling,
    seed::from_cell_with_step,
    store::FrameStore,
    symmetry::{b_matrix, laue_rotations},
};
use quicken_index::symmetry::SpaceGroup;
use std::path::PathBuf;
use std::time::Instant;

fn run() -> Result<(), String> {
    let floats = |v: Option<String>| -> Vec<f64> {
        v.unwrap_or_default()
            .split(',')
            .filter_map(|x| x.parse().ok())
            .collect()
    };
    let mut args = std::env::args().skip(1);
    let (mut cell, mut sg, mut input, mut d_min, mut radius) = (None, None, None, None, None);
    let (mut growth, mut step, mut order, mut frames) = (0., None, 4u32, 32usize);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--cell" => cell = <[f64; 6]>::try_from(floats(args.next())).ok(),
            "--space-group" => sg = args.next(),
            "--d-min" => d_min = floats(args.next()).first().copied(),
            "--radius" => radius = floats(args.next()).first().copied(),
            "--growth" => growth = floats(args.next())[0],
            "--step" => step = floats(args.next()).first().copied(),
            "--order" => order = floats(args.next())[0] as u32,
            "--frames" => frames = floats(args.next())[0] as usize,
            _ if !arg.starts_with("--") => input = Some(PathBuf::from(arg)),
            _ => return Err(format!("unknown option {arg}")),
        }
    }
    let (Some(cell), Some(sg), Some(input), Some(d_min), Some(radius)) =
        (cell, sg, input, d_min, radius)
    else {
        return Err(
            "usage: emc_patch_check --cell a,b,c,al,be,ga --space-group SG \
                    --d-min D --radius R [options] <frames.h5>"
                .into(),
        );
    };
    let group = SpaceGroup::from_name(&sg)?;
    let rotations = laue_rotations(&group, &b_matrix(cell)?)?;
    let mut store = FrameStore::read(&input)?;
    store.frames.truncate(frames);
    let model = from_cell_with_step(
        cell,
        &group,
        d_min,
        Radius {
            base: radius,
            growth,
        },
        radius / 2.,
        step,
        Storage::Patches,
        11,
        None,
    )?;
    let sampling = Sampling::zone(order, &rotations);
    let fits: Vec<_> = store
        .frames
        .iter()
        .map(|_| FrameFit {
            scale: 1.,
            posterior: vec![],
            score_scale: None,
        })
        .collect();
    let searches = vec![Some(Vec::new()); fits.len()];
    println!(
        "{}: {} frames, {} samples, d_min {d_min}, radius {radius} + {growth}·|q|, voxel {}, {} model voxels",
        input.display(),
        store.frames.len(),
        sampling.len(),
        model.step(),
        model.values().len()
    );
    let cuda = Cuda::new(0)?;
    let scales = vec![1.; fits.len()];
    let started = Instant::now();
    let score = cuda.max_score_error(
        &model,
        &store,
        &sampling,
        &scales,
        d_min,
        ScoreMode::OnTheFly,
        f32::INFINITY,
    )?;
    println!(
        "max patch score error {score:.3e} nats ({:.1} s)",
        started.elapsed().as_secs_f64()
    );
    let mut failed = score > 1e-3;
    for beta in [0.0001, 1.] {
        let options = Options {
            d_min,
            beta,
            epsilon: 1e-6,
            fit_scale: true,
            update: Update::ExpectedSplit,
            cap: f32::INFINITY,
            screen_clip: f32::INFINITY,
        };
        let started = Instant::now();
        let mut expected_map = model.clone();
        let mut expected_fits = fits.clone();
        reference::iterate(
            &mut expected_map,
            &store,
            &sampling,
            &mut expected_fits,
            &searches,
            options,
        )?;
        let reference_seconds = started.elapsed().as_secs_f64();
        let started = Instant::now();
        let mut actual_map = model.clone();
        let mut actual_fits = fits.clone();
        cuda.iterate(
            &mut actual_map,
            &store,
            &sampling,
            &mut actual_fits,
            &searches,
            options,
        )?;
        let cuda_seconds = started.elapsed().as_secs_f64();
        let mut probability = 0f32;
        let mut scale = 0f32;
        let mut differing = 0;
        let largest = expected_fits.iter().map(|f| f.scale).fold(0., f32::max);
        for (a, b) in actual_fits.iter().zip(&expected_fits) {
            scale = scale.max((a.scale - b.scale).abs() / b.scale.abs().max(1.));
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
            "β={beta}: max posterior error {probability:.3e}, differing rows {differing}, \
             max voxel error / peak {voxel:.3e}, max scale error / max(φ, 1) {scale:.3e} \
             (largest φ {largest:.3}) \
             (reference {reference_seconds:.1} s, CUDA {cuda_seconds:.2} s)"
        );
        failed |= probability > 1e-4 || differing != 0 || voxel > 1e-5 || scale > 1e-5;
    }
    if failed {
        return Err("exceeds the one-iteration tolerance".into());
    }
    println!("within the one-iteration tolerances");
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("emc_patch_check: {error}");
        std::process::exit(1);
    }
}
