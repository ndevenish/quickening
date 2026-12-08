//! Patch fraction and patch-only score cost on a real store (docs/quicken-emc-plan.md,
//! packet 12).
//!
//!   emc_patches --cell a,b,c,al,be,ga --space-group SG [--d-min 4] [--radius R1,R2]
//!               [--step S] [--patch-storage] [--orientations 50] [--frames 8] [--seed 1]
//!               [--gpu-order N] <frames.h5>
//!
//! For each patch radius: a model seeded from the cell on a `--step` voxel (default:
//! the quarter-spacing one), then for random orientations the table entries in the
//! lattice patches (`PatchIndex`), the time to find them, and the background-free
//! score of the store's first frames over the patch against over every pixel, which
//! must agree. With `--gpu-order` (and `--patch-storage`, a `cuda` build), also the GPU
//! patch score against the full on-the-fly score over the zone at that order.

use quicken_emc::{
    model::Storage,
    patches::{PatchIndex, patch_log_likelihood},
    quaternion::matrix,
    rng::Rng,
    seed::from_cell_with_step,
    store::FrameStore,
    symmetry::{b_matrix, laue_rotations},
};
use quicken_index::symmetry::SpaceGroup;
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// (entry, count, background), ascending in the entry.
type Photons = Vec<(u32, f32, f32)>;

fn run() -> Result<(), String> {
    let floats = |v: Option<String>| -> Vec<f64> {
        v.unwrap_or_default()
            .split(',')
            .filter_map(|x| x.parse().ok())
            .collect()
    };
    let mut args = std::env::args().skip(1);
    let (mut cell, mut sg, mut input) = (None, None, None);
    let mut d_min = 4.0;
    let mut radii = vec![0.002, 0.0035];
    let mut step = None;
    let mut orientations = 50usize;
    let mut frames = 8usize;
    let mut seed = 1u64;
    let mut storage = Storage::Dense;
    let mut gpu_order = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--cell" => cell = <[f64; 6]>::try_from(floats(args.next())).ok(),
            "--space-group" => sg = args.next(),
            "--d-min" => d_min = floats(args.next())[0],
            "--radius" => radii = floats(args.next()),
            "--step" => step = Some(floats(args.next())[0]),
            "--orientations" => orientations = floats(args.next())[0] as usize,
            "--frames" => frames = floats(args.next())[0] as usize,
            "--seed" => seed = floats(args.next())[0] as u64,
            "--patch-storage" => storage = Storage::Patches,
            "--gpu-order" => gpu_order = Some(floats(args.next())[0] as u32),
            _ if !arg.starts_with("--") => input = Some(PathBuf::from(arg)),
            _ => return Err(format!("unknown option {arg}")),
        }
    }
    let (Some(cell), Some(sg), Some(input)) = (cell, sg, input) else {
        return Err(
            "usage: emc_patches --cell a,b,c,al,be,ga --space-group SG [options] \
                    <frames.h5>"
                .into(),
        );
    };
    let group = SpaceGroup::from_name(&sg)?;
    laue_rotations(&group, &b_matrix(cell)?)?;
    let store = FrameStore::read(Path::new(&input))?;
    let table = &store.table;
    let pixels = table.prefix_for(d_min);
    let frames = frames.min(store.frames.len());
    // Per frame: (entry, count, background) ascending, and the masked entries.
    let data: Vec<(Photons, Vec<u32>)> = store.frames[..frames]
        .iter()
        .map(|f| {
            let mut photons: Vec<(u32, f32, f32)> = f
                .ones
                .iter()
                .map(|&i| (i, 1u32))
                .chain(f.multi.iter().copied().zip(f.multi_count.iter().copied()))
                .filter(|&(i, _)| (i as usize) < pixels)
                .map(|(i, n)| {
                    let b = (f.background[store.bins.bin_of(i)] as f32).max(1e-12);
                    (i, n as f32, b)
                })
                .collect();
            photons.sort_unstable_by_key(|p| p.0);
            let masked = f
                .masked
                .iter()
                .copied()
                .take_while(|&i| (i as usize) < pixels)
                .collect();
            (photons, masked)
        })
        .collect();
    let photons: usize = data.iter().map(|d| d.0.len()).sum();
    println!(
        "{}: {pixels} entries to {d_min} Å; {frames} frames, {:.0} photon entries per frame; \
         {orientations} random orientations",
        input.display(),
        photons as f64 / frames as f64
    );
    println!();
    println!(
        "| radius (Å⁻¹) | voxel (Å⁻¹) | model voxels | reach (Å⁻¹) | patch fraction, mean (max) | find (ms/orientation) | patch score (pixels/s per core) | full score (pixels/s per core) | max relative difference |"
    );
    println!("|---|---|---|---|---|---|---|---|---|");
    let all: Vec<u32> = (0..pixels as u32).collect();
    let mut gpu_rows = Vec::new();
    for &radius in &radii {
        let model = from_cell_with_step(
            cell,
            &group,
            d_min,
            radius,
            radius / 2.,
            step,
            storage,
            seed,
            None,
        )?;
        let index = PatchIndex::new(&model, table, pixels)?;
        let mut rng = Rng::new(seed + 1);
        let rotations: Vec<_> = (0..orientations)
            .map(|_| matrix(rng.quaternion()))
            .collect();
        let started = Instant::now();
        let patches: Vec<Vec<u32>> = rotations
            .iter()
            .map(|r| {
                let mut patch = Vec::new();
                index.pixels(table, r, &mut patch);
                patch
            })
            .collect();
        let find = started.elapsed().as_secs_f64() / orientations as f64;
        let fractions: Vec<f64> = patches
            .iter()
            .map(|p| p.len() as f64 / pixels as f64)
            .collect();
        let mean = fractions.iter().sum::<f64>() / orientations as f64;
        let max = fractions.iter().copied().fold(0., f64::max);
        let time = |sets: &[&[u32]]| -> (Vec<f64>, f64) {
            let (model, rotations) = (&model, &rotations);
            let started = Instant::now();
            let scores: Vec<f64> = (0..orientations)
                .into_par_iter()
                .flat_map_iter(|j| {
                    data.iter().map(move |(p, m)| {
                        patch_log_likelihood(model, table, &rotations[j], sets[j], p, m, 1.)
                    })
                })
                .collect();
            (scores, started.elapsed().as_secs_f64())
        };
        let patch_sets: Vec<&[u32]> = patches.iter().map(Vec::as_slice).collect();
        let (patch_scores, patch_time) = time(&patch_sets);
        let (full_scores, full_time) = time(&vec![all.as_slice(); orientations]);
        let cores = rayon::current_num_threads() as f64;
        let patch_pixels: usize = patches.iter().map(Vec::len).sum::<usize>() * frames;
        let full_pixels = pixels * orientations * frames;
        let difference = patch_scores
            .iter()
            .zip(&full_scores)
            .map(|(a, b)| (a - b).abs() / b.abs().max(1.))
            .fold(0., f64::max);
        println!(
            "| {radius} | {} | {:.2e} | {:.5} | {mean:.4} ({max:.4}) | {:.1} | {:.2e} | {:.2e} | {difference:.1e} |",
            model.step(),
            model.values().len() as f64,
            index.reach(),
            find * 1e3,
            patch_pixels as f64 / patch_time / cores,
            full_pixels as f64 / full_time / cores,
        );
        if let Some(order) = gpu_order {
            gpu_rows.push(gpu_rate(
                &model, &store, &group, cell, order, frames, d_min, radius,
            )?);
        }
    }
    if !gpu_rows.is_empty() {
        println!();
        println!(
            "| radius (Å⁻¹) | zone samples × frames | patch fraction | patch score (s) | full score with S_j (s) | speed-up | patch pixels/s | full pixels/s | max relative difference |"
        );
        println!("|---|---|---|---|---|---|---|---|---|");
        for row in gpu_rows {
            println!("{row}");
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn gpu_rate(
    model: &quicken_emc::model::Model,
    store: &FrameStore,
    group: &SpaceGroup,
    cell: [f64; 6],
    order: u32,
    frames: usize,
    d_min: f64,
    radius: f64,
) -> Result<String, String> {
    let store = FrameStore {
        shape: None,
        table: store.table.clone(),
        bins: store.bins.clone(),
        info: store.info.clone(),
        frames: store.frames[..frames].to_vec(),
    };
    let rotations = laue_rotations(group, &b_matrix(cell)?)?;
    let sampling = quicken_emc::sampling::Sampling::zone(order, &rotations);
    let cuda = quicken_emc::cuda::Cuda::new(0)?;
    let rate = cuda.patch_rate(model, &store, &sampling, &vec![1.; frames], d_min)?;
    let pixels = store.table.prefix_for(d_min) as f64;
    let full = rate.pairs as f64 * pixels;
    Ok(format!(
        "| {radius} | {} × {frames} | {:.4} | {:.2} | {:.2} | {:.1} | {:.2e} | {:.2e} | {:.1e} |",
        sampling.len(),
        rate.patch_fraction,
        rate.patch_seconds,
        rate.full_seconds,
        rate.full_seconds / rate.patch_seconds,
        full * rate.patch_fraction / rate.patch_seconds,
        full / rate.full_seconds,
        rate.max_relative_difference
    ))
}

#[cfg(not(feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
fn gpu_rate(
    _: &quicken_emc::model::Model,
    _: &FrameStore,
    _: &SpaceGroup,
    _: [f64; 6],
    _: u32,
    _: usize,
    _: f64,
    _: f64,
) -> Result<String, String> {
    Err("--gpu-order needs a cuda build".into())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("emc_patches: {error}");
        std::process::exit(1);
    }
}
