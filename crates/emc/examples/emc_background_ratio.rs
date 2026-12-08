//! How far is a store's background from radial? Per table entry, R_i = Σ_k K_ik / Σ_k
//! c_i·b_k(|q_i|) over the frames where it is unmasked: 1 for a radial background (plus
//! the Bragg share). Prints R's spread within each radial bin against the Poisson
//! spread, and R by azimuthal sector (lab frame) in a few bins.
//!
//!   emc_background_ratio [--sectors 8] [--map R.f32] [--select odd|even|first|second]
//!                        <frames.h5>
//!
//! `--select` keeps every other frame, or the first or second half in image order, to
//! test whether the pattern is stable.
//!
//! `--map` writes R per image pixel (row-major f32, NaN outside the table).

use quicken_emc::store::FrameStore;
use rayon::prelude::*;
use std::path::PathBuf;

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let (mut input, mut sectors, mut map, mut select) = (None, 8usize, None, None);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--sectors" => sectors = args.next().and_then(|v| v.parse().ok()).unwrap_or(8),
            "--map" => map = args.next().map(PathBuf::from),
            "--select" => select = args.next(),
            _ if !arg.starts_with("--") => input = Some(PathBuf::from(arg)),
            _ => return Err(format!("unknown option {arg}")),
        }
    }
    let input = input.ok_or("usage: emc_background_ratio <frames.h5>")?;
    let mut store = FrameStore::read(&input)?;
    store.frames.sort_by_key(|f| f.image);
    let half = store.frames.len() / 2;
    let frames = std::mem::take(&mut store.frames);
    store.frames = match select.as_deref() {
        None => frames,
        Some("odd") => frames.into_iter().skip(1).step_by(2).collect(),
        Some("even") => frames.into_iter().step_by(2).collect(),
        Some("first") => frames.into_iter().take(half).collect(),
        Some("second") => frames.into_iter().skip(half).collect(),
        Some(other) => return Err(format!("unknown selection {other}")),
    };
    let table = &store.table;
    let n = table.len();
    let bins = &store.bins;
    let (counts, expected) = store
        .frames
        .par_iter()
        .fold(
            || (vec![0f64; n], vec![0f64; n]),
            |(mut k, mut e), frame| {
                let mut masked = vec![false; n];
                for &i in &frame.masked {
                    masked[i as usize] = true;
                }
                for &i in &frame.ones {
                    k[i as usize] += 1.;
                }
                for (&i, &c) in frame.multi.iter().zip(&frame.multi_count) {
                    k[i as usize] += f64::from(c);
                }
                for b in 0..bins.len() {
                    let (start, end) = (bins.start[b] as usize, bins.start[b + 1] as usize);
                    let level = frame.background[b];
                    for i in start..end {
                        if !masked[i] {
                            e[i] += table.correction[i] * level;
                        }
                    }
                }
                (k, e)
            },
        )
        .reduce(
            || (vec![0f64; n], vec![0f64; n]),
            |(mut a, mut b), (c, d)| {
                a.iter_mut().zip(c).for_each(|(x, y)| *x += y);
                b.iter_mut().zip(d).for_each(|(x, y)| *x += y);
                (a, b)
            },
        );
    let masked_any = store.frames.iter().any(|f| !f.masked.is_empty());
    let ratio: Vec<f64> = counts
        .iter()
        .zip(&expected)
        .map(|(&k, &e)| if e > 0. { k / e } else { f64::NAN })
        .collect();
    println!(
        "{}: {} frames, {n} entries, {} bins{}",
        input.display(),
        store.frames.len(),
        bins.len(),
        if masked_any {
            " (some frames mask entries: their counts are kept, so R is biased up there)"
        } else {
            ""
        }
    );
    println!();
    println!("| bin | |q| (Å⁻¹) | entries | mean R | sd R | Poisson sd | R by azimuth sector |");
    println!("|---|---|---|---|---|---|---|");
    let step = (bins.len() / 12).max(1);
    for b in (0..bins.len()).step_by(step) {
        let (start, end) = (bins.start[b] as usize, bins.start[b + 1] as usize);
        let r: Vec<f64> = ratio[start..end]
            .iter()
            .copied()
            .filter(|x| x.is_finite())
            .collect();
        if r.is_empty() {
            continue;
        }
        let mean = r.iter().sum::<f64>() / r.len() as f64;
        let sd = (r.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / r.len() as f64).sqrt();
        let poisson = (start..end)
            .filter(|&i| expected[i] > 0.)
            .map(|i| 1. / expected[i])
            .sum::<f64>()
            / r.len() as f64;
        let mut sum = vec![(0f64, 0f64); sectors];
        for i in start..end {
            if expected[i] > 0. {
                let q = table.q[i];
                let phi = q[1].atan2(q[0]) + std::f64::consts::PI;
                let s = ((phi / std::f64::consts::TAU * sectors as f64) as usize).min(sectors - 1);
                sum[s].0 += counts[i];
                sum[s].1 += expected[i];
            }
        }
        let by_sector: Vec<String> = sum
            .iter()
            .map(|&(k, e)| {
                if e > 0. {
                    format!("{:.3}", k / e)
                } else {
                    "–".into()
                }
            })
            .collect();
        println!(
            "| {b} | {:.4} | {} | {mean:.4} | {sd:.4} | {:.4} | {} |",
            table.q_len[start],
            r.len(),
            poisson.sqrt(),
            by_sector.join(" ")
        );
    }
    if let Some(path) = map {
        let [w, h] = table.image_size;
        let mut image = vec![f32::NAN; w * h];
        for (i, &p) in table.pixel.iter().enumerate() {
            image[p as usize] = ratio[i] as f32;
        }
        let bytes: Vec<u8> = image.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(&path, bytes).map_err(|e| e.to_string())?;
        println!("\nwrote {} ({w} × {h} f32)", path.display());
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("emc_background_ratio: {error}");
        std::process::exit(1);
    }
}
