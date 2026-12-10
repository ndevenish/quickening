//! Extract a still sequence into an EMC frame store (docs/quicken-emc-plan.md,
//! packet 1).
//!
//!   emc_extract [--nproc N] [--d-min D] [--d-max D] [--bins N] [--peak-max N]
//!               [--images A-B | --frames list.txt]
//!               <input.expt|nxs> <out.h5>
//!
//! `--images` takes 0-based images; `--frames` the 1-based images listed in a file
//! (whitespace separated), as `quicken emc frames=` lists them.
//!
//! Prints a summary: frames, entries and photons per frame, background iterations,
//! candidate peaks and masked clusters.

use std::path::PathBuf;
use std::time::Instant;

use quicken_emc::extract::{ExtractParams, extract, load_experiments};

fn usage() -> ! {
    eprintln!(
        "usage: emc_extract [--nproc N] [--d-min D] [--d-max D] [--bins N] [--peak-max N] [--images A-B | --frames list.txt] <input> <out.h5>"
    );
    std::process::exit(2)
}

fn main() {
    if let Err(e) = run() {
        eprintln!("emc_extract: {e}");
        std::process::exit(1);
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn run() -> Result<(), String> {
    let mut params = ExtractParams::default();
    let mut paths = Vec::new();
    let mut args = std::env::args().skip(1);
    let num =
        |v: Option<String>| -> f64 { v.and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()) };
    while let Some(a) = args.next() {
        match a.as_str() {
            "--nproc" => params.threads = num(args.next()) as usize,
            "--d-min" => params.d_min = Some(num(args.next())),
            "--d-max" => params.d_max = Some(num(args.next())),
            "--peak-max" => params.peaks.max_pixels = num(args.next()) as usize,
            "--bins" => params.background_bins = num(args.next()) as usize,
            "--images" => {
                let s = args.next().unwrap_or_else(|| usage());
                let (a, b) = s.split_once('-').unwrap_or((&s, &s));
                let (a, b): (usize, usize) = (
                    a.parse().unwrap_or_else(|_| usage()),
                    b.parse().unwrap_or_else(|_| usage()),
                );
                params.images = Some((a..=b).collect());
            }
            "--frames" => {
                let path = args.next().unwrap_or_else(|| usage());
                let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
                let mut images = text
                    .split_whitespace()
                    .map(|v| match v.parse::<usize>() {
                        Ok(i) if i >= 1 => Ok(i - 1),
                        _ => Err(format!("{path}: {v} is not a 1-based image")),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                images.sort_unstable();
                images.dedup();
                params.images = Some(images);
            }
            s if s.starts_with('-') => usage(),
            _ => paths.push(PathBuf::from(a)),
        }
    }
    let [input, output] = &paths[..] else { usage() };
    let start = Instant::now();
    let list = load_experiments(input)?;
    let store = extract(&list, &input.display().to_string(), &params)?;
    let t_extract = start.elapsed().as_secs_f64();
    store.write(output)?;
    let fr = &store.frames;
    let n = fr.len().max(1) as f64;
    let entries: Vec<f64> = fr.iter().map(|f| f.entries() as f64).collect();
    let photons: Vec<f64> = fr.iter().map(|f| f.photons() as f64).collect();
    let peaks: Vec<f64> = fr.iter().map(|f| f.peaks.len() as f64).collect();
    let iters: Vec<f64> = fr
        .iter()
        .map(|f| f64::from(f.background_iterations))
        .collect();
    let masked: Vec<f64> = fr.iter().map(|f| f.masked.len() as f64).collect();
    println!(
        "{} frames, table {} pixels, {} background bins, extracted in {t_extract:.1} s, written in {:.1} s",
        fr.len(),
        store.table.len(),
        store.bins.len(),
        start.elapsed().as_secs_f64() - t_extract
    );
    println!(
        "per frame (median / mean): entries {:.0} / {:.0}, photons {:.0} / {:.0}, peaks {:.0} / {:.1}, masked {:.0} / {:.1}, background iterations {:.0} / {:.2} (max {:.0})",
        median(entries.clone()),
        entries.iter().sum::<f64>() / n,
        median(photons.clone()),
        photons.iter().sum::<f64>() / n,
        median(peaks.clone()),
        peaks.iter().sum::<f64>() / n,
        median(masked.clone()),
        masked.iter().sum::<f64>() / n,
        median(iters.clone()),
        iters.iter().sum::<f64>() / n,
        iters.iter().copied().fold(0.0, f64::max),
    );
    Ok(())
}
