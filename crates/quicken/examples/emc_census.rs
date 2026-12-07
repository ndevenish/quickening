//! The EMC feasibility census (docs/quicken-emc-plan.md, packet 0): masked photon
//! counts per frame by resolution shell.
//!
//!   emc_census [--nproc N] [--screen TABLE] [--shells D1,D2,...] <input> <out.csv> <out.json>
//!
//! `<input>` is an imported still sequence (`.expt`) or a Nexus file imported in memory.
//! For every frame, over the pixels usable in `find_spots`' sense (the file's pixel
//! mask, the panel's mask rectangles and the trusted range), and per resolution shell
//! at the pixel centre: the summed counts (photons; Eiger data are photon counts),
//! the non-zero pixels (EMC's sparse entries) and the pixels with ≥ 2 counts. The shell
//! edges (Å, descending, default `10,6,4,3,2.5,2,1.75,1.5,1.25`) bound shells from the
//! largest d on the detector to the smallest; pixels beyond the last edge fall in a
//! final open shell.
//!
//! `--screen` joins a `quicken screen` table (`output.table=`, Parquet or CSV) by image
//! number and copies its `n_spots`. The JSON holds the shells, their usable pixel counts
//! (M_pix by shell), the wavelength and the totals. External mask files are not read.
//!
//! Build with `pixi run build --release --example emc_census`.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use dx2rs::image::{ImageBuf, ImageSource, NexusImageSource, RawChunk};
use quicken_screen::Table;
use rayon::prelude::*;
use serde_json::json;

const DEFAULT_SHELLS: [f64; 9] = [10.0, 6.0, 4.0, 3.0, 2.5, 2.0, 1.75, 1.5, 1.25];
const MASKED: u8 = u8::MAX;

fn usage() -> ! {
    eprintln!(
        "usage: emc_census [--nproc N] [--screen TABLE] [--shells D1,D2,...] <input> <out.csv> <out.json>"
    );
    std::process::exit(2)
}

/// One frame's counts, per shell.
#[derive(Clone, Default)]
struct FrameCounts {
    photons: Vec<u64>,
    nonzero: Vec<u64>,
    multi: Vec<u64>,
    /// Usable by the static mask but outside the trusted range on this frame.
    untrusted: u64,
}

fn main() {
    if let Err(e) = run() {
        eprintln!("emc_census: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut threads = std::thread::available_parallelism().map_or(1, usize::from);
    let mut screen: Option<PathBuf> = None;
    let mut edges: Vec<f64> = DEFAULT_SHELLS.to_vec();
    let mut paths = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--nproc" => {
                threads = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| usage())
            }
            "--screen" => screen = Some(args.next().unwrap_or_else(|| usage()).into()),
            "--shells" => {
                edges = args
                    .next()
                    .unwrap_or_else(|| usage())
                    .split(',')
                    .map(|s| s.trim().parse::<f64>())
                    .collect::<Result<_, _>>()
                    .map_err(|e| format!("--shells: {e}"))?;
                if edges.windows(2).any(|w| w[0] <= w[1]) || edges.iter().any(|&d| d <= 0.0) {
                    return Err("--shells must be positive and descending".into());
                }
            }
            s if s.starts_with('-') => usage(),
            _ => paths.push(PathBuf::from(a)),
        }
    }
    let [input, out_csv, out_json] = &paths[..] else {
        usage()
    };
    let start = Instant::now();

    let list = if input
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("expt"))
    {
        dx2rs::serialize::read(input).map_err(|e| format!("{}: {e}", input.display()))?
    } else {
        dx2rs::format::open(input)
            .and_then(|f| f.experiments())
            .map_err(|e| format!("{}: {e}", input.display()))?
    };
    let [imageset] = &list.imagesets[..] else {
        return Err(format!("need one imageset, found {}", list.imagesets.len()));
    };
    let expt = list.experiments.first().ok_or("no experiments")?;
    let detector = &list.detectors[expt.detector.ok_or("experiment without a detector")?];
    let beam = &list.beams[expt.beam.ok_or("experiment without a beam")?];
    let [panel] = &detector.panels[..] else {
        return Err("single-panel detectors only".into());
    };
    let path = Path::new(&imageset.template);
    let source = NexusImageSource::open(path).map_err(|e| e.to_string())?;
    let (h, w) = source.shape();
    if panel.image_size != [w, h] {
        return Err(format!("panel {:?} vs images {w}×{h}", panel.image_size));
    }
    let frames: Vec<usize> = match &imageset.single_file_indices {
        Some(ix) => ix.clone(),
        None => (0..source.n_images()).collect(),
    };
    let nx = dx2rs::format::nxmx::Nxmx::open(path).map_err(|e| e.to_string())?;
    let pixel_mask = nx
        .static_mask()
        .map_err(|e| e.to_string())?
        .and_then(|mut m| (!m.is_empty()).then(|| m.swap_remove(0)))
        .filter(|m| m.len() == w * h);
    let static_mask = panel.static_mask(pixel_mask)?;

    // Shell of each pixel (MASKED where the static mask excludes it).
    let s0 = beam.s0();
    let n_shells = edges.len() + 1;
    let shell_of = |d: f64| edges.iter().take_while(|&&e| d < e).count() as u8;
    let mut shell = vec![MASKED; w * h];
    let mut usable = vec![0u64; n_shells];
    let (mut d_max, mut d_min) = (0f64, f64::INFINITY);
    shell
        .par_chunks_mut(w)
        .enumerate()
        .map(|(y, row)| {
            let (mut lo, mut hi) = (f64::INFINITY, 0f64);
            for (x, s) in row.iter_mut().enumerate() {
                if static_mask.as_ref().is_some_and(|m| !m[y * w + x]) {
                    continue;
                }
                let d = panel.resolution_at_pixel(s0, [x as f64 + 0.5, y as f64 + 0.5]);
                lo = lo.min(d);
                hi = hi.max(d);
                *s = shell_of(d);
            }
            (lo, hi)
        })
        .collect::<Vec<_>>()
        .into_iter()
        .for_each(|(lo, hi)| {
            d_min = d_min.min(lo);
            d_max = d_max.max(hi);
        });
    for &s in &shell {
        if s != MASKED {
            usable[s as usize] += 1;
        }
    }

    // Read on one thread (all HDF5 calls), decode and count on the pool.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| e.to_string())?;
    let map = source.value_map();
    let trusted = (panel.trusted_range[0], panel.trusted_range[1]);
    let (tx, rx) = crossbeam_channel::bounded::<(usize, RawChunk)>(2 * threads);
    let mut counts = vec![FrameCounts::default(); frames.len()];
    let mut error = None;
    std::thread::scope(|s| {
        let reader = s.spawn(|| -> Result<(), String> {
            for (k, &f) in frames.iter().enumerate() {
                let mut raw = RawChunk::default();
                source.read_raw(f, &mut raw).map_err(|e| e.to_string())?;
                if tx.send((k, raw)).is_err() {
                    break;
                }
            }
            drop(tx);
            Ok(())
        });
        let results: Vec<(usize, Result<FrameCounts, String>)> = pool.install(|| {
            rx.into_iter()
                .par_bridge()
                .map_init(
                    || ImageBuf::U16(Vec::new()),
                    |buf, (k, raw)| {
                        let r = source
                            .decode_into(&raw, buf)
                            .map_err(|e| e.to_string())
                            .map(|()| count_frame(buf, &shell, n_shells, map, trusted));
                        (k, r)
                    },
                )
                .collect()
        });
        for (k, r) in results {
            match r {
                Ok(c) => counts[k] = c,
                Err(e) => {
                    error.get_or_insert(e);
                }
            }
        }
        if let Err(e) = reader.join().expect("reader thread") {
            error.get_or_insert(e);
        }
    });
    if let Some(e) = error {
        return Err(e);
    }

    // The screen table's n_spots by image number.
    let n_spots: Option<Vec<f64>> = match &screen {
        Some(p) => {
            let t = Table::read(p)?;
            let images = t.column("image").ok_or("screen table without 'image'")?;
            let spots = t
                .column("n_spots")
                .ok_or("screen table without 'n_spots'")?;
            let by_image: std::collections::HashMap<u32, f64> = images
                .iter()
                .zip(spots)
                .map(|(&i, &n)| (i as u32, n))
                .collect();
            Some(
                frames
                    .iter()
                    .map(|&f| by_image.get(&(f as u32 + 1)).copied().unwrap_or(f64::NAN))
                    .collect(),
            )
        }
        None => None,
    };

    let label = |s: usize| {
        let hi = if s == 0 { f64::INFINITY } else { edges[s - 1] };
        let lo = edges.get(s).copied().unwrap_or(0.0);
        (hi, lo)
    };
    let mut out = std::io::BufWriter::new(
        std::fs::File::create(out_csv).map_err(|e| format!("{}: {e}", out_csv.display()))?,
    );
    let mut header = vec!["image".to_string()];
    if n_spots.is_some() {
        header.push("n_spots".into());
    }
    header.push("untrusted".into());
    for kind in ["photons", "nonzero", "multi"] {
        for s in 0..n_shells {
            header.push(format!("{kind}_{s}"));
        }
    }
    let io = |e: std::io::Error| e.to_string();
    writeln!(out, "{}", header.join(",")).map_err(io)?;
    for (k, c) in counts.iter().enumerate() {
        let mut row = vec![(frames[k] + 1).to_string()];
        if let Some(n) = &n_spots {
            row.push(format!("{}", n[k]));
        }
        row.push(c.untrusted.to_string());
        for v in [&c.photons, &c.nonzero, &c.multi] {
            row.extend(v.iter().map(u64::to_string));
        }
        writeln!(out, "{}", row.join(",")).map_err(io)?;
    }
    out.flush().map_err(io)?;

    let total = |f: fn(&FrameCounts) -> &Vec<u64>| -> Vec<u64> {
        (0..n_shells)
            .map(|s| counts.iter().map(|c| f(c)[s]).sum())
            .collect()
    };
    let shells: Vec<_> = (0..n_shells)
        .map(|s| {
            let (hi, lo) = label(s);
            json!({
                "d_max": if hi.is_finite() { json!(hi) } else { json!(null) },
                "d_min": lo,
                "usable_pixels": usable[s],
            })
        })
        .collect();
    let meta = json!({
        "input": input.display().to_string(),
        "data": path.display().to_string(),
        "frames": frames.len(),
        "image_size": [w, h],
        "wavelength": beam.wavelength,
        "trusted_range": [trusted.0, trusted.1],
        "detector_d_max": d_max,
        "detector_d_min": d_min,
        "usable_pixels": usable.iter().sum::<u64>(),
        "shells": shells,
        "total_photons": total(|c| &c.photons),
        "total_nonzero": total(|c| &c.nonzero),
        "total_multi": total(|c| &c.multi),
        "screen": screen.as_ref().map(|p| p.display().to_string()),
        "wall_s": start.elapsed().as_secs_f64(),
        "threads": threads,
    });
    std::fs::write(
        out_json,
        serde_json::to_string_pretty(&meta).map_err(|e| e.to_string())? + "\n",
    )
    .map_err(|e| format!("{}: {e}", out_json.display()))?;
    eprintln!(
        "{} frames in {:.1} s",
        frames.len(),
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn count_frame(
    buf: &ImageBuf,
    shell: &[u8],
    n_shells: usize,
    map: dx2rs::image::ValueMap,
    trusted: (f64, f64),
) -> FrameCounts {
    let mut c = FrameCounts {
        photons: vec![0; n_shells],
        nonzero: vec![0; n_shells],
        multi: vec![0; n_shells],
        untrusted: 0,
    };
    for (i, &s) in shell.iter().enumerate() {
        if s == MASKED {
            continue;
        }
        let v = map.value(buf.get(i));
        let vf = f64::from(v);
        if vf < trusted.0 || vf > trusted.1 {
            c.untrusted += 1;
            continue;
        }
        if v > 0 {
            let s = s as usize;
            c.photons[s] += v as u64;
            c.nonzero[s] += 1;
            c.multi[s] += u64::from(v >= 2);
        }
    }
    c
}
