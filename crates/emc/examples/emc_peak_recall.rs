//! Recall of DIALS' indexed spots among an EMC store's candidate peaks
//! (docs/quicken-emc-plan.md, packet 1).
//!
//!   emc_peak_recall [--radius PX] <frames.h5> <indexed.expt> <indexed.refl>
//!
//! For every reflection flagged indexed in `indexed.refl`, on the image its
//! experiment's scan names, whether a candidate peak's centroid lies within
//! `--radius` pixels (default 2) of the DIALS centroid. Reported overall and by
//! resolution shell, with the candidate peaks per indexed frame.

use std::collections::HashMap;
use std::path::PathBuf;

use quicken_emc::store::FrameStore;
use quicken_reflection::table::Column;

const INDEXED: u64 = 1 << 2;
const SHELLS: [f64; 5] = [6.0, 4.0, 3.0, 2.0, 0.0];

fn usage() -> ! {
    eprintln!("usage: emc_peak_recall [--radius PX] <frames.h5> <indexed.expt> <indexed.refl>");
    std::process::exit(2)
}

fn main() {
    if let Err(e) = run() {
        eprintln!("emc_peak_recall: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut radius = 2.0;
    let mut paths = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--radius" => {
                radius = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| usage())
            }
            s if s.starts_with('-') => usage(),
            _ => paths.push(PathBuf::from(a)),
        }
    }
    let [store_path, expt, refl] = &paths[..] else {
        usage()
    };
    let store = FrameStore::read(store_path)?;
    let by_image: HashMap<u32, usize> = store
        .frames
        .iter()
        .enumerate()
        .map(|(k, f)| (f.image, k))
        .collect();

    // Experiment → 0-based image.
    let json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(expt).map_err(|e| format!("{}: {e}", expt.display()))?,
    )
    .map_err(|e| format!("{}: {e}", expt.display()))?;
    let scans = json["scan"].as_array().ok_or("no scans")?;
    let image_of: Vec<u32> = json["experiment"]
        .as_array()
        .ok_or("no experiments")?
        .iter()
        .map(|e| {
            let s = &scans[e["scan"].as_u64().unwrap_or(0) as usize];
            s["image_range"][0].as_u64().unwrap_or(1) as u32 - 1
        })
        .collect();

    let tables = quicken_reflection::refl::read(refl).map_err(|e| e.to_string())?;
    let t = tables.first().ok_or("no reflection table")?;
    let (Some(Column::Int(id)), Some(Column::Vec3Double(xyz)), Some(Column::SizeT(flags))) =
        (t.get("id"), t.get("xyzobs.px.value"), t.get("flags"))
    else {
        return Err("indexed.refl lacks id, xyzobs.px.value or flags".into());
    };

    let w = store.table.image_size[0];
    let n_shells = SHELLS.len();
    let mut found = vec![0usize; n_shells + 1];
    let mut total = vec![0usize; n_shells + 1];
    let mut missing_frames = 0;
    let mut in_masked = 0;
    let mut frames_seen = std::collections::BTreeSet::new();
    for r in 0..t.nrows() {
        if flags[r] & INDEXED == 0 || id[r] < 0 {
            continue;
        }
        let image = image_of[id[r] as usize];
        let Some(&k) = by_image.get(&image) else {
            missing_frames += 1;
            continue;
        };
        frames_seen.insert(k);
        let [x, y, _] = xyz[r];
        let p = (y.floor() as usize) * w + x.floor() as usize;
        let d = match store.table.lookup.get(p) {
            Some(&i) if i != u32::MAX => 1.0 / store.table.q_len[i as usize],
            _ => f64::NAN,
        };
        let shell = if d.is_nan() {
            n_shells
        } else {
            SHELLS.iter().position(|&e| d >= e).unwrap_or(n_shells - 1)
        };
        let hit = store.frames[k]
            .peaks
            .iter()
            .any(|pk| (pk.xy[0] - x).hypot(pk.xy[1] - y) <= radius);
        total[shell] += 1;
        found[shell] += usize::from(hit);
        // Not found, but on a pixel of a cluster too large to be a peak.
        if !hit
            && let Some(&i) = store.table.lookup.get(p)
            && store.frames[k].masked.binary_search(&i).is_ok()
        {
            in_masked += 1;
        }
    }
    let peaks: Vec<usize> = frames_seen
        .iter()
        .map(|&k| store.frames[k].peaks.len())
        .collect();
    let all_peaks: usize = peaks.iter().sum();
    let (f, n): (usize, usize) = (found.iter().sum(), total.iter().sum());
    println!(
        "{} indexed reflections on {} frames ({missing_frames} on frames not in the store); radius {radius} px",
        n,
        frames_seen.len()
    );
    println!("recall: {f} / {n} = {:.3}", f as f64 / n.max(1) as f64);
    println!("not found, centroid pixel masked (large cluster or untrusted): {in_masked}");
    println!("| d (Å) | indexed spots | found | recall |");
    println!("|---|---|---|---|");
    for s in 0..=n_shells {
        let label = if s == n_shells {
            "masked".to_string()
        } else {
            let hi = if s == 0 {
                "∞".to_string()
            } else {
                format!("{}", SHELLS[s - 1])
            };
            format!("{hi}–{}", SHELLS[s])
        };
        if total[s] > 0 {
            println!(
                "| {label} | {} | {} | {:.3} |",
                total[s],
                found[s],
                found[s] as f64 / total[s] as f64
            );
        }
    }
    println!(
        "candidate peaks on these frames: {all_peaks} ({:.1} per frame; {:.2} per indexed spot)",
        all_peaks as f64 / peaks.len().max(1) as f64,
        all_peaks as f64 / n.max(1) as f64
    );
    Ok(())
}
