//! Fit background templates (`quicken_emc::template`) to a store's frames, compare them
//! on frames they were not fitted to, and save them for `quicken emc
//! background.template=`.
//!
//!   emc_background_template [--frames list.txt] [--prior 100] --out PREFIX <frames.h5>
//!
//! `--frames` keeps the frames whose 1-based images it lists (the blank frames, say).
//! Both forms are fitted to the even frames and scored by Pearson χ² per entry on the
//! odd ones, against the radial background; then both are refitted to all the frames
//! and written to PREFIX_multiplicative.h5 and PREFIX_affine.h5.

use quicken_emc::{
    store::FrameStore,
    template::{Form, Template},
};
use std::path::PathBuf;
use std::time::Instant;

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let (mut list, mut prior, mut out, mut input) = (None, 100., None, None);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--frames" => list = args.next().map(PathBuf::from),
            "--prior" => prior = args.next().and_then(|v| v.parse().ok()).ok_or("--prior")?,
            "--out" => out = args.next(),
            _ if !arg.starts_with("--") => input = Some(PathBuf::from(arg)),
            _ => return Err(format!("unknown option {arg}")),
        }
    }
    let (Some(out), Some(input)) = (out, input) else {
        return Err(
            "usage: emc_background_template [--frames list] --out PREFIX <frames.h5>".into(),
        );
    };
    let started = Instant::now();
    let mut store = FrameStore::read(&input)?;
    if let Some(list) = list {
        let keep: std::collections::BTreeSet<u32> = std::fs::read_to_string(&list)
            .map_err(|e| e.to_string())?
            .split_whitespace()
            .filter_map(|n| n.parse::<u32>().ok())
            .map(|n| n - 1)
            .collect();
        store.frames.retain(|f| keep.contains(&f.image));
    }
    store.frames.sort_by_key(|f| f.image);
    println!(
        "{}: {} frames, {} entries (read in {:.0} s)",
        input.display(),
        store.frames.len(),
        store.table.len(),
        started.elapsed().as_secs_f64()
    );
    let all = std::mem::take(&mut store.frames);
    let (even, odd): (Vec<_>, Vec<_>) = all
        .iter()
        .cloned()
        .enumerate()
        .partition(|(k, _)| k % 2 == 0);
    store.frames = even.into_iter().map(|(_, f)| f).collect();
    let forms = [Form::Multiplicative, Form::Affine];
    let fitted: Vec<Template> = forms
        .iter()
        .map(|&form| Template::fit(&store, form, prior))
        .collect();
    store.frames = odd.into_iter().map(|(_, f)| f).collect();
    println!();
    println!(
        "Fitted to {} even frames, scored on {} odd frames:",
        all.len().div_ceil(2),
        store.frames.len()
    );
    println!();
    println!("| background | Pearson χ² per entry |");
    println!("|---|---|");
    println!("| radial | {:.4} |", Template::chi_square(&store, None));
    for (form, template) in forms.iter().zip(&fitted) {
        println!(
            "| {form:?} | {:.4} |",
            Template::chi_square(&store, Some(template))
        );
    }
    store.frames = all;
    for form in forms {
        let template = Template::fit(&store, form, prior);
        let spread = |v: &[f32]| {
            let mean = v.iter().map(|&x| f64::from(x)).sum::<f64>() / v.len() as f64;
            let sd = (v
                .iter()
                .map(|&x| (f64::from(x) - mean).powi(2))
                .sum::<f64>()
                / v.len() as f64)
                .sqrt();
            (mean, sd)
        };
        let (s_mean, s_sd) = spread(&template.scale);
        let (a_mean, a_sd) = spread(&template.offset);
        let path = PathBuf::from(format!(
            "{out}_{}.h5",
            if form == Form::Affine {
                "affine"
            } else {
                "multiplicative"
            }
        ));
        template.write(&path, &store)?;
        println!(
            "{form:?} from all {} frames: scale {s_mean:.4} ± {s_sd:.4}, offset {a_mean:.4} ± {a_sd:.4} → {}",
            store.frames.len(),
            path.display()
        );
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("emc_background_template: {error}");
        std::process::exit(1);
    }
}
