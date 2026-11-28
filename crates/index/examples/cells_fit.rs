//! Fit candidate cells to a spot pool dumped by `screen` (`QUICKEN_CELLS_DUMP=pool.bin`),
//! for developing the model without re-screening:
//!
//!     cargo run --release -p quicken-index --example cells_fit -- pool.bin \
//!         "CcP: 51.7 76.6 107.4 90 90 90 P212121" "hewl: 77.4 77.4 37.5 90 90 90 P43212"
//!
//! `--profile` also prints each candidate's log posterior over the scale (offset 0,
//! w 0.5, σ at its start). `--search N` sets the search frames (default 1000);
//! `--d-max`, `--d-min` (Å) narrow the window, `--sigma M` multiplies the start σ.
//! `--decoys N` also fits N decoys of each candidate at its beam offset (`--free`:
//! with the offset fitted too) and prints the margin over the best one.

use quicken_index::cell::Candidate;
use quicken_index::powder::{self, Background, Model, Params, Pool};

fn main() -> Result<(), String> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let profile = args.iter().any(|a| a == "--profile");
    let free = args.iter().any(|a| a == "--free");
    args.retain(|a| a != "--profile" && a != "--free");
    let mut search = 1000;
    if let Some(i) = args.iter().position(|a| a == "--search") {
        search = args
            .get(i + 1)
            .and_then(|v| v.parse().ok())
            .ok_or("--search N")?;
        args.drain(i..i + 2);
    }
    let mut opt = |name: &str| -> Option<f64> {
        let i = args.iter().position(|a| a == name)?;
        let v = args.get(i + 1)?.parse().ok();
        args.drain(i..i + 2);
        v
    };
    let d_max = opt("--d-max");
    let d_min = opt("--d-min");
    let sigma_mult = opt("--sigma");
    let scale_sigma = opt("--scale-sigma");
    let n_decoys = opt("--decoys").map_or(0, |v| v as usize);
    let (path, cands) = args
        .split_first()
        .ok_or("usage: cells_fit pool.bin CANDIDATE...")?;
    let (mut pool, mut settings) =
        Pool::read(std::path::Path::new(path)).map_err(|e| e.to_string())?;
    if let Some(d) = d_max {
        settings.q_min = 1.0 / d;
    }
    if let Some(d) = d_min {
        settings.q_max = 1.0 / d;
    }
    if let Some(v) = scale_sigma {
        settings.scale_sigma = v;
    }
    if let Some(m) = sigma_mult {
        settings.sigma_q *= m;
    }
    for f in &mut pool.frames {
        f.retain(|s| settings.keeps(f64::from(s.q)));
    }
    println!(
        "{} frames, {} spots, q {:.4}–{:.4}, σ_q {:.2e}",
        pool.frames.len(),
        pool.n_spots(),
        settings.q_min,
        settings.q_max,
        settings.sigma_q
    );
    let candidates = cands
        .iter()
        .enumerate()
        .map(|(i, c)| Candidate::parse(c, &format!("cell {}", i + 1)))
        .collect::<Result<Vec<_>, _>>()?;
    let bg = Background::new(&pool, &settings);
    let mut fits = Vec::new();
    for c in &candidates {
        let m = Model::new(c, &settings, &bg);
        if profile {
            for k in -30..=30 {
                let scale = 1.0 + 0.001 * f64::from(k);
                let p = Params {
                    dx: 0.0,
                    dy: 0.0,
                    scale,
                    w: 0.5,
                    sigma: settings.sigma_q,
                };
                println!(
                    "  {} scale {scale:.3}: {:.1}",
                    c.name,
                    m.objective(&pool, &p)
                );
            }
        }
        let t = std::time::Instant::now();
        let f = m.fit(&pool, search);
        let p = f.params;
        println!(
            "{:<8} ln LR {:9.1}  offset {:+.2},{:+.2}  scale {:.4}  w {:.2}  σ {:.2e}  ({:.1} s)",
            c.name,
            f.llr,
            p.dx,
            p.dy,
            p.scale,
            p.w,
            p.sigma,
            t.elapsed().as_secs_f64()
        );
        if n_decoys > 0 {
            let t = std::time::Instant::now();
            let mut ds: Vec<(String, powder::Fit)> =
                powder::decoys(c, n_decoys, settings.scale_sigma)
                    .iter()
                    .map(|d| {
                        let dm = Model::new(d, &settings, &bg);
                        let df = if free {
                            dm.fit(&pool, search)
                        } else {
                            dm.fit_at(&pool, search, p.dx, p.dy)
                        };
                        let cp = d.cell.params;
                        (
                            format!(
                                "{:.1} {:.1} {:.1} {:.1} {:.1} {:.1} scale {:.4} w {:.2}",
                                cp[0],
                                cp[1],
                                cp[2],
                                cp[3],
                                cp[4],
                                cp[5],
                                df.params.scale,
                                df.params.w
                            ),
                            df,
                        )
                    })
                    .collect();
            ds.sort_by(|a, b| (b.1.llr + b.1.log_prior).total_cmp(&(a.1.llr + a.1.log_prior)));
            for (name, df) in &ds {
                println!("    decoy ln LR {:9.1}  {name}", df.llr);
            }
            let (d, low) = powder::margin(&f, &ds[0].1, 1000);
            println!(
                "    {} over its best decoy: {d:.1} (bootstrap 5% {low:.1}; {:.1} s)",
                c.name,
                t.elapsed().as_secs_f64()
            );
        }
        fits.push(f);
    }
    let cmp = powder::compare(&fits.iter().collect::<Vec<_>>(), 1000);
    println!(
        "best {} (ln B {:.1}, bootstrap 5% {:.1})",
        candidates[cmp.order[0]].name, cmp.delta, cmp.delta_low
    );
    Ok(())
}
