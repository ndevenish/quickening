//! Candidate orientations on real frames, against DIALS' orientations
//! (docs/quicken-emc-plan.md, packet 2).
//!
//!   emc_candidates --cell a,b,c,al,be,ga --space-group SG [--n 70] [--r-p 0.005,...]
//!                  [--min-matches 3] [--kappa K] [--false-rate F] [--d-peaks 4]
//!                  [--refine] [--screen TABLE]
//!                  <frames.h5> <indexed.expt>
//!
//! Samples the Laue group's fundamental zone at order n, matches every frame's
//! candidate peaks (d ≥ d-peaks) against the lattice, and for each r_p reports:
//! - on the frames `indexed.expt` indexes, the fraction whose DIALS orientation
//!   (modulo the Laue group; any lattice of the frame) lies within δθ (and 2δθ) of a
//!   candidate, and the fraction with any candidate;
//! - candidates per frame, on indexed and on the other frames, and with `--screen`
//!   (a `quicken screen` table) the other frames' fraction with any candidate by class:
//!   hit (≥ 30 spots), weak (1–29) and blank (0);
//! - the peaks that match at DIALS' own orientation (the r_p needed without sampling);
//! - the match count each frame needed (with `--false-rate`, set per frame from the
//!   chance-match rate) and the expected chance matches μ.
//!
//! `--kappa K` widens each peak's radius by K·δθ·|q|. `--refine` tries a
//! local fit for near-threshold samples. With `--false-rate`, refinement calibrates
//! against scrambled peaks. The table reports the initial Poisson threshold.
//!
//! `--diagnose` lists the indexed frames with candidates but none within δθ of
//! DIALS' orientation: the threshold and the chance candidates expected there, the
//! best candidate's matches, how many candidates lie within 2δθ of it (a real lattice
//! gives a cluster of neighbouring samples), its angle to DIALS' orientation, and the
//! matches at DIALS' own orientation; then, for both, the most matches over 20 000
//! random rotations within δθ of it (local refinement: a real lattice gains matches,
//! a chance coincidence barely does), and the chance probability of that many.

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use quicken_emc::candidates::{CandidateParams, Matcher};
use quicken_emc::quaternion::{Quat, angle, from_matrix, mul, transpose};
use quicken_emc::sampling::{Sampling, delta_theta};
use quicken_emc::store::FrameStore;
use quicken_emc::symmetry::{b_matrix, laue_rotations};
use quicken_index::crystal::Crystal;
use quicken_index::symmetry::SpaceGroup;
use rayon::prelude::*;

fn usage() -> ! {
    eprintln!(
        "usage: emc_candidates --cell a,b,c,al,be,ga --space-group SG [--n 70] [--r-p R,...] [--min-matches 3] [--kappa K] [--false-rate F] [--d-peaks 4] [--refine] [--screen TABLE] <frames.h5> <indexed.expt>"
    );
    std::process::exit(2)
}

fn main() {
    if let Err(e) = run() {
        eprintln!("emc_candidates: {e}");
        std::process::exit(1);
    }
}

fn percentile(v: &mut [f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * p).round() as usize]
}

fn run() -> Result<(), String> {
    let mut cell: Option<[f64; 6]> = None;
    let mut sg_name: Option<String> = None;
    let mut n = 70;
    let mut r_ps = vec![0.002, 0.003, 0.005, 0.008];
    let mut min_matches = 3;
    let mut d_peaks = 4.0;
    let mut screen: Option<PathBuf> = None;
    let mut diagnose = false;
    let mut refine = false;
    let mut kappa = 0.0;
    let mut false_rate = None;
    let mut paths = Vec::new();
    let mut args = std::env::args().skip(1);
    let floats = |s: Option<String>| -> Vec<f64> {
        s.unwrap_or_else(|| usage())
            .split(',')
            .map(|v| v.trim().parse().unwrap_or_else(|_| usage()))
            .collect()
    };
    while let Some(a) = args.next() {
        match a.as_str() {
            "--cell" => cell = floats(args.next()).try_into().ok(),
            "--space-group" => sg_name = args.next(),
            "--n" => n = floats(args.next())[0] as u32,
            "--r-p" => r_ps = floats(args.next()),
            "--min-matches" => min_matches = floats(args.next())[0] as usize,
            "--kappa" => kappa = floats(args.next())[0],
            "--false-rate" => false_rate = Some(floats(args.next())[0]),
            "--d-peaks" => d_peaks = floats(args.next())[0],
            "--diagnose" => diagnose = true,
            "--refine" => refine = true,
            "--screen" => screen = Some(args.next().unwrap_or_else(|| usage()).into()),
            s if s.starts_with('-') => usage(),
            _ => paths.push(PathBuf::from(a)),
        }
    }
    let (Some(cell), Some(sg_name)) = (cell, sg_name) else {
        usage()
    };
    let [store_path, expt] = &paths[..] else {
        usage()
    };
    let sg = SpaceGroup::from_name(&sg_name)?;
    let b = b_matrix(cell)?;
    let g = laue_rotations(&sg, &b)?;
    let start = Instant::now();
    let zone = Sampling::zone(n, &g);
    let dtheta = delta_theta(n);
    println!(
        "{sg_name}, |G| = {}, n = {n}: {} zone samples (exact for a subgroup of order {}), δθ = {:.2} mrad, sampled in {:.1} s",
        g.len(),
        zone.len(),
        zone.exact_order,
        dtheta * 1e3,
        start.elapsed().as_secs_f64()
    );
    let store = FrameStore::read(store_path)?;

    // DIALS orientations by 0-based image.
    let json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(expt).map_err(|e| format!("{}: {e}", expt.display()))?,
    )
    .map_err(|e| format!("{}: {e}", expt.display()))?;
    let scans = json["scan"].as_array().ok_or("no scans")?;
    let crystals = json["crystal"].as_array().ok_or("no crystals")?;
    let vec3 = |v: &serde_json::Value| -> Result<[f64; 3], String> {
        let a: Vec<f64> = v
            .as_array()
            .ok_or("bad vector")?
            .iter()
            .map(|x| x.as_f64().ok_or("bad number"))
            .collect::<Result<_, _>>()?;
        a.try_into().map_err(|_| "bad vector".to_string())
    };
    let mut dials: HashMap<u32, Vec<Quat>> = HashMap::new();
    for e in json["experiment"].as_array().ok_or("no experiments")? {
        let s = &scans[e["scan"].as_u64().ok_or("experiment without scan")? as usize];
        let image = s["image_range"][0].as_u64().ok_or("bad scan")? as u32 - 1;
        let c = &crystals[e["crystal"].as_u64().ok_or("experiment without crystal")? as usize];
        let cr = Crystal::new(
            vec3(&c["real_space_a"])?,
            vec3(&c["real_space_b"])?,
            vec3(&c["real_space_c"])?,
        );
        // A = U·B, R (lab → crystal) = Uᵀ.
        dials
            .entry(image)
            .or_default()
            .push(from_matrix(&transpose(&cr.u_matrix())));
    }

    let peaks: Vec<Vec<[f64; 3]>> = store
        .frames
        .iter()
        .map(|f| {
            let q: Vec<[f64; 3]> = f.peaks.iter().map(|p| p.q).collect();
            Matcher::usable_peaks(&q, d_peaks)
        })
        .collect();
    let indexed: Vec<Option<&Vec<Quat>>> =
        store.frames.iter().map(|f| dials.get(&f.image)).collect();
    let n_indexed = indexed.iter().filter(|i| i.is_some()).count();
    let mut np: Vec<f64> = peaks.iter().map(|p| p.len() as f64).collect();
    println!(
        "{} frames ({n_indexed} indexed by DIALS); peaks with d ≥ {d_peaks} Å per frame: median {:.0}, p90 {:.0}",
        store.frames.len(),
        percentile(&mut np.clone(), 0.5),
        percentile(&mut np, 0.9)
    );
    // screen's n_spots by 0-based image.
    let n_spots: Option<HashMap<u32, f64>> = match &screen {
        Some(p) => {
            let t = quicken_screen::Table::read(p)?;
            let images = t.column("image").ok_or("screen table without 'image'")?;
            let spots = t
                .column("n_spots")
                .ok_or("screen table without 'n_spots'")?;
            Some(
                images
                    .iter()
                    .zip(spots)
                    .map(|(&i, &n)| (i as u32 - 1, n))
                    .collect(),
            )
        }
        None => None,
    };
    let class = |k: usize| -> usize {
        let n = n_spots
            .as_ref()
            .and_then(|m| m.get(&store.frames[k].image).copied())
            .unwrap_or(f64::NAN);
        if n >= 30.0 {
            0
        } else if n >= 1.0 {
            1
        } else {
            2
        }
    };
    let modg = |a: Quat, b: Quat| {
        g.iter()
            .map(|&gg| angle(mul(gg, a), b))
            .fold(f64::MAX, f64::min)
    };
    // DIALS' orientation against the nearest zone sample: ≤ δθ if the conventions agree.
    let index = quicken_emc::sampling::NearestIndex::new(&zone);
    let mut nearest: Vec<f64> = dials
        .values()
        .flatten()
        .filter_map(|&q| index.nearest(q).map(|r| r.1))
        .collect();
    println!(
        "DIALS orientations to the nearest sample: max {:.2} mrad (δθ {:.2})",
        percentile(&mut nearest, 1.0) * 1e3,
        dtheta * 1e3
    );

    let matcher = Matcher::new(&zone, b, &sg)?;
    println!(
        "| r_p (Å⁻¹) | initial matches needed, median (p90); μ median | indexed: DIALS within δθ of a candidate | within 2δθ | with any candidate | candidates per indexed frame, median (p90) | other frames with any candidate | candidates per other frame with any, median (p90) | peaks matching at DIALS' orientation, median | time (s) |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|");
    for &r_p in &r_ps {
        let t0 = Instant::now();
        let params = CandidateParams {
            d_min: d_peaks,
            r_p,
            kappa,
            min_matches,
            false_rate,
            refine,
        };
        let (mut need, mut mu): (Vec<f64>, Vec<f64>) = peaks
            .iter()
            .map(|p| {
                let (k, m) = matcher.threshold(p, &params);
                (k as f64, m)
            })
            .unzip();
        // Per frame: candidates, best angle to a DIALS orientation (indexed frames).
        let results: Vec<(usize, f64)> = (0..store.frames.len())
            .into_par_iter()
            .map(|k| {
                let mut count = 0;
                let mut best = f64::INFINITY;
                matcher.for_each_candidate(&peaks[k], &params, |j, _| {
                    count += 1;
                    if let Some(ds) = indexed[k] {
                        let q = zone.quats[j as usize];
                        for &d in ds {
                            best = best.min(modg(q, d));
                        }
                    }
                });
                (count, best)
            })
            .collect();
        // Peaks matching at the DIALS orientation itself (no sampling error).
        let mut own: Vec<f64> = (0..store.frames.len())
            .into_par_iter()
            .filter_map(|k| {
                let ds = indexed[k]?;
                let own = Sampling {
                    n,
                    group: vec![quicken_emc::quaternion::IDENTITY],
                    align: quicken_emc::quaternion::IDENTITY,
                    exact_order: 1,
                    quats: ds.clone(),
                    weights: vec![1.0 / ds.len() as f64; ds.len()],
                    zone_fraction: 1.0,
                };
                let m = Matcher::new(&own, b, &sg).ok()?;
                let mut best = 0;
                m.for_each_candidate(
                    &peaks[k],
                    &CandidateParams {
                        min_matches: 1,
                        kappa: 0.0,
                        false_rate: None,
                        refine: false,
                        ..params
                    },
                    |_, c| best = best.max(c),
                );
                Some(best as f64)
            })
            .collect();
        let (mut within, mut within2, mut any) = (0, 0, 0);
        let mut c_idx = Vec::new();
        let mut c_other = Vec::new();
        let mut other_any = 0;
        let mut by_class = [(0usize, 0usize); 3];
        for (k, &(count, best)) in results.iter().enumerate() {
            if indexed[k].is_some() {
                within += usize::from(best <= dtheta);
                within2 += usize::from(best <= 2.0 * dtheta);
                any += usize::from(count > 0);
                c_idx.push(count as f64);
            } else {
                let c = &mut by_class[class(k)];
                c.0 += usize::from(count > 0);
                c.1 += 1;
                if count > 0 {
                    other_any += 1;
                    c_other.push(count as f64);
                }
            }
        }
        let n_other = store.frames.len() - n_indexed;
        let f = |x: usize, n: usize| x as f64 / n.max(1) as f64;
        println!(
            "| {r_p} | {:.0} ({:.0}); {:.2} | {:.3} | {:.3} | {:.3} | {:.0} ({:.0}) | {:.3} | {:.0} ({:.0}) | {:.0} | {:.1} |",
            percentile(&mut need.clone(), 0.5),
            percentile(&mut need, 0.9),
            percentile(&mut mu, 0.5),
            f(within, n_indexed),
            f(within2, n_indexed),
            f(any, n_indexed),
            percentile(&mut c_idx.clone(), 0.5),
            percentile(&mut c_idx, 0.9),
            f(other_any, n_other),
            percentile(&mut c_other.clone(), 0.5),
            percentile(&mut c_other, 0.9),
            percentile(&mut own, 0.5),
            t0.elapsed().as_secs_f64()
        );
        if n_spots.is_some() {
            let [h, w, b] = by_class.map(|(a, n)| format!("{a}/{n}"));
            println!("|   | other frames with any candidate: hit {h}, weak {w}, blank {b} |");
        }
        if diagnose {
            println!(
                "| image | peaks | needed (μ) | chance candidates expected | candidates | best matches | candidates within 2δθ of the best | best to DIALS (mrad) | matches at DIALS' orientation | best, refined | DIALS, refined |"
            );
            println!("|---|---|---|---|---|---|---|---|---|---|---|");
            for (k, &(count, best)) in results.iter().enumerate() {
                let Some(ds) = indexed[k] else { continue };
                if count == 0 || best <= dtheta {
                    continue;
                }
                let mut cands: Vec<(u32, usize)> = Vec::new();
                matcher.for_each_candidate(&peaks[k], &params, |j, m| cands.push((j, m)));
                let (need, mu) = matcher.threshold(&peaks[k], &params);
                let &(jb, mb) = cands.iter().max_by_key(|c| c.1).expect("candidates");
                let qb = zone.quats[jb as usize];
                let cluster = cands
                    .iter()
                    .filter(|c| modg(zone.quats[c.0 as usize], qb) <= 2.0 * dtheta)
                    .count();
                let to_dials = ds.iter().map(|&d| modg(qb, d)).fold(f64::MAX, f64::min);
                // Matches at DIALS' orientation, with the same radii.
                let own = Sampling {
                    n,
                    group: vec![quicken_emc::quaternion::IDENTITY],
                    align: quicken_emc::quaternion::IDENTITY,
                    exact_order: 1,
                    quats: ds.clone(),
                    weights: vec![1.0 / ds.len() as f64; ds.len()],
                    zone_fraction: 1.0,
                };
                // Most matches within δθ of an orientation, with the same radii.
                let refine = |q0: Quat| -> Result<usize, String> {
                    let mut rng = quicken_emc::rng::Rng::new(u64::from(store.frames[k].image));
                    let mut quats = vec![q0];
                    while quats.len() < 20_000 {
                        let r = rng.quaternion();
                        let (axis, _) = quicken_emc::quaternion::axis_angle(r);
                        let theta = dtheta * rng.uniform().cbrt();
                        quats.push(mul(
                            quicken_emc::quaternion::from_axis_angle(axis, theta),
                            q0,
                        ));
                    }
                    let local = Sampling {
                        n,
                        group: vec![quicken_emc::quaternion::IDENTITY],
                        align: quicken_emc::quaternion::IDENTITY,
                        exact_order: 1,
                        weights: vec![1.0 / quats.len() as f64; quats.len()],
                        quats,
                        zone_fraction: 1.0,
                    };
                    let lm = Matcher::new(&local, b, &sg)?;
                    let mut best = 0;
                    lm.for_each_candidate(
                        &peaks[k],
                        &CandidateParams {
                            min_matches: 1,
                            false_rate: None,
                            refine: false,
                            ..params
                        },
                        |_, c| best = best.max(c),
                    );
                    Ok(best)
                };
                let rb = refine(qb)?;
                let rd = ds
                    .iter()
                    .map(|&d| refine(d))
                    .collect::<Result<Vec<_>, _>>()?;
                let rd = rd.into_iter().max().unwrap_or(0);
                // Chance of that many among the zone and the local trials.
                let p_of = |c: usize| chance(zone.len() * 20_000, c, mu);
                let m = Matcher::new(&own, b, &sg)?;
                let mut at_dials = 0;
                m.for_each_candidate(
                    &peaks[k],
                    &CandidateParams {
                        min_matches: 1,
                        false_rate: None,
                        refine: false,
                        ..params
                    },
                    |_, c| at_dials = at_dials.max(c),
                );
                let expected = chance(zone.len(), need, mu);
                println!(
                    "| {} | {} | {need} ({mu:.2}) | {expected:.1} | {} | {mb} | {cluster} | {:.0} | {at_dials} | {rb} (chance {:.0e}) | {rd} (chance {:.0e}) |",
                    store.frames[k].image + 1,
                    peaks[k].len(),
                    cands.len(),
                    to_dials * 1e3,
                    p_of(rb),
                    p_of(rd)
                );
            }
        }
    }
    Ok(())
}

/// Chance candidates expected: M · P(X ≥ need), X ~ Poisson(μ).
fn chance(m: usize, need: usize, mu: f64) -> f64 {
    let mut term = (-mu).exp();
    let mut cdf = 0.0;
    for k in 0..need {
        cdf += term;
        term *= mu / (k + 1) as f64;
    }
    m as f64 * (1.0 - cdf).max(0.0)
}
