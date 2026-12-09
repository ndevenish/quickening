//! Score a held-out orientation test: EMC's MAP orientations for indexed frames whose
//! DIALS orientations were withheld, against those orientations, by Bragg photons.
//!
//!   emc_heldout --cell a,b,c,al,be,ga --space-group SG --order N [--d-min 6]
//!               --source imported.expt --indexed indexed.expt
//!               --integrated integrated.expt --refl integrated.refl
//!               --test test_images.txt [--state emc.h5 --store frames.h5
//!               [--shape | --template T.h5]
//!               [--state-frames list.txt] [--search N [--top-cache top.bin]
//!               [--likelihood poisson|cap:T|outlier:ε] [--screen-clip K]
//!               [--recall-only]
//!               [--fixed-scale initial|poisson|capped|calibrate|median]]]
//!               <emc.json>
//!
//! `test_images.txt` lists 1-based image numbers. Bragg photons are the summed
//! intensities (`intensity.sum.value`, positive variance) of the image's integrated
//! reflections with d ≥ d_min. The misorientation is the smallest angle between the
//! DIALS orientation and the MAP rotation over the Laue group; δθ = 0.944/N.
//!
//! With `--state` and `--store`, each test frame is also scored exactly under the
//! checkpoint's model (scale fitted at each rotation) at the DIALS orientation, at the
//! zone sample nearest it, and at the MAP rotation, to tell a search that missed a
//! better orientation from a likelihood that prefers the wrong one. `--shape` scores
//! with the store's fitted background shape, as `quicken emc background.shape=True`;
//! `--template` with a saved template (`emc_background_template`).
//! `--state-frames` names the 1-based images the checkpoint was run on, when it is not
//! the store's whole set (a model trained without the test frames). `--search N` (CUDA
//! builds) runs one global search of the test frames under that model: the GPU screen's
//! top 1000 of the zone at order N, rescored exactly with the scale fitted, and reports
//! its MAP against DIALS. `--search-tsv` writes each frame's MAP, scores and scales.
//! `--top-cache` saves the screen's picks, or loads them if the file exists (they do not
//! depend on the likelihood). `--likelihood` rescores under a robust per-pixel term
//! ([`Likelihood`]): the Poisson term capped at T nats, or a Poisson-outlier mixture.
//! `--screen-clip` clips counts in the screen's sums; `--recall-only` reports only how
//! many frames' picks include an orientation near DIALS. `--fixed-scale` scores every
//! rotation of a frame at one scale, as the EMC does: the initial estimate from its
//! peaks, or the fit at the DIALS orientation under Poisson or the capped likelihood;
//! or, without the DIALS orientation, the initial estimate times the median ratio of
//! the capped fit at DIALS to it over 300 training frames (`calibrate`), or the median
//! of the scales fitted at each of the frame's picks (`median`).

use quicken_emc::{
    prior::indexed_orientations_for,
    quaternion::{Quat, angle, matrix, mul},
    reference::{Likelihood, frame_scores},
    sampling::{Sampling, delta_theta},
    schedule::Reconstruction,
    store::FrameStore,
    symmetry::{b_matrix, laue_rotations},
};
use quicken_index::symmetry::SpaceGroup;
use quicken_reflection::{refl, table::Column};
use std::collections::BTreeMap;
use std::path::PathBuf;

fn run() -> Result<(), String> {
    let floats = |v: Option<String>| -> Vec<f64> {
        v.unwrap_or_default()
            .split(',')
            .filter_map(|x| x.parse().ok())
            .collect()
    };
    let mut args = std::env::args().skip(1);
    let (mut cell, mut sg, mut order, mut d_min) = (None, None, None, 6.);
    let (mut source, mut indexed, mut integrated, mut reflections, mut test, mut json) =
        (None, None, None, None, None, None);
    let (mut state, mut store, mut shape, mut state_frames) = (None, None, false, None);
    let mut template = None;
    let mut search = None;
    let mut search_tsv = None;
    let mut top_cache = None;
    let mut likelihood = Likelihood::Poisson;
    let mut screen_clip = f32::INFINITY;
    let mut recall_only = false;
    let mut fixed_scale = None;
    let path = |v: Option<String>| v.map(PathBuf::from);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--cell" => cell = <[f64; 6]>::try_from(floats(args.next())).ok(),
            "--space-group" => sg = args.next(),
            "--order" => order = floats(args.next()).first().map(|&n| n as u32),
            "--d-min" => d_min = floats(args.next())[0],
            "--source" => source = path(args.next()),
            "--indexed" => indexed = path(args.next()),
            "--integrated" => integrated = path(args.next()),
            "--refl" => reflections = path(args.next()),
            "--test" => test = path(args.next()),
            "--state" => state = path(args.next()),
            "--store" => store = path(args.next()),
            "--shape" => shape = true,
            "--template" => template = path(args.next()),
            "--state-frames" => state_frames = path(args.next()),
            "--search" => search = floats(args.next()).first().map(|&n| n as u32),
            "--search-tsv" => search_tsv = path(args.next()),
            "--top-cache" => top_cache = path(args.next()),
            "--screen-clip" => screen_clip = floats(args.next())[0] as f32,
            "--recall-only" => recall_only = true,
            "--fixed-scale" => fixed_scale = args.next(),
            "--likelihood" => {
                let v = args.next().unwrap_or_default();
                let number = |s: &str| s.parse::<f64>().map_err(|e| e.to_string());
                likelihood = match v.split_once(':') {
                    None if v == "poisson" => Likelihood::Poisson,
                    Some(("cap", t)) => Likelihood::Capped(number(t)?),
                    Some(("outlier", e)) => Likelihood::Outlier(number(e)?),
                    _ => return Err(format!("unknown likelihood {v}")),
                }
            }
            _ if !arg.starts_with("--") => json = Some(PathBuf::from(arg)),
            _ => return Err(format!("unknown option {arg}")),
        }
    }
    let (
        Some(cell),
        Some(sg),
        Some(order),
        Some(source),
        Some(indexed),
        Some(integrated),
        Some(reflections),
        Some(test),
        Some(json),
    ) = (
        cell,
        sg,
        order,
        source,
        indexed,
        integrated,
        reflections,
        test,
        json,
    )
    else {
        return Err("missing arguments; see the module documentation".into());
    };
    let group = laue_rotations(&SpaceGroup::from_name(&sg)?, &b_matrix(cell)?)?;
    let source = dx2rs::serialize::read(&source).map_err(|e| e.to_string())?;
    // 0-based image → DIALS orientation.
    let truth = indexed_orientations_for(&indexed, &source)?;
    let test: Vec<u32> = std::fs::read_to_string(&test)
        .map_err(|e| e.to_string())?
        .split_whitespace()
        .map(|n| n.parse::<u32>().map(|n| n - 1).map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    // Bragg photons by 0-based image.
    let list = dx2rs::serialize::read(&integrated).map_err(|e| e.to_string())?;
    let image_of: Vec<Option<u32>> = list
        .experiments
        .iter()
        .map(|e| {
            list.scan(e)
                .and_then(|s| s.image_range[0].checked_sub(1))
                .and_then(|n| u32::try_from(n).ok())
        })
        .collect();
    let tables = refl::read(&reflections).map_err(|e| e.to_string())?;
    let mut photons = BTreeMap::<u32, f64>::new();
    for table in &tables {
        let (
            Some(Column::Int(ids)),
            Some(Column::Double(intensity)),
            Some(Column::Double(variance)),
            Some(Column::Double(d)),
        ) = (
            table.get("id"),
            table.get("intensity.sum.value"),
            table.get("intensity.sum.variance"),
            table.get("d"),
        )
        else {
            return Err("reflections need id, intensity.sum.value/variance and d".into());
        };
        for (((&id, &i), &v), &d) in ids.iter().zip(intensity).zip(variance).zip(d) {
            if d < d_min || v <= 0. || !i.is_finite() {
                continue;
            }
            if let Some(Some(image)) = image_of.get(id as usize) {
                *photons.entry(*image).or_default() += i;
            }
        }
    }
    let json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&json).map_err(|e| format!("{}: {e}", json.display()))?,
    )
    .map_err(|e| e.to_string())?;
    let mut fits = BTreeMap::new();
    for frame in json["frames"]
        .as_array()
        .ok_or("no frames in the diagnostics")?
    {
        let image = frame["image"].as_u64().ok_or("frame without image")? as u32;
        let rotation: Option<Quat> =
            serde_json::from_value(frame["map_rotation"].clone()).map_err(|e| e.to_string())?;
        let probability = frame["map_probability"].as_f64().unwrap_or(0.);
        let scale = frame["scale"].as_f64().unwrap_or(0.);
        fits.insert(image, (rotation, probability, scale));
    }
    let dt = delta_theta(order);
    let mut rows = Vec::new();
    let mut cases = Vec::new();
    for &image in &test {
        let (Some(&q), Some(&(rotation, probability, scale))) =
            (truth.get(&image), fits.get(&image))
        else {
            return Err(format!(
                "image {} lacks a DIALS or EMC orientation",
                image + 1
            ));
        };
        let error = rotation.map_or(f64::INFINITY, |r| {
            group
                .iter()
                .map(|&g| angle(q, mul(g, r)))
                .fold(f64::INFINITY, f64::min)
        });
        let bragg = photons.get(&image).copied().unwrap_or(0.);
        println!(
            "image {:>6} Bragg photons {bragg:>9.0} misorientation {:>8.2} mrad MAP p {probability:.3} scale {scale:.4}",
            image + 1,
            error * 1e3
        );
        rows.push((bragg, error, probability));
        cases.push((image, q, rotation));
    }
    if let (Some(state), Some(store)) = (&state, &store) {
        let mut store = FrameStore::read(store)?;
        if let Some(path) = &template {
            store.shape = Some(quicken_emc::template::Template::read(path, &store)?);
        } else if shape {
            store.fit_background_shape(100.);
        }
        let model = if let Some(list) = &state_frames {
            let keep: std::collections::BTreeSet<u32> = std::fs::read_to_string(list)
                .map_err(|e| e.to_string())?
                .split_whitespace()
                .filter_map(|n| n.parse::<u32>().ok())
                .map(|n| n - 1)
                .collect();
            let mut subset = store.clone();
            subset.frames.retain(|f| keep.contains(&f.image));
            Reconstruction::load(state, &subset)?.model
        } else {
            Reconstruction::load(state, &store)?.model
        };
        let sampling = Sampling::zone(order, &group);
        let index: BTreeMap<u32, usize> = store
            .frames
            .iter()
            .enumerate()
            .map(|(k, f)| (f.image, k))
            .collect();
        println!();
        println!(
            "| image | Bragg photons | misorientation (mrad) | nearest sample (mrad) | score: DIALS − MAP | nearest sample − MAP | scale at DIALS / MAP |"
        );
        println!("|---|---|---|---|---|---|---|");
        let (mut dials_better, mut nearest_better, mut n) = (0, 0, 0);
        for ((image, q, map), row) in cases.iter().zip(&rows) {
            let (Some(&k), Some(map)) = (index.get(image), map) else {
                continue;
            };
            let (mut best, mut nearest) = (f64::INFINITY, 0);
            for (j, &s) in sampling.quats.iter().enumerate() {
                let a = group
                    .iter()
                    .map(|&g| angle(*q, mul(g, s)))
                    .fold(f64::INFINITY, f64::min);
                if a < best {
                    (best, nearest) = (a, j);
                }
            }
            let rotations = [matrix(*q), matrix(sampling.quats[nearest]), matrix(*map)];
            let s = frame_scores(&model, &store, k, &rotations, d_min)?;
            n += 1;
            dials_better += usize::from(s[0].0 > s[2].0);
            nearest_better += usize::from(s[1].0 > s[2].0);
            println!(
                "| {} | {:.0} | {:.1} | {:.1} | {:.1} | {:.1} | {:.3} / {:.3} |",
                image + 1,
                row.0,
                row.1 * 1e3,
                best * 1e3,
                s[0].0 - s[2].0,
                s[1].0 - s[2].0,
                s[0].1,
                s[2].1
            );
        }
        println!();
        println!(
            "Of {n} frames, the DIALS orientation outscores the MAP on {dials_better} and the nearest zone sample on {nearest_better}."
        );
        // The initial estimate's calibration against the capped fit, on training frames.
        let mut calibration = 1f32;
        if fixed_scale.as_deref() == Some("calibrate") {
            let train: std::collections::BTreeSet<u32> = match &state_frames {
                Some(list) => std::fs::read_to_string(list)
                    .map_err(|e| e.to_string())?
                    .split_whitespace()
                    .filter_map(|n| n.parse::<u32>().ok())
                    .map(|n| n - 1)
                    .collect(),
                None => return Err("--fixed-scale calibrate needs --state-frames".into()),
            };
            let candidates: Vec<usize> = store
                .frames
                .iter()
                .enumerate()
                .filter(|(_, f)| train.contains(&f.image) && truth.contains_key(&f.image))
                .map(|(k, _)| k)
                .collect();
            let step = (candidates.len() / 300).max(1);
            let mut ratios: Vec<f32> = Vec::new();
            for &k in candidates.iter().step_by(step) {
                let frame = &store.frames[k];
                let initial = quicken_emc::reference::FrameFit::initial(frame).scale;
                let fitted = quicken_emc::reference::frame_scores_with(
                    &model,
                    &store,
                    k,
                    &[matrix(truth[&frame.image])],
                    d_min,
                    likelihood,
                    None,
                )?[0]
                    .1;
                if initial > 0. && fitted > 0. {
                    ratios.push(fitted / initial);
                }
            }
            ratios.sort_by(f32::total_cmp);
            let n = ratios.len();
            if n == 0 {
                return Err("no training frames to calibrate the scale".into());
            }
            calibration = ratios[n / 2];
            println!(
                "Scale calibration over {n} training frames: capped fit / initial median {:.4} (p10 {:.4}, p90 {:.4})",
                calibration,
                ratios[n / 10],
                ratios[9 * n / 10]
            );
        }
        if let Some(order) = search {
            #[cfg(feature = "cuda")]
            global_search(
                &model,
                &store,
                &group,
                &cases,
                &rows,
                order,
                d_min,
                search_tsv.as_deref(),
                top_cache.as_deref(),
                likelihood,
                screen_clip,
                recall_only,
                fixed_scale.as_deref(),
                calibration,
            )?;
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (
                    search_tsv,
                    top_cache,
                    likelihood,
                    screen_clip,
                    recall_only,
                    fixed_scale,
                    calibration,
                );
                return Err(format!("--search {order} needs a CUDA build"));
            }
        }
    }
    println!();
    println!(
        "δθ = {:.1} mrad at order {order}; Bragg photons to {d_min} Å",
        dt * 1e3
    );
    println!();
    println!(
        "| Bragg photons | frames | MAP within δθ | within 2δθ | median misorientation (mrad) | median MAP probability |"
    );
    println!("|---|---|---|---|---|---|");
    let edges = [0., 300., 1000., 3000., 10000., f64::INFINITY];
    for bin in edges
        .windows(2)
        .map(|w| (w[0], w[1]))
        .chain([(0., f64::INFINITY)])
    {
        let mut subset: Vec<_> = rows
            .iter()
            .filter(|r| (bin.0..bin.1).contains(&r.0))
            .collect();
        if subset.is_empty() {
            continue;
        }
        let n = subset.len();
        let within = |k: f64| subset.iter().filter(|r| r.1 <= k * dt).count();
        let (one, two) = (within(1.), within(2.));
        subset.sort_by(|a, b| a.1.total_cmp(&b.1));
        let misorientation = subset[n / 2].1 * 1e3;
        subset.sort_by(|a, b| a.2.total_cmp(&b.2));
        let probability = subset[n / 2].2;
        let label = if bin == (0., f64::INFINITY) {
            "all".to_string()
        } else if bin.1.is_infinite() {
            format!("≥ {}", bin.0)
        } else {
            format!("{}–{}", bin.0, bin.1)
        };
        println!(
            "| {label} | {n} | {one} ({:.0} %) | {two} ({:.0} %) | {misorientation:.1} | {probability:.3} |",
            100. * one as f64 / n as f64,
            100. * two as f64 / n as f64
        );
    }
    Ok(())
}

/// One global search of the test frames under `model`: the GPU screen's top 1000 at
/// `order`, rescored exactly.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn global_search(
    model: &quicken_emc::model::Model,
    store: &FrameStore,
    group: &[Quat],
    cases: &[(u32, Quat, Option<Quat>)],
    rows: &[(f64, f64, f64)],
    order: u32,
    d_min: f64,
    tsv: Option<&std::path::Path>,
    top_cache: Option<&std::path::Path>,
    likelihood: Likelihood,
    screen_clip: f32,
    recall_only: bool,
    fixed_scale: Option<&str>,
    calibration: f32,
) -> Result<(), String> {
    let mut lines = vec![
        "image\tbragg\tmisorientation_mrad\tdials_wins\tmap_w\tmap_x\tmap_y\tmap_z\tscore_dials\tscore_map\tscale_dials\tscale_map\tscore_rival".to_string(),
    ];
    let images: std::collections::BTreeSet<u32> = cases.iter().map(|c| c.0).collect();
    let mut subset = store.clone();
    subset.frames.retain(|f| images.contains(&f.image));
    let sampling = Sampling::zone(order, group);
    let started = std::time::Instant::now();
    let top = match top_cache {
        Some(path) if path.exists() => {
            let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
            let words: Vec<u32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| u32::from_le_bytes(b))
                .collect();
            // Per frame in store order: a length, then that many samples.
            let mut top = Vec::new();
            let mut rest = &words[..];
            while let Some((&n, tail)) = rest.split_first() {
                top.push(tail[..n as usize].to_vec());
                rest = &tail[n as usize..];
            }
            if top.len() != subset.frames.len() {
                return Err("top cache does not match the test frames".into());
            }
            top
        }
        _ => {
            let cuda = quicken_emc::cuda::Cuda::new(0)?;
            let top = cuda.top_orientations(model, &subset, &sampling, d_min, 1000, screen_clip)?;
            if let Some(path) = top_cache {
                let mut bytes = Vec::new();
                for row in &top {
                    for w in std::iter::once(row.len() as u32).chain(row.iter().copied()) {
                        bytes.extend(w.to_le_bytes());
                    }
                }
                std::fs::write(path, bytes).map_err(|e| e.to_string())?;
            }
            top
        }
    };
    let screen = started.elapsed().as_secs_f64();
    let dt = delta_theta(order);
    let by_image: BTreeMap<u32, usize> = subset
        .frames
        .iter()
        .enumerate()
        .map(|(k, f)| (f.image, k))
        .collect();
    if recall_only {
        let mut recalled = [0usize; 5];
        let edges = [0., 1000., 3000., 10000., f64::INFINITY];
        for ((image, q, _), row) in cases.iter().zip(rows) {
            let k = by_image[image];
            let near = top[k].iter().any(|&j| {
                group
                    .iter()
                    .map(|&g| angle(*q, mul(g, sampling.quats[j as usize])))
                    .fold(f64::INFINITY, f64::min)
                    <= 0.0378
            });
            if near {
                let bin = edges.windows(2).position(|w| (w[0]..w[1]).contains(&row.0));
                recalled[bin.unwrap_or(0)] += 1;
                recalled[4] += 1;
            }
        }
        println!(
            "Screen at order {order}, counts clipped at {screen_clip}, in {screen:.0} s: a pick within 37.8 mrad for {} of {} frames (by Bragg photons 0–1000, 1000–3000, 3000–10 000, above: {:?})",
            recalled[4],
            cases.len(),
            &recalled[..4]
        );
        return Ok(());
    }
    let mut found = Vec::new();
    let mut recalled = 0;
    for ((image, q, _), row) in cases.iter().zip(rows) {
        let k = by_image[image];
        let mut rotations: Vec<_> = top[k]
            .iter()
            .map(|&j| matrix(sampling.quats[j as usize]))
            .collect();
        // The DIALS orientation last, for comparison.
        rotations.push(matrix(*q));
        let fit_at_dials = |l| {
            quicken_emc::reference::frame_scores_with(
                model,
                &subset,
                k,
                &[matrix(*q)],
                d_min,
                l,
                None,
            )
            .map(|s| Some(s[0].1))
        };
        let scale = match fixed_scale {
            None => None,
            Some("initial") => {
                Some(quicken_emc::reference::FrameFit::initial(&subset.frames[k]).scale)
            }
            Some("poisson") => fit_at_dials(Likelihood::Poisson)?,
            Some("capped") => fit_at_dials(likelihood)?,
            Some("calibrate") => Some(
                quicken_emc::reference::FrameFit::initial(&subset.frames[k]).scale * calibration,
            ),
            Some("median") => {
                let mut fitted: Vec<f32> = quicken_emc::reference::frame_scores_with(
                    model,
                    &subset,
                    k,
                    &rotations[..rotations.len() - 1],
                    d_min,
                    likelihood,
                    None,
                )?
                .into_iter()
                .map(|s| s.1)
                .collect();
                fitted.sort_by(f32::total_cmp);
                fitted.get(fitted.len() / 2).copied()
            }
            Some(other) => return Err(format!("unknown fixed scale {other}")),
        };
        let scores = quicken_emc::reference::frame_scores_with(
            model, &subset, k, &rotations, d_min, likelihood, scale,
        )?;
        let near = |j: u32| {
            group
                .iter()
                .map(|&g| angle(*q, mul(g, sampling.quats[j as usize])))
                .fold(f64::INFINITY, f64::min)
                <= 0.0378
        };
        recalled += usize::from(top[k].iter().any(|&j| near(j)));
        let (best, best_score) = top[k]
            .iter()
            .zip(&scores)
            .map(|(&j, s)| (j, s.0))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .ok_or("empty screen")?;
        let dials_wins = scores[scores.len() - 1].0 > best_score;
        // The best pick more than 37.8 mrad from the MAP (modulo the Laue group).
        let rival = top[k]
            .iter()
            .zip(&scores)
            .filter(|&(&j, _)| {
                group
                    .iter()
                    .map(|&g| {
                        angle(
                            sampling.quats[best as usize],
                            mul(g, sampling.quats[j as usize]),
                        )
                    })
                    .fold(f64::INFINITY, f64::min)
                    > 0.0378
            })
            .map(|(_, s)| s.0)
            .fold(f64::NEG_INFINITY, f64::max);
        let error = group
            .iter()
            .map(|&g| angle(*q, mul(g, sampling.quats[best as usize])))
            .fold(f64::INFINITY, f64::min);
        found.push((row.0, error, dials_wins));
        let m = sampling.quats[best as usize];
        let d = scores[scores.len() - 1];
        let map = scores[top[k].iter().position(|&j| j == best).unwrap_or(0)];
        lines.push(format!(
            "{}\t{:.0}\t{:.2}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{:.3}\t{}\t{}\t{:.3}",
            image + 1,
            row.0,
            error * 1e3,
            u8::from(dials_wins),
            m[0],
            m[1],
            m[2],
            m[3],
            d.0,
            map.0,
            d.1,
            map.1,
            rival
        ));
    }
    if let Some(path) = tsv {
        std::fs::write(path, lines.join("\n") + "\n").map_err(|e| e.to_string())?;
    }
    println!();
    println!(
        "Global search at order {order} ({} samples, δθ = {:.1} mrad), {likelihood:?}, scale {}: GPU screen top 1000 in {screen:.0} s, exact rescoring in {:.0} s; {recalled} frames have a pick within 37.8 mrad",
        sampling.len(),
        dt * 1e3,
        fixed_scale.unwrap_or("fitted per rotation"),
        started.elapsed().as_secs_f64() - screen
    );
    println!();
    println!(
        "| Bragg photons | frames | MAP within δθ | within 2δθ | within 37.8 mrad | missed (DIALS scores higher) |"
    );
    println!("|---|---|---|---|---|---|");
    let edges = [0., 1000., 3000., 10000., f64::INFINITY];
    for bin in edges
        .windows(2)
        .map(|w| (w[0], w[1]))
        .chain([(0., f64::INFINITY)])
    {
        let subset: Vec<_> = found
            .iter()
            .filter(|r| (bin.0..bin.1).contains(&r.0))
            .collect();
        if subset.is_empty() {
            continue;
        }
        let n = subset.len();
        let within = |limit: f64| subset.iter().filter(|r| r.1 <= limit).count();
        let label = if bin == (0., f64::INFINITY) {
            "all".to_string()
        } else {
            format!("{}–{}", bin.0, bin.1)
        };
        let missed = subset.iter().filter(|r| r.1 > 0.0378 && r.2).count();
        println!(
            "| {label} | {n} | {} | {} | {} | {missed} |",
            within(dt),
            within(2. * dt),
            within(0.0378)
        );
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("emc_heldout: {error}");
        std::process::exit(1);
    }
}
