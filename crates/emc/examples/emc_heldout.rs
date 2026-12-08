//! Score a held-out orientation test: EMC's MAP orientations for indexed frames whose
//! DIALS orientations were withheld, against those orientations, by Bragg photons.
//!
//!   emc_heldout --cell a,b,c,al,be,ga --space-group SG --order N [--d-min 6]
//!               --source imported.expt --indexed indexed.expt
//!               --integrated integrated.expt --refl integrated.refl
//!               --test test_images.txt [--state emc.h5 --store frames.h5 [--shape]]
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
//! with the store's fitted background shape, as `quicken emc background.shape=True`.

use quicken_emc::{
    prior::indexed_orientations_for,
    quaternion::{Quat, angle, matrix, mul},
    reference::frame_scores,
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
    let (mut state, mut store, mut shape) = (None, None, false);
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
        if shape {
            store.fit_background_shape(100.);
        }
        let run = Reconstruction::load(state, &store)?;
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
            let s = frame_scores(&run.model, &store, k, &rotations, d_min)?;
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

fn main() {
    if let Err(error) = run() {
        eprintln!("emc_heldout: {error}");
        std::process::exit(1);
    }
}
