//! Screen recall and orientation recovery on thinned held-out frames, across first-pass
//! search configurations (resolution, orientation order, pixel binning, map blur).
//!
//!   emc_sweep --cell a,b,c,al,be,ga --space-group SG --source imported.expt
//!             --indexed indexed.expt --integrated integrated.expt --refl integrated.refl
//!             --test test_images.txt --store frames.h5 --template T.h5
//!             --state emc.h5 --state-frames train.txt --mtz emc.mtz
//!             --targets 0,3000,1000,300 --configs 6:100:1:sharp,10:25:2:blur
//!             [--top 1000] [--clip 10] [--rescore 6:100:1:sharp] [--cap 5]
//!
//! Thinning keeps the background: each unmasked entry's count K becomes
//! Binomial(K, p) + Poisson((1 − p)·c·b), with p = target / (the frame's DIALS Bragg
//! photons to 6 Å), so the Bragg signal scales by p and the background stays. Frames
//! with fewer Bragg photons than the target are left out of that set; target 0 keeps
//! the frames as they are.
//!
//! A configuration `d:n:f:map` screens to d Å over the zone at order n, with f×f pixel
//! binning (counts, corrections and the background template summed over each block),
//! against the trained map (`sharp`, the checkpoint) or a dense map of Gaussian peaks
//! with the checkpoint's MTZ intensities (`blur`), σ widened in quadrature by half the
//! orientation step at d (δθ·|q|/2). The screen clips counts at `--clip`·f². Recall is
//! the share of frames whose top N holds a sample within δθ(n) and 2δθ(n) of DIALS
//! (modulo the Laue group; the nearest sample is always within δθ). `--rescore` scores a
//! configuration's picks exactly (each pixel's term capped at `--cap` nats, the scale
//! fitted at each rotation) and reports the MAP within 37.8 mrad, as `emc_heldout`.

#[cfg(feature = "cuda")]
fn run() -> Result<(), String> {
    use quicken_emc::{
        background::RadialBins,
        detector::DetectorTable,
        model::{Radius, Storage},
        prior::indexed_orientations_for,
        quaternion::{Quat, angle, matrix, mul},
        reference::{Likelihood, frame_scores_with},
        rng::Rng,
        sampling::{Sampling, delta_theta},
        schedule::Reconstruction,
        seed::from_cell_with_step,
        store::{FrameStore, SparseFrame},
        symmetry::{b_matrix, laue_rotations},
        template::Template,
    };
    use quicken_index::symmetry::SpaceGroup;
    use quicken_reflection::{refl, table::Column};
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::PathBuf;
    use std::time::Instant;

    let floats = |v: Option<String>| -> Vec<f64> {
        v.unwrap_or_default()
            .split(',')
            .filter_map(|x| x.parse().ok())
            .collect()
    };
    let mut args = std::env::args().skip(1);
    let mut paths: BTreeMap<String, PathBuf> = BTreeMap::new();
    let (mut cell, mut sg, mut targets, mut configs, mut rescore) =
        (None, None, vec![0.], String::new(), Vec::new());
    let (mut top, mut clip, mut cap) = (1000usize, 10f32, 5f64);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--cell" => cell = <[f64; 6]>::try_from(floats(args.next())).ok(),
            "--space-group" => sg = args.next(),
            "--targets" => targets = floats(args.next()),
            "--configs" => configs = args.next().unwrap_or_default(),
            "--rescore" => {
                rescore = args
                    .next()
                    .unwrap_or_default()
                    .split(',')
                    .map(String::from)
                    .collect()
            }
            "--top" => top = floats(args.next())[0] as usize,
            "--clip" => clip = floats(args.next())[0] as f32,
            "--cap" => cap = floats(args.next())[0],
            _ if arg.starts_with("--") => {
                let path = args.next().map(PathBuf::from).ok_or("missing path")?;
                paths.insert(arg[2..].to_string(), path);
            }
            _ => return Err(format!("unexpected argument {arg}")),
        }
    }
    let need = |k: &str| paths.get(k).cloned().ok_or(format!("missing --{k}"));
    let (cell, sg) = (
        cell.ok_or("missing --cell")?,
        sg.ok_or("missing --space-group")?,
    );
    let space_group = SpaceGroup::from_name(&sg)?;
    let group = laue_rotations(&space_group, &b_matrix(cell)?)?;
    let configs: Vec<(f64, u32, usize, bool)> = configs
        .split(',')
        .filter(|c| !c.is_empty())
        .map(|c| {
            let p: Vec<&str> = c.split(':').collect();
            match p.as_slice() {
                [d, n, f, m] => Ok((
                    d.parse::<f64>().map_err(|e| e.to_string())?,
                    n.parse::<u32>().map_err(|e| e.to_string())?,
                    f.parse::<usize>().map_err(|e| e.to_string())?,
                    match *m {
                        "sharp" => false,
                        "blur" => true,
                        _ => return Err(format!("unknown map {m}")),
                    },
                )),
                _ => Err(format!("bad configuration {c}")),
            }
        })
        .collect::<Result<_, String>>()?;

    // Truth and Bragg photons (to 6 Å) for the test images.
    let source = dx2rs::serialize::read(&need("source")?).map_err(|e| e.to_string())?;
    let truth = indexed_orientations_for(&need("indexed")?, &source)?;
    let test: Vec<u32> = std::fs::read_to_string(need("test")?)
        .map_err(|e| e.to_string())?
        .split_whitespace()
        .map(|n| n.parse::<u32>().map(|n| n - 1).map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    let list = dx2rs::serialize::read(&need("integrated")?).map_err(|e| e.to_string())?;
    let image_of: Vec<Option<u32>> = list
        .experiments
        .iter()
        .map(|e| {
            list.scan(e)
                .and_then(|s| s.image_range[0].checked_sub(1))
                .and_then(|n| u32::try_from(n).ok())
        })
        .collect();
    let mut bragg = BTreeMap::<u32, f64>::new();
    for table in refl::read(&need("refl")?).map_err(|e| e.to_string())? {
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
            if d < 6. || v <= 0. || !i.is_finite() {
                continue;
            }
            if let Some(Some(image)) = image_of.get(id as usize) {
                *bragg.entry(*image).or_default() += i;
            }
        }
    }

    // The store, its template, and the trained map.
    let mut store = FrameStore::read(&need("store")?)?;
    store.shape = Some(Template::read(&need("template")?, &store)?);
    let keep: BTreeSet<u32> = std::fs::read_to_string(need("state-frames")?)
        .map_err(|e| e.to_string())?
        .split_whitespace()
        .filter_map(|n| n.parse::<u32>().ok())
        .map(|n| n - 1)
        .collect();
    let sharp = {
        let mut subset = store.clone();
        subset.frames.retain(|f| keep.contains(&f.image));
        Reconstruction::load(&need("state")?, &subset)?.model
    };
    let wanted: BTreeSet<u32> = test.iter().copied().collect();
    store.frames.retain(|f| wanted.contains(&f.image));
    let base = store;

    // Frame sets: unthinned, or thinned to each target.
    let thin = |target: f64| -> FrameStore {
        let mut out = base.clone();
        if target <= 0. {
            return out;
        }
        out.frames
            .retain(|f| bragg.get(&f.image).is_some_and(|&b| b > target));
        for frame in &mut out.frames {
            let p = target / bragg[&frame.image];
            let mut rng = Rng::new(0x7417 ^ u64::from(frame.image) ^ (target as u64) << 32);
            let mut counts = vec![0u32; out.table.len()];
            for &i in &frame.ones {
                counts[i as usize] = 1;
            }
            for (&i, &k) in frame.multi.iter().zip(&frame.multi_count) {
                counts[i as usize] = k;
            }
            let masked: BTreeSet<u32> = frame.masked.iter().copied().collect();
            let (mut ones, mut multi, mut multi_count) = (Vec::new(), Vec::new(), Vec::new());
            for (i, &k) in counts.iter().enumerate() {
                let k = if masked.contains(&(i as u32)) {
                    k
                } else {
                    let kept = (0..k).filter(|_| rng.uniform() < p).count() as u32;
                    let bg = base.table.correction[i] * base.background_at(frame, i as u32);
                    kept + rng.poisson((1. - p) * bg) as u32
                };
                match k {
                    0 => {}
                    1 => ones.push(i as u32),
                    _ => {
                        multi.push(i as u32);
                        multi_count.push(k);
                    }
                }
            }
            frame.ones = ones;
            frame.multi = multi;
            frame.multi_count = multi_count;
            frame.peaks.clear();
        }
        out
    };

    // f×f binning: entries in the same detector block merge.
    let bin = |store: &FrameStore, f: usize| -> Result<FrameStore, String> {
        if f == 1 {
            return Ok(store.clone());
        }
        let table = &store.table;
        let [width, height] = table.image_size;
        let (bw, bh) = (width.div_ceil(f), height.div_ceil(f));
        let template = store.shape.as_ref().ok_or("binning needs a template")?;
        // block → (Σ c·q, Σ c, Σ c·s)
        let mut blocks: BTreeMap<u32, ([f64; 3], f64, f64)> = BTreeMap::new();
        for i in 0..table.len() {
            let p = table.pixel[i] as usize;
            let block = ((p / width / f) * bw + (p % width) / f) as u32;
            let c = table.correction[i];
            let e = blocks.entry(block).or_default();
            for a in 0..3 {
                e.0[a] += c * table.q[i][a];
            }
            e.1 += c;
            e.2 += c * f64::from(template.scale[i]);
        }
        let mut entries: Vec<(f64, u32, [f64; 3], f64, f64)> = blocks
            .into_iter()
            .map(|(block, (cq, c, cs))| {
                let q = cq.map(|v| v / c);
                let len = q.iter().map(|v| v * v).sum::<f64>().sqrt();
                (len, block, q, c, cs / c)
            })
            .collect();
        entries.sort_by(|a, b| a.0.total_cmp(&b.0));
        let binned = DetectorTable::from_parts(
            table.s0,
            [bw, bh],
            entries.iter().map(|e| e.1).collect(),
            entries.iter().map(|e| e.2).collect(),
            entries.iter().map(|e| e.3).collect(),
        )?;
        let new_index: BTreeMap<u32, u32> = entries
            .iter()
            .enumerate()
            .map(|(k, e)| (e.1, k as u32))
            .collect();
        let map: Vec<u32> = (0..table.len())
            .map(|i| {
                let p = table.pixel[i] as usize;
                new_index[&(((p / width / f) * bw + (p % width) / f) as u32)]
            })
            .collect();
        let mut start: Vec<u32> = store.bins.start[..store.bins.len()]
            .iter()
            .map(|&s| {
                let edge = table.q_len[s as usize];
                binned.q_len.partition_point(|&q| q < edge) as u32
            })
            .collect();
        start[0] = 0;
        start.push(binned.len() as u32);
        let frames = store
            .frames
            .iter()
            .map(|frame| {
                let mut counts = BTreeMap::<u32, u32>::new();
                for &i in &frame.ones {
                    *counts.entry(map[i as usize]).or_default() += 1;
                }
                for (&i, &k) in frame.multi.iter().zip(&frame.multi_count) {
                    *counts.entry(map[i as usize]).or_default() += k;
                }
                let masked: BTreeSet<u32> = frame.masked.iter().map(|&i| map[i as usize]).collect();
                let mut out = SparseFrame {
                    image: frame.image,
                    background: frame.background.clone(),
                    masked: masked.into_iter().collect(),
                    background_iterations: frame.background_iterations,
                    ..SparseFrame::default()
                };
                for (i, k) in counts {
                    if k == 1 {
                        out.ones.push(i);
                    } else {
                        out.multi.push(i);
                        out.multi_count.push(k);
                    }
                }
                out
            })
            .collect();
        let shape = Template {
            scale: entries.iter().map(|e| e.4 as f32).collect(),
            offset: vec![0.; entries.len()],
        };
        Ok(FrameStore {
            info: store.info.clone(),
            table: binned,
            bins: RadialBins { start },
            frames,
            shape: Some(shape),
        })
    };

    let cuda = quicken_emc::cuda::Cuda::new(0)?;
    let mtz = need("mtz")?;
    let edges = [0., 1000., 3000., 10000., f64::INFINITY];
    println!(
        "| frames (target Bragg photons) | config (d Å : order : bin : map) | samples | screen (s) | within δθ | within 2δθ | within 2δθ by Bragg photons (unthinned) 0–1k / 1–3k / 3–10k / >10k |"
    );
    println!("|---|---|---|---|---|---|---|");
    for &target in &targets {
        let thinned = thin(target);
        // Thinning keeps the background: total photons barely change.
        let mean = |store: &FrameStore, images: &BTreeSet<u32>| {
            let kept: Vec<u64> = store
                .frames
                .iter()
                .filter(|f| images.contains(&f.image))
                .map(|f| f.photons())
                .collect();
            kept.iter().sum::<u64>() as f64 / kept.len().max(1) as f64
        };
        let images: BTreeSet<u32> = thinned.frames.iter().map(|f| f.image).collect();
        eprintln!(
            "target {target}: {} frames, mean photons per frame {:.0} (unthinned {:.0})",
            thinned.frames.len(),
            mean(&thinned, &images),
            mean(&base, &images)
        );
        let label = if target <= 0. {
            format!("unthinned ({})", thinned.frames.len())
        } else {
            format!("{target:.0} ({})", thinned.frames.len())
        };
        let mut binned_cache: BTreeMap<usize, FrameStore> = BTreeMap::new();
        for &(d, order, f, blur) in &configs {
            if let std::collections::btree_map::Entry::Vacant(e) = binned_cache.entry(f) {
                e.insert(bin(&thinned, f)?);
            }
            let store = &binned_cache[&f];
            let sampling = Sampling::zone(order, &group);
            let dt = delta_theta(order);
            let blurred;
            let model = if blur {
                // The intrinsic spot σ is a third of the trained map's base radius.
                let sigma0 = sharp.radius() / 3.;
                let smear = dt / (2. * d);
                let sigma = (sigma0 * sigma0 + smear * smear).sqrt();
                blurred = from_cell_with_step(
                    cell,
                    &space_group,
                    d,
                    Radius {
                        base: 3. * sigma,
                        growth: 0.,
                    },
                    sigma,
                    Some(sigma / 2.),
                    Storage::Dense,
                    11,
                    Some((&mtz, "IMEAN")),
                )?;
                &blurred
            } else {
                &sharp
            };
            let started = Instant::now();
            let picks =
                cuda.top_orientations(model, store, &sampling, d, top, clip * (f * f) as f32)?;
            let seconds = started.elapsed().as_secs_f64();
            let error = |q: Quat, j: u32| {
                group
                    .iter()
                    .map(|&g| angle(q, mul(g, sampling.quats[j as usize])))
                    .fold(f64::INFINITY, f64::min)
            };
            let (mut one, mut two, mut by) = (0, 0, [(0, 0); 4]);
            for (frame, picks) in store.frames.iter().zip(&picks) {
                let q = truth[&frame.image];
                let best = picks
                    .iter()
                    .map(|&j| error(q, j))
                    .fold(f64::INFINITY, f64::min);
                one += usize::from(best <= dt);
                two += usize::from(best <= 2. * dt);
                let b = bragg.get(&frame.image).copied().unwrap_or(0.);
                let k = edges
                    .windows(2)
                    .position(|w| (w[0]..w[1]).contains(&b))
                    .unwrap_or(0);
                by[k].0 += usize::from(best <= 2. * dt);
                by[k].1 += 1;
            }
            let n = store.frames.len();
            println!(
                "| {label} | {d}:{order}:{f}:{} | {} | {seconds:.0} | {one}/{n} | {two}/{n} | {} |",
                if blur { "blur" } else { "sharp" },
                sampling.len(),
                by.iter()
                    .map(|(a, b)| format!("{a}/{b}"))
                    .collect::<Vec<_>>()
                    .join(" / ")
            );
            let name = format!("{d}:{order}:{f}:{}", if blur { "blur" } else { "sharp" });
            if rescore.contains(&name) {
                let started = Instant::now();
                let (mut found, mut by) = (0, [(0, 0); 4]);
                for (k, (frame, picks)) in store.frames.iter().zip(&picks).enumerate() {
                    let rotations: Vec<_> = picks
                        .iter()
                        .map(|&j| matrix(sampling.quats[j as usize]))
                        .collect();
                    let scores = frame_scores_with(
                        model,
                        store,
                        k,
                        &rotations,
                        d,
                        Likelihood::Capped(cap),
                        None,
                    )?;
                    let best = picks
                        .iter()
                        .zip(&scores)
                        .max_by(|a, b| a.1.0.total_cmp(&b.1.0))
                        .map(|(&j, _)| j)
                        .ok_or("empty screen")?;
                    let ok = error(truth[&frame.image], best) <= 0.0378;
                    found += usize::from(ok);
                    let b = bragg.get(&frame.image).copied().unwrap_or(0.);
                    let k = edges
                        .windows(2)
                        .position(|w| (w[0]..w[1]).contains(&b))
                        .unwrap_or(0);
                    by[k].0 += usize::from(ok);
                    by[k].1 += 1;
                }
                println!(
                    "| {label} | ↳ rescored, cap {cap}: MAP within 37.8 mrad | | {:.0} | {found}/{n} | | {} |",
                    started.elapsed().as_secs_f64(),
                    by.iter()
                        .map(|(a, b)| format!("{a}/{b}"))
                        .collect::<Vec<_>>()
                        .join(" / ")
                );
            }
        }
    }
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn run() -> Result<(), String> {
    Err("emc_sweep needs a CUDA build".into())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("emc_sweep: {error}");
        std::process::exit(1);
    }
}
