//! Why does a held-out frame prefer a wrong orientation? For the frames of an
//! `emc_heldout --search-tsv` table whose DIALS orientation loses to the MAP found:
//!
//! 1. Geometry: each of the frame's integrated DIALS reflections (d ≥ d_min), at its
//!    calculated pixel, rotated into the map frame with the DIALS orientation, against
//!    its lattice point B·h: the distance, and the share inside the map's patch radius.
//! 2. The score at the DIALS orientation and at the MAP, split into the pixels inside
//!    each orientation's patches (W > 0): Bragg gain Σ K·log(1 + φW/b), penalty Σ c·φW,
//!    and the photon excess Σ (K − c·b) there; then the MAP's ten largest pixels.
//!
//!   emc_frame_diag --cell a,b,c,al,be,ga --d-min 6 --source imported.expt
//!                  --indexed indexed.expt --integrated integrated.expt
//!                  --refl integrated.refl --state emc.h5 --state-frames train.txt
//!                  --store frames.h5 [--template T.h5] [--frames 6] <search.tsv>

use quicken_emc::{
    prior::indexed_orientations_for,
    quaternion::{Quat, mat_vec, matrix},
    schedule::Reconstruction,
    store::FrameStore,
    symmetry::b_matrix,
    template::Template,
};
use quicken_reflection::{refl, table::Column};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

fn run() -> Result<(), String> {
    let floats = |v: Option<String>| -> Vec<f64> {
        v.unwrap_or_default()
            .split(',')
            .filter_map(|x| x.parse().ok())
            .collect()
    };
    let mut args = std::env::args().skip(1);
    let mut cell = None;
    let mut d_min = 6.;
    let mut paths: BTreeMap<&str, PathBuf> = BTreeMap::new();
    let mut tsv = None;
    let mut shown = 6usize;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--cell" => cell = <[f64; 6]>::try_from(floats(args.next())).ok(),
            "--d-min" => d_min = floats(args.next())[0],
            "--frames" => shown = floats(args.next())[0] as usize,
            "--source" | "--indexed" | "--integrated" | "--refl" | "--state" | "--state-frames"
            | "--store" | "--template" => {
                let key: &'static str = match arg.as_str() {
                    "--source" => "source",
                    "--indexed" => "indexed",
                    "--integrated" => "integrated",
                    "--refl" => "refl",
                    "--state" => "state",
                    "--state-frames" => "state-frames",
                    "--store" => "store",
                    _ => "template",
                };
                paths.insert(key, args.next().map(PathBuf::from).ok_or("missing path")?);
            }
            _ if !arg.starts_with("--") => tsv = Some(PathBuf::from(arg)),
            _ => return Err(format!("unknown option {arg}")),
        }
    }
    let need = |k: &str| paths.get(k).cloned().ok_or(format!("--{k} is required"));
    let cell = cell.ok_or("--cell is required")?;
    let tsv = tsv.ok_or("search table required")?;
    let b = b_matrix(cell)?;
    let source = dx2rs::serialize::read(&need("source")?).map_err(|e| e.to_string())?;
    let truth = indexed_orientations_for(&need("indexed")?, &source)?;
    let mut store = FrameStore::read(&need("store")?)?;
    if let Some(path) = paths.get("template") {
        store.shape = Some(Template::read(path, &store)?);
    }
    let keep: BTreeSet<u32> = std::fs::read_to_string(need("state-frames")?)
        .map_err(|e| e.to_string())?
        .split_whitespace()
        .filter_map(|n| n.parse::<u32>().ok())
        .map(|n| n - 1)
        .collect();
    let mut subset = store.clone();
    subset.frames.retain(|f| keep.contains(&f.image));
    let model = Reconstruction::load(&need("state")?, &subset)?.model;
    drop(subset);
    // Failing frames from the search table: DIALS loses, MAP beyond 37.8 mrad.
    let text = std::fs::read_to_string(&tsv).map_err(|e| e.to_string())?;
    let mut failing = Vec::new();
    for line in text.lines().skip(1) {
        let f: Vec<&str> = line.split('\t').collect();
        let num = |i: usize| f[i].parse::<f64>().map_err(|e| e.to_string());
        if f[3] == "0" && num(2)? > 37.8 {
            failing.push((
                num(0)? as u32 - 1,
                num(1)?,
                num(2)?,
                [num(4)?, num(5)?, num(6)?, num(7)?] as Quat,
                (num(8)?, num(9)?),
                (num(10)? as f32, num(11)? as f32),
            ));
        }
    }
    println!(
        "{} failing frames (DIALS orientation scores below the MAP, MAP beyond 37.8 mrad)",
        failing.len()
    );
    // Integrated reflections by 0-based image: (hkl, calculated pixel, intensity).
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
    let wanted: BTreeSet<u32> = failing.iter().map(|f| f.0).collect();
    // Per image: Miller index, calculated pixel position and intensity.
    type Reflection = ([i32; 3], [f64; 3], f64);
    let mut reflections: BTreeMap<u32, Vec<Reflection>> = BTreeMap::new();
    for table in refl::read(&need("refl")?).map_err(|e| e.to_string())? {
        let (
            Some(Column::Int(ids)),
            Some(Column::MillerIndex(hkl)),
            Some(Column::Vec3Double(xyz)),
            Some(Column::Double(intensity)),
            Some(Column::Double(d)),
        ) = (
            table.get("id"),
            table.get("miller_index"),
            table.get("xyzcal.px"),
            table.get("intensity.sum.value"),
            table.get("d"),
        )
        else {
            return Err(
                "reflections need id, miller_index, xyzcal.px, intensity.sum.value, d".into(),
            );
        };
        for i in 0..ids.len() {
            let Some(Some(image)) = image_of.get(ids[i] as usize) else {
                continue;
            };
            if d[i] >= d_min && wanted.contains(image) {
                reflections
                    .entry(*image)
                    .or_default()
                    .push((hkl[i], xyz[i], intensity[i]));
            }
        }
    }
    let table = &store.table;
    let pixels = table.prefix_for(d_min);
    let index: BTreeMap<u32, usize> = store
        .frames
        .iter()
        .enumerate()
        .map(|(k, f)| (f.image, k))
        .collect();
    // Bragg photons, share of reflections inside the patches (by count, by intensity),
    // median distance, net score and photon excess at the DIALS orientation and the MAP.
    type Summary = (f64, f64, f64, f64, f64, f64, f64, f64);
    let mut summary: Vec<Summary> = Vec::new();
    let mut flips = [0usize; 5];
    // Per frame: photon excess over background, and pixels, in the MAP's patches outside
    // DIALS', in DIALS' outside the MAP's, and in a control rotation's (the MAP turned
    // 90° about x, not a symmetry here) outside DIALS'. A second lattice puts real
    // excess in the first; a spurious MAP puts about as much as the control.
    type Exclusive = (u32, f64, [(f64, usize); 3]);
    let mut exclusive: Vec<Exclusive> = Vec::new();
    for (n, &(image, bragg, error, map, scores, scales)) in failing.iter().enumerate() {
        let dials = *truth.get(&image).ok_or("no DIALS orientation")?;
        let r_dials = matrix(dials);
        let r_map = matrix(map);
        // 1. Geometry of the integrated reflections at the DIALS orientation.
        let [width, _] = table.image_size;
        let mut distances = Vec::new();
        let (mut inside, mut weight_inside, mut weight) = (0, 0., 0.);
        for &(hkl, xyz, intensity) in reflections.get(&image).map(Vec::as_slice).unwrap_or(&[]) {
            let (x, y) = (xyz[0].floor() as usize, xyz[1].floor() as usize);
            let entry = table.lookup[y * width + x];
            if entry == u32::MAX {
                continue;
            }
            let q = mat_vec(&r_dials, table.q[entry as usize]);
            let g = mat_vec(&b, hkl.map(f64::from));
            let dist =
                ((q[0] - g[0]).powi(2) + (q[1] - g[1]).powi(2) + (q[2] - g[2]).powi(2)).sqrt();
            let len = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
            let radius = model.radius_at(len);
            distances.push(dist);
            let w = intensity.max(0.);
            weight += w;
            if dist <= radius {
                inside += 1;
                weight_inside += w;
            }
        }
        distances.sort_by(f64::total_cmp);
        let median = distances
            .get(distances.len() / 2)
            .copied()
            .unwrap_or(f64::NAN);
        // 2. Score split at the two rotations.
        let frame = &store.frames[index[&image]];
        let mut counts = vec![0f64; pixels];
        for &i in frame.ones.iter().filter(|&&i| (i as usize) < pixels) {
            counts[i as usize] = 1.;
        }
        for (&i, &c) in frame.multi.iter().zip(&frame.multi_count) {
            if (i as usize) < pixels {
                counts[i as usize] = f64::from(c);
            }
        }
        #[derive(Default, Clone, Copy)]
        struct Split {
            gain: f64,
            penalty: f64,
            excess: f64,
            pixels: usize,
        }
        let mut split = [Split::default(); 2];
        // Net score with each pixel's term capped at T nats, at both rotations.
        let caps = [1f64, 2., 5., 10., 20.];
        let mut capped = [[0f64; 5]; 2];
        let mut top: Vec<(f64, usize, f64, f64, f64)> = Vec::new();
        let turn = [[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]];
        let r_control: quicken_emc::quaternion::M3 = std::array::from_fn(|a| {
            std::array::from_fn(|b| (0..3).map(|k| r_map[a][k] * turn[k][b]).sum())
        });
        let mut excl = [(0f64, 0usize); 3];
        for i in 0..pixels {
            if frame.masked.binary_search(&(i as u32)).is_ok() {
                continue;
            }
            let c = table.correction[i];
            let bg = store.background_at(frame, i as u32).max(1e-12);
            let k = counts[i];
            let lit = |r: &quicken_emc::quaternion::M3| model.sample(mat_vec(r, table.q[i])) > 0.;
            let (on_dials, on_map, on_control) = (lit(&r_dials), lit(&r_map), lit(&r_control));
            for (slot, on) in excl.iter_mut().zip([
                on_map && !on_dials,
                on_dials && !on_map,
                on_control && !on_dials,
            ]) {
                if on {
                    slot.0 += k - c * bg;
                    slot.1 += 1;
                }
            }
            for (which, (s, (r, phi))) in split
                .iter_mut()
                .zip([(&r_dials, scales.0), (&r_map, scales.1)])
                .enumerate()
            {
                let w = f64::from(model.sample(mat_vec(r, table.q[i])));
                if w > 0. {
                    let phi = f64::from(phi);
                    let term = k * (phi * w / bg).ln_1p();
                    for (t, &cap) in caps.iter().enumerate() {
                        capped[which][t] += (term - c * phi * w).min(cap);
                    }
                    s.gain += term;
                    s.penalty += c * phi * w;
                    s.excess += k - c * bg;
                    s.pixels += 1;
                    if std::ptr::eq(r, &r_map) {
                        top.push((term - c * phi * w, i, k, c * bg, c * phi * w));
                    }
                }
            }
        }
        top.sort_by(|a, b| b.0.total_cmp(&a.0));
        exclusive.push((image, bragg, excl));
        let net = |s: &Split| s.gain - s.penalty;
        for t in 0..caps.len() {
            flips[t] += usize::from(capped[0][t] > capped[1][t]);
        }
        summary.push((
            bragg,
            inside as f64 / distances.len().max(1) as f64,
            weight_inside / weight.max(1e-12),
            median,
            net(&split[0]),
            net(&split[1]),
            split[0].excess,
            split[1].excess,
        ));
        if n >= shown {
            continue;
        }
        println!();
        println!(
            "image {} ({bragg:.0} Bragg photons to {d_min} Å), MAP {error:.0} mrad from DIALS; exact scores DIALS {:.1}, MAP {:.1}; φ {:.3} / {:.3}",
            image + 1,
            scores.0,
            scores.1,
            scales.0,
            scales.1
        );
        println!(
            "  DIALS reflections: {} with d ≥ {d_min}; inside the patch radius at the DIALS orientation: {inside} ({:.0} % of intensity); distance to B·h p50 {:.4} Å⁻¹ (p90 {:.4})",
            distances.len(),
            100. * weight_inside / weight.max(1e-12),
            median,
            distances
                .get(distances.len() * 9 / 10)
                .copied()
                .unwrap_or(f64::NAN)
        );
        for (label, s) in ["DIALS", "MAP"].iter().zip(&split) {
            println!(
                "  {label:>5}: {} patch pixels, Bragg gain {:.1}, penalty {:.1}, net {:.1}; photon excess over background there {:.0}",
                s.pixels,
                s.gain,
                s.penalty,
                net(s),
                s.excess
            );
        }
        println!("  MAP's largest pixels (net, image x, y, K, c·b, c·φW):");
        for &(net, i, k, cb, signal) in top.iter().take(10) {
            let p = table.pixel[i] as usize;
            println!(
                "    {net:7.2}  ({:4}, {:4})  K {k:3.0}  c·b {cb:5.2}  c·φW {signal:6.3}",
                p % width,
                p / width
            );
        }
    }
    println!();
    println!("All {} failing frames, medians:", summary.len());
    let median = |f: &dyn Fn(&Summary) -> f64| {
        let mut v: Vec<f64> = summary.iter().map(f).collect();
        v.sort_by(f64::total_cmp);
        v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
    };
    println!(
        "  share of DIALS reflections inside the radius {:.2} (of their intensity {:.2}); distance to B·h {:.4} Å⁻¹",
        median(&|s| s.1),
        median(&|s| s.2),
        median(&|s| s.3)
    );
    println!(
        "  patch net score DIALS {:.1}, MAP {:.1}; photon excess in patches DIALS {:.0}, MAP {:.0}",
        median(&|s| s.4),
        median(&|s| s.5),
        median(&|s| s.6),
        median(&|s| s.7)
    );
    println!();
    println!(
        "With each pixel's net term capped at T nats (same scales), the DIALS orientation outscores the MAP on:"
    );
    for (t, cap) in [1, 2, 5, 10, 20].iter().enumerate() {
        println!("  T = {cap:>2}: {}/{} frames", flips[t], summary.len());
    }
    println!();
    println!(
        "Photon excess (pixels) in the MAP's patches outside DIALS', DIALS' outside the MAP's, and a control rotation's outside DIALS':"
    );
    println!("| image | Bragg photons | MAP only | DIALS only | control |");
    println!("|---|---|---|---|---|");
    for (image, bragg, e) in &exclusive {
        println!(
            "| {} | {bragg:.0} | {:.0} ({}) | {:.0} ({}) | {:.0} ({}) |",
            image + 1,
            e[0].0,
            e[0].1,
            e[1].0,
            e[1].1,
            e[2].0,
            e[2].1
        );
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("emc_frame_diag: {error}");
        std::process::exit(1);
    }
}
