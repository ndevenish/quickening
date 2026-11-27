//! Threshold parity with DIALS (PLAN M5, docs/validation.md §2): the staged references
//! of `dispersion` and `dispersion_extended` give exactly DIALS' strong-pixel masks.
//!
//! Needs the reference data and `*_threshold_masks.json` from
//! `tools/parity/threshold_masks.py` (made by `tools/parity/make_references.sh`); each
//! case is skipped when its files are absent.

use std::path::{Path, PathBuf};

use dx2rs::format::nxmx::Nxmx;
use dx2rs::image::{ImageSource, NexusImageSource};
use quicken_spotfinder::{Dispersion, PixelMask, reference};
use serde_json::Value;
use sha2::{Digest, Sha256};

fn ref_dir() -> PathBuf {
    std::env::var_os("QUICKEN_REF_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/Users/nickd/dials/data/quicken_ref"))
}

/// The parameters of one variant in the reference file.
fn params(v: &Value) -> Dispersion {
    let ks: Vec<usize> = v["kernel_size"]
        .as_array()
        .unwrap()
        .iter()
        .map(|k| k.as_u64().unwrap() as usize)
        .collect();
    let p = Dispersion {
        // DIALS' PHIL order is (slow, fast).
        kernel_size: (ks[1], ks[0]),
        sigma_background: v["sigma_background"].as_f64().unwrap(),
        sigma_strong: v["sigma_strong"].as_f64().unwrap(),
        global_threshold: v["global_threshold"].as_f64().unwrap(),
        min_local: v["min_local"].as_u64().unwrap() as u32,
        gain: v["gain"].as_f64(),
    };
    p.validate().unwrap();
    p
}

fn check(reference_file: &str) {
    let path = ref_dir().join(reference_file);
    if !path.exists() {
        eprintln!("skipping: {} not found", path.display());
        return;
    }
    let reference: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let master = Path::new(reference["master"].as_str().unwrap());
    if !master.exists() {
        eprintln!("skipping: {} not found", master.display());
        return;
    }
    let nx = Nxmx::open(master).unwrap();
    let list = nx.experiments().unwrap();
    let panel = &list.detectors[0].panels[0];
    let pixel_mask = nx.static_mask().unwrap().map(|mut m| m.swap_remove(0));
    let static_mask = panel.static_mask(pixel_mask).unwrap();
    let mask = PixelMask {
        static_mask: static_mask.as_deref(),
        trusted_range: (panel.trusted_range[0], panel.trusted_range[1]),
    };
    let src = NexusImageSource::open(master).unwrap();
    let map = src.value_map();
    let (_, width) = src.shape();
    let variants = reference["variants"].as_array().unwrap();
    let mut failures = Vec::new();
    let mut checked = 0;
    for (frame, want) in reference["frames"].as_object().unwrap() {
        let values = map.values(&src.image(frame.parse().unwrap()).unwrap());
        for v in variants {
            let name = v["name"].as_str().unwrap();
            let p = params(v);
            let strong = match v["algorithm"].as_str().unwrap() {
                "dispersion" => reference::dispersion_mask(&values, width, &mask, &p),
                "dispersion_extended" => {
                    reference::dispersion_extended_mask(&values, width, &mask, &p)
                }
                a => panic!("unknown algorithm {a}"),
            };
            let idx: Vec<u32> = (0..strong.len())
                .filter(|&i| strong[i])
                .map(|i| i as u32)
                .collect();
            let mut h = Sha256::new();
            for i in &idx {
                h.update(i.to_le_bytes());
            }
            let w = &want[name];
            checked += 1;
            if format!("{:x}", h.finalize()) == w["sha256"].as_str().unwrap() {
                continue;
            }
            let mut msg = format!(
                "frame {frame} {name}: {} strong pixels, DIALS {}",
                idx.len(),
                w["n_strong"]
            );
            if let Some(list) = w["indices"].as_array() {
                let dials: Vec<u32> = list.iter().map(|i| i.as_u64().unwrap() as u32).collect();
                let only_q: Vec<_> = idx
                    .iter()
                    .filter(|i| dials.binary_search(i).is_err())
                    .collect();
                let only_d: Vec<_> = dials
                    .iter()
                    .filter(|i| idx.binary_search(i).is_err())
                    .collect();
                let show = |v: &[&u32]| {
                    v.iter()
                        .take(5)
                        .map(|&&i| format!("({}, {})", i as usize % width, i as usize / width))
                        .collect::<Vec<_>>()
                        .join(" ")
                };
                msg += &format!(
                    "; only quicken {} [{}], only DIALS {} [{}]",
                    only_q.len(),
                    show(&only_q),
                    only_d.len(),
                    show(&only_d)
                );
            }
            failures.push(msg);
        }
    }
    assert!(
        failures.is_empty(),
        "{}:\n{}",
        master.display(),
        failures.join("\n")
    );
    eprintln!("{}: {checked} masks identical", master.display());
}

#[test]
fn thaumatin() {
    check("thaumatin_threshold_masks.json");
}

#[test]
fn albion() {
    check("albion_threshold_masks.json");
}
