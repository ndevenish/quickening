//! Spot parity with `dials.find_spots` on serial data (PLAN M5, docs/validation.md §2):
//! the staged references (`dispersion_extended` mask → labelling → measurement → filters)
//! give exactly the spots in DIALS' `strong.refl`, column for column and in file order.
//!
//! Needs the albion data and `albion_strong_spots.json` from
//! `tools/parity/strong_spots.py`; skipped when absent.

mod common;

use std::path::Path;

use common::{Input, ref_dir};
use quicken_spotfinder::filter::SpotFilter;
use quicken_spotfinder::measure::{DialsFilter, Measured};
use quicken_spotfinder::{Dispersion, reference};
use serde_json::{Value, json};

/// The `.refl` columns of a quicken spot on image `frame`, as the reference file has them.
fn columns(m: &Measured, frame: usize) -> Value {
    let z = frame as i64;
    json!({
        "bbox": [m.bbox[0], m.bbox[1], m.bbox[2], m.bbox[3], z, z + 1],
        "n_signal": m.n_signal,
        "intensity": m.intensity,
        "intensity_variance": m.intensity_variance(),
        "xyz": [m.centroid[0], m.centroid[1], frame as f64 + 0.5],
        "xyz_variance": m.variance,
    })
}

#[test]
fn albion() {
    let path = ref_dir().join("albion_strong_spots.json");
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
    let input = Input::open(master);
    let filter = DialsFilter {
        min_spot_size: SpotFilter::auto_min_spot_size(&input.panel_type),
        max_spot_size: 1000,
        max_separation: Some(2.0),
    };
    let p = Dispersion::default();
    let mut failures = Vec::new();
    let mut n_spots = 0;
    for (frame, want) in reference["frames"].as_object().unwrap() {
        let frame: usize = frame.parse().unwrap();
        let values = input.values(frame);
        let strong = reference::dispersion_extended_mask(&values, input.width, &input.mask(), &p);
        let got: Vec<Value> = reference::dials_spots(&strong, &values, input.width, &filter)
            .iter()
            .map(|m| columns(m, frame))
            .collect();
        let want: Vec<Value> = want
            .as_array()
            .unwrap()
            .iter()
            .map(|s| {
                let mut s = s.clone();
                let o = s.as_object_mut().unwrap();
                o.remove("id");
                o.remove("flags");
                s
            })
            .collect();
        n_spots += want.len();
        if got.len() != want.len() {
            failures.push(format!(
                "frame {frame}: {} spots, DIALS {}",
                got.len(),
                want.len()
            ));
        }
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            if g != w {
                failures.push(format!(
                    "frame {frame} spot {i}:\n  quicken {g}\n  DIALS   {w}"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    eprintln!("{n_spots} spots identical");
}
