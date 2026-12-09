//! French–Wilson amplitudes of given merged intensities, for
//! tools/parity/compare_merge_fw.py (merge plan, packet 6): DIALS' French–Wilson input
//! in, quicken's amplitudes out, so the amplitudes are checked apart from the merge.
//!
//!   merge_french_wilson < cases.json > amplitudes.json
//!
//! `cases.json`: a list of cases, each `name`, `unit_cell` (six numbers),
//! `space_group_hall`, `anomalous`, `min_reflections`, `fallback_to_flat_prior`, and
//! per merged reflection `hkl`, `intensity` and `sigma` (with `anomalous`, a row per
//! Friedel side, the minus side at the negated ASU index). `amplitudes.json`: per case
//! `name` and either `error` or `method`, `n_rejected`, and `F`, `Fanom`, `dano` (each
//! null or `hkl`, `f`, `sigma`).
//!
//! Build with `pixi run build --example merge_french_wilson`.

use std::io::Read;

use quicken::merging::cell::Cell;
use quicken::merging::french_wilson::{Amplitudes, Method, Settings, truncate};
use quicken::merging::state::Merged;
use quicken_index::scale_asu;
use quicken_index::symmetry::SpaceGroup;
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
struct Case {
    name: String,
    unit_cell: [f64; 6],
    space_group_hall: String,
    anomalous: bool,
    min_reflections: usize,
    fallback_to_flat_prior: bool,
    hkl: Vec<[i32; 3]>,
    intensity: Vec<f64>,
    sigma: Vec<f64>,
}

fn amplitudes(a: Option<&Amplitudes>) -> Value {
    a.map_or(
        Value::Null,
        |a| json!({"hkl": a.hkl, "f": a.f, "sigma": a.sigma}),
    )
}

fn run(case: &Case) -> Result<Value, String> {
    let cell = Cell::new(case.unit_cell)?;
    let group = SpaceGroup::from_name(&format!("hall:{}", case.space_group_hall))?;
    let asu = scale_asu::entry(&case.space_group_hall)
        .ok_or_else(|| format!("{}: no ASU table", case.space_group_hall))?;
    let merged = Merged {
        hkl: case.hkl.clone(),
        intensity: case.intensity.clone(),
        sigma: case.sigma.clone(),
        n: vec![1; case.hkl.len()],
    };
    let settings = Settings {
        min_reflections: case.min_reflections,
        fallback_to_flat_prior: case.fallback_to_flat_prior,
    };
    let t = truncate(&merged, case.anomalous, &cell, &group, asu, settings)?;
    Ok(json!({
        "method": match t.method {
            Method::FrenchWilson => "french_wilson",
            Method::FlatPrior => "flat_prior",
        },
        "n_rejected": t.n_rejected,
        "F": amplitudes(Some(&t.amplitudes)),
        "Fanom": amplitudes(t.anomalous.as_ref()),
        "dano": amplitudes(t.dano.as_ref()),
    }))
}

fn main() {
    let mut input = String::new();
    std::io::stdin()
        .read_to_string(&mut input)
        .expect("reading the cases");
    let cases: Vec<Case> = serde_json::from_str(&input).expect("cases JSON");
    let out: Vec<Value> = cases
        .iter()
        .map(|case| {
            let mut v = run(case).unwrap_or_else(|e| json!({"error": e}));
            v["name"] = json!(case.name);
            v
        })
        .collect();
    println!("{}", serde_json::to_string(&out).expect("amplitudes JSON"));
}
