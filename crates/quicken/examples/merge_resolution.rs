//! The CC½ resolution fit on given shells, for tools/parity/compare_merge_resolution.py
//! (merge plan, packet 5): DIALS' per-shell CC½ in, quicken's fit out, so the fit is
//! checked apart from the half split.
//!
//!   merge_resolution < cases.json > fits.json
//!
//! `cases.json`: a list of cases, each `name`, and per shell (iotbx's order, lowest
//! resolution first) `d_min`, `cc_one_half` and `n_refl`. `fits.json`: per case `name`
//! and either `error` (the fit failed, DIALS' `RuntimeError`) or `d_min` (null for no
//! limit), `d_star_sq`, `y_fit`, `params`, `info` and `nfev`.
//!
//! Build with `pixi run build --example merge_resolution`.

use std::io::Read;

use quicken::merging::resolution::{CC_HALF_LIMIT, Shell, resolution_cc_half};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
struct Case {
    name: String,
    d_min: Vec<f64>,
    cc_one_half: Vec<f64>,
    n_refl: Vec<u64>,
}

fn main() {
    let mut input = String::new();
    std::io::stdin()
        .read_to_string(&mut input)
        .expect("reading the cases");
    let cases: Vec<Case> = serde_json::from_str(&input).expect("cases JSON");
    let fits: Vec<Value> = cases
        .iter()
        .map(|case| {
            let shells: Vec<Shell> = (0..case.d_min.len())
                .map(|i| Shell {
                    d_min: case.d_min[i],
                    cc_one_half: case.cc_one_half[i],
                    n_refl: case.n_refl[i],
                })
                .collect();
            match resolution_cc_half(&shells, CC_HALF_LIMIT) {
                Ok(fit) => json!({
                    "name": case.name,
                    "d_min": fit.d_min,
                    "d_star_sq": fit.d_star_sq,
                    "y_fit": fit.y_fit,
                    "params": fit.params,
                    "info": fit.info,
                    "nfev": fit.nfev,
                }),
                Err(e) => json!({"name": case.name, "error": e}),
            }
        })
        .collect();
    println!("{}", serde_json::to_string(&fits).expect("fits JSON"));
}
