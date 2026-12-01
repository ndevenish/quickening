//! Emit the Quickening outlier-rejection checkpoint for one captured pass, for
//! tools/parity/compare_scale_outlier.py.
//!
//! Argument: a `outlier-pass-N-input.json` file (the DIALS-captured Ih-table
//! state: per-row key, group id, intensity, model scale g, weight and
//! variance, plus zmax/emax/scope). The example rebuilds the group structure
//! and runs the "simple" normalised-deviation rejection, printing a JSON
//! object with the outlier keys (as `[pair, source_row]`) in Ih-table row
//! order.

use std::io::Write;

use quicken::scaling::outlier::{build_row_csr, norm_dev_outliers};
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct Input {
    n_rows: usize,
    #[serde(default)]
    n_groups: usize,
    zmax: f64,
    #[serde(default)]
    scope: String,
    key_pair: Vec<u64>,
    key_source: Vec<u64>,
    group: Vec<u32>,
    intensity: Vec<f64>,
    g: Vec<f64>,
    weight: Vec<f64>,
    #[serde(default)]
    variance: Vec<f64>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("usage: scale_outlier <outlier-pass-N-input.json>")?;
    let input: Input = serde_json::from_slice(&std::fs::read(path)?)?;
    for (name, values) in [
        ("key_pair", input.key_pair.len()),
        ("key_source", input.key_source.len()),
        ("group", input.group.len()),
        ("intensity", input.intensity.len()),
        ("g", input.g.len()),
        ("weight", input.weight.len()),
        ("variance", input.variance.len()),
    ] {
        if values != input.n_rows {
            return Err(format!(
                "input array {name} has {values} rows, expected {}",
                input.n_rows
            )
            .into());
        }
    }
    let (offsets, members) = build_row_csr(&input.group);
    let norm_dev = norm_dev_outliers(
        &input.intensity,
        &input.g,
        &input.weight,
        &offsets,
        &members,
        input.zmax,
    );
    let keys = |mask: &[bool]| {
        (0..mask.len())
            .filter(|&i| mask[i])
            .map(|i| json!([input.key_pair[i], input.key_source[i]]))
            .collect::<Vec<_>>()
    };
    let out = json!({
        "n_rows": input.n_rows,
        "n_groups": input.n_groups,
        "zmax": input.zmax,
        "scope": input.scope,
        "norm_dev": keys(&norm_dev),
    });
    let mut stdout = std::io::stdout().lock();
    writeln!(stdout, "{out}")?;
    stdout.flush()?;
    Ok(())
}
