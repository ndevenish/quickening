//! Emit the Quickening outlier-rejection checkpoint for one captured pass, for
//! tools/parity/compare_scale_outlier.py.
//!
//! Argument: a `outlier-pass-N-input.json` file (the DIALS-captured Ih-table
//! state: per-row key, group id, intensity, model scale g, weight and
//! variance, plus zmax/emax/scope, the per-row ASU indices, the scaling
//! subset, the per-crystal unit cell and the space-group hall symbol). The
//! example rebuilds the group structure, runs the "simple" normalised-deviation
//! rejection AND the E² (emax) rejection (`quasi_normalisation`), and prints a
//! JSON object with the outlier keys (as `[pair, source_row]`) in Ih-table
//! row order.

use std::io::Write;

use quicken::scaling::outlier::{build_row_csr, e2_outliers, norm_dev_outliers};
use quicken_index::scale_asu;
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct Input {
    n_rows: usize,
    #[serde(default)]
    n_groups: usize,
    zmax: f64,
    #[serde(default = "ten")]
    emax: f64,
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
    /// ASU indices ([h, k, l]) per row (packet-3 `scale_asu` output).
    asu: Vec<[i32; 3]>,
    /// The scaling subset (input-side) per row.
    subset: Vec<bool>,
    /// The unaveraged per-crystal unit cell (a, b, c, alpha, beta, gamma).
    unit_cell: Vec<f64>,
    /// The crystal's space group hall symbol.
    space_group: String,
}

fn ten() -> f64 {
    10.0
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
        ("asu", input.asu.len()),
        ("subset", input.subset.len()),
    ] {
        if values != input.n_rows {
            return Err(format!(
                "input array {name} has {values} rows, expected {}",
                input.n_rows
            )
            .into());
        }
    }
    if input.unit_cell.len() != 6 {
        return Err(format!(
            "input unit_cell has {} entries, expected 6",
            input.unit_cell.len()
        )
        .into());
    }
    let mut unit_cell = [0.0f64; 6];
    unit_cell.copy_from_slice(&input.unit_cell);
    let asu = scale_asu::entry(&input.space_group).ok_or_else(|| {
        format!("no asymmetric unit for {}", input.space_group)
    })?;

    let (offsets, members) = build_row_csr(&input.group);
    let norm_dev = norm_dev_outliers(
        &input.intensity,
        &input.g,
        &input.weight,
        &offsets,
        &members,
        input.zmax,
    );
    // E² rejection (`as_miller_array`): the miller array holds the unscaled
    // intensities — the Ih-table intensity divided by the model scale `g` —
    // exactly as DIALS builds it.
    let unscaled: Vec<f64> = (0..input.intensity.len())
        .map(|i| input.intensity[i] / input.g[i])
        .collect();
    let e2 = e2_outliers(&input.asu, &unscaled, unit_cell, asu, input.emax)?;

    let union: Vec<bool> = (0..norm_dev.len())
        .map(|i| norm_dev[i] || e2[i])
        .collect();
    let active: Vec<bool> = (0..norm_dev.len())
        .map(|i| input.subset[i] && !union[i])
        .collect();

    let keys = |mask: &[bool]| {
        (0..mask.len())
            .filter(|&i| mask[i])
            .map(|i| json!([input.key_pair[i], input.key_source[i]]))
            .collect::<Vec<_>>()
    };

    // Groups emptied by the active selection: a group with no active member.
    // The ASU of each emptied group is the ASU of its first member (ascending
    // row order), exactly as the DIALS capture computes it.
    let n_groups = offsets.len().saturating_sub(1);
    let mut active_counts = vec![0usize; n_groups];
    for (i, &act) in active.iter().enumerate() {
        if act {
            active_counts[input.group[i] as usize] += 1;
        }
    }
    // First member (ascending row order) per group.
    let mut first_member = vec![usize::MAX; n_groups];
    for (i, &g) in input.group.iter().enumerate() {
        let g = g as usize;
        if first_member[g] == usize::MAX {
            first_member[g] = i;
        }
    }
    let groups_emptied: Vec<[i32; 3]> = (0..n_groups)
        .filter(|&g| active_counts[g] == 0)
        .filter_map(|g| {
            let m = first_member[g];
            (m != usize::MAX).then(|| input.asu[m])
        })
        .collect();

    let out = json!({
        "n_rows": input.n_rows,
        "n_groups": input.n_groups,
        "zmax": input.zmax,
        "emax": input.emax,
        "scope": input.scope,
        "norm_dev": keys(&norm_dev),
        "e2": keys(&e2),
        "union": keys(&union),
        "subset": keys(&input.subset),
        "active": keys(&active),
        "groups_emptied": groups_emptied,
    });
    let mut stdout = std::io::stdout().lock();
    writeln!(stdout, "{out}")?;
    stdout.flush()?;
    Ok(())
}
