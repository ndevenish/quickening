//! Emit the Quickening error-model checkpoint for a captured pass (packet 5b),
//! for tools/parity/compare_scale_error_model.py.
//!
//! Two modes (distinguished by the input filename pattern and an explicit
//! second argument):
//!
//!   scale_error fit <error-pass-N-input.json>
//!       Read the DIALS-captured Ih-table state and run the error model
//!       refinement, printing a JSON object with the fitted a/b, fit status,
//!       population/binning details, sorted deviations and the filtered rows.
//!
//!   scale_error output <output-input.json>
//!       Read the DIALS-captured output state (per-scaler variance before,
//!       inverse-scale-factor variance, model scale, error model and
//!       var-cov non-zero count) and print the per-row adjusted variances
//!       (plus the echoed outlier flags — the output-side masks are not
//!       reconstructed here).
//!
//! Run with `pixi run cargo build --example scale_error`.

use std::io::Write;

use quicken::scaling::error_model::{self, InputData};
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct OutputScaler {
    identifier: String,
    error_model: Vec<f64>,
    var_cov_non_zeroes: usize,
    intensity: Vec<f64>,
    variance_before: Vec<f64>,
    isfv_before: Vec<f64>,
    g: Vec<f64>,
    outlier_before: Vec<bool>,
}

#[derive(Deserialize)]
struct GlobalSection {
    error_model: Vec<f64>,
    intensity: Vec<f64>,
    variance: Vec<f64>,
}

#[derive(Deserialize)]
struct OutputInput {
    n_scalers: usize,
    scalers: Vec<OutputScaler>,
    #[serde(default)]
    global: Option<GlobalSection>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        return Err("usage: scale_error fit <error-pass-N-input.json> | scale_error output <output-input.json>".into());
    }
    let mode = args[1].as_str();
    let path = args[2].clone();
    let text = std::fs::read_to_string(&path)?;
    match mode {
        "fit" => {
            let input: InputData = serde_json::from_str(&text)?;
            let outcome = error_model::fit_error_model(&input);
            let filtered_rows: Vec<u64> = outcome.filtered_rows.iter().map(|&r| r as u64).collect();
            let filtered_keys: Vec<[u64; 2]> = outcome
                .filtered_rows
                .iter()
                .map(|&r| [input.key_pair[r] as u64, input.key_source[r] as u64])
                .collect();
            let out = json!({
                "mode": "fit",
                "status": outcome.status,
                "error": outcome.error,
                "final_a": outcome.final_a,
                "final_b": outcome.final_b,
                "n_filtered": outcome.n_filtered,
                "bin_boundaries": outcome.bin_boundaries,
                "refl_per_bin": outcome.refl_per_bin,
                "mean_intensities": outcome.mean_intensities,
                "bin_variances": outcome.bin_variances,
                "initial_variances": outcome.initial_variances,
                "sortedx": outcome.sortedx,
                "sortedy": outcome.sortedy,
                "filtered_rows": filtered_rows,
                "filtered_keys": filtered_keys,
                "filtered_internal_group": outcome.filtered_internal_group,
            });
            let mut stdout = std::io::stdout().lock();
            writeln!(stdout, "{out}")?;
            stdout.flush()?;
        }
        "output" => {
            let input: OutputInput = serde_json::from_str(&text)?;
            if input.scalers.len() != input.n_scalers {
                return Err(format!(
                    "input has {} scalers, expected {}",
                    input.scalers.len(),
                    input.n_scalers
                )
                .into());
            }
            let mut scalers = Vec::with_capacity(input.scalers.len());
            for s in &input.scalers {
                if s.error_model.len() != 2 {
                    return Err(format!(
                        "scaler {:?} has {} error model values",
                        s.identifier,
                        s.error_model.len()
                    )
                    .into());
                }
                let expected = s.intensity.len();
                if s.variance_before.len() != expected
                    || s.isfv_before.len() != expected
                    || s.g.len() != expected
                    || s.outlier_before.len() != expected
                {
                    return Err(format!(
                        "scaler {:?} has inconsistent array lengths",
                        s.identifier
                    )
                    .into());
                }
                let variance_after = error_model::output_adjusted_variance(
                    s.error_model[0],
                    s.error_model[1],
                    &s.variance_before,
                    &s.intensity,
                    &s.isfv_before,
                    &s.g,
                    s.var_cov_non_zeroes,
                );
                scalers.push(json!({
                    "identifier": s.identifier,
                    "variance_after": variance_after,
                    "outlier_after": s.outlier_before.clone(),
                }));
            }
            let global_weights = if let Some(g) = &input.global {
                if g.error_model.len() != 2 {
                    return Err("global error_model must have 2 values".into());
                }
                if g.intensity.len() != g.variance.len() {
                    return Err("global intensity/variance length mismatch".into());
                }
                let adjusted = error_model::output_adjusted_variance(
                    g.error_model[0],
                    g.error_model[1],
                    &g.variance,
                    &g.intensity,
                    &[],
                    &[],
                    0,
                );
                adjusted.iter().map(|v| 1.0 / v).collect::<Vec<f64>>()
            } else {
                Vec::new()
            };
            let out = json!({
                "mode": "output",
                "n_scalers": input.n_scalers,
                "scalers": scalers,
                "global_weights": global_weights,
            });
            let mut stdout = std::io::stdout().lock();
            writeln!(stdout, "{out}")?;
            stdout.flush()?;
        }
        other => return Err(format!("unknown mode {other:?}").into()),
    }
    Ok(())
}
