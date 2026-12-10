//! `output.checkpoints`: the per-pass state of a `quicken scale` run as JSON,
//! for `tools/parity/compare_scale_pipeline.py` to compare against the DIALS
//! captures (`scale_pal.py capturefits` and `capture5a`), and against a
//! reference for `tools/parity/compare_scale_reference.py` (`scale_reference.py
//! capture`).
//!
//! Rows are keyed by `(pair, row)`: the input pair ordinal and the row of the
//! pair's reflection file. Files:
//!
//! - `fit-N.json`: the weight policy, the crystal (against a reference; null
//!   for a joint fit), starting and final parameter vectors, the refinery
//!   journal and stop reason, and the fit rows in Ih-table order (`pair`,
//!   `row`, `intensity`, `variance`, `weight`, and the reference `ih`).
//! - `outlier-N.json`: the round scope (`joint`, `target` against a reference,
//!   or `dataset` with its identifier), the weight policy and per row `pair`, `row`, `intensity`,
//!   `g`, `weight` and the round's `outlier` mask, in input order.
//! - `error-N.json`: the seed, status, message, fitted `(a, b)`, the cycle
//!   count and whether `a` converged.
//! - `checkpoints.json`: the file counts, and the resolved `small_scale_cutoff`
//!   against a reference.

use std::io::{BufWriter, Write};
use std::path::Path;

use quicken::scaling::pipeline::{OutlierScope, Trace, WeightPolicy};
use quicken::scaling::{Prepared, SourceRow};
use serde_json::{Value, json};

fn policy(p: WeightPolicy) -> Value {
    match p {
        WeightPolicy::InvVar => json!("invvar"),
        WeightPolicy::ErrorModel(a, b) => json!([a, b]),
    }
}

fn keys(source: &[SourceRow]) -> (Vec<usize>, Vec<usize>) {
    source.iter().map(|s| (s.pair, s.row)).unzip()
}

fn save(dir: &Path, name: &str, value: &Value) -> Result<(), String> {
    let path = dir.join(name);
    let file = std::fs::File::create(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = BufWriter::new(file);
    serde_json::to_writer(&mut out, value)
        .map_err(|e| e.to_string())
        .and_then(|()| out.flush().map_err(|e| e.to_string()))
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// Write the trace to `dir` (created if missing).
/// `small_scale_cutoff` is recorded in `checkpoints.json` when scaling against a
/// reference (where Auto resolves from the data).
/// The reference table as `reference.json` (`miller_index`, `intensity`,
/// `variance` or null for a model), with the model's d_min and wavelength:
/// the table DIALS' `create_datastructures_for_reference_file` returns.
pub fn write_reference(
    dir: &Path,
    table: &quicken::reference::ReferenceTable,
    model: &quicken::reference::ModelOptions,
) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    save(
        dir,
        "reference.json",
        &json!({
            "miller_index": table.hkl,
            "intensity": table.intensity,
            "variance": table.variance,
            "d_min": model.d_min,
            "wavelength": model.wavelength,
        }),
    )
}

pub fn write(
    dir: &Path,
    prepared: &Prepared,
    trace: &Trace,
    small_scale_cutoff: Option<f64>,
) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for (n, fit) in trace.fits.iter().enumerate() {
        let r = &fit.refinement;
        let (pair, row) = keys(&fit.source);
        let steps: Vec<Value> = r
            .journal
            .iter()
            .enumerate()
            .map(|(i, j)| {
                json!({
                    "step": i,
                    "num_reflections": j.num_reflections,
                    "objective": j.objective,
                    "rmsd": j.rmsd,
                    "parameter_vector": j.parameter_vector,
                })
            })
            .collect();
        save(
            dir,
            &format!("fit-{n}.json"),
            &json!({
                "policy": policy(fit.policy),
                "dataset": fit.dataset.map(|j| prepared.datasets[j].identifier.clone()),
                "initial_param": fit.initial,
                "final_param": r.x,
                "n_steps": r.journal.len(),
                "reason": r.reason,
                "steps": steps,
                "rows": {
                    "pair": pair,
                    "row": row,
                    "intensity": fit.intensity,
                    "variance": fit.variance,
                    "weight": fit.weight,
                    "ih": fit.ih,
                },
            }),
        )?;
    }
    for (n, round) in trace.outliers.iter().enumerate() {
        let (scope, dataset) = match round.scope {
            OutlierScope::Joint => ("joint", Value::Null),
            OutlierScope::Target => ("target", Value::Null),
            OutlierScope::Dataset(d) => ("dataset", json!(prepared.datasets[d].identifier)),
        };
        let (pair, row) = keys(&round.source);
        save(
            dir,
            &format!("outlier-{n}.json"),
            &json!({
                "scope": scope,
                "dataset": dataset,
                "policy": policy(round.policy),
                "pair": pair,
                "row": row,
                "intensity": round.intensity,
                "g": round.g,
                "weight": round.weight,
                "outlier": round.outlier,
            }),
        )?;
    }
    for (n, fit) in trace.error_fits.iter().enumerate() {
        let o = &fit.outcome;
        save(
            dir,
            &format!("error-{n}.json"),
            &json!({
                "seed": [fit.seed.0, fit.seed.1],
                "status": o.status,
                "error": o.error,
                "a": o.final_a,
                "b": o.final_b,
                "cycles": o.cycles,
                "converged": o.converged,
            }),
        )?;
    }
    save(
        dir,
        "checkpoints.json",
        &json!({
            "n_fits": trace.fits.len(),
            "n_outlier_rounds": trace.outliers.len(),
            "n_error_fits": trace.error_fits.len(),
            "small_scale_cutoff": small_scale_cutoff,
        }),
    )
}
