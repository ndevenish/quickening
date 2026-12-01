//! Run the first DIALS-refinery refinement pass and emit the checkpoint for
//! tools/parity/compare_scale_refine.py.
//!
//! Arguments: alternating .expt/.refl pairs, then `initial-models.json` and
//! optional `--drop-mask <file>` with one "pair row" per line (the DIALS
//! cold-start group-outlier mask, refl-file rows) and `--nproc <n>` (the
//! DIALS `scaling_options.nproc` block count).
//!
//! JSON lines: a header object with the run summary, one
//! `[step, num_reflections, objective, rmsd, parameter_vector]` per journal
//! row, then one `[pair, row, h, k, l, g]` per fit row at the final vector.

use std::collections::HashSet;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use quicken::scaling::objective::KbObjective;
use quicken::scaling::prepare_pairs;
use quicken::scaling::refinery::{self, Refinement};
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct Component {
    parameters: Vec<f64>,
}

#[derive(Deserialize)]
struct Model {
    scale: Component,
    decay: Component,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut drop_mask = None;
    let mut nproc = 8usize;
    let mut pos = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--drop-mask" => {
                i += 1;
                drop_mask = Some(PathBuf::from(&args[i]));
            }
            "--nproc" => {
                i += 1;
                nproc = args[i].parse()?;
            }
            other => pos.push(other),
        }
        i += 1;
    }
    if pos.len() < 3 || (pos.len() - 1) % 2 != 0 {
        return Err("expected alternating .expt/.refl pairs and initial-models.json".into());
    }
    let n_pairs = (pos.len() - 1) / 2;
    let pairs: Vec<_> = (0..n_pairs)
        .map(|j| (PathBuf::from(&pos[2 * j]), PathBuf::from(&pos[2 * j + 1])))
        .collect();
    let models: Vec<Model> = serde_json::from_slice(&std::fs::read(pos[2 * n_pairs])?)?;
    let mut prepared = prepare_pairs(&pairs)?;
    if prepared.datasets.len() != models.len() {
        return Err("initial-models.json does not match the inputs".into());
    }
    if let Some(mask) = &drop_mask {
        let drop: HashSet<(usize, usize)> = std::fs::read_to_string(mask)?
            .lines()
            .filter_map(|line| {
                let mut it = line.split_whitespace();
                let (pair, row) = it.next().zip(it.next())?;
                Some((pair.parse().ok()?, row.parse().ok()?))
            })
            .collect();
        for dataset in &mut prepared.datasets {
            for obs in &mut dataset.observations {
                if drop.contains(&(obs.source.pair, obs.source.row)) {
                    obs.initial_outlier = true;
                }
            }
        }
    }
    let mut x0 = Vec::with_capacity(2 * models.len());
    for model in &models {
        if model.scale.parameters.len() != 1 || model.decay.parameters.len() != 1 {
            return Err("expected one k and one B per dataset".into());
        }
        x0.push(model.scale.parameters[0]);
        x0.push(model.decay.parameters[0]);
    }
    let mut obj = KbObjective::build(&prepared, false, nproc)?;
    let refn: Refinement = refinery::refine(&mut obj, &x0, refinery::RMSD_TOLERANCE)?;
    let mut out = BufWriter::new(std::io::stdout().lock());
    writeln!(
        out,
        "{}",
        json!({
            "n_rows": obj.n_rows, "n_blocks": obj.n_blocks, "n_datasets": obj.n_datasets,
            "n_steps": refn.iterations, "reason": refn.reason,
            "initial_param": x0, "final_param": refn.x,
            "function_calls": refn.function_calls,
        })
    )?;
    for (step, row) in refn.journal.iter().enumerate() {
        writeln!(
            out,
            "{}",
            json!([
                step,
                row.num_reflections,
                row.objective,
                row.rmsd,
                row.parameter_vector
            ])
        )?;
    }
    // Refresh the per-row scales at the fitted point.
    obj.evaluate(&refn.x);
    for r in 0..obj.n_rows {
        let [h, k, l] = obj.asu[r];
        writeln!(
            out,
            "{}",
            json!([obj.source[r].pair, obj.source[r].row, h, k, l, obj.g[r]])
        )?;
    }
    out.flush()?;
    Ok(())
}
