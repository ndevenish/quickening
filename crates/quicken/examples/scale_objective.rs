//! Emit the joint KB objective checkpoint for
//! tools/parity/compare_scale_objective.py.
//!
//! Arguments: alternating .expt/.refl pairs, then `initial-models.json`,
//! `slots.json`, and the tag (`initial` or `perturbed`); optional
//! `--drop-mask <file>` with one "pair row" per line (the DIALS cold-start
//! group-outlier mask, refl-file rows), `--nproc <n>` (the DIALS
//! `scaling_options.nproc` block count), and `--x <file>` to evaluate at a
//! parameter vector (JSON array) instead of the tag rule.
//!
//! JSON lines: a header object, then one
//! `[pair, row, h, k, l, intensity, g, w, ih, residual, w_r2]` per fit row in
//! Ih-table order, then one `[h, k, l, sum_gi, sum_gsq]` per group in joint
//! ASU position order.

use std::collections::HashSet;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use quicken::scaling::objective::KbObjective;
use quicken::scaling::prepare_pairs;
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

#[derive(Deserialize)]
struct SlotComponent {
    name: String,
    global_start: usize,
}

#[derive(Deserialize)]
struct Slot {
    identifier: String,
    components: Vec<SlotComponent>,
}

#[allow(clippy::too_many_arguments)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut drop_mask = None;
    let mut nproc = 8usize;
    let mut x_override: Option<PathBuf> = None;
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
            "--x" => {
                i += 1;
                x_override = Some(PathBuf::from(&args[i]));
            }
            other => pos.push(other),
        }
        i += 1;
    }
    if pos.len() < 3 || (pos.len() - 3) % 2 != 0 {
        return Err(
            "expected alternating .expt/.refl pairs, initial-models.json, slots.json, tag".into(),
        );
    }
    let n_pairs = (pos.len() - 3) / 2;
    let pairs: Vec<_> = (0..n_pairs)
        .map(|j| (PathBuf::from(&pos[2 * j]), PathBuf::from(&pos[2 * j + 1])))
        .collect();
    let models: Vec<Model> = serde_json::from_slice(&std::fs::read(pos[2 * n_pairs])?)?;
    let slots: Vec<Slot> = serde_json::from_slice(&std::fs::read(pos[2 * n_pairs + 1])?)?;
    let tag = pos[2 * n_pairs + 2];
    let mut prepared = prepare_pairs(&pairs)?;
    if prepared.datasets.len() != models.len() || prepared.datasets.len() != slots.len() {
        return Err("initial-models.json/slots.json do not match the inputs".into());
    }
    for (dataset, slot) in prepared.datasets.iter().zip(&slots) {
        if dataset.identifier != slot.identifier {
            return Err(format!(
                "dataset order mismatch: {} vs {}",
                dataset.identifier, slot.identifier
            )
            .into());
        }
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
    // The fixed-vector rule of the parity contract: x0 from the initial
    // models; the perturbation is s = (j % 5) - 2 with k' = k(1 + 0.01 s) and
    // B' = B + 0.2 s via the slot map.
    let mut x0 = Vec::with_capacity(2 * models.len());
    for model in &models {
        if model.scale.parameters.len() != 1 || model.decay.parameters.len() != 1 {
            return Err("expected one k and one B per dataset".into());
        }
        x0.push(model.scale.parameters[0]);
        x0.push(model.decay.parameters[0]);
    }
    let x = match x_override {
        Some(path) => serde_json::from_slice(&std::fs::read(path)?)?,
        None => match tag {
            "initial" => x0.clone(),
            "perturbed" => {
                let mut x1 = x0.clone();
                for (j, slot) in slots.iter().enumerate() {
                    let s = (j as i32 % 5) - 2;
                    if s == 0 {
                        continue;
                    }
                    for comp in &slot.components {
                        match comp.name.as_str() {
                            "scale" => {
                                x1[comp.global_start] =
                                    x0[comp.global_start] * (1.0 + 0.01 * s as f64)
                            }
                            "decay" => {
                                x1[comp.global_start] = x0[comp.global_start] + 0.2 * s as f64
                            }
                            _ => {}
                        }
                    }
                }
                x1
            }
            other => return Err(format!("unknown tag {other}").into()),
        },
    };
    let mut obj = KbObjective::build(&prepared, false, nproc)?;
    let (f, grad) = obj.evaluate(&x);
    let mut out = BufWriter::new(std::io::stdout().lock());
    writeln!(
        out,
        "{}",
        json!({
            "n_rows": obj.n_rows, "n_blocks": obj.n_blocks, "n_datasets": obj.n_datasets,
            "f": f, "gradient": grad,
            "gradient_norm": grad.iter().map(|v| v * v).sum::<f64>().sqrt(),
            "param": x, "tag": tag,
        })
    )?;
    for r in 0..obj.n_rows {
        let [h, k, l] = obj.asu[r];
        writeln!(
            out,
            "{}",
            json!([
                obj.source[r].pair,
                obj.source[r].row,
                h,
                k,
                l,
                obj.intensity[r],
                obj.g[r],
                obj.weight[r],
                obj.ih[r],
                obj.residual[r],
                obj.weight[r] * (obj.residual[r] * obj.residual[r]),
            ])
        )?;
    }
    for c in 0..obj.group_asu.len() {
        let [h, k, l] = obj.group_asu[c];
        writeln!(
            out,
            "{}",
            json!([h, k, l, obj.group_sum_gi[c], obj.group_sum_gsq[c]])
        )?;
    }
    out.flush()?;
    Ok(())
}
