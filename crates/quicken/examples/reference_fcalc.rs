//! Compute cctbx-style FFT structure factors for a structure given as JSON, for
//! `tools/parity/gen_fcalc_oracle.py`.
//!
//!     reference_fcalc <input.json> <output.npy|output.json>
//!
//! The input holds `cell` (a, b, c, α, β, γ), `hall`, `scatterers` (`label`,
//! `scattering_type`, `site`, `occupancy`, `u_iso`, `u_star` or null, `fp`,
//! `fdp`, `multiplicity`), `indices` and `d_min`. The output is F as `(re, im)`
//! rows: an `(n, 2)` float64 `.npy`, or JSON `{"f": [[re, im], ...]}`. The
//! sampling statistics and the run time are printed as JSON on stdout.

use std::time::Instant;

use quicken::reference::fcalc;
use quicken::reference::structure::{Scatterer, Structure, UnitCell};
use serde_json::{Value, json};

fn f64s(v: &Value, what: &str) -> Result<Vec<f64>, String> {
    v.as_array()
        .ok_or_else(|| format!("{what}: not an array"))?
        .iter()
        .map(|x| x.as_f64().ok_or_else(|| format!("{what}: not a number")))
        .collect()
}

fn read(path: &str) -> Result<(Structure, Vec<[i32; 3]>, f64), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
    let cell: [f64; 6] = f64s(&v["cell"], "cell")?
        .try_into()
        .map_err(|_| "cell: need 6 numbers")?;
    let scatterers = v["scatterers"]
        .as_array()
        .ok_or("scatterers: not an array")?
        .iter()
        .map(|s| {
            let num = |k: &str| s[k].as_f64().ok_or_else(|| format!("scatterer {k}"));
            Ok(Scatterer {
                label: s["label"].as_str().unwrap_or("").to_string(),
                scattering_type: s["scattering_type"]
                    .as_str()
                    .ok_or("scattering_type")?
                    .to_string(),
                site: f64s(&s["site"], "site")?.try_into().map_err(|_| "site")?,
                occupancy: num("occupancy")?,
                u_iso: num("u_iso")?,
                u_star: if s["u_star"].is_null() {
                    None
                } else {
                    Some(
                        f64s(&s["u_star"], "u_star")?
                            .try_into()
                            .map_err(|_| "u_star")?,
                    )
                },
                fp: num("fp")?,
                fdp: num("fdp")?,
                multiplicity: s["multiplicity"].as_u64().ok_or("multiplicity")? as usize,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let indices = v["indices"]
        .as_array()
        .ok_or("indices: not an array")?
        .iter()
        .map(|h| {
            let h: Vec<i32> = h
                .as_array()
                .ok_or("index")?
                .iter()
                .map(|x| x.as_i64().map(|x| x as i32).ok_or("index"))
                .collect::<Result<_, _>>()?;
            h.try_into().map_err(|_| "index: need 3".to_string())
        })
        .collect::<Result<Vec<[i32; 3]>, String>>()?;
    let structure = Structure {
        cell: UnitCell::new(cell)?,
        hall: v["hall"].as_str().ok_or("hall")?.to_string(),
        scatterers,
    };
    Ok((structure, indices, v["d_min"].as_f64().ok_or("d_min")?))
}

fn write_npy(path: &str, f: &[[f64; 2]]) -> Result<(), String> {
    let mut header = format!(
        "{{'descr': '<f8', 'fortran_order': False, 'shape': ({}, 2), }}",
        f.len()
    );
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len() + f.len() * 16);
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for v in f.iter().flatten() {
        out.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, out).map_err(|e| format!("{path}: {e}"))
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, output] = args.as_slice() else {
        return Err("usage: reference_fcalc <input.json> <output.npy|output.json>".into());
    };
    let (structure, indices, d_min) = read(input)?;
    let start = Instant::now();
    let (f, stats) = fcalc::f_calc_with_stats(&structure, &indices, d_min)?;
    let seconds = start.elapsed().as_secs_f64();
    if output.ends_with(".npy") {
        write_npy(output, &f)?;
    } else {
        let text = json!({ "f": f }).to_string();
        std::fs::write(output, text).map_err(|e| format!("{output}: {e}"))?;
    }
    let report = json!({
        "seconds": seconds,
        "d_min": stats.d_min,
        "n_real": stats.n_real,
        "u_base": stats.u_base,
        "u_min": stats.u_min,
        "u_extra": stats.u_extra,
        "rho_cutoff": stats.rho_cutoff,
        "anomalous": stats.anomalous,
        "n_contributing_scatterers": stats.n_contributing_scatterers,
        "n_anomalous_scatterers": stats.n_anomalous_scatterers,
        "exp_table_size": stats.exp_table_size,
        "max_sampling_box_n_points": stats.max_sampling_box_n_points,
        "sum_sampling_box_n_points": stats.sum_sampling_box_n_points,
        "max_sampling_box_edges": stats.max_sampling_box_edges,
        "excessive_sampling_radius_i_seqs": stats.excessive_sampling_radius_i_seqs,
    });
    println!("{report}");
    Ok(())
}
