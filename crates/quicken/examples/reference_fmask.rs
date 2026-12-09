//! F_mask of an atomic model, for tools/parity/gen_fmask_oracle.py.
//!
//!     reference_fmask <case.json> <f_mask.npy|f_mask.json> [mask.npy]
//!
//! `case.json`: `{"cell": [a, b, c, α, β, γ], "hall": "...", "scatterers": [{"label",
//! "scattering_type", "site", "occupancy", "u_iso", "u_star" (or null), "fp", "fdp",
//! "multiplicity"}], "indices": [[h, k, l], …], "d_min": …}`. Writes F_mask as an
//! `(n, 2)` float64 `.npy` (or a JSON list of `[re, im]`), and optionally the
//! whole-cell solvent mask as a `(n0, n1, n2)` uint8 `.npy`. Prints the grid, the
//! solvent counts and the run time as JSON.

use std::io::Write;
use std::path::Path;

use quicken::reference::mask;
use quicken::reference::structure::{Scatterer, Structure, UnitCell};
use serde_json::{Value, json};

fn f(v: &Value) -> Result<f64, String> {
    v.as_f64()
        .ok_or_else(|| format!("expected a number, got {v}"))
}

fn structure_from_json(case: &Value) -> Result<Structure, String> {
    let cell: Vec<f64> = case["cell"]
        .as_array()
        .ok_or("cell")?
        .iter()
        .map(f)
        .collect::<Result<_, _>>()?;
    let cell = UnitCell::new(cell.try_into().map_err(|_| "cell needs 6 values")?)?;
    let scatterers = case["scatterers"]
        .as_array()
        .ok_or("scatterers")?
        .iter()
        .map(|s| {
            let site: Vec<f64> = s["site"]
                .as_array()
                .ok_or("site")?
                .iter()
                .map(f)
                .collect::<Result<_, _>>()?;
            let u_star = match &s["u_star"] {
                Value::Null => None,
                v => {
                    let u: Vec<f64> = v
                        .as_array()
                        .ok_or("u_star")?
                        .iter()
                        .map(f)
                        .collect::<Result<_, _>>()?;
                    Some(u.try_into().map_err(|_| "u_star needs 6 values")?)
                }
            };
            Ok(Scatterer {
                label: s["label"].as_str().unwrap_or("").to_string(),
                scattering_type: s["scattering_type"]
                    .as_str()
                    .ok_or("scattering_type")?
                    .to_string(),
                site: site.try_into().map_err(|_| "site needs 3 values")?,
                occupancy: f(&s["occupancy"])?,
                u_iso: f(&s["u_iso"])?,
                u_star,
                fp: f(&s["fp"])?,
                fdp: f(&s["fdp"])?,
                multiplicity: s["multiplicity"].as_u64().unwrap_or(1) as usize,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(Structure {
        cell,
        hall: case["hall"].as_str().ok_or("hall")?.trim().to_string(),
        scatterers,
    })
}

fn write_npy(path: &Path, descr: &str, shape: &[usize], bytes: &[u8]) -> std::io::Result<()> {
    let shape = match shape {
        [n] => format!("({n},)"),
        s => format!(
            "({})",
            s.iter()
                .map(|v| v.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
    out.write_all(b"\x93NUMPY\x01\x00")?;
    out.write_all(&(header.len() as u16).to_le_bytes())?;
    out.write_all(header.as_bytes())?;
    out.write_all(bytes)?;
    out.flush()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        return Err("usage: reference_fmask <case.json> <f_mask.npy|.json> [mask.npy]".into());
    }
    let case: Value = serde_json::from_slice(&std::fs::read(&args[0])?)?;
    let structure = structure_from_json(&case)?;
    let indices: Vec<[i32; 3]> = case["indices"]
        .as_array()
        .ok_or("indices")?
        .iter()
        .map(|h| {
            let v: Vec<i32> = h
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_i64().unwrap() as i32)
                .collect();
            [v[0], v[1], v[2]]
        })
        .collect();
    let d_min = f(&case["d_min"])?;

    let started = std::time::Instant::now();
    let fm = mask::f_mask(&structure, &indices, d_min)?;
    let seconds = started.elapsed().as_secs_f64();

    let out = Path::new(&args[1]);
    if out.extension().is_some_and(|e| e == "json") {
        std::fs::write(out, serde_json::to_vec(&fm)?)?;
    } else {
        let bytes: Vec<u8> = fm.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        write_npy(out, "<f8", &[fm.len(), 2], &bytes)?;
    }
    let m = mask::solvent_mask(&structure)?;
    if let Some(path) = args.get(2) {
        write_npy(Path::new(path), "|u1", &m.n_real, &m.data)?;
    }
    println!(
        "{}",
        json!({
            "n_real": m.n_real,
            "n_solvent": m.n_solvent,
            "n_accessible": m.n_accessible,
            "f_mask_seconds": seconds,
        })
    );
    Ok(())
}
