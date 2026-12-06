//! Write an MTZ file from a dump of another one, for tools/parity/mtz_roundtrip.py
//! (merge plan, packet 3): the dump's header values and columns go through
//! `quicken_reflection::mtz` unchanged, so the output can be compared byte for byte
//! with the file the dump came from.
//!
//!   mtz_rewrite <header.json> <data.f32> <out.mtz>
//!
//! `header.json`: `title`, `history` (lines), `cell` (6 numbers), `hall` (the space
//! group's Hall symbol), `datasets` (after the base dataset: `project`, `crystal`,
//! `dataset`, `wavelength`), `columns` (`label`, `type`, `dataset`; `H`, `K`, `L` first).
//! `data.f32`: the rows, little-endian `f32`, one value per column.
//!
//! Build with `pixi run build --example mtz_rewrite`.

use quicken::merging::mtz::mtz_symmetry;
use quicken_reflection::mtz::{Mtz, MtzColumn, MtzDataset};
use serde::Deserialize;

#[derive(Deserialize)]
struct Dataset {
    project: String,
    crystal: String,
    dataset: String,
    wavelength: f64,
}

#[derive(Deserialize)]
struct Column {
    label: String,
    #[serde(rename = "type")]
    kind: char,
    dataset: usize,
}

#[derive(Deserialize)]
struct Header {
    title: String,
    history: Vec<String>,
    cell: [f64; 6],
    hall: String,
    datasets: Vec<Dataset>,
    columns: Vec<Column>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [header, data, out] = args.as_slice() else {
        return Err("usage: mtz_rewrite <header.json> <data.f32> <out.mtz>".into());
    };
    let h: Header = serde_json::from_slice(&std::fs::read(header)?)?;
    let raw = std::fs::read(data)?;
    let values: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let ncol = h.columns.len();
    if ncol < 3
        || h.columns[..3]
            .iter()
            .map(|c| c.label.as_str())
            .ne(["H", "K", "L"])
    {
        return Err("the first columns must be H, K, L".into());
    }
    let column = |j: usize| values.iter().skip(j).step_by(ncol).copied();
    let hkl: Vec<[i32; 3]> = column(0)
        .zip(column(1))
        .zip(column(2))
        .map(|((a, b), c)| [a as i32, b as i32, c as i32])
        .collect();
    let mtz = Mtz {
        title: h.title,
        history: h.history,
        cell: h.cell,
        symmetry: mtz_symmetry(&h.hall)?,
        datasets: h
            .datasets
            .into_iter()
            .map(|d| MtzDataset {
                project: d.project,
                crystal: d.crystal,
                dataset: d.dataset,
                wavelength: d.wavelength,
            })
            .collect(),
        hkl,
        columns: h.columns[3..]
            .iter()
            .enumerate()
            .map(|(j, c)| MtzColumn {
                label: c.label.clone(),
                kind: c.kind,
                dataset: c.dataset,
                values: column(j + 3).collect(),
            })
            .collect(),
    };
    mtz.write_to_file(out)?;
    Ok(())
}
