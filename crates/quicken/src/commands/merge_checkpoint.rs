//! `output.checkpoints`: the intermediate arrays of a `quicken merge` run, for
//! `tools/parity/compare_merge.py` to compare against the DIALS captures
//! (`tools/parity/merge_pal.py`). NumPy `.npy` files, one array each:
//!
//! - `rows_*`: the observations that passed the filter and lie inside the
//!   resolution limits, in input order: `source` (the input pair's ordinal),
//!   `row` (the row of its reflection file; the first row for combined
//!   partials), `hkl`, `intensity`, `sigma`, `partiality`, `d` and `half`.
//! - `merged_*` and, with `anomalous`, `merged_anom_*`: `hkl`, `intensity`,
//!   `sigma`, `n`, in slot order.
//! - `checkpoints.json`: the cell, space group, settings and counts.
//! - `statistics.json`: the merging statistics, normal (`stats`) and
//!   anomalous (`anom_stats`), in the layout of `merge_pal.py`'s captures,
//!   and `resolution`: how the limit was chosen (`source`), the CC½ `fit`
//!   (or its `error`), the limit `d_min`, and the statistics `cut` at it (or
//!   `cut_error`, why they failed).
//! - `half_*`, with `output.additional_stats`: the half datasets (`hkl`,
//!   `intensity1/2` and `sigma1/2`, NaN for a half with no observation,
//!   `n1/2`), in slot order.
//! - `fw_F_*`, and with `anomalous` `fw_Fanom_*` and `fw_dano_*`, with
//!   `truncate`: the amplitudes, F± and DANO (`hkl`, `f`, `sigma`), and
//!   `checkpoints.json`'s `truncate`: the method and counts.
//! - `rfree_*`, with `r_free_flags.generate`: each merged reflection's `hkl`
//!   (slot order), `flag` and `class` (the lattice-symmetry class the flag is
//!   drawn for), and `checkpoints.json`'s `r_free_flags` (`flag_max`, `n_set`,
//!   `lattice_symmetry_order`).
//!   `checkpoints.json`'s `wilson_b`: the Wilson B, or null.
//!
//! Nothing here depends on the thread count, so two runs' directories can be
//! compared byte for byte.

use std::io::{BufWriter, Write};
use std::path::Path;

use quicken::merging::Kept;
use quicken::merging::french_wilson::{Amplitudes, Method, Truncated};
use quicken::merging::state::{Merged, Resolution, State};
use quicken::merging::statistics::Statistics;
use serde_json::{Value, json};

/// A little-endian element type NumPy can read.
trait Element: Copy {
    const DESCR: &'static str;
    fn put(self, out: &mut Vec<u8>);
}

macro_rules! element {
    ($($t:ty => $descr:literal),*) => {$(
        impl Element for $t {
            const DESCR: &'static str = $descr;
            fn put(self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
        }
    )*};
}
element!(u8 => "|u1", u32 => "<u4", u64 => "<u8", i32 => "<i4", f64 => "<f8");

/// Write `rows` of `W` elements as a `.npy` (version 1.0) array of shape
/// `(N,)` for `W = 1`, else `(N, W)`.
fn npy<T: Element, const W: usize>(
    dir: &Path,
    name: &str,
    rows: impl ExactSizeIterator<Item = [T; W]>,
) -> Result<(), String> {
    let path = dir.join(format!("{name}.npy"));
    let shape = if W == 1 {
        format!("({},)", rows.len())
    } else {
        format!("({}, {W})", rows.len())
    };
    let mut header = format!(
        "{{'descr': '{}', 'fortran_order': False, 'shape': {shape}, }}",
        T::DESCR
    );
    // The data starts on a 64-byte boundary; the header ends with a newline.
    let unpadded = 10 + header.len() + 1;
    header.push_str(&" ".repeat(unpadded.next_multiple_of(64) - unpadded));
    header.push('\n');
    let mut bytes = Vec::with_capacity(10 + header.len() + rows.len() * W * size_of::<T>());
    bytes.extend_from_slice(b"\x93NUMPY\x01\x00");
    bytes.extend_from_slice(&(header.len() as u16).to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    for row in rows {
        for x in row {
            x.put(&mut bytes);
        }
    }
    std::fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))
}

fn merged(dir: &Path, prefix: &str, m: &Merged) -> Result<(), String> {
    npy(dir, &format!("{prefix}_hkl"), m.hkl.iter().copied())?;
    npy(
        dir,
        &format!("{prefix}_intensity"),
        m.intensity.iter().map(|&x| [x]),
    )?;
    npy(
        dir,
        &format!("{prefix}_sigma"),
        m.sigma.iter().map(|&x| [x]),
    )?;
    npy(dir, &format!("{prefix}_n"), m.n.iter().map(|&x| [x]))
}

fn amplitudes(dir: &Path, prefix: &str, a: &Amplitudes) -> Result<(), String> {
    npy(dir, &format!("{prefix}_hkl"), a.hkl.iter().copied())?;
    npy(dir, &format!("{prefix}_f"), a.f.iter().map(|&x| [x]))?;
    npy(
        dir,
        &format!("{prefix}_sigma"),
        a.sigma.iter().map(|&x| [x]),
    )
}

/// The R-free flags of the merged reflections.
pub struct Free<'a> {
    pub hkl: &'a [[i32; 3]],
    pub flags: &'a [i32],
    pub classes: &'a [[i32; 3]],
    pub flag_max: i64,
    pub n_set: usize,
    pub lattice_order: usize,
}

/// Packet 7's outputs.
pub struct Extra<'a> {
    pub wilson_b: Option<f64>,
    pub free: Option<Free<'a>>,
}

/// Write the checkpoints to `dir` (created if missing). `kept` is every
/// merged observation; the rows written are those inside `resolution`.
/// `statistics`: the merging statistics, with the resolution estimate's JSON
/// for `statistics.json`'s `resolution`. `truncated`: the amplitudes.
#[allow(clippy::too_many_arguments)]
pub fn write(
    dir: &Path,
    inputs: &[String],
    state: &State,
    kept: &[Kept],
    resolution: Resolution,
    block_rows: usize,
    statistics: Option<(&Statistics, Value)>,
    truncated: Option<&Truncated>,
    extra: &Extra,
) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let cell = state.cell()?;
    let rows: Vec<(&Kept, f64)> = kept
        .iter()
        .map(|k| (k, cell.d(k.observation.hkl)))
        .filter(|(_, d)| resolution.contains(*d))
        .collect();
    npy(dir, "rows_source", rows.iter().map(|(k, _)| [k.source]))?;
    npy(dir, "rows_row", rows.iter().map(|(k, _)| [k.origin.row]))?;
    npy(dir, "rows_hkl", rows.iter().map(|(k, _)| k.observation.hkl))?;
    npy(
        dir,
        "rows_intensity",
        rows.iter().map(|(k, _)| [k.observation.intensity]),
    )?;
    npy(
        dir,
        "rows_sigma",
        rows.iter().map(|(k, _)| [k.observation.sigma]),
    )?;
    npy(
        dir,
        "rows_partiality",
        rows.iter().map(|(k, _)| [k.origin.partiality]),
    )?;
    npy(dir, "rows_d", rows.iter().map(|&(_, d)| [d]))?;
    npy(
        dir,
        "rows_half",
        rows.iter().map(|(k, _)| [k.observation.half]),
    )?;
    let normal = state.merged(false, resolution)?;
    merged(dir, "merged", &normal)?;
    let anomalous = if state.anomalous {
        let m = state.merged(true, resolution)?;
        merged(dir, "merged_anom", &m)?;
        Some(m.hkl.len())
    } else {
        None
    };
    if let Some(t) = truncated {
        amplitudes(dir, "fw_F", &t.amplitudes)?;
        if let Some(a) = &t.anomalous {
            amplitudes(dir, "fw_Fanom", a)?;
        }
        if let Some(d) = &t.dano {
            amplitudes(dir, "fw_dano", d)?;
        }
    }
    if let Some(f) = &extra.free {
        npy(dir, "rfree_hkl", f.hkl.iter().copied())?;
        npy(dir, "rfree_flag", f.flags.iter().map(|&x| [x]))?;
        npy(dir, "rfree_class", f.classes.iter().copied())?;
    }
    let c = &state.counts;
    let summary = json!({
        "inputs": inputs,
        "state_version": state.version,
        "unit_cell": state.unit_cell,
        "space_group_hall_symbol": state.space_group_hall,
        "anomalous": state.anomalous,
        "partiality_threshold": state.selection.partiality_threshold,
        "combine_partials": state.selection.combine_partials,
        "split": format!("{:?}", state.selection.split).to_lowercase(),
        "split_seed": state.selection.split_seed,
        "observed_d_star_sq": state.observed_d_star_sq,
        "d_min": resolution.d_min,
        "d_max": resolution.d_max,
        "block_rows": block_rows,
        "wavelength": state.wavelength,
        "crystals": state.identifiers.len(),
        "counts": {
            "rows": c.rows,
            "unassigned": c.unassigned,
            "bad_for_scaling": c.bad_for_scaling,
            "nonpositive_scale": c.nonpositive_scale,
            "nonpositive_variance": c.nonpositive_variance,
            "zero_partiality": c.zero_partiality,
            "combined_partials": c.combined_partials,
            "below_partiality": c.below_partiality,
            "observations": c.observations,
        },
        "rows_in_resolution": rows.len(),
        "unique_reflections": state.table.len(),
        "merged": normal.hkl.len(),
        "merged_anomalous": anomalous,
        "dynamic_range_reflections": state.dynamic_range_reflections(),
        "truncate": truncated.map(|t| json!({
            "method": match t.method {
                Method::FrenchWilson => "french_wilson",
                Method::FlatPrior => "flat_prior",
            },
            "n_input": t.n_input,
            "n_rejected": t.n_rejected,
            "n_amplitudes": t.amplitudes.hkl.len(),
            "n_anom_amplitudes": t.anomalous.as_ref().map(|a| a.hkl.len()),
            "n_dano": t.dano.as_ref().map(|d| d.hkl.len()),
        })),
        "wilson_b": extra.wilson_b,
        "r_free_flags": extra.free.as_ref().map(|f| json!({
            "flag_max": f.flag_max,
            "n_set": f.n_set,
            "lattice_symmetry_order": f.lattice_order,
        })),
    });
    write_json(&dir.join("checkpoints.json"), &summary)?;
    if let Some((s, resolution_estimate)) = statistics {
        let mut json = s.to_json();
        json["resolution"] = resolution_estimate;
        write_json(&dir.join("statistics.json"), &json)?;
        if let Some(h) = &s.half_datasets {
            npy(dir, "half_hkl", h.hkl.iter().copied())?;
            for k in 0..2 {
                let n = k + 1;
                let missing = |x: &Option<f64>| [x.unwrap_or(f64::NAN)];
                npy(
                    dir,
                    &format!("half_intensity{n}"),
                    h.intensity[k].iter().map(missing),
                )?;
                npy(
                    dir,
                    &format!("half_sigma{n}"),
                    h.sigma[k].iter().map(missing),
                )?;
                npy(dir, &format!("half_n{n}"), h.n[k].iter().map(|&x| [x]))?;
            }
        }
    }
    Ok(())
}

pub fn write_json(path: &Path, value: &serde_json::Value) -> Result<(), String> {
    let file = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = BufWriter::new(file);
    serde_json::to_writer_pretty(&mut out, value)
        .map_err(|e| e.to_string())
        .and_then(|()| {
            writeln!(out)
                .and_then(|()| out.flush())
                .map_err(|e| e.to_string())
        })
        .map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn npy_layout() {
        let dir = std::env::temp_dir().join(format!("quicken-npy-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        npy(&dir, "a", [[1i32, -2, 3], [4, 5, 6]].into_iter()).unwrap();
        let bytes = std::fs::read(dir.join("a.npy")).unwrap();
        assert_eq!(&bytes[..8], b"\x93NUMPY\x01\x00");
        let header_len = usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
        assert_eq!((10 + header_len) % 64, 0);
        let header = std::str::from_utf8(&bytes[10..10 + header_len]).unwrap();
        assert!(header.starts_with("{'descr': '<i4', 'fortran_order': False, 'shape': (2, 3), }"));
        assert!(header.ends_with('\n'));
        let data = &bytes[10 + header_len..];
        assert_eq!(data.len(), 24);
        assert_eq!(&data[4..8], &(-2i32).to_le_bytes());
        npy(&dir, "b", std::iter::empty::<[f64; 1]>()).unwrap();
        let bytes = std::fs::read(dir.join("b.npy")).unwrap();
        assert!(
            std::str::from_utf8(&bytes[10..])
                .unwrap()
                .contains("'shape': (0,)")
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
