//! Cell and merged-intensity seeds for the EMC grid.

use std::{collections::BTreeMap, path::Path};

use quicken_index::symmetry::SpaceGroup;

use crate::{
    model::{Model, Radius, Storage},
    rng::Rng,
    symmetry::{b_matrix, laue_rotations},
};

/// Build a lattice seed. Equivalent MTZ measurements are averaged before
/// expanding by the space group and Friedel symmetry.
pub fn from_cell(
    cell: [f64; 6],
    group: &SpaceGroup,
    d_min: f64,
    radius: f64,
    sigma: f64,
    seed: u64,
    mtz: Option<(&Path, &str)>,
) -> Result<Model, String> {
    from_cell_with_step(
        cell,
        group,
        d_min,
        radius,
        sigma,
        None,
        Storage::Dense,
        seed,
        mtz,
    )
}

/// [`from_cell`] with a patch radius that may grow with |q|, on a grid with the given
/// voxel (Å⁻¹), or [`Model::default_step`], stored as `storage`.
#[allow(clippy::too_many_arguments)]
pub fn from_cell_with_step(
    cell: [f64; 6],
    group: &SpaceGroup,
    d_min: f64,
    radius: impl Into<Radius>,
    sigma: f64,
    step: Option<f64>,
    storage: Storage,
    seed: u64,
    mtz: Option<(&Path, &str)>,
) -> Result<Model, String> {
    let step = step.unwrap_or_else(|| Model::default_step(cell));
    let rotations = laue_rotations(group, &b_matrix(cell)?)?;
    let mut expanded = BTreeMap::<_, (f64, usize)>::new();
    if let Some((path, label)) = mtz {
        for (hkl, height) in mtz_heights(path, label)? {
            if hkl == [0; 3] || group.is_absent(hkl) {
                continue;
            }
            let mut equivalents = Vec::new();
            for op in &group.ops {
                let h = std::array::from_fn(|j| (0..3).map(|i| hkl[i] * op.r[i][j]).sum::<i32>());
                equivalents.extend([h, h.map(|x| -x)]);
            }
            equivalents.sort_unstable();
            equivalents.dedup();
            for h in equivalents {
                let (sum, count) = expanded.entry(h).or_default();
                *sum += f64::from(height);
                *count += 1;
            }
        }
        if expanded.is_empty() {
            return Err("seed MTZ contains no usable intensities".into());
        }
    }
    let asu =
        quicken_index::scale_asu::entry(&group.hall).ok_or("space group has no reciprocal ASU")?;
    let mut rng = Rng::new(seed);
    let mut random = BTreeMap::new();
    Model::gaussian_with(cell, d_min, radius, sigma, step, storage, &rotations, |h| {
        if group.is_absent(h) {
            return 0.;
        }
        if let Some(&(sum, count)) = expanded.get(&h) {
            return (sum / count as f64) as f32;
        }
        let h = asu.map(h, false);
        *random
            .entry(h)
            .or_insert_with(|| (0.1 + rng.uniform()) as f32)
    })
}

/// Read a merged MTZ intensity column (type J), keyed by Miller index.
pub fn mtz_heights(path: &Path, label: &str) -> Result<BTreeMap<[i32; 3], f32>, String> {
    let data = std::fs::read(path).map_err(|e| e.to_string())?;
    if data.len() < 80 || &data[..4] != b"MTZ " {
        return Err("invalid MTZ signature".into());
    }
    let little = match data[8] >> 4 {
        4 => true,
        1 => false,
        _ => return Err("unsupported MTZ machine stamp".into()),
    };
    let word = |v: &[u8]| {
        let bytes = v.try_into().unwrap();
        if little {
            u32::from_le_bytes(bytes)
        } else {
            u32::from_be_bytes(bytes)
        }
    };
    let header = (word(&data[4..8]) as usize)
        .checked_sub(1)
        .and_then(|v| v.checked_mul(4))
        .filter(|&v| (80..data.len()).contains(&v))
        .ok_or("invalid MTZ header offset")?;
    let mut dimensions = None;
    let mut columns = Vec::new();
    for line in data[header..].as_chunks::<80>().0 {
        let line = std::str::from_utf8(line).map_err(|_| "invalid MTZ header text")?;
        let fields: Vec<_> = line.split_whitespace().collect();
        match fields.as_slice() {
            ["NCOL", cols, rows, ..] => {
                dimensions = Some((
                    cols.parse::<usize>().map_err(|_| "invalid MTZ NCOL")?,
                    rows.parse::<usize>().map_err(|_| "invalid MTZ row count")?,
                ))
            }
            ["COLUMN", label, kind, ..] => columns.push((label.to_string(), kind.to_string())),
            ["END", ..] => break,
            _ => (),
        }
    }
    let (cols, rows) = dimensions.ok_or("missing MTZ dimensions")?;
    if cols != columns.len()
        || cols.checked_mul(rows).and_then(|x| x.checked_mul(4)) != Some(header - 80)
    {
        return Err("invalid MTZ reflection table dimensions".into());
    }
    let index = |label: &str, kind: &str| {
        columns
            .iter()
            .position(|(l, k)| l == label && k == kind)
            .ok_or_else(|| format!("missing MTZ column {label} ({kind})"))
    };
    let hkl = [index("H", "H")?, index("K", "H")?, index("L", "H")?];
    let intensity = index(label, "J")?;
    let mut heights = BTreeMap::new();
    for row in data[80..header].chunks_exact(cols * 4) {
        let read = |i| f32::from_bits(word(&row[i * 4..i * 4 + 4]));
        let indices = hkl.map(read);
        if indices
            .iter()
            .any(|&h| !h.is_finite() || h.fract() != 0. || h.abs() > 1e6)
        {
            return Err("invalid MTZ Miller index".into());
        }
        let height = read(intensity);
        if height.is_finite() {
            heights.insert(indices.map(|h| h as i32), height.max(0.));
        }
    }
    Ok(heights)
}
