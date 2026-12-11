//! Reference intensities for scaling against a reference (`scaling_options.reference`):
//! read from a merged data file, or computed from an atomic model as DIALS'
//! `dials.util.reference` does with mmtbx.
//!
//! The result is the table DIALS' `create_datastructures_for_reference_file` builds:
//! Miller indices, intensities and, for a data file, variances (σ², rows with
//! σ² ≤ 0 dropped). With `anomalous=False` an anomalous array is first merged to a
//! non-anomalous one, as `intensities.as_non_anomalous_array().merge_equivalents()`.

pub mod eltbx;
pub mod fcalc;
pub mod mask;
pub mod pdb;
pub mod structure;

use std::path::Path;

use quicken_index::scale_asu;
use quicken_index::symmetry::SpaceGroup;
use quicken_reflection::mtz::read::{self as mtz_read, MtzFile};

use structure::Structure;

/// The reference table.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceTable {
    pub hkl: Vec<[i32; 3]>,
    pub intensity: Vec<f64>,
    /// σ² for a data file; `None` for a model (DIALS then uses 1.0).
    pub variance: Option<Vec<f64>>,
}

impl ReferenceTable {
    /// The `variance` of row `i` as DIALS' target table holds it (1.0 for a model).
    pub fn variance_of(&self, i: usize) -> f64 {
        self.variance.as_ref().map_or(1.0, |v| v[i])
    }

    pub fn len(&self) -> usize {
        self.hkl.len()
    }

    pub fn is_empty(&self) -> bool {
        self.hkl.is_empty()
    }
}

/// A reference miller array before the table is built: possibly anomalous, with the
/// space group it is merged in.
#[derive(Debug, Clone)]
struct MillerArray {
    hall: String,
    anomalous: bool,
    hkl: Vec<[i32; 3]>,
    data: Vec<f64>,
    sigmas: Option<Vec<f64>>,
}

/// What a model reference is computed with: DIALS'
/// `create_datastructures_for_reference_file` arguments.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelOptions {
    /// The mean beam wavelength of the data (Å); 0 for none (no Sasaki f′/f″).
    pub wavelength: f64,
    /// The high-resolution limit: the smallest `d` in the data.
    pub d_min: f64,
    /// Bulk-solvent scale and B (`reference_model.k_sol`, `b_sol`).
    pub k_sol: f64,
    pub b_sol: f64,
}

/// The reference table from a file, as `intensities_from_reference_file` dispatches on
/// the extension. A `.pdb` model is computed with `model`.
pub fn reference_table(
    path: &Path,
    anomalous: bool,
    model: &ModelOptions,
) -> Result<ReferenceTable, String> {
    let name = path.to_string_lossy();
    let array = if name.ends_with(".mtz") {
        let mtz = mtz_read::read(path).map_err(|e| e.to_string())?;
        intensities_from_mtz(&mtz).map_err(|e| format!("{}: {e}", path.display()))?
    } else if name.ends_with(".pdb") {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        model_intensities(&text, model).map_err(|e| format!("{}: {e}", path.display()))?
    } else if name.ends_with(".cif") {
        return Err(format!(
            "{}: mmCIF references are not implemented in quicken (use an MTZ or PDB file)",
            path.display()
        ));
    } else {
        return Err(format!(
            "{}: unrecognised reference format (expected .pdb, .cif or .mtz)",
            path.display()
        ));
    };
    table_from_array(array, anomalous)
}

/// Finish the table: merge to non-anomalous if needed, then take σ² and drop σ² ≤ 0.
fn table_from_array(array: MillerArray, anomalous: bool) -> Result<ReferenceTable, String> {
    let array = if !anomalous && array.anomalous {
        merge_non_anomalous(&array)?
    } else {
        array
    };
    let MillerArray {
        hkl, data, sigmas, ..
    } = array;
    let Some(sigmas) = sigmas else {
        return Ok(ReferenceTable {
            hkl,
            intensity: data,
            variance: None,
        });
    };
    let mut table = ReferenceTable {
        hkl: Vec::new(),
        intensity: Vec::new(),
        variance: Some(Vec::new()),
    };
    let variance = table.variance.as_mut().unwrap();
    for ((h, i), s) in hkl.into_iter().zip(data).zip(sigmas) {
        // DIALS' `sigmas() ** 2` is libm `pow(σ, 2)`, which is not always `σ·σ`
        // (glibc differs by an ulp for some σ), so call pow too. The exponent is
        // opaque because LLVM otherwise rewrites `powf(s, 2.0)` as `s * s`.
        let v = s.powf(std::hint::black_box(2.0));
        if v > 0.0 {
            table.hkl.push(h);
            table.intensity.push(i);
            variance.push(v);
        }
    }
    if table.hkl.is_empty() {
        return Err("No reflections with positive sigma remain after filtering".into());
    }
    Ok(table)
}

/// DIALS' `intensity_array_from_mtz_file`: the first complete label set of
/// `I(±)`, `I`, `IMEAN`, `IOBS`, then `F(±)`, `F`, `FOBS` (squared, σ(F²) = 2Fσ(F)).
fn intensities_from_mtz(mtz: &MtzFile) -> Result<MillerArray, String> {
    const INTENSITIES: &[&[&str]] = &[
        &["I(+)", "SIGI(+)", "I(-)", "SIGI(-)"],
        &["I", "SIGI"],
        &["IMEAN", "SIGIMEAN"],
        &["IOBS", "SIGIOBS"],
    ];
    const AMPLITUDES: &[&[&str]] = &[
        &["F(+)", "SIGF(+)", "F(-)", "SIGF(-)"],
        &["F", "SIGF"],
        &["FOBS", "SIGFOBS"],
    ];
    let hall = mtz_space_group(mtz)?;
    let indices = mtz.miller_indices().map_err(|e| e.to_string())?;
    let present = |labels: &[&str]| labels.iter().all(|l| mtz.column(l).is_some());
    let (labels, square) = INTENSITIES
        .iter()
        .map(|l| (*l, false))
        .chain(AMPLITUDES.iter().map(|l| (*l, true)))
        .find(|(l, _)| present(l))
        .ok_or("Unable to extract intensity array from mtz file")?;
    let column = |label: &str| &mtz.column(label).unwrap().values;
    let mut array = MillerArray {
        hall,
        anomalous: labels.len() == 4,
        hkl: Vec::new(),
        data: Vec::new(),
        sigmas: Some(Vec::new()),
    };
    // iotbx's extraction: per row, the + observation then the − one (at −h), each
    // where both its value and its σ are present.
    let pairs: Vec<(&Vec<f32>, &Vec<f32>, i32)> = labels
        .chunks(2)
        .zip([1, -1])
        .map(|(p, sign)| (column(p[0]), column(p[1]), sign))
        .collect();
    for (row, h) in indices.iter().enumerate() {
        for &(values, sigmas, sign) in &pairs {
            let (v, s) = (values[row], sigmas[row]);
            if v.is_nan() != s.is_nan() {
                return Err(format!(
                    "Inconsistent observation/sigma pair in columns {} at hkl {h:?}",
                    labels.join(", ")
                ));
            }
            if v.is_nan() {
                continue;
            }
            array.hkl.push(h.map(|x| sign * x));
            let (v, s) = (f64::from(v), f64::from(s));
            if square {
                // cctbx f_as_f_sq: F², σ(F²) = 2Fσ(F) (σ² when F = 0).
                array.data.push(v * v);
                array
                    .sigmas
                    .as_mut()
                    .unwrap()
                    .push(if v == 0.0 { s * s } else { 2.0 * v * s });
            } else {
                array.data.push(v);
                array.sigmas.as_mut().unwrap().push(s);
            }
        }
    }
    Ok(array)
}

/// Intensities from a model, as DIALS' `intensity_array_from_pdb_model_file`:
/// `xray_structure_simple()`, Sasaki f′/f″ at the wavelength, then mmtbx's
/// `fmodel_from_xray_structure` with `high_resolution = d_min`: F_calc (cctbx's
/// FFT algorithm) on the complete set to `d_min` (anomalous when any f″ ≠ 0),
/// plus `k_mask·F_mask` with `k_mask = k_sol·exp(−b_sol·s²)`, `s² = 1/d²/4`,
/// and `I = |F|²`.
fn model_intensities(text: &str, model: &ModelOptions) -> Result<MillerArray, String> {
    let mut structure = pdb::read(text)?;
    if model.wavelength != 0.0 {
        pdb::set_inelastic_form_factors(&mut structure, model.wavelength)?;
    }
    let anomalous = structure.has_anomalous();
    let hkl = complete_set(&structure, anomalous, model.d_min)?;
    let f_calc = fcalc::f_calc(&structure, &hkl, model.d_min)?;
    let f_mask = mask::f_mask(&structure, &hkl, model.d_min)?;
    let data = hkl
        .iter()
        .zip(f_calc.iter().zip(&f_mask))
        .map(|(&h, (fc, fm))| {
            let d = structure.cell.d(h);
            let ss = 1.0 / (d * d) / 4.0;
            let k_mask = model.k_sol * (-model.b_sol * ss).exp();
            // std::abs(complex) is hypot; as_intensity_array squares it.
            let f = (fc[0] + fm[0] * k_mask).hypot(fc[1] + fm[1] * k_mask);
            f * f
        })
        .collect();
    Ok(MillerArray {
        hall: structure.hall.clone(),
        anomalous,
        hkl,
        data,
        sigmas: None,
    })
}

/// cctbx `miller.build_set(symmetry, anomalous, d_min)`: every index in the
/// asymmetric unit with `0 < d*² ≤ 1/d_min²` that is not systematically absent.
fn complete_set(
    structure: &Structure,
    anomalous: bool,
    d_min: f64,
) -> Result<Vec<[i32; 3]>, String> {
    if d_min.is_nan() || d_min <= 0.0 {
        return Err("Resolution limit must be greater than zero.".into());
    }
    let group = SpaceGroup::from_name(&format!("hall:{}", structure.hall))?;
    let asu = scale_asu::entry(&structure.hall)
        .ok_or_else(|| format!("no asymmetric unit for space group {}", structure.hall))?;
    let max_sq = 1.0 / (d_min * d_min);
    // |h_i| = |d*·a_i| ≤ |a_i|/d_min.
    let bound: [i32; 3] =
        std::array::from_fn(|i| (structure.cell.params[i] / d_min).floor() as i32 + 1);
    let mut out = Vec::new();
    for h in -bound[0]..=bound[0] {
        for k in -bound[1]..=bound[1] {
            for l in -bound[2]..=bound[2] {
                let hkl = [h, k, l];
                let d_star_sq = structure.cell.d_star_sq(hkl);
                if d_star_sq == 0.0 || d_star_sq > max_sq {
                    continue;
                }
                if asu.map(hkl, anomalous) == hkl && !group.is_absent(hkl) {
                    out.push(hkl);
                }
            }
        }
    }
    Ok(out)
}

/// Intensities to simulate from (`quicken sim`, docs/sim.md §2): an asymmetric-unit
/// array with its space group and cell.
#[derive(Debug, Clone)]
pub struct SimIntensities {
    pub hall: String,
    pub cell: [f64; 6],
    pub anomalous: bool,
    pub hkl: Vec<[i32; 3]>,
    pub intensity: Vec<f64>,
    /// What the values came from (MTZ column labels, or "F_calc + F_mask").
    pub source: String,
}

/// The MTZ labels tried, in order, when none are given: intensities, then amplitudes.
const SIM_LABELS: &[&str] = &[
    "I(+)", "I", "IMEAN", "IOBS", "F(+)", "F", "FP", "FOBS", "F-obs", "F-model", "FC",
];

/// Intensities from an MTZ file (column `labels`, or the first of [`SIM_LABELS`]
/// present; `X(+)` pairs with `X(-)`) or a PDB model (F_calc plus bulk solvent to
/// `d_min`, with Sasaki f′/f″ at `wavelength`), for simulation.
pub fn sim_intensities(
    path: &Path,
    labels: Option<&str>,
    wavelength: f64,
    d_min: f64,
    k_sol: f64,
    b_sol: f64,
) -> Result<SimIntensities, String> {
    let name = path.to_string_lossy().to_lowercase();
    let at = |e: String| format!("{}: {e}", path.display());
    if name.ends_with(".pdb") || name.ends_with(".ent") {
        let text = std::fs::read_to_string(path).map_err(|e| at(e.to_string()))?;
        let cell = pdb::read(&text).map_err(at)?.cell.params;
        let a = model_intensities(
            &text,
            &ModelOptions {
                wavelength,
                d_min,
                k_sol,
                b_sol,
            },
        )
        .map_err(at)?;
        return Ok(SimIntensities {
            hall: a.hall,
            cell,
            anomalous: a.anomalous,
            hkl: a.hkl,
            intensity: a.data,
            source: "F_calc + F_mask".into(),
        });
    }
    if !name.ends_with(".mtz") {
        return Err(at("expected a .pdb or .mtz file".into()));
    }
    let mtz = mtz_read::read(path).map_err(|e| at(e.to_string()))?;
    let hall = mtz_space_group(&mtz).map_err(at)?;
    let label = match labels {
        Some(l) => {
            if mtz.column(l).is_none() {
                return Err(at(format!("no column {l}")));
            }
            l.to_string()
        }
        None => SIM_LABELS
            .iter()
            .find(|l| mtz.column(l).is_some())
            .ok_or_else(|| {
                at(format!(
                    "no intensity or amplitude column (tried {}); set structure.labels",
                    SIM_LABELS.join(", ")
                ))
            })?
            .to_string(),
    };
    let minus = label
        .strip_suffix("(+)")
        .map(|stem| format!("{stem}(-)"))
        .filter(|m| mtz.column(m).is_some());
    let square = mtz
        .column(&label)
        .is_some_and(|c| matches!(c.kind, 'F' | 'G'));
    let indices = mtz.miller_indices().map_err(|e| at(e.to_string()))?;
    let mut out = SimIntensities {
        hall,
        cell: mtz.cell,
        anomalous: minus.is_some(),
        hkl: Vec::new(),
        intensity: Vec::new(),
        source: match &minus {
            Some(m) => format!("{label}, {m}"),
            None => label.clone(),
        },
    };
    let mut columns = vec![(&mtz.column(&label).unwrap().values, 1)];
    if let Some(m) = &minus {
        columns.push((&mtz.column(m).unwrap().values, -1));
    }
    for (row, h) in indices.iter().enumerate() {
        for &(values, sign) in &columns {
            let v = f64::from(values[row]);
            if v.is_nan() {
                continue;
            }
            out.hkl.push(h.map(|x| sign * x));
            out.intensity.push(if square { v * v } else { v });
        }
    }
    if out.hkl.is_empty() {
        return Err(at(format!("column {label} has no values")));
    }
    Ok(out)
}

/// numpy's `mean` of the experiments' wavelengths (DIALS' `np.mean`): numpy's
/// pairwise summation, then division by the count.
pub fn mean_wavelength(values: &[f64]) -> f64 {
    pairwise_sum(values) / values.len() as f64
}

/// numpy `pairwise_sum` for contiguous doubles (block size 128, eight
/// accumulators).
fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for &v in a {
            res += v;
        }
        res
    } else if n <= 128 {
        let mut r = [0.0f64; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

/// The Hall symbol of an MTZ file's space group (its `SYMINF` name, else number).
fn mtz_space_group(mtz: &MtzFile) -> Result<String, String> {
    let group = if !mtz.space_group_name.is_empty() {
        SpaceGroup::from_name(&mtz.space_group_name)
    } else if mtz.space_group_number > 0 {
        SpaceGroup::from_name(&mtz.space_group_number.to_string())
    } else {
        Err("the MTZ file has no space group".into())
    }?;
    Ok(group.hall)
}

/// cctbx `as_non_anomalous_array().merge_equivalents()`: map to the non-anomalous ASU,
/// stably sort by index, and merge each group (`merge_equivalents_obs` with σ, inverse
/// variance weights, `sigma_dynamic_range` 1e-6 and the internal variance;
/// `merge_equivalents_real`, the plain mean, without).
fn merge_non_anomalous(array: &MillerArray) -> Result<MillerArray, String> {
    let asu = scale_asu::entry(&array.hall)
        .ok_or_else(|| format!("no asymmetric unit for space group {}", array.hall))?;
    let mapped: Vec<[i32; 3]> = array.hkl.iter().map(|&h| asu.map(h, false)).collect();
    let mut order: Vec<usize> = (0..mapped.len()).collect();
    order.sort_by_key(|&i| mapped[i]);
    let mut out = MillerArray {
        hall: array.hall.clone(),
        anomalous: false,
        hkl: Vec::new(),
        data: Vec::new(),
        sigmas: array.sigmas.as_ref().map(|_| Vec::new()),
    };
    let mut start = 0;
    while start < order.len() {
        let h = mapped[order[start]];
        let end = start + order[start..].partition_point(|&i| mapped[i] == h);
        let group = &order[start..end];
        out.hkl.push(h);
        match &array.sigmas {
            None => {
                let mut sum = array.data[group[0]];
                for &i in &group[1..] {
                    sum += array.data[i];
                }
                out.data.push(sum / group.len() as f64);
            }
            Some(sigmas) => {
                let (mean, sigma) = merge_obs(group.iter().map(|&i| (array.data[i], sigmas[i])));
                out.data.push(mean);
                out.sigmas.as_mut().unwrap().push(sigma);
            }
        }
        start = end;
    }
    Ok(out)
}

/// One group of cctbx `merge_equivalents_obs` (`use_internal_variance=True`).
fn merge_obs(group: impl Iterator<Item = (f64, f64)> + Clone) -> (f64, f64) {
    let max_sigma = group
        .clone()
        .fold(0.0f64, |m, (_, s)| if m < s { s } else { m });
    let threshold = max_sigma * 1e-6;
    let mut values = Vec::new();
    let mut weights = Vec::new();
    let mut last_sigma = 0.0;
    for (v, s) in group {
        if s > threshold {
            values.push(v);
            weights.push(1.0 / (s * s));
            last_sigma = s;
        }
    }
    match values.len() {
        0 => (0.0, 0.0),
        1 => (values[0], last_sigma),
        n => {
            // scitbx mean_and_variance with weights, as the aarch64 builds of
            // cctbx (GCC and clang) compile it: `af::sum_sq` and the `Σv·w`
            // accumulation are contracted to fused multiply-adds, the squared
            // deviations and the variance denominator are not (checked against
            // DIALS' reference tables; x86-64 builds without FMA differ in the
            // last bit).
            let mut sum_w = 0.0f64;
            let mut sum_w_sq = 0.0f64;
            for &w in &weights {
                sum_w += w;
                sum_w_sq = w.mul_add(w, sum_w_sq);
            }
            let mut sum_wv = 0.0f64;
            for (v, w) in values.iter().zip(&weights) {
                sum_wv = v.mul_add(*w, sum_wv);
            }
            let mean = sum_wv / sum_w;
            let mut sum_wd = 0.0f64;
            for (v, w) in values.iter().zip(&weights) {
                let d = v - mean;
                sum_wd += (d * d) * w;
            }
            let wvariance = sum_w / (sum_w * sum_w - sum_w_sq) * sum_wd;
            (mean, (wvariance / n as f64).max(1.0 / sum_w).sqrt())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_friedel_mates_with_weights() {
        let array = MillerArray {
            hall: "P 2ac 2ab".into(),
            anomalous: true,
            hkl: vec![[1, 2, 3], [-1, -2, -3], [0, 0, 2]],
            data: vec![10.0, 14.0, 5.0],
            sigmas: Some(vec![1.0, 2.0, 0.5]),
        };
        let table = table_from_array(array, false).unwrap();
        assert_eq!(table.hkl, [[0, 0, 2], [1, 2, 3]]);
        assert_eq!(table.intensity[0], 5.0);
        let mean = 14.0f64.mul_add(0.25, 10.0 * 1.0) / 1.25;
        assert_eq!(table.intensity[1], mean);
        let v = table.variance.unwrap();
        assert_eq!(v[0], 0.25);
        assert!(v[1] >= 1.0 / 1.25);
    }

    #[test]
    fn drops_non_positive_sigmas() {
        let array = MillerArray {
            hall: "P 2ac 2ab".into(),
            anomalous: false,
            hkl: vec![[1, 2, 3], [0, 0, 2]],
            data: vec![10.0, 5.0],
            sigmas: Some(vec![0.0, 0.5]),
        };
        let table = table_from_array(array, false).unwrap();
        assert_eq!(table.hkl, [[0, 0, 2]]);
    }
}
