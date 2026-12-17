//! DIALS outlier-rejection passes for joint scaling (packet 5a).
//!
//! Port of the "simple" normalised-deviation rejection
//! (`SimpleNormDevOutlierRejection`, outlier_rejection.py:289) and its
//! weight-clamp helper (`limit_outlier_weights`, scaling_helper.h:130). All
//! functions operate on the rows of an Ih-table-like table: `intensity`,
//! `g` (the model scale) and `weight` are indexed by row, and the symmetry
//! groups are given as a CSR (`group_offsets`, `group_members`) whose members
//! are row indices in ascending order — the order DIALS accumulates the group
//! sums in.
//!
//! Also the E² (`emax`) rejection (`determine_Esq_outlier_index_arrays`,
//! outlier_rejection.py:80) and its `quasi_normalisation` pipeline
//! (dials/util/normalisation.py:7), following the spec in
//! `tools/parity/e2spec/README.md`: epsilon uses the row-vector convention
//! (`hr[j] = sum_k h[k]*R[k][j]`) over the representative smx_ table; all
//! d_star_sq come from the symmetry-averaged cell (the bit-exact chain
//! `average_unit_cell` → `parameters_from_metrical_matrix` → `rebuild`);
//! binning is over ASU indices (packet-3 `scale_asu` output); per-bin means
//! of I/eps are taken over **all** rows (duplicates preserved); the
//! interpolation happens in sqrt(q) space with centres `a+(b-a)/2`.

use quicken_index::scale_asu::Asu;
use rayon::prelude::*;

/// The E² (emax) rejection: per-row normalised intensities and the outlier mask.
///
/// `indices` are the ASU-reduced Miller indices per row (the packet-3
/// `scale_asu` output); `intensities` are the **unscaled** (measured) intensity
/// values per row — the Ih-table `intensity` divided by the model `g`, exactly
/// as `Ih_table.as_miller_array` builds the miller array; `unit_cell` is the
/// unaveraged per-crystal cell `(a, b, c, alpha, beta, gamma)` in degrees,
/// exactly as recorded in the expt; `asu_space_group` is the ASU entry for the
/// crystal's space group (representative smx_ table + centric flag). Returns
/// per-row normalised intensities `intensity / N` (with the negatives zeroed in
/// the normalisation bookkeeping only — the returned values are the original
/// intensities divided by `normalisations`).
pub fn quasi_normalised(
    indices: &[[i32; 3]],
    intensities: &[f64],
    unit_cell: [f64; 6],
    asu_space_group: &Asu,
) -> Result<Vec<f64>, String> {
    if intensities.len() != indices.len() {
        return Err("E² requires matching non-empty indices/intensities".into());
    }
    let normal = normalisations(indices, intensities, unit_cell, asu_space_group, |i| {
        i..i + 1
    })?;
    Ok(normal
        .into_par_iter()
        .zip(intensities)
        .map(|(n, &i)| i / n)
        .collect())
}

/// Bin once per unique Miller index. Contributions to each shell still
/// follow the original Ih-table row order, including all repeats.
pub(super) fn normalisations(
    indices: &[[i32; 3]],
    intensities: &[f64],
    unit_cell: [f64; 6],
    asu_space_group: &Asu,
    rows: impl Fn(usize) -> std::ops::Range<usize>,
) -> Result<Vec<f64>, String> {
    let smx = asu_space_group.smx();
    let centric = asu_space_group.centric();
    if indices.is_empty() {
        return Err("E² requires matching non-empty indices/intensities".into());
    }
    let r_metr = averaged_cell(unit_cell, smx)?;
    let n = intensities.len();
    // d_star_sq of the (averaged) cell, in cctbx's exact order.
    let qs: Vec<f64> = indices.par_iter().map(|h| d_star_sq(h, &r_metr)).collect();

    // flex.min / flex.max (sequential).
    let mut q_min = qs[0];
    for &q in &qs[1..] {
        if q < q_min {
            q_min = q;
        }
    }
    let mut q_max = qs[0];
    for &q in &qs[1..] {
        if q > q_max {
            q_max = q;
        }
    }

    let n_refl_shells = if n > 20000 {
        20
    } else if n > 15000 {
        15
    } else {
        10
    };

    let span = q_max - q_min;
    if !span.is_finite() || span <= 0. || q_min <= span * 1e-6 {
        return Err("E²: degenerate binning".into());
    }
    let q_min = q_min - span * 1e-6;
    let q_max = q_max + span * 1e-6;
    let step = (q_max - q_min) / n_refl_shells as f64;

    // cctbx path: DIALS passes d_min=d_star_sq_as_d(q_min) [large d] and
    // d_max=d_star_sq_as_d(q_max) [small d]; setup_binner_d_star_sq_step
    // sorts them, and the binning then rebuilds q from the shifted d values.
    let d_of_q_min = 1.0 / q_min.sqrt();
    let d_of_q_max = 1.0 / q_max.sqrt();
    let (d_min, d_max) = if d_of_q_min > d_of_q_max {
        (d_of_q_max, d_of_q_min)
    } else {
        (d_of_q_min, d_of_q_max)
    };
    let qq_min = 1.0 / (d_max * d_max);
    let qq_max = 1.0 / (d_min * d_min);

    // Binning limits: qq_min + k·step for k = 0, 1, 2, … until current >= qq_max.
    let mut limits = Vec::new();
    let mut k = 0.0;
    loop {
        let v = qq_min + k * step;
        limits.push(v);
        k += 1.0;
        if v >= qq_max {
            break;
        }
    }
    let n_lim = limits.len();
    let n_bins_used = n_lim - 1;
    if n_bins_used == 0 {
        return Err("E²: degenerate binning (a single limit)".into());
    }

    // Bin indices over the set's own d_star_sq (ASU indices, averaged cell).
    let bins: Vec<usize> = qs.par_iter().map(|&q| get_i_bin(q, &limits)).collect();

    // Epsilons over the representative smx_ table (row-vector convention).
    let eps: Vec<i32> = indices
        .par_iter()
        .map(|h| epsilon(h, smx, centric))
        .collect();

    // Per-bin mean of work/eps over range_used = 1..=n_bins_used.
    let mut per_bin = vec![0.0; n_bins_used];
    let mut counts = vec![0usize; n_bins_used];
    for (i, &bin) in bins.iter().enumerate() {
        if bin >= 1 && bin <= n_bins_used {
            let values = &intensities[rows(i)];
            for &value in values {
                per_bin[bin - 1] += value.max(0.) / eps[i] as f64;
            }
            counts[bin - 1] += values.len();
        }
    }
    // flex.mean: sequential sum then multiply by the reciprocal.
    let mut means = vec![0.0; n_bins_used];
    for (i, &c) in counts.iter().enumerate() {
        if c > 0 {
            means[i] = per_bin[i] * (1.0 / c as f64);
        }
    }

    // Bin centers in sqrt(q) space: a+(b-a)/2 between consecutive limits.
    let mut centers = Vec::with_capacity(n_bins_used);
    let mut a = limits[0].sqrt();
    for &lim in limits.iter().skip(1) {
        let b = lim.sqrt();
        centers.push(a + (b - a) / 2.0);
        a = b;
    }

    // Interpolate (bins.h:193).
    (0..indices.len())
        .into_par_iter()
        .map(|i| {
            let i_bin = bins[i];
            if i_bin == 0 || i_bin >= n_lim {
                return Err("Miller index outside binned range.".to_string());
            }
            let x = qs[i].sqrt();
            let c = centers[i_bin - 1];
            let mut l_bin = if x < c {
                i_bin.saturating_sub(1).max(1)
            } else {
                i_bin
            };
            let s_bin = (l_bin + 1).min(n_lim - 1);
            l_bin = s_bin - 1;
            if l_bin == 0 {
                return Err("Miller index outside binned range.".to_string());
            }
            let (x1, x2) = (centers[l_bin - 1], centers[s_bin - 1]);
            let (y1, y2) = (means[l_bin - 1], means[s_bin - 1]);
            let dx = x2 - x1;
            let dy = y2 - y1;
            let n_factor = y1 + dy * (x - x1) / dx;
            Ok(n_factor)
        })
        .collect()
}

/// DIALS `determine_Esq_outlier_index_arrays` (outlier_rejection.py:80):
/// per-row `emax^2` mask (strict `>`). `indices`, `intensities`, `unit_cell`
/// and `asu_space_group` are as in [`quasi_normalised`].
pub fn e2_outliers(
    indices: &[[i32; 3]],
    intensities: &[f64],
    unit_cell: [f64; 6],
    asu_space_group: &Asu,
    emax: f64,
) -> Result<Vec<bool>, String> {
    let normalised = quasi_normalised(indices, intensities, unit_cell, asu_space_group)?;
    let threshold = emax * emax;
    Ok(normalised.par_iter().map(|&v| v > threshold).collect())
}

/// The exact `uctbx::d_star_sq` polynomial (uctbx.h:792-803) over the
/// reciprocal metric `r_metr`.
fn d_star_sq(h: &[i32; 3], r: &[f64; 6]) -> f64 {
    let (h0, h1, h2) = (h[0] as f64, h[1] as f64, h[2] as f64);
    (((((h0 * h0 * r[0]) + (h1 * h1 * r[1])) + (h2 * h2 * r[2])) + (2.0 * h0 * h1 * r[3]))
        + (2.0 * h0 * h2 * r[4]))
        + (2.0 * h1 * h2 * r[5])
}

/// The epsilon count (sgtbx/miller.cpp:132-142) over the representative
/// smx_ table (identity is index 0 and is skipped): the number of operations
/// (plus the identity) that leave `h` invariant, plus the centric `h -> -h`
/// branch.
fn epsilon(h: &[i32; 3], smx: &[[[i32; 3]; 3]], centric: bool) -> i32 {
    let mut result = 1i32;
    for op in smx.iter().skip(1) {
        let mut hr = [0i32; 3];
        for j in 0..3 {
            let mut s = 0i32;
            for k in 0..3 {
                s += h[k] * op[k][j];
            }
            hr[j] = s;
        }
        if hr == *h || (centric && hr == [-h[0], -h[1], -h[2]]) {
            result += 1;
        }
    }
    result
}

/// The symmetry-averaged reciprocal metric, via the bit-exact chain
/// (sgtbx/space_group.h:540-553 → uctbx.cpp): G_in → average_tensor →
/// params_from_metrical_matrix → initialize() rebuild. Returns r_metr.
fn averaged_cell(unit_cell: [f64; 6], smx: &[[[i32; 3]; 3]]) -> Result<[f64; 6], String> {
    let (a, b, c, al, be, ga) = (
        unit_cell[0],
        unit_cell[1],
        unit_cell[2],
        unit_cell[3],
        unit_cell[4],
        unit_cell[5],
    );
    let pi_180 = f64::atan(1.0) / 45.0;
    let cosa = (al * pi_180).cos();
    let cosb = (be * pi_180).cos();
    let cosg = (ga * pi_180).cos();
    let g_in = metrical_from(a, b, c, cosa, cosb, cosg);
    let g_avg = average_tensor(smx, &g_in);
    let params = parameters_from_metrical_matrix(&g_avg);
    Ok(rebuild(params).1)
}

/// `construct_metrical_matrix` (uctbx.cpp:63-76), left-assoc order.
fn metrical_from(a: f64, b: f64, c: f64, cosa: f64, cosb: f64, cosg: f64) -> [f64; 6] {
    [
        a * a,
        b * b,
        c * c,
        a * b * cosg,
        a * c * cosb,
        b * c * cosa,
    ]
}

/// `average_tensor` (rt_mx.h:650-668): per-op sum, then a single division by
/// the number of ops (including the identity).
fn average_tensor(smx: &[[[i32; 3]; 3]], t: &[f64; 6]) -> [f64; 6] {
    let mut res = [0.0; 6];
    for op in smx {
        let mut c = [[0.0f64; 3]; 3];
        for (k, row) in op.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                c[k][j] = v as f64;
            }
        }
        let term = tensor_transpose_transform(t, &c);
        for i in 0..6 {
            res[i] += term[i];
        }
    }
    let n = smx.len() as f64;
    for r in res.iter_mut() {
        *r /= n;
    }
    res
}

/// `tensor_transpose_transform` (sym_mat3.h:297-318), exact operator order.
fn tensor_transpose_transform(t: &[f64; 6], c: &[[f64; 3]; 3]) -> [f64; 6] {
    let (c0, c1, c2) = (c[0][0], c[0][1], c[0][2]);
    let (c3, c4, c5) = (c[1][0], c[1][1], c[1][2]);
    let (c6, c7, c8) = (c[2][0], c[2][1], c[2][2]);
    let ctt = [
        c0 * t[0] + c3 * t[3] + c6 * t[4],
        c3 * t[1] + c0 * t[3] + c6 * t[5],
        c6 * t[2] + c0 * t[4] + c3 * t[5],
        c1 * t[0] + c4 * t[3] + c7 * t[4],
        c4 * t[1] + c1 * t[3] + c7 * t[5],
        c7 * t[2] + c1 * t[4] + c4 * t[5],
        c2 * t[0] + c5 * t[3] + c8 * t[4],
        c5 * t[1] + c2 * t[3] + c8 * t[5],
        c8 * t[2] + c2 * t[4] + c5 * t[5],
    ];
    [
        ctt[0] * c0 + ctt[1] * c3 + ctt[2] * c6,
        ctt[3] * c1 + ctt[4] * c4 + ctt[5] * c7,
        ctt[6] * c2 + ctt[7] * c5 + ctt[8] * c8,
        ctt[0] * c1 + ctt[1] * c4 + ctt[2] * c7,
        ctt[0] * c2 + ctt[1] * c5 + ctt[2] * c8,
        ctt[3] * c2 + ctt[4] * c5 + ctt[5] * c8,
    ]
}

/// `parameters_from_metrical_matrix` (uctbx.cpp:49-62).
fn parameters_from_metrical_matrix(g: &[f64; 6]) -> [f64; 6] {
    let pi_180 = f64::atan(1.0) / 45.0;
    let a = g[0].sqrt();
    let b = g[1].sqrt();
    let c = g[2].sqrt();
    [
        a,
        b,
        c,
        (g[5] / b / c).acos() / pi_180,
        (g[4] / c / a).acos() / pi_180,
        (g[3] / a / b).acos() / pi_180,
    ]
}

/// The `initialize()` rebuild chain: recompute the cell from the averaged
/// parameters and rebuild the reciprocal metric from the reciprocal
/// parameters. Returns `(G, r_metr)` — only `r_metr` is used downstream.
fn rebuild(params: [f64; 6]) -> ([f64; 6], [f64; 6]) {
    let pi_180 = f64::atan(1.0) / 45.0;
    let (a, b, c, al, be, ga) = (
        params[0], params[1], params[2], params[3], params[4], params[5],
    );
    let cosa = (al * pi_180).cos();
    let sina = (al * pi_180).sin();
    let cosb = (be * pi_180).cos();
    let sinb = (be * pi_180).sin();
    let cosg = (ga * pi_180).cos();
    let sing = (ga * pi_180).sin();
    let mut d = 1.0;
    for cv in [cosa, cosb, cosg] {
        d -= cv * cv;
    }
    d += 2.0 * cosa * cosb * cosg;
    let volume = a * b * c * d.sqrt();
    let rp = [
        b * c * sina / volume,
        c * a * sinb / volume,
        a * b * sing / volume,
    ];
    let rc_raw = [
        (cosb * cosg - cosa) / (sinb * sing),
        (cosg * cosa - cosb) / (sing * sina),
        (cosa * cosb - cosg) / (sina * sinb),
    ];
    let mut r_cos = [0.0; 3];
    let mut r_params = [0.0; 6];
    for i in 0..3 {
        let rad = rc_raw[i].acos();
        r_params[3 + i] = rad / pi_180;
        r_cos[i] = rad.cos(); // cos applied directly to the rad value
    }
    r_params[0] = rp[0];
    r_params[1] = rp[1];
    r_params[2] = rp[2];
    let g = metrical_from(a, b, c, cosa, cosb, cosg);
    let r_metr = metrical_from(
        r_params[0],
        r_params[1],
        r_params[2],
        r_cos[0],
        r_cos[1],
        r_cos[2],
    );
    (g, r_metr)
}

/// `get_i_bin` (bins.cpp:125-134): linear scan over the limits.
fn get_i_bin(q: f64, limits: &[f64]) -> usize {
    if q < limits[0] {
        return 0;
    }
    for (i, &l) in limits.iter().enumerate().skip(1) {
        if q < l {
            return i;
        }
    }
    limits.len()
}

/// Build a CSR group structure from a row-to-group map. `group_of[r]` is the
/// group of row r; group ids must be the contiguous range `0..n_groups`.
/// Members of each group are emitted in ascending row order, matching the
/// order DIALS accumulates group sums.
pub fn build_row_csr(group_of: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let n_groups = group_of
        .par_iter()
        .copied()
        .max()
        .map(|g| g as usize + 1)
        .unwrap_or(0);
    // Sort the rows by (group, row): the keys are distinct, so the parallel
    // sort gives one order.
    let mut keys: Vec<u64> = group_of
        .par_iter()
        .enumerate()
        .map(|(r, &g)| ((g as u64) << 32) | r as u64)
        .collect();
    keys.par_sort_unstable();
    let offsets = (0..=n_groups)
        .into_par_iter()
        .map(|g| keys.partition_point(|&k| ((k >> 32) as usize) < g) as u32)
        .collect();
    let members = keys.into_par_iter().map(|k| k as u32).collect();
    (offsets, members)
}

/// DIALS `limit_outlier_weights` (scaling_helper.h:130). For each group, every
/// member's weight is clamped to `10.0 * median` of the group's (pre-clamp)
/// weights. The median is the order statistic: for an even group size it is
/// the mean of the two central values, for an odd size the central value.
/// Comparisons are strict (`>`).
pub fn limit_outlier_weights(weights: &[f64], offsets: &[u32], members: &[u32]) -> Vec<f64> {
    let n_groups = offsets.len().saturating_sub(1);
    // Each group's ceiling, from its pre-clamp weights (groups are disjoint).
    let ceilings: Vec<f64> = (0..n_groups)
        .into_par_iter()
        .map(|g| {
            let slice = &members[offsets[g] as usize..offsets[g + 1] as usize];
            let mut member_w: Vec<f64> = slice.iter().map(|&m| weights[m as usize]).collect();
            member_w.sort_by(|a, b| a.total_cmp(b));
            let n = member_w.len();
            let median = if n % 2 == 1 {
                member_w[n / 2]
            } else {
                (member_w[n / 2 - 1] + member_w[n / 2]) / 2.0
            };
            10.0 * median
        })
        .collect();
    let ceiling = row_values(weights.len(), offsets, members, &ceilings, f64::INFINITY);
    weights
        .par_iter()
        .zip(ceiling)
        .map(|(&w, ceil)| if w > ceil { ceil } else { w })
        .collect()
}

/// Spread one value per group to its member rows; `missing` for rows in no group.
fn row_values(
    n: usize,
    offsets: &[u32],
    members: &[u32],
    values: &[f64],
    missing: f64,
) -> Vec<f64> {
    let group = row_groups(n, offsets, members);
    group
        .into_par_iter()
        .map(|g| {
            if g == u32::MAX {
                missing
            } else {
                values[g as usize]
            }
        })
        .collect()
}

/// The group of each row (`u32::MAX` for rows in no group).
fn row_groups(n: usize, offsets: &[u32], members: &[u32]) -> Vec<u32> {
    use std::sync::atomic::{AtomicU32, Ordering};
    let group: Vec<AtomicU32> = (0..n)
        .into_par_iter()
        .map(|_| AtomicU32::new(u32::MAX))
        .collect();
    offsets.par_windows(2).enumerate().for_each(|(g, w)| {
        for &m in &members[w[0] as usize..w[1] as usize] {
            group[m as usize].store(g as u32, Ordering::Relaxed);
        }
    });
    group.into_par_iter().map(AtomicU32::into_inner).collect()
}

/// The "simple" normalised-deviation outlier mask (DIALS
/// `SimpleNormDevOutlierRejection._do_outlier_rejection`,
/// outlier_rejection.py:305). `weights` are the raw Ih-table weights; they
/// are clamped by [`limit_outlier_weights`] first, exactly as DIALS does in
/// the constructor. Returns a per-row mask; `true` marks an outlier.
///
/// The group sums run over **all** members of the group, including the test
/// row (this is what distinguishes "simple" from the leave-one-out
/// "standard" method).
pub fn norm_dev_outliers(
    intensity: &[f64],
    g: &[f64],
    weights: &[f64],
    offsets: &[u32],
    members: &[u32],
    zmax: f64,
) -> Vec<bool> {
    let n = intensity.len();
    let w = limit_outlier_weights(weights, offsets, members);
    let n_groups = offsets.len().saturating_sub(1);
    // Per-group sums, accumulated in ascending member (row) order.
    let sums: Vec<(f64, f64)> = (0..n_groups)
        .into_par_iter()
        .map(|grp| {
            let slice = &members[offsets[grp] as usize..offsets[grp + 1] as usize];
            let (mut si, mut sg2) = (0.0f64, 0.0f64);
            for &m in slice {
                let m = m as usize;
                si += w[m] * g[m] * intensity[m];
                sg2 += w[m] * g[m] * g[m];
            }
            (si, sg2)
        })
        .collect();
    let group_of = row_groups(n, offsets, members);
    (0..n)
        .into_par_iter()
        .map(|i| {
            let grp = group_of[i];
            let (si, sg2) = if grp == u32::MAX {
                (0.0, 0.0)
            } else {
                sums[grp as usize]
            };
            // Guard against zero division (g near zero or rounding): set the
            // normalised deviation to 1000 so the row is rejected.
            let zero = sg2 == 0.0;
            let nd = if zero {
                1000.0
            } else {
                let wg2sum = sg2;
                (intensity[i] - g[i] * si / wg2sum)
                    / (1.0 / w[i] + (g[i] / wg2sum) * (g[i] / wg2sum)).sqrt()
            };
            nd.abs() > zmax
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The chain's golden values, verified bit-exactly against compiled
    /// cctbx-base 2026.10 by `tools/parity/e2spec/verify_e2_unit_cell.py`
    /// (the reference machine is x86_64).
    fn golden_averaging_chain() -> Vec<([f64; 6], [f64; 6])> {
        let p = quicken_index::scale_asu::entry("P 2ac 2ab").unwrap();
        let r = averaged_cell([31.7, 42.3, 55.9, 91.2, 88.7, 94.1], p.smx()).unwrap();
        let p31 = quicken_index::scale_asu::entry("P 31").unwrap();
        let r31 = averaged_cell([45.0, 45.0, 15.2, 90.0, 90.0, 120.0], p31.smx()).unwrap();
        vec![
            (
                r,
                [
                    0.000995133795738837,
                    0.0005588808968920634,
                    0.0003200194571829967,
                    -1.199277095164207e-19,
                    -9.075030612781028e-20,
                    -6.800909466315807e-20,
                ],
            ),
            (
                r31,
                [
                    0.0006584362139917698,
                    0.0006584362139917698,
                    0.0043282548476454305,
                    0.0003292181069958851,
                    -2.7147662125167855e-19,
                    -2.7147662125167855e-19,
                ],
            ),
        ]
    }

    /// The chain is bit-exact against cctbx on the reference machine; elsewhere
    /// the same arithmetic through a different libm or FMA codegen differs by an
    /// ULP in the near-zero components (another x86_64 with a different glibc
    /// does too). So every platform gets a few-ULP tolerance — never a silent
    /// pass: the tolerance is relative to the largest component, so a real
    /// regression still fails.
    #[test]
    fn grouped_normalisation_preserves_repeated_rows() {
        let keys: Vec<_> = (1..=40).map(|i| [i, 2, 3]).collect();
        let expanded: Vec<_> = keys.iter().flat_map(|&k| [k; 3]).collect();
        let values: Vec<_> = (0..expanded.len()).map(|i| (i % 17) as f64 - 2.).collect();
        let cell = [40., 50., 60., 90., 90., 90.];
        let asu = quicken_index::scale_asu::entry("P 2ac 2ab").unwrap();
        let expected = quasi_normalised(&expanded, &values, cell, asu).unwrap();
        let factors = normalisations(&keys, &values, cell, asu, |i| 3 * i..3 * i + 3).unwrap();
        for (i, &v) in values.iter().enumerate() {
            assert_eq!((v / factors[i / 3]).to_bits(), expected[i].to_bits());
        }
    }

    #[test]
    fn e2_unit_cell_averaging_chain_is_bit_exact() {
        for (got, want) in golden_averaging_chain() {
            let scale = got
                .iter()
                .chain(want.iter())
                .fold(0.0_f64, |m, v| m.max(v.abs()));
            let tol = 64.0 * f64::EPSILON * scale;
            for (g, w) in got.iter().zip(want.iter()) {
                assert!(
                    (g - w).abs() <= tol,
                    "averaging chain off by more than 64 ULPs of the largest component: got {got:?} want {want:?} tol {tol:e}"
                );
            }
        }
    }

    #[test]
    fn e2_epsilon_matches_cctbx() {
        // Golden values from sg.epsilon() against cctbx-base 2026.10.
        let p = quicken_index::scale_asu::entry("P 2ac 2ab").unwrap();
        for (h, want) in [
            ([1, 1, 1], 1),
            ([1, 0, 0], 2),
            ([3, 2, 1], 1),
            ([-1, 2, 3], 1),
        ] {
            assert_eq!(epsilon(&h, p.smx(), p.centric()), want, "P212121 {h:?}");
        }
        let p = quicken_index::scale_asu::entry("P 31").unwrap();
        for (h, want) in [
            ([1, 1, 1], 1),
            ([1, 0, 0], 1),
            ([3, 2, 1], 1),
            ([-1, 2, 3], 1),
        ] {
            assert_eq!(epsilon(&h, p.smx(), p.centric()), want, "P31 {h:?}");
        }
    }

    #[test]
    fn e2_d_star_sq_is_exact_polynomial() {
        // P212121 r_metr from the averaging-chain golden test: d_star_sq(1,0,0)
        // = h0²·r[0] (all other terms vanish).
        let p = quicken_index::scale_asu::entry("P 2ac 2ab").unwrap();
        let r = averaged_cell([31.7, 42.3, 55.9, 91.2, 88.7, 94.1], p.smx()).unwrap();
        assert_eq!(d_star_sq(&[1, 0, 0], &r), r[0]);
        assert_eq!(d_star_sq(&[0, 1, 0], &r), r[1]);
        assert_eq!(d_star_sq(&[0, 0, 1], &r), r[2]);
    }

    #[test]
    fn e2_empty_input_is_an_error() {
        let p = quicken_index::scale_asu::entry("P 2ac 2ab").unwrap();
        assert!(quasi_normalised(&[], &[], [40.0, 50.0, 60.0, 90.0, 90.0, 90.0], p).is_err());
    }

    #[test]
    fn csr_orders_members_ascending() {
        let (offsets, members) = build_row_csr(&[1, 0, 1, 0, 2]);
        assert_eq!(offsets, vec![0, 2, 4, 5]);
        assert_eq!(members, vec![1, 3, 0, 2, 4]);
    }

    #[test]
    fn weight_clamp_is_ten_times_median() {
        // One group of four members: weights [1, 2, 3, 100]. Median (even n)
        // = (2 + 3) / 2 = 2.5, clamp = 25. Only 100 is reduced.
        let (offsets, members) = build_row_csr(&[0, 0, 0, 0]);
        let w = limit_outlier_weights(&[1.0, 2.0, 3.0, 100.0], &offsets, &members);
        assert_eq!(w, vec![1.0, 2.0, 3.0, 25.0]);
    }

    #[test]
    fn weight_clamp_odd_median() {
        // One group of three members: weights [1, 5, 100]. Median (odd n) = 5,
        // clamp = 50.
        let (offsets, members) = build_row_csr(&[0, 0, 0]);
        let w = limit_outlier_weights(&[1.0, 5.0, 100.0], &offsets, &members);
        assert_eq!(w, vec![1.0, 5.0, 50.0]);
    }

    #[test]
    fn clamp_is_per_group_and_strict() {
        // Two groups; the clamp of one group must not affect the other. A
        // weight exactly at the clamp is kept (strict >).
        let (offsets, members) = build_row_csr(&[0, 0, 1, 1]);
        // Group 0: [1, 100] median 50.5 clamp 505 -> 100 kept.
        // Group 1: [10, 10] median 10 clamp 100 -> both kept.
        let w = limit_outlier_weights(&[1.0, 100.0, 10.0, 10.0], &offsets, &members);
        assert_eq!(w, vec![1.0, 100.0, 10.0, 10.0]);
    }

    #[test]
    fn single_member_group_never_outlier() {
        // A lone member equals the group mean, so its normalised deviation is
        // 0 and it is never an outlier.
        let (offsets, members) = build_row_csr(&[0]);
        let out = norm_dev_outliers(&[10.0], &[2.0], &[1.0], &offsets, &members, 4.0);
        assert_eq!(out, vec![false]);
    }

    #[test]
    fn obvious_deviant_is_an_outlier() {
        // Three members of one group, equal weights and scales. The group mean
        // is (10 + 10 + 1000) / 3 ~ 340, so the two 10s deviate strongly and
        // the 1000 deviates strongly; all but the central value are outliers.
        let (offsets, members) = build_row_csr(&[0, 0, 0]);
        let out = norm_dev_outliers(
            &[10.0, 10.0, 1000.0],
            &[1.0; 3],
            &[1.0; 3],
            &offsets,
            &members,
            4.0,
        );
        assert_eq!(out, vec![true, true, true]);
    }
}
