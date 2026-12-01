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

/// Build a CSR group structure from a row-to-group map. `group_of[r]` is the
/// group of row r; group ids must be the contiguous range `0..n_groups`.
/// Members of each group are emitted in ascending row order, matching the
/// order DIALS accumulates group sums.
pub fn build_row_csr(group_of: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let n = group_of.len();
    let n_groups = group_of
        .iter()
        .copied()
        .max()
        .map(|g| g as usize + 1)
        .unwrap_or(0);
    let mut counts = vec![0u32; n_groups];
    for &g in group_of {
        counts[g as usize] += 1;
    }
    let mut offsets = vec![0u32; n_groups + 1];
    for (g, &c) in counts.iter().enumerate() {
        offsets[g + 1] = offsets[g] + c;
    }
    let mut next = offsets[..n_groups].to_vec();
    let mut members = vec![0u32; n];
    for (r, &g) in group_of.iter().enumerate() {
        let g = g as usize;
        members[next[g] as usize] = r as u32;
        next[g] += 1;
    }
    (offsets, members)
}

/// DIALS `limit_outlier_weights` (scaling_helper.h:130). For each group, every
/// member's weight is clamped to `10.0 * median` of the group's (pre-clamp)
/// weights. The median is the order statistic: for an even group size it is
/// the mean of the two central values, for an odd size the central value.
/// Comparisons are strict (`>`).
pub fn limit_outlier_weights(weights: &[f64], offsets: &[u32], members: &[u32]) -> Vec<f64> {
    let mut w = weights.to_vec();
    let n_groups = offsets.len().saturating_sub(1);
    for g in 0..n_groups {
        let slice = &members[offsets[g] as usize..offsets[g + 1] as usize];
        let mut member_w: Vec<f64> = slice.iter().map(|&m| w[m as usize]).collect();
        member_w.sort_by(|a, b| a.total_cmp(b));
        let n = member_w.len();
        let median = if n % 2 == 1 {
            member_w[n / 2]
        } else {
            (member_w[n / 2 - 1] + member_w[n / 2]) / 2.0
        };
        let ceil = 10.0 * median;
        for &m in slice {
            if w[m as usize] > ceil {
                w[m as usize] = ceil;
            }
        }
    }
    w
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
    let mut sum_wgi = vec![0.0f64; n_groups];
    let mut sum_wg2 = vec![0.0f64; n_groups];
    for grp in 0..n_groups {
        let slice = &members[offsets[grp] as usize..offsets[grp + 1] as usize];
        let (mut si, mut sg2) = (0.0f64, 0.0f64);
        for &m in slice {
            let m = m as usize;
            si += w[m] * g[m] * intensity[m];
            sg2 += w[m] * g[m] * g[m];
        }
        sum_wgi[grp] = si;
        sum_wg2[grp] = sg2;
    }
    // Row -> group.
    let mut group_of = vec![u32::MAX; n];
    for grp in 0..n_groups {
        for &m in &members[offsets[grp] as usize..offsets[grp + 1] as usize] {
            group_of[m as usize] = grp as u32;
        }
    }
    let mut out = vec![false; n];
    for i in 0..n {
        let grp = group_of[i];
        let (si, sg2) = if grp == u32::MAX {
            (0.0, 0.0)
        } else {
            (sum_wgi[grp as usize], sum_wg2[grp as usize])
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
        out[i] = nd.abs() > zmax;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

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
