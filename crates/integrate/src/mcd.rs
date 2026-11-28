//! FAST-MCD (Rousseeuw & van Driessen) for 2D data, as DIALS'
//! `algorithms/statistics/fast_mcd.py` runs it on small datasets: 500 random initial
//! subsets, two concentration steps each, then up to 100 more on the best ten.
//!
//! DIALS draws its subsets from cctbx's random generator, seeded once per process; this
//! uses its own generator, seeded per call, so subsets differ but the estimate is the
//! same whenever the concentration steps converge to the same optimum. DIALS switches
//! to its large-dataset variant at 600 points; this always uses the small one.

use crate::stats::mcd_consistency_2d;

type M2 = [[f64; 2]; 2];

/// The corrected MCD location and scatter of `(x[i], y[i])`.
pub fn fast_mcd(x: &[f64], y: &[f64]) -> Result<([f64; 2], M2), String> {
    const P: usize = 2;
    const ALPHA: f64 = 0.5;
    const N_TRIALS: usize = 5000;
    const K1: usize = 2;
    const K3: usize = 100;
    let n = x.len();
    assert_eq!(n, y.len());
    if n <= P {
        return Err(format!(
            "FastMCD init: assert self._n > self._p ({n} > {P})"
        ));
    }
    let n2 = (n + P).div_ceil(2);
    let h = (2.0 * n2 as f64 - n as f64 + 2.0 * (n - n2) as f64 * ALPHA).floor() as usize;
    if h >= n {
        return Err(format!(
            "FastMCD init: assert self._h < self._n ({h} < {n})"
        ));
    }
    let data: Vec<[f64; 2]> = x.iter().zip(y).map(|(&a, &b)| [a, b]).collect();
    let mut rng = SplitMix64(0x05ee_d0fd_1a15);
    let mut trials: Vec<(f64, [f64; 2], M2)> = Vec::with_capacity(N_TRIALS);
    for _ in 0..N_TRIALS {
        let h1 = initial_subset(h, &data, &mut rng)?;
        let (mut t, mut s) = mean_cov(&h1);
        let mut det_cur = det(&s);
        let mut det_new = det_cur;
        for _ in 0..K1 {
            let hn = c_step(h, &data, &t, &s)?;
            let (tn, sn) = mean_cov(&hn);
            det_new = det(&sn);
            if det_cur <= det_new - det_new / 1e9 {
                return Err("FastMCD: concentration step increased the determinant".into());
            }
            (det_cur, t, s) = (det_new, tn, sn);
        }
        trials.push((det_new, t, s));
    }
    trials.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut best: Vec<(f64, [f64; 2], M2)> = Vec::with_capacity(10);
    for &(d0, t0, s0) in trials.iter().take(10) {
        let (mut det_cur, mut t, mut s) = (d0, t0, s0);
        let mut last = (d0, t0, s0);
        for _ in 0..K3 {
            let hn = c_step(h, &data, &t, &s)?;
            let (tn, sn) = mean_cov(&hn);
            let dn = det(&sn);
            last = (dn, tn, sn);
            if dn == det_cur {
                break;
            }
            (det_cur, t, s) = (dn, tn, sn);
        }
        best.push(last);
    }
    best.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (_, t, s) = best[0];
    let fac = mcd_consistency_2d(h as f64 / n as f64) * finite_sample_2d(n);
    Ok((t, s.map(|r| r.map(|v| v * fac))))
}

/// Squared Mahalanobis distance of `p` from `t` with covariance `s`.
pub fn maha_dist_sq(p: [f64; 2], t: &[f64; 2], s: &M2) -> Result<f64, String> {
    let inv = inverse(s).ok_or("FastMCD: singular covariance")?;
    Ok(quad(p, t, &inv))
}

fn quad(p: [f64; 2], t: &[f64; 2], inv: &M2) -> f64 {
    let d = [p[0] - t[0], p[1] - t[1]];
    d[0] * (inv[0][0] * d[0] + inv[0][1] * d[1]) + d[1] * (inv[1][0] * d[0] + inv[1][1] * d[1])
}

/// `mcd_finite_sample(p = 2, n, alpha = 0.5)` (Pison et al. 2002).
fn finite_sample_2d(n: usize) -> f64 {
    let fp_500 = 1.0 - 0.673_292_623_522_027f64.exp() / (n as f64).powf(0.691_365_864_961_895);
    1.0 / fp_500
}

fn det(s: &M2) -> f64 {
    s[0][0] * s[1][1] - s[0][1] * s[1][0]
}

fn inverse(s: &M2) -> Option<M2> {
    let d = det(s);
    (d != 0.0 && d.is_finite()).then(|| [[s[1][1] / d, -s[0][1] / d], [-s[1][0] / d, s[0][0] / d]])
}

/// Means and sample covariance (`N − 1`).
fn mean_cov(rows: &[[f64; 2]]) -> ([f64; 2], M2) {
    let n = rows.len() as f64;
    let m = [0, 1].map(|k| rows.iter().map(|r| r[k]).sum::<f64>() / n);
    let c = |a: usize, b: usize| {
        rows.iter()
            .map(|r| (r[a] - m[a]) * (r[b] - m[b]))
            .sum::<f64>()
            / (n - 1.0)
    };
    let (c01, c00, c11) = (c(0, 1), c(0, 0), c(1, 1));
    (m, [[c00, c01], [c01, c11]])
}

/// The `h` rows nearest `t` in the metric of `s`.
fn c_step(h: usize, data: &[[f64; 2]], t: &[f64; 2], s: &M2) -> Result<Vec<[f64; 2]>, String> {
    let inv = inverse(s).ok_or("FastMCD: singular covariance")?;
    // The `h` smallest distances in stable-sort order (ties by index), as DIALS'
    // `sort_permutation`; a partial selection, then a sort of those.
    let mut keyed: Vec<(f64, usize)> = data
        .iter()
        .enumerate()
        .map(|(i, &p)| (quad(p, t, &inv), i))
        .collect();
    let by = |a: &(f64, usize), b: &(f64, usize)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
    if h < keyed.len() {
        keyed.select_nth_unstable_by(h, by);
    }
    let first = &mut keyed[..h];
    first.sort_unstable_by(by);
    Ok(first.iter().map(|&(_, i)| data[i]).collect())
}

/// Method 2 of R&vD §3.1: a random `p + 1` subset (grown until its covariance is
/// non-singular), then one concentration step.
fn initial_subset(
    h: usize,
    data: &[[f64; 2]],
    rng: &mut SplitMix64,
) -> Result<Vec<[f64; 2]>, String> {
    let mut perm: Vec<usize> = (0..data.len()).collect();
    rng.shuffle(&mut perm);
    let permuted: Vec<[f64; 2]> = perm.iter().map(|&i| data[i]).collect();
    for size in 3..=data.len() {
        let (t, s) = mean_cov(&permuted[..size]);
        if det(&s) > 0.0 {
            return c_step(h, data, &t, &s);
        }
    }
    Err("FastMCD: the data have a singular covariance".into())
}

/// SplitMix64 (Steele, Lea & Flood 2014).
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i + 1);
            v.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ignores_outliers() {
        // A tight cluster and a few far points.
        let mut x: Vec<f64> = (0..40).map(|i| ((i * 7) % 11) as f64 * 0.01).collect();
        let mut y: Vec<f64> = (0..40).map(|i| ((i * 5) % 13) as f64 * 0.01).collect();
        x.extend([5.0, -4.0, 6.0]);
        y.extend([5.0, 3.0, -7.0]);
        let (t, s) = fast_mcd(&x, &y).unwrap();
        assert!(t[0].abs() < 0.1 && t[1].abs() < 0.15, "{t:?}");
        assert!(s[0][0] < 0.01 && s[1][1] < 0.02, "{s:?}");
        assert!(maha_dist_sq([5.0, 5.0], &t, &s).unwrap() > 100.0);
        assert!(fast_mcd(&[0.0, 1.0], &[0.0, 1.0]).is_err());
    }
}
