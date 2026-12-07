//! The per-frame radial background b_k ([Lan18] §2.1; plan Design §Inputs).
//!
//! The expected background count of pixel i on frame k is `c_i·b_k(|q_i|)`, with b_k
//! constant over each radial bin. It is the maximum-likelihood annular estimate
//! `b = ΣK / Σc` over the bin's pixels, iterated with outliers left out: a pixel is an
//! outlier when its count K ≥ K_ε(c_i b), the smallest K with P(X ≥ K) < ε for
//! X ~ Poisson(c_i b). The outlier set only grows as b falls, so the iteration stops
//! when it no longer changes.

use std::sync::OnceLock;

use crate::detector::DetectorTable;

/// Radial bins: contiguous ranges of the detector table (which is in ascending |q|).
#[derive(Debug, Clone, PartialEq)]
pub struct RadialBins {
    /// Table index of each bin's first entry, then the table length.
    pub start: Vec<u32>,
}

impl RadialBins {
    /// `n` bins of equal width in |q| across the table.
    pub fn uniform(table: &DetectorTable, n: usize) -> RadialBins {
        let n = n.max(1);
        let len = table.len();
        if len == 0 {
            return RadialBins {
                start: vec![0; n + 1],
            };
        }
        let (lo, hi) = (table.q_len[0], table.q_len[len - 1]);
        let width = (hi - lo) / n as f64;
        let mut start: Vec<u32> = (0..n)
            .map(|b| {
                let edge = lo + width * b as f64;
                if b == 0 {
                    0
                } else {
                    table.q_len.partition_point(|&q| q < edge) as u32
                }
            })
            .collect();
        start.push(len as u32);
        RadialBins { start }
    }

    pub fn len(&self) -> usize {
        self.start.len() - 1
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The bin of table entry `i`.
    pub fn bin_of(&self, i: u32) -> usize {
        self.start.partition_point(|&s| s <= i) - 1
    }

    /// Σ c_i over each bin.
    pub fn correction_sums(&self, table: &DetectorTable) -> Vec<f64> {
        self.start
            .windows(2)
            .map(|w| table.correction[w[0] as usize..w[1] as usize].iter().sum())
            .collect()
    }
}

/// P(X ≥ k) for X ~ Poisson(λ), summed from k upwards.
pub(crate) fn poisson_tail(k: u32, lambda: f64) -> f64 {
    if k == 0 {
        return 1.0;
    }
    if lambda <= 0.0 {
        return 0.0;
    }
    let mut term = (f64::from(k) * lambda.ln() - lambda - libm::lgamma(f64::from(k) + 1.0)).exp();
    let mut sum = 0.0;
    let mut j = f64::from(k);
    loop {
        sum += term;
        j += 1.0;
        term *= lambda / j;
        if term < sum * 1e-17 || term == 0.0 {
            break;
        }
    }
    sum.min(1.0)
}

/// The outlier test `K ≥ K_ε(λ)`, tabulated: `lambda_star[K]` is the λ at which
/// P(X ≥ K) = ε, so K is an outlier exactly when λ < `lambda_star[K]`.
#[derive(Debug, Clone)]
pub struct PoissonThreshold {
    pub epsilon: f64,
    lambda_star: Vec<f64>,
}

const TABLE_K: u32 = 2048;

impl PoissonThreshold {
    pub fn new(epsilon: f64) -> PoissonThreshold {
        let mut lambda_star = vec![0.0; TABLE_K as usize + 1];
        for k in 1..=TABLE_K {
            lambda_star[k as usize] = solve_lambda(k, epsilon);
        }
        PoissonThreshold {
            epsilon,
            lambda_star,
        }
    }

    /// The table for ε = 10⁻⁵ ([Lan18]), built once.
    pub fn lan18() -> &'static PoissonThreshold {
        static T: OnceLock<PoissonThreshold> = OnceLock::new();
        T.get_or_init(|| PoissonThreshold::new(1e-5))
    }

    /// Whether a count `k` is an outlier against a Poisson mean `lambda`.
    pub fn is_outlier(&self, k: u32, lambda: f64) -> bool {
        if k == 0 {
            return false;
        }
        match self.lambda_star.get(k as usize) {
            Some(&l) => lambda < l,
            None => poisson_tail(k, lambda) < self.epsilon,
        }
    }

    /// K_ε(λ): the smallest count that is an outlier.
    pub fn k_epsilon(&self, lambda: f64) -> u32 {
        (1..)
            .find(|&k| self.is_outlier(k, lambda))
            .expect("some count is an outlier")
    }
}

/// The λ with P(X ≥ k; λ) = ε, by bisection (the tail rises with λ).
fn solve_lambda(k: u32, epsilon: f64) -> f64 {
    let (mut lo, mut hi) = (0.0f64, f64::from(k).max(1.0));
    while poisson_tail(k, hi) < epsilon {
        hi *= 2.0;
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if poisson_tail(k, mid) < epsilon {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo <= 1e-15 * hi {
            break;
        }
    }
    0.5 * (lo + hi)
}

/// One frame's background.
#[derive(Debug, Clone, PartialEq)]
pub struct Background {
    /// b per bin (photons per unit correction).
    pub b: Vec<f64>,
    /// Per entry of the frame (in the order given): an outlier at convergence.
    pub outlier: Vec<bool>,
    /// Iterations to convergence (1 = no outliers changed after the first estimate).
    pub iterations: u32,
}

/// Estimate a frame's radial background. `entries` are the frame's non-zero
/// `(table index, count)` pairs, `excluded` the table entries that are unusable on
/// this frame (untrusted), and `sum_c` the bins' [`RadialBins::correction_sums`].
pub fn estimate(
    entries: &[(u32, u32)],
    excluded: &[u32],
    table: &DetectorTable,
    bins: &RadialBins,
    sum_c: &[f64],
    threshold: &PoissonThreshold,
    max_iterations: u32,
) -> Background {
    let nb = bins.len();
    let mut base_c = sum_c.to_vec();
    for &i in excluded {
        base_c[bins.bin_of(i)] -= table.correction[i as usize];
    }
    let bin: Vec<usize> = entries.iter().map(|&(i, _)| bins.bin_of(i)).collect();
    let mut base_k = vec![0.0; nb];
    for (&(_, k), &b) in entries.iter().zip(&bin) {
        base_k[b] += f64::from(k);
    }
    let mut outlier = vec![false; entries.len()];
    let mut out_k = vec![0.0; nb];
    let mut out_c = vec![0.0; nb];
    let mut b = vec![0.0; nb];
    let mut iterations = 0;
    loop {
        iterations += 1;
        for j in 0..nb {
            let c = base_c[j] - out_c[j];
            b[j] = if c > 0.0 {
                ((base_k[j] - out_k[j]) / c).max(0.0)
            } else {
                0.0
            };
        }
        let mut changed = false;
        for (e, (&(i, k), &j)) in entries.iter().zip(&bin).enumerate() {
            if outlier[e] {
                continue;
            }
            let c = table.correction[i as usize];
            if threshold.is_outlier(k, c * b[j]) {
                outlier[e] = true;
                out_k[j] += f64::from(k);
                out_c[j] += c;
                changed = true;
            }
        }
        if !changed || iterations >= max_iterations {
            break;
        }
    }
    Background {
        b,
        outlier,
        iterations,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn threshold_matches_direct_tail() {
        let t = PoissonThreshold::new(1e-5);
        for lambda in [1e-4, 0.006, 0.1, 0.5, 2.0, 7.3, 20.0, 150.0, 3000.0] {
            let k = t.k_epsilon(lambda);
            assert!(poisson_tail(k, lambda) < 1e-5, "λ={lambda} k={k}");
            assert!(poisson_tail(k - 1, lambda) >= 1e-5, "λ={lambda} k={k}");
        }
        // albion's background (~0.006 photons per pixel): three counts are an outlier.
        assert_eq!(t.k_epsilon(0.006), 3);
    }

    /// A synthetic flat detector: n_side² pixels, |q| rising with the radius.
    fn synthetic_table(n_side: usize) -> DetectorTable {
        let s0 = [0.0, 0.0, -1.0];
        let c = (n_side as f64 - 1.0) / 2.0;
        let mut entries: Vec<(u32, [f64; 3], f64)> = (0..n_side * n_side)
            .map(|i| {
                let (x, y) = ((i % n_side) as f64 - c, (i / n_side) as f64 - c);
                let q = [x * 1e-3, y * 1e-3, 0.0];
                let corr = 1.0 / (1.0 + (x * x + y * y) * 1e-5);
                (i as u32, q, corr)
            })
            .collect();
        entries.sort_by(|a, b| {
            let len = |q: [f64; 3]| (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
            let (la, lb) = (len(a.1), len(b.1));
            la.total_cmp(&lb).then(a.0.cmp(&b.0))
        });
        DetectorTable::from_parts(
            s0,
            [n_side, n_side],
            entries.iter().map(|e| e.0).collect(),
            entries.iter().map(|e| e.1).collect(),
            entries.iter().map(|e| e.2).collect(),
        )
        .unwrap()
    }

    /// Frames with a known radial background, plus bright spots, recover b within
    /// its Poisson error in every bin.
    #[test]
    fn recovers_radial_background() {
        let table = synthetic_table(400);
        let bins = RadialBins::uniform(&table, 40);
        let sum_c = bins.correction_sums(&table);
        let threshold = PoissonThreshold::lan18();
        let mut rng = Rng::new(42);
        for (level, frames) in [(0.006, 4), (0.3, 2), (5.0, 2)] {
            for _ in 0..frames {
                let truth: Vec<f64> = (0..bins.len())
                    .map(|j| level * (1.0 + 0.8 * (j as f64 / 6.0).sin()))
                    .collect();
                let mut counts = vec![0u32; table.len()];
                for (i, c) in counts.iter_mut().enumerate() {
                    let j = bins.bin_of(i as u32);
                    *c = rng.poisson(table.correction[i] * truth[j]) as u32;
                }
                // 200 spots of 4 pixels, 30 photons each.
                for _ in 0..200 {
                    let x = 2 + (rng.uniform() * 395.0) as usize;
                    let y = 2 + (rng.uniform() * 395.0) as usize;
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let p = (y + dy) * 400 + x + dx;
                        counts[table.lookup[p] as usize] += 30;
                    }
                }
                let entries: Vec<(u32, u32)> = counts
                    .iter()
                    .enumerate()
                    .filter(|&(_, &k)| k > 0)
                    .map(|(i, &k)| (i as u32, k))
                    .collect();
                let bg = estimate(&entries, &[], &table, &bins, &sum_c, threshold, 50);
                let mut chi2 = 0.0;
                for j in 0..bins.len() {
                    let sigma = (truth[j] / sum_c[j]).sqrt();
                    let z = (bg.b[j] - truth[j]) / sigma;
                    assert!(z.abs() < 5.0, "level {level} bin {j}: z = {z}");
                    chi2 += z * z;
                }
                // Mean z² ≈ 1 (40 bins: 5σ band on χ²/ν is ~ ±1.1).
                let mean = chi2 / bins.len() as f64;
                assert!(mean < 2.2, "level {level}: mean z² = {mean}");
            }
        }
    }
}
