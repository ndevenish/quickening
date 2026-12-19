//! DIALS `ModelRankWeighted`: rank candidate solutions by unit cell volume,
//! positional RMSD and indexed fraction, each as a log₂ score above the best.

/// One evaluated candidate.
#[derive(Debug, Clone, Copy)]
pub struct Solution {
    pub volume: f64,
    /// `sqrt(rmsd_x² + rmsd_y²)` (mm).
    pub rmsd_xy: f64,
    pub fraction_indexed: f64,
}

/// `indexing.basis_vector_combinations.weighted`.
#[derive(Debug, Clone, Copy)]
pub struct Weights {
    pub power: i32,
    pub volume: f64,
    pub n_indexed: f64,
    pub rmsd: f64,
}

impl Default for Weights {
    fn default() -> Self {
        Self {
            power: 1,
            volume: 1.,
            n_indexed: 1.,
            rmsd: 1.,
        }
    }
}

/// The combined score of each solution; lower is better.
pub fn scores(s: &[Solution], w: &Weights) -> Vec<f64> {
    let log2 = |x: f64| x.ln() / std::f64::consts::LN_2;
    let rel = |v: Vec<f64>, best_low: bool| -> Vec<f64> {
        let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        v.into_iter()
            .map(|x| if best_low { x - lo } else { hi - x })
            .collect()
    };
    let volume = rel(s.iter().map(|x| log2(x.volume)).collect(), true);
    let rmsd = rel(s.iter().map(|x| log2(x.rmsd_xy)).collect(), true);
    let frac = rel(s.iter().map(|x| log2(x.fraction_indexed)).collect(), false);
    (0..s.len())
        .map(|i| {
            (w.n_indexed * frac[i]).powi(w.power)
                + (w.volume * volume[i]).powi(w.power)
                + (w.rmsd * rmsd[i]).powi(w.power)
        })
        .collect()
}

/// The index of the best solution: the first lowest combined score.
pub fn best(s: &[Solution], w: &Weights) -> Option<usize> {
    let scores = scores(s, w);
    let mut order: Vec<usize> = (0..s.len()).collect();
    order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    order.first().copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smaller_cell_with_equal_fit_wins() {
        let s = [
            Solution {
                volume: 2e5,
                rmsd_xy: 0.05,
                fraction_indexed: 0.9,
            },
            Solution {
                volume: 1e5,
                rmsd_xy: 0.05,
                fraction_indexed: 0.9,
            },
            Solution {
                volume: 1e5,
                rmsd_xy: 0.2,
                fraction_indexed: 0.9,
            },
        ];
        assert_eq!(best(&s, &Weights::default()), Some(1));
        let sc = scores(&s, &Weights::default());
        assert!((sc[0] - 1.).abs() < 1e-12 && (sc[2] - 2.).abs() < 1e-12);
    }
}
