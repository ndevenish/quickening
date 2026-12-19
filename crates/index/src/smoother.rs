//! DIALS' `GaussianSmoother` (`dials/algorithms/refinement/gaussian_smoother.h`),
//! after Aimless' `SmoothedValue`: a scan-varying parameter is a set of sample
//! values whose value at a scan coordinate is a Gaussian-weighted mean of the
//! `num_average` nearest samples (docs/quicken-refine-plan.md R2).

/// Sample positions and smoothing width over a raw coordinate range.
#[derive(Clone, Debug, PartialEq)]
pub struct Smoother {
    x0: f64,
    spacing: f64,
    half_average: f64,
    sigma: f64,
    intervals: usize,
    values: usize,
    average: usize,
    positions: Vec<f64>,
}

/// The value at one point with the nonzero weights `(sample, weight)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Weights {
    pub value: f64,
    pub weights: Vec<(usize, f64)>,
    pub sum: f64,
}

/// `boost::math::iround`: nearest integer, halves away from zero.
fn iround(x: f64) -> i64 {
    x.round() as i64
}

impl Smoother {
    /// `num_intervals` sample intervals over `x_range`, averaging 3 values with
    /// the default width, as the DIALS constructor.
    pub fn new(x_range: [f64; 2], num_intervals: usize) -> Result<Self, String> {
        if num_intervals == 0 {
            return Err("GaussianSmoother: at least one interval is required".into());
        }
        let values = match num_intervals {
            1 => 2,
            2 => 3,
            n => n + 2,
        };
        let spacing = (x_range[1] - x_range[0]) / num_intervals as f64;
        if spacing.partial_cmp(&0.) != Some(std::cmp::Ordering::Greater) {
            return Err("GaussianSmoother: the range must be increasing".into());
        }
        let offset = if values < 4 { 0. } else { 0.5 };
        let mut s = Self {
            x0: x_range[0],
            spacing,
            half_average: 0.,
            sigma: 0.,
            intervals: num_intervals,
            values,
            average: 0,
            positions: (0..values).map(|i| i as f64 - offset).collect(),
        };
        s.set_smoothing(3, -1.)?;
        Ok(s)
    }

    /// Average `num_average` values (clamped to the value count) with Gaussian
    /// width `sigma`, or the default for `num_average` if `sigma < 0`.
    pub fn set_smoothing(&mut self, num_average: usize, sigma: f64) -> Result<(), String> {
        let average = num_average.min(self.values);
        if !(1..=5).contains(&average) {
            return Err("GaussianSmoother:: num_average must be between 1 & 5".into());
        }
        if sigma == 0. {
            return Err("GaussianSmoother:: sigma cannot be set equal to zero".into());
        }
        self.average = average;
        self.half_average = average as f64 / 2.;
        self.sigma = if sigma < 0. {
            0.65 + 0.05 * (average as f64 - 2.)
        } else {
            sigma
        };
        Ok(())
    }

    pub fn num_values(&self) -> usize {
        self.values
    }
    pub fn num_samples(&self) -> usize {
        self.intervals
    }
    pub fn num_average(&self) -> usize {
        self.average
    }
    pub fn sigma(&self) -> f64 {
        self.sigma
    }
    pub fn spacing(&self) -> f64 {
        self.spacing
    }
    pub fn positions(&self) -> &[f64] {
        &self.positions
    }

    fn range(&self, z: f64) -> (usize, usize) {
        let n = self.values as i64;
        if n <= 3 {
            return (0, self.values);
        }
        let mut i1 = iround(z - self.half_average) + 1;
        let mut i2 = i1 + self.average as i64;
        if i1 < 0 {
            i1 = 0;
            i2 = i2.max(2);
        }
        if i2 > n {
            i2 = n;
            i1 = i1.min(n - 2);
        }
        (i1 as usize, i2 as usize)
    }

    /// The smoothed value of `values` at raw coordinate `x`, with its weights.
    pub fn value_weight(&self, x: f64, values: &[f64]) -> Weights {
        debug_assert_eq!(values.len(), self.values);
        let z = (x - self.x0) / self.spacing;
        let (i1, i2) = self.range(z);
        let (mut sumwv, mut sum) = (0., 0.);
        let mut weights = Vec::with_capacity(i2 - i1);
        for (i, &v) in values.iter().enumerate().take(i2).skip(i1) {
            let ds = (z - self.positions[i]) / self.sigma;
            let w = (-ds * ds).exp();
            sumwv += w * v;
            sum += w;
            weights.push((i, w));
        }
        let value = if sum > 0. { sumwv / sum } else { 0. };
        Weights {
            value,
            weights,
            sum,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_matches_dials() {
        let s = Smoother::new([0., 10.], 1).unwrap();
        assert_eq!((s.num_values(), s.num_average()), (2, 2));
        assert_eq!(s.positions(), [0., 1.]);
        assert!((s.sigma() - 0.65).abs() < 1e-15);
        let s = Smoother::new([0., 10.], 2).unwrap();
        assert_eq!((s.num_values(), s.num_average()), (3, 3));
        let s = Smoother::new([0., 100.], 5).unwrap();
        assert_eq!(s.num_values(), 7);
        assert_eq!(s.positions(), [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5]);
        assert!((s.sigma() - 0.7).abs() < 1e-15);
        assert_eq!(s.spacing(), 20.);
    }

    #[test]
    fn constant_values_stay_constant() {
        let s = Smoother::new([0., 100.], 5).unwrap();
        let v = vec![2.5; s.num_values()];
        for x in [0., 0.1, 13., 50., 99.9, 100.] {
            let w = s.value_weight(x, &v);
            assert!((w.value - 2.5).abs() < 1e-14);
            let sum: f64 = w.weights.iter().map(|p| p.1).sum();
            assert!((sum - w.sum).abs() < 1e-15);
        }
    }

    #[test]
    fn neighbours_and_boundaries() {
        let s = Smoother::new([0., 100.], 5).unwrap();
        let v: Vec<f64> = (0..7).map(|i| i as f64).collect();
        // z = 0: iround(0 - 1.5) + 1 = -1 → clamp to [0, 2).
        let w = s.value_weight(0., &v);
        assert_eq!(w.weights.iter().map(|p| p.0).collect::<Vec<_>>(), [0, 1]);
        // z = 2.5: iround(1.0) + 1 = 2 → [2, 5).
        let w = s.value_weight(50., &v);
        assert_eq!(w.weights.iter().map(|p| p.0).collect::<Vec<_>>(), [2, 3, 4]);
        assert!((w.value - 3.).abs() < 1e-12);
        // z = 5: iround(3.5) + 1 = 5 → [5, 8) clamped to [5, 7).
        let w = s.value_weight(100., &v);
        assert_eq!(w.weights.iter().map(|p| p.0).collect::<Vec<_>>(), [5, 6]);
    }
}
