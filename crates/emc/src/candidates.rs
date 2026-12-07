//! Candidate orientations per frame (plan Design §Rotation sampling, Decision 7;
//! [Lan18] §2.1, emc.md §5.2).
//!
//! A frame's candidate peaks (inside a resolution limit, 4 Å in [Lan18]) are rotated
//! into the crystal frame by each sample orientation `R_j`. A peak matches when it
//! lies within `r_p` (Å⁻¹) of a reciprocal-lattice point that the space group does not
//! extinguish. Orientations with at least `min_matches` matching peaks are the
//! frame's candidates; the global stage searches only those.
//!
//! Two refinements over [Lan18]'s fixed radius and count (parity record, packet 2):
//! - the radius grows with |q| to absorb the sampling error: a sample up to δθ from
//!   the true orientation moves a peak by up to δθ·|q|, so peak i matches within
//!   `r_p + κ·δθ·|q_i|`;
//! - the count is set per frame from the chance-match rate. A peak lands within r_i
//!   of an allowed lattice point by chance with probability p_i ≈ (4/3)π r_i³ ρ (ρ the
//!   allowed points per Å⁻³), so a wrong orientation matches ~Poisson(μ = Σ p_i)
//!   peaks. The threshold is the smallest m ≥ `min_matches` with
//!   M · P(X ≥ m) ≤ `false_rate`, M the orientations searched: about `false_rate`
//!   chance candidates per frame.

use quicken_index::symmetry::SpaceGroup;
use rayon::prelude::*;

use crate::background::poisson_tail;
use crate::quaternion::{M3, inverse, mat_mul, mat_vec, matrix};
use crate::sampling::{Sampling, delta_theta};

/// Matching settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CandidateParams {
    /// Peaks with d below this (Å) are not used.
    pub d_min: f64,
    /// Match radius at |q| = 0 (Å⁻¹).
    pub r_p: f64,
    /// The radius grows by `kappa·δθ·|q|` (0: [Lan18]'s fixed radius).
    pub kappa: f64,
    /// The least number of matches.
    pub min_matches: usize,
    /// Raise the count per frame so that about this many chance candidates are
    /// expected (`None`: the count is `min_matches`).
    pub false_rate: Option<f64>,
}

impl Default for CandidateParams {
    /// The best measured on albion and lysozyme (parity record, packet 2): r_p =
    /// 0.001 Å⁻¹, κ = 0.5, ≥ 3 matches, about 10 chance candidates per frame.
    fn default() -> Self {
        CandidateParams {
            d_min: 4.0,
            r_p: 0.001,
            kappa: 0.5,
            min_matches: 3,
            false_rate: Some(10.0),
        }
    }
}

/// The orientations prepared for matching: `B⁻¹·R_j` per sample.
#[derive(Debug)]
pub struct Matcher<'a> {
    pub sampling: &'a Sampling,
    pub b: M3,
    pub group: &'a SpaceGroup,
    /// Allowed reciprocal-lattice points per Å⁻³ (centring absences removed).
    pub density: f64,
    to_hkl: Vec<[[f32; 3]; 3]>,
}

impl<'a> Matcher<'a> {
    pub fn new(
        sampling: &'a Sampling,
        b: M3,
        group: &'a SpaceGroup,
    ) -> Result<Matcher<'a>, String> {
        let b_inv = inverse(&b).ok_or("singular B")?;
        let to_hkl = sampling
            .quats
            .par_iter()
            .map(|&q| mat_mul(&b_inv, &matrix(q)).map(|r| r.map(|v| v as f32)))
            .collect();
        let det = b[0][0] * (b[1][1] * b[2][2] - b[1][2] * b[2][1])
            - b[0][1] * (b[1][0] * b[2][2] - b[1][2] * b[2][0])
            + b[0][2] * (b[1][0] * b[2][1] - b[1][1] * b[2][0]);
        let centring = group
            .ops
            .iter()
            .filter(|op| op.r == quicken_index::symmetry::Op::IDENTITY.r)
            .count()
            .max(1);
        Ok(Matcher {
            sampling,
            b,
            group,
            density: 1.0 / (det.abs() * centring as f64),
            to_hkl,
        })
    }

    /// Each peak's match radius (Å⁻¹).
    pub fn radii(&self, peaks: &[[f64; 3]], params: &CandidateParams) -> Vec<f64> {
        let slack = params.kappa * delta_theta(self.sampling.n);
        peaks
            .iter()
            .map(|q| params.r_p + slack * (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt())
            .collect()
    }

    /// The number of matches a frame's candidate needs, and the expected chance
    /// matches μ of a wrong orientation.
    pub fn threshold(&self, peaks: &[[f64; 3]], params: &CandidateParams) -> (usize, f64) {
        let mu: f64 = self
            .radii(peaks, params)
            .iter()
            .map(|r| (4.0 / 3.0 * std::f64::consts::PI * r.powi(3) * self.density).min(1.0))
            .sum();
        let base = params.min_matches.max(1);
        let Some(rate) = params.false_rate else {
            return (base, mu);
        };
        let m = self.to_hkl.len() as f64;
        let need = (base..=peaks.len().max(base))
            .find(|&k| m * poisson_tail(k as u32, mu) <= rate)
            .unwrap_or(peaks.len().max(base) + 1);
        (need, mu)
    }

    /// The peaks a frame matches with: lab-frame q of those with d ≥ `d_min`.
    pub fn usable_peaks(peaks: &[[f64; 3]], d_min: f64) -> Vec<[f64; 3]> {
        let q2 = 1.0 / (d_min * d_min);
        peaks
            .iter()
            .copied()
            .filter(|q| q[0] * q[0] + q[1] * q[1] + q[2] * q[2] <= q2)
            .collect()
    }

    /// Call `visit(j, matches)` for every candidate orientation of a frame with these
    /// (already resolution-filtered) peaks.
    pub fn for_each_candidate(
        &self,
        peaks: &[[f64; 3]],
        params: &CandidateParams,
        mut visit: impl FnMut(u32, usize),
    ) {
        let (need, _) = self.threshold(peaks, params);
        if peaks.len() < need {
            return;
        }
        let r2: Vec<f64> = self.radii(peaks, params).iter().map(|r| r * r).collect();
        let b = self.b;
        let pk: Vec<[f32; 3]> = peaks.iter().map(|q| q.map(|v| v as f32)).collect();
        for (j, m) in self.to_hkl.iter().enumerate() {
            let mut matches = 0;
            for (i, p) in pk.iter().enumerate() {
                if matches + (pk.len() - i) < need {
                    break;
                }
                let h = [
                    m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2],
                    m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2],
                    m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2],
                ];
                let hr = h.map(f32::round);
                let dh = [0, 1, 2].map(|k| f64::from(h[k] - hr[k]));
                let dq = mat_vec(&b, dh);
                if dq[0] * dq[0] + dq[1] * dq[1] + dq[2] * dq[2] >= r2[i] {
                    continue;
                }
                let hi = hr.map(|v| v as i32);
                if hi == [0, 0, 0] || self.group.is_absent(hi) {
                    continue;
                }
                matches += 1;
            }
            if matches >= need {
                visit(j as u32, matches);
            }
        }
    }

    /// A frame's candidate orientations (sample indices, ascending).
    pub fn candidates(&self, peaks: &[[f64; 3]], params: &CandidateParams) -> Vec<u32> {
        let usable = Self::usable_peaks(peaks, params.d_min);
        let mut out = Vec::new();
        self.for_each_candidate(&usable, params, |j, _| out.push(j));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quaternion::{Quat, angle, mul, transpose};
    use crate::rng::Rng;
    use crate::symmetry::{b_matrix, laue_rotations};

    /// Peaks predicted from a known orientation make it (or a sample within δθ of it)
    /// a candidate; random peaks rarely do.
    #[test]
    fn finds_the_true_orientation() {
        let cell = [51.07, 51.07, 51.07, 90.0, 90.0, 90.0];
        let sg = SpaceGroup::from_name("I23").unwrap();
        let b = b_matrix(cell).unwrap();
        let g = laue_rotations(&sg, &b).unwrap();
        let zone = Sampling::zone(20, &g);
        let matcher = Matcher::new(&zone, b, &sg).unwrap();
        let mut rng = Rng::new(5);
        let truth: Quat = rng.quaternion();
        let r_t = transpose(&matrix(truth)); // crystal → lab
        // Lattice points within 4 Å, in the lab frame, as a still sees them (a few).
        let mut peaks = Vec::new();
        for h in -12i32..=12 {
            for k in -12i32..=12 {
                for l in -12i32..=12 {
                    if (h + k + l) % 2 != 0 || (h, k, l) == (0, 0, 0) {
                        continue;
                    }
                    let q = mat_vec(&b, [h, k, l].map(f64::from));
                    let ql = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
                    if ql < 0.25 && rng.uniform() < 0.003 {
                        peaks.push(mat_vec(&r_t, q));
                    }
                }
            }
        }
        assert!(peaks.len() >= 5, "{}", peaks.len());
        // δθ(20) ≈ 0.047 rad moves a 4 Å peak by ≤ 0.012 Å⁻¹.
        let params = CandidateParams {
            r_p: 0.012,
            kappa: 0.0,
            min_matches: peaks.len(),
            false_rate: None,
            ..CandidateParams::default()
        };
        let cands = matcher.candidates(&peaks, &params);
        assert!(!cands.is_empty());
        let best = cands
            .iter()
            .map(|&j| {
                g.iter()
                    .map(|&gg| angle(mul(gg, zone.quats[j as usize]), truth))
                    .fold(f64::MAX, f64::min)
            })
            .fold(f64::MAX, f64::min);
        assert!(best <= crate::sampling::delta_theta(20), "{best}");
        // Random peak directions match far fewer orientations.
        let random: Vec<[f64; 3]> = peaks
            .iter()
            .map(|q| {
                let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
                mat_vec(&matrix(rng.quaternion()), [l, 0.0, 0.0])
            })
            .collect();
        assert!(matcher.candidates(&random, &params).len() < cands.len().max(1));
    }

    /// The chance-rate threshold rises with the frame's peaks and their radii.
    #[test]
    fn threshold_follows_the_chance_rate() {
        let cell = [79.1, 79.1, 37.9, 90.0, 90.0, 90.0];
        let sg = SpaceGroup::from_name("P43212").unwrap();
        let b = b_matrix(cell).unwrap();
        let zone = Sampling::zone(20, &laue_rotations(&sg, &b).unwrap());
        let m = Matcher::new(&zone, b, &sg).unwrap();
        // Primitive: one allowed point per reciprocal cell, V* = 1/V.
        assert!((m.density - 79.1 * 79.1 * 37.9).abs() < 1e-6 * m.density);
        let peaks = |n: usize| vec![[0.1, 0.0, 0.0]; n];
        let p = CandidateParams::default();
        let (few, mu_few) = m.threshold(&peaks(2), &p);
        let (many, mu_many) = m.threshold(&peaks(80), &p);
        assert_eq!(few, 3);
        assert!(many > few && mu_many > mu_few);
        // M · P(X ≥ need) ≤ false_rate, and not for need − 1.
        let tail = |k: usize, mu: f64| zone.len() as f64 * poisson_tail(k as u32, mu);
        assert!(tail(many, mu_many) <= 10.0 && tail(many - 1, mu_many) > 10.0);
    }
}
