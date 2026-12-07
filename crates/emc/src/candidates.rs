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
//!
//! A local fit can promote a sample up to two matches short. With refinement,
//! a direction-scrambled copy of the frame calibrates the combined search.

use quicken_index::symmetry::SpaceGroup;
use rayon::prelude::*;

use crate::background::poisson_tail;
use crate::quaternion::{M3, from_axis_angle, inverse, mat_mul, mat_vec, matrix};
use crate::rng::Rng;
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
    /// Fit a local rotation to samples up to two matches below the threshold.
    /// Off by default because calibration adds a full search.
    pub refine: bool,
}

fn norm2(q: [f64; 3]) -> f64 {
    q[0] * q[0] + q[1] * q[1] + q[2] * q[2]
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
            refine: false,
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
    b_inv: M3,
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
            b_inv,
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

    /// The initial Poisson threshold and expected chance matches μ.
    /// Refinement can raise this threshold after scanning the scrambled peaks.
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
        let radii2: Vec<f64> = self.radii(peaks, params).iter().map(|r| r * r).collect();
        let seed_min = need.saturating_sub(2).max(3).min(need);
        let refinement = params.refine.then_some((seed_min, params.r_p.powi(2)));
        let scan = |peaks: &[[f64; 3]], threshold, visit: &mut dyn FnMut(u32, usize)| {
            self.scan(peaks, &radii2, threshold, refinement, visit);
        };
        let need = if let Some(rate) = params.false_rate.filter(|_| params.refine) {
            // Scramble each direction independently, preserving the radii and the
            // number of peaks. Calibrate the combined search on the entire zone:
            // subsampling would make a budget of only a few candidates too noisy.
            let mut rng = Rng::new(5);
            let scrambled: Vec<_> = peaks
                .iter()
                .map(|&q| mat_vec(&matrix(rng.quaternion()), [norm2(q).sqrt(), 0.0, 0.0]))
                .collect();
            let mut histogram = vec![0usize; peaks.len() + 1];
            scan(&scrambled, need, &mut |_, score| histogram[score] += 1);
            let mut tail = 0;
            let mut calibrated = need;
            for (score, &count) in histogram.iter().enumerate().skip(need).rev() {
                tail += count;
                if tail as f64 > rate {
                    calibrated = score + 1;
                    break;
                }
            }
            calibrated
        } else {
            need
        };
        scan(peaks, need, &mut visit);
    }

    fn scan(
        &self,
        peaks: &[[f64; 3]],
        radii2: &[f64],
        need: usize,
        refinement: Option<(usize, f64)>,
        visit: &mut dyn FnMut(u32, usize),
    ) {
        if need > peaks.len() {
            return;
        }
        let cutoff = refinement.map_or(need, |(seed_min, _)| seed_min.max(need.saturating_sub(2)));
        let pk: Vec<[f32; 3]> = peaks.iter().map(|q| q.map(|v| v as f32)).collect();
        for (j, m) in self.to_hkl.iter().enumerate() {
            let mut matches = 0;
            for (i, &p) in pk.iter().enumerate() {
                if matches + (pk.len() - i) < cutoff {
                    break;
                }
                let h = m.map(|row| row[0] * p[0] + row[1] * p[1] + row[2] * p[2]);
                matches += usize::from(self.match_hkl(h.map(f64::from), radii2[i]).is_some());
            }
            if let Some((_, tight_radius2)) = refinement.filter(|_| matches >= cutoff) {
                matches = matches.max(
                    self.refined_count(j, peaks, radii2, tight_radius2)
                        .min(matches + 2),
                );
            }
            if matches >= need {
                visit(j as u32, matches);
            }
        }
    }

    #[inline]
    fn match_hkl(&self, h: [f64; 3], radius2: f64) -> Option<[f64; 3]> {
        let rounded = h.map(f64::round);
        let residual = [0, 1, 2].map(|k| h[k] - rounded[k]);
        if norm2(mat_vec(&self.b, residual)) >= radius2 {
            return None;
        }
        let index = rounded.map(|v| v as i32);
        (index != [0, 0, 0] && !self.group.is_absent(index)).then_some(rounded)
    }

    fn refined_count(
        &self,
        j: usize,
        peaks: &[[f64; 3]],
        radii2: &[f64],
        tight_radius2: f64,
    ) -> usize {
        let rotation = matrix(self.sampling.quats[j]);
        let to_hkl = mat_mul(&self.b_inv, &rotation);
        let mut normal = [[0.0; 3]; 3];
        let mut rhs = [0.0; 3];
        for (&peak, &radius2) in peaks.iter().zip(radii2) {
            let Some(hkl) = self.match_hkl(mat_vec(&to_hkl, peak), radius2) else {
                continue;
            };
            let q = mat_vec(&rotation, peak);
            let target = mat_vec(&self.b, hkl);
            // Minimise |q + ω × q − target|² for the local rotation vector ω.
            for i in 0..3 {
                let (a, b) = ((i + 1) % 3, (i + 2) % 3);
                rhs[i] += q[a] * target[b] - q[b] * target[a];
                for k in 0..3 {
                    normal[i][k] -= q[i] * q[k];
                }
                normal[i][i] += norm2(q);
            }
        }
        // Nearly collinear correspondences cannot constrain the local rotation.
        let scale = normal[0][0] + normal[1][1] + normal[2][2];
        if scale <= 0.0 {
            return 0;
        }
        let Some(inv) = inverse(&normal.map(|row| row.map(|v| v / scale))) else {
            return 0;
        };
        if inv.iter().flatten().any(|v| v.abs() > 1e8) {
            return 0;
        }
        let step = mat_vec(&inv, rhs.map(|v| v / scale));
        let angle = norm2(step).sqrt();
        if !angle.is_finite() || angle <= f64::EPSILON {
            return 0;
        }
        let correction = matrix(from_axis_angle(
            step.map(|v| v / angle),
            angle.min(delta_theta(self.sampling.n)),
        ));
        let refined = mat_mul(&self.b_inv, &mat_mul(&correction, &rotation));
        peaks
            .iter()
            .filter(|&&q| {
                self.match_hkl(mat_vec(&refined, q), tight_radius2)
                    .is_some()
            })
            .count()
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
            refine: false,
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

    #[test]
    fn refinement_recovers_a_sample_two_matches_short() {
        let sg = SpaceGroup::from_name("P1").unwrap();
        let b = b_matrix([50.0, 50.0, 50.0, 90.0, 90.0, 90.0]).unwrap();
        let sampling = Sampling {
            n: 70,
            group: vec![crate::quaternion::IDENTITY],
            align: crate::quaternion::IDENTITY,
            exact_order: 1,
            quats: vec![crate::quaternion::IDENTITY],
            weights: vec![1.0],
            zone_fraction: 1.0,
        };
        let matcher = Matcher::new(&sampling, b, &sg).unwrap();
        let lab = matrix(from_axis_angle([0.0, 0.0, 1.0], 0.012));
        let peaks = [
            [1., 0., 5.],
            [0., 2., 7.],
            [2., 1., 4.],
            [10., 0., 0.],
            [0., 10., 0.],
        ]
        .map(|h| mat_vec(&lab, mat_vec(&b, h)));
        let mut params = CandidateParams {
            r_p: 0.0006,
            kappa: 0.0,
            min_matches: 5,
            false_rate: None,
            refine: false,
            ..CandidateParams::default()
        };
        // The first three peaks are close to the rotation axis and seed the fit.
        assert!(matcher.candidates(&peaks, &params).is_empty());
        params.refine = true;
        assert_eq!(matcher.candidates(&peaks, &params), vec![0]);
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
