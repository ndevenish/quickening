//! Candidate orientations per frame (plan Design §Rotation sampling, Decision 7;
//! [Lan18] §2.1, emc.md §5.2).
//!
//! A frame's candidate peaks (inside a resolution limit, 4 Å in [Lan18]) are rotated
//! into the crystal frame by each sample orientation `R_j`. A peak matches when it
//! lies within `r_p` (Å⁻¹) of a reciprocal-lattice point that the space group does not
//! extinguish. Orientations with at least `min_matches` matching peaks are the
//! frame's candidates; the global stage searches only those.

use quicken_index::symmetry::SpaceGroup;
use rayon::prelude::*;

use crate::quaternion::{M3, inverse, mat_mul, mat_vec, matrix};
use crate::sampling::Sampling;

/// Matching settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CandidateParams {
    /// Peaks with d below this (Å) are not used.
    pub d_min: f64,
    /// Match radius (Å⁻¹).
    pub r_p: f64,
    pub min_matches: usize,
}

impl Default for CandidateParams {
    fn default() -> Self {
        CandidateParams {
            d_min: 4.0,
            r_p: 0.005,
            min_matches: 3,
        }
    }
}

/// The orientations prepared for matching: `B⁻¹·R_j` per sample.
#[derive(Debug)]
pub struct Matcher<'a> {
    pub sampling: &'a Sampling,
    pub b: M3,
    pub group: &'a SpaceGroup,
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
        Ok(Matcher {
            sampling,
            b,
            group,
            to_hkl,
        })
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
        let need = params.min_matches.max(1);
        if peaks.len() < need {
            return;
        }
        let r2 = params.r_p * params.r_p;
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
                if dq[0] * dq[0] + dq[1] * dq[1] + dq[2] * dq[2] >= r2 {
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
            d_min: 4.0,
            r_p: 0.012,
            min_matches: peaks.len(),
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
}
