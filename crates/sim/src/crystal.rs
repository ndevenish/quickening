//! The simulated crystals: the rotation crystal and its volume variation, and each
//! still's random crystal (docs/sim.md §2).

use crate::config::{RotationConfig, StillsConfig};
use crate::math::{M3, b_matrix, cos, deg, exp, mat_mul, quaternion};
use crate::rng::{Domain, Stream};

/// The illuminated-volume factor over a sweep:
/// `v(φ) = 1 + a₁cos(φ − φ₁) + a₂cos(2(φ − φ₂))`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VolumeModel {
    pub a1: f64,
    pub phi1: f64,
    pub a2: f64,
    pub phi2: f64,
}

impl VolumeModel {
    pub const FLAT: VolumeModel = VolumeModel {
        a1: 0.0,
        phi1: 0.0,
        a2: 0.0,
        phi2: 0.0,
    };

    pub fn at(&self, phi_deg: f64) -> f64 {
        1.0 + self.a1 * cos(deg(phi_deg - self.phi1))
            + self.a2 * cos(2.0 * deg(phi_deg - self.phi2))
    }
}

/// The rotation crystal: `A = U·B` at φ = 0 and its volume model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RotationCrystal {
    pub a_matrix: M3,
    pub volume: VolumeModel,
}

pub fn rotation_crystal(seed: u64, cell: [f64; 6], rot: &RotationConfig) -> RotationCrystal {
    let mut s = Stream::new(seed, Domain::Crystal, 0);
    let q = s.quaternion();
    let u = rot.orientation.unwrap_or_else(|| quaternion(q));
    // Split the amplitude between the two harmonics, the 2φ term (a plate) dominant.
    let (f1, f2) = (s.uniform(), s.uniform());
    let (p1, p2) = (s.uniform() * 360.0, s.uniform() * 180.0);
    let a = rot.scale_variation;
    RotationCrystal {
        a_matrix: mat_mul(&u, &b_matrix(cell)),
        volume: VolumeModel {
            a1: a * 0.4 * f1,
            phi1: p1,
            a2: a * (0.6 + 0.4 * f2),
            phi2: p2,
        },
    }
}

/// One still's crystal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StillCrystal {
    pub hit: bool,
    pub a_matrix: M3,
    pub cell: [f64; 6],
    /// Volume factor (mean 1 over crystals).
    pub scale: f64,
    pub wavelength: f64,
}

/// Image `i`'s crystal. Every draw is made whether or not the frame is a hit, so the
/// layout of the stream never changes.
pub fn still_crystal(
    seed: u64,
    i: usize,
    cell: [f64; 6],
    wavelength: f64,
    st: &StillsConfig,
) -> StillCrystal {
    let mut s = Stream::new(seed, Domain::Still, i as u64);
    let hit = s.uniform() < st.hit_rate;
    let q = s.quaternion();
    let n = [s.normal(), s.normal(), s.normal()];
    let size = s.normal();
    let wl = s.normal();
    // Equal cell lengths stay equal: each length takes the draw of the first equal one.
    let tied = |i: usize| (0..i).find(|&j| (cell[j] - cell[i]).abs() <= 1e-6 * cell[i]);
    let mut c = cell;
    for i in 0..3 {
        let src = tied(i).unwrap_or(i);
        c[i] = cell[i] * (1.0 + st.cell_sigma * n[src]);
    }
    let sig = st.size_sigma;
    StillCrystal {
        hit,
        a_matrix: mat_mul(&quaternion(q), &b_matrix(c)),
        cell: c,
        scale: exp(sig * size - sig * sig / 2.0),
        wavelength: wavelength * (1.0 + st.wavelength_sigma * wl),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volume_mean_is_one() {
        let v = VolumeModel {
            a1: 0.1,
            phi1: 30.0,
            a2: 0.2,
            phi2: 10.0,
        };
        let m: f64 = (0..3600).map(|i| v.at(f64::from(i) * 0.1)).sum::<f64>() / 3600.0;
        assert!((m - 1.0).abs() < 1e-12);
    }

    #[test]
    fn tied_cell_lengths() {
        let st = StillsConfig {
            n_images: 1,
            hit_rate: 1.0,
            size_sigma: 0.5,
            cell_sigma: 0.01,
            domain_size: 0.0,
            bandwidth: 0.0,
            wavelength_sigma: 0.0,
        };
        let c = still_crystal(1, 0, [79.0, 79.0, 38.0, 90.0, 90.0, 90.0], 1.0, &st);
        assert_eq!(c.cell[0], c.cell[1]);
        assert_ne!(c.cell[0], 79.0);
        assert_ne!(c.cell[2], 38.0);
    }
}
