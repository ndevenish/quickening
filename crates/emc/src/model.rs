//! Dense Cartesian reciprocal-space model with spherical lattice patches.

use crate::quaternion::{M3, Quat, inverse, mat_vec, matrix};
use crate::rng::Rng;
use crate::symmetry::b_matrix;
use rayon::prelude::*;
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub struct Model {
    pub(crate) side: usize,
    pub(crate) step: f64,
    pub(crate) d_min: f64,
    pub(crate) cell: [f64; 6],
    pub(crate) radius: f64,
    pub(crate) sigma: f64,
    pub(crate) group: Vec<Quat>,
    pub(crate) mask: Vec<bool>,
    pub(crate) values: Vec<f32>,
}

pub(crate) type Stencil = [(usize, f32); 8];

impl Model {
    /// Missing MTZ heights get seeded random heights. Supply symmetry-expanded HKLs.
    pub fn gaussian(
        cell: [f64; 6],
        d_min: f64,
        radius: f64,
        sigma: f64,
        group: &[Quat],
        seed: u64,
        heights: &BTreeMap<[i32; 3], f32>,
    ) -> Result<Self, String> {
        let mut rng = Rng::new(seed);
        let step = Self::default_step(cell);
        Self::gaussian_with(cell, d_min, radius, sigma, step, group, |hkl| {
            heights
                .get(&hkl)
                .copied()
                .unwrap_or_else(|| (0.1 + rng.uniform()) as f32)
        })
    }

    /// The default voxel, a quarter of the shortest reciprocal-lattice spacing
    /// (emc.md §3.4).
    pub fn default_step(cell: [f64; 6]) -> f64 {
        0.25 / cell[0].max(cell[1]).max(cell[2])
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gaussian_with(
        cell: [f64; 6],
        d_min: f64,
        radius: f64,
        sigma: f64,
        step: f64,
        group: &[Quat],
        mut height: impl FnMut([i32; 3]) -> f32,
    ) -> Result<Self, String> {
        if cell.iter().any(|x| !x.is_finite())
            || [d_min, radius, sigma, step]
                .iter()
                .any(|x| !x.is_finite() || *x <= 0.0)
            || group.is_empty()
        {
            return Err("invalid model resolution, peak width or symmetry".into());
        }
        let b = b_matrix(cell)?;
        let inverse = inverse(&b).ok_or("singular reciprocal cell")?;
        let half = ((1.0 / d_min + radius) / step).ceil() as usize;
        let side = half
            .checked_mul(2)
            .and_then(|v| v.checked_add(1))
            .ok_or("grid too large")?;
        let len = side.checked_pow(3).ok_or("grid too large")?;
        let mut model = Self {
            side,
            step,
            d_min,
            cell,
            radius,
            sigma,
            group: group.to_vec(),
            values: vec![0.; len],
            mask: vec![false; len],
        };
        for (hkl, center) in lattice_points(&b, &inverse, d_min, radius) {
            let height = height(hkl).max(0.);
            let lower = center
                .map(|x| (((x - radius) / step).ceil() as isize + half as isize).max(0) as usize);
            let upper = center.map(|x| {
                (((x + radius) / step).floor() as isize + half as isize).min(side as isize - 1)
                    as usize
            });
            for z in lower[2]..=upper[2] {
                for y in lower[1]..=upper[1] {
                    for x in lower[0]..=upper[0] {
                        let index = model.index(x, y, z);
                        let q = model.coordinate(index);
                        let distance = norm(std::array::from_fn(|a| q[a] - center[a]));
                        if distance <= radius {
                            model.mask[index] = true;
                            model.values[index] +=
                                height * libm::expf((-0.5 * (distance / sigma).powi(2)) as f32);
                        }
                    }
                }
            }
        }
        model.values = model.symmetrized(&model.values);
        Ok(model)
    }

    /// The reciprocal-lattice points whose patches make up the mask, in the crystal
    /// frame: every hkl ≠ 0 with |B·hkl| ≤ 1/d_min + radius.
    pub fn lattice_points(&self) -> Vec<[f64; 3]> {
        let b = b_matrix(self.cell).expect("the model's cell was validated");
        let inverse = inverse(&b).expect("the model's cell was validated");
        lattice_points(&b, &inverse, self.d_min, self.radius)
            .into_iter()
            .map(|(_, center)| center)
            .collect()
    }

    /// The patch radius around each lattice point (Å⁻¹).
    pub fn radius(&self) -> f64 {
        self.radius
    }

    /// The voxel edge (Å⁻¹).
    pub fn step(&self) -> f64 {
        self.step
    }

    pub fn cell(&self) -> [f64; 6] {
        self.cell
    }

    pub fn rotations(&self) -> &[Quat] {
        &self.group
    }

    pub fn values(&self) -> &[f32] {
        &self.values
    }

    pub fn coordinate(&self, index: usize) -> [f64; 3] {
        let n = self.side;
        [index % n, index / n % n, index / (n * n)].map(|x| (x as f64 - (n / 2) as f64) * self.step)
    }

    pub(crate) fn index(&self, x: usize, y: usize, z: usize) -> usize {
        (z * self.side + y) * self.side + x
    }

    pub(crate) fn stencil(&self, q: [f64; 3]) -> Stencil {
        let p = q.map(|q| q / self.step + (self.side / 2) as f64);
        if p.iter().any(|&x| x < 0. || x > (self.side - 1) as f64) {
            return [(0, 0.); 8];
        }
        let base = p.map(|x| (x.floor() as usize).min(self.side - 2));
        let fraction = std::array::from_fn::<_, 3, _>(|a| (p[a] - base[a] as f64) as f32);
        std::array::from_fn(|corner| {
            let offset = std::array::from_fn::<_, 3, _>(|a| (corner >> a) & 1);
            let index = self.index(
                base[0] + offset[0],
                base[1] + offset[1],
                base[2] + offset[2],
            );
            let weight = (0..3)
                .map(|a| {
                    if offset[a] == 0 {
                        1. - fraction[a]
                    } else {
                        fraction[a]
                    }
                })
                .product();
            (index, if self.mask[index] { weight } else { 0. })
        })
    }

    pub fn sample(&self, q: [f64; 3]) -> f32 {
        gather(&self.values, &self.stencil(q))
    }

    pub(crate) fn symmetrized(&self, values: &[f32]) -> Vec<f32> {
        let matrices: Vec<_> = self.group.iter().copied().map(matrix).collect();
        values
            .par_iter()
            .enumerate()
            .map(|(i, _)| {
                if !self.mask[i] {
                    return 0.;
                }
                let q = self.coordinate(i);
                let mut sum = 0.;
                let mut weight = 0.;
                for rotation in &matrices {
                    let rotated = mat_vec(rotation, q);
                    for sign in [1., -1.] {
                        let stencil = self.stencil(rotated.map(|x| sign * x));
                        sum += gather(values, &stencil);
                        weight += stencil.iter().map(|&(_, w)| w).sum::<f32>();
                    }
                }
                sum / weight
            })
            .collect()
    }
}

fn lattice_points(b: &M3, inverse: &M3, d_min: f64, radius: f64) -> Vec<([i32; 3], [f64; 3])> {
    let reach = 1.0 / d_min + radius;
    let bounds =
        inverse.map(|row| (row.iter().map(|x| x * x).sum::<f64>().sqrt() * reach).ceil() as i32);
    let mut points = Vec::new();
    for h in -bounds[0]..=bounds[0] {
        for k in -bounds[1]..=bounds[1] {
            for l in -bounds[2]..=bounds[2] {
                let hkl = [h, k, l];
                if hkl == [0; 3] {
                    continue;
                }
                let center = mat_vec(b, hkl.map(f64::from));
                if norm(center) <= reach {
                    points.push((hkl, center));
                }
            }
        }
    }
    points
}

pub(crate) fn norm(v: [f64; 3]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

pub(crate) fn gather(values: &[f32], stencil: &Stencil) -> f32 {
    stencil.iter().map(|&(i, w)| w * values[i]).sum()
}

pub(crate) fn splat(values: &mut [f32], stencil: &Stencil, value: f32) {
    for &(i, w) in stencil {
        values[i] += w * value;
    }
}
