//! Cartesian reciprocal-space model with spherical lattice patches, stored densely or
//! as one box of voxels per lattice point (packet 12).

use crate::quaternion::{M3, Quat, inverse, mat_vec, matrix};
use crate::rng::Rng;
use crate::symmetry::b_matrix;
use rayon::prelude::*;
use std::collections::BTreeMap;

/// How the model's voxels are stored.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Storage {
    /// One cube over the whole resolution sphere.
    #[default]
    Dense,
    /// One box of voxels per lattice point, on the dense grid's voxel lattice: the same
    /// samples for a fraction of the memory when the voxel is much finer than the
    /// lattice spacing.
    Patches,
}

/// The patch radius around a lattice point at distance |q| from the origin:
/// `base + growth·|q|` (Å⁻¹). The growth term covers what widens a spot with |q|: the
/// orientation sampling's error δθ·|q|, mosaicity and cell spread.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Radius {
    pub base: f64,
    /// Radians: Å⁻¹ of radius per Å⁻¹ of |q|.
    pub growth: f64,
}

impl Radius {
    pub fn at(&self, q: f64) -> f64 {
        self.base + self.growth * q
    }
}

impl From<f64> for Radius {
    fn from(base: f64) -> Self {
        Self { base, growth: 0. }
    }
}

/// Global voxel g sits at q = g·step; storage index i of the dense cube holds
/// g = (x, y, z) − half.
#[derive(Clone, Debug)]
pub(crate) enum Layout {
    Dense { side: usize },
    Bricks(Bricks),
}

#[derive(Clone, Debug)]
pub(crate) struct Bricks {
    /// q → fractional hkl (B⁻¹).
    pub(crate) to_fractional: M3,
    /// |h|, |k|, |l| limits of `table`.
    pub(crate) bounds: [i32; 3],
    /// Brick of each hkl, u32::MAX for none, (h, k, l) row-major from −bounds.
    pub(crate) table: Vec<u32>,
    /// Lowest global voxel of each brick.
    pub(crate) origin: Vec<[i64; 3]>,
    /// Voxels along each edge of every brick.
    pub(crate) n: usize,
}

impl Bricks {
    fn brick_of(&self, q: [f64; 3]) -> Option<usize> {
        let f = mat_vec(&self.to_fractional, q);
        let mut slot = 0usize;
        for a in 0..3 {
            let h = f[a].round();
            let bound = f64::from(self.bounds[a]);
            if h.is_nan() || h.abs() > bound {
                return None;
            }
            slot = slot * (2 * self.bounds[a] as usize + 1) + (h + bound) as usize;
        }
        let brick = self.table[slot];
        (brick != u32::MAX).then_some(brick as usize)
    }

    fn local(&self, brick: usize, g: [i64; 3]) -> Option<usize> {
        let o = self.origin[brick];
        let n = self.n as i64;
        let l: [i64; 3] = std::array::from_fn(|a| g[a] - o[a]);
        l.iter()
            .all(|&v| (0..n).contains(&v))
            .then(|| brick * self.n.pow(3) + ((l[2] * n + l[1]) * n + l[0]) as usize)
    }
}

#[derive(Clone, Debug)]
pub struct Model {
    pub(crate) layout: Layout,
    /// The dense cube's centre voxel, kept by both layouts so their interpolation
    /// arithmetic is the same.
    pub(crate) half: usize,
    pub(crate) step: f64,
    pub(crate) d_min: f64,
    pub(crate) cell: [f64; 6],
    /// The patch radius at |q| = 0; [`Model::radius_at`] adds the growth.
    pub(crate) radius: f64,
    pub(crate) growth: f64,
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
        Self::gaussian_with(
            cell,
            d_min,
            radius,
            sigma,
            step,
            Storage::Dense,
            group,
            |hkl| {
                heights
                    .get(&hkl)
                    .copied()
                    .unwrap_or_else(|| (0.1 + rng.uniform()) as f32)
            },
        )
    }

    /// The default voxel, a quarter of the shortest reciprocal-lattice spacing
    /// (emc.md §3.4).
    pub fn default_step(cell: [f64; 6]) -> f64 {
        0.25 / cell[0].max(cell[1]).max(cell[2])
    }

    /// Gaussian peaks of width `sigma` and the given heights in patches of `radius`, on a
    /// grid of voxel `step` stored as `storage`. `height` is called once per lattice
    /// point; supply symmetry-consistent heights.
    #[allow(clippy::too_many_arguments)]
    pub fn gaussian_with(
        cell: [f64; 6],
        d_min: f64,
        radius: impl Into<Radius>,
        sigma: f64,
        step: f64,
        storage: Storage,
        group: &[Quat],
        mut height: impl FnMut([i32; 3]) -> f32,
    ) -> Result<Self, String> {
        let shape: Radius = radius.into();
        if cell.iter().any(|x| !x.is_finite())
            || [d_min, shape.base, sigma, step]
                .iter()
                .any(|x| !x.is_finite() || *x <= 0.0)
            || !(0.0..0.5).contains(&shape.growth)
            || group.is_empty()
        {
            return Err("invalid model resolution, peak width, radius growth or symmetry".into());
        }
        let radius = shape.base;
        let b = b_matrix(cell)?;
        let inverse = inverse(&b).ok_or("singular reciprocal cell")?;
        let half = ((1.0 / d_min + shape.at(1.0 / d_min)) / step).ceil() as usize;
        let side = half
            .checked_mul(2)
            .and_then(|v| v.checked_add(1))
            .ok_or("grid too large")?;
        let points = lattice_points(&b, &inverse, d_min, shape);
        // Bricks are sized for the widest patch.
        let widest = points
            .iter()
            .map(|p| shape.at(norm(p.1)))
            .fold(radius, f64::max);
        let (layout, len) = match storage {
            Storage::Dense => (
                Layout::Dense { side },
                side.checked_pow(3).ok_or("grid too large")?,
            ),
            Storage::Patches => {
                // A sample's brick is its nearest lattice point by rounding hkl; that
                // is exact while every stencil touching a patch lies within half a
                // spacing of its lattice point.
                let lengths = inverse.map(norm);
                if lengths
                    .iter()
                    .any(|&l| (widest + 3f64.sqrt() * step) * l >= 0.5)
                {
                    return Err("patch storage needs radius + √3·step below half the \
                                lattice spacing"
                        .into());
                }
                let edge = widest + 1.5 * step;
                let n = (2. * edge / step).floor() as usize + 2;
                let bounds =
                    std::array::from_fn(|a| points.iter().map(|p| p.0[a].abs()).max().unwrap_or(0));
                let dims = bounds.map(|b: i32| 2 * b as usize + 1);
                let mut table = vec![u32::MAX; dims[0] * dims[1] * dims[2]];
                let mut origin = Vec::with_capacity(points.len());
                for (brick, (hkl, center)) in points.iter().enumerate() {
                    let slot = ((hkl[0] + bounds[0]) as usize * dims[1]
                        + (hkl[1] + bounds[1]) as usize)
                        * dims[2]
                        + (hkl[2] + bounds[2]) as usize;
                    table[slot] = u32::try_from(brick).map_err(|_| "too many bricks")?;
                    origin.push(center.map(|c| ((c - edge) / step).floor() as i64));
                }
                let len = points.len().checked_mul(n.pow(3)).ok_or("grid too large")?;
                (
                    Layout::Bricks(Bricks {
                        to_fractional: inverse,
                        bounds,
                        table,
                        origin,
                        n,
                    }),
                    len,
                )
            }
        };
        let mut model = Self {
            layout,
            half,
            step,
            d_min,
            cell,
            radius,
            growth: shape.growth,
            sigma,
            group: group.to_vec(),
            values: vec![0.; len],
            mask: vec![false; len],
        };
        for (hkl, center) in points {
            let height = height(hkl).max(0.);
            let radius = shape.at(norm(center));
            let lower = center.map(|x| ((x - radius) / step).ceil() as i64);
            let upper = center.map(|x| ((x + radius) / step).floor() as i64);
            let brick = match &model.layout {
                Layout::Dense { .. } => None,
                Layout::Bricks(bricks) => bricks.brick_of(center),
            };
            for z in lower[2]..=upper[2] {
                for y in lower[1]..=upper[1] {
                    for x in lower[0]..=upper[0] {
                        let g = [x, y, z];
                        let index = match (&model.layout, brick) {
                            (Layout::Bricks(bricks), Some(brick)) => bricks.local(brick, g),
                            _ => model.voxel(g),
                        };
                        let Some(index) = index else { continue };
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
    /// frame: every hkl ≠ 0 whose patch reaches inside 1/d_min.
    pub fn lattice_points(&self) -> Vec<[f64; 3]> {
        let b = b_matrix(self.cell).expect("the model's cell was validated");
        let inverse = inverse(&b).expect("the model's cell was validated");
        lattice_points(&b, &inverse, self.d_min, self.shape())
            .into_iter()
            .map(|(_, center)| center)
            .collect()
    }

    /// The patch radius at |q| = 0 (Å⁻¹).
    pub fn radius(&self) -> f64 {
        self.radius
    }

    /// The patch radius and its growth with |q|.
    pub fn shape(&self) -> Radius {
        Radius {
            base: self.radius,
            growth: self.growth,
        }
    }

    /// The patch radius around a lattice point at distance `q` from the origin (Å⁻¹).
    pub fn radius_at(&self, q: f64) -> f64 {
        self.shape().at(q)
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

    pub fn storage(&self) -> Storage {
        match self.layout {
            Layout::Dense { .. } => Storage::Dense,
            Layout::Bricks(_) => Storage::Patches,
        }
    }

    /// The global voxel (q = g·step) of a storage index.
    pub(crate) fn global(&self, index: usize) -> [i64; 3] {
        match &self.layout {
            Layout::Dense { side } => {
                let n = *side;
                [index % n, index / n % n, index / (n * n)].map(|x| x as i64 - self.half as i64)
            }
            Layout::Bricks(bricks) => {
                let n = bricks.n;
                let (brick, local) = (index / n.pow(3), index % n.pow(3));
                let o = bricks.origin[brick];
                let l = [local % n, local / n % n, local / (n * n)];
                std::array::from_fn(|a| o[a] + l[a] as i64)
            }
        }
    }

    pub fn coordinate(&self, index: usize) -> [f64; 3] {
        self.global(index).map(|g| g as f64 * self.step)
    }

    /// The storage index of global voxel `g`, if it is stored. Patch storage holds the
    /// voxels around lattice points only; every other voxel is off-lattice, fixed zero.
    pub(crate) fn voxel(&self, g: [i64; 3]) -> Option<usize> {
        match &self.layout {
            Layout::Dense { side } => {
                let x: [i64; 3] = g.map(|v| v + self.half as i64);
                x.iter()
                    .all(|&v| (0..*side as i64).contains(&v))
                    .then(|| ((x[2] as usize * side + x[1] as usize) * side) + x[0] as usize)
            }
            Layout::Bricks(bricks) => {
                let q = g.map(|v| v as f64 * self.step);
                bricks.brick_of(q).and_then(|brick| bricks.local(brick, g))
            }
        }
    }

    pub(crate) fn stencil(&self, q: [f64; 3]) -> Stencil {
        let p = q.map(|q| q / self.step + self.half as f64);
        let fraction_of = |base: [usize; 3]| -> [f32; 3] {
            std::array::from_fn(|a| (p[a] - base[a] as f64) as f32)
        };
        let weight = |offset: [usize; 3], fraction: [f32; 3]| -> f32 {
            (0..3)
                .map(|a| {
                    if offset[a] == 0 {
                        1. - fraction[a]
                    } else {
                        fraction[a]
                    }
                })
                .product()
        };
        match &self.layout {
            Layout::Dense { side } => {
                let side = *side;
                if p.iter().any(|&x| x < 0. || x > (side - 1) as f64) {
                    return [(0, 0.); 8];
                }
                let base = p.map(|x| (x.floor() as usize).min(side - 2));
                let fraction = fraction_of(base);
                std::array::from_fn(|corner| {
                    let offset = std::array::from_fn::<_, 3, _>(|a| (corner >> a) & 1);
                    let index = ((base[2] + offset[2]) * side + base[1] + offset[1]) * side
                        + base[0]
                        + offset[0];
                    let w = weight(offset, fraction);
                    (index, if self.mask[index] { w } else { 0. })
                })
            }
            Layout::Bricks(bricks) => {
                let Some(brick) = bricks.brick_of(q) else {
                    return [(0, 0.); 8];
                };
                if p.iter().any(|&x| x < 0.) {
                    return [(0, 0.); 8];
                }
                let base = p.map(|x| x.floor() as usize);
                let fraction = fraction_of(base);
                std::array::from_fn(|corner| {
                    let offset = std::array::from_fn::<_, 3, _>(|a| (corner >> a) & 1);
                    let g =
                        std::array::from_fn(|a| (base[a] + offset[a]) as i64 - self.half as i64);
                    match bricks.local(brick, g) {
                        Some(index) => {
                            let w = weight(offset, fraction);
                            (index, if self.mask[index] { w } else { 0. })
                        }
                        None => (0, 0.),
                    }
                })
            }
        }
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

/// Every hkl ≠ 0 within 1/d_min + radius(|q|) of the origin.
fn lattice_points(b: &M3, inverse: &M3, d_min: f64, radius: Radius) -> Vec<([i32; 3], [f64; 3])> {
    // |q| ≤ 1/d_min + base + growth·|q|.
    let reach = (1.0 / d_min + radius.base) / (1.0 - radius.growth);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quaternion::IDENTITY;

    fn build(storage: Storage, growth: f64) -> Model {
        let mut rng = Rng::new(11);
        // P222's rotations, so symmetrisation reads across bricks.
        let group = [
            IDENTITY,
            [0., 1., 0., 0.],
            [0., 0., 1., 0.],
            [0., 0., 0., 1.],
        ];
        Model::gaussian_with(
            [21., 23., 26., 90., 90., 90.],
            3.,
            Radius {
                base: 0.006,
                growth,
            },
            0.003,
            0.003,
            storage,
            &group,
            |_| (0.1 + rng.uniform()) as f32,
        )
        .unwrap()
    }

    #[test]
    fn patch_storage_samples_as_dense() {
        for growth in [0., 0.01] {
            samples_as_dense(growth);
        }
    }

    #[test]
    fn radius_grows_with_q() {
        let (fixed, grown) = (build(Storage::Patches, 0.), build(Storage::Patches, 0.01));
        assert!(grown.values.len() > fixed.values.len());
        for model in [&fixed, &grown] {
            // Every free voxel lies within its own lattice point's radius.
            for (i, _) in model.mask.iter().enumerate().filter(|&(_, &m)| m) {
                let q = model.coordinate(i);
                let distance = model
                    .lattice_points()
                    .into_iter()
                    .map(|c| (norm(std::array::from_fn(|a| q[a] - c[a])), norm(c)))
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .unwrap();
                assert!(distance.0 <= model.radius_at(distance.1) + 1e-12);
            }
        }
        let count = |m: &Model| m.mask.iter().filter(|&&m| m).count();
        assert!(
            count(&grown) > count(&fixed) * 3 / 2,
            "{} vs {}",
            count(&grown),
            count(&fixed)
        );
    }

    fn samples_as_dense(growth: f64) {
        let (dense, patches) = (
            build(Storage::Dense, growth),
            build(Storage::Patches, growth),
        );
        assert!(patches.values.len() * 4 < dense.values.len());
        // Every stored voxel holds the dense value of the same global voxel. The dense
        // cube clips patches beyond the resolution limit, which bricks keep whole.
        let mut shared = 0;
        for i in 0..patches.values.len() {
            let Some(j) = dense.voxel(patches.global(i)) else {
                continue;
            };
            shared += usize::from(patches.mask[i]);
            assert_eq!(patches.mask[i], dense.mask[j]);
            if patches.mask[i] {
                assert_eq!(patches.values[i], dense.values[j], "voxel {i}");
            }
        }
        assert_eq!(shared, dense.mask.iter().filter(|&&m| m).count());
        // Samples inside the resolution sphere, many of them on peaks.
        let points = patches.lattice_points();
        let mut rng = Rng::new(4);
        let limit = 1. / 3. - 2. * patches.step;
        let mut nonzero = 0;
        for n in 0..20_000 {
            let q: [f64; 3] = if n % 2 == 0 {
                let c = points[(rng.uniform() * points.len() as f64) as usize];
                c.map(|x| x + (rng.uniform() - 0.5) * 0.02)
            } else {
                std::array::from_fn(|_| (rng.uniform() - 0.5) * 2. * limit)
            };
            if norm(q) > limit {
                continue;
            }
            let (a, b) = (dense.sample(q), patches.sample(q));
            assert_eq!(a, b, "sample at {q:?}");
            let weights = |m: &Model| m.stencil(q).map(|(_, w)| w);
            assert_eq!(weights(&dense), weights(&patches));
            nonzero += usize::from(a > 0.);
        }
        assert!(nonzero > 1000, "{nonzero}");
    }

    #[test]
    fn patch_storage_needs_separated_patches() {
        let mut rng = Rng::new(1);
        let built = Model::gaussian_with(
            [21., 23., 26., 90., 90., 90.],
            3.,
            0.015,
            0.007,
            0.003,
            Storage::Patches,
            &[IDENTITY],
            |_| (0.1 + rng.uniform()) as f32,
        );
        assert!(built.is_err());
    }
}
