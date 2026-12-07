//! The detector pixels inside the model's lattice patches for one orientation
//! (docs/quicken-emc-plan.md, packet 12), and the sums of the background-free score,
//! S_j and the denominator over those pixels only.
//!
//! A model voxel is free when it lies within the patch radius of a lattice point
//! ([`Model::lattice_points`]). A pixel's trilinear stencil holds its eight surrounding
//! voxels, each within √3 voxels of the rotated q, so a pixel can see a free voxel only
//! when R·q lies within radius(|h|) + √3·step of lattice point h. [`PatchIndex::pixels`]
//! returns every table entry that close to a reflection, a superset of the pixels with
//! W ≠ 0. Every other pixel adds exactly zero to the score, to S_j and to the
//! denominator, so the patch sums equal the full ones.

use crate::detector::DetectorTable;
use crate::model::{Model, norm, splat};
use crate::quaternion::{M3, mat_vec, transpose};

/// A uniform grid of cells over the bounding box of the table's q, each listing its
/// entries (CSR): the lookup the GPU patch kernels use too. Table q lie on a thin cap
/// of the Ewald sphere, so the box is flat and the table small.
#[derive(Debug)]
pub struct PatchIndex {
    pub(crate) centers: Vec<[f64; 3]>,
    /// Each center's reach, its patch radius + √3·step.
    pub(crate) reaches: Vec<f64>,
    /// The widest reach, and the cell edge.
    pub(crate) reach: f64,
    pub(crate) cell: f64,
    pub(crate) s0: [f64; 3],
    /// The box's lowest corner and its cells along each axis.
    pub(crate) low: [f64; 3],
    pub(crate) dims: [usize; 3],
    /// Entries of cell c are `entries[starts[c]..starts[c + 1]]`, ascending.
    pub(crate) starts: Vec<u32>,
    pub(crate) entries: Vec<u32>,
}

impl PatchIndex {
    /// An index of the first `pixels` table entries for `model`'s patches.
    pub fn new(model: &Model, table: &DetectorTable, pixels: usize) -> Result<Self, String> {
        let margin = 3f64.sqrt() * model.step();
        let q_max = table.q_len[..pixels].last().copied().unwrap_or(0.);
        let (centers, reaches): (Vec<_>, Vec<_>) = model
            .lattice_points()
            .into_iter()
            .map(|c| (c, model.radius_at(norm(c)) + margin))
            .filter(|&(c, reach)| norm(c) <= q_max + reach)
            .unzip();
        let reach = reaches
            .iter()
            .copied()
            .fold(model.radius() + margin, f64::max);
        // A ball no wider than `reach` spans at most three cells per axis.
        let cell = reach;
        let q = &table.q[..pixels];
        let mut low = [f64::INFINITY; 3];
        let mut high = [f64::NEG_INFINITY; 3];
        for v in q {
            for a in 0..3 {
                low[a] = low[a].min(v[a]);
                high[a] = high[a].max(v[a]);
            }
        }
        if pixels == 0 {
            (low, high) = ([0.; 3], [0.; 3]);
        }
        let dims: [usize; 3] = std::array::from_fn(|a| ((high[a] - low[a]) / cell) as usize + 1);
        let cells = dims
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .filter(|&n| n < u32::MAX as usize)
            .ok_or("patch index has too many cells")?;
        let cell_of = |v: &[f64; 3]| -> usize {
            let c: [usize; 3] =
                std::array::from_fn(|a| (((v[a] - low[a]) / cell) as usize).min(dims[a] - 1));
            (c[2] * dims[1] + c[1]) * dims[0] + c[0]
        };
        let mut starts = vec![0u32; cells + 1];
        for v in q {
            starts[cell_of(v) + 1] += 1;
        }
        for c in 0..cells {
            starts[c + 1] += starts[c];
        }
        let mut fill = starts.clone();
        let mut entries = vec![0u32; pixels];
        for (i, v) in q.iter().enumerate() {
            let c = cell_of(v);
            entries[fill[c] as usize] = i as u32;
            fill[c] += 1;
        }
        Ok(Self {
            centers,
            reaches,
            reach,
            cell,
            s0: table.s0,
            low,
            dims,
            starts,
            entries,
        })
    }

    /// The widest radius around a lattice point within which a pixel is in a patch.
    pub fn reach(&self) -> f64 {
        self.reach
    }

    /// The table entries in orientation `rotation`'s patches (the model samples
    /// `rotation · q`), ascending and without repeats.
    pub fn pixels(&self, table: &DetectorTable, rotation: &M3, out: &mut Vec<u32>) {
        out.clear();
        let to_lab = transpose(rotation);
        let ewald = norm(self.s0);
        for (&center, &reach) in self.centers.iter().zip(&self.reaches) {
            let c = mat_vec(&to_lab, center);
            // Table q lie on the Ewald sphere, |q + s0| = 1/λ.
            let s1 = std::array::from_fn(|a| c[a] + self.s0[a]);
            if (norm(s1) - ewald).abs() > reach {
                continue;
            }
            // Cells overlapping the ball, clipped to the box.
            let range = |a: usize| {
                let lo = ((c[a] - reach - self.low[a]) / self.cell).floor();
                let hi = ((c[a] + reach - self.low[a]) / self.cell).floor();
                let top = self.dims[a] as f64 - 1.;
                (lo.max(0.) as usize, hi.min(top))
            };
            let ((x0, x1), (y0, y1), (z0, z1)) = (range(0), range(1), range(2));
            if x1 < 0. || y1 < 0. || z1 < 0. {
                continue;
            }
            for z in z0..=z1 as usize {
                for y in y0..=y1 as usize {
                    for x in x0..=x1 as usize {
                        let cell = (z * self.dims[1] + y) * self.dims[0] + x;
                        let span = self.starts[cell] as usize..self.starts[cell + 1] as usize;
                        for &i in &self.entries[span] {
                            let q = table.q[i as usize];
                            let d = norm(std::array::from_fn(|a| q[a] - c[a]));
                            if d <= reach {
                                out.push(i);
                            }
                        }
                    }
                }
            }
        }
        out.sort_unstable();
        out.dedup();
    }
}

/// The background-free log-likelihood of one frame at one orientation, without the
/// prior: Σ K·log(1 + φW/b) over the photons in `patch`, minus φ·S over its unmasked
/// pixels. `photons` holds (entry, count, background) and, like `patch` and `masked`,
/// is ascending in the entry.
pub fn patch_log_likelihood(
    model: &Model,
    table: &DetectorTable,
    rotation: &M3,
    patch: &[u32],
    photons: &[(u32, f32, f32)],
    masked: &[u32],
    scale: f32,
) -> f64 {
    let mut counted = 0.;
    let mut photon = 0;
    let mut mask = 0;
    let mut integral = 0.;
    for &i in patch {
        let w = model.sample(mat_vec(rotation, table.q[i as usize]));
        mask += masked[mask..].partition_point(|&m| m < i);
        if masked.get(mask) == Some(&i) {
            continue;
        }
        integral += f64::from(table.correction[i as usize] as f32 * w);
        photon += photons[photon..].partition_point(|p| p.0 < i);
        if let Some(&(p, count, bg)) = photons.get(photon)
            && p == i
        {
            counted += f64::from(count * libm::log1pf(scale * w / bg));
        }
    }
    counted - f64::from(scale) * integral
}

/// The exposure splat of the denominator, c_i spread over each patch pixel's stencil
/// at `rotation`, scaled by `weight`.
pub fn patch_exposure(
    model: &Model,
    table: &DetectorTable,
    rotation: &M3,
    patch: &[u32],
    weight: f32,
    out: &mut [f32],
) {
    for &i in patch {
        let stencil = model.stencil(mat_vec(rotation, table.q[i as usize]));
        splat(out, &stencil, weight * table.correction[i as usize] as f32);
    }
}

/// Whether table entry `i` sees any free voxel at `rotation`.
pub fn touches_patch(model: &Model, table: &DetectorTable, rotation: &M3, i: usize) -> bool {
    let stencil = model.stencil(mat_vec(rotation, table.q[i]));
    stencil.iter().any(|&(_, w)| w > 0.)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quaternion::{IDENTITY, matrix};
    use crate::rng::Rng;

    /// A flat 120 × 100 detector 60 mm from the sample, 0.3 mm pixels, λ = 1 Å,
    /// entries in ascending |q|.
    fn table() -> DetectorTable {
        let s0 = [0., 0., 1.];
        let mut entries: Vec<([f64; 3], f64, u32)> = Vec::new();
        for y in 0..100 {
            for x in 0..120 {
                let lab = [(x as f64 - 40.) * 0.3, (y as f64 - 50.) * 0.3, 60.];
                let length = norm(lab);
                let s1 = lab.map(|v| v / length);
                let q = std::array::from_fn(|a| s1[a] - s0[a]);
                entries.push((q, 0.5 + (x as f64) / 240., (y * 120 + x) as u32));
            }
        }
        entries.sort_by(|a, b| norm(a.0).total_cmp(&norm(b.0)));
        DetectorTable::from_parts(
            s0,
            [120, 100],
            entries.iter().map(|e| e.2).collect(),
            entries.iter().map(|e| e.0).collect(),
            entries.iter().map(|e| e.1).collect(),
        )
        .unwrap()
    }

    /// Patches of radius 0.006 Å⁻¹ on a 0.004 Å⁻¹ voxel, finer than the default
    /// quarter-spacing one, as packet 12 uses.
    fn model(storage: crate::model::Storage, growth: f64) -> Model {
        let mut rng = Rng::new(5);
        Model::gaussian_with(
            [21., 23., 26., 90., 90., 90.],
            2.2,
            crate::model::Radius {
                base: 0.006,
                growth,
            },
            0.003,
            0.004,
            storage,
            &[IDENTITY],
            |_| (0.1 + rng.uniform()) as f32,
        )
        .unwrap()
    }

    /// Both storages, with a fixed radius and one growing with |q|.
    const SHAPES: [(crate::model::Storage, f64); 4] = [
        (crate::model::Storage::Dense, 0.),
        (crate::model::Storage::Patches, 0.),
        (crate::model::Storage::Dense, 0.01),
        (crate::model::Storage::Patches, 0.01),
    ];

    #[test]
    fn patches_hold_every_pixel_that_sees_a_free_voxel() {
        for (storage, growth) in SHAPES {
            hold_every_pixel(storage, growth);
        }
    }

    fn hold_every_pixel(storage: crate::model::Storage, growth: f64) {
        let (model, table) = (model(storage, growth), table());
        let pixels = table.prefix_for(2.2);
        let index = PatchIndex::new(&model, &table, pixels).unwrap();
        let mut rng = Rng::new(3);
        let mut patch = Vec::new();
        let mut inside = 0;
        for _ in 0..20 {
            let rotation = matrix(rng.quaternion());
            index.pixels(&table, &rotation, &mut patch);
            assert!(patch.windows(2).all(|w| w[0] < w[1]));
            assert!(patch.iter().all(|&i| (i as usize) < pixels));
            for i in 0..pixels {
                if touches_patch(&model, &table, &rotation, i) {
                    assert!(patch.binary_search(&(i as u32)).is_ok(), "pixel {i} missed");
                }
            }
            inside += patch.len();
        }
        // The patches are a small part of the detector.
        assert!(
            inside > 0 && inside < 20 * pixels / 4,
            "{inside} of {}",
            20 * pixels
        );
    }

    #[test]
    fn patch_sums_equal_full_sums() {
        for (storage, growth) in SHAPES {
            sums_equal(storage, growth);
        }
    }

    fn sums_equal(storage: crate::model::Storage, growth: f64) {
        let (model, table) = (model(storage, growth), table());
        let pixels = table.prefix_for(2.2);
        let index = PatchIndex::new(&model, &table, pixels).unwrap();
        let mut rng = Rng::new(9);
        let all: Vec<u32> = (0..pixels as u32).collect();
        let mut patch = Vec::new();
        for _ in 0..10 {
            let rotation = matrix(rng.quaternion());
            index.pixels(&table, &rotation, &mut patch);
            let mut photons: Vec<(u32, f32, f32)> = Vec::new();
            for i in 0..pixels as u32 {
                if rng.uniform() < 0.6 {
                    let count = 1. + (rng.uniform() * 3.).floor() as f32;
                    photons.push((i, count, 0.5 + rng.uniform() as f32));
                }
            }
            let masked: Vec<u32> = (0..pixels as u32).filter(|_| rng.uniform() < 0.1).collect();
            let full = patch_log_likelihood(&model, &table, &rotation, &all, &photons, &masked, 7.);
            let part =
                patch_log_likelihood(&model, &table, &rotation, &patch, &photons, &masked, 7.);
            assert!(
                (full - part).abs() <= 1e-9 * full.abs().max(1.),
                "{full} vs {part}"
            );
            let mut full = vec![0.; model.values().len()];
            let mut part = full.clone();
            patch_exposure(&model, &table, &rotation, &all, 0.7, &mut full);
            patch_exposure(&model, &table, &rotation, &patch, 0.7, &mut part);
            assert_eq!(full, part);
        }
    }
}
