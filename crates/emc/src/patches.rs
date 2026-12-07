//! The detector pixels inside the model's lattice patches for one orientation
//! (docs/quicken-emc-plan.md, packet 12), and the sums of the background-free score,
//! S_j and the denominator over those pixels only.
//!
//! A model voxel is free when it lies within the patch radius of a lattice point
//! ([`Model::lattice_points`]). A pixel's trilinear stencil holds its eight surrounding
//! voxels, each within √3 voxels of the rotated q, so a pixel can see a free voxel only
//! when R·q lies within radius + √3·step of a lattice point. [`PatchIndex::pixels`]
//! returns every table entry that close to a reflection, a superset of the pixels with
//! W ≠ 0. Every other pixel adds exactly zero to the score, to S_j and to the
//! denominator, so the patch sums equal the full ones.

use crate::detector::DetectorTable;
use crate::model::{Model, norm, splat};
use crate::quaternion::{M3, mat_vec, transpose};

/// A uniform grid over the table's q, for finding the entries near a point.
#[derive(Debug)]
pub struct PatchIndex {
    centers: Vec<[f64; 3]>,
    reach: f64,
    cell: f64,
    s0: [f64; 3],
    keys: Vec<u64>,
    entries: Vec<u32>,
}

const BIAS: i64 = 1 << 20;

fn key(cell: [i64; 3]) -> Option<u64> {
    cell.iter().all(|&c| (-BIAS..BIAS).contains(&c)).then(|| {
        cell.iter()
            .fold(0u64, |k, &c| (k << 21) | (c + BIAS) as u64)
    })
}

impl PatchIndex {
    /// An index of the first `pixels` table entries for `model`'s patches.
    pub fn new(model: &Model, table: &DetectorTable, pixels: usize) -> Result<Self, String> {
        let reach = model.radius() + 3f64.sqrt() * model.step();
        // A ball of radius `reach` spans at most three cells per axis.
        let cell = reach;
        let q_max = table.q_len[..pixels].last().copied().unwrap_or(0.);
        let mut keyed: Vec<(u64, u32)> = Vec::with_capacity(pixels);
        for (i, q) in table.q[..pixels].iter().enumerate() {
            let k = key(q.map(|x| (x / cell).floor() as i64))
                .ok_or("detector table q too large for the patch index")?;
            keyed.push((k, i as u32));
        }
        keyed.sort_unstable();
        let centers = model
            .lattice_points()
            .into_iter()
            .filter(|c| norm(*c) <= q_max + reach)
            .collect();
        Ok(Self {
            centers,
            reach,
            cell,
            s0: table.s0,
            keys: keyed.iter().map(|k| k.0).collect(),
            entries: keyed.iter().map(|k| k.1).collect(),
        })
    }

    /// The radius around each lattice point within which a pixel is in a patch.
    pub fn reach(&self) -> f64 {
        self.reach
    }

    /// The table entries in orientation `rotation`'s patches (the model samples
    /// `rotation · q`), ascending and without repeats.
    pub fn pixels(&self, table: &DetectorTable, rotation: &M3, out: &mut Vec<u32>) {
        out.clear();
        let to_lab = transpose(rotation);
        let ewald = norm(self.s0);
        for &center in &self.centers {
            let c = mat_vec(&to_lab, center);
            // Table q lie on the Ewald sphere, |q + s0| = 1/λ.
            let s1 = std::array::from_fn(|a| c[a] + self.s0[a]);
            if (norm(s1) - ewald).abs() > self.reach {
                continue;
            }
            let low = c.map(|x| ((x - self.reach) / self.cell).floor() as i64);
            let high = c.map(|x| ((x + self.reach) / self.cell).floor() as i64);
            for z in low[2]..=high[2] {
                for y in low[1]..=high[1] {
                    for x in low[0]..=high[0] {
                        let Some(k) = key([x, y, z]) else { continue };
                        let start = self.keys.partition_point(|&v| v < k);
                        let end = start + self.keys[start..].partition_point(|&v| v == k);
                        for &i in &self.entries[start..end] {
                            let q = table.q[i as usize];
                            let d = norm(std::array::from_fn(|a| q[a] - c[a]));
                            if d <= self.reach {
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
    fn model(storage: crate::model::Storage) -> Model {
        let mut rng = Rng::new(5);
        Model::gaussian_with(
            [21., 23., 26., 90., 90., 90.],
            2.2,
            0.006,
            0.003,
            0.004,
            storage,
            &[IDENTITY],
            |_| (0.1 + rng.uniform()) as f32,
        )
        .unwrap()
    }

    const STORAGES: [crate::model::Storage; 2] =
        [crate::model::Storage::Dense, crate::model::Storage::Patches];

    #[test]
    fn patches_hold_every_pixel_that_sees_a_free_voxel() {
        for storage in STORAGES {
            hold_every_pixel(storage);
        }
    }

    fn hold_every_pixel(storage: crate::model::Storage) {
        let (model, table) = (model(storage), table());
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
        for storage in STORAGES {
            sums_equal(storage);
        }
    }

    fn sums_equal(storage: crate::model::Storage) {
        let (model, table) = (model(storage), table());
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
