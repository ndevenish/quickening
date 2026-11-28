//! `screen index.sample=N`: suggest a unit cell by indexing the strongest hits as
//! `quicken index` does without a cell, clustering the cells, and taking the largest
//! cluster's highest lattice symmetry (docs/indexing.md §4.3).
//!
//! `screen`'s centroids are not background-subtracted and have no variance; every
//! spot gets 0.25 px² (refinement weights only). Spots are on the first panel.

use dx2rs::Detector;
use quicken_index::crystal::Crystal;
use quicken_index::detector::{Geometry, Observation};
use quicken_index::known::highest_lattice_symmetry;
use quicken_index::linalg::V3;
use quicken_index::max_cell;
use quicken_index::stills::{self, index_still};
use rayon::prelude::*;
use tracing::info;

use crate::params::screen::Index;

/// Centroid variance given to every spot (px²).
const SPOT_VARIANCE: f64 = 0.25;

/// Spots closer than this (px) are merged: `screen`'s labelling splits spots far more
/// often than DIALS' (albion's 200 strongest frames: 31% of spots within 6 px of
/// another, against 5% for `dials.find_spots`), and split spots spoil the max cell.
const MERGE_PX: f64 = 5.0;

/// Cells within this relative length and angle (degrees) of a cluster's first cell
/// join it.
const CLUSTER_LENGTH: f64 = 0.05;
const CLUSTER_ANGLE: f64 = 5.0;

struct Entry {
    file: usize,
    image: u32,
    px: Vec<[f64; 2]>,
}

/// The strongest frames seen while screening.
pub struct Sampler {
    params: Index,
    sample: usize,
    /// Per file: its geometry, if it can be used.
    geometries: Vec<Option<Geometry>>,
    kept: Vec<Entry>,
}

impl Sampler {
    /// `None` unless `index.sample` is set.
    pub fn new(params: &Index) -> Option<Sampler> {
        Some(Sampler {
            params: params.clone(),
            sample: params.sample?,
            geometries: Vec::new(),
            kept: Vec::new(),
        })
    }

    pub fn start_file(&mut self, geometry: Option<&(Detector, [f64; 3])>, rotation: bool) {
        let g = match geometry {
            _ if rotation => {
                info!("Index sample: rotation data is not used");
                None
            }
            None => {
                info!("Index sample: no geometry, this file is not used");
                None
            }
            Some((det, s0)) => match super::index::detector_geometry(det, *s0) {
                Ok(g) => Some(g),
                Err(e) => {
                    info!("Index sample: this file is not used ({e})");
                    None
                }
            },
        };
        self.geometries.push(g);
    }

    /// One screened frame's spot centroids (px).
    pub fn add(&mut self, image: u32, spots: &[(f32, f32)]) {
        if spots.len() < self.params.min_spots || self.geometries.last().is_none_or(Option::is_none)
        {
            return;
        }
        self.kept.push(Entry {
            file: self.geometries.len() - 1,
            image,
            px: merge_close(
                &spots
                    .iter()
                    .map(|&(x, y)| [f64::from(x), f64::from(y)])
                    .collect::<Vec<_>>(),
                MERGE_PX,
            ),
        });
        if self.kept.len() >= 2 * self.sample.max(64) {
            self.truncate();
        }
    }

    /// Keep the `sample` frames with the most spots (earlier frames first on ties).
    fn truncate(&mut self) {
        self.kept
            .sort_by_key(|e| (std::cmp::Reverse(e.px.len()), e.file, e.image));
        self.kept.truncate(self.sample);
    }

    pub fn report(mut self) {
        self.truncate();
        if self.kept.is_empty() {
            info!(
                "Index sample: no frames with ≥ {} spots",
                self.params.min_spots
            );
            return;
        }
        let t0 = std::time::Instant::now();
        let frames: Vec<(&Geometry, Vec<Observation>)> = self
            .kept
            .iter()
            .filter_map(|e| {
                let g = self.geometries[e.file].as_ref()?;
                let obs =
                    e.px.iter()
                        .map(|p| g.observe(0, *p, [SPOT_VARIANCE; 2]))
                        .collect();
                Some((g, obs))
            })
            .collect();
        let per_frame: Vec<f64> = frames
            .par_iter()
            .filter_map(|(_, obs)| {
                let rlps: Vec<V3> = obs.iter().map(|o| o.rlp).collect();
                let ice = max_cell::ice_ring_flags(&rlps);
                let kept: Vec<V3> = rlps
                    .into_iter()
                    .zip(ice)
                    .filter(|(_, i)| !i)
                    .map(|(r, _)| r)
                    .collect();
                max_cell::max_cell_from_rlps(&kept)
            })
            .collect();
        let Some(max_cell) = max_cell::dataset_max_cell(&per_frame) else {
            info!("Index sample: no max cell from {} frames", frames.len());
            return;
        };
        let params = stills::Params::new(max_cell);
        let crystals: Vec<Crystal> = frames
            .par_iter()
            .filter_map(|(g, obs)| index_still(g, obs, &params).ok())
            .filter_map(|r| r.lattices.first().copied())
            .collect();
        info!(
            "Index sample: {} of the {} strongest frames indexed (max cell {max_cell:.1} Å, {:.1} s)",
            crystals.len(),
            frames.len(),
            t0.elapsed().as_secs_f64()
        );
        let Some((n, median)) = largest_cluster(&crystals) else {
            return;
        };
        let fmt = |c: &[f64; 6]| {
            format!(
                "{:.2} {:.2} {:.2} {:.2} {:.2} {:.2}",
                c[0], c[1], c[2], c[3], c[4], c[5]
            )
        };
        info!(
            "Index sample: largest cluster {n} of {} crystals, median P1 Niggli cell {}",
            crystals.len(),
            fmt(&median)
        );
        let suggestion = crystal_from_cell(&median)
            .and_then(|c| c.niggli_reduced())
            .and_then(|c| highest_lattice_symmetry(&c, self.params.max_delta));
        match suggestion {
            Some((lattice, c, delta)) => info!(
                "Cell: suggested {lattice} {} (Le Page δ {delta:.2}°, from {n} crystals)",
                fmt(&c.unit_cell())
            ),
            None => info!("Cell: no lattice symmetry found for the cluster"),
        }
    }
}

/// Groups of spots linked by distances below `r` (px), each replaced by its mean.
fn merge_close(px: &[[f64; 2]], r: f64) -> Vec<[f64; 2]> {
    let n = px.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn root(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| px[a][0].total_cmp(&px[b][0]));
    for (k, &i) in order.iter().enumerate() {
        for &j in &order[k + 1..] {
            if px[j][0] - px[i][0] >= r {
                break;
            }
            if (px[i][0] - px[j][0]).hypot(px[i][1] - px[j][1]) < r {
                let (a, b) = (root(&mut parent, i), root(&mut parent, j));
                parent[a.max(b)] = a.min(b);
            }
        }
    }
    let mut sums: std::collections::BTreeMap<usize, ([f64; 2], f64)> = Default::default();
    for (i, p) in px.iter().enumerate() {
        let e = sums.entry(root(&mut parent, i)).or_insert(([0.0; 2], 0.0));
        e.0[0] += p[0];
        e.0[1] += p[1];
        e.1 += 1.0;
    }
    sums.into_values()
        .map(|(s, k)| [s[0] / k, s[1] / k])
        .collect()
}

/// The largest cluster of the crystals' (Niggli) cells, and its median cell.
fn largest_cluster(crystals: &[Crystal]) -> Option<(usize, [f64; 6])> {
    let cells: Vec<[f64; 6]> = crystals
        .iter()
        .filter_map(|c| c.niggli_reduced())
        .map(|c| c.unit_cell())
        .collect();
    let mut clusters: Vec<Vec<usize>> = Vec::new();
    for (i, c) in cells.iter().enumerate() {
        let near = |s: &[f64; 6]| {
            (0..3).all(|k| (c[k] / s[k] - 1.0).abs() <= CLUSTER_LENGTH)
                && (3..6).all(|k| (c[k] - s[k]).abs() <= CLUSTER_ANGLE)
        };
        match clusters.iter_mut().find(|g| near(&cells[g[0]])) {
            Some(g) => g.push(i),
            None => clusters.push(vec![i]),
        }
    }
    let best = clusters.into_iter().max_by_key(Vec::len)?;
    let median = std::array::from_fn(|k| {
        let mut v: Vec<f64> = best.iter().map(|&i| cells[i][k]).collect();
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    });
    Some((best.len(), median))
}

/// A crystal with cell `p` (a along x, b in the xy plane).
fn crystal_from_cell(p: &[f64; 6]) -> Option<Crystal> {
    let [a, b, c, al, be, ga] = *p;
    let (ca, cb, cg) = (
        al.to_radians().cos(),
        be.to_radians().cos(),
        ga.to_radians().cos(),
    );
    let sg = ga.to_radians().sin();
    let cx = c * cb;
    let cy = c * (ca - cb * cg) / sg;
    let cz2 = c * c - cx * cx - cy * cy;
    (cz2 > 0.0).then(|| Crystal::new([a, 0.0, 0.0], [b * cg, b * sg, 0.0], [cx, cy, cz2.sqrt()]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cluster_and_cell() {
        let c = crystal_from_cell(&[44.2, 44.2, 44.2, 109.47, 109.47, 109.47]).unwrap();
        let p = c.unit_cell();
        assert!(
            (p[3] - 109.47).abs() < 1e-9 && (p[0] - 44.2).abs() < 1e-9,
            "{p:?}"
        );
        let other = crystal_from_cell(&[60.0, 70.0, 80.0, 90.0, 90.0, 90.0]).unwrap();
        let (n, m) = largest_cluster(&[c, other, c]).unwrap();
        assert_eq!(n, 2);
        assert!((m[0] - 44.2).abs() < 1e-9);
        let merged = merge_close(&[[0.0, 0.0], [3.0, 0.0], [6.0, 0.0], [20.0, 0.0]], 5.0);
        assert_eq!(merged, [[3.0, 0.0], [20.0, 0.0]]);
    }
}
