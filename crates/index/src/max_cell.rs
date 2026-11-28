//! `max_cell` estimation from nearest-neighbour rlp distances (DIALS `find_max_cell`
//! with its defaults; docs/dials-indexing.md §2).

use crate::cell::{Lines, UnitCell};
use crate::linalg::{V3, norm, norm_sq, sub};
use crate::symmetry::SpaceGroup;

/// One spot for the analysis: its rlp, panel and bounding box
/// `[x0, x1, y0, y1, z0, z1]` (DIALS `bbox`, half-open).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spot {
    pub rlp: V3,
    pub panel: usize,
    pub bbox: [i32; 6],
}

/// `ice_rings_selection(width = 0.004)`: spots within ±0.002 Å⁻² in d*² of a
/// hexagonal-ice line.
pub fn ice_ring_flags(rlps: &[V3]) -> Vec<bool> {
    let d_star_sq: Vec<f64> = rlps.iter().map(|r| norm_sq(*r)).collect();
    let Some(max) = d_star_sq.iter().copied().reduce(f64::max) else {
        return Vec::new();
    };
    let half_width = 0.002;
    let ice = UnitCell::new([4.498, 4.498, 7.338, 90.0, 90.0, 120.0]).expect("ice cell");
    let group = SpaceGroup::from_name("P 63/m m c").expect("P 63/m m c");
    let lines = Lines::new(&ice, &group, (max + half_width).sqrt());
    d_star_sq
        .iter()
        .map(|&v| lines.q.iter().any(|q| (v - q * q).abs() < half_width))
        .collect()
}

/// Spots whose bounding boxes overlap another's (on the same panel).
pub fn overlap_flags(spots: &[Spot]) -> Vec<bool> {
    let mut flags = vec![false; spots.len()];
    for i in 0..spots.len() {
        for j in i + 1..spots.len() {
            let (a, b) = (&spots[i], &spots[j]);
            if a.panel == b.panel
                && (0..3)
                    .all(|k| a.bbox[2 * k] < b.bbox[2 * k + 1] && b.bbox[2 * k] < a.bbox[2 * k + 1])
            {
                flags[i] = true;
                flags[j] = true;
            }
        }
    }
    flags
}

/// The max cell (Å) of one still's spots, or `None` where DIALS' analysis fails (too
/// few spots or distances).
///
/// Ice-ring and overlapping spots are dropped; each remaining rlp's nearest-neighbour
/// distance gives `1/|Δrlp|`; distances ≤ 1 Å and the longest 1% are dropped; a linear
/// histogram with about 5 distances per bin is taken, and the result is 1.3 × the end
/// of the last bin higher than 25% of the highest.
pub fn max_cell(spots: &[Spot]) -> Option<f64> {
    let rlps: Vec<V3> = spots.iter().map(|s| s.rlp).collect();
    let ice = ice_ring_flags(&rlps);
    let kept: Vec<Spot> = spots
        .iter()
        .zip(&ice)
        .filter(|(_, ice)| !**ice)
        .map(|(s, _)| *s)
        .collect();
    let overlap = overlap_flags(&kept);
    let rlps: Vec<V3> = kept
        .iter()
        .zip(&overlap)
        .filter(|(_, o)| !**o)
        .map(|(s, _)| s.rlp)
        .collect();
    max_cell_from_rlps(&rlps)
}

/// [`max_cell`] without the ice and overlap filters.
pub fn max_cell_from_rlps(rlps: &[V3]) -> Option<f64> {
    const NEAR: usize = 10;
    const NN_PER_BIN: usize = 5;
    let mut direct: Vec<f64> = Vec::with_capacity(rlps.len());
    for (i, a) in rlps.iter().enumerate() {
        let nearest = rlps
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, b)| norm(sub(*a, *b)))
            .filter(|d| *d > 0.0)
            .reduce(f64::min);
        if let Some(d) = nearest {
            direct.push(1.0 / d);
        }
    }
    if direct.len() <= NEAR {
        return None;
    }
    direct.sort_by(f64::total_cmp);
    direct.retain(|d| *d > 1.0);
    let n = (0.99 * direct.len() as f64).floor() as usize;
    direct.truncate(n);
    let n_slots = direct.len() / NN_PER_BIN;
    if n_slots == 0 {
        return None;
    }
    let (lo, hi) = (direct[0], direct[direct.len() - 1]);
    let width = (hi - lo) / n_slots as f64;
    let mut counts = vec![0usize; n_slots];
    for d in &direct {
        let i = if width > 0.0 {
            (((d - lo) / width) as usize).min(n_slots - 1)
        } else {
            0
        };
        counts[i] += 1;
    }
    let highest = *counts.iter().max()?;
    let last = counts
        .iter()
        .rposition(|&c| c as f64 > 0.25 * highest as f64)?;
    Some(1.3 * (lo + (last + 1) as f64 * width))
}

/// The dataset max cell from per-frame values: the 95th percentile with more than 20
/// frames, otherwise the largest (`dials.ssx_index`).
pub fn dataset_max_cell(per_frame: &[f64]) -> Option<f64> {
    let mut v: Vec<f64> = per_frame
        .iter()
        .copied()
        .filter(|x| x.is_finite())
        .collect();
    v.sort_by(f64::total_cmp);
    match v.len() {
        0 => None,
        n if n > 20 => Some(v[(0.95 * n as f64).floor() as usize]),
        n => Some(v[n - 1]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cubic_lattice_nn() {
        // A 2D slab of a 50 Å cubic lattice: nearest neighbours 1/50 Å⁻¹ apart.
        let mut rlps = Vec::new();
        for h in -6..=6 {
            for k in -6..=6 {
                if (h, k) != (0, 0) {
                    rlps.push([
                        f64::from(h) / 50.0,
                        f64::from(k) / 50.0,
                        0.001 * f64::from(h * k),
                    ]);
                }
            }
        }
        let mc = max_cell_from_rlps(&rlps).unwrap();
        assert!((mc / 1.3 - 50.0).abs() < 2.0, "{mc}");
    }

    #[test]
    fn ice_rings() {
        // Ice (100) line: d = 3.895 Å.
        let q = 1.0 / 3.8954;
        let flags = ice_ring_flags(&[[q, 0.0, 0.0], [0.2, 0.0, 0.0]]);
        assert_eq!(flags, [true, false]);
    }
}
