//! `real_space_grid_search` (DIALS `basis_vector_search/real_space_grid_search.py`;
//! docs/dials-indexing.md §3.3): with known cell lengths, score each length along
//! each direction of a hemisphere grid by `Σ cos(2π rlp·v)`, then keep the best vector
//! of each of the first 30 groups of similar vectors.

use crate::fft1d::{hemisphere_rings, polar, ring_directions};
use crate::linalg::{V3, add, angle, dot, norm, scale};

/// `characteristic_grid` (rad).
const GRID: f64 = 0.02;
/// `max_vectors`.
const MAX_VECTORS: usize = 30;

/// Candidate basis vectors, strongest first, from the rlps and the target's primitive
/// cell lengths (equal lengths are searched once).
pub fn real_space_grid_search(rlps: &[V3], lengths: &[f64]) -> Vec<V3> {
    let mut unique: Vec<f64> = lengths.to_vec();
    unique.sort_by(f64::total_cmp);
    unique.dedup_by(|a, b| (*a - *b).abs() <= 1e-9 * b.abs());
    let dirs: Vec<V3> = ring_directions(&hemisphere_rings(GRID))
        .into_iter()
        .map(|(psi, phi)| polar(psi, phi))
        .collect();
    let two_pi = 2.0 * std::f64::consts::PI;
    let mut scored: Vec<(f64, V3)> = Vec::with_capacity(dirs.len() * unique.len());
    for &l in &unique {
        for d in &dirs {
            let v = scale(*d, l);
            let s: f64 = rlps.iter().map(|r| (two_pi * dot(*r, v)).cos()).sum();
            scored.push((s, v));
        }
    }
    // Stable: ties keep the (length, direction) order.
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    group_vectors(&scored, MAX_VECTORS)
}

/// DIALS `group_vectors` (10% in length, 5°, antiparallel vectors joining a group
/// reversed) over vectors sorted by weight, stopping at `max_groups`; the first (best)
/// vector of each group.
fn group_vectors(sorted: &[(f64, V3)], max_groups: usize) -> Vec<V3> {
    struct Group {
        first: V3,
        sum: V3,
        n: f64,
    }
    let mut groups: Vec<Group> = Vec::new();
    for &(_, v) in sorted {
        if groups.len() == max_groups {
            break;
        }
        let l = norm(v);
        let mut matched = false;
        for g in &mut groups {
            let mean = scale(g.sum, 1.0 / g.n);
            let ml = norm(mean);
            if (ml - l).abs() / ml.max(l) < 0.1 {
                let a = angle(mean, v).to_degrees();
                if a < 5.0 {
                    g.sum = add(g.sum, v);
                } else if (180.0 - a).abs() < 5.0 {
                    g.sum = add(g.sum, scale(v, -1.0));
                } else {
                    continue;
                }
                g.n += 1.0;
                matched = true;
                break;
            }
        }
        if !matched {
            groups.push(Group {
                first: v,
                sum: v,
                n: 1.0,
            });
        }
    }
    groups.into_iter().map(|g| g.first).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::{axis_angle, mat_vec, normalize};

    #[test]
    fn finds_the_cell_axes() {
        let r = axis_angle(normalize([0.4, -1.0, 0.7]), 0.9);
        let axes = [[40.0, 0.0, 0.0], [0.0, 55.0, 0.0], [0.0, 0.0, 70.0]].map(|v| mat_vec(&r, v));
        let a = crate::crystal::Crystal::new(axes[0], axes[1], axes[2]).a_matrix();
        let mut rlps = Vec::new();
        for h in -6..=6 {
            for k in -6..=6 {
                for l in -1..=1 {
                    if (h, k, l) != (0, 0, 0) {
                        rlps.push(mat_vec(&a, [h, k, l].map(f64::from)));
                    }
                }
            }
        }
        let v = real_space_grid_search(&rlps, &[40.0, 55.0, 70.0]);
        for axis in &axes[..2] {
            let found = v.iter().take(6).any(|x| {
                let t = angle(*x, *axis).to_degrees();
                t.min(180.0 - t) < 2.0 && (norm(*x) - norm(*axis)).abs() < 1e-6
            });
            assert!(found, "{axis:?} not in {v:?}");
        }
    }
}
