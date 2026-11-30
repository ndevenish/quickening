//! `real_space_grid_search` (DIALS `basis_vector_search/real_space_grid_search.py`;
//! docs/dials-indexing.md §3.3): with known cell lengths, score each length along
//! each direction of a hemisphere grid by `Σ cos(2π rlp·v)`, then keep the best vector
//! of each of the first 30 groups of similar vectors.

#[cfg(target_arch = "x86_64")]
mod simd;

use std::sync::OnceLock;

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
    // All frames share the same angular grid.
    static DIRECTIONS: OnceLock<Vec<V3>> = OnceLock::new();
    let dirs = DIRECTIONS.get_or_init(|| {
        ring_directions(&hemisphere_rings(GRID))
            .into_iter()
            .map(|(psi, phi)| polar(psi, phi))
            .collect()
    });
    let vectors: Vec<_> = unique
        .iter()
        .flat_map(|&l| dirs.iter().map(move |&d| scale(d, l)))
        .collect();
    #[cfg(target_arch = "x86_64")]
    if let Some(scores) = simd::estimate(rlps, &vectors) {
        return group_ranked_estimates(rlps, vectors, scores);
    }
    group_scalar(rlps, vectors)
}

fn score(rlps: &[V3], vector: V3) -> f64 {
    rlps.iter()
        .map(|&r| (std::f64::consts::TAU * dot(r, vector)).cos())
        .sum()
}

fn group_scalar(rlps: &[V3], vectors: Vec<V3>) -> Vec<V3> {
    let mut scored: Vec<_> = vectors.into_iter().map(|v| (score(rlps, v), v)).collect();
    // Stable: ties keep the (length, direction) order.
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    group_vectors(scored.into_iter().map(|(_, v)| v), MAX_VECTORS)
}

#[cfg(target_arch = "x86_64")]
fn group_ranked_estimates(rlps: &[V3], vectors: Vec<V3>, scores: Vec<f64>) -> Vec<V3> {
    use std::cell::Cell;

    // The SIMD input limits bound cosine range-reduction error and floating-point
    // summation error. Use a generous 1e-9 per reflection per score and compare
    // exact scalar scores whenever the two error intervals overlap.
    let margin = 2e-9 * rlps.len() as f64;
    let mut ranked: Vec<_> = vectors
        .into_iter()
        .zip(scores)
        .map(|(v, estimate)| (v, estimate, Cell::new(None)))
        .collect();
    let exact = |v, cache: &Cell<Option<f64>>| {
        cache.get().unwrap_or_else(|| {
            let s = score(rlps, v);
            cache.set(Some(s));
            s
        })
    };
    ranked.sort_by(|a, b| {
        if (a.1 - b.1).abs() > margin {
            b.1.total_cmp(&a.1)
        } else {
            exact(b.0, &b.2).total_cmp(&exact(a.0, &a.2))
        }
    });
    group_vectors(ranked.into_iter().map(|(v, _, _)| v), MAX_VECTORS)
}

/// DIALS `group_vectors` (10% in length, 5°, antiparallel vectors joining a group
/// reversed) over vectors sorted by weight, stopping at `max_groups`; the first (best)
/// vector of each group.
fn group_vectors(sorted: impl IntoIterator<Item = V3>, max_groups: usize) -> Vec<V3> {
    struct Group {
        first: V3,
        sum: V3,
        n: f64,
    }
    let mut groups: Vec<Group> = Vec::new();
    for v in sorted {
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

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn vector_scores_preserve_scalar_ranking() {
        let mut state = 123u64;
        let mut sample = |limit: f64| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let uniform = f64::from((state >> 32) as u32) / f64::from(u32::MAX);
            limit * (2.0 * uniform - 1.0)
        };
        let rlps: Vec<V3> = (0..271)
            .map(|_| std::array::from_fn(|_| sample(8.0)))
            .collect();
        let mut vectors: Vec<V3> = (0..513)
            .map(|_| std::array::from_fn(|_| sample(128.0)))
            .collect();
        // Opposite vectors tie exactly. Put them before and after their partners.
        vectors.extend(vectors.clone().into_iter().take(97).map(|v| scale(v, -1.0)));
        vectors.insert(0, scale(vectors[120], -1.0));
        let Some(estimates) = simd::estimate(&rlps, &vectors) else {
            return;
        };
        for (&v, &estimate) in vectors.iter().zip(&estimates) {
            assert!((score(&rlps, v) - estimate).abs() <= 1e-9 * rlps.len() as f64);
        }
        assert_eq!(
            group_ranked_estimates(&rlps, vectors.clone(), estimates),
            group_scalar(&rlps, vectors),
        );
    }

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
