//! Global index assignment (DIALS `AssignIndicesGlobal`, C++ `AssignIndices`;
//! docs/dials-indexing.md §5), for stills (φ = 0) and rotation sweeps.

use crate::crystal::Crystal;
use crate::linalg::{V3, mat_vec, norm_sq, sub};

/// The assignment of one spot: lattice and Miller index.
pub type Assignment = Option<(usize, [i32; 3])>;

/// Index `rlps` against every lattice: each spot goes to the lattice where its
/// fractional index is closest to integer, if within `tolerance` (0.3 by default) and
/// not (0, 0, 0). When several spots of one lattice get the same index, only the one
/// closest to integer keeps it.
pub fn assign(rlps: &[V3], crystals: &[Crystal], tolerance: f64) -> Vec<Assignment> {
    assign_rotation(rlps, None, crystals, tolerance)
}

/// [`assign`] for a sweep: spots sharing an index only compete when their
/// rotation angles `phi` (radians) are within 45°, so the same reflection on
/// another turn or the other side of the sphere keeps its index.
pub fn assign_rotation(
    rlps: &[V3],
    phi: Option<&[f64]>,
    crystals: &[Crystal],
    tolerance: f64,
) -> Vec<Assignment> {
    let inv: Vec<_> = crystals.iter().map(Crystal::a_inv).collect();
    let mut out: Vec<Assignment> = vec![None; rlps.len()];
    let mut dist = vec![f64::INFINITY; rlps.len()];
    // (hkl, row) pairs, sorted below so each hkl's rows are consecutive in
    // row order: the groups a map of row lists would give, without a list
    // allocation per hkl.
    let mut by_hkl: Vec<([i32; 3], usize)> = Vec::new();
    for (i, rlp) in rlps.iter().enumerate() {
        let mut best: Option<(usize, [i32; 3], f64)> = None;
        for (l, m) in inv.iter().enumerate() {
            let f = mat_vec(m, *rlp);
            let h = f.map(|v| v.round() as i32);
            let d = norm_sq(sub(f, h.map(f64::from)));
            if best.is_none_or(|b| d < b.2) {
                best = Some((l, h, d));
            }
        }
        let Some((l, h, d)) = best else { continue };
        if d > tolerance * tolerance || h == [0, 0, 0] {
            continue;
        }
        out[i] = Some((l, h));
        dist[i] = d;
        by_hkl.push((h, i));
    }
    by_hkl.sort_unstable();
    let close =
        |i: usize, j: usize| phi.is_none_or(|p| (p[i] - p[j]).abs() <= std::f64::consts::FRAC_PI_4);
    for group in by_hkl.chunk_by(|a, b| a.0 == b.0).filter(|g| g.len() > 1) {
        for (n, &(_, i)) in group.iter().enumerate() {
            for &(_, j) in &group[n + 1..] {
                match (out[i], out[j]) {
                    (Some((li, _)), Some((lj, _))) if li == lj && close(i, j) => {
                        if dist[j] < dist[i] {
                            out[i] = None;
                            // Every later pair with i would skip it.
                            break;
                        } else {
                            out[j] = None;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicates_keep_the_closest() {
        let x = Crystal::new([10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]);
        let rlps = [
            [0.1, 0.0, 0.0],
            [0.105, 0.0, 0.0],
            [0.0, 0.215, 0.0],
            [0.0, 0.0, 0.01],
        ];
        let a = assign(&rlps, &[x], 0.3);
        assert_eq!(a, [Some((0, [1, 0, 0])), None, Some((0, [0, 2, 0])), None]);
    }

    #[test]
    fn distant_rotation_angles_keep_both() {
        let x = Crystal::new([10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]);
        let rlps = [[0.1, 0.0, 0.0], [0.105, 0.0, 0.0], [0.102, 0.0, 0.0]];
        let a = assign_rotation(&rlps, Some(&[0.0, 3.0, 0.5]), &[x], 0.3);
        assert_eq!(a, [Some((0, [1, 0, 0])), Some((0, [1, 0, 0])), None]);
    }
}
