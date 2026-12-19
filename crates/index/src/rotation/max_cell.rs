//! Rotation `max_cell` estimation (DIALS `find_max_cell` / `NeighborAnalysis` with
//! the `dials.index` defaults: 45° blocks split by entering flag, log binning).

use crate::linalg::{V3, norm_sq, sub};

/// Options of `indexing.max_cell_estimation`.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    pub multiplier: f64,
    pub step_size: f64,
    pub nn_per_bin: usize,
    pub max_height_fraction: f64,
    pub log_binning: bool,
    pub percentile: Option<f64>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            multiplier: 1.3,
            step_size: 45.,
            nn_per_bin: 5,
            max_height_fraction: 0.25,
            log_binning: true,
            percentile: None,
        }
    }
}

/// A static 3D tree for exact nearest-neighbour queries.
struct KdTree<'a> {
    points: &'a [V3],
    order: Vec<usize>,
}

impl<'a> KdTree<'a> {
    fn new(points: &'a [V3]) -> Self {
        let mut order: Vec<usize> = (0..points.len()).collect();
        Self::build(points, &mut order, 0);
        Self { points, order }
    }

    fn build(points: &[V3], idx: &mut [usize], depth: usize) {
        if idx.len() <= 1 {
            return;
        }
        let axis = depth % 3;
        let mid = idx.len() / 2;
        idx.select_nth_unstable_by(mid, |&a, &b| points[a][axis].total_cmp(&points[b][axis]));
        let (left, right) = idx.split_at_mut(mid);
        Self::build(points, left, depth + 1);
        Self::build(points, &mut right[1..], depth + 1);
    }

    /// The squared distance to the nearest other point at a nonzero distance
    /// (ANN without self matches), or `None` if there is none.
    fn nearest(&self, q: V3) -> Option<f64> {
        let mut best = f64::INFINITY;
        self.search(&self.order, 0, q, &mut best);
        best.is_finite().then_some(best)
    }

    fn search(&self, idx: &[usize], depth: usize, q: V3, best: &mut f64) {
        if idx.is_empty() {
            return;
        }
        let axis = depth % 3;
        let mid = idx.len() / 2;
        let p = self.points[idx[mid]];
        let d = norm_sq(sub(p, q));
        if d > 0. && d < *best {
            *best = d;
        }
        let delta = q[axis] - p[axis];
        let (near, far) = if delta < 0. {
            (&idx[..mid], &idx[mid + 1..])
        } else {
            (&idx[mid + 1..], &idx[..mid])
        };
        self.search(near, depth + 1, q, best);
        if delta * delta < *best {
            self.search(far, depth + 1, q, best);
        }
    }
}

/// The nearest-neighbour direct-space distances `1/|Δrlp|` over 45° blocks of
/// one imageset, separately for entering and exiting spots.
fn direct_distances(rlps: &[V3], z_deg: &[f64], entering: &[bool], step: f64) -> Vec<f64> {
    let mut direct = Vec::with_capacity(rlps.len());
    if rlps.is_empty() {
        return direct;
    }
    let z_min = z_deg.iter().copied().fold(f64::INFINITY, f64::min);
    let z_max = z_deg.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let n_steps = (((z_max - z_min) / step).ceil() as usize).max(1);
    for n in 0..n_steps {
        let lo = z_min + n as f64 * step;
        let hi = z_min + (n + 1) as f64 * step;
        for sense in [true, false] {
            let block: Vec<V3> = (0..rlps.len())
                .filter(|&i| z_deg[i] >= lo && z_deg[i] < hi && entering[i] == sense)
                .map(|i| rlps[i])
                .collect();
            if block.is_empty() {
                continue;
            }
            let tree = KdTree::new(&block);
            for p in &block {
                // ANN reports no neighbour as a huge distance, filtered out later.
                direct.push(tree.nearest(*p).map_or(0., |d| 1. / d.sqrt()));
            }
        }
    }
    direct
}

/// The max cell from one or more imagesets' spots, or an error as DIALS raises.
/// Each set is `(rlps, z in degrees, entering flags)`.
pub fn max_cell(sets: &[(Vec<V3>, Vec<f64>, Vec<bool>)], o: &Options) -> Result<f64, String> {
    let mut direct: Vec<f64> = sets
        .iter()
        .flat_map(|(r, z, e)| direct_distances(r, z, e, o.step_size))
        .collect();
    if direct.len() <= 10 {
        return Err(format!(
            "Too few spots ({}) for nearest neighbour analysis.",
            direct.len()
        ));
    }
    direct.sort_by(f64::total_cmp);
    direct.retain(|&d| d > 1.);
    if o.percentile.is_none() {
        let n = (0.99 * direct.len() as f64).floor() as usize;
        direct.truncate(n);
    }
    let n_slots = direct.len() / o.nn_per_bin;
    if n_slots == 0 {
        return Err("Too few spots for the nearest neighbour histogram".into());
    }
    if let Some(p) = o.percentile {
        let k = ((1. - p) * direct.len() as f64) as usize;
        let i = direct.len() - 1 - k.min(direct.len() - 1);
        return Ok(o.multiplier * direct[i]);
    }
    let values: Vec<f64> = if o.log_binning {
        direct.iter().map(|d| d.log10()).collect()
    } else {
        direct.clone()
    };
    let lo = values[0];
    let hi = values[values.len() - 1];
    let width = (hi - lo) / n_slots as f64;
    let mut counts = vec![0usize; n_slots];
    for v in &values {
        let i = if width > 0. {
            (((v - lo) / width) as usize).min(n_slots - 1)
        } else {
            0
        };
        counts[i] += 1;
    }
    let edge = |i: usize| {
        let x = lo + i as f64 * width;
        if o.log_binning { 10f64.powf(x) } else { x }
    };
    let freq: Vec<f64> = counts
        .iter()
        .enumerate()
        .map(|(i, &c)| c as f64 / (edge(i + 1) - edge(i)))
        .collect();
    let highest = freq.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let last = freq
        .iter()
        .rposition(|&f| f > o.max_height_fraction * highest)
        .ok_or("empty nearest neighbour histogram")?;
    Ok(o.multiplier * edge(last + 1))
}

/// Spots whose 3D bounding boxes `[x0, x1, y0, y1, z0, z1]` overlap another's on
/// the same panel, expanded by `border` pixels.
pub fn overlap_flags(panels: &[usize], bboxes: &[[i32; 6]], border: i32) -> Vec<bool> {
    const CELL: i32 = 32;
    let mut flags = vec![false; bboxes.len()];
    let mut cells: std::collections::HashMap<(usize, i32, i32), Vec<usize>> =
        std::collections::HashMap::new();
    let grown = |b: &[i32; 6]| {
        [
            b[0] - border,
            b[1] + border,
            b[2] - border,
            b[3] + border,
            b[4] - border,
            b[5] + border,
        ]
    };
    for (i, b) in bboxes.iter().enumerate() {
        let b = grown(b);
        if b[1] <= b[0] || b[3] <= b[2] {
            continue;
        }
        for cx in b[0].div_euclid(CELL)..=(b[1] - 1).div_euclid(CELL) {
            for cy in b[2].div_euclid(CELL)..=(b[3] - 1).div_euclid(CELL) {
                cells.entry((panels[i], cx, cy)).or_default().push(i);
            }
        }
    }
    for list in cells.values_mut() {
        list.sort_unstable_by_key(|&i| bboxes[i][4] - border);
        for (n, &i) in list.iter().enumerate() {
            let a = grown(&bboxes[i]);
            for &j in &list[n + 1..] {
                let b = grown(&bboxes[j]);
                if b[4] >= a[5] {
                    break;
                }
                if a[0] < b[1] && b[0] < a[1] && a[2] < b[3] && b[2] < a[3] && a[4] < b[5] {
                    flags[i] = true;
                    flags[j] = true;
                }
            }
        }
    }
    flags
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kd_tree_matches_brute_force() {
        let mut points = Vec::new();
        let mut x = 12345u64;
        for _ in 0..500 {
            let mut v = [0.; 3];
            for c in &mut v {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *c = (x >> 11) as f64 / (1u64 << 53) as f64;
            }
            points.push(v);
        }
        points.push(points[3]);
        let tree = KdTree::new(&points);
        for (i, p) in points.iter().enumerate() {
            let brute = points
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, q)| norm_sq(sub(*p, *q)))
                .filter(|d| *d > 0.)
                .fold(f64::INFINITY, f64::min);
            assert_eq!(tree.nearest(*p), Some(brute));
        }
    }

    #[test]
    fn lattice_spacing_sets_the_max_cell() {
        let mut rlps = Vec::new();
        for h in -15..=15 {
            for k in -15..=15 {
                rlps.push([h as f64 / 60., k as f64 / 60., 0.0003 * (h * k) as f64]);
            }
        }
        let z = vec![0.; rlps.len()];
        let e = vec![true; rlps.len()];
        let mc = max_cell(&[(rlps, z, e)], &Options::default()).unwrap();
        assert!(mc > 60. && mc < 1.3 * 70., "{mc}");
    }

    #[test]
    fn overlapping_boxes() {
        let b = [
            [0, 5, 0, 5, 0, 2],
            [4, 8, 4, 8, 1, 3],
            [4, 8, 4, 8, 2, 3],
            [40, 50, 40, 50, 0, 9],
        ];
        assert_eq!(overlap_flags(&[0; 4], &b, 0), [true, true, true, false]);
    }
}
