//! The FFT3D basis-vector search (DIALS `basis_vector_search.FFT3D`): grid the
//! reciprocal lattice points, take the power spectrum, flood-fill the peaks above
//! `rmsd_cutoff` RMSDs and keep the distinct short real-space vectors.

use crate::linalg::{V3, angle, norm, scale};

/// `indexing.fft3d` and the related `indexing` options.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    pub n_points: usize,
    pub d_min: Option<f64>,
    pub b_iso: Option<f64>,
    pub rmsd_cutoff: f64,
    pub peak_volume_cutoff: f64,
    pub min_cell: f64,
    pub max_cell: f64,
}

impl Options {
    pub fn new(max_cell: f64) -> Self {
        Self {
            n_points: 256,
            d_min: None,
            b_iso: None,
            rmsd_cutoff: 15.,
            peak_volume_cutoff: 0.15,
            min_cell: 3.,
            max_cell,
        }
    }
}

/// The search result: candidate basis vectors (Å, strongest first), which
/// points were gridded, and the grid's resolution limit.
#[derive(Debug, Clone)]
pub struct Search {
    pub vectors: Vec<V3>,
    pub used: Vec<bool>,
    pub d_min: f64,
}

/// The smallest size ≥ `n` with no prime factor above 5 (`adjust_gridding`).
pub fn gridding(n: usize) -> usize {
    (n.max(1)..)
        .find(|&m| {
            let mut m = m;
            for p in [2, 3, 5] {
                while m % p == 0 {
                    m /= p;
                }
            }
            m == 1
        })
        .unwrap()
}

/// Fill the `n³` grid (origin at `n/2`) with `exp(−B|rlp|²/4)` at each point.
pub fn map_to_grid(rlps: &[V3], n: usize, d_min: f64, b_iso: f64) -> (Vec<f64>, Vec<bool>) {
    let mut grid = vec![0.; n * n * n];
    let mut used = vec![true; rlps.len()];
    let one_over = 1. / (2. / (d_min * n as f64));
    let half = (n / 2) as i64;
    for (v, u) in rlps.iter().zip(&mut used) {
        let length = norm(*v);
        if 1. / length < d_min {
            *u = false;
            continue;
        }
        let c = v.map(|x| (x * one_over).round() as i64 + half);
        if c.iter().any(|&x| x < 0 || x >= n as i64) {
            *u = false;
            continue;
        }
        let t = if b_iso != 0. {
            (-b_iso * length * length / 4.).exp()
        } else {
            1.
        };
        grid[((c[0] as usize * n) + c[1] as usize) * n + c[2] as usize] = t;
    }
    (grid, used)
}

/// One connected peak of the thresholded power spectrum.
#[derive(Debug, Clone, Copy)]
struct Void {
    points: usize,
    sum: [f64; 3],
}

/// cctbx `masks.flood_fill` on the periodic `n³` mask: six-connected voids in scan
/// order, with centres of mass from unwrapped grid indices.
fn flood_fill(mask: &mut [u8], n: usize) -> Vec<Void> {
    let wrap = |x: i64| x.rem_euclid(n as i64) as usize;
    let at = |c: [i64; 3]| (wrap(c[0]) * n + wrap(c[1])) * n + wrap(c[2]);
    let mut voids = Vec::new();
    let mut stack: Vec<[i64; 3]> = Vec::new();
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                let start = [i as i64, j as i64, k as i64];
                if mask[at(start)] != 1 {
                    continue;
                }
                mask[at(start)] = 2;
                stack.push(start);
                let mut v = Void {
                    points: 0,
                    sum: [0.; 3],
                };
                while let Some(c) = stack.pop() {
                    v.points += 1;
                    for d in 0..3 {
                        v.sum[d] += c[d] as f64;
                    }
                    for d in 0..3 {
                        for step in [1, -1] {
                            let mut next = c;
                            next[d] += step;
                            let idx = at(next);
                            if mask[idx] == 1 {
                                mask[idx] = 2;
                                stack.push(next);
                            }
                        }
                    }
                }
                voids.push(v);
            }
        }
    }
    voids
}

/// R's `fivenum` lower and upper hinges (scitbx `five_number_summary`).
fn hinges(values: &[f64]) -> (f64, f64) {
    let mut s = values.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    let (lower, upper) = if n % 2 == 1 {
        (&s[..n / 2 + 1], &s[n / 2..])
    } else {
        (&s[..n / 2], &s[n / 2..])
    };
    let m = lower.len();
    if m % 2 == 1 {
        (lower[m / 2], upper[m / 2])
    } else {
        (
            (lower[m / 2] + lower[m / 2 - 1]) / 2.,
            (upper[m / 2] + upper[m / 2 - 1]) / 2.,
        )
    }
}

/// `fmod_short`: into (−½, ½].
fn mod_short(x: f64) -> f64 {
    let mut r = x % 1.;
    if r < 0. {
        r += 1.;
    }
    if r > 0.5 {
        r -= 1.;
    }
    r
}

/// Peak sites (fractional) and volumes (grid points), as `FFT3D._find_peaks`.
fn find_peaks(power: &[f64], n: usize, o: &Options) -> Result<Vec<(V3, usize)>, String> {
    let count = power.len() as f64;
    let mean = power.iter().sum::<f64>() / count;
    let rmsd = (power.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / count).sqrt();
    let cut = o.rmsd_cutoff * rmsd;
    let mut mask: Vec<u8> = power
        .iter()
        .map(|&x| u8::from(x >= cut && x > 0.))
        .collect();
    let voids = flood_fill(&mut mask, n);
    if voids.len() < 4 {
        return Err(
            "Indexing failed: fft3d peak search failed to find sufficient number of peaks.".into(),
        );
    }
    let sizes: Vec<f64> = voids.iter().map(|v| v.points as f64).collect();
    let (q1, q3) = hinges(&sizes);
    let limit = q3 + 5. * (q3 - q1);
    let largest = voids
        .iter()
        .filter(|v| v.points as f64 <= limit)
        .map(|v| v.points)
        .max()
        .unwrap_or(0);
    let cutoff = (o.peak_volume_cutoff * largest as f64) as usize;
    Ok(voids
        .iter()
        .filter(|v| v.points > cutoff)
        .map(|v| {
            let site = std::array::from_fn(|d| {
                let mut c = v.sum[d] / v.points as f64;
                let g = n as f64;
                while c > g {
                    c -= g;
                }
                while c < -g {
                    c += g;
                }
                c / g
            });
            (site, v.points)
        })
        .collect())
}

/// `is_approximate_integer_multiple` (20% length, 5°).
pub fn is_integer_multiple(a: V3, b: V3) -> bool {
    let (mut la, mut lb) = (norm(a), norm(b));
    if la > lb {
        std::mem::swap(&mut la, &mut lb);
    }
    let theta = angle(a, b).to_degrees();
    if theta < 5. || (180. - theta).abs() < 5. {
        let n = lb / la;
        return (n.round_ties_even() - n).abs() < 0.2;
    }
    false
}

/// `group_vectors` (10% length, 5°): groups with their mean and largest weight.
pub fn group_vectors(vectors: &[V3], weights: &[usize]) -> Vec<(V3, usize)> {
    struct Group {
        members: Vec<V3>,
        weight: usize,
    }
    let mean = |g: &Group| {
        let mut s = [0.; 3];
        for v in &g.members {
            for d in 0..3 {
                s[d] += v[d];
            }
        }
        scale(s, 1. / g.members.len() as f64)
    };
    let mut groups: Vec<Group> = Vec::new();
    for (&v, &w) in vectors.iter().zip(weights) {
        let length = norm(v);
        let mut matched = false;
        for g in &mut groups {
            let m = mean(g);
            let ml = norm(m);
            if (ml - length).abs() / ml.max(length) < 0.1 {
                let theta = angle(m, v).to_degrees();
                if theta < 5. {
                    g.members.push(v);
                } else if (180. - theta).abs() < 5. {
                    g.members.push(scale(v, -1.));
                } else {
                    continue;
                }
                g.weight = g.weight.max(w);
                matched = true;
                break;
            }
        }
        if !matched {
            groups.push(Group {
                members: vec![v],
                weight: w,
            });
        }
    }
    groups.iter().map(|g| (mean(g), g.weight)).collect()
}

/// Candidate basis vectors from reciprocal lattice points.
pub fn search(rlps: &[V3], o: &Options) -> Result<Search, String> {
    let n = gridding(o.n_points);
    let d_min = o.d_min.unwrap_or_else(|| {
        let lowest = rlps
            .iter()
            .map(|v| 1. / norm(*v))
            .fold(f64::INFINITY, f64::min);
        (5. * o.max_cell / n as f64).max(lowest)
    });
    tracing::info!("Setting d_min: {d_min:.2}");
    let b_iso = o.b_iso.unwrap_or(-4. * d_min * d_min * 0.05f64.ln());
    let (mut grid, used) = map_to_grid(rlps, n, d_min, b_iso);
    tracing::info!(
        "Number of centroids used: {}",
        grid.iter().filter(|&&x| x > 0.).count()
    );
    crate::fft3d::transform(&mut grid, n);
    let peaks = find_peaks(&grid, n, o)?;
    drop(grid);
    let length = n as f64 * d_min / 2.;
    let mut sites: Vec<(V3, usize)> = peaks
        .into_iter()
        .map(|(f, v)| (f.map(|x| mod_short(x) * length), v))
        .collect();
    sites.sort_by(|a, b| norm(a.0).total_cmp(&norm(b.0)));
    sites.retain(|(v, _)| norm(*v) > o.min_cell && norm(*v) < 2. * o.max_cell);
    let (vectors, volumes): (Vec<V3>, Vec<usize>) = sites.into_iter().unzip();
    let mut groups = group_vectors(&vectors, &volumes);
    groups.sort_by_key(|g| std::cmp::Reverse(g.1));
    let mut by_length: Vec<usize> = (0..groups.len()).collect();
    by_length.sort_by(|&a, &b| norm(groups[a].0).total_cmp(&norm(groups[b].0)));
    let mut unique: Vec<(V3, usize)> = Vec::new();
    for p in by_length {
        let (v, w) = groups[p];
        if !unique
            .iter()
            .any(|&(u, uw)| uw > w && is_integer_multiple(u, v))
        {
            unique.push((v, w));
        }
    }
    unique.sort_by_key(|u| std::cmp::Reverse(u.1));
    Ok(Search {
        vectors: unique.into_iter().map(|(v, _)| v).collect(),
        used,
        d_min,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gridding_and_hinges() {
        assert_eq!(gridding(256), 256);
        assert_eq!(gridding(7), 8);
        assert_eq!(gridding(121), 125);
        assert_eq!(hinges(&[1., 2., 3., 4., 5.]), (2., 4.));
        assert_eq!(hinges(&[1., 2., 3., 4., 5., 6.]), (2., 5.));
        assert_eq!(mod_short(0.75), -0.25);
        assert_eq!(mod_short(-0.5), 0.5);
    }

    #[test]
    fn flood_fill_joins_across_the_boundary() {
        let n = 8;
        let mut mask = vec![0u8; n * n * n];
        let idx = |i: usize, j: usize, k: usize| (i * n + j) * n + k;
        mask[idx(0, 0, 0)] = 1;
        mask[idx(7, 0, 0)] = 1;
        mask[idx(3, 3, 3)] = 1;
        let voids = flood_fill(&mut mask, n);
        assert_eq!(voids.len(), 2);
        assert_eq!(voids[0].points, 2);
        assert_eq!(voids[0].sum, [-1., 0., 0.]);
    }

    #[test]
    fn finds_an_orthorhombic_basis() {
        let (a, b, c) = (37., 52., 63.);
        let mut rlps = Vec::new();
        for h in -12i32..=12 {
            for k in -12i32..=12 {
                for l in -12i32..=12 {
                    let v = [h as f64 / a, k as f64 / b, l as f64 / c];
                    let d2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                    if d2 > 0. && d2 < 1. / 9. {
                        rlps.push(v);
                    }
                }
            }
        }
        let mut o = Options::new(1.3 * 63.);
        o.n_points = 128;
        let s = search(&rlps, &o).unwrap();
        for target in [[a, 0., 0.], [0., b, 0.], [0., 0., c]] {
            assert!(
                s.vectors.iter().any(|v| {
                    let t = angle(*v, target).to_degrees();
                    (t < 2. || t > 178.) && (norm(*v) - norm(target)).abs() < 1.
                }),
                "{target:?} not in {:?}",
                s.vectors
            );
        }
    }
}
