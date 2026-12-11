//! The reflections to simulate: an asymmetric-unit intensity table expanded to P1 over
//! the full sphere, with missing reflections filled from Wilson statistics
//! (docs/sim.md §2).

use std::collections::HashMap;

use quicken_index::scale_asu;
use quicken_index::symmetry::SpaceGroup;

use crate::math::{exp, log};
use crate::rng::{Domain, Stream, mix64};

/// Intensities as read: any setting of the indices, one value per index; Friedel
/// mates distinct when `anomalous`.
#[derive(Debug, Clone)]
pub struct Input {
    /// Space group Hall symbol.
    pub hall: String,
    pub cell: [f64; 6],
    pub anomalous: bool,
    pub hkl: Vec<[i32; 3]>,
    pub intensity: Vec<f64>,
}

/// How the P1 list is built.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// Resolution limit (Å).
    pub d_min: f64,
    /// Fill missing reflections with Wilson-distributed intensities.
    pub fill_missing: bool,
    /// An extra overall B (Å²): intensities times `exp(−B d*²/2)`.
    pub b_extra: f64,
    pub seed: u64,
}

/// The P1 reflection list: every index within `d_min` (Friedel mates included,
/// systematic absences excluded) with its intensity, sorted by index.
#[derive(Debug, Clone)]
pub struct P1 {
    pub hall: String,
    pub cell: [f64; 6],
    pub reflections: Vec<([i32; 3], f32)>,
    /// Indices given by the input (the rest were filled).
    pub n_from_input: usize,
    /// The non-anomalous ASU representative of each reflection, for merging.
    pub asu: Vec<[i32; 3]>,
}

/// `d*²` of `h` in `cell` via the reciprocal metric.
pub fn d_star_sq(g_star: &[[f64; 3]; 3], h: [i32; 3]) -> f64 {
    let h = h.map(f64::from);
    let mut s = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            s += h[i] * g_star[i][j] * h[j];
        }
    }
    s
}

/// The reciprocal metric tensor `G* = Bᵀ B`.
pub fn g_star(cell: [f64; 6]) -> [[f64; 3]; 3] {
    let b = crate::math::b_matrix(cell);
    let mut g = [[0.0; 3]; 3];
    for (i, row) in g.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..3).map(|k| b[k][i] * b[k][j]).sum();
        }
    }
    g
}

const N_BINS: usize = 20;

/// Mean intensity against `d*²`: binned within the data, extrapolated beyond it by a
/// straight line in `ln⟨I⟩` over the outer half of the bins.
#[derive(Debug, Clone)]
struct Wilson {
    max: f64,
    means: Vec<f64>,
    intercept: f64,
    slope: f64,
}

impl Wilson {
    fn fit(ds2: &[f64], values: &[f64]) -> Result<Wilson, String> {
        let max = ds2.iter().copied().fold(0.0, f64::max);
        if max <= 0.0 {
            return Err("no reflections to fit a Wilson plot to".into());
        }
        let mut sum = [0.0; N_BINS];
        let mut n = [0usize; N_BINS];
        for (&s, &v) in ds2.iter().zip(values) {
            let b = ((s / max * N_BINS as f64) as usize).min(N_BINS - 1);
            sum[b] += v.max(0.0);
            n[b] += 1;
        }
        let pts: Vec<(f64, f64)> = (0..N_BINS)
            .filter(|&b| n[b] > 0 && sum[b] > 0.0)
            .map(|b| ((b as f64 + 0.5) / N_BINS as f64 * max, sum[b] / n[b] as f64))
            .collect();
        if pts.is_empty() {
            return Err("all intensities are zero".into());
        }
        let mut means = vec![0.0; N_BINS];
        for b in 0..N_BINS {
            means[b] = if n[b] > 0 && sum[b] > 0.0 {
                sum[b] / n[b] as f64
            } else {
                // Nearest filled bin.
                let x = (b as f64 + 0.5) / N_BINS as f64 * max;
                pts.iter()
                    .min_by(|p, q| (p.0 - x).abs().total_cmp(&(q.0 - x).abs()))
                    .unwrap()
                    .1
            };
        }
        let outer = &pts[pts.len() / 2..];
        let (intercept, slope) = if outer.len() >= 2 {
            let k = outer.len() as f64;
            let mx = outer.iter().map(|p| p.0).sum::<f64>() / k;
            let my = outer.iter().map(|p| log(p.1)).sum::<f64>() / k;
            let sxy: f64 = outer.iter().map(|p| (p.0 - mx) * (log(p.1) - my)).sum();
            let sxx: f64 = outer.iter().map(|p| (p.0 - mx) * (p.0 - mx)).sum();
            let slope = (sxy / sxx).min(0.0);
            (my - slope * mx, slope)
        } else {
            (log(outer[0].1), 0.0)
        };
        Ok(Wilson {
            max,
            means,
            intercept,
            slope,
        })
    }

    fn mean(&self, ds2: f64) -> f64 {
        if ds2 <= self.max {
            self.means[((ds2 / self.max * N_BINS as f64) as usize).min(N_BINS - 1)]
        } else {
            // Continuous with the last bin at the data limit.
            let at_max = self.intercept + self.slope * self.max;
            self.means[N_BINS - 1] * exp(self.intercept + self.slope * ds2 - at_max)
        }
    }
}

/// Build the P1 list.
pub fn expand(input: &Input, opt: &Options) -> Result<P1, String> {
    let group = SpaceGroup::from_name(&format!("hall:{}", input.hall))?;
    let asu = scale_asu::entry(&input.hall)
        .ok_or_else(|| format!("no asymmetric unit for space group {}", input.hall))?;
    let g = g_star(input.cell);
    // (non-anomalous representative, minus side) → (sum, count).
    let mut table: HashMap<([i32; 3], bool), (f64, u32)> = HashMap::new();
    for (&h, &v) in input.hkl.iter().zip(&input.intensity) {
        if !v.is_finite() || h == [0, 0, 0] {
            continue;
        }
        let (a, minus) = asu.map_friedel(h);
        let e = table
            .entry((a, minus && input.anomalous))
            .or_insert((0.0, 0));
        e.0 += v;
        e.1 += 1;
    }
    if table.is_empty() {
        return Err("the input has no intensities".into());
    }
    let lookup = |a: [i32; 3], minus: bool| -> Option<f64> {
        let get = |m: bool| table.get(&(a, m)).map(|(s, n)| s / f64::from(*n));
        if input.anomalous {
            get(minus).or_else(|| get(!minus))
        } else {
            get(false)
        }
    };
    let wilson = if opt.fill_missing {
        let mut keys: Vec<_> = table.iter().collect();
        keys.sort_by_key(|(k, _)| **k);
        let ds2: Vec<f64> = keys.iter().map(|(k, _)| d_star_sq(&g, k.0)).collect();
        let v: Vec<f64> = keys.iter().map(|(_, (s, n))| s / f64::from(*n)).collect();
        Some(Wilson::fit(&ds2, &v)?)
    } else {
        None
    };
    let max_sq = 1.0 / (opt.d_min * opt.d_min);
    // |h_i| = |a_i · r| ≤ |a_i| d*_max.
    let bound: [i32; 3] = std::array::from_fn(|i| (input.cell[i] / opt.d_min).floor() as i32 + 1);
    let mut reflections = Vec::new();
    let mut asu_of = Vec::new();
    let mut n_from_input = 0;
    for h in -bound[0]..=bound[0] {
        for k in -bound[1]..=bound[1] {
            for l in -bound[2]..=bound[2] {
                let hkl = [h, k, l];
                let s = d_star_sq(&g, hkl);
                if s == 0.0 || s > max_sq || group.is_absent(hkl) {
                    continue;
                }
                let (a, minus) = asu.map_friedel(hkl);
                let v = match lookup(a, minus) {
                    Some(v) => {
                        n_from_input += 1;
                        v
                    }
                    None => match &wilson {
                        Some(w) => {
                            let id = mix64(
                                (a[0] as u32 as u64)
                                    | ((a[1] as u32 as u64) << 21)
                                    | ((a[2] as u32 as u64) << 42),
                            );
                            let mut st = Stream::new(opt.seed, Domain::Fill, id);
                            -w.mean(s) * log(st.uniform())
                        }
                        None => continue,
                    },
                };
                let v = v.max(0.0) * exp(-opt.b_extra * s / 2.0);
                reflections.push((hkl, v as f32));
                asu_of.push(a);
            }
        }
    }
    Ok(P1 {
        hall: input.hall.clone(),
        cell: input.cell,
        reflections,
        n_from_input,
        asu: asu_of,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input() -> Input {
        // P 21 21 21, two reflections in the ASU.
        Input {
            hall: " P 2ac 2ab".into(),
            cell: [40.0, 50.0, 60.0, 90.0, 90.0, 90.0],
            anomalous: false,
            hkl: vec![[1, 2, 3], [2, 0, 0]],
            intensity: vec![100.0, 50.0],
        }
    }

    #[test]
    fn expands_by_symmetry_and_friedel() {
        let p = expand(
            &input(),
            &Options {
                d_min: 10.0,
                fill_missing: false,
                b_extra: 0.0,
                seed: 0,
            },
        )
        .unwrap();
        let find = |h: [i32; 3]| p.reflections.iter().find(|r| r.0 == h).map(|r| r.1);
        for h in [
            [1, 2, 3],
            [-1, 2, -3],
            [1, -2, -3],
            [-1, -2, 3],
            [-1, -2, -3],
        ] {
            assert_eq!(find(h), Some(100.0), "{h:?}");
        }
        assert_eq!(find([-2, 0, 0]), Some(50.0));
        // Absent (h00 with h odd) and missing reflections are not listed.
        assert_eq!(find([1, 0, 0]), None);
        assert_eq!(p.n_from_input, p.reflections.len());
    }

    #[test]
    fn fills_consistently() {
        let opt = Options {
            d_min: 8.0,
            fill_missing: true,
            b_extra: 0.0,
            seed: 3,
        };
        let p = expand(&input(), &opt).unwrap();
        assert!(p.reflections.len() > p.n_from_input);
        let find = |h: [i32; 3]| p.reflections.iter().find(|r| r.0 == h).map(|r| r.1);
        // Symmetry mates of a filled reflection agree.
        let v = find([2, 3, 4]).unwrap();
        assert!(v > 0.0);
        assert_eq!(find([-2, -3, -4]), Some(v));
        assert_eq!(find([2, -3, -4]), Some(v));
        // And the fill is reproducible.
        let q = expand(&input(), &opt).unwrap();
        assert_eq!(p.reflections, q.reflections);
    }
}
