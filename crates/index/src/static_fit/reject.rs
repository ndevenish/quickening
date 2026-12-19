//! Robust centroid discrimination in a single angular block.
use super::*;

pub fn tukey(points: &[V3], multiplier: f64) -> Vec<bool> {
    let mut keep = vec![true; points.len()];
    for k in 0..3 {
        let mut x: Vec<_> = points.iter().map(|p| p[k]).collect();
        x.sort_unstable_by(f64::total_cmp);
        let (l, h) = (x[x.len() / 4], x[3 * x.len() / 4]);
        let pad = (h - l) * multiplier;
        for (v, p) in keep.iter_mut().zip(points) {
            *v &= p[k] >= l - pad && p[k] <= h + pad;
        }
    }
    keep
}

#[derive(Clone, Copy)]
struct Estimate {
    centre: V3,
    precision: M3,
    volume: f64,
}
impl Estimate {
    fn new(data: &[V3], indices: &[usize]) -> Option<Self> {
        let mean = scale(
            indices.iter().fold([0.; 3], |s, &i| add(s, data[i])),
            1. / indices.len() as f64,
        );
        let mut cov = [[0.; 3]; 3];
        for &i in indices {
            let d = sub(data[i], mean);
            for j in 0..3 {
                for k in 0..3 {
                    cov[j][k] += d[j] * d[k];
                }
            }
        }
        cov = cov.map(|r| scale(r, 1. / (indices.len() - 1) as f64));
        let volume = det(&cov);
        if volume <= 0. {
            return None;
        }
        Some(Self {
            centre: mean,
            precision: inverse(&cov)?,
            volume,
        })
    }
    fn distance(&self, p: V3) -> f64 {
        let d = sub(p, self.centre);
        dot(d, mat_vec(&self.precision, d))
    }
    fn concentrate(mut self, data: &[V3], h: usize, iterations: usize) -> Option<Self> {
        let mut distances = vec![0.; data.len()];
        let mut indices: Vec<_> = (0..data.len()).collect();
        for _ in 0..iterations {
            for (d, &p) in distances.iter_mut().zip(data) {
                *d = self.distance(p);
            }
            indices.select_nth_unstable_by(h, |&i, &j| distances[i].total_cmp(&distances[j]));
            let next = Self::new(data, &indices[..h])?;
            if (next.volume - self.volume).abs() <= self.volume * 1e-14 {
                break;
            }
            self = next;
        }
        Some(self)
    }
}

// Gaussian consistency and finite-sample correction for p=3, alpha=1/2.
fn correction(n: usize) -> f64 {
    let frac = (n + 3).div_ceil(2) as f64 / n as f64;
    let mut lo = 0.;
    let mut hi = 10.;
    for _ in 0..50 {
        let x: f64 = (lo + hi) * 0.5;
        let c = libm::erf(x.sqrt()) - 2. * (x / std::f64::consts::PI).sqrt() * (-x).exp();
        if c < frac {
            lo = x;
        } else {
            hi = x;
        }
    }
    let c5 = frac - 4. / 3. * lo * (lo / std::f64::consts::PI).sqrt() * (-lo).exp();
    let a = 1.42764571687802 / 3f64.powf(1.26263336932151);
    let b = 1.06141115981725 / 3f64.powf(1.28907991440387);
    let exponent = (a / b).ln() / 1.5f64.ln();
    frac / c5 / (1. - a * (18. / n as f64).powf(exponent))
}

// flex.random_permutation swaps each element with an index drawn over
// the entire array. Using a shrinking shuffle changes the fitted mask.
struct Permutations {
    words: [u32; 624],
    index: usize,
}
impl Permutations {
    fn new(seed: u32) -> Self {
        let mut words = [0; 624];
        words[0] = seed.wrapping_add(1);
        for i in 1..624 {
            let x = words[i - 1];
            words[i] = 1812433253u32
                .wrapping_mul(x ^ (x >> 30))
                .wrapping_add(i as u32);
        }
        Self { words, index: 624 }
    }
    fn next(&mut self) -> u32 {
        if self.index == 624 {
            for i in 0..624 {
                let x = (self.words[i] & 0x80000000) | (self.words[(i + 1) % 624] & 0x7fffffff);
                self.words[i] = self.words[(i + 397) % 624]
                    ^ (x >> 1)
                    ^ if x & 1 == 1 { 0x9908b0df } else { 0 };
            }
            self.index = 0;
        }
        let mut x = self.words[self.index];
        self.index += 1;
        x ^= x >> 11;
        x ^= (x << 7) & 0x9d2c5680;
        x ^= (x << 15) & 0xefc60000;
        x ^ (x >> 18)
    }
    fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut rows: Vec<_> = (0..n).collect();
        for i in 0..n {
            rows.swap(i, self.next() as usize % n);
        }
        rows
    }
}

pub fn sample(n: usize, count: usize, seed: u32) -> Vec<usize> {
    let mut rows = Permutations::new(seed).permutation(n);
    rows.truncate(count);
    rows.sort_unstable();
    rows
}

/// Deterministic FAST-MCD, using the same seeded trials, group sizes,
/// concentration schedule and final chi-square cutoff as DIALS.
pub fn mcd(points: &[V3], trials: usize) -> Vec<bool> {
    let n = points.len();
    if n < 6 {
        return tukey(points, 1.5);
    }
    let h = (n + 3).div_ceil(2);
    let mut rng = Permutations::new(42);
    let groups = (n / 300).clamp(1, 5);
    let mut subset = points.to_vec();
    let mut permuted = Vec::new();
    if groups > 1 {
        let mut indices = rng.permutation(n);
        indices.truncate(1500);
        indices.sort_unstable();
        subset = indices.iter().map(|&i| points[i]).collect();
        permuted = rng
            .permutation(subset.len())
            .into_iter()
            .map(|i| subset[i])
            .collect();
    }
    let fraction = h as f64 / n as f64;
    let mut best = Vec::new();
    let mut start = 0;
    for k in 0..groups {
        let size = subset.len() / groups + usize::from(k >= groups - subset.len() % groups);
        let group = if groups == 1 {
            points
        } else {
            &permuted[start..start + size]
        };
        start += size;
        let hg = if groups == 1 {
            h
        } else {
            (size as f64 * fraction) as usize
        };
        let mut candidates = Vec::new();
        for _ in 0..trials / groups {
            let sample = rng.permutation(size);
            if let Some(e) = (4..=hg)
                .find_map(|j| Estimate::new(group, &sample[..j]))
                .and_then(|s| s.concentrate(group, hg, 3))
            {
                candidates.push(e);
            }
        }
        candidates.sort_by(|a, b| a.volume.total_cmp(&b.volume));
        for e in candidates.into_iter().take(10) {
            if groups == 1 {
                best.push(e);
            } else if let Some(t) =
                e.concentrate(&subset, (subset.len() as f64 * fraction) as usize, 2)
            {
                best.push(t);
            }
        }
    }
    best.sort_by(|a, b| a.volume.total_cmp(&b.volume));
    let steps = if n * 3 <= 100000 {
        100
    } else {
        12usize.saturating_sub((n * 3).div_ceil(100000)).max(1)
    };
    let Some(fit) = best
        .into_iter()
        .take(if n > 5000 { 1 } else { 10 })
        .filter_map(|e| e.concentrate(points, h, steps))
        .min_by(|a, b| a.volume.total_cmp(&b.volume))
    else {
        return tukey(points, 1.5);
    };
    let limit = 9.348403604496148 * correction(n);
    points.iter().map(|&p| fit.distance(p) <= limit).collect()
}
