//! Per-sweep anomalous merging, resolution selection and Laue probabilities.
use super::*;
use quicken::merging::resolution::{Shell, resolution_cc_half};
use std::collections::HashMap;

#[derive(Clone, Copy)]
pub(super) struct Point {
    pub h: Index,
    pub i: f64,
    pub var: f64,
    pub d: f64,
}

#[derive(Default, Clone, Copy)]
struct Moments([f64; 6]);
impl Moments {
    fn push(&mut self, x: f64, y: f64) {
        for (v, w) in self.0.iter_mut().zip([1., x, y, x * x, y * y, x * y]) {
            *v += w;
        }
    }
    fn cc(self) -> f64 {
        let [n, x, y, xx, yy, xy] = self.0;
        let den = ((n * xx - x * x).max(0.) * (n * yy - y * y).max(0.)).sqrt();
        if den > 0. {
            ((n * xy - x * y) / den).clamp(-1., 1.)
        } else {
            0.
        }
    }
}

// Fixed independent lanes let LLVM vectorise all five reductions without
// reassociating floating point sums when the worker or SIMD level changes.
quicken_accel::multiversion! {
 fn moments(x:&[f64],y:&[f64])->[f64;6]{
    let mut lanes=[[0.;8];5];
    let n=x.len()/8*8;
    for (a,b) in x.as_chunks::<8>().0.iter().zip(y.as_chunks::<8>().0){
        for j in 0..8{
            lanes[0][j]+=a[j];lanes[1][j]+=b[j];lanes[2][j]+=a[j]*a[j];
            lanes[3][j]+=b[j]*b[j];lanes[4][j]+=a[j]*b[j];
        }
    }
    let mut out=Moments::default();
    out.0[0]=n as f64;
    for (i,l) in lanes.iter().enumerate(){out.0[i+1]=l.iter().sum();}
    for i in n..x.len(){out.push(x[i],y[i]);}
    out.0
 }
}

fn limits(x: &[f64]) -> (f64, f64) {
    let mut copy = x.to_vec();
    let n = x.len();
    let q1 = *copy.select_nth_unstable_by(n / 4, f64::total_cmp).1;
    let q3 = *copy.select_nth_unstable_by(3 * n / 4, f64::total_cmp).1;
    (q1 - 20. * (q3 - q1), q3 + 20. * (q3 - q1))
}

fn probabilities(cc: f64, expected: f64, sigma: f64) -> (f64, f64) {
    let pdf = |m: f64| {
        let area = ((1. - m) / sigma).atan() + ((1. + m) / sigma).atan();
        sigma / (area * ((cc - m).powi(2) + sigma * sigma))
    };
    // Integrate the semicircular prior with m=sin(t).
    let mut other = 0.;
    for j in 0..128 {
        let t = (j as f64 + 0.5) * std::f64::consts::FRAC_PI_2 / 128.;
        other += pdf(t.sin()) * t.cos().powi(2);
    }
    (pdf(expected), other / 64.)
}

fn merged(mut data: Vec<Point>) -> Vec<Point> {
    data.par_sort_unstable_by_key(|p| p.h);
    let mut out = Vec::with_capacity(data.len());
    for group in data.chunk_by(|a, b| a.h == b.h) {
        let mut p = group[0];
        let w = group.iter().map(|p| 1. / p.var).sum::<f64>();
        p.i = group.iter().map(|p| p.i / p.var).sum::<f64>() / w;
        let mut variance = 1. / w;
        if group.len() > 1 {
            let w2 = group.iter().map(|p| 1. / p.var.powi(2)).sum::<f64>();
            let ss = group
                .iter()
                .map(|q| (q.i - p.i).powi(2) / q.var)
                .sum::<f64>();
            variance = variance.max(ss / (w - w2 / w) / group.len() as f64);
        }
        p.var = 4. * (variance + (0.03 * p.i).powi(2));
        out.push(p);
    }
    out
}

/// The seven coefficients are log scale and a symmetric quadratic form
/// in HKL. Rescale the axes to condition the fit independently of cell size.
fn features(h: Index, scale: [f64; 3]) -> [f64; 7] {
    let [x, y, z] = std::array::from_fn(|j| h[j] as f64 * scale[j]);
    [1., x * x, y * y, z * z, 2. * x * y, 2. * x * z, 2. * y * z]
}
fn predict(f: &[f64; 7], x: &[f64]) -> f64 {
    f.iter()
        .zip(x)
        .map(|(a, b)| a * b)
        .sum::<f64>()
        .clamp(-40., 40.)
}

/// Acentric Wilson likelihood with measurement variance. Use fixed blocks
/// so the objective and gradient are independent of Rayon work stealing.
fn normalise(data: &mut [Point]) -> Result<(), String> {
    use quicken::merging::wilson::protein_expectation;
    use quicken_index::lbfgs::{Settings, minimize};
    let scale = std::array::from_fn(|j| {
        1. / data
            .iter()
            .map(|p| p.h[j].unsigned_abs())
            .max()
            .unwrap_or(1)
            .max(1) as f64
    });
    let fit: Vec<_> = data
        .par_iter()
        .filter_map(|p| {
            let q = 1. / (p.d * p.d);
            if !(0.008..0.69).contains(&q) || p.i <= 0. {
                return None;
            }
            let sigma = p.var.sqrt();
            let sf = sigma / (p.i.sqrt() + (sigma + p.i).sqrt());
            Some((features(p.h, scale), p.i, sf * sf, protein_expectation(q)))
        })
        .collect();
    if fit.len() < 8 {
        return Err("insufficient observations for anisotropic Wilson fit".into());
    }
    let fg = |x: &[f64]| {
        let blocks: Vec<_> = fit
            .par_chunks(8192)
            .map(|chunk| {
                let mut total = [0.; 8];
                for (f, i, v, power) in chunk {
                    let log_k = predict(f, x);
                    let k2 = (2. * log_k).exp();
                    let c = power + k2 * v;
                    let r = k2 * i / c;
                    total[0] += c.ln() - log_k + r;
                    let grad = 2. * (r + (1. - r) * k2 * v / c) - 1.;
                    for j in 0..7 {
                        total[j + 1] += f[j] * grad;
                    }
                }
                total
            })
            .collect();
        let mut sum = [0.; 8];
        for block in blocks {
            for j in 0..8 {
                sum[j] += block[j];
            }
        }
        Ok((sum[0], sum[1..].to_vec()))
    };
    let x = minimize(&[0.; 7], fg, &Settings::default())
        .map_err(|e| format!("anisotropic Wilson fit: {e}"))?;
    data.par_iter_mut().for_each(|p| {
        let k = predict(&features(p.h, scale), &x).exp();
        p.i *= k;
        p.var *= k * k;
    });
    Ok(())
}

fn folded(h: Index) -> Index {
    h.min(h.map(|v| -v))
}

/// Apply the simple normalised-deviation rejection to each Friedel group
/// before separating anomalous mates for the Wilson fit.
fn reject(rows: &mut Vec<Point>) {
    use quicken::scaling::outlier::norm_dev_outliers;
    rows.par_sort_unstable_by_key(|p| folded(p.h));
    let mut offsets = vec![0];
    for g in rows.chunk_by(|x, y| folded(x.h) == folded(y.h)) {
        offsets.push(offsets.last().unwrap() + g.len() as u32);
    }
    let n = rows.len();
    let mask = norm_dev_outliers(
        &rows.iter().map(|p| p.i).collect::<Vec<_>>(),
        &vec![1.; n],
        &rows.iter().map(|p| 1. / p.var).collect::<Vec<_>>(),
        &offsets,
        &(0..n as u32).collect::<Vec<_>>(),
        12.,
    );
    let mut it = mask.into_iter();
    rows.retain(|_| !it.next().unwrap());
}

fn auto_limit(data: &[Point], seed: u64, cell: [f64; 6]) -> Result<f64, String> {
    use quicken::scaling::outlier::e2_outliers;
    let p1 = quicken_index::scale_asu::entry("P 1").ok_or("missing P1 ASU")?;
    let mask = e2_outliers(
        &data.iter().map(|p| p1.map(p.h, false)).collect::<Vec<_>>(),
        &data.iter().map(|p| p.i).collect::<Vec<_>>(),
        cell,
        p1,
        4.,
    )?;
    let mut rows: Vec<_> = data
        .iter()
        .zip(mask)
        .filter_map(|(&p, skip)| (!skip).then_some(p))
        .collect();
    rows.par_sort_unstable_by_key(|p| folded(p.h));
    let mut state = seed.wrapping_add(1);
    let mut pairs = vec![];
    let mut samples = vec![];
    for group in rows.chunk_by(|a, b| folded(a.h) == folded(b.h)) {
        if group.len() < 2 {
            continue;
        }
        samples.clear();
        samples.extend_from_slice(group);
        for j in (1..samples.len()).rev() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            samples.swap(j, (state >> 32) as usize % (j + 1));
        }
        let average = |s: &[Point]| {
            let w = s.iter().map(|p| 1. / p.var).sum::<f64>();
            (s.iter().map(|p| p.i / p.var).sum::<f64>() / w, 1. / w)
        };
        let (a, b) = samples.split_at(samples.len() / 2);
        pairs.push((group[0].d, average(a), average(b)));
    }
    if pairs.len() < 30 {
        return Ok(0.);
    }
    pairs.par_sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut signal = None;
    let shells: Vec<_> = pairs
        .chunks(pairs.len().div_ceil(50).max(10))
        .map(|bin| {
            let mut m = Moments::default();
            let (mut sum, mut sig) = (0., 0.);
            for &(_, (x, v), (y, w)) in bin {
                m.push(x, y);
                sum += x + y;
                sig += v.sqrt() + w.sqrt();
            }
            if sum > 4. * sig && signal.is_none() {
                signal = Some(bin[0].0);
            }
            Shell {
                d_min: bin[0].0,
                cc_one_half: m.cc(),
                n_refl: bin.len() as u64,
            }
        })
        .collect();
    Ok(resolution_cc_half(&shells, 0.6)
        .ok()
        .and_then(|fit| fit.d_min)
        .into_iter()
        .chain(signal)
        .min_by(f64::total_cmp)
        .unwrap_or(0.))
}
/// Estimate CC uncertainty from unrelated pairs in narrow resolution bins.
/// Each sample size has a separate deterministic stream.
fn calibration(data: &[Point], ops: &[Operator], seed: u64) -> (f64, f64, usize) {
    fn draw(state: &mut u64, n: usize) -> usize {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((*state >> 32) * n as u64) >> 32) as usize
    }
    let mut order: Vec<_> = (0..data.len()).collect();
    order.par_sort_unstable_by(|&i, &j| data[i].d.total_cmp(&data[j].d).then(i.cmp(&j)));
    let mut rng = seed;
    let mut pairs = Vec::new();
    let mut count = 0;
    for bin in order.chunks_mut(data.len().div_ceil(500).max(200)) {
        for j in (1..bin.len()).rev() {
            bin.swap(j, draw(&mut rng, j + 1));
        }
        for &[i, j] in bin.as_chunks::<2>().0 {
            let (x, y) = (data[i], data[j]);
            if ops.iter().any(|&op| folded(apply(op, x.h)) == folded(y.h)) {
                continue;
            }
            count += 1;
            if count <= 20000 {
                pairs.push((x.i, y.i));
            } else {
                let slot = draw(&mut rng, count);
                if slot < pairs.len() {
                    pairs[slot] = (x.i, y.i);
                }
            }
        }
    }
    let mut m = Moments::default();
    for &(x, y) in &pairs {
        m.push(x, y);
    }
    let max = (pairs.len() / 10).min(200);
    if max < 9 {
        return (0., m.cc(), pairs.len());
    }
    let rms: Vec<_> = (5..max + 1)
        .into_par_iter()
        .map(|size| {
            let mut state = seed.wrapping_add(size as u64);
            let mut ids: Vec<_> = (0..pairs.len()).collect();
            let mut sum = 0.;
            for _ in 0..200 {
                let mut sample = Moments::default();
                for i in 0..size {
                    ids.swap(i, i + draw(&mut state, pairs.len() - i));
                    let (x, y) = pairs[ids[i]];
                    sample.push(x, y);
                }
                sum += sample.cc().powi(2);
            }
            (sum / 200.).sqrt()
        })
        .collect();
    let mut fit = Moments::default();
    for (i, y) in rms.into_iter().enumerate() {
        fit.push(1. / ((i + 5) as f64).sqrt(), y);
    }
    let [n, x, y, xx, _, xy] = fit.0;
    (
        ((n * xy - x * y) / (n * xx - x * x)).max(0.),
        m.cc(),
        pairs.len(),
    )
}

pub(super) fn rank(
    sweeps: &[Vec<Point>],
    groups: &[Setting],
    params: &Params,
    unit_cell: [f64; 6],
) -> Result<(usize, f64, Value), String> {
    let ops = &groups[0].ops;
    let sets: Vec<_> = sweeps
        .par_iter()
        .map(|s| {
            let mut raw: Vec<_> = s
                .iter()
                .copied()
                .filter(|p| {
                    p.i >= -5. * p.var.sqrt()
                        && ops.iter().all(|&r| {
                            let k = apply(r, p.h);
                            (r == ONE || k != p.h) && k != p.h.map(|x| -x)
                        })
                })
                .collect();
            reject(&mut raw);
            let mut data = merged(raw);
            normalise(&mut data)?;
            Ok(data)
        })
        .collect::<Result<Vec<_>, String>>()?;
    if sets.iter().any(Vec::is_empty) {
        return Err("no general reflections after filtering".into());
    }
    let mut data: Vec<_> = sets.into_iter().flatten().collect();
    data.par_sort_by_key(|p| p.h);
    let limit = match params.d_min {
        Auto::Value(d) => d,
        Auto::Auto => auto_limit(&data, params.seed, unit_cell)?,
    };
    data.retain(|p| p.d >= limit);
    if data.is_empty() {
        return Err("no reflections within resolution limit".into());
    }
    let (factor, unrelated, n_pairs) = calibration(&data, ops, params.seed);
    let mut lookup = HashMap::with_capacity(data.len());
    for (j, p) in data.iter().enumerate() {
        lookup.entry(p.h).or_insert(j);
    }
    let unique: Vec<_> = ops
        .iter()
        .copied()
        .filter(|&r| !ops.iter().any(|&s| s < r && compose(r, s) == ONE))
        .collect();
    let scores: Vec<_> = unique
        .par_iter()
        .map(|&op| {
            let mut x = Vec::with_capacity(data.len());
            let mut y = Vec::with_capacity(data.len());
            for p in &data {
                let h = if op == ONE {
                    p.h.map(|v| -v)
                } else {
                    apply(op, p.h)
                };
                if let Some(&j) = lookup.get(&h) {
                    x.push(p.i);
                    y.push(data[j].i);
                }
            }
            if x.is_empty() {
                return (op, 0., 0);
            }
            let (lo, hi) = limits(&x);
            let (l, h) = limits(&y);
            let mut n = 0;
            for j in 0..x.len() {
                if (lo..=hi).contains(&x[j]) && (l..=h).contains(&y[j]) {
                    x[n] = x[j];
                    y[n] = y[j];
                    n += 1;
                }
            }
            let cc = Moments(moments(&x[..n], &y[..n])).cc();
            (op, cc, if compose(op, op) == ONE { n } else { 2 * n })
        })
        .collect();
    let mean = data.iter().map(|p| p.i).sum::<f64>() / data.len() as f64;
    let variance =
        data.iter().map(|p| (p.i - mean).powi(2)).sum::<f64>() / (data.len() - 1).max(1) as f64;
    let error = data.iter().map(|p| p.var).sum::<f64>() / data.len() as f64;
    let estimate = variance / (variance + error);
    let expected = scores
        .iter()
        .find(|s| s.0 == ONE && s.2 > 10)
        .map_or(estimate, |s| {
            let w1 = (factor / 200f64.sqrt()).max(0.05).powi(-2);
            let w2 = (factor / (s.2 as f64).sqrt()).max(0.05).powi(-2);
            (w1 * estimate + w2 * s.1) / (w1 + w2)
        });
    if groups.len() > 1 && !scores.iter().any(|&(op, _, n)| op != ONE && n > 2) {
        return Err("insufficient pairs to score lattice symmetry".into());
    }
    let mut report = vec![];
    let mut weights = vec![1.; groups.len()];
    for (op, cc, n) in scores {
        let sigma = (factor / (n.max(1) as f64).sqrt()).max(0.1);
        let (yes, no) = probabilities(cc, expected, sigma);
        report.push(
            json!({"operator":report::triplet(op,true),"cc":cc,"n_ref":n,"z_cc":cc/sigma,"likelihood":yes/(yes+no)}),
        );
        if n > 2 {
            for (w, g) in weights.iter_mut().zip(groups) {
                *w *= if g.ops.contains(&op) { yes } else { no };
            }
        }
    }
    let total = weights.iter().sum::<f64>();
    let mut order: Vec<_> = (0..weights.len()).collect();
    order.sort_by(|&a, &b| weights[b].total_cmp(&weights[a]));
    let results: Vec<_> = order
        .iter()
        .enumerate()
        .map(|(rank, &i)| {
            let p = weights[i] / total;
            let next = order.get(rank + 1).map_or(0., |&j| weights[j] / total);
            json!({
                "patterson_group":format!("-{}",groups[i].hall),
                "likelihood":p,
                "confidence":(p*(p-next)).sqrt(),
                "max_angular_difference":groups[i].delta,
                "cb_op":report::triplet(groups[i].cb,false)
            })
        })
        .collect();
    Ok((
        order[0],
        limit,
        json!({"d_min":limit,"cc_sig_fac":factor,"cc_unrelated_pairs":unrelated,"n_unrelated_pairs":n_pairs,"E_cc_true":estimate,"cc_true":expected,"sym_op_scores":report,"subgroup_scores":results}),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lane_reduction_includes_tail() {
        for n in 0..35 {
            let x: Vec<_> = (0..n).map(|i| i as f64).collect();
            let y: Vec<_> = x.iter().map(|x| 3. - x * 2.).collect();
            let mut expected = Moments::default();
            for (&a, &b) in x.iter().zip(&y) {
                expected.push(a, b);
            }
            assert_eq!(moments(&x, &y), expected.0);
        }
    }
    #[test]
    fn likelihood_discriminates_symmetry() {
        let (yes, no) = probabilities(0.92, 0.9, 0.1);
        assert!(yes > no);
        let (yes, no) = probabilities(0.23, 0.9, 0.1);
        assert!(yes < no);
    }
}
