//! Joint profile least squares. Eliminate each shared intensity analytically,
//! retaining its derivatives in the normal matrix across all sweeps.
use super::{Local, Model, harmonics, input::Sweep};
use crate::scaling::{
    Prepared,
    groups::Groups,
    pipeline::Layout,
    refinery::{self, Objective},
};
use rayon::prelude::*;

#[derive(Debug)]
pub struct Parameters {
    pub x: Vec<f64>,
    pub offsets: Vec<usize>,
    pub covariance: Vec<f64>,
    restraints: Vec<f64>,
}
impl Parameters {
    pub fn new(models: impl Iterator<Item = Model>) -> Self {
        let mut x = vec![];
        let mut offsets = vec![];
        let mut restraints = vec![];
        for model in models {
            offsets.push(x.len());
            let [s, d, a] = model.counts();
            x.resize(x.len() + s, 1.);
            x.resize(x.len() + d + a, 0.);
            restraints.extend(model.restraints());
        }
        Self {
            x,
            offsets,
            restraints,
            covariance: vec![],
        }
    }
    pub fn esds(&self) -> Vec<f64> {
        (0..self.x.len())
            .map(|i| self.covariance[i * self.x.len() + i].max(0.).sqrt())
            .collect()
    }
}

// One shared table of single-direction contributions, 49.8 MB for
// lmax=4 regardless of the number of sweeps or observations.
const STEP: f64 = std::f64::consts::PI / 360.;
fn harmonic_table() -> &'static [[f64; 24]] {
    static TABLE: std::sync::OnceLock<Vec<[f64; 24]>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        (0..361 * 720)
            .into_par_iter()
            .map(|i| {
                let (s, c) = (STEP * ((i / 720) as f64)).sin_cos();
                let (y, x) = (STEP * ((i % 720) as f64)).sin_cos();
                harmonics([[s * x, s * y, c]; 2]).map(|v| 0.5 * v)
            })
            .collect()
    })
}

impl Sweep {
    /// Whether the harmonics come from the shared lookup table.
    fn tabulated(&self) -> bool {
        self.z.len() > 100000
    }

    /// For a tabulated sweep, store each row's lookup cells and drop `s1`.
    pub(super) fn tabulate(&mut self) {
        if !self.tabulated() {
            return;
        }
        self.cells = (0..self.z.len())
            .into_par_iter()
            .map(|i| {
                // scaler_factory aligns the laboratory x axis with z.
                self.directions(i).map(|[x, y, z]| {
                    let [x, y, z] = [-z, y, x];
                    let theta = (x.hypot(y).atan2(z) / STEP) as usize;
                    let phi = (y.atan2(x).rem_euclid(std::f64::consts::TAU) / STEP) as usize;
                    (theta * 720 + phi % 720) as u32
                })
            })
            .collect();
        self.s1 = Vec::new();
    }

    /// The lookup table cells of the two directions of row `i`.
    fn cells(&self, i: usize) -> [usize; 2] {
        self.cells[i].map(|c| c as usize)
    }

    fn basis(&self, i: usize) -> [f64; 24] {
        if !self.tabulated() {
            return harmonics(self.directions(i).map(|[x, y, z]| [-z, y, x]));
        }
        let table = harmonic_table();
        let [a, b] = self.cells(i).map(|c| &table[c]);
        std::array::from_fn(|k| a[k] + b[k])
    }
}

quicken_accel::multiversion! {
    fn add_normal(normal:&mut [f64],jac:&[f64],weight:f64){
        for (j,dest) in normal.chunks_exact_mut(jac.len()).enumerate(){
            let w=weight*jac[j];
            if w!=0.{
                for (a,&b) in dest[..=j].iter_mut().zip(jac){*a+=w*b;}
            }
        }
    }
}

#[test]
fn normal_kernel_matches_scalar() {
    for n in [1, 2, 3, 7, 24, 69, 70, 140] {
        let jac: Vec<_> = (0..n)
            .map(|i| if i % 3 == 0 { 0. } else { (i as f64).sin() })
            .collect();
        let mut a = vec![1.; n * n];
        let mut b = a.clone();
        for w in [0.125, 2.7, 0.0] {
            add_normal(&mut a, &jac, w);
            for j in 0..n {
                for k in 0..=j {
                    b[j * n + k] += w * jac[j] * jac[k];
                }
            }
        }
        assert_eq!(a, b);
    }
}

fn range(s: &Sweep, data: &crate::scaling::Dataset) -> [f64; 2] {
    s.z.iter()
        .zip(&data.observations)
        .filter(|(_, o)| o.suitable())
        .fold([f64::INFINITY, f64::NEG_INFINITY], |[lo, hi], (&z, _)| {
            [lo.min(z), hi.max(z)]
        })
}

#[derive(Debug)]
struct Row {
    local: Local,
    offset: usize,
    basis: std::ops::Range<usize>,
    intensity: f64,
    weight: f64,
}
#[derive(Debug)]
struct Target<'a> {
    rows: Vec<Row>,
    basis: Vec<f64>,
    ends: Vec<usize>,
    restraints: &'a [f64],
}
struct System {
    f: f64,
    grad: Vec<f64>,
    normal: Vec<f64>,
}
impl System {
    fn new(n: usize, matrix: bool) -> Self {
        Self {
            f: 0.,
            grad: vec![0.; n],
            normal: vec![0.; if matrix { n * n } else { 0 }],
        }
    }
}
impl Target<'_> {
    fn system(&self, x: &[f64], matrix: bool) -> System {
        let n = x.len();
        let mut total = System::new(n, matrix);
        // Fixed group partitions and accumulation order, including on one worker.
        let chunks = self.ends.len().div_ceil(256);
        for start in (0..chunks).step_by(32) {
            let parts: Vec<_> = (start..chunks.min(start + 32))
                .into_par_iter()
                .map(|block| {
                    let mut sys = System::new(n, matrix);
                    let mut values = vec![];
                    let mut derivatives = vec![];
                    let mut dh = vec![0.; n];
                    let mut jac = vec![0.; n];
                    let mut begin = if block == 0 {
                        0
                    } else {
                        self.ends[block * 256 - 1]
                    };
                    for &end in self.ends.iter().skip(block * 256).take(256) {
                        let rows = &self.rows[begin..end];
                        begin = end;
                        if rows.len() < 2 {
                            continue;
                        }
                        values.clear();
                        derivatives.clear();
                        let (mut num, mut den) = (0., 0.);
                        for row in rows {
                            let first = derivatives.len();
                            let g = row.local.evaluate(
                                &x[row.offset..],
                                &self.basis[row.basis.clone()],
                                |j, v| derivatives.push((row.offset + j, v)),
                            );
                            num += row.weight * g * row.intensity;
                            den += row.weight * g * g;
                            values.push((g, first..derivatives.len()));
                        }
                        let h = num / den;
                        if matrix {
                            dh.fill(0.);
                            for (row, (g, r)) in rows.iter().zip(&values) {
                                let factor = row.weight * (row.intensity - 2. * g * h) / den;
                                for &(j, v) in &derivatives[r.clone()] {
                                    dh[j] += factor * v;
                                }
                            }
                        }
                        for (row, (g, r)) in rows.iter().zip(&values) {
                            let residual = row.intensity - g * h;
                            sys.f += row.weight * residual * residual;
                            // At the profiled optimum sum(w*g*residual) vanishes.
                            let factor = -2. * row.weight * residual * h;
                            for &(j, v) in &derivatives[r.clone()] {
                                sys.grad[j] += factor * v;
                            }
                            if matrix {
                                for (j, d) in jac.iter_mut().zip(&dh) {
                                    *j = g * d;
                                }
                                for &(j, v) in &derivatives[r.clone()] {
                                    jac[j] += h * v;
                                }
                                add_normal(&mut sys.normal, &jac, row.weight);
                            }
                        }
                    }
                    sys
                })
                .collect();
            for part in parts {
                total.f += part.f;
                for (v, w) in total.grad.iter_mut().zip(part.grad) {
                    *v += w;
                }
                for (v, w) in total.normal.iter_mut().zip(part.normal) {
                    *v += w;
                }
            }
        }
        for (i, &r) in self.restraints.iter().enumerate() {
            total.f += r * x[i] * x[i];
            total.grad[i] += 2. * r * x[i];
            if matrix {
                total.normal[i * n + i] += r;
            }
        }
        total
    }

    fn lm(&self, x: &mut [f64], fixed: &[usize], steps: usize) -> Result<Vec<f64>, String> {
        let n = x.len();
        let mut sys = self.system(x, true);
        // lstbx adds a scalar multiple of the identity. Retain this damping
        // when inverting the last normal matrix for parameter ESDs.
        let mut damping = 1e-3
            * (0..n)
                .filter(|i| !fixed.contains(i))
                .map(|i| sys.normal[i * n + i])
                .fold(0., f64::max);
        let mut nu = 2.;
        for _ in 0..steps {
            let mut accepted = false;
            for _ in 0..16 {
                let Some(l) = factor(&sys.normal, n, fixed, damping) else {
                    damping *= 10.;
                    continue;
                };
                let mut delta: Vec<_> = sys.grad.iter().map(|&g| -0.5 * g).collect();
                for &i in fixed {
                    delta[i] = 0.;
                }
                solve(&l, &mut delta);
                let trial: Vec<_> = x.iter().zip(&delta).map(|(v, d)| v + d).collect();
                let f = self.system(&trial, false).f;
                if f < sys.f {
                    let change = 1. - (f / sys.f).sqrt();
                    x.copy_from_slice(&trial);
                    let predicted: f64 = delta
                        .iter()
                        .zip(&sys.grad)
                        .map(|(h, g)| h * (damping * h - 0.5 * g))
                        .sum();
                    let rho = (sys.f - f) / predicted;
                    damping *= (1. - (2. * rho - 1.).powi(3)).max(1. / 3.);
                    nu = 2.;
                    sys = self.system(x, true);
                    accepted = change > refinery::RMSD_TOLERANCE;
                    break;
                }
                if nu >= 8192. {
                    break;
                }
                damping *= nu;
                nu *= 2.;
            }
            if !accepted {
                break;
            }
        }
        if fixed.is_empty() {
            return Ok(vec![]);
        }
        let l =
            factor(&sys.normal, n, fixed, damping).ok_or("singular joint scaling normal matrix")?;
        let mut cov = vec![0.; n * n];
        let reduced = sys.f
            / (self.rows.len() + fixed.len() + self.restraints.iter().filter(|&&r| r > 0.).count())
                .saturating_sub(n)
                .max(1) as f64;
        for (i, col) in cov.chunks_exact_mut(n).enumerate() {
            if !fixed.contains(&i) {
                col[i] = reduced;
                solve(&l, col);
            }
        }
        Ok(cov)
    }
}

impl Objective for Target<'_> {
    fn n_rows(&self) -> usize {
        self.rows.len()
    }
    fn evaluate(&mut self, x: &[f64]) -> (f64, Vec<f64>) {
        let sys = self.system(x, false);
        (sys.f, sys.grad)
    }
}

// Lower-triangular Cholesky with identity rows at fixed parameters.
fn factor(a: &[f64], n: usize, fixed: &[usize], lambda: f64) -> Option<Vec<f64>> {
    let mut l = vec![0.; n * n];
    for i in 0..n {
        if fixed.contains(&i) {
            l[i * n + i] = 1.;
            continue;
        }
        for j in 0..=i {
            if fixed.contains(&j) {
                continue;
            }
            let mut v = a[i * n + j];
            if i == j {
                v += lambda;
            }
            for k in 0..j {
                v -= l[i * n + k] * l[j * n + k];
            }
            l[i * n + j] = if i == j {
                if v <= 0. || !v.is_finite() {
                    return None;
                }
                v.sqrt()
            } else {
                v / l[j * n + j]
            };
        }
    }
    Some(l)
}
fn solve(l: &[f64], b: &mut [f64]) {
    let n = b.len();
    for i in 0..n {
        for j in 0..i {
            b[i] -= l[i * n + j] * b[j];
        }
        b[i] /= l[i * n + i];
    }
    for i in (0..n).rev() {
        for j in i + 1..n {
            b[i] -= l[j * n + i] * b[j];
        }
        b[i] /= l[i * n + i];
    }
}

pub fn refine(
    p: &mut Parameters,
    data: &Prepared,
    sweeps: &[Sweep],
    groups: &Groups,
    layout: &Layout,
    error: [f64; 2],
    full: bool,
) -> Result<(), String> {
    let ranges: Vec<_> = sweeps
        .iter()
        .zip(&data.datasets)
        .map(|(s, d)| range(s, d))
        .collect();
    if ranges.iter().any(|r| !r[0].is_finite()) {
        return Err("sweep has no reflections for refinement".into());
    }
    let mut target = Target {
        rows: vec![],
        basis: vec![],
        ends: vec![],
        restraints: &p.restraints,
    };
    for group in 0..groups.group_asu.len() {
        let start = target.rows.len();
        for &f in groups.members(group) {
            let f = f as usize;
            let o = layout.obs(data, f);
            if !o.fit() {
                continue;
            }
            let j = layout.dataset_of[f];
            let i = layout.pos_in_dataset[f];
            let s = &sweeps[j];
            let first = target.basis.len();
            if s.model.counts()[2] > 0 {
                target.basis.extend(s.basis(i));
            }
            target.rows.push(Row {
                local: s.model.local(s.z[i], ranges[j], o.d),
                offset: p.offsets[j],
                basis: first..target.basis.len(),
                intensity: o.intensity,
                weight: 1. / (error[0].powi(2) * (o.variance + (error[1] * o.intensity).powi(2))),
            });
        }
        if target.rows.len() > start {
            target.ends.push(target.rows.len());
        }
    }
    if target.rows.len() <= p.x.len() {
        return Err("insufficient reflections for joint refinement".into());
    }
    if full {
        target.lm(&mut p.x, &[], 20)?;
        // MultiScaler stops at the first model that fixes a parameter.
        let fixed = if let Some(j) = sweeps
            .iter()
            .position(|s| matches!(s.model, Model::Physical { .. }))
        {
            vec![p.offsets[j]]
        } else {
            vec![0, 1]
        };
        p.covariance = target.lm(&mut p.x, &fixed, 1)?;
    } else {
        p.x = refinery::refine(&mut target, &p.x, refinery::RMSD_TOLERANCE)
            .map_err(|e| format!("rotation refinement: {e:?}"))?
            .x;
    }
    Ok(())
}

quicken_accel::multiversion! {
    /// v = uᵀCu for the derivatives `grad` of one row, with t = Cu accumulated row
    /// by row into the zeroed `t`: the last `na` (harmonic) derivatives are
    /// contiguous from `first`, so their accumulators are independent of each other
    /// and vectorise.
    fn quadratic(
        cov: &[f64],
        n: usize,
        grad: &[(usize, f64)],
        na: usize,
        first: usize,
        t: &mut [f64],
    ) -> f64 {
        let m = grad.len() - na;
        let (tl, th) = t.split_at_mut(m);
        for &(k, w) in grad {
            let row = &cov[k * n..(k + 1) * n];
            for (t, &(l, _)) in tl.iter_mut().zip(&grad[..m]) {
                *t += w * row[l];
            }
            for (t, &c) in th.iter_mut().zip(&row[first..first + na]) {
                *t += w * c;
            }
        }
        grad.iter()
            .zip(t.iter())
            .map(|(&(_, u), t)| u * t)
            .sum::<f64>()
            .max(0.)
    }
}

/// `a · b` over 24 terms with four independent accumulators, so that it
/// vectorises while every level sums in the same order.
#[inline(always)]
fn dot24(a: &[f64; 24], b: &[f64; 24]) -> f64 {
    let mut acc = [0.; 4];
    for (a, b) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for j in 0..4 {
            acc[j] += a[j] * b[j];
        }
    }
    (acc[0] + acc[1]) + (acc[2] + acc[3])
}

quicken_accel::multiversion! {
    /// `C_HH · h` for one harmonic table cell, from the transposed block
    /// `ct[b][a] = C_HH[a][b]`.
    fn cell_product(ct: &[[f64; 24]], h: &[f64; 24]) -> [f64; 24] {
        let mut out = [0.; 24];
        for (column, &hb) in ct.iter().zip(h) {
            for (o, &c) in out.iter_mut().zip(column) {
                *o += c * hb;
            }
        }
        out
    }

    /// v = uᵀCu for a row of a tabulated sweep, by blocks: the smoother
    /// derivatives `grad` (S), the harmonic ones `uh` = kb·h (H), so that
    /// uᵀCu = u_Sᵀ C_SS u_S + 2 u_Sᵀ C_SH u_H + (kb)² hᵀ C_HH h, with
    /// `ch` = C_HH h summed from the two cells' tabulated products.
    /// `vectors` is `[uh, h, ch]`.
    fn quadratic_tabulated(
        cov: &[f64],
        n: usize,
        grad: &[(usize, f64)],
        first: usize,
        vectors: &[[f64; 24]; 3],
        kb: f64,
    ) -> f64 {
        let [uh, h, ch] = vectors;
        let (mut ss, mut cross) = (0., 0.);
        for &(k, uk) in grad {
            let row = &cov[k * n..(k + 1) * n];
            let mut t = 0.;
            for &(l, ul) in grad {
                t += row[l] * ul;
            }
            ss += uk * t;
            let harmonic: &[f64; 24] = row[first..first + 24].try_into().unwrap();
            cross += uk * dot24(harmonic, uh);
        }
        (ss + 2. * cross + kb * kb * dot24(h, ch)).max(0.)
    }
}

pub fn expand(p: &Parameters, data: &mut Prepared, sweeps: &[Sweep]) -> Vec<f64> {
    let n = p.x.len();
    let mut variances = vec![];
    for (j, (s, d)) in sweeps.iter().zip(&mut data.datasets).enumerate() {
        let bounds = range(s, d);
        let offset = p.offsets[j];
        let size = s.model.counts().iter().sum::<usize>();
        let cov = !p.covariance.is_empty();
        let params = &p.x[offset..offset + size];
        // Without variances only the absorption sum is needed: take it from
        // each table cell's dot product with the coefficients.
        let [ns, nd, na] = s.model.counts();
        if !cov && na > 0 && s.tabulated() {
            let coefficients = &params[ns + nd..];
            let dots: Vec<f64> = harmonic_table()
                .par_iter()
                .map(|h| h.iter().zip(coefficients).map(|(h, x)| h * x).sum())
                .collect();
            d.observations
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, o)| {
                    if o.suitable() {
                        let [a, b] = s.cells(i).map(|c| dots[c]);
                        o.inverse_scale = s
                            .model
                            .local(s.z[i], bounds, o.d)
                            .evaluate_surface(params, 1. + (a + b));
                    }
                });
            continue;
        }
        let mut output = vec![0.; d.observations.len()];
        if cov && na == 24 && s.tabulated() {
            // The harmonic block of uᵀCu from each table cell's C_HH product.
            let first = offset + ns + nd;
            let ct: Vec<[f64; 24]> = (0..24)
                .map(|b| std::array::from_fn(|a| p.covariance[(first + a) * n + first + b]))
                .collect();
            let products: Vec<[f64; 24]> = harmonic_table()
                .par_iter()
                .map(|h| cell_product(&ct, h))
                .collect();
            d.observations
                .par_iter_mut()
                .zip(&mut output)
                .enumerate()
                .for_each_init(
                    || Vec::with_capacity(6),
                    |grad: &mut Vec<(usize, f64)>, (i, (o, v))| {
                        if !o.suitable() {
                            return;
                        }
                        let h = s.basis(i);
                        let local = s.model.local(s.z[i], bounds, o.d);
                        let mut uh = [0.; 24];
                        grad.clear();
                        o.inverse_scale = local.evaluate(params, &h, |k, w| {
                            if k >= ns + nd {
                                uh[k - ns - nd] = w;
                            } else {
                                grad.push((offset + k, w));
                            }
                        });
                        let [x, y] = s.cells(i).map(|c| &products[c]);
                        let ch = std::array::from_fn(|a| x[a] + y[a]);
                        *v = quadratic_tabulated(
                            &p.covariance,
                            n,
                            grad,
                            first,
                            &[uh, h, ch],
                            local.kb(params),
                        );
                    },
                );
            variances.append(&mut output);
            continue;
        }
        d.observations
            .par_iter_mut()
            .zip(&mut output)
            .enumerate()
            .for_each_init(
                || (Vec::with_capacity(30), Vec::with_capacity(30)),
                |(grad, t): &mut (Vec<(usize, f64)>, Vec<f64>), (i, (o, v))| {
                    if !o.suitable() {
                        return;
                    }
                    let basis;
                    let h = if na > 0 {
                        basis = s.basis(i);
                        &basis[..]
                    } else {
                        &[]
                    };
                    grad.clear();
                    o.inverse_scale =
                        s.model
                            .local(s.z[i], bounds, o.d)
                            .evaluate(params, h, |k, w| {
                                if cov {
                                    grad.push((offset + k, w))
                                }
                            });
                    if !cov {
                        return;
                    }
                    let first = offset + ns + nd;
                    debug_assert!(
                        grad[grad.len() - na..]
                            .iter()
                            .enumerate()
                            .all(|(j, g)| g.0 == first + j)
                    );
                    t.clear();
                    t.resize(grad.len(), 0.);
                    *v = quadratic(&p.covariance, n, grad, na, first, t);
                },
            );
        if cov {
            variances.append(&mut output);
        }
    }
    variances
}

#[test]
fn shared_intensity() {
    let rows = (0..8)
        .map(|i| Row {
            local: Model::Kb.local(0., [0., 1.], 1. + (i / 2) as f64),
            offset: (i % 2) * 2,
            basis: 0..0,
            intensity: 10. + i as f64,
            weight: 0.5,
        })
        .collect();
    let target = Target {
        rows,
        basis: vec![],
        ends: vec![2, 4, 6, 8],
        restraints: &[0.; 4],
    };
    let mut x = [1., 0., 1.1, 0.02];
    let sys = target.system(&x, true);
    assert!(sys.normal[8] < 0.);
    for i in 0..4 {
        let f = |v| {
            let mut t = x;
            t[i] += v;
            target.system(&t, false).f
        };
        assert!(((f(1e-6) - f(-1e-6)) / 2e-6 - sys.grad[i]).abs() < 1e-7);
    }
    let c = target.lm(&mut x, &[0, 1], 10).unwrap();
    assert!(target.system(&x, false).f < sys.f);
    assert_eq!(&c[..8], &[0.; 8]);
    assert!(c[10] > 0. && c[15] > 0.);
}

#[test]
fn tabulated_quadratic_matches_dense() {
    let mut seed = 7u64;
    let mut rand = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    // A symmetric covariance from a random factor: C = A Aᵀ.
    let n = 40;
    let first = 12;
    let a: Vec<f64> = (0..n * n).map(|_| rand()).collect();
    let mut cov = vec![0.; n * n];
    for i in 0..n {
        for j in 0..n {
            cov[i * n + j] = (0..n).map(|k| a[i * n + k] * a[j * n + k]).sum();
        }
    }
    for trial in 0..20 {
        let grad: Vec<(usize, f64)> = [1, 2, 3, 7, 8, 9]
            .iter()
            .map(|&k| (k + trial % 3, rand()))
            .collect();
        let h: [f64; 24] = std::array::from_fn(|_| rand());
        let kb = 0.5 + rand();
        let uh: [f64; 24] = std::array::from_fn(|j| h[j] * kb);
        let mut dense = grad.clone();
        dense.extend((0..24).map(|j| (first + j, uh[j])));
        let mut t = vec![0.; dense.len()];
        let want = quadratic(&cov, n, &dense, 24, first, &mut t);
        let ct: Vec<[f64; 24]> = (0..24)
            .map(|b| std::array::from_fn(|a| cov[(first + a) * n + first + b]))
            .collect();
        let ch = cell_product(&ct, &h);
        let got = quadratic_tabulated(&cov, n, &grad, first, &[uh, h, ch], kb);
        assert!((got - want).abs() <= 1e-12 * want, "{got} {want}");
    }
}
