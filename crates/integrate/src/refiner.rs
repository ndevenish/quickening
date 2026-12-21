//! Maximum-likelihood refinement of the ellipsoid model against strong spots, by
//! Fisher scoring (DIALS `ellipsoid/refiner.py`).
//!
//! Each spot is reduced to its total counts, mean position and 2×2 covariance on the
//! Ewald sphere (`reflection_statistics`), in a frame with `z` along the observed beam
//! vector. The RLP distribution N(A·h, Σ), conditioned on the sphere, gives each spot's
//! likelihood (`ReflectionLikelihood`).
//!
//! The crystal is `A = Φ(φ)·U₀·B(g)`: three small rotations (mrad) about the lab axes,
//! as DIALS' `CrystalOrientationParameterisation`, and `B` the Cholesky factor of a
//! reciprocal metric `G*` constrained by the space group, offset from the starting one
//! along an orthonormal basis of the allowed metrics (scaled by 10⁵, as DIALS scales its
//! `G*` parameters). That spans the same models as DIALS' `CrystalUnitCellParameterisation`,
//! so the optimum is the same; steps may differ slightly. Crystal derivatives are
//! central differences.

use quicken_index::linalg::{
    M3, V3, add, axis_angle, inverse, mat_mul, mat_vec, norm, normalize, scale, transpose,
};

use crate::geometry::{Setup, change_of_basis};
use crate::model::Mosaicity;
use crate::shoebox::{FOREGROUND, VALID};
use quicken_reflection::table::Shoebox;

type M2 = [[f64; 2]; 2];

/// One strong spot reduced for refinement.
#[derive(Debug, Clone, Copy)]
pub struct SpotData {
    pub hkl: [i32; 3],
    /// Frame: rows `e1, e2, e3` with `e3` along `s_p`.
    pub r: M3,
    pub ctot: f64,
    pub mobs: [f64; 2],
    pub sobs: M2,
}

/// DIALS `reflection_statistics` for a spot centred at `xyz` (px) with shoebox `sb`.
pub fn reflection_statistics(
    setup: &Setup,
    xyz: V3,
    sb: &Shoebox,
) -> Result<(M3, f64, [f64; 2], M2), String> {
    let p = &setup.panels[sb.panel as usize];
    let s0_len = norm(setup.s0);
    let sp = scale(normalize(p.pixel_lab([xyz[0], xyz[1]])), s0_len);
    let r = change_of_basis(setup.s0, sp).ok_or("spot on the beam")?;
    let [x0, x1, y0, y1, ..] = sb.bbox;
    let (xs, ys) = ((x1 - x0) as usize, (y1 - y0) as usize);
    let mut pts: Vec<([f64; 2], f64)> = Vec::new();
    let mut ctot = 0.0;
    for j in 0..ys {
        for i in 0..xs {
            let k = j * xs + i;
            let c = f64::from(sb.data[k]) - f64::from(sb.background[k]);
            if c > 0.0 && sb.mask[k] & (VALID | FOREGROUND) == VALID | FOREGROUND {
                ctot += c;
                let s = scale(
                    normalize(p.pixel_lab([
                        f64::from(x0) + i as f64 + 0.5,
                        f64::from(y0) + j as f64 + 0.5,
                    ])),
                    s0_len,
                );
                let e = mat_vec(&r, s);
                pts.push(([e[0], e[1]], c));
            }
        }
    }
    let mut xbar = [0.0; 2];
    for (x, c) in &pts {
        xbar[0] += x[0] * c;
        xbar[1] += x[1] * c;
    }
    xbar = xbar.map(|v| v / ctot);
    let mut s = [[0.0; 2]; 2];
    for (x, c) in &pts {
        let d = [x[0] - xbar[0], x[1] - xbar[1]];
        s[0][0] += d[0] * d[0] * c;
        s[0][1] += d[0] * d[1] * c;
        s[1][0] += d[0] * d[1] * c;
        s[1][1] += d[1] * d[1] * c;
    }
    let s = s.map(|r| r.map(|v| v / ctot));
    Ok((r, ctot, xbar, s))
}

/// `RefinerData.from_reflections`' damping: counts above Q3 + 1.5·IQR are clamped.
pub fn damp_weights(ctot: &mut [f64]) {
    let n = ctot.len();
    if n == 0 {
        return;
    }
    let mut sorted = ctot.to_vec();
    sorted.sort_by(f64::total_cmp);
    let (q1, q3) = (sorted[n / 4], sorted[3 * n / 4]);
    let t = q3 + 1.5 * (q3 - q1);
    for c in ctot.iter_mut() {
        if *c > t {
            *c = t;
        }
    }
}

/// The crystal model being refined.
#[derive(Debug, Clone)]
pub struct CrystalModel {
    u0: M3,
    g0: M3,
    basis: Vec<M3>,
}

const B_SCALE: f64 = 1e-5;

impl CrystalModel {
    /// Parameterise `a` (columns `a*, b*, c*`) with the metric basis `basis`.
    pub fn new(a: &M3, basis: &[M3]) -> Option<CrystalModel> {
        let g0 = mat_mul(&transpose(a), a);
        let b0 = cholesky_upper(&g0)?;
        let u0 = mat_mul(a, &inverse(&b0)?);
        Some(CrystalModel {
            u0,
            g0,
            basis: basis.to_vec(),
        })
    }

    pub fn n_params(&self) -> usize {
        3 + self.basis.len()
    }

    /// `A` at parameters `p` (3 rotations in mrad, then the metric offsets).
    pub fn a(&self, p: &[f64]) -> Option<M3> {
        let mut rot = axis_angle([1.0, 0.0, 0.0], p[0] / 1000.0);
        rot = mat_mul(&axis_angle([0.0, 1.0, 0.0], p[1] / 1000.0), &rot);
        rot = mat_mul(&axis_angle([0.0, 0.0, 1.0], p[2] / 1000.0), &rot);
        let mut g = self.g0;
        for (b, &v) in self.basis.iter().zip(&p[3..]) {
            for i in 0..3 {
                for j in 0..3 {
                    g[i][j] += v * B_SCALE * b[i][j];
                }
            }
        }
        let bm = cholesky_upper(&g)?;
        Some(mat_mul(&mat_mul(&rot, &self.u0), &bm))
    }

    /// `A` and `dA/dp` (central differences).
    fn a_and_derivatives(&self, p: &[f64]) -> Option<(M3, Vec<M3>)> {
        let a = self.a(p)?;
        let mut d = Vec::with_capacity(p.len());
        let mut q = p.to_vec();
        for k in 0..p.len() {
            let h = 1e-4;
            q[k] = p[k] + h;
            let ap = self.a(&q)?;
            q[k] = p[k] - h;
            let am = self.a(&q)?;
            q[k] = p[k];
            d.push(std::array::from_fn(|i| {
                std::array::from_fn(|j| (ap[i][j] - am[i][j]) / (2.0 * h))
            }));
        }
        Some((a, d))
    }
}

/// `G = BᵀB` with `B` upper triangular, positive diagonal.
fn cholesky_upper(g: &M3) -> Option<M3> {
    let b00 = g[0][0].sqrt();
    let b01 = g[0][1] / b00;
    let b02 = g[0][2] / b00;
    let b11 = (g[1][1] - b01 * b01).sqrt();
    let b12 = (g[1][2] - b01 * b02) / b11;
    let b22 = (g[2][2] - b02 * b02 - b12 * b12).sqrt();
    let b = [[b00, b01, b02], [0.0, b11, b12], [0.0, 0.0, b22]];
    b.iter().flatten().all(|v| v.is_finite()).then_some(b)
}

/// What a refinement stage varies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Profile,
    Crystal,
}

/// The joint log likelihood, with its score and Fisher information when `derivs`.
struct Evaluation {
    ll: f64,
    score: Vec<f64>,
    fisher: Vec<Vec<f64>>,
}

fn evaluate(
    s0: V3,
    spots: &[SpotData],
    a: &M3,
    da: &[M3],
    sigma: &M3,
    dsigma: &[M3],
    derivs: bool,
) -> Option<Evaluation> {
    let n = da.len() + dsigma.len();
    let s0_len = norm(s0);
    let mut ll = 0.0;
    let mut score = vec![0.0; n];
    let mut fisher = vec![vec![0.0; n]; n];
    let mut ds: Vec<M3> = vec![[[0.0; 3]; 3]; n];
    let mut dmu: Vec<V3> = vec![[0.0; 3]; n];
    for sp in spots {
        let h = sp.hkl.map(f64::from);
        let rt = transpose(&sp.r);
        let mu = mat_vec(&sp.r, add(s0, mat_vec(a, h)));
        let s = mat_mul(&mat_mul(&sp.r, sigma), &rt);
        let (s22, eps) = (s[2][2], s0_len - mu[2]);
        if s22 <= 0.0 {
            return None;
        }
        let s12 = [s[0][2], s[1][2]];
        let s21 = [s[2][0], s[2][1]];
        let mubar = [mu[0] + s12[0] / s22 * eps, mu[1] + s12[1] / s22 * eps];
        let sbar = [
            [
                s[0][0] - s12[0] * s21[0] / s22,
                s[0][1] - s12[0] * s21[1] / s22,
            ],
            [
                s[1][0] - s12[1] * s21[0] / s22,
                s[1][1] - s12[1] * s21[1] / s22,
            ],
        ];
        let det = sbar[0][0] * sbar[1][1] - sbar[0][1] * sbar[1][0];
        if det.is_nan() || det <= 0.0 {
            return None;
        }
        let sinv = [
            [sbar[1][1] / det, -sbar[0][1] / det],
            [-sbar[1][0] / det, sbar[0][0] / det],
        ];
        let w = sp.ctot;
        let cd = [sp.mobs[0] - mubar[0], sp.mobs[1] - mubar[1]];
        let v1 = [
            [sp.sobs[0][0] + cd[0] * cd[0], sp.sobs[0][1] + cd[0] * cd[1]],
            [sp.sobs[1][0] + cd[1] * cd[0], sp.sobs[1][1] + cd[1] * cd[1]],
        ];
        let m_lnl = w * (s22.ln() + eps * eps / s22);
        let c_lnl = w * (det.ln() + trace(&mul2(&sinv, &v1)));
        ll += -0.5 * (m_lnl + c_lnl);
        if !derivs {
            continue;
        }
        // Parameter derivatives of S and μ in the spot frame.
        for (k, d) in da.iter().enumerate() {
            ds[k] = [[0.0; 3]; 3];
            dmu[k] = mat_vec(&sp.r, mat_vec(d, h));
        }
        for (k, d) in dsigma.iter().enumerate() {
            ds[da.len() + k] = mat_mul(&mat_mul(&sp.r, d), &rt);
            dmu[da.len() + k] = [0.0; 3];
        }
        let dsbar: Vec<M2> = ds.iter().map(|d| d_sbar(&s, d)).collect();
        let dmbar: Vec<[f64; 2]> = (0..n).map(|k| d_mbar(&s, &ds[k], &dmu[k], eps)).collect();
        let v2 = [
            [
                1.0 - (sinv[0][0] * v1[0][0] + sinv[0][1] * v1[1][0]),
                -(sinv[0][0] * v1[0][1] + sinv[0][1] * v1[1][1]),
            ],
            [
                -(sinv[1][0] * v1[0][0] + sinv[1][1] * v1[1][0]),
                1.0 - (sinv[1][0] * v1[0][1] + sinv[1][1] * v1[1][1]),
            ],
        ];
        let sinv_dsbar: Vec<M2> = dsbar.iter().map(|d| mul2(&sinv, d)).collect();
        let sinv_cd = [
            sinv[0][0] * cd[0] + sinv[0][1] * cd[1],
            sinv[1][0] * cd[0] + sinv[1][1] * cd[1],
        ];
        for k in 0..n {
            let ds22 = ds[k][2][2];
            let dep = -dmu[k][2];
            let v = w * trace(&mul2(&sinv_dsbar[k], &v2));
            let u = w * (ds22 / s22 * (1.0 - eps * eps / s22) + 2.0 / s22 * eps * dep);
            let wk = -2.0 * w * (dmbar[k][0] * sinv_cd[0] + dmbar[k][1] * sinv_cd[1]);
            score[k] += -0.5 * (u + v + wk);
        }
        for j in 0..n {
            for i in 0..n {
                let u = ds[j][2][2] / s22 * ds[i][2][2] / s22;
                let v = trace(&mul2(&sinv_dsbar[j], &sinv_dsbar[i]));
                let si = [
                    sinv[0][0] * dmbar[i][0] + sinv[0][1] * dmbar[i][1],
                    sinv[1][0] * dmbar[i][0] + sinv[1][1] * dmbar[i][1],
                ];
                let wv = 2.0 * (dmbar[j][0] * si[0] + dmbar[j][1] * si[1]);
                let x = 2.0 * dmu[i][2] / s22 * dmu[j][2];
                fisher[j][i] += 0.5 * w * (v + wv) + 0.5 * w * (u + x);
            }
        }
    }
    ll.is_finite().then_some(Evaluation { ll, score, fisher })
}

fn mul2(a: &M2, b: &M2) -> M2 {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}

fn trace(a: &M2) -> f64 {
    a[0][0] + a[1][1]
}

/// DIALS `compute_dSbar`.
fn d_sbar(s: &M3, ds: &M3) -> M2 {
    let s22 = s[2][2];
    let (s12, s21) = ([s[0][2], s[1][2]], [s[2][0], s[2][1]]);
    let (ds12, ds21, ds22) = ([ds[0][2], ds[1][2]], [ds[2][0], ds[2][1]], ds[2][2]);
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            ds[i][j] + s12[i] / s22 * ds22 / s22 * s21[j]
                - (s12[i] / s22 * ds21[j] + ds12[i] / s22 * s21[j])
        })
    })
}

/// DIALS `compute_dmbar`.
fn d_mbar(s: &M3, ds: &M3, dmu: &V3, eps: f64) -> [f64; 2] {
    let s22 = s[2][2];
    let s12 = [s[0][2], s[1][2]];
    let ds12 = [ds[0][2], ds[1][2]];
    let ds22 = ds[2][2];
    let dep = -dmu[2];
    std::array::from_fn(|i| {
        dmu[i] + ds12[i] / s22 * eps - s12[i] / s22 * ds22 / s22 * eps + s12[i] / s22 * dep
    })
}

/// Fisher-scoring options (`max_iter`, `LL_tolerance`).
#[derive(Debug, Clone, Copy)]
pub struct Solver {
    pub max_iter: usize,
    pub ll_tolerance: f64,
}

const TOLERANCE: f64 = 1e-7;

/// One refinement stage (`refine_profile` or `refine_crystal`). Updates `a` or
/// `model` in place. Returns the log-likelihood history.
pub fn refine(
    setup: &Setup,
    spots: &[SpotData],
    a: &mut M3,
    basis: &[M3],
    model: &mut Mosaicity,
    stage: Stage,
    solver: Solver,
) -> Result<Vec<f64>, String> {
    let s0 = setup.s0;
    let crystal = CrystalModel::new(a, basis).ok_or("crystal model is singular")?;
    let n_cr = crystal.n_params();
    let fixed_a = *a;
    let base_model = model.clone();
    // Everything as a function of the active parameters.
    let eval = |x: &[f64], derivs: bool| -> Option<Evaluation> {
        match stage {
            Stage::Crystal => {
                let (am, da) = crystal.a_and_derivatives(x)?;
                let sigma = base_model.sigma();
                evaluate(s0, spots, &am, &da, &sigma, &[], derivs)
            }
            Stage::Profile => {
                let mut m = base_model.clone();
                m.params = x.to_vec();
                evaluate(s0, spots, &fixed_a, &[], &m.sigma(), &m.d_sigma(), derivs)
            }
        }
    };
    let ll_only = |x: &[f64]| eval(x, false).map(|e| e.ll);
    let mut x0: Vec<f64> = match stage {
        Stage::Crystal => vec![0.0; n_cr],
        Stage::Profile => base_model.params.clone(),
    };
    let mut history = vec![ll_only(&x0).ok_or("the starting model has no likelihood")?];
    let mut x = x0.clone();
    for _ in 0..solver.max_iter {
        let e = eval(&x0, true).ok_or("the likelihood is undefined")?;
        let p = solve_spd(&e.fisher, &e.score).ok_or("singular Fisher information")?;
        let delta = line_search(&ll_only, &x0, &p, 1.0);
        x = if delta > 0.0 {
            x0.iter().zip(&p).map(|(a, b)| a + delta * b).collect()
        } else {
            // One step of gradient ascent.
            let d = line_search(&ll_only, &x0, &e.score, 1.0);
            x0.iter().zip(&e.score).map(|(a, b)| a + d * b).collect()
        };
        history.push(ll_only(&x).ok_or("the likelihood is undefined")?);
        let step: f64 = x
            .iter()
            .zip(&x0)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        if step < TOLERANCE {
            break;
        }
        let k = history.len();
        if (history[k - 1] - history[k - 2]).abs() < solver.ll_tolerance {
            break;
        }
        x0 = x.clone();
    }
    match stage {
        Stage::Crystal => *a = crystal.a(&x).ok_or("crystal model is singular")?,
        Stage::Profile => model.params = x,
    }
    Ok(history)
}

/// DIALS `line_search` (maximising): the largest `δ = delta·0.5ᵏ` that doesn't lower
/// the likelihood, or 0.
fn line_search(ll: &dyn Fn(&[f64]) -> Option<f64>, x: &[f64], p: &[f64], delta: f64) -> f64 {
    let Some(fa) = ll(x) else { return 0.0 };
    let plen = p.iter().map(|v| v * v).sum::<f64>().sqrt();
    let min_delta = if plen < 1.0 {
        TOLERANCE
    } else {
        TOLERANCE / plen
    };
    let mut delta = delta;
    while delta > min_delta {
        let xb: Vec<f64> = x.iter().zip(p).map(|(a, b)| a + delta * b).collect();
        if let Some(fb) = ll(&xb)
            && -fb <= -fa
        {
            return delta;
        }
        delta *= 0.5;
    }
    0.0
}

/// Solve `I·p = s` by Cholesky.
pub fn solve_spd(i: &[Vec<f64>], s: &[f64]) -> Option<Vec<f64>> {
    let n = s.len();
    let mut l = vec![vec![0.0; n]; n];
    for r in 0..n {
        for c in 0..=r {
            let mut v = i[r][c];
            for k in 0..c {
                v -= l[r][k] * l[c][k];
            }
            if r == c {
                if v.is_nan() || v <= 0.0 {
                    return None;
                }
                l[r][c] = v.sqrt();
            } else {
                l[r][c] = v / l[c][c];
            }
        }
    }
    let mut y = vec![0.0; n];
    for r in 0..n {
        let mut v = s[r];
        for k in 0..r {
            v -= l[r][k] * y[k];
        }
        y[r] = v / l[r][r];
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let mut v = y[r];
        for k in r + 1..n {
            v -= l[k][r] * x[k];
        }
        x[r] = v / l[r][r];
    }
    Some(x)
}

/// RMSDs (px) between each spot's observed and conditional-mean positions (DIALS
/// `MaximumLikelihoodTarget.rmsd`).
pub fn rmsd_px(setup: &Setup, spots: &[SpotData], a: &M3, sigma: &M3) -> Option<[f64; 2]> {
    let s0 = setup.s0;
    let s0_len = norm(s0);
    let p = setup.panels.first()?;
    let (mut x, mut y) = (0.0, 0.0);
    for sp in spots {
        let rt = transpose(&sp.r);
        let mu = mat_vec(&sp.r, add(s0, mat_vec(a, sp.hkl.map(f64::from))));
        let s = mat_mul(&mat_mul(&sp.r, sigma), &rt);
        let eps = s0_len - mu[2];
        let mubar = [
            mu[0] + s[0][2] / s[2][2] * eps,
            mu[1] + s[1][2] / s[2][2] * eps,
        ];
        let c = p.ray_px(mat_vec(&rt, [mubar[0], mubar[1], s0_len]))?;
        let o = p.ray_px(mat_vec(&rt, [sp.mobs[0], sp.mobs[1], s0_len]))?;
        x += (c[0] - o[0]).powi(2);
        y += (c[1] - o[1]).powi(2);
    }
    let n = spots.len() as f64;
    Some([(x / n).sqrt(), (y / n).sqrt()])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crystal_model_round_trips() {
        let a = [
            [0.02, 0.001, -0.003],
            [0.0005, 0.018, 0.002],
            [0.001, -0.002, 0.025],
        ];
        let basis = vec![
            [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
        ];
        let m = CrystalModel::new(&a, &basis).unwrap();
        let back = m.a(&[0.0; 5]).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                assert!((back[i][j] - a[i][j]).abs() < 1e-15);
            }
        }
        let n = normalize([1.0, 0.0, 0.0]);
        assert!(norm(n) > 0.0);
    }
}
