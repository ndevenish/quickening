//! Stills prediction and crystal-only refinement (beam and detector fixed), as
//! `dials.ssx_index` sets up DIALS refinement (docs/dials-indexing.md §6).
//!
//! Prediction is DIALS' `StillsRayPredictor`: the rlp is rotated onto the Ewald sphere
//! about `q × s0`, giving `s1` and the angle ΔΨ. Residuals are X and Y (mm, weighted by
//! `1/σ²` of the centroid) and ΔΨ (rad, weight 10⁶). The minimiser is DIALS'
//! Levenberg–Marquardt with its termination rules: positional RMSDs below ⅓ pixel,
//! RMSDs converged (relative change < 10⁻⁴), or 100 iterations.
//!
//! In P1 the crystal's orientation (3) and cell (6) are the 9 elements of `A = UB`, so
//! the parameters are a small rotation (mrad about the lab axes) and the 6 elements of
//! the upper-triangular `B` of the QR decomposition `A = UB`. That spans the same model
//! as DIALS' orientation and metric-tensor parameterisations; the minimum is the same,
//! the path to it may differ slightly. Derivatives are central differences.

use crate::crystal::Crystal;
use crate::detector::{Geometry, Observation};
use crate::linalg::{
    M3, V3, add, axis_angle, cross, dot, mat_mul, mat_vec, norm, norm_sq, normalize, scale,
    transpose,
};

/// DIALS' ΔΨ weight for stills (`StillsWeightingStrategy`).
const DELPSI_WEIGHT: f64 = 1e6;

/// A prediction for one reflection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Prediction {
    pub s1: V3,
    /// Panel coordinate (mm).
    pub mm: [f64; 2],
    /// ΔΨ (rad).
    pub delpsi: f64,
}

/// `StillsRayPredictor` for `h` with `A`, intersected with `panel`.
pub fn predict(geom: &Geometry, a: &M3, h: [i32; 3], panel: usize) -> Option<Prediction> {
    let s0 = geom.s0;
    let unit_s0 = normalize(s0);
    let q = mat_vec(a, h.map(f64::from));
    let qq = norm_sq(q);
    if qq <= 0.0 {
        return None;
    }
    let e1 = normalize(cross(q, unit_s0));
    let c0 = normalize(cross(unit_s0, e1));
    let lambda = 1.0 / norm(s0);
    let a_ = 0.5 * qq * lambda;
    let tmp = qq - a_ * a_;
    if tmp <= 0.0 {
        return None;
    }
    let b = tmp.sqrt();
    let r = add(scale(unit_s0, -a_), scale(c0, b));
    let q0 = normalize(q);
    let q1 = normalize(cross(q0, e1));
    let delpsi = -dot(r, q1).atan2(dot(r, q0));
    let s1 = scale(normalize(add(s0, r)), norm(s0));
    let mm = geom.panels[panel].ray_intersection(s1)?;
    Some(Prediction { s1, mm, delpsi })
}

/// One indexed reflection for refinement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Indexed {
    pub hkl: [i32; 3],
    pub obs: Observation,
}

/// RMSDs: X, Y (mm) and ΔΨ (rad).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rmsds {
    pub x: f64,
    pub y: f64,
    pub delpsi: f64,
}

/// Predictions for every reflection (`None` where the ray misses the panel).
pub fn predict_all(
    geom: &Geometry,
    crystal: &Crystal,
    refl: &[Indexed],
) -> Vec<Option<Prediction>> {
    let a = crystal.a_matrix();
    refl.iter()
        .map(|r| predict(geom, &a, r.hkl, r.obs.panel))
        .collect()
}

pub fn rmsds(refl: &[Indexed], pred: &[Option<Prediction>]) -> Option<Rmsds> {
    let (mut x, mut y, mut z, mut n) = (0.0, 0.0, 0.0, 0usize);
    for (r, p) in refl.iter().zip(pred) {
        let p = p.as_ref()?;
        x += (p.mm[0] - r.obs.mm[0]).powi(2);
        y += (p.mm[1] - r.obs.mm[1]).powi(2);
        z += p.delpsi * p.delpsi;
        n += 1;
    }
    (n > 0).then(|| {
        let n = n as f64;
        Rmsds {
            x: (x / n).sqrt(),
            y: (y / n).sqrt(),
            delpsi: (z / n).sqrt(),
        }
    })
}

/// Why refinement failed.
#[derive(Debug, Clone, PartialEq)]
pub struct RefineError(pub String);

impl std::fmt::Display for RefineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// `A = U·B` with `U` orthonormal and `B` upper triangular (positive diagonal).
fn qr(a: &M3) -> (M3, M3) {
    let col = |m: &M3, j: usize| [m[0][j], m[1][j], m[2][j]];
    let (c0, c1, c2) = (col(a, 0), col(a, 1), col(a, 2));
    let r00 = norm(c0);
    let u0 = scale(c0, 1.0 / r00);
    let r01 = dot(u0, c1);
    let v1 = add(c1, scale(u0, -r01));
    let r11 = norm(v1);
    let u1 = scale(v1, 1.0 / r11);
    let r02 = dot(u0, c2);
    let r12 = dot(u1, c2);
    let v2 = add(c2, add(scale(u0, -r02), scale(u1, -r12)));
    let r22 = norm(v2);
    let u2 = scale(v2, 1.0 / r22);
    let u = [
        [u0[0], u1[0], u2[0]],
        [u0[1], u1[1], u2[1]],
        [u0[2], u1[2], u2[2]],
    ];
    let b = [[r00, r01, r02], [0.0, r11, r12], [0.0, 0.0, r22]];
    (u, b)
}

/// The crystal model: a small rotation (3 parameters, mrad) about a reference
/// `A₀ = U₀B₀`, and the cell.
struct Model {
    u0: M3,
    cell: CellModel,
}

enum CellModel {
    /// P1: the six free elements of `B`, in units of `b_scale` (Å⁻¹).
    P1 { b0: M3, b_scale: f64 },
    /// Symmetry-constrained: `G* = G*₀ + Σ pₖ·Eₖ` (units of `g_scale`, Å⁻²) over the
    /// allowed metrics `Eₖ`, and `B` its Cholesky factor (`BᵀB = G*`).
    Metric {
        g0: M3,
        basis: Vec<M3>,
        g_scale: f64,
    },
}

/// Positions of the six free elements of `B`.
const B_ELEMS: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];

/// The upper-triangular `B` with `BᵀB = g`, or `None` if `g` is not positive definite.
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

impl Model {
    fn new(a0: &M3, constraints: Option<&[M3]>) -> Model {
        let (u0, b0) = qr(a0);
        let cell = match constraints {
            None => CellModel::P1 {
                b0,
                b_scale: 1e-3 * (b0[0][0] + b0[1][1] + b0[2][2]) / 3.0,
            },
            Some(basis) => {
                let g0 = mat_mul(&transpose(&b0), &b0);
                CellModel::Metric {
                    g0,
                    basis: basis.to_vec(),
                    g_scale: 1e-3 * (g0[0][0] + g0[1][1] + g0[2][2]) / 3.0,
                }
            }
        };
        Model { u0, cell }
    }

    fn n_par(&self) -> usize {
        match &self.cell {
            CellModel::P1 { .. } => 9,
            CellModel::Metric { basis, .. } => 3 + basis.len(),
        }
    }

    fn a(&self, p: &[f64; 9]) -> Option<M3> {
        let r = [
            axis_angle([1.0, 0.0, 0.0], p[0] * 1e-3),
            axis_angle([0.0, 1.0, 0.0], p[1] * 1e-3),
            axis_angle([0.0, 0.0, 1.0], p[2] * 1e-3),
        ];
        let rot = mat_mul(&r[2], &mat_mul(&r[1], &r[0]));
        let b = match &self.cell {
            CellModel::P1 { b0, b_scale } => {
                let mut b = *b0;
                for (k, &(i, j)) in B_ELEMS.iter().enumerate() {
                    b[i][j] += p[3 + k] * b_scale;
                }
                b
            }
            CellModel::Metric { g0, basis, g_scale } => {
                let mut g = *g0;
                for (k, e) in basis.iter().enumerate() {
                    for i in 0..3 {
                        for j in 0..3 {
                            g[i][j] += p[3 + k] * g_scale * e[i][j];
                        }
                    }
                }
                cholesky_upper(&g)?
            }
        };
        Some(mat_mul(&rot, &mat_mul(&self.u0, &b)))
    }
}

/// Residuals and weights at `A`: 3 per reflection (X, Y, ΔΨ). `None` if any prediction
/// fails.
fn residuals(geom: &Geometry, a: &M3, refl: &[Indexed], out: &mut Vec<f64>) -> Option<()> {
    out.clear();
    for r in refl {
        let p = predict(geom, a, r.hkl, r.obs.panel)?;
        out.push(p.mm[0] - r.obs.mm[0]);
        out.push(p.mm[1] - r.obs.mm[1]);
        out.push(p.delpsi);
    }
    Some(())
}

fn objective(res: &[f64], w: &[f64]) -> f64 {
    0.5 * res.iter().zip(w).map(|(r, w)| w * r * r).sum::<f64>()
}

fn rmsd_of(res: &[f64]) -> [f64; 3] {
    let n = (res.len() / 3) as f64;
    let mut s = [0.0; 3];
    for c in res.as_chunks::<3>().0 {
        for k in 0..3 {
            s[k] += c[k] * c[k];
        }
    }
    s.map(|v| (v / n).sqrt())
}

/// Solve the symmetric positive-definite system `m·x = v` (Cholesky).
fn solve(m: &[[f64; 9]; 9], v: &[f64; 9], n: usize) -> Option<[f64; 9]> {
    let mut l = [[0.0; 9]; 9];
    for i in 0..n {
        for j in 0..=i {
            let s: f64 = m[i][j] - (0..j).map(|k| l[i][k] * l[j][k]).sum::<f64>();
            if i == j {
                if s <= 0.0 {
                    return None;
                }
                l[i][i] = s.sqrt();
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    let mut y = [0.0; 9];
    for i in 0..n {
        y[i] = (v[i] - (0..i).map(|k| l[i][k] * y[k]).sum::<f64>()) / l[i][i];
    }
    let mut x = [0.0; 9];
    for i in (0..n).rev() {
        x[i] = (y[i] - (i + 1..n).map(|k| l[k][i] * x[k]).sum::<f64>()) / l[i][i];
    }
    Some(x)
}

/// Refine one crystal against its indexed reflections. Fails where DIALS' refinement
/// would: a zero centroid variance, a prediction off the panel, or a singular system.
pub fn refine(
    geom: &Geometry,
    crystal: &Crystal,
    refl: &[Indexed],
) -> Result<Crystal, RefineError> {
    refine_constrained(geom, crystal, refl, None)
}

/// [`refine`], with the reciprocal metric `G*` constrained to the span of
/// `constraints` (an orthonormal basis of the metrics a space group allows, from
/// [`crate::known::KnownSymmetry::metric_basis`]); the crystal must already satisfy
/// them.
pub fn refine_constrained(
    geom: &Geometry,
    crystal: &Crystal,
    refl: &[Indexed],
    constraints: Option<&[M3]>,
) -> Result<Crystal, RefineError> {
    let err = |s: &str| RefineError(s.to_string());
    if refl.is_empty() {
        return Err(err("no reflections to refine"));
    }
    let mut w = Vec::with_capacity(3 * refl.len());
    for r in refl {
        if r.obs.mm_var[0] <= 0.0 || r.obs.mm_var[1] <= 0.0 {
            return Err(err(
                "cannot set statistical weights: some observed variances are zero",
            ));
        }
        w.extend([1.0 / r.obs.mm_var[0], 1.0 / r.obs.mm_var[1], DELPSI_WEIGHT]);
    }
    // ⅓ pixel (DIALS `frac_binsize_cutoff`), from the smallest pixel of any panel.
    let px = geom
        .panels
        .iter()
        .map(|p| p.pixel_size)
        .fold([f64::INFINITY; 2], |a, b| [a[0].min(b[0]), a[1].min(b[1])]);
    let cutoff = [px[0] / 3.0, px[1] / 3.0];

    let model = Model::new(&crystal.a_matrix(), constraints);
    let n_par = model.n_par();
    let mut p = [0.0f64; 9];
    let mut res = Vec::new();
    let mut tmp = Vec::new();
    let mut res_hi = Vec::new();
    model
        .a(&p)
        .and_then(|a| residuals(geom, &a, refl, &mut res))
        .ok_or_else(|| err("prediction failed"))?;

    // Normal equations at p.
    let build = |p: &[f64; 9], res: &[f64], tmp: &mut Vec<f64>, res_hi: &mut Vec<f64>| {
        let h = 1e-4;
        let mut jac = vec![[0.0f64; 9]; res.len()];
        for k in 0..n_par {
            let mut lo = *p;
            let mut hi = *p;
            lo[k] -= h;
            hi[k] += h;
            residuals(geom, &model.a(&lo)?, refl, tmp)?;
            residuals(geom, &model.a(&hi)?, refl, res_hi)?;
            for (i, row) in jac.iter_mut().enumerate() {
                row[k] = (res_hi[i] - tmp[i]) / (2.0 * h);
            }
        }
        let mut nm = [[0.0; 9]; 9];
        let mut g = [0.0; 9];
        for (i, row) in jac.iter().enumerate() {
            for a in 0..n_par {
                g[a] += row[a] * w[i] * res[i];
                for b in 0..=a {
                    nm[a][b] += row[a] * w[i] * row[b];
                }
            }
        }
        for a in 0..n_par {
            for b in 0..a {
                nm[b][a] = nm[a][b];
            }
        }
        Some((nm, g))
    };

    let (mut nm, mut g) =
        build(&p, &res, &mut tmp, &mut res_hi).ok_or_else(|| err("prediction failed"))?;
    if g[..n_par].contains(&0.0) {
        return Err(err("the normal equations have an indeterminate solution"));
    }
    if 3 * refl.len() <= n_par {
        // DOF < 1: DIALS returns without refining.
        return Ok(*crystal);
    }
    let mut mu = 1e-3 * (0..n_par).map(|i| nm[i][i]).fold(0.0, f64::max);
    let mut nu = 2.0;
    let mut history: Vec<[f64; 3]> = Vec::new();
    let mut n_iter = 0;
    loop {
        let f = objective(&res, &w);
        history.push(rmsd_of(&res));
        let mut damped = nm;
        for (i, row) in damped.iter_mut().enumerate().take(n_par) {
            row[i] += mu;
        }
        let neg_g = g.map(|v| -v);
        let step = solve(&damped, &neg_g, n_par).ok_or_else(|| err("singular normal matrix"))?;
        let r = history[history.len() - 1];
        if r[0] < cutoff[0] && r[1] < cutoff[1] {
            break;
        }
        if history.len() >= 2 {
            let prev = history[history.len() - 2];
            if (0..3).all(|k| prev[k] <= 0.0 || ((prev[k] - r[k]) / prev[k]).abs() < 1e-4) {
                break;
            }
        }
        if n_iter == 100 {
            break;
        }
        let expected: f64 = 0.5
            * (0..n_par)
                .map(|i| step[i] * (mu * step[i] - g[i]))
                .sum::<f64>();
        if expected == 0.0 {
            break;
        }
        let mut trial = p;
        for i in 0..n_par {
            trial[i] += step[i];
        }
        n_iter += 1;
        let ok = model
            .a(&trial)
            .and_then(|a| residuals(geom, &a, refl, &mut tmp))
            .is_some();
        let rho = if ok {
            (f - objective(&tmp, &w)) / expected
        } else {
            -1.0
        };
        if rho > 0.0 {
            p = trial;
            std::mem::swap(&mut res, &mut tmp);
            mu *= (1.0f64 / 3.0).max(1.0 - (2.0 * rho - 1.0).powi(3));
            nu = 2.0;
            (nm, g) =
                build(&p, &res, &mut tmp, &mut res_hi).ok_or_else(|| err("prediction failed"))?;
        } else {
            history.pop();
            if nu >= 8192.0 {
                break;
            }
            mu *= nu;
            nu *= 2.0;
        }
    }
    let mut out = model
        .a(&p)
        .and_then(|a| Crystal::from_a_matrix(&a))
        .ok_or_else(|| err("singular crystal"))?;
    out.mosaicity = crystal.mosaicity;
    out.symmetric = crystal.symmetric;
    Ok(out)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::detector::Panel;

    pub fn geometry() -> Geometry {
        let panel = Panel::new(
            [-158.0, 166.0, -200.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.075, 0.075],
            [4148, 4362],
            None,
        )
        .unwrap();
        Geometry {
            s0: [0.0, 0.0, -1.0 / 0.9686],
            panels: vec![panel],
        }
    }

    /// Spots of `crystal` within `band` (Å⁻¹) of the Ewald sphere, observed at their
    /// predicted positions plus a deterministic jitter of up to `jitter` px.
    pub fn simulate(geom: &Geometry, crystal: &Crystal, band: f64, jitter: f64) -> Vec<Indexed> {
        let a = crystal.a_matrix();
        let mut out = Vec::new();
        let mut seed = 12345u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f64 / (1u64 << 31) as f64) * 2.0 - 1.0
        };
        for h in -30..=30 {
            for k in -30..=30 {
                for l in -30..=30 {
                    let hkl = [h, k, l];
                    let q = mat_vec(&a, hkl.map(f64::from));
                    if hkl == [0, 0, 0] || norm(q) > 1.0 / 2.0 {
                        continue;
                    }
                    let s1 = add(geom.s0, q);
                    if (norm(s1) - norm(geom.s0)).abs() > band {
                        continue;
                    }
                    let Some(p) = predict(geom, &a, hkl, 0) else {
                        continue;
                    };
                    let panel = &geom.panels[0];
                    let px = panel.mm_to_px(p.mm);
                    if px[0] < 0.0 || px[1] < 0.0 || px[0] > 4148.0 || px[1] > 4362.0 {
                        continue;
                    }
                    let px = [px[0] + jitter * rnd(), px[1] + jitter * rnd()];
                    out.push(Indexed {
                        hkl,
                        obs: geom.observe(0, px, [0.1, 0.1]),
                    });
                }
            }
        }
        out
    }

    pub fn crystal() -> Crystal {
        let u = mat_mul(
            &axis_angle(normalize([1.0, 2.0, 3.0]), 0.7),
            &axis_angle([0.0, 1.0, 0.0], 0.3),
        );
        let cols = [[51.0, 0.0, 0.0], [0.0, 62.0, 0.0], [0.0, 0.0, 73.0]];
        let [a, b, c] = cols.map(|v| mat_vec(&u, v));
        Crystal::new(a, b, c)
    }

    #[test]
    fn refines_back_to_the_truth() {
        let geom = geometry();
        let truth = crystal();
        let refl = simulate(&geom, &truth, 0.0015, 0.0);
        assert!(refl.len() > 30, "{}", refl.len());
        // Perturb: rotate 0.3° and stretch a by 0.5%.
        let r = axis_angle(normalize([0.2, -1.0, 0.4]), 0.3f64.to_radians());
        let start = Crystal::new(
            scale(mat_vec(&r, truth.a), 1.005),
            mat_vec(&r, truth.b),
            mat_vec(&r, truth.c),
        );
        let before = rmsds(&refl, &predict_all(&geom, &start, &refl)).unwrap();
        let refined = refine(&geom, &start, &refl).unwrap();
        let after = rmsds(&refl, &predict_all(&geom, &refined, &refl)).unwrap();
        assert!(after.x < 0.025 && after.y < 0.025, "{before:?} → {after:?}");
        assert!(after.x < before.x / 5.0, "{before:?} → {after:?}");
    }
}
