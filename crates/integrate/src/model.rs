//! The ellipsoid RLP mosaicity models DIALS' `simple1` and `simple6`: Σ = M·Mᵀ with
//! `M` lower triangular (`simple6`: 6 parameters) or `σ·I` (`simple1`). With
//! prediction, the model bbox and mask, and partiality (DIALS `ellipsoid/model.py` and
//! `boost_python/ext.cc`).

use quicken_index::linalg::{
    M3, V3, mat_mul, mat_vec, norm, normalize, scale, sym_eigen, transpose,
};

use crate::geometry::{Kabsch2d, Setup, change_of_basis};
use crate::stats::chisq_quantile;

/// The mosaicity parameterisation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Simple1,
    Simple6,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Simple1 => "simple1",
            Kind::Simple6 => "simple6",
        }
    }

    pub fn n_params(self) -> usize {
        match self {
            Kind::Simple1 => 1,
            Kind::Simple6 => 6,
        }
    }
}

/// An RLP mosaicity model (Å⁻¹).
#[derive(Debug, Clone, PartialEq)]
pub struct Mosaicity {
    pub kind: Kind,
    pub params: Vec<f64>,
    /// Spots the model was refined against.
    pub n_obs: usize,
}

impl Mosaicity {
    /// The starting model: σ_D on the diagonal.
    pub fn from_sigma_d(kind: Kind, sigma_d: f64) -> Mosaicity {
        let params = match kind {
            Kind::Simple1 => vec![sigma_d],
            Kind::Simple6 => vec![sigma_d, 0.0, sigma_d, 0.0, 0.0, sigma_d],
        };
        Mosaicity {
            kind,
            params,
            n_obs: 0,
        }
    }

    /// The model with covariance `sigma`: for `simple6` its Cholesky factor, for
    /// `simple1` σ² the mean eigenvalue. `None` unless `sigma` is positive definite.
    pub fn from_sigma(kind: Kind, sigma: &M3, n_obs: usize) -> Option<Mosaicity> {
        let s = sigma;
        let params = match kind {
            Kind::Simple1 => vec![((s[0][0] + s[1][1] + s[2][2]) / 3.0).sqrt()],
            Kind::Simple6 => {
                let m00 = s[0][0].sqrt();
                let m10 = s[1][0] / m00;
                let m20 = s[2][0] / m00;
                let m11 = (s[1][1] - m10 * m10).sqrt();
                let m21 = (s[2][1] - m20 * m10) / m11;
                let m22 = (s[2][2] - m20 * m20 - m21 * m21).sqrt();
                vec![m00, m10, m11, m20, m21, m22]
            }
        };
        let ok = params.iter().all(|v| v.is_finite())
            && [0, 2, 5]
                .iter()
                .all(|&i| params.get(i).is_none_or(|v| *v > 0.0));
        ok.then_some(Mosaicity {
            kind,
            params,
            n_obs,
        })
    }

    fn m(&self) -> M3 {
        let p = &self.params;
        match self.kind {
            Kind::Simple1 => [[p[0], 0.0, 0.0], [0.0, p[0], 0.0], [0.0, 0.0, p[0]]],
            Kind::Simple6 => [[p[0], 0.0, 0.0], [p[1], p[2], 0.0], [p[3], p[4], p[5]]],
        }
    }

    /// Σ.
    pub fn sigma(&self) -> M3 {
        let m = self.m();
        mat_mul(&m, &transpose(&m))
    }

    /// dΣ/dp for each parameter.
    pub fn d_sigma(&self) -> Vec<M3> {
        let p = &self.params;
        match self.kind {
            Kind::Simple1 => {
                let b = 2.0 * p[0];
                vec![[[b, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, b]]]
            }
            Kind::Simple6 => {
                let [b1, b2, b3, b4, b5, b6] = [p[0], p[1], p[2], p[3], p[4], p[5]];
                vec![
                    [[2.0 * b1, b2, b4], [b2, 0.0, 0.0], [b4, 0.0, 0.0]],
                    [[0.0, b1, 0.0], [b1, 2.0 * b2, b4], [0.0, b4, 0.0]],
                    [[0.0, 0.0, 0.0], [0.0, 2.0 * b3, b5], [0.0, b5, 0.0]],
                    [[0.0, 0.0, b1], [0.0, 0.0, b2], [b1, b2, 2.0 * b4]],
                    [[0.0, 0.0, 0.0], [0.0, 0.0, b3], [0.0, b3, 2.0 * b5]],
                    [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 2.0 * b6]],
                ]
            }
        }
    }

    /// Σ's eigenvalues, ascending.
    pub fn eigenvalues(&self) -> [f64; 3] {
        let (mut v, _) = sym_eigen(&self.sigma());
        v.sort_by(f64::total_cmp);
        v
    }

    /// `ProfileModelBase.update_model`'s checks after profile refinement.
    pub fn check(&self, max_limit: f64) -> Result<(), String> {
        let l = self.eigenvalues();
        if l[2] > max_limit * max_limit {
            return Err(format!(
                "Mosaicity matrix is unphysically large {:.6} > {max_limit} (mosaicity_max_limit)",
                l[2].sqrt()
            ));
        }
        if l[0] < 1e-12 {
            let v = if l[0] > 0.0 { l[0].sqrt() } else { 0.0 };
            return Err(format!(
                "Mosaicity matrix minimum sigma {v:.5} is unphysically small"
            ));
        }
        Ok(())
    }

    /// `mosaicity()`: for `simple1` the one σ, for `simple6` the square roots of the
    /// eigenvalues.
    pub fn mosaicity(&self) -> Vec<(&'static str, f64)> {
        match self.kind {
            Kind::Simple1 => vec![("spherical", self.params[0])],
            Kind::Simple6 => {
                let l = self
                    .eigenvalues()
                    .map(|v| if v > 0.0 { v.sqrt() } else { 0.0 });
                vec![("min", l[0]), ("mid", l[1]), ("max", l[2])]
            }
        }
    }

    /// The profile JSON DIALS writes (`EllipsoidProfileModel.to_dict`).
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "parameters": self.params,
            "sigma": self.sigma(),
            "n_obs": self.n_obs,
            "parameterisation": self.kind.name(),
            "__id__": "ellipsoid",
        })
    }
}

/// The conditional distribution of a reflection's RLP on the Ewald sphere, in its
/// frame `R` (rows `e1, e2, e3`, `e3` along `s2`).
#[derive(Debug, Clone, Copy)]
pub struct Conditional {
    pub r: M3,
    /// Mean (Å⁻¹, in the `e1, e2` plane).
    pub mubar: [f64; 2],
    pub sbar: [[f64; 2]; 2],
    /// Along-beam variance and distance `|s0| − μ₂` from the sphere.
    pub s22: f64,
    pub epsilon: f64,
}

/// The conditional distribution for the RLP at `s2 = s0 + r` (Σ in the lab frame).
pub fn conditional(s0: V3, s2: V3, sigma: &M3) -> Option<Conditional> {
    let r = change_of_basis(s0, s2)?;
    let s = mat_mul(&mat_mul(&r, sigma), &transpose(&r));
    let mu = mat_vec(&r, s2);
    let s22 = s[2][2];
    if s22 <= 0.0 {
        return None;
    }
    let epsilon = norm(s0) - mu[2];
    let mubar = [
        mu[0] + s[0][2] / s22 * epsilon,
        mu[1] + s[1][2] / s22 * epsilon,
    ];
    let sbar = [
        [
            s[0][0] - s[0][2] * s[2][0] / s22,
            s[0][1] - s[0][2] * s[2][1] / s22,
        ],
        [
            s[1][0] - s[1][2] * s[2][0] / s22,
            s[1][1] - s[1][2] * s[2][1] / s22,
        ],
    ];
    Some(Conditional {
        r,
        mubar,
        sbar,
        s22,
        epsilon,
    })
}

/// One predicted reflection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Predicted {
    pub hkl: [i32; 3],
    pub panel: usize,
    pub s1: V3,
    pub s2: V3,
    pub xyzcal_px: V3,
    pub xyzcal_mm: V3,
}

/// DIALS `PredictorSimple::predict`: reflections whose RLP lies within the χ²₃
/// `probability` quantile of the Ewald sphere and whose diffracted ray meets a panel.
pub fn predict(
    setup: &Setup,
    a: &M3,
    sigma: &M3,
    hkls: &[[i32; 3]],
    probability: f64,
) -> Vec<Predicted> {
    let quantile = chisq_quantile(3, probability);
    let Some(sigma_inv) = quicken_index::linalg::inverse(sigma) else {
        return Vec::new();
    };
    let s0 = setup.s0;
    let s0_len = norm(s0);
    let mut out = Vec::new();
    for &h in hkls {
        let r = mat_vec(a, h.map(f64::from));
        let s2 = add(s0, r);
        let s3 = scale(normalize(s2), s0_len);
        let e = sub(s3, s2);
        let d = quicken_index::linalg::dot(e, mat_vec(&sigma_inv, e));
        if d >= quantile {
            continue;
        }
        let Some(c) = conditional(s0, s2, sigma) else {
            continue;
        };
        let v = normalize([c.mubar[0], c.mubar[1], s0_len]);
        let s1 = mat_vec(&transpose(&c.r), scale(v, s0_len));
        let Some((panel, mm)) = setup.ray_intersection(s1) else {
            continue;
        };
        let px = setup.panels[panel].geom.mm_to_px(mm);
        out.push(Predicted {
            hkl: h,
            panel,
            s1,
            s2,
            xyzcal_px: [px[0], px[1], 0.0],
            xyzcal_mm: [mm[0], mm[1], 0.0],
        });
    }
    out
}

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// DIALS `BBoxCalculatorSimple`: the conditional ellipse's χ²₂ `probability` box,
/// projected to the panel, plus `border` pixels.
pub fn bbox(
    setup: &Setup,
    panel: usize,
    s2: V3,
    sigma: &M3,
    probability: f64,
    border: i32,
) -> Result<[i32; 6], String> {
    let d = chisq_quantile(2, probability);
    let c = conditional(setup.s0, s2, sigma).ok_or("bbox: degenerate reflection")?;
    let (a1, a2) = (c.sbar[0][0], c.sbar[1][1]);
    if a1 < 0.0 || a2 < 0.0 {
        return Err("bbox: negative variance".into());
    }
    let (d1, d2) = ((d * a1).sqrt(), (d * a2).sqrt());
    let rt = transpose(&c.r);
    let s0_len = norm(setup.s0);
    let p = &setup.panels[panel];
    let (mut xmin, mut ymin, mut xmax, mut ymax) = (
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    );
    for (sx, sy) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
        let q = [c.mubar[0] + sx * d1, c.mubar[1] + sy * d2, s0_len];
        let sp = mat_vec(&rt, q);
        let xy = p.ray_px(sp).ok_or("bbox: ray does not meet the panel")?;
        xmin = xmin.min(xy[0]);
        ymin = ymin.min(xy[1]);
        xmax = xmax.max(xy[0]);
        ymax = ymax.max(xy[1]);
    }
    let b = [
        xmin.floor() as i32 - border,
        xmax.ceil() as i32 + border,
        ymin.floor() as i32 - border,
        ymax.ceil() as i32 + border,
        0,
        1,
    ];
    if b[1] <= b[0] || b[3] <= b[2] {
        return Err(format!("bad bounding box {b:?}"));
    }
    Ok(b)
}

/// DIALS `MaskCalculatorSimple`: a pixel is foreground if a corner lies within the
/// conditional distribution's χ²₂ `probability` ellipse, else background.
pub fn mask(
    setup: &Setup,
    sb: &mut quicken_reflection::table::Shoebox,
    s2: V3,
    sigma: &M3,
    probability: f64,
) -> Result<(), String> {
    use crate::shoebox::{BACKGROUND, FOREGROUND};
    let dq = chisq_quantile(2, probability);
    let c = conditional(setup.s0, s2, sigma).ok_or("mask: degenerate reflection")?;
    let det = c.sbar[0][0] * c.sbar[1][1] - c.sbar[0][1] * c.sbar[1][0];
    if det == 0.0 {
        return Err("mask: singular covariance".into());
    }
    let inv = [
        [c.sbar[1][1] / det, -c.sbar[0][1] / det],
        [-c.sbar[1][0] / det, c.sbar[0][0] / det],
    ];
    let cs = Kabsch2d::new(setup.s0, s2);
    let s0_len = norm(setup.s0);
    let p = &setup.panels[sb.panel as usize];
    let [x0, x1, y0, y1, ..] = sb.bbox;
    let (xs, ys) = ((x1 - x0) as usize, (y1 - y0) as usize);
    let dist = |px: [f64; 2]| {
        let s = scale(normalize(p.pixel_lab(px)), s0_len);
        let g = cs.from_beam_vector(s);
        let x = [g[0] * s0_len - c.mubar[0], g[1] * s0_len - c.mubar[1]];
        x[0] * (inv[0][0] * x[0] + inv[0][1] * x[1]) + x[1] * (inv[1][0] * x[0] + inv[1][1] * x[1])
    };
    // Corner distances, shared between neighbouring pixels.
    let mut corner = vec![0.0; (xs + 1) * (ys + 1)];
    for j in 0..=ys {
        for i in 0..=xs {
            corner[j * (xs + 1) + i] = dist([f64::from(x0) + i as f64, f64::from(y0) + j as f64]);
        }
    }
    for j in 0..ys {
        for i in 0..xs {
            let at = |jj: usize, ii: usize| corner[jj * (xs + 1) + ii];
            let d = at(j, i)
                .min(at(j, i + 1))
                .min(at(j + 1, i).min(at(j + 1, i + 1)));
            sb.mask[j * xs + i] |= if d < dq { FOREGROUND } else { BACKGROUND };
        }
    }
    Ok(())
}

/// `SimpleProfileModelBase.compute_partiality`: `exp(−ε²/2S₂₂)·√(S₀₀/S₂₂)` with S₀₀
/// Σ's smallest eigenvalue, and its variance.
pub fn partiality(setup: &Setup, model: &Mosaicity, s2: V3) -> Option<(f64, f64)> {
    let sigma = model.sigma();
    let s00 = model.eigenvalues()[0];
    let r = change_of_basis(setup.s0, s2)?;
    let s = mat_mul(&mat_mul(&r, &sigma), &transpose(&r));
    let mu = mat_vec(&r, s2);
    let s22 = s[2][2];
    let eps = norm(setup.s0) - mu[2];
    let var_eps = s22 / model.n_obs as f64;
    let p = (-0.5 * eps * (1.0 / s22) * eps).exp() * (s00 / s22).sqrt();
    let v = var_eps * (eps * eps / (s00 * s22)) * (eps * eps / s22).exp();
    Some((p, v))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_sigma_round_trips() {
        let m = Mosaicity {
            kind: Kind::Simple6,
            params: vec![8e-4, 5e-5, 5e-4, -4e-5, 4e-5, 1.5e-4],
            n_obs: 20,
        };
        let back = Mosaicity::from_sigma(Kind::Simple6, &m.sigma(), 20).unwrap();
        for (a, b) in m.params.iter().zip(&back.params) {
            assert!((a - b).abs() < 1e-15, "{a} {b}");
        }
        let one = Mosaicity::from_sigma(Kind::Simple1, &m.sigma(), 20).unwrap();
        let trace: f64 = (0..3).map(|i| m.sigma()[i][i]).sum();
        assert!((one.sigma()[0][0] - trace / 3.0).abs() < 1e-18);
        let zero = [[0.0; 3]; 3];
        assert!(Mosaicity::from_sigma(Kind::Simple6, &zero, 1).is_none());
    }

    #[test]
    fn simple6_derivatives() {
        let m = Mosaicity {
            kind: Kind::Simple6,
            params: vec![8e-4, 5e-5, 5e-4, 4e-5, 4e-5, 1.5e-4],
            n_obs: 20,
        };
        let ds = m.d_sigma();
        for k in 0..6 {
            let h = 1e-9;
            let mut a = m.clone();
            let mut b = m.clone();
            a.params[k] += h;
            b.params[k] -= h;
            let (sa, sb) = (a.sigma(), b.sigma());
            for i in 0..3 {
                for j in 0..3 {
                    let num = (sa[i][j] - sb[i][j]) / (2.0 * h);
                    assert!((num - ds[k][i][j]).abs() < 1e-9, "{k} {i} {j}");
                }
            }
        }
    }
}
