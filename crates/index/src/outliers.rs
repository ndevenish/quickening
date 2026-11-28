//! The stills outlier passes (docs/dials-indexing.md §4.2): Sauter & Poon (2010)
//! positional outliers (rstbx `find_outliers_from_matches`), and the Nave mosaicity
//! model (DIALS `NaveParameters`) with its ΔΨ acceptance and Ewald proximal volume.

use crate::crystal::Mosaicity;

/// Sauter–Poon: `dr` are the positional residuals (mm, predicted − observed). Fits a
/// Rayleigh distribution to the best 40% and finds the "green bar": the first point
/// where the observed CDF lags the fitted one by at least one Rayleigh σ. Everything
/// from there out is an outlier. Returns acceptance flags, or `None` where rstbx
/// fails ("No reflections left"): fewer than 4 residuals in the 40%.
pub fn sauter_poon(dr: &[f64]) -> Option<Vec<bool>> {
    let n = dr.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| dr[a].total_cmp(&dr[b]));
    let sorted: Vec<f64> = order.iter().map(|&i| dr[i]).collect();
    let x: Vec<f64> = (0..n).map(|i| i as f64 / n as f64).collect();
    let limit = (0.4 * n as f64) as usize;
    if limit < 4 {
        return None;
    }
    let sigma = fit_rayleigh(&sorted[..limit], &x[..limit])?;
    let cdf = |v: f64| 1.0 - (-v * v / (2.0 * sigma * sigma)).exp();
    let sd = ((4.0 - std::f64::consts::PI) / 2.0 * sigma * sigma).sqrt();
    let mut outlier_from = n;
    'outer: for i in 0..500 {
        let mx = i as f64 / 500.0;
        let my = cdf(mx);
        for j in 1..n {
            let (lower_x, lower_y) = (sorted[j - 1], x[j - 1]);
            let (upper_x, upper_y) = (sorted[j], x[j]);
            if my >= lower_y && my < upper_y && sd <= upper_x - mx && lower_x - mx > 0.0 {
                outlier_from = j - 1;
                break 'outer;
            }
        }
    }
    let mut ok = vec![true; n];
    for &i in &order[outlier_from..] {
        ok[i] = false;
    }
    Some(ok)
}

/// σ of the Rayleigh CDF `1 − exp(−x²/2σ²)` fitted to `(x, y)` as rstbx `fit_cdf`
/// does: scitbx L-BFGS on the functional `Σ|Δ|` with the gradient of `ΣΔ²`, from
/// rstbx's starting estimate (`x` where `y` first exceeds 0.5, else the last `x`).
/// `None` where the line search fails in a way rstbx does not ignore.
fn fit_rayleigh(xs: &[f64], ys: &[f64]) -> Option<f64> {
    let start = ys
        .iter()
        .position(|&y| y > 0.5)
        .filter(|&i| i > 0)
        .unwrap_or(xs.len() - 1);
    let fg = |p: &[f64]| {
        let s = p[0];
        let (mut f, mut g) = (0.0, 0.0);
        for (x, y) in xs.iter().zip(ys) {
            let xs_ = x / s;
            let e = (-0.5 * xs_ * xs_).exp();
            let diff = 1.0 - e - y;
            f += (diff * diff).sqrt();
            let pdf = (xs_ / s) * e;
            g += diff * (-(x / s) * pdf);
        }
        Ok((f, vec![2.0 * g]))
    };
    let x = crate::lbfgs::minimize(&[xs[start]], fg, &crate::lbfgs::Settings::default()).ok()?;
    Some(x[0])
}

/// The Nave model fitted to one lattice's indexed reflections.
#[derive(Debug, Clone, PartialEq)]
pub struct Nave {
    /// `|ΔΨ| <` the model's envelope.
    pub accepted: Vec<bool>,
    /// The crystal's mosaicity parameters (after DIALS' 1.4 expansion factor).
    pub mosaicity: Mosaicity,
    /// ML full mosaicity (rad) and domain size (Å), before expansion.
    pub full_mosaicity_rad: f64,
    pub domain_size_ang: f64,
}

/// `stills.ewald_proximal_volume_max`.
pub const EWALD_PROXIMAL_VOLUME_MAX: f64 = 0.0025;
/// `stills.ewald_proximity_resolution_cutoff` (Å).
const EWALD_PROXIMITY_RESOLUTION_CUTOFF: f64 = 2.0;

/// `NaveParameters`: `delpsi` (rad) and `d` (Å) per reflection; `volume` is the cell
/// volume (Å³). Fails where DIALS raises: too few reflections, a degenerate fit, or an
/// Ewald proximal volume above the maximum.
pub fn nave(
    delpsi: &[f64],
    d: &[f64],
    two_theta_deg: &[f64],
    volume: f64,
    wavelength: f64,
) -> Result<Nave, String> {
    let n = delpsi.len();
    if n < 3 {
        return Err("too few reflections for the mosaicity model".into());
    }
    let n_bins = (n / 25).clamp(3, 50);
    let bin_sz = n / n_bins;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| two_theta_deg[a].total_cmp(&two_theta_deg[b]));
    let mut d_env = Vec::new();
    let mut te_env = Vec::new();
    for x in 0..n_bins {
        let sub = &order[x * bin_sz..(x + 1) * bin_sz];
        if sub.is_empty() {
            return Err("empty mosaicity bin".into());
        }
        d_env.push(sub.iter().map(|&i| d[i]).sum::<f64>() / sub.len() as f64);
        te_env.push(sub.iter().map(|&i| delpsi[i].abs()).fold(0.0, f64::max));
    }
    let s_uu: f64 = d_env.iter().map(|v| v * v).sum();
    let s_u: f64 = d_env.iter().sum();
    let s_te_u: f64 = d_env.iter().zip(&te_env).map(|(a, b)| a * b).sum();
    let s_te: f64 = te_env.iter().sum();
    let m = d_env.len() as f64;
    let det = s_uu * m - s_u * s_u;
    if det == 0.0 {
        return Err("singular mosaicity fit".into());
    }
    let sol0 = (m * s_te_u - s_u * s_te) / det;
    let sol1 = (-s_u * s_te_u + s_uu * s_te) / det;
    let s_ang = 1.0 / (2.0 * sol0);
    let lower_limit = volume.cbrt() * 3.0;
    let d_estimate = s_ang.max(lower_limit);
    let eta0 = (2.0 * sol1).abs();
    if !(eta0 > 0.0 && d_estimate.is_finite()) {
        return Err("degenerate mosaicity estimate".into());
    }
    let (alpha, eta) = ml_fit(d, delpsi, eta0, d_estimate)?;
    let domain = 2.0 / alpha;
    let accepted = (0..n)
        .map(|i| {
            let tan_outer = (d[i] / domain).to_degrees() + (0.5 * eta).to_degrees();
            delpsi[i].to_degrees().abs() < tan_outer
        })
        .collect();
    let mosaicity = Mosaicity {
        half_mosaicity_deg: eta.to_degrees() / 2.0 * 1.4,
        domain_size_ang: domain / 1.4,
    };
    let v = ewald_proximal_volume(wavelength, eta, domain);
    if v > EWALD_PROXIMAL_VOLUME_MAX {
        return Err(format!("Ewald proximity volume too high, {v}"));
    }
    Ok(Nave {
        accepted,
        mosaicity,
        full_mosaicity_rad: eta,
        domain_size_ang: domain,
    })
}

/// serialtbx `mono_simulation.max_like.minimizer`: the maximum-likelihood
/// `(α = 2/D_eff, η)` for the ΔΨ envelope `±(dα + η)/2`, by scitbx L-BFGS over
/// `(ln α, ln η)` with serialtbx's settings. Errors where serialtbx raises (an
/// exponent outside the floating-point range, or divergence).
fn ml_fit(d: &[f64], psi: &[f64], eta: f64, deff: f64) -> Result<(f64, f64), String> {
    const ESCALATE: f64 = 10.0;
    let safelog = -1.0 + f64::MAX.ln();
    let expnu = 1.0 + ESCALATE.exp();
    let fg = |p: &[f64]| -> Result<(f64, Vec<f64>), crate::lbfgs::Error> {
        let err = |m: &str| crate::lbfgs::Error(m.to_string());
        if p[0] > safelog || p[1] > safelog {
            return Err(err("max likelihood parameters outside of math domain"));
        }
        let (alpha, eta) = (p[0].exp(), p[1].exp());
        let (mut f, mut g0, mut g1) = (0.0, 0.0, 0.0);
        for (di, pi) in d.iter().zip(psi) {
            let pm = (di * alpha + eta) / 2.0;
            let b = ESCALATE / pm;
            let arg = b * (pi + pm);
            let argneg = -b * (pi - pm);
            if arg.abs() > safelog || argneg.abs() > safelog {
                return Err(err("max likelihood exp argument outside of math domain"));
            }
            let fx = (0.5 / pm) / (1.0 + arg.exp()) * expnu;
            let gx = 1.0 / (1.0 + argneg.exp()) * expnu;
            f -= (fx * gx).ln();
            let dpm0 = 0.5 * di * alpha;
            let dpm1 = 0.5 * eta;
            if pm > 1e100 || dpm0 > 1e100 {
                return Err(err("Model has diverged, cannot continue"));
            }
            let exp_b = arg.exp();
            let exp_bneg = argneg.exp();
            if exp_b > 1e100 || exp_bneg > 1e100 {
                return Err(err("Model has diverged, cannot continue"));
            }
            let spos = 1.0 + exp_b;
            let sneg = 1.0 + exp_bneg;
            let db0 = (-ESCALATE / (pm * pm)) * dpm0;
            let db1 = (-ESCALATE / (pm * pm)) * dpm1;
            let dspos0 = exp_b * ((pi + pm) * db0 + b * dpm0);
            let dspos1 = exp_b * ((pi + pm) * db1 + b * dpm1);
            let dsneg0 = exp_bneg * ((-pi + pm) * db0 + b * dpm0);
            let dsneg1 = exp_bneg * ((-pi + pm) * db1 + b * dpm1);
            let dg0 = -expnu * sneg.powi(-2) * dsneg0;
            let dg1 = -expnu * sneg.powi(-2) * dsneg1;
            let sfac = 2.0 * pm * spos;
            let df0 = -expnu * sfac.powi(-2) * 2.0 * (pm * dspos0 + spos * dpm0);
            let df1 = -expnu * sfac.powi(-2) * 2.0 * (pm * dspos1 + spos * dpm1);
            let fx2 = (0.5 / pm) / spos * expnu;
            let gx2 = (1.0 / sneg) * expnu;
            let prob = fx2 * gx2;
            g0 -= (fx2 * dg0 + gx2 * df0) / prob;
            g1 -= (fx2 * dg1 + gx2 * df1) / prob;
        }
        Ok((f, vec![g0, g1]))
    };
    let cfg = crate::lbfgs::Settings {
        gtol: 0.1,
        termination: crate::lbfgs::Termination::Drop {
            n_test_points: 5,
            max_drop_eps: 1e-5,
            iteration_coefficient: 2.0,
        },
        max_iterations: Some(100),
        max_calls: Some(200),
        ignore_step_at_lower_bound: true,
        ..Default::default()
    };
    let x = crate::lbfgs::minimize(&[(2.0 / deff).ln(), eta.ln()], fg, &cfg).map_err(|e| e.0)?;
    let (alpha, eta) = (x[0].exp(), x[1].exp());
    if !(alpha.is_finite() && eta.is_finite() && alpha > 0.0 && eta > 0.0) {
        return Err("mosaicity model has diverged".into());
    }
    Ok((alpha, eta))
}

/// `NaveParameters.ewald_proximal_volume`, from the ML (unexpanded) parameters.
pub fn ewald_proximal_volume(
    wavelength: f64,
    full_mosaicity_rad: f64,
    domain_size_ang: f64,
) -> f64 {
    let r_l = 1.0 / wavelength;
    let tt = 2.0 * (wavelength / (2.0 * EWALD_PROXIMITY_RESOLUTION_CUTOFF)).asin();
    let part = std::f64::consts::PI * (2.0 / 3.0) * (1.0 - tt.cos());
    let ewald = part * r_l.powi(3);
    let r_prime = r_l + 1.0 / domain_size_ang;
    let domain = part * r_prime.powi(3);
    let n_terms = 100;
    let mut sum = 0.0;
    for x in 0..n_terms {
        let phi = (x as f64 / n_terms as f64) * tt;
        let integral =
            (r_prime + full_mosaicity_rad * r_l * phi.sin() / 2.0).powi(3) - r_prime.powi(3);
        sum += integral * phi.sin() * (tt / n_terms as f64);
    }
    (domain - ewald) + (2.0 / 3.0) * std::f64::consts::PI * sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sauter_poon_rejects_the_tail() {
        // 60 Rayleigh-like residuals (σ = 0.03 mm) and 5 gross outliers.
        let mut dr: Vec<f64> = (1..=60)
            .map(|i| {
                let u = i as f64 / 61.0;
                0.03 * (-2.0 * (1.0 - u).ln()).sqrt()
            })
            .collect();
        dr.extend([0.5, 0.6, 0.8, 0.9, 0.7]);
        let ok = sauter_poon(&dr).unwrap();
        assert!(ok[..55].iter().all(|v| *v));
        assert!(ok[60..].iter().all(|v| !*v), "{ok:?}");
        assert!(sauter_poon(&dr[..9]).is_none());
    }

    #[test]
    fn nave_fits_an_envelope() {
        // ΔΨ uniformly inside ±(d/D + η)/2 with D = 5000 Å, η = 0.004 rad.
        let n = 80;
        let d: Vec<f64> = (0..n).map(|i| 2.0 + 10.0 * i as f64 / n as f64).collect();
        let psi: Vec<f64> = (0..n)
            .map(|i| {
                let env = (d[i] * 2.0 / 5000.0 + 0.004) / 2.0;
                env * (((i * 37) % 19) as f64 / 9.0 - 1.0) * 0.95
            })
            .collect();
        let tt: Vec<f64> = d
            .iter()
            .map(|d| (2.0 * (1.0 / (2.0 * d)).asin()).to_degrees())
            .collect();
        let r = nave(&psi, &d, &tt, 51f64.powi(3), 1.0).unwrap();
        assert!(r.accepted.iter().filter(|v| **v).count() > 70);
        assert!(
            r.full_mosaicity_rad > 0.001 && r.full_mosaicity_rad < 0.01,
            "{r:?}"
        );
    }
}

#[cfg(test)]
mod rstbx_tests {
    /// Residuals (mm) from albion image 328, where rstbx's fit gives σ = 0.111158 and
    /// keeps 41 of 50 (a least-squares σ of 0.1124 would keep 46).
    #[test]
    fn matches_rstbx_on_albion_328() {
        let dr: Vec<f64> = [
            0.020, 0.043, 0.054, 0.055, 0.055, 0.061, 0.071, 0.072, 0.073, 0.076, 0.076, 0.078,
            0.078, 0.080, 0.083, 0.086, 0.090, 0.100, 0.103, 0.109, 0.115, 0.119, 0.124, 0.152,
            0.154, 0.165, 0.167, 0.169, 0.170, 0.171, 0.185, 0.187, 0.193, 0.196, 0.197, 0.199,
            0.203, 0.222, 0.231, 0.236, 0.242, 0.260, 0.283, 0.284, 0.294, 0.303, 0.308, 0.365,
            0.412, 0.502,
        ]
        .iter()
        .enumerate()
        .map(|(i, d)| d + 1e-7 * i as f64)
        .collect();
        let n = dr.len();
        let x: Vec<f64> = (0..n).map(|i| i as f64 / n as f64).collect();
        let sigma = super::fit_rayleigh(&dr[..20], &x[..20]).unwrap();
        assert!((sigma - 0.111158).abs() < 1e-5, "{sigma}");
        let ok = super::sauter_poon(&dr).unwrap();
        assert_eq!(ok.iter().filter(|v| **v).count(), 41);
    }
}
