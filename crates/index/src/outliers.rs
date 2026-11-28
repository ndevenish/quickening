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
    let sigma = fit_rayleigh(&sorted[..limit], &x[..limit]);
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

/// σ of the Rayleigh CDF `1 − exp(−x²/2σ²)` best fitting `(x, y)` in least squares,
/// starting from rstbx's estimate (the median).
fn fit_rayleigh(xs: &[f64], ys: &[f64]) -> f64 {
    let cost = |s: f64| -> f64 {
        xs.iter()
            .zip(ys)
            .map(|(x, y)| (1.0 - (-x * x / (2.0 * s * s)).exp() - y).powi(2))
            .sum()
    };
    let s0 = xs[xs.len() / 2].max(1e-6);
    // Golden-section search over ln σ in [σ₀/20, 20σ₀].
    let (mut a, mut b) = ((s0 / 20.0).ln(), (s0 * 20.0).ln());
    let g = (5f64.sqrt() - 1.0) / 2.0;
    let mut c = b - g * (b - a);
    let mut d = a + g * (b - a);
    for _ in 0..100 {
        if cost(c.exp()) < cost(d.exp()) {
            b = d;
        } else {
            a = c;
        }
        c = b - g * (b - a);
        d = a + g * (b - a);
    }
    ((a + b) / 2.0).exp()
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
/// `(α = 2/D_eff, η)` for the ΔΨ envelope `±(dα + η)/2`, by Nelder–Mead over
/// `(ln α, ln η)` (rstbx uses L-BFGS on the same function).
fn ml_fit(d: &[f64], psi: &[f64], eta: f64, deff: f64) -> Result<(f64, f64), String> {
    const ESCALATE: f64 = 10.0;
    let ln_norm = (1.0 + ESCALATE.exp()).ln();
    let softplus = |z: f64| if z > 30.0 { z } else { z.exp().ln_1p() };
    let f = |x: [f64; 2]| -> f64 {
        let (alpha, eta) = (x[0].exp(), x[1].exp());
        let mut s = 0.0;
        for (di, pi) in d.iter().zip(psi) {
            let pm = (di * alpha + eta) / 2.0;
            let b = ESCALATE / pm;
            // −ln[(0.5/pm)/(1 + e^{B(ψ+pm)}) · (1+e^ν) · 1/(1 + e^{−B(ψ−pm)}) · (1+e^ν)]
            s += -(0.5 / pm).ln() + softplus(b * (pi + pm)) - ln_norm + softplus(-b * (pi - pm))
                - ln_norm;
        }
        if s.is_finite() { s } else { f64::INFINITY }
    };
    let x0 = [(2.0 / deff).ln(), eta.ln()];
    let x = nelder_mead(f, x0, 0.5, 400);
    let (alpha, eta) = (x[0].exp(), x[1].exp());
    if !(alpha.is_finite() && eta.is_finite() && alpha > 0.0 && eta > 0.0) {
        return Err("mosaicity model has diverged".into());
    }
    Ok((alpha, eta))
}

fn nelder_mead(f: impl Fn([f64; 2]) -> f64, x0: [f64; 2], step: f64, iters: usize) -> [f64; 2] {
    let mut s = [x0, [x0[0] + step, x0[1]], [x0[0], x0[1] + step]];
    let mut v = s.map(&f);
    for _ in 0..iters {
        let mut idx = [0, 1, 2];
        idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
        (s, v) = (idx.map(|i| s[i]), idx.map(|i| v[i]));
        if (v[2] - v[0]).abs() <= 1e-10 * (v[0].abs() + 1e-10) {
            break;
        }
        let c = [(s[0][0] + s[1][0]) / 2.0, (s[0][1] + s[1][1]) / 2.0];
        let at = |t: f64| [c[0] + t * (s[2][0] - c[0]), c[1] + t * (s[2][1] - c[1])];
        let r = at(-1.0);
        let fr = f(r);
        if fr < v[0] {
            let e = at(-2.0);
            let fe = f(e);
            (s[2], v[2]) = if fe < fr { (e, fe) } else { (r, fr) };
        } else if fr < v[1] {
            (s[2], v[2]) = (r, fr);
        } else {
            let k = if fr < v[2] { at(-0.5) } else { at(0.5) };
            let fk = f(k);
            if fk < v[2].min(fr) {
                (s[2], v[2]) = (k, fk);
            } else {
                for i in 1..3 {
                    s[i] = [(s[0][0] + s[i][0]) / 2.0, (s[0][1] + s[i][1]) / 2.0];
                    v[i] = f(s[i]);
                }
            }
        }
    }
    let best = (0..3).min_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap_or(0);
    s[best]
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
