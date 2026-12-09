//! The CC½ resolution estimate, as `dials.merge` makes it
//! (`dials.util.resolution_analysis.resolution_cc_half(limit=0.3)` with its
//! default `tanh_fit` and `cc_half_method="half_dataset"`), and the rule for
//! the cut statistics (`dials.algorithms.merging.merge.merge_scaled_array`).
//!
//! - **Inputs**: per shell, from the highest resolution down (DIALS reverses
//!   the bins), x = d*² of the shell's `d_min` (cctbx's `1/d²`), y = CC½ and
//!   the CC½ pairs n (`cc_one_half_n_refl`).
//! - **Fit**: y = ½(1 − tanh((x − s₀)/r)) by `scipy.optimize.curve_fit`
//!   from (r, s₀) = (0.2, 0.4), σᵢ = 1/√(nᵢ − 3) for nᵢ > 4, else 100:
//!   MINPACK's `lmdif` at scipy's defaults ([`super::minpack`]), whose
//!   iterates this follows, since DIALS' result is 1e-7 to 1e-5 from the
//!   converged optimum, with numpy's `tanh` ([`super::numpy_tanh`]): the
//!   forward-difference Jacobian magnifies a last-bit difference in the
//!   residuals to 1e-8 in the step. The fit fails (DIALS' `RuntimeError`) with fewer than
//!   three shells of more than 3 pairs, or when MINPACK ends with a code
//!   other than 1 to 4.
//! - **Limit**: if every shell's CC½ is above the limit, the highest
//!   resolution shell's `d_min`. Otherwise the d where the fitted curve
//!   crosses the limit, by linear interpolation between the shells; none if
//!   the fitted values do not reach it.
//! - **Cut statistics** at the limit when it lies more than 0.005 Å inside
//!   the data's last shell (`d_min − last shell d_min > 0.005`); with a
//!   `d_min` given, that limit instead of a fit (it never lies inside the
//!   data, so no cut follows).

use super::minpack::{self, Settings};
use super::numpy_tanh;

/// DIALS' CC½ threshold (`resolution_cc_half(stats, limit=0.3)`).
pub const CC_HALF_LIMIT: f64 = 0.3;

/// How far inside the data, in Å, the limit must be for cut statistics.
pub const CUT_MARGIN: f64 = 0.005;

/// One resolution shell's input to the fit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shell {
    /// The shell's high-resolution limit.
    pub d_min: f64,
    /// Its CC½.
    pub cc_one_half: f64,
    /// Its CC½ pairs.
    pub n_refl: u64,
}

/// A CC½ fit (DIALS' `ResolutionResult`), from the highest resolution shell.
#[derive(Debug, Clone, PartialEq)]
pub struct Fit {
    pub d_star_sq: Vec<f64>,
    pub y_obs: Vec<f64>,
    pub y_fit: Vec<f64>,
    /// The fitted (r, s₀).
    pub params: [f64; 2],
    /// MINPACK's termination code and function evaluations.
    pub info: i32,
    pub nfev: usize,
    /// The estimated limit, if the fit reaches it.
    pub d_min: Option<f64>,
}

/// cctbx's `uctbx.d_as_d_star_sq`.
fn d_as_d_star_sq(d: f64) -> f64 {
    if d == 0.0 { -1.0 } else { 1.0 / (d * d) }
}

/// `tanh_cchalf`: ½(1 − tanh((x − s₀)/r)), with numpy's `tanh`.
#[inline]
fn tanh_cc_half(x: f64, r: f64, s0: f64) -> f64 {
    let xprime = (x - s0) / r;
    0.5 * (1.0 - numpy_tanh::tanh(xprime))
}

/// The CC½ resolution estimate at `limit`, from the shells in iotbx's order
/// (lowest resolution first). `Err` where DIALS' fit raises.
pub fn resolution_cc_half(shells: &[Shell], limit: f64) -> Result<Fit, String> {
    // resolution_fit_from_merging_stats: everything reversed.
    let y_obs: Vec<f64> = shells.iter().rev().map(|s| s.cc_one_half).collect();
    let n_obs: Vec<f64> = shells.iter().rev().map(|s| s.n_refl as f64).collect();
    let d_star_sq: Vec<f64> = shells
        .iter()
        .rev()
        .map(|s| d_as_d_star_sq(s.d_min))
        .collect();
    let (params, info, nfev) = tanh_fit(&d_star_sq, &y_obs, &n_obs)?;
    let y_fit: Vec<f64> = d_star_sq
        .iter()
        .map(|&x| tanh_cc_half(x, params[0], params[1]))
        .collect();
    let d_min = if y_obs.iter().copied().fold(f64::INFINITY, f64::min) > limit {
        let max = d_star_sq.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        Some(1.0 / max.sqrt())
    } else {
        interpolate_value(&d_star_sq, &y_fit, limit).map(|v| 1.0 / v.sqrt())
    };
    Ok(Fit {
        d_star_sq,
        y_obs,
        y_fit,
        params,
        info,
        nfev,
        d_min,
    })
}

/// `tanh_fit`: (r, s₀), MINPACK's code and evaluations.
fn tanh_fit(x: &[f64], y: &[f64], n_obs: &[f64]) -> Result<([f64; 2], i32, usize), String> {
    if n_obs.iter().filter(|&&n| n > 3.0).count() < 3 {
        return Err("Not enough reflections for fitting".into());
    }
    // curve_fit's transform = 1/σ, applied as transform × (f − y).
    let transform: Vec<f64> = n_obs
        .iter()
        .map(|&n| {
            let sigma = if n > 4.0 {
                1.0 / (n - 3.0).sqrt()
            } else {
                100.0
            };
            1.0 / sigma
        })
        .collect();
    let fit = minpack::lmdif(
        |p, f| {
            for i in 0..x.len() {
                f[i] = transform[i] * (tanh_cc_half(x[i], p[0], p[1]) - y[i]);
            }
        },
        x.len(),
        &[0.2, 0.4],
        Settings::default(),
    );
    if !(1..=4).contains(&fit.info) {
        return Err(format!(
            "Optimal parameters not found (MINPACK info {})",
            fit.info
        ));
    }
    Ok(([fit.x[0], fit.x[1]], fit.info, fit.nfev))
}

/// `interpolate_value`: x where y crosses t, linearly between the points;
/// none if t is outside y's range (DIALS logs and returns no limit) or no
/// pair of points strictly straddles it (DIALS would then fail on `None`).
fn interpolate_value(x: &[f64], y: &[f64], t: f64) -> Option<f64> {
    let max = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let min = y.iter().copied().fold(f64::INFINITY, f64::min);
    if t > max || t < min {
        return None;
    }
    (1..x.len()).find_map(|j| {
        let (x0, y0, x1, y1) = (x[j - 1], y[j - 1], x[j], y[j]);
        ((y0 - t) * (y1 - t) < 0.0).then(|| x0 + (t - y0) * (x1 - x0) / (y1 - y0))
    })
}

/// Whether DIALS computes cut statistics at `d_min`, given the data's last
/// shell's `d_min`.
pub fn cut_applies(d_min: f64, last_shell_d_min: f64) -> bool {
    d_min - last_shell_d_min > CUT_MARGIN
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shells(cc: &[f64], n: u64) -> Vec<Shell> {
        // Twenty shells from 10 Å to 1 Å in equal d*² steps.
        let (lo, hi) = (1.0 / 100.0, 1.0);
        cc.iter()
            .enumerate()
            .map(|(i, &c)| Shell {
                d_min: 1.0 / (lo + (hi - lo) * (i + 1) as f64 / cc.len() as f64).sqrt(),
                cc_one_half: c,
                n_refl: n,
            })
            .collect()
    }

    #[test]
    fn a_tanh_falling_through_the_limit_is_found() {
        // CC½ = ½(1 − tanh((d*² − 0.5)/0.1)), which is 0.3 at
        // d*² = 0.5 + 0.1 atanh(0.4).
        let d_star_sq: Vec<f64> = (1..=20).map(|i| 0.01 + 0.99 * i as f64 / 20.0).collect();
        let cc: Vec<f64> = d_star_sq
            .iter()
            .map(|&x| tanh_cc_half(x, 0.1, 0.5))
            .collect();
        let fit = resolution_cc_half(&shells(&cc, 1000), CC_HALF_LIMIT).unwrap();
        assert!((fit.params[0] - 0.1).abs() < 1e-6 && (fit.params[1] - 0.5).abs() < 1e-6);
        // The linear interpolation between shells, not the curve's own crossing.
        let want = interpolate_value(&fit.d_star_sq, &fit.y_fit, 0.3).unwrap();
        assert_eq!(fit.d_min, Some(1.0 / want.sqrt()));
        let exact = 1.0 / (0.5f64 + 0.1 * 0.4f64.atanh()).sqrt();
        assert!((fit.d_min.unwrap() - exact).abs() < 0.01, "{fit:?}");
    }

    #[test]
    fn every_shell_above_the_limit_gives_the_highest_resolution() {
        let fit = resolution_cc_half(&shells(&[0.9; 20], 1000), CC_HALF_LIMIT).unwrap();
        assert_eq!(fit.d_min, Some(1.0));
    }

    #[test]
    fn a_fit_that_never_reaches_the_limit_gives_none() {
        let fit = resolution_cc_half(&shells(&[0.1; 20], 1000), CC_HALF_LIMIT).unwrap();
        assert_eq!(fit.d_min, None);
    }

    #[test]
    fn too_few_pairs_fail_the_fit() {
        let mut s = shells(&[0.5; 20], 3);
        assert!(resolution_cc_half(&s, CC_HALF_LIMIT).is_err());
        s[0].n_refl = 4;
        s[1].n_refl = 4;
        assert!(resolution_cc_half(&s, CC_HALF_LIMIT).is_err());
        s[2].n_refl = 4;
        assert!(resolution_cc_half(&s, CC_HALF_LIMIT).is_ok());
    }

    #[test]
    fn the_cut_needs_the_margin() {
        assert!(cut_applies(2.5, 2.0));
        assert!(!cut_applies(2.004, 2.0));
        assert!(!cut_applies(1.9, 2.0));
    }
}
