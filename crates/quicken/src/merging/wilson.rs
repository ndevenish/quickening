//! The Wilson B factor of table 1: mmtbx's maximum-likelihood isotropic Wilson
//! scaling (`mmtbx.scaling.absolute_scaling.ml_iso_absolute_scaling`), as
//! `dials.merge` reports it (`show_wilson_scaling_analysis`, `n_residues=200`).
//!
//! DIALS runs xtriage's `wilson_scaling` on the merged intensities (anomalous with
//! `anomalous=True`) and reports its `iso_b_wilson`. That is the isotropic fit alone;
//! the rest of `wilson_scaling` (anisotropic scaling, outliers, ice rings) only
//! prints. The fit, as mmtbx does it:
//!
//! - Intensities become amplitudes by cctbx's `f_sq_as_f` (`xtal_3_7`):
//!   `F = √I` for `I > 0`, else 0; `σF = σI / (F + √(σI + F²))`, or 0 where both are
//!   below 1e-6.
//! - Only `0.008 < d*² < 0.69` (d from 11.2 to 1.2 Å, `resolution_filter`, then the
//!   strict limits in the likelihood) and `F > 0` are used.
//! - The expected intensity of a protein of `n_residues · |G|` residues (|G| the
//!   space group's order, `order_z`): Σ f² over 8 H, 5 C, 1.5 N and 1.2 O per residue
//!   (Waasmaier–Kirfel form factors, `wk1995`), times `1 + γ(d*²)`, Zwart & Lamzin's
//!   (2004) Chebyshev series for the protein Wilson plot's wiggles, times ε.
//! - The negative log-likelihood of the scale `k = exp(−p) · exp(B d*² / 4)` against
//!   the acentric (Rice/Wilson) or centric distributions, with σF added in quadrature
//!   (`wilson_single_nll`), and its gradient (`wilson_single_nll_gradient`, which uses
//!   a slightly different `C`: as mmtbx), minimised by scitbx's L-BFGS from
//!   `(p, B) = (0, 50)` with its defaults (`max_iterations` 10⁶).
//!
//! DIALS reports no Wilson B in a centric space group (it skips the analysis), and
//! none when nothing is left to fit: there mmtbx fails (`'ml_iso_absolute_scaling'
//! object has no attribute 'scat_info'`) and DIALS logs the error.

use quicken_index::lbfgs::{self, Settings};
use quicken_index::symmetry::SpaceGroup;

use super::cell::Cell;
use super::state::Merged;
use super::statistics::is_centric;

/// `mmtbx::scaling::d_star_sq_low_limit` and `_high_limit`.
const D_STAR_SQ_LOW: f64 = 0.008;
const D_STAR_SQ_HIGH: f64 = 0.690;

/// `wk1995` Gaussians `(a, b, c)` of H (cctbx's added entry), C, N and O, and the
/// atoms per residue `scattering_information` gives a protein.
#[rustfmt::skip]
const PROTEIN: [([f64; 5], [f64; 5], f64, f64); 4] = [
    ([-0.117103661459, 0.00934859438867, 0.270068598623, 0.284341399492, 0.552871721265],
     [3.05984661463, 0.746557743911, 3.29178616951, 32.6456509125, 11.5463566492], 0.0, 8.0),
    ([2.657506, 1.078079, 1.490909, -4.241070, 0.713791],
     [14.780758, 0.776775, 42.086842, -0.000294, 0.239535], 4.297983, 5.0),
    ([11.893780, 3.277479, 1.858092, 0.858927, 0.912985],
     [0.000158, 10.232723, 30.344690, 0.656065, 0.217287], -11.804902, 1.5),
    ([2.960427, 2.508818, 0.637853, 0.722838, 1.142756],
     [14.182259, 5.936858, 0.112726, 34.958481, 0.390240], 0.027014, 1.2),
];

/// `gamma_protein`'s Chebyshev coefficients (45 terms on 0.008 ≤ d*² ≤ 0.69),
/// digit for digit as mmtbx has them.
#[rustfmt::skip]
#[allow(clippy::excessive_precision)]
const GAMMA_PROTEIN: [f64; 45] = [
    -0.24994838652402987, 0.15287426147680838, 0.068108692925184011, 0.15780196907582875,
    -0.07811375753346686, 0.043211175909300889, -0.043407219965134192, 0.024613271516995903,
    0.0035146404613345932, -0.064118486637211411, 0.10521875419321854, -0.10153928782775833,
    0.0335706778430487, -0.0066629477818811282, -0.0058221659481290031, 0.0136026246654981,
    -0.013385834361135244, 0.022526368996167032, -0.019843844247892727, 0.018128145323325774,
    -0.0091740188657759101, 0.0068283902389141915, -0.0060880807366142566, 0.0004002124110802677,
    -0.00065686973991185187, -0.0039358839200389316, 0.0056185833386634149, -0.0075257168326962913,
    -0.0015215201587884459, -0.0036383549957990221, -0.0064289154284325831, 0.0059080442658917334,
    -0.0089851215734611887, 0.0036488156067441039, -0.0047375008148055706, -0.00090999496111171302,
    0.00096986728652170276, -0.0051006830761911011, 0.0046838536228956777, -0.0031683076118337885,
    0.0037866523617167236, 0.0015810274077361975, 0.0011030841357086191, 0.0015715596895281762,
    -0.0041354783162507788,
];

/// A Gaussian sum at d*² (`gaussian::sum::at_x_sq(d*² / 4)`).
fn form_factor(a: &[f64; 5], b: &[f64; 5], c: f64, d_star_sq: f64) -> f64 {
    let x = d_star_sq / 4.0;
    let mut result = c;
    for i in 0..5 {
        result += a[i] * (-b[i] * x).exp();
    }
    result
}

/// scitbx's `chebyshev_base::cheb_base_f` on `[low, high]`.
fn chebyshev(coefs: &[f64], low: f64, high: f64, x_in: f64) -> f64 {
    let x = (x_in - (low + high) * 0.5) / (0.5 * (high - low));
    let x2 = 2.0 * x;
    let (mut d, mut dd) = (0.0, 0.0);
    for c in coefs[1..].iter().rev() {
        let sv = d;
        d = x2 * d - dd + c;
        dd = sv;
    }
    x * d - dd + 0.5 * coefs[0]
}

/// `gamma_protein(d*²).gamma`, with d*² clamped to the series' range.
fn gamma_protein(d_star_sq: f64) -> f64 {
    let x = d_star_sq.clamp(D_STAR_SQ_LOW, D_STAR_SQ_HIGH);
    chebyshev(&GAMMA_PROTEIN, D_STAR_SQ_LOW, D_STAR_SQ_HIGH, x)
}

/// The reflections the fit uses.
#[derive(Debug, Clone, Default)]
struct Data {
    d_star_sq: Vec<f64>,
    f: Vec<f64>,
    sigma: Vec<f64>,
    epsilon: Vec<f64>,
    sigma_sq: Vec<f64>,
    gamma: Vec<f64>,
    centric: Vec<bool>,
}

/// `wilson_single_nll` (transformed scale).
#[allow(clippy::too_many_arguments)]
fn single_nll(
    d_star_sq: f64,
    f_obs: f64,
    sigma_f_obs: f64,
    epsilon: f64,
    sig_sq: f64,
    gamma: f64,
    centric: bool,
    p_scale: f64,
    b_wilson: f64,
) -> f64 {
    let scale = (-p_scale.clamp(-200.0, 200.0)).exp();
    let gamma_mult = 1.0 + gamma;
    let k = (scale * (b_wilson * d_star_sq / 4.0).exp()).max(1e-8);
    let c = (sig_sq * gamma_mult * epsilon + k * k * sigma_f_obs * sigma_f_obs).max(1e-8);
    if !centric {
        return -(2.0f64.ln()) - k.ln() - f_obs.max(1e-12).ln()
            + c.ln()
            + k * k * f_obs * f_obs / c;
    }
    0.5 * std::f64::consts::PI.ln() + 0.5 * c.ln() + k * k * f_obs * f_obs / (2.0 * c)
}

/// `wilson_single_nll_gradient`.
#[allow(clippy::too_many_arguments)]
fn single_gradient(
    d_star_sq: f64,
    f_obs: f64,
    sigma_f_obs: f64,
    epsilon: f64,
    sig_sq: f64,
    gamma: f64,
    centric: bool,
    p_scale: f64,
    b_wilson: f64,
) -> [f64; 2] {
    const EXP_ARG_MAX: f64 = 100.0;
    let kp = (-p_scale).min(EXP_ARG_MAX).exp();
    let sigp = epsilon * sig_sq * (1.0 + gamma);
    let sigd = sigma_f_obs * sigma_f_obs;
    let i_obs = f_obs * f_obs;
    let arg = (b_wilson * d_star_sq).min(EXP_ARG_MAX);
    let e2 = (arg / 2.0).exp();
    let e1 = arg.exp();
    let c = kp * kp * sigd * e2 + sigp;
    let cs = 1.0 / c;
    let cs2 = cs * cs;
    let (grad_scale, grad_b) = if centric {
        (
            -e1 * kp * kp * kp * i_obs * sigd * cs2 + e2 * kp * i_obs * cs + e2 * kp * sigd * cs,
            -e1 * i_obs * d_star_sq * kp * kp * kp * kp * sigd / 4. * cs2
                + e2 * i_obs * d_star_sq * kp * kp / 4. * cs
                + e2 * d_star_sq * kp * kp * sigd / 4.0 * cs,
        )
    } else if kp > 1e-9 {
        (
            -1.0 / kp - 2.0 * e1 * i_obs * kp * kp * kp * sigd * cs2
                + 2.0 * e2 * i_obs * kp * cs
                + 2.0 * e2 * kp * sigd * cs,
            -d_star_sq / 4.0 - e1 * i_obs * d_star_sq * kp * kp * kp * kp * sigd / 2.0 * cs2
                + e2 * i_obs * d_star_sq * kp * kp / 2.0 * cs
                + e2 * d_star_sq * kp * kp * sigd / 2.0 * cs,
        )
    } else {
        (0.0, 0.0)
    };
    [-grad_scale * kp, grad_b]
}

impl Data {
    fn functional_and_gradient(&self, x: &[f64]) -> (f64, Vec<f64>) {
        let (mut f, mut g) = (0.0, [0.0; 2]);
        for i in 0..self.f.len() {
            let q = self.d_star_sq[i];
            if !(q > D_STAR_SQ_LOW && q < D_STAR_SQ_HIGH) {
                continue;
            }
            let args = (
                q,
                self.f[i],
                self.sigma[i],
                self.epsilon[i],
                self.sigma_sq[i],
                self.gamma[i],
                self.centric[i],
            );
            f += single_nll(
                args.0, args.1, args.2, args.3, args.4, args.5, args.6, x[0], x[1],
            );
            let gi = single_gradient(
                args.0, args.1, args.2, args.3, args.4, args.5, args.6, x[0], x[1],
            );
            g[0] += gi[0];
            g[1] += gi[1];
        }
        (f, g.to_vec())
    }
}

/// cctbx's epsilon: the rotations of the group's representative operations
/// that leave `h` unchanged (or, in a centric group, negate it).
fn epsilon(h: [i32; 3], smx: &[[[i32; 3]; 3]], centric: bool) -> f64 {
    let mut n = 0;
    for r in smx {
        let hr: [i32; 3] = [0, 1, 2].map(|j| (0..3).map(|k| h[k] * r[k][j]).sum());
        if hr == h || (centric && hr == h.map(|v| -v)) {
            n += 1;
        }
    }
    f64::from(n)
}

/// The Wilson B of `merged` (intensities, normal or with Friedel mates
/// apart), or `None` where DIALS reports none, with the reason.
pub fn wilson_b(
    merged: &Merged,
    cell: &Cell,
    group: &SpaceGroup,
    n_residues: i64,
) -> Result<f64, String> {
    if group.is_centric() {
        return Err("centric space group: no Wilson analysis".into());
    }
    // miller.resolution_filter(d_max = 1/√0.008, d_min = 1/√0.69).
    let (d_max, d_min) = (1.0 / D_STAR_SQ_LOW.sqrt(), 1.0 / D_STAR_SQ_HIGH.sqrt());
    let smx = group.cctbx_smx_rotations()?;
    let centric_group = group.is_centric();
    let n_res = (n_residues * group.ops.len() as i64) as f64;
    let mut data = Data::default();
    for (i, &h) in merged.hkl.iter().enumerate() {
        let q = cell.d_star_sq(h);
        let d_star = q.sqrt();
        if !(d_star >= 1.0 / d_max && d_star <= 1.0 / d_min) {
            continue;
        }
        // f_sq_as_f (xtal_3_7), tolerance 1e-6.
        let (i_obs, sigma_i) = (merged.intensity[i], merged.sigma[i]);
        let f = if i_obs > 0.0 { i_obs.sqrt() } else { 0.0 };
        if f <= 0.0 {
            continue;
        }
        let sigma = if (f < 1e-6 && sigma_i < 1e-6) || sigma_i < 0.0 {
            0.0
        } else {
            sigma_i / (f + (sigma_i + f * f).sqrt())
        };
        data.d_star_sq.push(q);
        data.f.push(f);
        data.sigma.push(sigma);
        data.epsilon.push(epsilon(h, &smx, centric_group));
        data.centric.push(is_centric(group, h));
    }
    if data.f.is_empty() {
        return Err(
            "'ml_iso_absolute_scaling' object has no attribute 'scat_info' (no reflections \
             between 11.2 and 1.2 Å with I > 0)"
                .into(),
        );
    }
    for &q in &data.d_star_sq {
        let mut sigma_sq = 0.0;
        for (a, b, c, per_residue) in &PROTEIN {
            let f0 = form_factor(a, b, *c, q);
            sigma_sq += f0 * f0 * (per_residue * n_res);
        }
        data.sigma_sq.push(sigma_sq);
        data.gamma.push(gamma_protein(q));
    }
    let settings = Settings {
        max_iterations: Some(1_000_000),
        ..Settings::default()
    };
    let x = lbfgs::minimize(
        &[0.0, 50.0],
        |x| Ok(data.functional_and_gradient(x)),
        &settings,
    )
    .map_err(|e| format!("Wilson scaling: {e}"))?;
    Ok(x[1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gamma_and_form_factors() {
        // mmtbx: gamma_protein(flex.double([0.01, 0.1, 0.5])).gamma.
        let want = [
            -0.3462958281828356,
            -0.04298071180315294,
            -0.255281696316096,
        ];
        for (q, w) in [0.01, 0.1, 0.5].into_iter().zip(want) {
            assert!(
                (gamma_protein(q) - w).abs() < 1e-12,
                "{q}: {}",
                gamma_protein(q)
            );
        }
        // wk1995 at d*² = 0: f(0) ≈ Z.
        for ((a, b, c, _), z) in PROTEIN.iter().zip([1.0, 6.0, 7.0, 8.0]) {
            assert!((form_factor(a, b, *c, 0.0) - z).abs() < 0.01);
        }
    }

    #[test]
    fn recovers_a_wilson_b() {
        // Acentric reflections whose intensities follow the protein model
        // exactly at B = 20 (P 1, one residue per cell of 50 Å).
        let cell = Cell::new([50.0, 50.0, 50.0, 90.0, 90.0, 90.0]).unwrap();
        let group = SpaceGroup::from_name("P 1").unwrap();
        let mut merged = Merged::default();
        for h in 0..30 {
            for k in -30..30 {
                for l in -30..30 {
                    let hkl = [h, k, l];
                    let q = cell.d_star_sq(hkl);
                    if (h == 0 && (k < 0 || (k == 0 && l <= 0))) || q > 0.6 || q < 0.01 {
                        continue;
                    }
                    let sigma_sq: f64 = PROTEIN
                        .iter()
                        .map(|(a, b, c, n)| form_factor(a, b, *c, q).powi(2) * n * 200.0)
                        .sum();
                    let i = sigma_sq * (1.0 + gamma_protein(q)) * (-20.0 * q / 2.0).exp();
                    merged.hkl.push(hkl);
                    merged.intensity.push(i);
                    merged.sigma.push(1e-3 * i);
                    merged.n.push(1);
                }
            }
        }
        let b = wilson_b(&merged, &cell, &group, 200).unwrap();
        assert!((b - 20.0).abs() < 0.5, "{b}");
        let centric = SpaceGroup::from_name("P -1").unwrap();
        assert!(wilson_b(&merged, &cell, &centric, 200).is_err());
        let few = Merged {
            hkl: vec![[1, 0, 0]],
            intensity: vec![10.0],
            sigma: vec![1.0],
            n: vec![1],
        };
        assert!(wilson_b(&few, &cell, &group, 200).is_err());
    }
}

/// Acentric P1 scattering power per residue including the empirical
/// protein Wilson curve. The fitted intercept absorbs the residue count.
pub fn protein_expectation(q: f64) -> f64 {
    PROTEIN
        .iter()
        .map(|(a, b, c, n)| form_factor(a, b, *c, q).powi(2) * n)
        .sum::<f64>()
        * (1. + gamma_protein(q))
}
