//! Distributions the integrator needs: χ² quantiles (boost's, by bisection on the
//! closed-form CDFs for 2 and 3 degrees of freedom), and the Poisson PDF and CDF as
//! scitbx `glmtbx::poisson` defines them.

/// `erf(3/√2)`: the probability within 3σ of a normal mean (DIALS `FULL_PARTIALITY`).
pub const FULL_PARTIALITY: f64 = 0.997_300_203_936_739_8;

/// The χ² CDF for `k` = 2 or 3 degrees of freedom.
pub fn chisq_cdf(k: u32, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    match k {
        2 => -(-x / 2.0).exp_m1(),
        3 => {
            libm::erf((x / 2.0).sqrt()) - (2.0 * x / std::f64::consts::PI).sqrt() * (-x / 2.0).exp()
        }
        _ => panic!("chisq_cdf: {k} degrees of freedom"),
    }
}

/// The χ² quantile for `k` = 2 or 3 degrees of freedom, `0 ≤ p < 1`.
pub fn chisq_quantile(k: u32, p: f64) -> f64 {
    assert!((0.0..1.0).contains(&p), "chisq_quantile: p = {p}");
    if k == 2 {
        return -2.0 * (-p).ln_1p();
    }
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    while chisq_cdf(k, hi) < p {
        hi *= 2.0;
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if chisq_cdf(k, mid) < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// `P(Y = value)` for a Poisson mean (scitbx `glmtbx::poisson::pdf`).
pub fn poisson_pdf(mean: f64, value: f64) -> f64 {
    if mean == 0.0 {
        0.0
    } else if value == 0.0 {
        (-mean).exp()
    } else if value < 0.0 {
        0.0
    } else {
        (value * mean.ln() - mean - libm::lgamma(value + 1.0)).exp()
    }
}

/// `P(Y ≤ value)` for a Poisson mean (scitbx `glmtbx::poisson::cdf`: boost's
/// `gamma_q(floor(value + 1), mean)`).
pub fn poisson_cdf(mean: f64, value: f64) -> f64 {
    if mean == 0.0 {
        0.0
    } else if value == 0.0 {
        (-mean).exp()
    } else if value < 0.0 {
        0.0
    } else {
        let n = (value + 1.0).floor();
        if n > DIRECT_SUM_LIMIT {
            return gamma_q(n, mean);
        }
        // Q(n, x) = e^-x Σ_{k<n} x^k / k! for integer n.
        let ln_x = mean.ln();
        (0..n as u64)
            .map(|k| {
                let k = k as f64;
                (k * ln_x - mean - libm::lgamma(k + 1.0)).exp()
            })
            .sum::<f64>()
            .min(1.0)
    }
}

/// Above this many terms, [`poisson_cdf`] switches from the direct sum,
/// whose cost grows with the count, to [`gamma_q`]. A background fit that
/// runs away to a huge mean must stay cheap until it reports divergence.
const DIRECT_SUM_LIMIT: f64 = 1024.0;

/// The regularised upper incomplete gamma `Q(a, x)` in O(1) iterations:
/// the series for `P` below `x = a + 1`, Lentz's continued fraction above.
fn gamma_q(a: f64, x: f64) -> f64 {
    const EPS: f64 = 1e-16;
    const TINY: f64 = 1e-300;
    let ln_front = a * x.ln() - x - libm::lgamma(a);
    if x < a + 1.0 {
        let (mut ap, mut del) = (a, 1.0 / a);
        let mut sum = del;
        for _ in 0..10_000 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() < sum.abs() * EPS {
                break;
            }
        }
        (1.0 - sum * ln_front.exp()).clamp(0.0, 1.0)
    } else {
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / TINY;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..10_000 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < TINY {
                d = TINY;
            }
            c = b + an / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < EPS {
                break;
            }
        }
        (ln_front.exp() * h).clamp(0.0, 1.0)
    }
}

/// The MCD consistency factor for `p = 2` (DIALS `mcd_consistency(df, alpha)`).
pub fn mcd_consistency_2d(alpha: f64) -> f64 {
    let q = chisq_quantile(2, alpha);
    // The gamma(2) CDF at q/2.
    let x = q / 2.0;
    let cdf = 1.0 - (-x).exp() * (1.0 + x);
    alpha / cdf
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gamma_q_matches_direct_sum() {
        // Both sides of x = a + 1, at the switch-over size.
        for (n, mu) in [
            (1025.0, 900.0),
            (1025.0, 1025.0),
            (1025.0, 1100.0),
            (2000.0, 1990.0),
        ] {
            let ln_x = f64::ln(mu);
            let direct: f64 = (0..n as u64)
                .map(|k| {
                    let k = k as f64;
                    (k * ln_x - mu - libm::lgamma(k + 1.0)).exp()
                })
                .sum();
            let q = gamma_q(n, mu);
            assert!(
                (q - direct.min(1.0)).abs() < 1e-11,
                "{n} {mu}: {q} {direct}"
            );
        }
        // A runaway mean returns at once.
        assert!(poisson_cdf(1e15, 1e15).is_finite());
    }

    #[test]
    fn quantiles() {
        // boost::math::quantile(chi_squared(k), p), from DIALS.
        assert!((chisq_quantile(2, 0.975) - 7.377_758_908_227_871).abs() < 1e-12);
        let q3 = chisq_quantile(3, FULL_PARTIALITY);
        assert!((chisq_cdf(3, q3) - FULL_PARTIALITY).abs() < 1e-14, "{q3}");
        assert!((q3 - 14.156_413_609_126_673).abs() < 1e-9, "{q3}");
        assert!((FULL_PARTIALITY - libm::erf(3.0 / 2f64.sqrt())).abs() < 1e-16);
    }

    #[test]
    fn poisson() {
        let mu = 3.7;
        let total: f64 = (0..60).map(|k| poisson_pdf(mu, f64::from(k))).sum();
        assert!((total - 1.0).abs() < 1e-12);
        let c: f64 = (0..=4).map(|k| poisson_pdf(mu, f64::from(k))).sum();
        assert!((poisson_cdf(mu, 4.0) - c).abs() < 1e-14);
    }
}
