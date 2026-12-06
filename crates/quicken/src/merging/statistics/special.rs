//! The distribution quantiles iotbx's merging statistics use, which scitbx
//! takes from Boost: the Student t quantile (the CC½ critical values) and the
//! normal quantile (the anomalous probability plot).
//!
//! Both are computed to near double precision, so they agree with Boost's to
//! rounding: the t quantile by Newton's method on the t tail probability (a
//! regularised incomplete beta function), the normal quantile by Wichura's
//! AS 241 (`PPND16`, relative accuracy about 1e-16).

use std::f64::consts::PI;

/// The `p` quantile of the standard normal distribution, `0 < p < 1`
/// (Wichura 1988, algorithm AS 241, `PPND16`).
#[expect(
    clippy::excessive_precision,
    reason = "AS 241's coefficients as published, digit for digit"
)]
pub fn normal_quantile(p: f64) -> f64 {
    const SPLIT1: f64 = 0.425;
    const SPLIT2: f64 = 5.0;
    const CONST1: f64 = 0.180625;
    const CONST2: f64 = 1.6;
    const A: [f64; 8] = [
        3.387_132_872_796_366_608,
        1.331_416_678_917_843_774_5e2,
        1.971_590_950_306_551_442_7e3,
        1.373_169_376_550_946_112_5e4,
        4.592_195_393_154_987_145_7e4,
        6.726_577_092_700_870_085_3e4,
        3.343_057_558_358_812_810_5e4,
        2.509_080_928_730_122_672_7e3,
    ];
    const B: [f64; 8] = [
        1.0,
        4.231_333_070_160_091_125_2e1,
        6.871_870_074_920_579_083e2,
        5.394_196_021_424_751_107_7e3,
        2.121_379_430_158_659_586_7e4,
        3.930_789_580_009_271_061e4,
        2.872_908_573_572_194_267_4e4,
        5.226_495_278_852_854_561e3,
    ];
    const C: [f64; 8] = [
        1.423_437_110_749_683_577_34,
        4.630_337_846_156_545_295_9,
        5.769_497_221_460_691_405_5,
        3.647_848_324_763_204_605_04,
        1.270_458_252_452_368_382_58,
        2.417_807_251_774_506_117_7e-1,
        2.272_384_498_926_918_458_33e-2,
        7.745_450_142_783_414_076_4e-4,
    ];
    const D: [f64; 8] = [
        1.0,
        2.053_191_626_637_758_821_87,
        1.676_384_830_183_803_849_4,
        6.897_673_349_851_000_045_5e-1,
        1.481_039_764_274_800_745_9e-1,
        1.519_866_656_361_645_719_66e-2,
        5.475_938_084_995_344_946e-4,
        1.050_750_071_644_416_843_24e-9,
    ];
    const E: [f64; 8] = [
        6.657_904_643_501_103_777_2,
        5.463_784_911_164_114_369_9,
        1.784_826_539_917_291_335_8,
        2.965_605_718_285_048_912_3e-1,
        2.653_218_952_657_612_309_3e-2,
        1.242_660_947_388_078_438_6e-3,
        2.711_555_568_743_487_578_15e-5,
        2.010_334_399_292_288_132_65e-7,
    ];
    const F: [f64; 8] = [
        1.0,
        5.998_322_065_558_879_376_9e-1,
        1.369_298_809_227_358_053_1e-1,
        1.487_536_129_085_061_485_25e-2,
        7.868_691_311_456_132_591e-4,
        1.846_318_317_510_054_681_8e-5,
        1.421_511_758_316_445_888_7e-7,
        2.044_263_103_389_939_785_64e-15,
    ];
    /// The ratio of two degree-7 polynomials, highest coefficient last.
    fn ratio(num: &[f64; 8], den: &[f64; 8], x: f64) -> f64 {
        let poly = |c: &[f64; 8]| c.iter().rev().fold(0.0, |acc, &k| acc * x + k);
        poly(num) / poly(den)
    }

    let q = p - 0.5;
    if q.abs() <= SPLIT1 {
        let r = CONST1 - q * q;
        return q * ratio(&A, &B, r);
    }
    let r = if q < 0.0 { p } else { 1.0 - p };
    let r = (-r.ln()).sqrt();
    let value = if r <= SPLIT2 {
        ratio(&C, &D, r - CONST2)
    } else {
        ratio(&E, &F, r - SPLIT2)
    };
    if q < 0.0 { -value } else { value }
}

/// `ln(Γ(a + ½) / Γ(a))`, `a > 0`: Stirling's series for the difference of
/// the two log-gammas, after shifting `a` to at least 10 by the recurrence.
fn ln_gamma_half_ratio(a: f64) -> f64 {
    // Bernoulli terms B₂ₖ / (2k (2k − 1)) of Stirling's series.
    const STIRLING: [f64; 8] = [
        1.0 / 12.0,
        -1.0 / 360.0,
        1.0 / 1260.0,
        -1.0 / 1680.0,
        1.0 / 1188.0,
        -691.0 / 360_360.0,
        1.0 / 156.0,
        -3617.0 / 122_400.0,
    ];
    let series = |z: f64| {
        let z2 = z * z;
        STIRLING.iter().rev().fold(0.0, |acc, &c| acc / z2 + c) / z
    };
    let mut shift = 0.0;
    let mut a = a;
    while a < 10.0 {
        // Γ(a + ½)/Γ(a) = Γ(a + 3/2)/Γ(a + 1) · a/(a + ½).
        shift += (a / (a + 0.5)).ln();
        a += 1.0;
    }
    shift + a * (0.5 / a).ln_1p() + 0.5 * a.ln() - 0.5 + (series(a + 0.5) - series(a))
}

/// `ln B(a, ½)`.
fn ln_beta_half(a: f64) -> f64 {
    0.5 * PI.ln() - ln_gamma_half_ratio(a)
}

/// The continued fraction of the incomplete beta function (modified Lentz).
fn beta_fraction(a: f64, b: f64, x: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let (qab, qap, qam) = (a + b, a + 1.0, a - 1.0);
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..100_000 {
        let m = f64::from(m);
        let m2 = 2.0 * m;
        let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() <= f64::EPSILON {
            break;
        }
    }
    h
}

/// The upper tail P(T > t) of Student's t with `df` degrees of freedom, and
/// its density at `t`, for `t > 0`: ½ I_x(df/2, ½) with x = df / (df + t²).
fn t_tail_and_density(df: f64, t: f64) -> (f64, f64) {
    let a = df / 2.0;
    let t2 = t * t;
    let one_minus_x = t2 / (df + t2);
    let x = df / (df + t2);
    let ln_x = (-one_minus_x).ln_1p();
    let ln_beta = ln_beta_half(a);
    let front = (a * ln_x + 0.5 * one_minus_x.ln() - ln_beta).exp();
    // The direct fraction needs many terms (and gathers rounding) as x nears
    // 1 for large a; the complement converges in a few, at the cost of
    // ~(I/(1 − I)) ε from the subtraction.
    let incomplete = if a <= 50.0 && x < (a + 1.0) / (a + 2.5) {
        front * beta_fraction(a, 0.5, x) / a
    } else {
        1.0 - front * beta_fraction(0.5, a, one_minus_x) / 0.5
    };
    let density = (-(df + 1.0) / 2.0 * (t2 / df).ln_1p() - 0.5 * df.ln() - ln_beta).exp();
    (0.5 * incomplete, density)
}

/// The `p` quantile of Student's t distribution with `df > 0` degrees of
/// freedom, for `0.5 < p < 1` (Boost's `quantile(students_t(df), p)`).
pub fn student_t_quantile(df: f64, p: f64) -> f64 {
    assert!(df > 0.0 && p > 0.5 && p < 1.0, "t quantile: df {df}, p {p}");
    let q = 1.0 - p;
    // A start close to the root: exact for one and two degrees of freedom,
    // otherwise the normal quantile with Cornish–Fisher terms.
    let mut t = if df == 1.0 {
        (PI * (p - 0.5)).tan()
    } else if df == 2.0 {
        (2.0 * p - 1.0) / (2.0 * p * (1.0 - p)).sqrt()
    } else {
        let z = normal_quantile(p);
        let z3 = z * z * z;
        z + (z3 + z) / (4.0 * df) + (5.0 * z3 * z * z + 16.0 * z3 + 3.0 * z) / (96.0 * df * df)
    };
    // Newton's method, kept inside a bracket that bisection narrows.
    let (mut lo, mut hi) = (0.0_f64, f64::INFINITY);
    for _ in 0..200 {
        let (tail, density) = t_tail_and_density(df, t);
        if tail > q {
            lo = lo.max(t);
        } else {
            hi = hi.min(t);
        }
        let mut next = t + (tail - q) / density;
        if !(next > lo && next < hi) {
            next = if hi.is_finite() {
                0.5 * (lo + hi)
            } else {
                2.0 * t.max(1.0)
            };
        }
        if (next - t).abs() <= 1e-15 * t {
            return next;
        }
        t = next;
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, rtol: f64) -> bool {
        (a - b).abs() <= rtol * b.abs()
    }

    #[test]
    fn t_quantiles_match_scitbx() {
        // scitbx.math.distributions.students_t_distribution(df).quantile(0.99)
        for (df, want) in [
            (1.0, 31.82051595377393),
            (2.0, 6.964556734283271),
            (3.0, 4.540702858568132),
            (5.0, 3.364929998907218),
            (10.0, 2.7637694581126957),
            (47.0, 2.4083450504434256),
            (1000.0, 2.330082674755513),
            (100000.0, 2.326385165355268),
            (1e7, 2.3263482469483225),
        ] {
            let got = student_t_quantile(df, 0.99);
            assert!(close(got, want, 2e-14), "df {df}: {got} vs {want}");
        }
    }

    #[test]
    fn normal_quantiles_match_scitbx() {
        // scitbx.math.distributions.normal_distribution().quantiles(n): the
        // quantiles of (i + ½)/n.
        let n = 7.0;
        let want = [
            -1.4652337926855228,
            -0.7916386077433747,
            -0.36610635680056963,
            0.0,
            0.3661063568005698,
            0.7916386077433747,
            1.4652337926855228,
        ];
        for (i, want) in want.into_iter().enumerate() {
            let got = normal_quantile((i as f64 + 0.5) / n);
            assert!(
                close(got, want, 4e-16) || got == want,
                "{i}: {got} vs {want}"
            );
        }
        let n = 100_000.0;
        for (i, want) in [
            (0.0, -4.417173413469023),
            (1.0, -4.17346634042016),
            (50_000.0, 1.2533141373565229e-05),
            (99_999.0, 4.417173413467606),
        ] {
            let got = normal_quantile((i + 0.5) / n);
            assert!(close(got, want, 1e-15), "{i}: {got} vs {want}");
        }
    }

    #[test]
    fn gamma_ratio() {
        // Γ(a + ½)/Γ(a) at a = ½ is 1/√π, at 1 it is √π/2, at 3 it is 15√π/16.
        let r = |a: f64| ln_gamma_half_ratio(a).exp();
        assert!(close(r(0.5), 1.0 / PI.sqrt(), 1e-15));
        assert!(close(r(1.0), PI.sqrt() / 2.0, 1e-15));
        assert!(close(r(3.0), 15.0 * PI.sqrt() / 16.0, 1e-15));
    }
}
