//! `printf("%.Nf")` as gemmi formats MTZ header numbers: through its bundled
//! `stb_sprintf` (v1.10, `third_party/stb_sprintf.h`; MIT or public domain), not the C
//! library.
//!
//! stb's `%f` is not correctly rounded. It scales the value to an 18- or 19-digit
//! integer with double-double arithmetic (`stbsp__raise_to_power10`), rounds half up at
//! the requested digit, and does not round at all when the digits asked for are 24 or
//! more past the first. So an exact tie rounds up (`11509.8251953125` →
//! `11509.825195313` at 9 decimals, where glibc gives `…312`), and NaN and infinity
//! print as `NaN` and `Inf`. This is a line-by-line port of `stbsp__real_to_str` and
//! the `%f` branch of `stbsp__vsprintfcb`, checked against the C code on random
//! values. The C may be compiled with fused multiply-adds in the double-double
//! products, which can move the last of the 19 digits; this port, like the C without
//! contraction, uses none.

const BOT: [f64; 23] = [
    1e+00, 1e+01, 1e+02, 1e+03, 1e+04, 1e+05, 1e+06, 1e+07, 1e+08, 1e+09, 1e+10, 1e+11, 1e+12,
    1e+13, 1e+14, 1e+15, 1e+16, 1e+17, 1e+18, 1e+19, 1e+20, 1e+21, 1e+22,
];
const NEGBOT: [f64; 22] = [
    1e-01, 1e-02, 1e-03, 1e-04, 1e-05, 1e-06, 1e-07, 1e-08, 1e-09, 1e-10, 1e-11, 1e-12, 1e-13,
    1e-14, 1e-15, 1e-16, 1e-17, 1e-18, 1e-19, 1e-20, 1e-21, 1e-22,
];
#[allow(clippy::excessive_precision)]
const NEGBOTERR: [f64; 22] = [
    -5.551115123125783e-018,
    -2.0816681711721684e-019,
    -2.0816681711721686e-020,
    -4.7921736023859299e-021,
    -8.1803053914031305e-022,
    4.5251888174113741e-023,
    4.5251888174113739e-024,
    -2.0922560830128471e-025,
    -6.2281591457779853e-026,
    -3.6432197315497743e-027,
    6.0503030718060191e-028,
    2.0113352370744385e-029,
    -3.0373745563400371e-030,
    1.1806906454401013e-032,
    -7.7705399876661076e-032,
    2.0902213275965398e-033,
    -7.1542424054621921e-034,
    -7.1542424054621926e-035,
    2.4754073164739869e-036,
    5.4846728545790429e-037,
    9.2462547772103625e-038,
    -4.8596774326570872e-039,
];
const TOP: [f64; 13] = [
    1e+023, 1e+046, 1e+069, 1e+092, 1e+115, 1e+138, 1e+161, 1e+184, 1e+207, 1e+230, 1e+253, 1e+276,
    1e+299,
];
const NEGTOP: [f64; 13] = [
    1e-023, 1e-046, 1e-069, 1e-092, 1e-115, 1e-138, 1e-161, 1e-184, 1e-207, 1e-230, 1e-253, 1e-276,
    1e-299,
];
#[allow(clippy::excessive_precision)]
const TOPERR: [f64; 13] = [
    8388608.0,
    6.8601809640529717e+028,
    -7.253143638152921e+052,
    -4.3377296974619174e+075,
    -1.5559416129466825e+098,
    -3.2841562489204913e+121,
    -3.7745893248228135e+144,
    -1.7356668416969134e+167,
    -3.8893577551088374e+190,
    -9.9566444326005119e+213,
    6.3641293062232429e+236,
    -5.2069140800249813e+259,
    -5.2504760255204387e+282,
];
#[allow(clippy::excessive_precision)]
const NEGTOPERR: [f64; 13] = [
    3.9565301985100693e-040,
    -2.299904345391321e-063,
    3.6506201437945798e-086,
    1.1875228833981544e-109,
    -5.0644902316928607e-132,
    -6.7156837247865426e-155,
    -2.812077463003139e-178,
    -5.7778912386589953e-201,
    7.4997100559334532e-224,
    -4.6439668915134491e-247,
    -6.3691100762962136e-270,
    -9.436808465446358e-293,
    8.0970921678014997e-317,
];

fn pow10(i: u32) -> u64 {
    10u64.pow(i)
}

/// `stbsp__ddmulthi`: `x * y` as a double-double.
fn ddmulthi(x: f64, y: f64) -> (f64, f64) {
    let hi = x * y;
    let mask = !0u64 << 27;
    let ahi = f64::from_bits(x.to_bits() & mask);
    let alo = x - ahi;
    let bhi = f64::from_bits(y.to_bits() & mask);
    let blo = y - bhi;
    let lo = ((ahi * bhi - hi) + ahi * blo + alo * bhi) + alo * blo;
    (hi, lo)
}

/// `stbsp__ddrenorm`.
fn ddrenorm(h: f64, l: f64) -> (f64, f64) {
    let s = h + l;
    (s, l - (s - h))
}

/// `stbsp__ddtoS64`.
fn ddtos64(xh: f64, xl: f64) -> i64 {
    let mut ob = xh as i64;
    let vh = ob as f64;
    let ahi = xh - vh;
    let t = ahi - xh;
    let alo = (xh - (ahi - t)) - (vh + t);
    ob = ob.wrapping_add((ahi + alo + xl) as i64);
    ob
}

/// `stbsp__raise_to_power10`: `d * 10^power` as a double-double.
fn raise_to_power10(d: f64, power: i32) -> (f64, f64) {
    let (mut ph, mut pl);
    if (0..=22).contains(&power) {
        (ph, pl) = ddmulthi(d, BOT[power as usize]);
    } else {
        let mut e = power.abs();
        let mut et = (e * 0x2c9) >> 14;
        if et > 13 {
            et = 13;
        }
        let mut eb = e - et * 23;
        ph = d;
        pl = 0.0;
        if power < 0 {
            if eb != 0 {
                eb -= 1;
                (ph, pl) = ddmulthi(d, NEGBOT[eb as usize]);
                pl += d * NEGBOTERR[eb as usize];
            }
            if et != 0 {
                (ph, pl) = ddrenorm(ph, pl);
                et -= 1;
                let (p2h, mut p2l) = ddmulthi(ph, NEGTOP[et as usize]);
                p2l += ph * NEGTOPERR[et as usize] + pl * NEGTOP[et as usize];
                ph = p2h;
                pl = p2l;
            }
        } else {
            if eb != 0 {
                e = eb;
                if eb > 22 {
                    eb = 22;
                }
                e -= eb;
                (ph, pl) = ddmulthi(d, BOT[eb as usize]);
                if e != 0 {
                    (ph, pl) = ddrenorm(ph, pl);
                    let (p2h, mut p2l) = ddmulthi(ph, BOT[e as usize]);
                    p2l += BOT[e as usize] * pl;
                    ph = p2h;
                    pl = p2l;
                }
            }
            if et != 0 {
                (ph, pl) = ddrenorm(ph, pl);
                et -= 1;
                let (p2h, mut p2l) = ddmulthi(ph, TOP[et as usize]);
                p2l += ph * TOPERR[et as usize] + pl * TOP[et as usize];
                ph = p2h;
                pl = p2l;
            }
        }
    }
    ddrenorm(ph, pl)
}

/// What `stbsp__real_to_str` returns.
enum Digits {
    /// `NaN` or `Inf`.
    Special(&'static str),
    /// The significant digits (no leading zeros, possibly empty) and the decimal
    /// point's position relative to them.
    Finite(Vec<u8>, i32),
}

/// `stbsp__real_to_str` with absolute `frac_digits` (the `%f` case); also returns
/// whether the sign bit is set.
fn real_to_str(value: f64, frac_digits: u32) -> (Digits, bool) {
    let b = value.to_bits();
    let mut expo = ((b >> 52) & 2047) as i32;
    let ng = b >> 63 != 0;
    let d = value.abs();
    if expo == 2047 {
        let s = if b & ((1u64 << 52) - 1) != 0 {
            "NaN"
        } else {
            "Inf"
        };
        return (Digits::Special(s), ng);
    }
    if expo == 0 {
        if b << 1 == 0 {
            return (Digits::Finite(vec![b'0'], 1), ng);
        }
        let mut v = 1u64 << 51;
        while b & v == 0 {
            expo -= 1;
            v >>= 1;
        }
    }
    // The decimal exponent (a log10 estimate that hits or undershoots by one).
    let mut tens = expo - 1023;
    tens = if tens < 0 {
        (tens * 617) / 2048
    } else {
        (tens * 1233) / 4096 + 1
    };
    let (ph, pl) = raise_to_power10(d, 18 - tens);
    let mut bits = ddtos64(ph, pl) as u64;
    if bits >= pow10(18) {
        tens += 1;
    }
    // Round in integer land.
    let frac = (tens as u32).wrapping_add(frac_digits);
    'round: {
        if frac < 24 {
            let mut dg = 1;
            if bits >= pow10(9) {
                dg = 10;
            }
            while bits >= pow10(dg) {
                dg += 1;
                if dg == 20 {
                    break 'round;
                }
            }
            if frac < dg {
                let e = dg - frac;
                if e >= 24 {
                    break 'round;
                }
                let r = pow10(e);
                bits += r / 2;
                if bits >= pow10(dg) {
                    tens += 1;
                }
                bits /= r;
            }
        }
    }
    // stb also strips trailing zeros here; the %f branch pads them back, so the
    // digits are the plain decimal of `bits`.
    let digits = if bits == 0 {
        Vec::new()
    } else {
        bits.to_string().into_bytes()
    };
    (Digits::Finite(digits, tens), ng)
}

/// `%.{pr}f` of `value` as stb_sprintf prints it.
pub(super) fn fixed(value: f64, pr: usize) -> String {
    let (digits, negative) = real_to_str(value, pr as u32);
    let mut s = String::new();
    if negative {
        s.push('-');
    }
    let (sn, dp) = match digits {
        Digits::Special(t) => {
            s.push_str(t);
            return s;
        }
        Digits::Finite(sn, dp) => (sn, dp),
    };
    let l = sn.len();
    let push = |s: &mut String, b: &[u8]| s.push_str(std::str::from_utf8(b).unwrap_or(""));
    let zeros = |s: &mut String, n: usize| s.extend(std::iter::repeat_n('0', n));
    if dp <= 0 {
        // 0.000*000xxxx
        s.push('0');
        if pr > 0 {
            s.push('.');
        }
        let n = ((-dp) as usize).min(pr);
        zeros(&mut s, n);
        let l = if l + n > pr { pr - n } else { l };
        push(&mut s, &sn[..l]);
        zeros(&mut s, pr - (n + l));
    } else if dp as usize >= l {
        // xxxx000*000.0
        push(&mut s, &sn);
        zeros(&mut s, dp as usize - l);
        if pr > 0 {
            s.push('.');
            zeros(&mut s, pr);
        }
    } else {
        // xxxxx.xxxx000*000
        let dp = dp as usize;
        push(&mut s, &sn[..dp]);
        if pr > 0 {
            s.push('.');
        }
        let l = if l - dp > pr { pr + dp } else { l };
        push(&mut s, &sn[dp..l]);
        zeros(&mut s, pr - (l - dp));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::fixed;

    /// Values printed by the C stb_sprintf (gemmi 0.7.5's copy, `-ffp-contract=off`).
    #[test]
    fn matches_the_c() {
        let cases: &[(f64, usize, &str)] = &[
            (11509.8251953125, 9, "11509.825195313"),
            (672.9384765625, 9, "672.938476563"),
            (571037.5625, 9, "571037.562500000"),
            (-102013.7265625, 9, "-102013.726562500"),
            (0.0, 9, "0.000000000"),
            (-0.0, 4, "-0.0000"),
            (51.573058457031365, 4, "51.5731"),
            (1.30419, 5, "1.30419"),
            (0.000462267394, 12, "0.000462267394"),
            (0.00004, 4, "0.0000"),
            (0.00005, 4, "0.0001"),
            (1023.99999999, 4, "1024.0000"),
            (9.99995, 4, "10.0000"),
            (1e22, 2, "10000000000000000000000.00"),
            (1.5e-310, 4, "0.0000"),
            (123456789012345678.0, 1, "123456789012345680.0"),
            (f64::NAN, 9, "NaN"),
            (-f64::NAN, 9, "-NaN"),
            (f64::INFINITY, 4, "Inf"),
            (f64::NEG_INFINITY, 4, "-Inf"),
        ];
        for &(v, pr, want) in cases {
            assert_eq!(fixed(v, pr), want, "%.{pr}f of {v:e}");
        }
    }
}
