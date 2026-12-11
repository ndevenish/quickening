//! Counter-based random numbers (Philox4x32-10, Salmon et al. 2011) and the
//! distributions the simulation draws from. Every value is addressed by
//! `(seed, domain, id, block)`, so the same value comes out whatever the thread or
//! order (docs/sim.md §1).

use crate::math::{cos, exp, lgamma, log, sin};

/// What a stream is for. Each use has its own domain so streams never overlap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Domain {
    /// The rotation crystal's orientation and scale variation.
    Crystal = 1,
    /// A still's crystal (orientation, cell, size, hit, wavelength); id = image.
    Still = 2,
    /// Background pixel noise; id = image, block = pixel / 4.
    Noise = 3,
    /// Signal pixel noise; id = image, block = pixel / 4.
    Signal = 4,
    /// Extra uniforms for the PTRS sampler; id = image << 32 | pixel.
    Ptrs = 5,
    /// Intensities filled into missing reflections; id = a hash of the index.
    Fill = 6,
    /// Experiment identifiers.
    Identifier = 7,
}

const M0: u32 = 0xD251_1F53;
const M1: u32 = 0xCD9E_8D57;
const W0: u32 = 0x9E37_79B9;
const W1: u32 = 0xBB67_AE85;

/// Philox4x32 with 10 rounds.
pub fn philox(ctr: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let mut c = ctr;
    let mut k = key;
    for r in 0..10 {
        if r > 0 {
            k = [k[0].wrapping_add(W0), k[1].wrapping_add(W1)];
        }
        let p0 = u64::from(M0) * u64::from(c[0]);
        let p1 = u64::from(M1) * u64::from(c[2]);
        c = [
            ((p1 >> 32) as u32) ^ c[1] ^ k[0],
            p1 as u32,
            ((p0 >> 32) as u32) ^ c[3] ^ k[1],
            p0 as u32,
        ];
    }
    c
}

/// SplitMix64's finaliser: a good 64-bit mix.
pub fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The Philox key of a seed.
pub fn key(seed: u64) -> [u32; 2] {
    let m = mix64(seed);
    [m as u32, (m >> 32) as u32]
}

/// The four words of block `block` of stream `(domain, id)`.
pub fn block(key: [u32; 2], domain: Domain, id: u64, block: u32) -> [u32; 4] {
    philox([block, id as u32, (id >> 32) as u32, domain as u32], key)
}

/// A uniform in (0, 1) from 32 bits.
pub fn u32_to_open01(x: u32) -> f64 {
    (f64::from(x) + 0.5) * (1.0 / 4_294_967_296.0)
}

/// A sequential stream: blocks 0, 1, 2, … of `(domain, id)`.
#[derive(Debug, Clone)]
pub struct Stream {
    key: [u32; 2],
    domain: Domain,
    id: u64,
    next_block: u32,
    buf: [u32; 4],
    used: usize,
}

impl Stream {
    pub fn new(seed: u64, domain: Domain, id: u64) -> Stream {
        Stream::with_key(key(seed), domain, id)
    }

    pub fn with_key(key: [u32; 2], domain: Domain, id: u64) -> Stream {
        Stream {
            key,
            domain,
            id,
            next_block: 0,
            buf: [0; 4],
            used: 4,
        }
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.used == 4 {
            self.buf = block(self.key, self.domain, self.id, self.next_block);
            self.next_block = self.next_block.wrapping_add(1);
            self.used = 0;
        }
        let v = self.buf[self.used];
        self.used += 1;
        v
    }

    pub fn next_u64(&mut self) -> u64 {
        let lo = u64::from(self.next_u32());
        (u64::from(self.next_u32()) << 32) | lo
    }

    /// A uniform in (0, 1) with 53 random bits.
    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) * (1.0 / 9_007_199_254_740_992.0)
    }

    /// A standard normal (Box–Muller, one of the pair).
    pub fn normal(&mut self) -> f64 {
        let u1 = self.uniform();
        let u2 = self.uniform();
        (-2.0 * log(u1)).sqrt() * cos(2.0 * std::f64::consts::PI * u2)
    }

    /// A unit quaternion uniform on SO(3) (Shoemake 1992).
    pub fn quaternion(&mut self) -> [f64; 4] {
        let (u1, u2, u3) = (self.uniform(), self.uniform(), self.uniform());
        let tau = 2.0 * std::f64::consts::PI;
        let (a, b) = ((1.0 - u1).sqrt(), u1.sqrt());
        [
            a * sin(tau * u2),
            a * cos(tau * u2),
            b * sin(tau * u3),
            b * cos(tau * u3),
        ]
    }

    /// A Poisson draw (inversion below [`POISSON_INVERSION_MAX`], else PTRS).
    pub fn poisson(&mut self, lambda: f64) -> u32 {
        if lambda <= 0.0 {
            0
        } else if lambda < POISSON_INVERSION_MAX {
            let u = self.uniform();
            poisson_inversion(lambda, exp(-lambda), u)
        } else {
            poisson_ptrs(lambda, self)
        }
    }
}

/// Inversion is used below this mean; PTRS above.
pub const POISSON_INVERSION_MAX: f64 = 16.0;

/// The 32-bit thresholds `[⌊P(0)·2³²⌋, ⌊P(≤1)·2³²⌋]` of Poisson(λ), for
/// [`poisson_word`]. Both 0 when λ ≥ [`POISSON_INVERSION_MAX`] (PTRS takes every draw).
pub fn thresholds(lambda: f64) -> [u32; 2] {
    if lambda <= 0.0 {
        return [u32::MAX; 2];
    }
    if lambda >= POISSON_INVERSION_MAX {
        return [0; 2];
    }
    let p0 = exp(-lambda);
    let t = |f: f64| (f * 4_294_967_296.0).floor().min(4_294_967_295.0) as u32;
    [t(p0), t(p0 + p0 * lambda)]
}

/// A Poisson draw from one 32-bit word `w` and λ's [`thresholds`]: 0 or 1 by a
/// comparison (most pixels), else inversion with `u = (w + ½)/2³²` (at least 2), else,
/// for a large λ, PTRS on `ptrs`.
#[inline]
pub fn poisson_word(w: u32, t: [u32; 2], lambda: f64, ptrs: impl FnOnce() -> Stream) -> u32 {
    if w < t[0] {
        0
    } else if w < t[1] {
        1
    } else if lambda <= 0.0 {
        0
    } else if lambda < POISSON_INVERSION_MAX {
        poisson_inversion(lambda, exp(-lambda), u32_to_open01(w)).max(2)
    } else {
        poisson_ptrs(lambda, &mut ptrs())
    }
}

/// Poisson by inversion of the CDF with one uniform `u`, given `e^{−λ}`.
pub fn poisson_inversion(lambda: f64, exp_neg_lambda: f64, u: f64) -> u32 {
    let mut p = exp_neg_lambda;
    let mut f = p;
    let mut k = 0u32;
    while u > f && k < 1000 {
        k += 1;
        p *= lambda / f64::from(k);
        f += p;
        if p == 0.0 {
            break;
        }
    }
    k
}

/// Poisson by transformed rejection with squeeze (Hörmann 1993), for λ ≥ 10, as numpy
/// `random_poisson_ptrs`.
pub fn poisson_ptrs(lambda: f64, s: &mut Stream) -> u32 {
    let slam = lambda.sqrt();
    let loglam = log(lambda);
    let b = 0.931 + 2.53 * slam;
    let a = -0.059 + 0.02483 * b;
    let invalpha = 1.1239 + 1.1328 / (b - 3.4);
    let vr = 0.9277 - 3.6224 / (b - 2.0);
    loop {
        let u = s.uniform() - 0.5;
        let v = s.uniform();
        let us = 0.5 - u.abs();
        let k = ((2.0 * a / us + b) * u + lambda + 0.43).floor();
        if us >= 0.07 && v <= vr {
            return k as u32;
        }
        if k < 0.0 || (us < 0.013 && v > us) {
            continue;
        }
        if log(v) + log(invalpha) - log(a / (us * us) + b)
            <= -lambda + k * loglam - lgamma(k + 1.0)
        {
            return k as u32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Random123 known-answer vectors for Philox4x32-10.
    #[test]
    fn philox_known_answers() {
        assert_eq!(
            philox([0, 0, 0, 0], [0, 0]),
            [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]
        );
        assert_eq!(
            philox([u32::MAX; 4], [u32::MAX; 2]),
            [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd]
        );
        assert_eq!(
            philox(
                [0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344],
                [0xa409_3822, 0x299f_31d0]
            ),
            [0xd16c_fe09, 0x94fd_cceb, 0x5001_e420, 0x2412_6ea1]
        );
    }

    fn moments(lambda: f64, n: usize) -> (f64, f64) {
        let mut s = Stream::new(7, Domain::Noise, lambda.to_bits());
        let x: Vec<f64> = (0..n).map(|_| f64::from(s.poisson(lambda))).collect();
        let m = x.iter().sum::<f64>() / n as f64;
        let v = x.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (n - 1) as f64;
        (m, v)
    }

    #[test]
    fn poisson_mean_and_variance() {
        for lambda in [0.05, 0.7, 3.0, 15.0, 16.0, 40.0, 1000.0, 1e5] {
            let n = 200_000;
            let (m, v) = moments(lambda, n);
            let tol = 5.0 * (lambda / n as f64).sqrt();
            assert!((m - lambda).abs() < tol, "λ={lambda}: mean {m}");
            assert!((v / lambda - 1.0).abs() < 0.03, "λ={lambda}: var {v}");
        }
    }

    #[test]
    fn word_sampler_mean_and_variance() {
        for lambda in [0.0, 0.01, 0.3, 2.5, 15.9, 16.0, 50.0] {
            let t = thresholds(lambda);
            let mut s = Stream::new(9, Domain::Noise, 1);
            let n = 400_000;
            let x: Vec<f64> = (0..n)
                .map(|i| {
                    let w = s.next_u32();
                    f64::from(poisson_word(w, t, lambda, || {
                        Stream::new(9, Domain::Ptrs, i as u64)
                    }))
                })
                .collect();
            let m = x.iter().sum::<f64>() / n as f64;
            let v = x.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (n - 1) as f64;
            let tol = 5.0 * (lambda / n as f64).sqrt() + 1e-12;
            assert!((m - lambda).abs() < tol, "λ={lambda}: mean {m}");
            if lambda > 0.0 {
                assert!((v / lambda - 1.0).abs() < 0.03, "λ={lambda}: var {v}");
            }
        }
    }

    #[test]
    fn streams_are_addressed() {
        let mut a = Stream::new(1, Domain::Still, 5);
        let first: Vec<u32> = (0..9).map(|_| a.next_u32()).collect();
        let k = key(1);
        assert_eq!(first[..4], block(k, Domain::Still, 5, 0));
        assert_eq!(first[4..8], block(k, Domain::Still, 5, 1));
        assert_ne!(
            block(k, Domain::Still, 5, 0),
            block(k, Domain::Noise, 5, 0)
        );
    }
}
