//! Stored pixels → dxtbx values and usability, without a per-pixel function call
//! (docs/ingest.md §4: the kernels see stored values and apply the value map as
//! comparisons).
//!
//! For the usual layouts the map is the identity on an interval of stored values and
//! sends a few others (the bit-depth sentinels, wrapped `u32`s) to −1 or −2. With the
//! trusted range applied, a stored value `r` is then usable exactly when it lies in
//! `[lo, hi]` or is one of at most [`MAX_SPECIALS`] special values, each with a fixed
//! value. [`Classifier::new`] finds that description and checks it against the map;
//! when the map does not have this shape the kernels fall back to calling it.

/// A stored pixel type.
pub trait Pixel: Copy + Send + Sync + 'static {
    /// The largest stored value.
    const MAX: u32;
    fn get(self) -> u32;
}

impl Pixel for u16 {
    const MAX: u32 = u16::MAX as u32;
    #[inline(always)]
    fn get(self) -> u32 {
        u32::from(self)
    }
}

impl Pixel for u32 {
    const MAX: u32 = u32::MAX;
    #[inline(always)]
    fn get(self) -> u32 {
        self
    }
}

/// At most this many special stored values.
pub const MAX_SPECIALS: usize = 4;

/// Usability and value of stored pixels: usable iff `lo ≤ r ≤ hi` (value `r`) or `r`
/// is one of `specials` (with its value), ignoring the static mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Classifier {
    /// The identity interval of usable stored values (`lo > hi`: empty).
    pub lo: u32,
    pub hi: u32,
    /// `(stored, value)`; unused slots repeat the first entry or are `(lo, lo)` (so all
    /// slots can be tested).
    pub specials: [(u32, i32); MAX_SPECIALS],
    pub n_specials: usize,
}

impl Classifier {
    /// The classifier for `value` (stored → dxtbx value) on stored values up to `max`,
    /// with the inclusive trusted range `trusted`, if the map has the interval-plus-
    /// specials shape. Checked exhaustively for `max ≤ 2¹⁶`, otherwise on every value
    /// within 2¹⁶ of 0, 2³¹ and `max`, of the interval ends and of the specials.
    pub fn new(value: impl Fn(u32) -> i32, max: u32, trusted: (f64, f64)) -> Option<Classifier> {
        let usable = |r: u32| {
            let v = f64::from(value(r));
            trusted.0 <= v && v <= trusted.1
        };
        // The identity interval: from the trusted low end (or 0) up while value(r) = r
        // and usable.
        let lo = if trusted.0 <= 0.0 {
            0
        } else if trusted.0 > f64::from(max) {
            return None;
        } else {
            trusted.0.ceil() as u32
        };
        let top = trusted
            .1
            .floor()
            .min(f64::from(max))
            .min(f64::from(i32::MAX));
        if top < 0.0 {
            return None;
        }
        let mut hi = top as u32;
        // Stored values below `hi` that the map does not send to themselves (the
        // sentinels) end the interval early.
        for s in Self::sentinel_candidates(max) {
            if s >= lo && s <= hi && value(s) != s as i32 {
                hi = hi.min(s.saturating_sub(1));
            }
        }
        let interval_ok = |r: u32| r >= lo && r <= hi;
        // Specials: usable stored values outside the interval.
        let mut specials = Vec::new();
        for s in Self::sentinel_candidates(max) {
            if !interval_ok(s) && usable(s) && !specials.iter().any(|&(r, _)| r == s) {
                specials.push((s, value(s)));
            }
        }
        if specials.len() > MAX_SPECIALS {
            return None;
        }
        let n_specials = specials.len();
        // Unused slots repeat an entry that classifies correctly: the first special, or
        // the interval's first value.
        if n_specials == 0 && lo > hi {
            return None;
        }
        let fill = specials.first().copied().unwrap_or((lo, lo as i32));
        let mut sp = [fill; MAX_SPECIALS];
        sp[..n_specials].copy_from_slice(&specials);
        let c = Classifier {
            lo,
            hi,
            specials: sp,
            n_specials,
        };
        // Check against the map.
        let agrees = |r: u32| -> bool {
            let want = usable(r);
            let got = c.classify(r);
            match got {
                Some(v) => want && v == value(r),
                None => !want,
            }
        };
        let ok = if max <= 1 << 16 {
            (0..=max).all(agrees)
        } else {
            let mut points: Vec<u32> = Vec::new();
            let around = |c: u32, points: &mut Vec<u32>| {
                let a = c.saturating_sub(1 << 16);
                let b = c.saturating_add(1 << 16).min(max);
                points.extend(a..=b);
            };
            for c in [0, 1 << 31, max, lo, hi] {
                around(c, &mut points);
            }
            for &(s, _) in &specials {
                around(s, &mut points);
            }
            points.into_iter().all(agrees)
        };
        ok.then_some(c)
    }

    /// Stored values that bit-depth maps and wrapping can send to −1 or −2: the top two
    /// values of every power of two up to `max + 1`.
    fn sentinel_candidates(max: u32) -> impl Iterator<Item = u32> {
        (1..=32u32)
            .map(|bits| {
                if bits == 32 {
                    u32::MAX
                } else {
                    (1u32 << bits) - 1
                }
            })
            .filter(move |&t| t <= max)
            .flat_map(|t| [t, t - 1])
    }

    /// The value of stored `r` if it is usable (static mask aside).
    #[inline(always)]
    pub fn classify(&self, r: u32) -> Option<i32> {
        if r.wrapping_sub(self.lo) <= self.hi.wrapping_sub(self.lo) && self.lo <= self.hi {
            return Some(r as i32);
        }
        self.specials[..self.n_specials]
            .iter()
            .find(|&&(s, _)| s == r)
            .map(|&(_, v)| v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// dxtbx's map (as `dx2rs::image::ValueMap`): clamp to the declared type, wrap to
    /// `i32`, then the bit-depth sentinels.
    fn value_map(declared: (bool, u32), bit_depth: Option<u32>) -> impl Fn(u32) -> i32 {
        move |raw| {
            let v = i64::from(raw);
            let (signed, bytes) = declared;
            let (lo, hi) = if signed {
                (-(1i64 << (8 * bytes - 1)), (1i64 << (8 * bytes - 1)) - 1)
            } else {
                (0, (1i64 << (8 * bytes.min(4))) - 1)
            };
            let v = v.clamp(lo, hi) as u32 as i32;
            match bit_depth {
                Some(bd) => {
                    let top: i64 = if bd == 32 { 1 << 31 } else { 1 << bd };
                    let w = i64::from(v);
                    if w == top - 1 {
                        -1
                    } else if w == top - 2 {
                        -2
                    } else {
                        v
                    }
                }
                None => v,
            }
        }
    }

    #[test]
    fn common_layouts() {
        // u16 Eiger, trusted [0, 46051]: an interval, no specials.
        let c = Classifier::new(
            value_map((false, 2), Some(16)),
            u16::MAX.into(),
            (0.0, 46051.0),
        )
        .unwrap();
        assert_eq!((c.lo, c.hi, c.n_specials), (0, 46051, 0));
        // u32 Eiger (albion), trusted [−1, 50649]: −1 comes from 2³¹−1 and 2³²−1.
        let c =
            Classifier::new(value_map((false, 4), Some(32)), u32::MAX, (-1.0, 50649.0)).unwrap();
        assert_eq!((c.lo, c.hi), (0, 50649));
        let mut sp = c.specials[..c.n_specials].to_vec();
        sp.sort_unstable();
        assert_eq!(sp, [(0x7FFF_FFFF, -1), (u32::MAX, -1)]);
        // A u16 VDS over u32 data (clamping): 65535 → −1 and everything above it.
        assert!(
            Classifier::new(value_map((false, 2), Some(16)), u32::MAX, (-1.0, 1000.0)).is_none()
        );
        // The same with −1 untrusted is just an interval.
        let c = Classifier::new(value_map((false, 2), Some(16)), u32::MAX, (0.0, 1000.0)).unwrap();
        assert_eq!((c.lo, c.hi, c.n_specials), (0, 1000, 0));
        // A trusted range reaching the sentinels: the interval stops below them.
        let c = Classifier::new(
            value_map((false, 2), Some(16)),
            u16::MAX.into(),
            (-2.0, 1e9),
        )
        .unwrap();
        assert_eq!((c.lo, c.hi, c.n_specials), (0, 65533, 2));
        // No bit depth, u32: wrapped values are negative; [−2, …] admits two of them.
        let c = Classifier::new(value_map((false, 4), None), u32::MAX, (-2.0, 1e6)).unwrap();
        assert_eq!(c.n_specials, 2);
        // A positive low end.
        let c = Classifier::new(
            value_map((false, 2), Some(16)),
            u16::MAX.into(),
            (2.5, 100.0),
        )
        .unwrap();
        assert_eq!((c.lo, c.hi), (3, 100));
    }

    /// Exhaustive agreement over u16 for many trusted ranges and maps.
    #[test]
    fn agrees_with_the_map() {
        for (declared, bd) in [
            ((false, 2), Some(16)),
            ((false, 2), Some(12)),
            ((false, 2), None),
            ((true, 2), Some(16)),
            ((false, 4), Some(16)),
        ] {
            let f = value_map(declared, bd);
            for trusted in [
                (0.0, 65000.0),
                (-1.0, 4000.0),
                (-2.0, 70000.0),
                (10.0, 20.0),
                (-5.0, -1.0),
            ] {
                if let Some(c) = Classifier::new(&f, u16::MAX.into(), trusted) {
                    for r in 0..=u32::from(u16::MAX) {
                        let v = f(r);
                        let want =
                            (trusted.0 <= f64::from(v) && f64::from(v) <= trusted.1).then_some(v);
                        assert_eq!(c.classify(r), want, "{declared:?} {bd:?} {trusted:?} r {r}");
                    }
                }
            }
        }
    }
}
