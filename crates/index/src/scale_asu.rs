//! Map Miller indices to the asymmetric unit, matching DIALS' `miller.set.map_to_asu`.
//!
//! The per-setting parameters ([`data/scale_asu.txt`]) and the oracle
//! (`tests/data/scale_asu_oracle.raw`) are captured from DIALS' cctbx by
//! `tools/parity/gen_scale_asu.py`. The mapping follows cctbx's `reciprocal_space_asu`:
//! an orbit search over the Laue-group rotations, testing each transformed index
//! against the setting's reference-ASU inequality after the change-of-basis.

use std::collections::HashMap;
use std::sync::OnceLock;

/// One setting's ASU parameters.
#[derive(Debug)]
pub struct Asu {
    pred: u8,
    centric: bool,
    /// `cb_op().c_inv().r()`, row-major.
    cb: [[i32; 3]; 3],
    /// The non-inversion coset of the Laue group, in cctbx's search order.
    smx: Vec<[[i32; 3]; 3]>,
}

impl Asu {
    /// The representative Laue-group rotations (row-major 3x3), identity first.
    pub fn smx(&self) -> &[[[i32; 3]; 3]] {
        &self.smx
    }

    /// Whether the space group is centric.
    pub fn centric(&self) -> bool {
        self.centric
    }

    /// The asymmetric-unit representative for `hkl`, matching cctbx
    /// `map_to_asu` for the given anomalous flag.
    pub fn map(&self, hkl: [i32; 3], anomalous: bool) -> [i32; 3] {
        for r in &self.smx {
            let hp = apply(hkl, r);
            if self.inside(hp) {
                return hp;
            }
        }
        for r in &self.smx {
            let hp = apply(hkl, r);
            let hn = negate(hp);
            if self.inside(hn) {
                // cctbx reports the positive rotation (h·R) for acentric
                // anomalous data; otherwise the in-ASU point.
                return if anomalous && !self.centric { hp } else { hn };
            }
        }
        hkl
    }

    /// The non-anomalous ASU representative of `hkl`, and whether `hkl` is on
    /// the Friedel-minus side: its anomalous representative
    /// (`map(hkl, true)`) is then the negated index. Always the plus side for
    /// a centric space group, and for a centric reflection.
    pub fn map_friedel(&self, hkl: [i32; 3]) -> ([i32; 3], bool) {
        for r in &self.smx {
            let hp = apply(hkl, r);
            if self.inside(hp) {
                return (hp, false);
            }
        }
        for r in &self.smx {
            let hn = negate(apply(hkl, r));
            if self.inside(hn) {
                return (hn, !self.centric);
            }
        }
        (hkl, false)
    }

    /// Whether `hkl` is its own non-anomalous representative: inside the
    /// reciprocal-space ASU.
    pub fn is_inside(&self, hkl: [i32; 3]) -> bool {
        self.inside(hkl)
    }

    fn inside(&self, x: [i32; 3]) -> bool {
        self.pred_inside(apply(x, &self.cb))
    }

    fn pred_inside(&self, [h, k, l]: [i32; 3]) -> bool {
        match self.pred {
            0 => l > 0 || (l == 0 && (h > 0 || (h == 0 && k >= 0))),
            1 => k >= 0 && (l > 0 || (l == 0 && h >= 0)),
            2 => h >= 0 && k >= 0 && l >= 0,
            3 => l >= 0 && ((h >= 0 && k > 0) || (h == 0 && k == 0)),
            4 => h >= k && k >= 0 && l >= 0,
            5 => (h >= 0 && k > 0) || (h == 0 && k == 0 && l >= 0),
            6 => h >= k && k >= 0 && (k > 0 || l >= 0),
            7 => h >= k && k >= 0 && (h > k || l >= 0),
            8 => h >= 0 && ((l >= h && k > h) || (l == h && k == h)),
            9 => k >= l && l >= h && h >= 0,
            _ => unreachable!("reference-ASU predicate id"),
        }
    }
}

/// `h · R` (row vector times matrix).
fn apply(h: [i32; 3], r: &[[i32; 3]; 3]) -> [i32; 3] {
    [
        h[0] * r[0][0] + h[1] * r[1][0] + h[2] * r[2][0],
        h[0] * r[0][1] + h[1] * r[1][1] + h[2] * r[2][1],
        h[0] * r[0][2] + h[1] * r[1][2] + h[2] * r[2][2],
    ]
}

fn negate(h: [i32; 3]) -> [i32; 3] {
    [-h[0], -h[1], -h[2]]
}

static TABLE: OnceLock<HashMap<String, Asu>> = OnceLock::new();

/// Change-of-basis spellings emitted by dials.symmetry for the alternate
/// settings of space groups 5 and 18. Keep the axes in the input order.
pub fn canonical_hall(hall: &str) -> &str {
    match hall.trim() {
        "C 2y (x,y,-x+z)" => "I 2y",
        "P 2 2ab (y,z,x)" => "P 2ac 2ac",
        "P 2 2ab (z,x,y)" => "P 2bc 2",
        other => other,
    }
}

#[test]
fn alternate_hall_settings() {
    for (alias, hall) in [
        ("C 2y (x,y,-x+z)", "I 2y"),
        (" P 2 2ab (y,z,x)", "P 2ac 2ac"),
        ("P 2 2ab (z,x,y)", "P 2bc 2"),
    ] {
        assert_eq!(canonical_hall(alias), hall);
        assert!(std::ptr::eq(entry(alias).unwrap(), entry(hall).unwrap()));
    }
}

/// The ASU parameters for a Hall symbol, or `None` if the setting is unknown.
/// Leading/trailing whitespace is ignored (experiments may carry `" P 2ac 2ab"`).
pub fn entry(hall: &str) -> Option<&'static Asu> {
    TABLE.get_or_init(table).get(canonical_hall(hall))
}

/// Parse the embedded per-setting table.
fn table() -> HashMap<String, Asu> {
    let mut map = HashMap::new();
    for line in include_str!("data/scale_asu.txt").lines() {
        if line.is_empty() {
            continue;
        }
        let mut f = line.split('|');
        let hall = f.next().expect("hall");
        let pred: u8 = f.next().expect("pred").parse().expect("pred");
        let centric: u8 = f.next().expect("centric").parse().expect("centric");
        let cb: Vec<i32> = ints(f.next().expect("cb"));
        let nrots: usize = f.next().expect("nrots").parse().expect("nrots");
        let rots: Vec<i32> = ints(f.next().expect("rots"));
        assert_eq!(cb.len(), 9, "{hall}: change of basis");
        assert_eq!(rots.len(), nrots * 9, "{hall}: rotations");
        assert_eq!(nrots % 2, 0, "{hall}: even Laue group");
        let smx = (0..nrots / 2)
            .map(|i| {
                let b = i * 9;
                [
                    [rots[b], rots[b + 1], rots[b + 2]],
                    [rots[b + 3], rots[b + 4], rots[b + 5]],
                    [rots[b + 6], rots[b + 7], rots[b + 8]],
                ]
            })
            .collect();
        let cb = [
            [cb[0], cb[1], cb[2]],
            [cb[3], cb[4], cb[5]],
            [cb[6], cb[7], cb[8]],
        ];
        map.insert(
            hall.to_string(),
            Asu {
                pred,
                centric: centric != 0,
                cb,
                smx,
            },
        );
    }
    map
}

fn ints(s: &str) -> Vec<i32> {
    s.split_whitespace()
        .map(|w| w.parse().expect("int"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const GRID: i32 = 343; // (-3..=3) cubed

    fn grid_index(h: i32, k: i32, l: i32) -> usize {
        ((h + 3) * 7 + (k + 3)) as usize * 7 + (l + 3) as usize
    }

    /// Every setting's mapping matches the DIALS-captured oracle on the probe grid.
    /// The oracle rows follow the settings table order.
    #[test]
    fn matches_dials_oracle() {
        let oracle = include_bytes!("../tests/data/scale_asu_oracle.raw");
        assert_eq!(oracle.len(), 564 * (GRID as usize) * 3);
        let table = table();
        let mut n = 0;
        for line in include_str!("data/scale_asu.txt").lines() {
            if line.is_empty() {
                continue;
            }
            let hall = line.split('|').next().unwrap();
            let asu = table.get(hall).unwrap();
            let s = n * (GRID as usize) * 3;
            for h in -3..=3 {
                for k in -3..=3 {
                    for l in -3..=3 {
                        let rep = asu.map([h, k, l], false);
                        let g = grid_index(h, k, l) * 3;
                        let want = [
                            oracle[s + g] as i8 as i32,
                            oracle[s + g + 1] as i8 as i32,
                            oracle[s + g + 2] as i8 as i32,
                        ];
                        assert_eq!(rep, want, "{hall}: ({h},{k},{l})");
                    }
                }
            }
            n += 1;
        }
        assert_eq!(n, 564);
    }

    /// `map_friedel` agrees with the two `map` forms for every setting.
    #[test]
    fn friedel_sign_matches_the_anomalous_map() {
        for (hall, asu) in &table() {
            for h in -3..=3 {
                for k in -3..=3 {
                    for l in -3..=3 {
                        let (rep, minus) = asu.map_friedel([h, k, l]);
                        assert_eq!(rep, asu.map([h, k, l], false), "{hall}: ({h},{k},{l})");
                        let anomalous = if minus { negate(rep) } else { rep };
                        assert_eq!(anomalous, asu.map([h, k, l], true), "{hall}: ({h},{k},{l})");
                        assert!(!(minus && asu.centric()), "{hall}");
                    }
                }
            }
        }
    }

    #[test]
    fn fixture_settings() {
        // P 21 21 21 (No. 19): octant ASU.
        let m = entry("P 2ac 2ab").unwrap();
        assert_eq!(m.map([1, -2, 3], false), [1, 2, 3]);
        assert_eq!(m.map([-1, 1, -1], false), [1, 1, 1]);
        assert_eq!(m.map([0, 0, -5], false), [0, 0, 5]);
        // P 31 (No. 144): Laue-3 ASU.
        let m = entry("P 31").unwrap();
        assert_eq!(m.map([-1, 2, 3], false), [1, 1, -3]);
        assert_eq!(m.map([3, -2, 1], false), [2, 1, -1]);
        // Friedel mates share the (non-anomalous) representative.
        assert_eq!(m.map([1, 1, 1], false), m.map([-1, -1, -1], false));
        assert_eq!(m.map([-1, 2, 3], false), m.map([1, -2, -3], false));
    }
}
