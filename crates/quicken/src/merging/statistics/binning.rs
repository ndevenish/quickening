//! Resolution bins and the complete set, as cctbx builds them for iotbx's
//! merging statistics.
//!
//! - [`Binning`]: cctbx's `miller.binning` with `n_bins` equal-volume shells
//!   in reciprocal space between the data's d range (widened by 1e-6 of the
//!   d*² span), what `setup_binner(n_bins=...)` makes.
//! - [`CompleteSet`]: every reflection cctbx's `index_generator` would give
//!   (inside the reciprocal ASU, not systematically absent, not (0, 0, 0)),
//!   with its d*² and centric flag, so that each `complete_set()` iotbx asks
//!   for is a count over a d*² range.

use quicken_index::scale_asu::Asu;
use quicken_index::symmetry::SpaceGroup;

use crate::merging::cell::Cell;

/// cctbx's `uctbx.d_star_sq_as_d`: −1 for d*² = 0.
pub fn d_star_sq_as_d(d_star_sq: f64) -> f64 {
    if d_star_sq == 0.0 {
        -1.0
    } else {
        1.0 / d_star_sq.sqrt()
    }
}

fn sphere_volume(radius: f64) -> f64 {
    4.0 * std::f64::consts::PI * radius * radius * radius / 3.0
}

/// Resolution bins: d*² limits, bin `i` (1 to n) holding `limits[i − 1] ≤
/// d*² < limits[i]`; bin 0 is below the first limit, bin n + 1 above the
/// last.
#[derive(Debug, Clone, PartialEq)]
pub struct Binning {
    pub limits: Vec<f64>,
}

impl Binning {
    /// cctbx's `binning(unit_cell, n_bins, miller_indices)` for indices whose
    /// d*² range is `min_d_star_sq..=max_d_star_sq` (`auto_d_max_d_min`, then
    /// `init_limits` with a relative tolerance of 1e-6).
    pub fn new(n_bins: usize, min_d_star_sq: f64, max_d_star_sq: f64) -> Result<Self, String> {
        let mut d_max = 0.0;
        let mut d_min = 0.0;
        if max_d_star_sq != 0.0 {
            d_min = 1.0 / max_d_star_sq.sqrt();
        }
        if min_d_star_sq != 0.0 && min_d_star_sq != max_d_star_sq {
            d_max = 1.0 / min_d_star_sq.sqrt();
        }
        if n_bins == 0 || !positive(d_min) || !(d_max == 0.0 || d_min < d_max) {
            return Err(format!(
                "cannot bin {n_bins} shells between d*² {min_d_star_sq} and {max_d_star_sq}"
            ));
        }
        let relative_tolerance = 1e-6;
        let mut d_star_sq_min = 0.0;
        if d_max != 0.0 {
            d_star_sq_min = 1.0 / (d_max * d_max);
        }
        let mut d_star_sq_max = 1.0 / (d_min * d_min);
        let span = d_star_sq_max - d_star_sq_min;
        // GCC contracts cctbx's sums of products into fused multiply-adds
        // where the target has them, as in `Cell::d_star_sq`: on
        // linux-aarch64 three of helsinki-error-fit's 21 limits differ in the
        // last bit without, and the CC½ fit's d*² with them.
        let fused = cfg!(target_arch = "aarch64");
        if fused {
            d_star_sq_max = span.mul_add(relative_tolerance, d_star_sq_max);
            d_star_sq_min = (-span).mul_add(relative_tolerance, d_star_sq_min);
        } else {
            d_star_sq_max += span * relative_tolerance;
            d_star_sq_min -= span * relative_tolerance;
        }
        if d_star_sq_min < 0.0 {
            d_star_sq_min = 0.0;
        }
        let volume_low = sphere_volume(d_star_sq_min.sqrt());
        let volume_per_bin = (sphere_volume(d_star_sq_max.sqrt()) - volume_low) / n_bins as f64;
        let mut limits = Vec::with_capacity(n_bins + 1);
        limits.push(d_star_sq_min);
        for i in 1..n_bins {
            let volume = if fused {
                (i as f64).mul_add(volume_per_bin, volume_low)
            } else {
                volume_low + i as f64 * volume_per_bin
            };
            let r_sq = (volume * 3.0 / (4.0 * std::f64::consts::PI)).powf(2.0 / 3.0);
            limits.push(r_sq);
        }
        limits.push(d_star_sq_max);
        Ok(Self { limits })
    }

    /// The number of bins, not counting the two outside the limits.
    pub fn n_bins(&self) -> usize {
        self.limits.len() - 1
    }

    /// The bin of a reflection with this d*² (`get_i_bin`).
    pub fn bin(&self, d_star_sq: f64) -> usize {
        if d_star_sq < self.limits[0] {
            return 0;
        }
        (1..self.limits.len())
            .find(|&i| d_star_sq < self.limits[i])
            .unwrap_or(self.limits.len())
    }

    /// The low- and high-resolution d of bin `i` (`bin_d_range`).
    pub fn bin_d_range(&self, i: usize) -> (f64, f64) {
        (self.bin_d_min(i), self.bin_d_min(i + 1))
    }

    fn bin_d_min(&self, i: usize) -> f64 {
        if i == 0 || i == self.limits.len() + 1 {
            -1.0
        } else {
            d_star_sq_as_d(self.limits[i - 1])
        }
    }
}

/// The reflections a complete data set would hold, in increasing d*².
#[derive(Debug, Clone, Default)]
pub struct CompleteSet {
    d_star_sq: Vec<f64>,
    /// The number of acentric reflections among the first `i`.
    acentric_before: Vec<u32>,
}

/// Which `complete_set` iotbx asks for, and how it filters it.
#[derive(Debug, Clone, Copy)]
pub struct Query {
    /// The `d_min` given to `build_set`, before the 1e-6 tolerance.
    pub d_min: f64,
    /// `complete_set()` with no `d_min`: also keep only `d ≥ d_min (1 − ε)`.
    pub exact_d_min: bool,
    /// The `resolution_filter` limits (ignored where ≤ 0, or `None`).
    pub filter_d_max: Option<f64>,
    pub filter_d_min: Option<f64>,
}

/// The reflection counts a [`Query`] finds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Counted {
    pub all: usize,
    pub acentric: usize,
}

impl Counted {
    /// The size of the complete set with or without Friedel mates apart.
    pub fn expected(&self, anomalous: bool) -> usize {
        if anomalous {
            self.all + self.acentric
        } else {
            self.all
        }
    }
}

impl CompleteSet {
    /// Every reflection with `d ≥ d_min`, a little beyond what any query
    /// with this `d_min` keeps.
    pub fn new(cell: &Cell, group: &SpaceGroup, asu: &Asu, d_min: f64) -> Result<Self, String> {
        if !positive(d_min) {
            return Err(format!("complete set to d_min {d_min}"));
        }
        let d_star_sq_max = 1.0 / (d_min * d_min) * (1.0 + 1e-9);
        let radius = d_star_sq_max.sqrt();
        // |h| ≤ |d*| |a| for any reciprocal vector of length |d*|.
        let span = |length: f64| (radius * length).floor() as i32 + 1;
        let [ha, hb, hc] = [
            span(cell.params[0]),
            span(cell.params[1]),
            span(cell.params[2]),
        ];
        let absence = group.absence_ops();
        let mut found: Vec<(f64, bool)> = Vec::new();
        for h in -ha..=ha {
            for k in -hb..=hb {
                for l in -hc..=hc {
                    let hkl = [h, k, l];
                    if hkl == [0; 3] || !asu.is_inside(hkl) {
                        continue;
                    }
                    let d_star_sq = cell.d_star_sq(hkl);
                    if d_star_sq > d_star_sq_max || absence.is_absent(hkl) {
                        continue;
                    }
                    found.push((d_star_sq, is_centric(group, hkl)));
                }
            }
        }
        found.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut acentric_before = Vec::with_capacity(found.len() + 1);
        let mut n = 0u32;
        acentric_before.push(0);
        for &(_, centric) in &found {
            n += u32::from(!centric);
            acentric_before.push(n);
        }
        Ok(Self {
            d_star_sq: found.into_iter().map(|(q, _)| q).collect(),
            acentric_before,
        })
    }

    /// The reflections `complete_set(...)` and `resolution_filter(...)` keep.
    pub fn count(&self, q: &Query) -> Counted {
        // build_set: d_min × (1 − 1e-6), then index_generator's d*² ≤ 1/d².
        let generator_d_min = q.d_min * (1.0 - 1e-6);
        let generator_max = 1.0 / (generator_d_min * generator_d_min);
        let exact = q.d_min * (1.0 - f64::EPSILON);
        // Each test keeps a prefix or a suffix of the d*²-sorted list.
        let keep_high = |d_star_sq: f64| {
            d_star_sq <= generator_max
                && (!q.exact_d_min || d_star_sq_as_d(d_star_sq) >= exact)
                && q.filter_d_min
                    .is_none_or(|d| !positive(d) || d_star_sq.sqrt() <= 1.0 / d)
        };
        let keep_low = |d_star_sq: f64| {
            q.filter_d_max
                .is_none_or(|d| !positive(d) || d_star_sq.sqrt() >= 1.0 / d)
        };
        let lo = self.d_star_sq.partition_point(|&x| !keep_low(x));
        let hi = self.d_star_sq.partition_point(|&x| keep_high(x));
        if hi <= lo {
            return Counted {
                all: 0,
                acentric: 0,
            };
        }
        Counted {
            all: hi - lo,
            acentric: (self.acentric_before[hi] - self.acentric_before[lo]) as usize,
        }
    }
}

/// Whether reflection `hkl` is centric: some operation maps it to −`hkl`.
pub fn is_centric(group: &SpaceGroup, h: [i32; 3]) -> bool {
    group
        .ops
        .iter()
        .any(|op| (0..3).all(|j| (0..3).map(|i| h[i] * op.r[i][j]).sum::<i32>() == -h[j]))
}

/// `x > 0`, and false for NaN: cctbx's limits test "positive", and an unset
/// or NaN limit is no limit.
fn positive(x: f64) -> bool {
    x > 0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_volume_shells() {
        // d from 40 to 2 Å.
        let b = Binning::new(4, 1.0 / 1600.0, 0.25).unwrap();
        assert_eq!(b.n_bins(), 4);
        // Widened by 1e-6 of the span.
        let span = 0.25 - 1.0 / 1600.0;
        assert_eq!(b.limits[0], 1.0 / 1600.0 - span * 1e-6);
        assert_eq!(b.limits[4], 0.25 + span * 1e-6);
        // Equal volumes: r³ increases in equal steps.
        let r3: Vec<f64> = b.limits.iter().map(|q| q.powf(1.5)).collect();
        for i in 1..4 {
            let (a, c) = (r3[i] - r3[i - 1], r3[i + 1] - r3[i]);
            assert!((a - c).abs() < 1e-12, "{a} {c}");
        }
        assert_eq!(b.bin(0.0), 0);
        assert_eq!(b.bin(1.0 / 1600.0), 1);
        assert_eq!(b.bin(0.25), 4);
        assert_eq!(b.bin(1.0), 5);
        assert_eq!(b.bin(b.limits[2]), 3);
        let (lo, hi) = b.bin_d_range(1);
        assert!((lo - 40.0).abs() < 1e-2 && hi < lo);
        assert_eq!(b.bin_d_range(0).0, -1.0);
        assert!(Binning::new(0, 0.1, 0.2).is_err());
        assert!(Binning::new(3, 0.0, 0.0).is_err());
        // A single d: no d_max, bins from d*² = 0.
        assert_eq!(Binning::new(2, 0.25, 0.25).unwrap().limits[0], 0.0);
    }

    #[test]
    fn complete_set_counts() {
        // P 21 21 21: no centric-free reflections on the axes or the planes h, k
        // or l = 0 are acentric; absences are odd axial reflections.
        let cell = Cell::new([10.0, 12.0, 15.0, 90.0, 90.0, 90.0]).unwrap();
        let group = SpaceGroup::from_name("hall: P 2ac 2ab").unwrap();
        let asu = quicken_index::scale_asu::entry(" P 2ac 2ab").unwrap();
        let set = CompleteSet::new(&cell, &group, asu, 3.0).unwrap();
        let mut all = 0;
        let mut acentric = 0;
        for h in 0..=4 {
            for k in 0..=4 {
                for l in 0..=5 {
                    let hkl = [h, k, l];
                    let axial_odd = (k == 0 && l == 0 && h % 2 == 1)
                        || (h == 0 && l == 0 && k % 2 == 1)
                        || (h == 0 && k == 0 && l % 2 == 1);
                    if hkl == [0; 3] || axial_odd || cell.d(hkl) < 3.0 {
                        continue;
                    }
                    all += 1;
                    acentric += usize::from(h != 0 && k != 0 && l != 0);
                }
            }
        }
        let q = Query {
            d_min: 3.0,
            exact_d_min: false,
            filter_d_max: None,
            filter_d_min: None,
        };
        assert_eq!(set.count(&q), Counted { all, acentric });
        assert_eq!(set.count(&q).expected(true), all + acentric);
        // A shell: 5 to 3 Å.
        let shell = Query {
            filter_d_max: Some(5.0),
            filter_d_min: Some(3.0),
            ..q
        };
        let n = set.count(&shell).all;
        let direct = set
            .d_star_sq
            .iter()
            .filter(|&&x| x.sqrt() >= 0.2 && x.sqrt() <= 1.0 / 3.0)
            .count();
        assert_eq!(n, direct);
        assert!(n > 0 && n < all);
    }
}
