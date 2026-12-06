//! The merge state: per unique reflection, the sums pass 1 accumulates.
//!
//! Each reflection (a non-anomalous ASU index) holds four [`Sums`]: Friedel
//! plus and minus, each split into the two half datasets. The normal merge,
//! the anomalous merge, the half-dataset merges and the unweighted moments
//! (for σ-τ CC½) are all sums over some of the four, so one pass serves them
//! all and nothing is kept per observation.
//!
//! The state is plain data: the cell, the space group, the settings that
//! fixed which observations were added, the crystals seen and the table. It
//! can be written out and added to as it is (merge plan, "Merge state as a
//! file").

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use super::cell::Cell;

/// The state layout version, for when the state is written to a file.
pub const STATE_VERSION: u32 = 1;

/// cctbx's `sigma_dynamic_range`: `merge_equivalents` leaves out of a group's
/// mean every observation with σ ≤ this × the group's largest σ.
pub const SIGMA_DYNAMIC_RANGE: f64 = 1e-6;

/// The sums over one set of observations of a reflection.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Sums {
    /// The number of observations.
    pub n: u64,
    /// Σw, with w = 1/σ².
    pub sum_w: f64,
    /// ΣwI.
    pub sum_wi: f64,
    /// Σw², for the weighted variance (gsl's `wvariance`).
    pub sum_w2: f64,
    /// Σw(I − ⟨I⟩)², about the weighted mean ⟨I⟩ = ΣwI / Σw.
    pub wm2: f64,
    /// ΣI.
    pub sum_i: f64,
    /// Σ(I − Ī)², about the unweighted mean Ī = ΣI / n.
    pub m2: f64,
    /// ΣI/σ.
    pub sum_i_over_sigma: f64,
}

impl Sums {
    /// Add one observation. The spreads about the means are updated as
    /// Welford's (unweighted) and West's (weighted) algorithms do: a plain
    /// ΣI² would cancel at multiplicities in the thousands.
    #[inline]
    pub fn add(&mut self, intensity: f64, sigma: f64) {
        // cctbx weights by 1/σ².
        let weight = 1.0 / (sigma * sigma);
        let (mean, wmean) = (self.mean(), self.weighted_mean());
        self.n += 1;
        self.sum_i += intensity;
        self.m2 += (intensity - mean) * (intensity - self.mean());
        self.sum_w += weight;
        self.sum_wi += weight * intensity;
        self.sum_w2 += weight * weight;
        self.wm2 += weight * (intensity - wmean) * (intensity - self.weighted_mean());
        self.sum_i_over_sigma += intensity / sigma;
    }

    /// Take out one observation that [`Self::add`] put in: the updates run
    /// backwards.
    pub fn remove(&mut self, intensity: f64, sigma: f64) {
        if self.n <= 1 {
            *self = Sums::default();
            return;
        }
        let weight = 1.0 / (sigma * sigma);
        let (mean, wmean) = (self.mean(), self.weighted_mean());
        self.n -= 1;
        self.sum_i -= intensity;
        self.m2 -= (intensity - mean) * (intensity - self.mean());
        self.sum_w -= weight;
        self.sum_wi -= weight * intensity;
        self.sum_w2 -= weight * weight;
        self.wm2 -= weight * (intensity - wmean) * (intensity - self.weighted_mean());
        self.sum_i_over_sigma -= intensity / sigma;
        // Rounding must not leave a spread below zero.
        self.m2 = self.m2.max(0.0);
        self.wm2 = self.wm2.max(0.0);
    }

    /// The unweighted mean ΣI / n (0 for no observations).
    #[inline]
    pub fn mean(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.sum_i / self.n as f64
        }
    }

    /// The weighted mean ΣwI / Σw (0 for no observations).
    #[inline]
    pub fn weighted_mean(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.sum_wi / self.sum_w
        }
    }

    /// Add another set's sums (the pairwise rule for the spreads).
    #[inline]
    pub fn absorb(&mut self, other: &Sums) {
        if other.n == 0 {
            return;
        }
        if self.n == 0 {
            *self = *other;
            return;
        }
        let (n1, n2) = (self.n as f64, other.n as f64);
        let delta = other.mean() - self.mean();
        self.m2 += other.m2 + delta * delta * (n1 * n2 / (n1 + n2));
        let (w1, w2) = (self.sum_w, other.sum_w);
        let wdelta = other.weighted_mean() - self.weighted_mean();
        self.wm2 += other.wm2 + wdelta * wdelta * (w1 * w2 / (w1 + w2));
        self.n += other.n;
        self.sum_i += other.sum_i;
        self.sum_w += other.sum_w;
        self.sum_wi += other.sum_wi;
        self.sum_w2 += other.sum_w2;
        self.sum_i_over_sigma += other.sum_i_over_sigma;
    }

    /// The sums of both sets.
    pub fn plus(mut self, other: &Sums) -> Sums {
        self.absorb(other);
        self
    }
}

/// One unique reflection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Reflection {
    /// The non-anomalous ASU index.
    pub asu: [i32; 3],
    /// The sums by Friedel sign and half: index `2 × minus + half`.
    pub sums: [Sums; 4],
    /// The smallest and largest observation weight, to tell whether cctbx's
    /// σ dynamic-range rule would have dropped any ([`Self::exceeds_dynamic_range`]).
    pub w_min: f64,
    pub w_max: f64,
    /// The balanced split's open pair, per Friedel sign (bit 0 plus, bit 1
    /// minus): the pair bit of the sign's last observation, which opens a pair
    /// where the sign's count is odd ([`Table::absorb_balanced`]).
    pub open: u8,
    /// The balanced split's last Friedel-minus observation (I, σ), which
    /// [`Table::settle_balanced`] may move to the other half.
    pub last_minus: [f64; 2],
}

impl Reflection {
    fn new(asu: [i32; 3]) -> Self {
        Self {
            asu,
            sums: [Sums::default(); 4],
            w_min: f64::INFINITY,
            w_max: 0.0,
            open: 0,
            last_minus: [0.0; 2],
        }
    }

    /// Add one observation to the sums of its Friedel sign and half.
    #[inline]
    pub fn add(&mut self, minus: bool, half: u8, intensity: f64, sigma: f64) {
        self.sums[2 * usize::from(minus) + usize::from(half & 1)].add(intensity, sigma);
        self.note_weight(sigma);
    }

    /// Widen the weight range for an observation of σ `sigma`.
    #[inline]
    fn note_weight(&mut self, sigma: f64) {
        let weight = 1.0 / (sigma * sigma);
        self.w_min = self.w_min.min(weight);
        self.w_max = self.w_max.max(weight);
    }

    /// The observations of one Friedel sign, both halves.
    #[inline]
    pub fn count(&self, minus: bool) -> u64 {
        let i = 2 * usize::from(minus);
        self.sums[i].n + self.sums[i + 1].n
    }

    fn absorb(&mut self, other: &Reflection) {
        for (mine, theirs) in self.sums.iter_mut().zip(&other.sums) {
            mine.absorb(theirs);
        }
        self.w_min = self.w_min.min(other.w_min);
        self.w_max = self.w_max.max(other.w_max);
    }

    /// The Friedel-plus (`false`) or Friedel-minus sums, both halves.
    pub fn friedel(&self, minus: bool) -> Sums {
        let i = 2 * usize::from(minus);
        self.sums[i].plus(&self.sums[i + 1])
    }

    /// Every observation's sums.
    pub fn all(&self) -> Sums {
        self.friedel(false).plus(&self.friedel(true))
    }

    /// Whether the reflection holds an observation cctbx would have left out
    /// of a mean: σ ≤ [`SIGMA_DYNAMIC_RANGE`] × the largest σ. The streaming
    /// sums include it (see [`State::dynamic_range_reflections`]).
    pub fn exceeds_dynamic_range(&self) -> bool {
        // σ_min ≤ r σ_max  ⇔  w_max ≥ w_min / r².
        self.w_max * (SIGMA_DYNAMIC_RANGE * SIGMA_DYNAMIC_RANGE) >= self.w_min
    }
}

/// A hasher for packed Miller indices: one multiply and a fold.
#[derive(Debug, Default, Clone, Copy)]
pub struct IndexHasher(u64);

impl Hasher for IndexHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }
    fn write_u64(&mut self, key: u64) {
        let x = (self.0 ^ key).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = x ^ (x >> 29);
    }
}

/// The largest |h|, |k| or |l| a table holds.
pub const MAX_INDEX: i32 = (1 << 20) - 1;

/// `hkl` packed into 63 bits, or `None` beyond [`MAX_INDEX`].
#[inline]
fn pack([h, k, l]: [i32; 3]) -> Option<u64> {
    let field = |x: i32| (x.abs() <= MAX_INDEX).then(|| (x + (1 << 20)) as u64);
    Some(field(h)? | field(k)? << 21 | field(l)? << 42)
}

/// Unique reflections, in the order they were first added. The order (so
/// each reflection's slot) depends only on the order of the additions.
#[derive(Debug, Clone, Default)]
pub struct Table {
    reflections: Vec<Reflection>,
    slots: HashMap<u64, u32, BuildHasherDefault<IndexHasher>>,
}

impl Table {
    /// The reflections, in slot order.
    pub fn reflections(&self) -> &[Reflection] {
        &self.reflections
    }

    pub fn len(&self) -> usize {
        self.reflections.len()
    }

    pub fn is_empty(&self) -> bool {
        self.reflections.is_empty()
    }

    /// The reflection with ASU index `asu`, added if new.
    #[inline]
    pub fn entry(&mut self, asu: [i32; 3]) -> Result<&mut Reflection, String> {
        let slot = self.slot(asu)?;
        Ok(&mut self.reflections[slot])
    }

    /// The slot of the reflection with ASU index `asu`, added if new.
    #[inline]
    pub fn slot(&mut self, asu: [i32; 3]) -> Result<usize, String> {
        let key =
            pack(asu).ok_or_else(|| format!("Miller index {asu:?} is beyond ±{MAX_INDEX}"))?;
        let next = self.reflections.len();
        let slot = *self.slots.entry(key).or_insert(next as u32) as usize;
        if slot == next {
            if next >= u32::MAX as usize {
                return Err("more than 2³² unique reflections".into());
            }
            self.reflections.push(Reflection::new(asu));
        }
        Ok(slot)
    }

    /// The reflection in `slot`.
    #[inline]
    pub fn at_mut(&mut self, slot: usize) -> &mut Reflection {
        &mut self.reflections[slot]
    }

    /// The reflection with ASU index `asu`, if present.
    pub fn get(&self, asu: [i32; 3]) -> Option<&Reflection> {
        Some(&self.reflections[self.find(asu)?])
    }

    /// The slot of the reflection with ASU index `asu`, if present.
    pub fn find(&self, asu: [i32; 3]) -> Option<usize> {
        Some(*self.slots.get(&pack(asu)?)? as usize)
    }

    /// Add another table's sums, its new reflections in its slot order.
    /// Returns the slot each of `other`'s reflections has here.
    pub fn absorb(&mut self, other: &Table) -> Result<Vec<u32>, String> {
        other
            .reflections
            .iter()
            .map(|reflection| {
                let slot = self.slot(reflection.asu)?;
                self.reflections[slot].absorb(reflection);
                Ok(slot as u32)
            })
            .collect()
    }

    /// [`Self::absorb`] for the balanced split: a block's table and its
    /// [`Pending`] split state. Returns the slots, as [`Self::absorb`], and per
    /// reflection of `other` how its block observations were placed: for
    /// Friedel sign s, bit 2s is set where the table held an odd count of the
    /// sign (the block's pairing is the odd variant), and bit 2s + 1 is the
    /// half of the block's first observation of the sign.
    ///
    /// The split: each reflection and sign's observations, in input order,
    /// pair up as positions (0, 1), (2, 3), …; the pair's first observation
    /// goes to the half its [`pair_bit`] names and the second to the other. A
    /// block cannot know whether its first observation of a sign starts a pair
    /// or completes the table's open one, so it keeps that observation apart
    /// and sums the rest both ways ([`Pending::add`]); here the table's count
    /// decides, and the open pair's bit ([`Reflection::open`]) places the
    /// first observation. The result does not depend on the blocks.
    pub fn absorb_balanced(
        &mut self,
        other: &Table,
        pending: &Balancing,
    ) -> Result<(Vec<u32>, Vec<u8>), String> {
        let mut slots = Vec::with_capacity(other.len());
        let mut codes = Vec::with_capacity(other.len());
        for (local, reflection) in other.reflections.iter().enumerate() {
            let slot = self.slot(reflection.asu)?;
            let p = &pending.pending[local];
            let mine = &mut self.reflections[slot];
            let mut theirs = *reflection;
            let mut code = 0u8;
            for s in 0..2 {
                let [intensity, sigma] = p.first[s];
                if sigma == 0.0 {
                    continue;
                }
                let minus = s == 1;
                let first_half = if mine.count(minus) & 1 == 0 {
                    p.bits[s] & 1
                } else {
                    // The odd variant; the first observation completes the open pair.
                    if p.odd != 0 {
                        let odd = &pending.odd[p.odd as usize - 1][s];
                        theirs.sums[2 * s] = odd[0];
                        theirs.sums[2 * s + 1] = odd[1];
                    }
                    code |= 1 << (2 * s);
                    1 - (mine.open >> s & 1)
                };
                theirs.sums[2 * s + usize::from(first_half)].add(intensity, sigma);
                code |= first_half << (2 * s + 1);
                // The last observation's bit: the open pair, if the count is now odd.
                mine.open = (mine.open & !(1 << s)) | ((p.bits[s] >> 1 & 1) << s);
            }
            if p.first[1][1] != 0.0 {
                mine.last_minus = p.last_minus;
            }
            mine.absorb(&theirs);
            slots.push(slot as u32);
            codes.push(code);
        }
        Ok((slots, codes))
    }

    /// End the balanced split. Where both Friedel signs of a reflection end
    /// on an open pair and the two open observations are in the same half,
    /// move the minus sign's to the other half, so that every reflection of
    /// two or more observations has both halves, as cctbx's normal split
    /// (each sign still within one observation). Returns the ASU indices of
    /// the reflections whose last minus observation moved.
    pub fn settle_balanced(&mut self) -> Vec<[i32; 3]> {
        let mut moved = Vec::new();
        for r in &mut self.reflections {
            if r.count(false) & 1 == 0 || r.count(true) & 1 == 0 {
                continue;
            }
            let half = usize::from(r.open >> 1 & 1);
            if usize::from(r.open & 1) != half {
                continue;
            }
            let [intensity, sigma] = r.last_minus;
            r.sums[2 + half].remove(intensity, sigma);
            r.sums[3 - half].add(intensity, sigma);
            r.open ^= 2;
            moved.push(r.asu);
        }
        moved
    }

    /// Empty the table, keeping its allocations.
    pub fn clear(&mut self) {
        self.reflections.clear();
        self.slots.clear();
    }
}

/// An observation's pair bit in the balanced split: a fixed hash of its
/// reflection, Friedel sign, intensity and σ, and the split seed. The first
/// observation of each pair goes to the half it names. It depends on nothing
/// but the observation, so the split is the same whatever the blocks.
#[inline]
pub fn pair_bit(asu: [i32; 3], minus: bool, intensity: f64, sigma: f64, seed: u64) -> u8 {
    let mut z = pack(asu).unwrap_or(0) ^ u64::from(minus) << 63;
    for x in [intensity.to_bits(), sigma.to_bits(), seed] {
        // splitmix64's finaliser on the running value.
        z = (z ^ x).wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
    }
    (z & 1) as u8
}

/// A block's balanced-split state for one reflection, beside its table
/// entry, whose sums hold the block's observations after the first of each
/// sign paired as if the table's count of the sign is even.
#[derive(Debug, Clone, Copy, Default)]
pub struct Pending {
    /// Per Friedel sign, the block's first observation (I, σ); σ = 0 for none.
    first: [[f64; 2]; 2],
    /// Per sign: bit 0 the first observation's pair bit, bit 1 the last's.
    bits: [u8; 2],
    /// 1 + the index of the odd-variant sums in [`Balancing::odd`], or 0
    /// while the block has at most one observation of each sign.
    odd: u32,
    /// The block's last Friedel-minus observation (I, σ).
    last_minus: [f64; 2],
}

/// A block's balanced-split state: a [`Pending`] per reflection of its table,
/// and the odd-variant sums (per sign, by half) of the reflections it holds
/// more than once.
#[derive(Debug, Clone, Default)]
pub struct Balancing {
    pending: Vec<Pending>,
    odd: Vec<[[Sums; 2]; 2]>,
}

impl Balancing {
    /// Add one observation of the reflection in `slot` of the block's `table`.
    /// Returns where it went: bit 0 its half if the table's count of the sign
    /// is even, bit 1 if odd, bit 2 set for the block's first observation of
    /// the sign (placed when the block is absorbed).
    pub fn add(
        &mut self,
        table: &mut Table,
        slot: usize,
        minus: bool,
        intensity: f64,
        sigma: f64,
        bit: u8,
    ) -> u8 {
        if self.pending.len() <= slot {
            self.pending.resize(slot + 1, Pending::default());
        }
        let r = table.at_mut(slot);
        let p = &mut self.pending[slot];
        let s = usize::from(minus);
        if minus {
            p.last_minus = [intensity, sigma];
        }
        if p.first[s][1] == 0.0 {
            p.first[s] = [intensity, sigma];
            p.bits[s] = bit | bit << 1;
            r.note_weight(sigma);
            return 4;
        }
        // The k-th (k ≥ 1) observation of the sign in the block; its global
        // position is g + k. At an even position it opens a pair (its own
        // bit), at an odd one it completes the previous observation's.
        let k = 1 + r.count(minus);
        let prev = p.bits[s] >> 1 & 1;
        let (even, odd) = if k & 1 == 1 {
            (1 - prev, bit)
        } else {
            (bit, 1 - prev)
        };
        r.add(minus, even, intensity, sigma);
        if p.odd == 0 {
            self.odd.push(Default::default());
            p.odd = self.odd.len() as u32;
        }
        self.odd[p.odd as usize - 1][s][usize::from(odd)].add(intensity, sigma);
        p.bits[s] = (p.bits[s] & 1) | bit << 1;
        even | odd << 1
    }
}

/// How observations are split into half datasets (`merging.split`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Split {
    /// Within each reflection and Friedel sign, observations pair up in
    /// input order and each pair splits one to each half, the way round a
    /// hash of its first observation picks ([`Table::absorb_balanced`]);
    /// where both signs end on an unpaired observation in the same half, the
    /// minus one moves ([`Table::settle_balanced`]). Each sign then has n/2
    /// each, within one, as cctbx's `split_unmerged`, and every reflection
    /// with two or more has both halves.
    Balanced,
    /// Each crystal to the half a hash of its identifier picks: halves share
    /// no crystal, but a reflection seen by crystals of one half only has an
    /// empty half.
    Crystal,
}

/// What the per-observation filter did, summed over the input.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Counts {
    /// Rows read.
    pub rows: u64,
    /// Rows not assigned to an experiment (`id < 0`).
    pub unassigned: u64,
    /// Rows with a `bad_for_scaling` flag (excluded, or a scaling outlier).
    pub bad_for_scaling: u64,
    /// Rows with an inverse scale factor ≤ 0.
    pub nonpositive_scale: u64,
    /// Rows with a variance (or σ, in a group table) ≤ 0.
    pub nonpositive_variance: u64,
    /// Rows with a partiality that is not > 0.
    pub zero_partiality: u64,
    /// Rows summed into another partial of the same reflection.
    pub combined_partials: u64,
    /// Rows below the partiality threshold (after combining).
    pub below_partiality: u64,
    /// Observations merged.
    pub observations: u64,
}

impl Counts {
    pub fn add(&mut self, other: &Counts) {
        self.rows += other.rows;
        self.unassigned += other.unassigned;
        self.bad_for_scaling += other.bad_for_scaling;
        self.nonpositive_scale += other.nonpositive_scale;
        self.nonpositive_variance += other.nonpositive_variance;
        self.zero_partiality += other.zero_partiality;
        self.combined_partials += other.combined_partials;
        self.below_partiality += other.below_partiality;
        self.observations += other.observations;
    }
}

/// The settings that decide which observations a state holds. They are fixed
/// when the first observation is added.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Selection {
    /// Observations with a (combined) partiality below this are left out.
    pub partiality_threshold: f64,
    /// Whether partials with the same `partial_id` are combined first.
    pub combine_partials: bool,
    /// How observations are split into half datasets (`merging.split`).
    pub split: Split,
    /// Which fixed half-dataset split (`merging.split_seed`; 0 by default).
    pub split_seed: u64,
}

/// The merge state after pass 1.
#[derive(Debug, Clone)]
pub struct State {
    /// [`STATE_VERSION`].
    pub version: u32,
    /// The cell d is computed from: `best_unit_cell`, or the median cell of
    /// the input, made compatible with the space group as cctbx does
    /// ([`Cell::symmetrized`]).
    pub unit_cell: [f64; 6],
    /// The space group's Hall symbol.
    pub space_group_hall: String,
    /// Whether Friedel mates are reported separately (`anomalous`). The sums
    /// are kept by Friedel sign either way.
    pub anomalous: bool,
    pub selection: Selection,
    /// The identifiers of the crystals added, in input order.
    pub identifiers: Vec<String>,
    /// The wavelength of the first experiment (Å); every other is within
    /// `wavelength_tolerance` of it.
    pub wavelength: f64,
    pub counts: Counts,
    /// The smallest and largest d*² of the observations' own (unmapped)
    /// indices, `None` before the first. cctbx bins the merging statistics
    /// over this range of the unmerged array; where the cell's symmetry is
    /// broken in the last bit (a median cell), it differs from the range of
    /// the ASU indices by an ulp, and so do the shell limits.
    pub observed_d_star_sq: Option<[f64; 2]>,
    pub table: Table,
}

/// Merged intensities: one row per unique index, in slot order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Merged {
    pub hkl: Vec<[i32; 3]>,
    /// The inverse-variance weighted mean, ΣwI / Σw.
    pub intensity: Vec<f64>,
    /// (Σw)^-½.
    pub sigma: Vec<f64>,
    /// The number of observations.
    pub n: Vec<u64>,
}

impl Merged {
    fn push(&mut self, hkl: [i32; 3], sums: &Sums) {
        if sums.n == 0 {
            return;
        }
        self.hkl.push(hkl);
        self.intensity.push(sums.sum_wi / sums.sum_w);
        self.sigma.push((1.0 / sums.sum_w).sqrt());
        self.n.push(sums.n);
    }
}

/// A resolution range: reflections with `d_min < d < d_max` are inside, as
/// DIALS' filter removes `d <= d_min` and `d >= d_max`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Resolution {
    pub d_min: Option<f64>,
    pub d_max: Option<f64>,
}

impl Resolution {
    pub fn contains(&self, d: f64) -> bool {
        self.d_min.is_none_or(|limit| d > limit) && self.d_max.is_none_or(|limit| d < limit)
    }
}

impl State {
    /// The state's cell.
    pub fn cell(&self) -> Result<Cell, String> {
        Cell::new(self.unit_cell)
    }

    /// The merged intensities inside `resolution`, as cctbx's
    /// `merge_equivalents(use_internal_variance=False)`: with `anomalous`, a
    /// row for each Friedel sign that was observed, the minus side at the
    /// negated ASU index; otherwise one row per reflection.
    ///
    /// The resolution limits select reflections here, by the d of the ASU
    /// index, not observations when they are read: a state holds every
    /// resolution.
    pub fn merged(&self, anomalous: bool, resolution: Resolution) -> Result<Merged, String> {
        let cell = self.cell()?;
        let mut merged = Merged::default();
        for r in self.table.reflections() {
            if !resolution.contains(cell.d(r.asu)) {
                continue;
            }
            if anomalous {
                merged.push(r.asu, &r.friedel(false));
                merged.push(r.asu.map(|x| -x), &r.friedel(true));
            } else {
                merged.push(r.asu, &r.all());
            }
        }
        Ok(merged)
    }

    /// The number of reflections where cctbx's σ dynamic-range rule would
    /// have left observations out of a mean. quicken's sums include them: a
    /// documented difference from DIALS, which needs an observation with a σ
    /// a million times smaller than another of the same reflection.
    pub fn dynamic_range_reflections(&self) -> usize {
        self.table
            .reflections()
            .iter()
            .filter(|r| r.exceeds_dynamic_range())
            .count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sums(values: &[(f64, f64)]) -> Sums {
        let mut s = Sums::default();
        for &(i, sigma) in values {
            s.add(i, sigma);
        }
        s
    }

    #[test]
    fn sums_are_the_moments() {
        // (I, σ): weights 0.25, 4, 1 and 16.
        let obs = [(10.0, 2.0), (14.0, 0.5), (-2.0, 1.0), (7.5, 0.25)];
        let s = sums(&obs);
        assert_eq!(s.n, 4);
        assert_eq!(s.sum_w, 21.25);
        assert_eq!(s.sum_wi, 2.5 + 56.0 - 2.0 + 120.0);
        assert_eq!(s.sum_w2, 0.0625 + 16.0 + 1.0 + 256.0);
        assert_eq!(s.sum_i, 29.5);
        assert_eq!(s.sum_i_over_sigma, 5.0 + 28.0 - 2.0 + 30.0);
        let mean = 29.5 / 4.0;
        assert_eq!(s.mean(), mean);
        let m2: f64 = obs.iter().map(|(i, _)| (i - mean) * (i - mean)).sum();
        assert!((s.m2 - m2).abs() < 1e-12);
        let wmean = 176.5 / 21.25;
        assert_eq!(s.weighted_mean(), wmean);
        let wm2: f64 = obs
            .iter()
            .map(|(i, sigma)| (i - wmean) * (i - wmean) / (sigma * sigma))
            .sum();
        assert!((s.wm2 - wm2).abs() < 1e-12 * wm2, "{} {wm2}", s.wm2);
        assert_eq!(Sums::default().mean(), 0.0);
        assert_eq!(Sums::default().weighted_mean(), 0.0);
    }

    #[test]
    fn absorbing_matches_adding() {
        let obs: Vec<(f64, f64)> = (0..2000)
            .map(|k| {
                let x = f64::from(k);
                (1e6 + (x * 0.37).sin() * 50.0, 1.0 + x % 7.0)
            })
            .collect();
        let whole = sums(&obs);
        let close = |a: f64, b: f64, rtol: f64| (a - b).abs() <= rtol * b.abs();
        for split in [0, 1, 700, 1999, 2000] {
            let mut a = sums(&obs[..split]);
            a.absorb(&sums(&obs[split..]));
            assert_eq!(a.n, whole.n);
            assert!(close(a.sum_w, whole.sum_w, 1e-12));
            assert!(close(a.sum_wi, whole.sum_wi, 1e-12));
            assert!(close(a.sum_w2, whole.sum_w2, 1e-12));
            assert!(close(a.sum_i, whole.sum_i, 1e-12));
            assert!(close(a.sum_i_over_sigma, whole.sum_i_over_sigma, 1e-12));
            // The spread is 1e-5 of the mean: a plain ΣI² would lose it.
            assert!(close(a.m2, whole.m2, 1e-9), "{split}");
            assert!(close(a.wm2, whole.wm2, 1e-9), "{split}");
        }
        // Absorbing into or from nothing is exact.
        let mut empty = Sums::default();
        empty.absorb(&whole);
        assert_eq!(empty, whole);
        let mut same = whole;
        same.absorb(&Sums::default());
        assert_eq!(same, whole);
    }

    #[test]
    fn table_keeps_first_seen_order() {
        let mut t = Table::default();
        t.entry([1, 2, 3]).unwrap().add(false, 0, 10.0, 1.0);
        t.entry([0, 0, 4]).unwrap().add(true, 1, 20.0, 2.0);
        t.entry([1, 2, 3]).unwrap().add(false, 1, 30.0, 1.0);
        assert_eq!(t.len(), 2);
        assert_eq!(t.reflections()[0].asu, [1, 2, 3]);
        assert_eq!(t.reflections()[0].all().n, 2);
        assert_eq!(t.get([0, 0, 4]).unwrap().friedel(true).n, 1);
        assert!(t.get([9, 9, 9]).is_none());
        assert_eq!(t.find([0, 0, 4]), Some(1));
        assert!(t.entry([1 << 20, 0, 0]).is_err());
        assert!(t.entry([-MAX_INDEX, MAX_INDEX, 0]).is_ok());

        let mut other = Table::default();
        other.entry([5, 5, 5]).unwrap().add(false, 0, 1.0, 1.0);
        other.entry([1, 2, 3]).unwrap().add(true, 0, 50.0, 0.5);
        assert_eq!(t.absorb(&other).unwrap(), [3, 0]);
        let order: Vec<_> = t.reflections().iter().map(|r| r.asu).collect();
        assert_eq!(
            order,
            [[1, 2, 3], [0, 0, 4], [-MAX_INDEX, MAX_INDEX, 0], [5, 5, 5]]
        );
        let r = t.get([1, 2, 3]).unwrap();
        assert_eq!((r.all().n, r.friedel(true).n), (3, 1));
        assert_eq!((r.w_min, r.w_max), (1.0, 4.0));
    }

    fn state(table: Table) -> State {
        State {
            version: STATE_VERSION,
            unit_cell: [10.0, 10.0, 10.0, 90.0, 90.0, 90.0],
            space_group_hall: "P 1".into(),
            anomalous: true,
            selection: Selection {
                partiality_threshold: 0.4,
                combine_partials: true,
                split: Split::Balanced,
                split_seed: 0,
            },
            identifiers: vec![],
            wavelength: 1.0,
            counts: Counts::default(),
            observed_d_star_sq: None,
            table,
        }
    }

    #[test]
    fn merged_views() {
        let mut t = Table::default();
        // d = 10/√14 ≈ 2.67 Å: both Friedel signs. (I, σ): weights 1, 4, 4.
        let r = t.entry([1, 2, 3]).unwrap();
        r.add(false, 0, 10.0, 1.0);
        r.add(false, 1, 20.0, 0.5);
        r.add(true, 0, 40.0, 0.5);
        // d = 2.5 Å: plus only.
        t.entry([0, 0, 4]).unwrap().add(false, 0, 7.0, 2.0);
        let s = state(t);
        let all = Resolution::default();
        let normal = s.merged(false, all).unwrap();
        assert_eq!(normal.hkl, [[1, 2, 3], [0, 0, 4]]);
        assert_eq!(normal.intensity, [(10.0 + 80.0 + 160.0) / 9.0, 7.0]);
        assert_eq!(normal.sigma, [(1.0f64 / 9.0).sqrt(), 2.0]);
        assert_eq!(normal.n, [3, 1]);
        let anomalous = s.merged(true, all).unwrap();
        assert_eq!(anomalous.hkl, [[1, 2, 3], [-1, -2, -3], [0, 0, 4]]);
        assert_eq!(anomalous.intensity, [90.0 / 5.0, 40.0, 7.0]);
        assert_eq!(anomalous.n, [2, 1, 1]);
        // The limits are exclusive, as DIALS' filter.
        let cut = |d_min, d_max| s.merged(false, Resolution { d_min, d_max }).unwrap().hkl;
        assert_eq!(cut(Some(2.5), None), [[1, 2, 3]]);
        assert_eq!(cut(Some(2.4), None).len(), 2);
        assert_eq!(cut(None, Some(2.6)), [[0, 0, 4]]);
        assert!(cut(Some(2.5), Some(2.6)).is_empty());
    }

    #[test]
    fn dynamic_range_is_flagged() {
        let mut t = Table::default();
        let r = t.entry([1, 0, 0]).unwrap();
        // σ ratios 1e-5 (kept by cctbx) and 5e-7 (left out).
        r.add(false, 0, 1.0, 1.0);
        r.add(false, 0, 1.0, 1e-5);
        let r = t.entry([2, 0, 0]).unwrap();
        r.add(false, 0, 1.0, 1.0);
        r.add(true, 1, 1.0, 5e-7);
        assert_eq!(state(t).dynamic_range_reflections(), 1);
    }
}
