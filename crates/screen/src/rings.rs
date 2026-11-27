//! Powder rings, ice and the beam-centre offset from rings (docs/spotfinding.md §4).
//!
//! Everything is binned by radius about the header beam centre, in [`BIN_PX`]-pixel
//! bins, and by azimuth. Two independent ring detectors:
//!
//! - **Background profile:** the mean pixel value per radial bin and per sector, from
//!   every [`ROW_STEP`]th row. A ring is a narrow peak above the local baseline in most
//!   sectors. This sees continuous rings, which the local threshold does not (a ring
//!   wider than the threshold window raises its own local mean).
//! - **Spots:** spot centroids per radial bin. A ring is a radial concentration of
//!   spots with high *azimuthal coverage* (fraction of the possible φ bins occupied).
//!   This sees spotty rings (ice, salt) and rejects Bragg spots.
//!
//! The beam-centre offset comes from all rings at once: an offset `(dx, dy)` shows as
//! `r(φ) ≈ R + dx·cos φ + dy·sin φ`, linear in `(dx, dy, R₁ … Rₖ)`. Spot rings give
//! one observation per spot; profile rings give one per sector (the ring's peak radius
//! in that sector). Valid while the offset is small against the radius.

use std::f64::consts::{PI, TAU};

/// Radial bin width (px).
pub const BIN_PX: f64 = 2.0;
/// Profile sectors.
pub const SECTORS: usize = 16;
/// φ bins for spot coverage.
const PHI_BINS: usize = 64;
/// The profile samples every `ROW_STEP`th row.
pub const ROW_STEP: usize = 4;
/// Baseline window: bins `b ± [GAP, HALF]` around bin `b`.
const GAP: usize = 4;
const HALF: usize = 14;

/// A frame's offset is reported only when its standard error (px) and the rings'
/// RMS residual (px) are at most these: points that do not lie on circles (bright
/// sectors, arcs at the detector corners) give no offset.
const MAX_OFFSET_SIGMA: f64 = 0.5;
const MAX_RING_RMS: f64 = 1.5;

/// The strongest hexagonal ice (Ih) lines, Å: (100), (002), (101), (102), (110).
pub const ICE_D: [f64; 5] = [3.897, 3.669, 3.441, 2.671, 2.249];

/// Ring detection settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RingParams {
    /// Profile: minimum significance and relative excess of a bin over its baseline,
    /// and the fraction of usable sectors that must show it.
    pub profile_z: f64,
    pub profile_excess: f64,
    pub profile_coverage: f64,
    /// Spots: minimum significance of a 3-bin spot count over its baseline, spots,
    /// and azimuthal coverage (fraction of possible φ bins, and absolute).
    pub spot_z: f64,
    pub spot_min: u32,
    pub spot_coverage: f64,
    pub spot_min_phi: u32,
    /// Largest beam-centre offset (px) the fit looks for: rings are searched within
    /// this of their radius about the header centre.
    pub max_offset: f64,
}

impl Default for RingParams {
    fn default() -> Self {
        RingParams {
            profile_z: 13.0,
            profile_excess: 0.1,
            profile_coverage: 0.6,
            spot_z: 7.0,
            spot_min: 10,
            spot_coverage: 0.3,
            spot_min_phi: 8,
            max_offset: 16.0,
        }
    }
}

/// The detector's radial binning about the header beam centre, fixed for a dataset.
#[derive(Debug, Clone)]
pub struct RingGeometry {
    width: usize,
    height: usize,
    pub centre: (f64, f64),
    n_bins: usize,
    /// Per sampled pixel (rows `0, ROW_STEP, …`): `bin·SECTORS + sector`, or `u32::MAX`
    /// when statically masked or beyond the last bin.
    cell: Vec<u32>,
    /// Mean `1/d` (Å⁻¹) of each bin (NaN when it has no usable pixels).
    s: Vec<f64>,
    /// The φ bins each radial bin covers on usable pixels.
    phi_possible: Vec<u64>,
    params: RingParams,
}

/// One frame's background profile: sums and counts per `(bin, sector)`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Profile {
    pub sum: Vec<u64>,
    pub count: Vec<u32>,
}

/// A detected ring.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ring {
    /// Radius (px) about the header centre.
    pub radius: f64,
    /// Resolution (Å).
    pub d: f64,
    /// Significance of the detection.
    pub z: f64,
    /// Fraction of the possible sectors (profile) or φ bins (spots) showing it.
    pub coverage: f64,
    pub from_profile: bool,
    pub from_spots: bool,
}

/// A beam-centre offset from ring fits, px (`fast`, `slow`), with its standard error.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Offset {
    pub dx: f64,
    pub dy: f64,
    pub sigma: f64,
    /// RMS residual (px) of the observations used.
    pub rms: f64,
    /// Observations used.
    pub n: usize,
}

/// Per-frame ring results.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FrameRings {
    pub rings: Vec<Ring>,
    /// Fraction of the [`ICE_D`] lines on the detector that have a ring (NaN when none
    /// are on the detector).
    pub ice_score: f64,
    /// Mean counts per sampled usable pixel.
    pub background: f64,
    pub offset: Option<Offset>,
}

fn phi_bin(phi: f64) -> usize {
    (((phi + PI) / TAU * PHI_BINS as f64) as usize).min(PHI_BINS - 1)
}

fn sector_of(phi: f64) -> usize {
    (((phi + PI) / TAU * SECTORS as f64) as usize).min(SECTORS - 1)
}

/// The centre angle of sector `s`.
fn sector_phi(s: usize) -> f64 {
    -PI + (s as f64 + 0.5) * TAU / SECTORS as f64
}

/// The median of `v` (NaN if empty). Reorders `v`.
fn median(v: &mut [f64]) -> f64 {
    crate::shape::median(v)
}

impl RingGeometry {
    /// `d_at(x, y)` is the resolution (Å) at pixel coordinate `(x, y)` (pixel centres
    /// at `+0.5`); `static_mask` marks usable pixels.
    pub fn new(
        width: usize,
        height: usize,
        centre: (f64, f64),
        static_mask: Option<&[bool]>,
        d_at: impl Fn(f64, f64) -> f64,
        params: RingParams,
    ) -> RingGeometry {
        let usable = |i: usize| static_mask.is_none_or(|m| m[i]);
        let radius = |x: usize, y: usize| {
            let (dx, dy) = (x as f64 + 0.5 - centre.0, y as f64 + 0.5 - centre.1);
            (dx.hypot(dy), dy.atan2(dx))
        };
        // The farthest corner sets the number of bins.
        let r_max = [(0, 0), (width, 0), (0, height), (width, height)]
            .iter()
            .map(|&(x, y)| (x as f64 - centre.0).hypot(y as f64 - centre.1))
            .fold(0.0, f64::max);
        let n_bins = (r_max / BIN_PX) as usize + 1;
        let mut phi_possible = vec![0u64; n_bins];
        for y in 0..height {
            for x in 0..width {
                if usable(y * width + x) {
                    let (r, phi) = radius(x, y);
                    phi_possible[(r / BIN_PX) as usize] |= 1 << phi_bin(phi);
                }
            }
        }
        let mut cell = Vec::with_capacity(height.div_ceil(ROW_STEP) * width);
        let (mut s_sum, mut s_n) = (vec![0f64; n_bins], vec![0u32; n_bins]);
        for y in (0..height).step_by(ROW_STEP) {
            for x in 0..width {
                if !usable(y * width + x) {
                    cell.push(u32::MAX);
                    continue;
                }
                let (r, phi) = radius(x, y);
                let b = (r / BIN_PX) as usize;
                cell.push((b * SECTORS + sector_of(phi)) as u32);
                // Sample the geometry sparsely; it is smooth.
                if x % 8 == 0 {
                    s_sum[b] += 1.0 / d_at(x as f64 + 0.5, y as f64 + 0.5);
                    s_n[b] += 1;
                }
            }
        }
        // Bins without a sample: from the nearest pixel on a ray.
        let s = (0..n_bins)
            .map(|b| {
                if s_n[b] > 0 {
                    s_sum[b] / f64::from(s_n[b])
                } else {
                    let r = (b as f64 + 0.5) * BIN_PX;
                    1.0 / d_at(centre.0 + r, centre.1)
                }
            })
            .collect();
        RingGeometry {
            width,
            height,
            centre,
            n_bins,
            cell,
            s,
            phi_possible,
            params,
        }
    }

    pub fn n_bins(&self) -> usize {
        self.n_bins
    }

    /// The largest centre offset searched for (px).
    pub fn max_offset(&self) -> f64 {
        self.params.max_offset
    }

    /// Accumulate the background profile of one frame of stored pixels `raw`; `value`
    /// maps a stored pixel to its dxtbx value and `valid(i, v)` says whether pixel `i`
    /// is usable (trusted range). Values at or above [`quicken_spotfinder::BIG`] are
    /// left out.
    pub fn profile<T: Copy>(
        &self,
        raw: &[T],
        value: impl Fn(T) -> i32,
        valid: impl Fn(usize, i32) -> bool,
        out: &mut Profile,
    ) {
        let n = self.n_bins * SECTORS;
        out.sum.clear();
        out.sum.resize(n, 0);
        out.count.clear();
        out.count.resize(n, 0);
        let w = self.width;
        for (k, y) in (0..self.height).step_by(ROW_STEP).enumerate() {
            let cells = &self.cell[k * w..(k + 1) * w];
            let row = &raw[y * w..(y + 1) * w];
            for (x, (&c, &p)) in cells.iter().zip(row).enumerate() {
                if c == u32::MAX {
                    continue;
                }
                let v = value(p);
                if !(0..quicken_spotfinder::BIG).contains(&v) || !valid(y * w + x, v) {
                    continue;
                }
                out.sum[c as usize] += v as u64;
                out.count[c as usize] += 1;
            }
        }
    }

    fn d_of_radius(&self, r: f64) -> f64 {
        let b = ((r / BIN_PX) as usize).min(self.n_bins - 1);
        1.0 / self.s[b]
    }

    /// Rings in a profile, found per sector so that a centre offset (which moves a
    /// ring's radius by up to the offset from sector to sector) does not split them.
    /// Returns the rings and, per ring, the per-sector peak points for the centre fit.
    fn profile_rings(&self, p: &Profile) -> (Vec<Ring>, Vec<Vec<Obs>>) {
        let nb = self.n_bins;
        let pr = &self.params;
        let search = (pr.max_offset / BIN_PX).ceil() as usize;
        // Per sector: peaks of the excess over the sector's own local baseline (the
        // background is not isotropic: polarisation), and which bins have data.
        // (bin, radius, z, relative excess)
        let mut peaks: Vec<Vec<(usize, f64, f64, f64)>> = vec![Vec::new(); SECTORS];
        let mut has_prefix = vec![vec![0u32; nb + 1]; SECTORS];
        for s in 0..SECTORS {
            let count = |b: usize| p.count[b * SECTORS + s];
            let m: Vec<f64> = (0..nb)
                .map(|b| {
                    let c = count(b);
                    if c >= 5 {
                        p.sum[b * SECTORS + s] as f64 / f64::from(c)
                    } else {
                        f64::NAN
                    }
                })
                .collect();
            for b in 0..nb {
                has_prefix[s][b + 1] = has_prefix[s][b] + u32::from(m[b].is_finite());
            }
            let parts = |i: usize| {
                let c = count(i);
                if c >= 5 {
                    (p.sum[i * SECTORS + s] as f64, f64::from(c))
                } else {
                    (0.0, 0.0)
                }
            };
            let base: Vec<f64> = (0..nb).map(|b| baseline(parts, nb, b)).collect();
            // Significance from Poisson counts, so sparse frames are not over-read.
            let z: Vec<f64> = (0..nb)
                .map(|b| {
                    let (v, bl, c) = (m[b], base[b], f64::from(count(b)));
                    if !(v.is_finite() && bl.is_finite())
                        || v - bl < 0.5 * pr.profile_excess * bl.max(0.05)
                    {
                        return f64::NAN;
                    }
                    (v - bl) * c / (bl * c).max(1.0).sqrt()
                })
                .collect();
            for b in 0..nb {
                let lo = b.saturating_sub(2);
                let hi = (b + 3).min(nb);
                if z[b].is_nan()
                    || z[b] < 3.0
                    || (lo..hi).any(|o| z[o] > z[b] || (z[o] == z[b] && o < b))
                {
                    continue;
                }
                // Sub-bin radius: centroid of the positive excess over ±2 bins.
                let (mut w, mut wr) = (0.0, 0.0);
                for (i, &v) in m.iter().enumerate().take(hi).skip(lo) {
                    let e = v - base[b];
                    if e > 0.0 {
                        w += e;
                        wr += e * (i as f64 + 0.5) * BIN_PX;
                    }
                }
                peaks[s].push((b, wr / w, z[b], (m[b] - base[b]) / base[b].max(1e-3)));
            }
        }
        // Greedy assembly: the bin whose ±search window holds peaks in the largest
        // fraction of the sectors with data there; each sector's best peak in the window
        // joins the ring.
        let mut taken: Vec<Vec<bool>> = peaks.iter().map(|v| vec![false; v.len()]).collect();
        let mut rings = Vec::new();
        let mut points = Vec::new();
        loop {
            let mut best: Option<(f64, f64, usize)> = None; // (coverage, score, bin)
            for b in 0..nb {
                let (lo, hi) = (b.saturating_sub(search), (b + search + 1).min(nb));
                let (mut usable, mut showing, mut score) = (0u32, 0u32, 0.0);
                for s in 0..SECTORS {
                    if has_prefix[s][hi] == has_prefix[s][lo] {
                        continue;
                    }
                    usable += 1;
                    let z = peaks[s]
                        .iter()
                        .zip(&taken[s])
                        .filter(|(pk, t)| !**t && (lo..hi).contains(&pk.0))
                        .map(|(pk, _)| pk.2)
                        .fold(f64::NAN, f64::max);
                    if z.is_finite() {
                        showing += 1;
                        score += z.min(20.0);
                    }
                }
                if usable < 4 {
                    continue;
                }
                let cov = f64::from(showing) / f64::from(usable);
                if cov >= pr.profile_coverage
                    && best.is_none_or(|(bc, bs, _)| (cov, score) > (bc, bs))
                {
                    best = Some((cov, score, b));
                }
            }
            let Some((coverage, score, b)) = best else {
                break;
            };
            let (lo, hi) = (b.saturating_sub(search), (b + search + 1).min(nb));
            let mut obs = Vec::new();
            let mut radii = Vec::new();
            let mut excess = Vec::new();
            for s in 0..SECTORS {
                let Some(k) = (0..peaks[s].len())
                    .filter(|&k| !taken[s][k] && (lo..hi).contains(&peaks[s][k].0))
                    .max_by(|&a, &c| peaks[s][a].2.total_cmp(&peaks[s][c].2))
                else {
                    continue;
                };
                taken[s][k] = true;
                let (_, r, z, e) = peaks[s][k];
                radii.push(r);
                excess.push(e);
                let phi = sector_phi(s);
                obs.push(Obs {
                    ring: 0,
                    x: self.centre.0 + r * phi.cos(),
                    y: self.centre.1 + r * phi.sin(),
                    w: z.min(20.0),
                });
            }
            let n = radii.len();
            let radius = median(&mut radii);
            if pr.profile_z > score / (n as f64).sqrt() {
                continue; // too faint overall; its peaks stay taken
            }
            // A ring is roughly uniform in azimuth (polarisation and absorption vary it
            // by a few times): not a few bright sectors (Bragg spots) over faint ones.
            let brightest = excess.iter().copied().fold(0.0, f64::max);
            if median(&mut excess) < 0.1 * brightest {
                continue;
            }
            rings.push(Ring {
                radius,
                d: self.d_of_radius(radius),
                z: score / (n as f64).sqrt(),
                coverage,
                from_profile: true,
                from_spots: false,
            });
            points.push(obs);
        }
        (rings, points)
    }

    /// Spot-count significance per radial bin about `centre` (3-bin windows against
    /// a mean baseline): the fast score for the centre search.
    fn spot_score(&self, points: &[(f64, f64)], centre: (f64, f64), n: &mut Vec<u32>) -> f64 {
        let nb = self.n_bins;
        n.clear();
        n.resize(nb + 2, 0);
        for &(x, y) in points {
            let b = ((x - centre.0).hypot(y - centre.1) / BIN_PX) as usize;
            if b < nb {
                n[b + 1] += 1;
            }
        }
        // n3[b] = n[b-1] + n[b] + n[b+1] via prefix sums (n is offset by one).
        let mut pre = vec![0u32; nb + 3];
        for i in 0..nb + 2 {
            pre[i + 1] = pre[i] + n[i];
        }
        let n3 = |b: usize| f64::from(pre[b + 3] - pre[b]);
        let mut best = 0.0;
        for b in HALF..nb.saturating_sub(HALF) {
            let v = n3(b);
            if v < f64::from(self.params.spot_min) {
                continue;
            }
            let window: f64 = (b - HALF..=b - GAP).chain(b + GAP..=b + HALF).map(n3).sum();
            let bl = window / (2 * (HALF - GAP + 1)) as f64;
            let z = (v - bl) / (bl + 1.0).sqrt();
            if z > best {
                best = z;
            }
        }
        best
    }

    /// Rings in a set of points (spot centroids). The centre is first searched on a
    /// grid of offsets up to `max_offset` (the one whose radial histogram has the most
    /// significant peak), so that offset rings stay sharp. Returns the rings (radii
    /// about that centre), each ring's points for the centre fit, and the centre.
    pub fn spot_rings(&self, points: &[(f64, f64)]) -> (Vec<Ring>, Vec<Vec<Obs>>, (f64, f64)) {
        let nb = self.n_bins;
        let pr = &self.params;
        let mut centre = self.centre;
        if points.len() < pr.spot_min as usize {
            return (Vec::new(), Vec::new(), centre);
        }
        let mut scratch = Vec::new();
        let steps = (pr.max_offset / BIN_PX).floor() as i32;
        let mut best = self.spot_score(points, centre, &mut scratch);
        for j in -steps..=steps {
            for i in -steps..=steps {
                let c = (
                    self.centre.0 + f64::from(i) * BIN_PX,
                    self.centre.1 + f64::from(j) * BIN_PX,
                );
                let z = self.spot_score(points, c, &mut scratch);
                if z > best {
                    (best, centre) = (z, c);
                }
            }
        }
        if best < pr.spot_z {
            return (Vec::new(), Vec::new(), centre);
        }
        let polar: Vec<(f64, f64)> = points
            .iter()
            .map(|&(x, y)| {
                let (dx, dy) = (x - centre.0, y - centre.1);
                (dx.hypot(dy), dy.atan2(dx))
            })
            .collect();
        let mut n = vec![0u32; nb];
        let mut occ = vec![0u64; nb];
        for &(r, phi) in &polar {
            let b = (r / BIN_PX) as usize;
            if b < nb {
                n[b] += 1;
                occ[b] |= 1 << phi_bin(phi);
            }
        }
        let range3 = |b: usize| b.saturating_sub(1)..(b + 2).min(nb);
        let n3: Vec<f64> = (0..nb)
            .map(|b| f64::from(n[range3(b)].iter().sum::<u32>()))
            .collect();
        let z: Vec<f64> = (0..nb)
            .map(|b| {
                let bl = baseline(|i| (n3[i], 1.0), nb, b);
                (n3[b] - bl) / (bl + 1.0).sqrt()
            })
            .collect();
        let mut rings = Vec::new();
        let mut members = Vec::new();
        for b in 0..nb {
            if z[b].is_nan()
                || z[b] < pr.spot_z
                || n3[b] < f64::from(pr.spot_min)
                || (b.saturating_sub(2)..(b + 3).min(nb))
                    .any(|o| z[o] > z[b] || (z[o] == z[b] && o < b))
            {
                continue;
            }
            let o = occ[range3(b)].iter().fold(0u64, |a, &m| a | m).count_ones();
            // Possible φ coverage, about the header centre (close enough).
            let p = self.phi_possible[range3(b)]
                .iter()
                .fold(0u64, |a, &m| a | m)
                .count_ones();
            let coverage = if p > 0 {
                f64::from(o) / f64::from(p)
            } else {
                0.0
            };
            if o < pr.spot_min_phi || coverage < pr.spot_coverage {
                continue;
            }
            let (lo, hi) = (b.saturating_sub(1) as f64 * BIN_PX, (b + 2) as f64 * BIN_PX);
            let rs: Vec<f64> = polar
                .iter()
                .map(|p| p.0)
                .filter(|&r| r >= lo && r < hi)
                .collect();
            let radius = rs.iter().sum::<f64>() / rs.len() as f64;
            members.push(
                polar
                    .iter()
                    .zip(points)
                    .filter(|(p, _)| (p.0 - radius).abs() <= 2.0 * BIN_PX)
                    .map(|(_, &(x, y))| Obs {
                        ring: 0,
                        x,
                        y,
                        w: 1.0,
                    })
                    .collect(),
            );
            rings.push(Ring {
                radius,
                d: self.d_of_radius(radius),
                z: z[b],
                coverage,
                from_profile: false,
                from_spots: true,
            });
        }
        (rings, members, centre)
    }

    /// The profile's rings at radius ≥ `min_radius` and the concentric-circle fit
    /// through their per-sector peaks, without the per-frame acceptance limits: the
    /// fitted centre (absolute, px), its standard error and RMS.
    pub fn fit_profile(&self, profile: &Profile, min_radius: f64) -> (Vec<Ring>, Option<Offset>) {
        let (rings, obs) = self.profile_rings(profile);
        let (rings, obs): (Vec<Ring>, Vec<Vec<Obs>>) = rings
            .into_iter()
            .zip(obs)
            .filter(|(r, _)| r.radius >= min_radius)
            .unzip();
        let mut all = Vec::new();
        for (k, ring) in obs.into_iter().enumerate() {
            all.extend(ring.into_iter().map(|o| Obs { ring: k, ..o }));
        }
        let fit = fit_centre(&all, rings.len(), self.centre);
        (rings, fit)
    }

    /// Ring analysis of one frame: its profile and its spot centroids.
    pub fn analyse(&self, profile: &Profile, points: &[(f64, f64)]) -> FrameRings {
        let (prings, pobs) = self.profile_rings(profile);
        let (srings, sobs, scentre) = self.spot_rings(points);
        let (s, c): (u64, u64) = profile
            .sum
            .iter()
            .zip(&profile.count)
            .fold((0, 0), |(s, c), (&a, &b)| (s + a, c + u64::from(b)));
        let background = if c > 0 { s as f64 / c as f64 } else { f64::NAN };
        let mut obs = Vec::new();
        for (k, ring) in pobs.into_iter().chain(sobs).enumerate() {
            obs.extend(ring.into_iter().map(|o| Obs { ring: k, ..o }));
        }
        // Start from the spot-search centre when there are spot rings.
        let start = if srings.is_empty() {
            self.centre
        } else {
            scentre
        };
        let offset = fit_centre(&obs, prings.len() + srings.len(), start)
            .map(|f| Offset {
                dx: f.dx - self.centre.0,
                dy: f.dy - self.centre.1,
                ..f
            })
            .filter(|o| {
                o.dx.hypot(o.dy) <= self.params.max_offset
                    && o.sigma <= MAX_OFFSET_SIGMA
                    && o.rms <= MAX_RING_RMS
            });
        // Spot rings' radii are about the searched centre: the same to second order
        // in the offset, which is close enough to merge and for d.
        let rings = merge_rings(prings, srings);
        FrameRings {
            ice_score: self.ice_score(&rings),
            rings,
            background,
            offset,
        }
    }

    /// Fraction of the [`ICE_D`] lines on the detector matched by a ring.
    pub fn ice_score(&self, rings: &[Ring]) -> f64 {
        let (mut on, mut hit) = (0, 0);
        for d in ICE_D {
            let s = 1.0 / d;
            // On the detector: some bin at this resolution with a quarter of φ usable.
            let Some(b) = (0..self.n_bins).find(|&b| {
                self.s[b] >= s
                    && f64::from(self.phi_possible[b].count_ones()) >= 0.25 * PHI_BINS as f64
            }) else {
                continue;
            };
            if (self.s[b] - s).abs() > 0.01 {
                continue;
            }
            on += 1;
            // Tolerance: DIALS' ice-ring half-width (0.002 in 1/d²) or 3 bins.
            let tol_s = (0.002 / (2.0 * s)).max(3.0 * BIN_PX * self.ds_per_px(b));
            if rings.iter().any(|r| (1.0 / r.d - s).abs() <= tol_s) {
                hit += 1;
            }
        }
        if on == 0 {
            f64::NAN
        } else {
            f64::from(hit) / f64::from(on)
        }
    }

    /// `d(1/d)/dr` at bin `b`, Å⁻¹ per px.
    fn ds_per_px(&self, b: usize) -> f64 {
        let (lo, hi) = (b.saturating_sub(1), (b + 1).min(self.n_bins - 1));
        if hi == lo {
            return 0.0;
        }
        (self.s[hi] - self.s[lo]) / ((hi - lo) as f64 * BIN_PX)
    }
}

/// Rings from both detectors within 3 bins are one ring.
fn merge_rings(mut a: Vec<Ring>, b: Vec<Ring>) -> Vec<Ring> {
    for r in b {
        if let Some(m) = a
            .iter_mut()
            .find(|m| (m.radius - r.radius).abs() <= 3.0 * BIN_PX)
        {
            m.from_spots = true;
            m.z = m.z.max(r.z);
        } else {
            a.push(r);
        }
    }
    a.sort_by(|x, y| x.radius.total_cmp(&y.radius));
    a
}

/// One point on ring `ring`, with weight `w`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Obs {
    pub ring: usize,
    pub x: f64,
    pub y: f64,
    pub w: f64,
}

/// The baseline of bin `b`: the pooled mean `Σ num / Σ den` over bins
/// `b ± [GAP, HALF]` with `den > 0` (NaN with fewer than 6 of them). Pooled, not a
/// median, so that sparse Poisson data (mostly empty bins) get the right mean.
fn baseline(parts: impl Fn(usize) -> (f64, f64), nb: usize, b: usize) -> f64 {
    let (mut num, mut den, mut k) = (0.0, 0.0, 0);
    for i in (b.saturating_sub(HALF)..b.saturating_sub(GAP - 1))
        .chain((b + GAP).min(nb)..(b + HALF + 1).min(nb))
    {
        let (n, d) = parts(i);
        if d > 0.0 {
            num += n;
            den += d;
            k += 1;
        }
    }
    if k < 6 { f64::NAN } else { num / den }
}

/// Concentric circles through the points: weighted Gauss–Newton for the centre and
/// one radius per ring (eliminated at each step), from `start`, with 3·MAD outlier
/// rejection. Returns the centre (in `dx`, `dy`) and its standard error; `None` when
/// the points do not constrain both directions.
pub fn fit_centre(obs: &[Obs], n_rings: usize, start: (f64, f64)) -> Option<Offset> {
    let mut used = vec![true; obs.len()];
    let mut c = start;
    let mut result = None;
    for _ in 0..12 {
        // Distances and unit vectors about the current centre.
        let geo: Vec<(f64, f64, f64)> = obs
            .iter()
            .map(|o| {
                let (dx, dy) = (o.x - c.0, o.y - c.1);
                let d = dx.hypot(dy).max(1e-9);
                (d, dx / d, dy / d)
            })
            .collect();
        // Per ring: Σw, Σw·d, Σw·ux, Σw·uy.
        let mut acc = vec![(0.0, 0.0, 0.0, 0.0); n_rings];
        for ((o, g), _) in obs.iter().zip(&geo).zip(&used).filter(|(_, u)| **u) {
            let a = &mut acc[o.ring];
            a.0 += o.w;
            a.1 += o.w * g.0;
            a.2 += o.w * g.1;
            a.3 += o.w * g.2;
        }
        // d_i(c + Δ) ≈ d_i − u_i·Δ = R_k: with R_k eliminated, regress the centred d
        // on the centred u.
        let (mut a11, mut a12, mut a22, mut b1, mut b2) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let mut n = 0usize;
        for ((o, g), _) in obs.iter().zip(&geo).zip(&used).filter(|(_, u)| **u) {
            let a = acc[o.ring];
            let (e, jx, jy) = (g.0 - a.1 / a.0, g.1 - a.2 / a.0, g.2 - a.3 / a.0);
            a11 += o.w * jx * jx;
            a12 += o.w * jx * jy;
            a22 += o.w * jy * jy;
            b1 += o.w * jx * e;
            b2 += o.w * jy * e;
            n += 1;
        }
        let det = a11 * a22 - a12 * a12;
        let l_min = (a11 + a22) / 2.0 - ((a11 - a22).powi(2) / 4.0 + a12 * a12).sqrt();
        let w_tot: f64 = acc.iter().map(|a| a.0).sum();
        if n < 6 || det <= 0.0 || l_min < 0.05 * w_tot {
            return result;
        }
        let step = ((a22 * b1 - a12 * b2) / det, (a11 * b2 - a12 * b1) / det);
        c = (c.0 + step.0, c.1 + step.1);
        // Residuals after the step (first order).
        let res: Vec<f64> = obs
            .iter()
            .zip(&geo)
            .map(|(o, g)| {
                let a = acc[o.ring];
                let r = a.1 / a.0;
                g.0 - r - (g.1 - a.2 / a.0) * step.0 - (g.2 - a.3 / a.0) * step.1
            })
            .collect();
        let mut abs: Vec<f64> = res
            .iter()
            .zip(&used)
            .filter(|(_, u)| **u)
            .map(|(r, _)| r.abs())
            .collect();
        let mad = 1.4826 * median(&mut abs);
        let ss: f64 = res
            .iter()
            .zip(obs)
            .zip(&used)
            .filter(|(_, u)| **u)
            .map(|((r, o), _)| o.w * r * r)
            .sum();
        let dof = (n as f64 - 2.0 - n_rings as f64).max(1.0);
        let sigma = (ss / dof / l_min).sqrt();
        let rms = (res
            .iter()
            .zip(&used)
            .filter(|(_, u)| **u)
            .map(|(r, _)| r * r)
            .sum::<f64>()
            / n as f64)
            .sqrt();
        result = Some(Offset {
            dx: c.0,
            dy: c.1,
            sigma,
            rms,
            n,
        });
        let cut = (3.0 * mad).max(0.5);
        let mut changed = false;
        for (u, r) in used.iter_mut().zip(&res) {
            let keep = r.abs() <= cut;
            changed |= *u != keep;
            *u = keep;
        }
        if !changed && step.0.hypot(step.1) < 1e-4 {
            break;
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn uniform(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }
        fn poisson(&mut self, lambda: f64) -> i32 {
            if lambda < 30.0 {
                let (l, mut k, mut p) = ((-lambda).exp(), 0, 1.0);
                loop {
                    p *= self.uniform();
                    if p <= l {
                        return k;
                    }
                    k += 1;
                }
            }
            let z = (-2.0 * self.uniform().ln()).sqrt() * (TAU * self.uniform()).cos();
            (lambda + z * lambda.sqrt()).round().max(0.0) as i32
        }
    }

    const W: usize = 1000;
    /// Flat detector 1000 px from the sample, λ = 1 Å, header centre (500, 500).
    fn d_at(c: (f64, f64)) -> impl Fn(f64, f64) -> f64 {
        move |x, y| {
            let two_theta = ((x - c.0).hypot(y - c.1) / 1000.0).atan();
            1.0 / (2.0 * (two_theta / 2.0).sin())
        }
    }
    fn radius_of_d(d: f64) -> f64 {
        1000.0 * (2.0 * (1.0 / (2.0 * d)).asin()).tan()
    }

    fn geometry() -> RingGeometry {
        let c = (500.0, 500.0);
        // A module gap and a beamstop shadow in the static mask.
        let mut mask = vec![true; W * W];
        for y in 0..W {
            for x in 0..W {
                if (480..500).contains(&y) || (x as f64 - 500.0).hypot(y as f64 - 500.0) < 40.0 {
                    mask[y * W + x] = false;
                }
            }
        }
        RingGeometry::new(W, W, c, Some(&mask), d_at(c), RingParams::default())
    }

    /// A frame with a 2 count/px background and Poisson noise, plus a continuous ring of
    /// `amp` counts/px peak (σ 1.5 px) at `radius` about the true centre `c`.
    fn frame(c: (f64, f64), rings: &[(f64, f64)], seed: u64) -> Vec<u32> {
        let mut rng = Rng(seed);
        (0..W * W)
            .map(|i| {
                let (x, y) = ((i % W) as f64 + 0.5, (i / W) as f64 + 0.5);
                let r = (x - c.0).hypot(y - c.1);
                let lam = 2.0
                    + rings
                        .iter()
                        .map(|&(rr, amp)| amp * (-0.5 * ((r - rr) / 1.5).powi(2)).exp())
                        .sum::<f64>();
                rng.poisson(lam) as u32
            })
            .collect()
    }

    fn profile(g: &RingGeometry, f: &[u32]) -> Profile {
        let mut p = Profile::default();
        g.profile(f, |v| v as i32, |_, _| true, &mut p);
        p
    }

    #[test]
    fn continuous_ring_and_offset() {
        let g = geometry();
        let truth = (505.0, 497.0);
        let r_ice = radius_of_d(ICE_D[0]);
        let f = frame(truth, &[(r_ice, 3.0)], 1);
        let fr = g.analyse(&profile(&g, &f), &[]);
        eprintln!("{fr:?}");
        assert_eq!(fr.rings.len(), 1, "{:?}", fr.rings);
        let ring = fr.rings[0];
        assert!(
            ring.from_profile && (ring.d - ICE_D[0]).abs() < 0.05,
            "{ring:?}"
        );
        assert!((fr.ice_score - 0.2).abs() < 1e-9, "{}", fr.ice_score);
        assert!((fr.background - 2.0).abs() < 0.05);
        let o = fr.offset.expect("an offset");
        assert!(
            (o.dx - 5.0).abs() < 0.5 && (o.dy + 3.0).abs() < 0.5,
            "{o:?}"
        );
    }

    #[test]
    fn no_rings_on_flat_background() {
        let g = geometry();
        for seed in 2..5 {
            let f = frame((500.0, 500.0), &[], seed);
            let fr = g.analyse(&profile(&g, &f), &[]);
            assert!(fr.rings.is_empty(), "{:?}", fr.rings);
            assert_eq!(fr.ice_score, 0.0);
            assert!(fr.offset.is_none());
        }
    }

    /// Points uniformly over the usable detector.
    fn bragg(rng: &mut Rng, n: usize) -> Vec<(f64, f64)> {
        let mut v = Vec::new();
        while v.len() < n {
            let (x, y) = (rng.uniform() * W as f64, rng.uniform() * W as f64);
            if (x - 500.0).hypot(y - 500.0) > 45.0 && !(480.0..500.0).contains(&y) {
                v.push((x, y));
            }
        }
        v
    }

    #[test]
    fn spotty_rings_and_offset() {
        let g = geometry();
        let mut rng = Rng(9);
        let truth = (497.0, 504.0);
        let mut pts = bragg(&mut rng, 800);
        for d in [ICE_D[0], ICE_D[2]] {
            let r = radius_of_d(d);
            for _ in 0..40 {
                let phi = rng.uniform() * TAU;
                let rr = r + (rng.uniform() - 0.5) * 1.5;
                let p = (truth.0 + rr * phi.cos(), truth.1 + rr * phi.sin());
                if !(480.0..500.0).contains(&p.1) {
                    pts.push(p);
                }
            }
        }
        let flat = frame((500.0, 500.0), &[], 3);
        let fr = g.analyse(&profile(&g, &flat), &pts);
        eprintln!("{:?} {:?}", fr.rings, fr.offset);
        assert_eq!(fr.rings.len(), 2, "{:?}", fr.rings);
        assert!(fr.rings.iter().all(|r| r.from_spots && !r.from_profile));
        assert!((fr.ice_score - 0.4).abs() < 1e-9);
        let o = fr.offset.expect("an offset");
        assert!(
            (o.dx + 3.0).abs() < 0.5 && (o.dy - 4.0).abs() < 0.5,
            "{o:?}"
        );
    }

    #[test]
    fn bragg_spots_are_not_rings() {
        let g = geometry();
        let flat = frame((500.0, 500.0), &[], 4);
        let p = profile(&g, &flat);
        for seed in 10..20 {
            let mut rng = Rng(seed);
            let pts = bragg(&mut rng, 1500);
            let fr = g.analyse(&p, &pts);
            assert!(fr.rings.is_empty(), "seed {seed}: {:?}", fr.rings);
        }
    }

    /// Two neighbouring ice rings (17 px apart) with a 10 px offset.
    #[test]
    fn close_rings_with_large_offset() {
        let g = geometry();
        let truth = (492.0, 506.0);
        let rings = [(radius_of_d(ICE_D[0]), 4.0), (radius_of_d(ICE_D[1]), 2.0)];
        let f = frame(truth, &rings, 21);
        let fr = g.analyse(&profile(&g, &f), &[]);
        eprintln!("{fr:?}");
        assert_eq!(fr.rings.len(), 2, "{:?}", fr.rings);
        assert!((fr.ice_score - 0.4).abs() < 1e-9);
        let o = fr.offset.expect("an offset");
        assert!(
            (o.dx + 8.0).abs() < 0.5 && (o.dy - 6.0).abs() < 0.5,
            "{o:?}"
        );
    }
}
