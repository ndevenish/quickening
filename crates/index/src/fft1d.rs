//! The `fft1d` basis-vector search (rstbx DPS, as `dials.index method=fft1d` runs it;
//! docs/dials-indexing.md §3.1): 1D FFTs of the rlps projected onto directions over a
//! hemisphere, adaptive sampling, and direction refinement.

pub mod origin;
#[cfg(target_arch = "x86_64")]
mod simd;

use std::sync::{Arc, OnceLock};

use realfft::num_complex::Complex;
use realfft::{RealFftPlanner, RealToComplex};

use crate::linalg::{V3, cross, dot, norm, normalize, rotate_around, scale};

/// rstbx `granularity`: histogram bins per unit of `p × max_cell`.
const GRANULARITY: f64 = 5.0;
/// rstbx `F0_cutoff`: the smallest FFT channel searched for the maximum.
const F0_CUTOFF: usize = 3;
/// Rossmann's sampling (Steller et al. 1997), rad.
const MAX_GRID: f64 = 0.029;
/// Below this sampling the search is two-pass (`hemisphere_shortcut`), rad.
const QUICK_GRID: f64 = 0.016;

/// A sampled direction and its FFT result.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Direction {
    /// Unit vector.
    pub dvec: V3,
    pub psi: f64,
    pub phi: f64,
    /// Largest FFT amplitude at channel ≥ 3, and its channel.
    pub kval: f64,
    pub kmax: usize,
    /// The direct-space length (Å) the peak gives: `kmax / (m Δp)`.
    pub real: f64,
}

impl Direction {
    /// The basis vector: `dvec × real` (Å).
    pub fn bvec(&self) -> V3 {
        scale(self.dvec, self.real)
    }

    fn is_nearly_collinear(&self, other: &Direction) -> bool {
        let a = dot(self.dvec, other.dvec).abs().min(1.0).acos();
        a < 10f64.to_radians() || a > 170f64.to_radians()
    }
}

pub(crate) fn polar(psi: f64, phi: f64) -> V3 {
    [psi.sin() * phi.cos(), psi.sin() * phi.sin(), psi.cos()]
}

fn psi_phi(d: V3) -> (f64, f64) {
    (d[2].clamp(-1.0, 1.0).acos(), d[1].atan2(d[0]))
}

/// The next 2·3·5-smooth integer ≥ `m` (rstbx `primecheck`).
fn smooth(mut m: usize) -> usize {
    loop {
        let mut r = m;
        for p in [2, 3, 5] {
            while r.is_multiple_of(p) {
                r /= p;
            }
        }
        if r == 1 {
            return m;
        }
        m += 1;
    }
}

/// The hemisphere grid (rstbx `construct_hemisphere_grid`): rings of constant ψ
/// (from the pole to the equator), each `(ψ, number of φ samples)`.
pub(crate) fn hemisphere_rings(sampling: f64) -> Vec<(f64, usize)> {
    let n_psi = (0.5 + std::f64::consts::FRAC_PI_2 / sampling) as usize;
    let d_psi = std::f64::consts::FRAC_PI_2 / n_psi as f64;
    (0..=n_psi)
        .map(|x| {
            let psi = x as f64 * d_psi;
            if x == 0 {
                (psi, 1)
            } else {
                let n_phi = (0.5 + 2.0 * std::f64::consts::PI * psi.sin() / sampling) as usize;
                (psi, n_phi.max(1))
            }
        })
        .collect()
}

pub(crate) fn ring_directions(rings: &[(f64, usize)]) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    for &(psi, n) in rings {
        let d_phi = 2.0 * std::f64::consts::PI / n as f64;
        out.extend((0..n).map(|y| (psi, y as f64 * d_phi)));
    }
    out
}

/// The DPS search over one set of reciprocal-lattice points.
pub struct Dps<'a> {
    rlps: &'a [V3],
    max_cell: f64,
    workspace: FftWorkspace,
    proj: Vec<f64>,
}

#[derive(Default)]
struct FftWorkspace {
    planner: RealFftPlanner<f64>,
    plans: Vec<(usize, Arc<dyn RealToComplex<f64>>)>,
    hist: Vec<f64>,
    spectrum: Vec<Complex<f64>>,
    scratch: Vec<Complex<f64>>,
}

impl std::fmt::Debug for Dps<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Dps")
            .field("n_rlps", &self.rlps.len())
            .field("max_cell", &self.max_cell)
            .finish()
    }
}

impl<'a> Dps<'a> {
    pub fn new(rlps: &'a [V3], max_cell: f64) -> Dps<'a> {
        Dps {
            rlps,
            max_cell,
            workspace: FftWorkspace::default(),
            proj: Vec::new(),
        }
    }

    /// rstbx `Directional_FFT` along the unit vector `d`.
    pub fn sample(&mut self, d: V3) -> Direction {
        Self::direction(d, self.sample_fft(d))
    }

    fn direction(dvec: V3, (kval, kmax, real): (f64, usize, f64)) -> Direction {
        let (psi, phi) = psi_phi(dvec);
        Direction {
            dvec,
            psi,
            phi,
            kval,
            kmax,
            real,
        }
    }

    fn sample_fft(&mut self, d: V3) -> (f64, usize, f64) {
        self.proj.clear();
        self.proj.extend(self.rlps.iter().map(|r| dot(*r, d)));
        let pmin = self.proj.iter().copied().fold(f64::INFINITY, f64::min);
        let pmax = self.proj.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        self.workspace
            .sample(self.proj.iter().copied(), pmin, pmax, self.max_cell)
    }

    fn sample_grid(
        &mut self,
        directions: &[V3],
        accept: impl Fn(f64, f64) -> bool,
    ) -> Vec<Direction> {
        let mut sols = Vec::new();
        #[cfg(target_arch = "x86_64")]
        let mut tail = directions;
        #[cfg(not(target_arch = "x86_64"))]
        let tail = directions;
        let mut save = |direction, peak: (f64, usize, f64)| {
            if accept(peak.0, peak.2) {
                sols.push(Self::direction(direction, peak));
            }
        };
        #[cfg(target_arch = "x86_64")]
        if quicken_accel::avx512() {
            let (groups, remainder) = tail.as_chunks::<8>();
            let mut projections = Vec::new();
            for group in groups {
                // SAFETY: quicken_accel checked AVX-512 support above.
                let (lows, highs) =
                    unsafe { simd::project_eight(self.rlps, group, &mut projections) };
                for (lane, &direction) in group.iter().enumerate() {
                    let peak = self.workspace.sample(
                        projections.iter().map(|row| row[lane]),
                        lows[lane],
                        highs[lane],
                        self.max_cell,
                    );
                    save(direction, peak);
                }
            }
            tail = remainder;
        }
        #[cfg(target_arch = "x86_64")]
        if quicken_accel::avx2() {
            let (groups, remainder) = tail.as_chunks::<4>();
            let mut projections = Vec::new();
            for group in groups {
                // SAFETY: quicken_accel checked AVX2 support above.
                let (lows, highs) =
                    unsafe { simd::project_four(self.rlps, group, &mut projections) };
                for (lane, &direction) in group.iter().enumerate() {
                    let peak = self.workspace.sample(
                        projections.iter().map(|row| row[lane]),
                        lows[lane],
                        highs[lane],
                        self.max_cell,
                    );
                    save(direction, peak);
                }
            }
            tail = remainder;
        }
        for &direction in tail {
            save(direction, self.sample_fft(direction));
        }
        sols
    }

    /// rstbx `refine_direction`: 5 × 5 searches around the best direction, the step
    /// divided by 4 each time, down to `target_grid`.
    fn refine(&mut self, candidate: Direction, current_grid: f64, target_grid: f64) -> Direction {
        let mut best = candidate;
        let mut grid = current_grid;
        loop {
            let incr = grid / 4.0;
            if incr < target_grid {
                return best;
            }
            let d0 = best.dvec;
            let (psi, phi) = psi_phi(d0);
            let d1 = polar(psi + incr, phi);
            let axis_i = normalize(cross(d0, d1));
            let axis_j = normalize(cross(axis_i, d1));
            for i in -2i32..3 {
                let r1 = rotate_around(d0, axis_i, -f64::from(i) * incr);
                for j in -2i32..3 {
                    let r2 = rotate_around(r1, axis_j, -f64::from(j) * incr);
                    let c = self.sample(normalize(r2));
                    if c.kval > best.kval {
                        best = c;
                    }
                }
            }
            grid = incr;
        }
    }

    /// The top directions with `kval > N / divisor`, by kval (`SimpleSampler`).
    fn top(&mut self, dirs: &[V3], size: usize, divisor: f64) -> Vec<Direction> {
        let cutoff = self.rlps.len() as f64 / divisor;
        let mut sols = self.sample_grid(dirs, |kval, _| kval > cutoff);
        if sols.len() < 3 {
            return sols;
        }
        sols.sort_by(|a, b| b.kval.total_cmp(&a.kval));
        sols.truncate(size);
        sols
    }

    /// The top directions with `real < max_cell` and `kval > N/4`, one per 5° cluster,
    /// up to 30 clusters (`HemisphereSampler.get_top_solutions`).
    fn top_clustered(&mut self, dirs: &[V3], size: usize) -> Vec<Direction> {
        let cutoff = self.rlps.len() as f64 / 4.0;
        let max_cell = self.max_cell;
        let mut sols = self.sample_grid(dirs, |kval, real| real < max_cell && kval > cutoff);
        if sols.len() < 3 {
            return sols;
        }
        sols.sort_by(|a, b| b.kval.total_cmp(&a.kval));
        let mut out: Vec<Direction> = Vec::new();
        for s in sols {
            if out.len() >= size {
                break;
            }
            let distinct = out.iter().all(|o| {
                let d = [0, 1, 2].map(|i| o.dvec[i] - s.dvec[i]);
                norm(d) >= 0.087
            });
            if distinct {
                out.push(s);
            }
        }
        out
    }

    /// The full search (`DPS_primitive_lattice.index` + `getSolutions`): candidate
    /// direct-space vectors, strongest first, no two within 10° of each other.
    pub fn search(&mut self) -> Vec<Direction> {
        if self.rlps.len() <= 7 {
            return Vec::new();
        }
        let d_min_obs = 1.0 / self.rlps.iter().map(|r| norm(*r)).fold(0.0, f64::max);
        let characteristic = MAX_GRID.min(2.0 * d_min_obs / self.max_cell);
        let incr = MAX_GRID.min(characteristic);
        static COARSE_DIRECTIONS: OnceLock<Vec<V3>> = OnceLock::new();
        static QUICK_DIRECTIONS: OnceLock<Vec<V3>> = OnceLock::new();
        let unrefined = if QUICK_GRID >= incr {
            let quick_n = 2.0 * std::f64::consts::PI / (QUICK_GRID * QUICK_GRID);
            let second_round = std::f64::consts::PI * QUICK_GRID * QUICK_GRID / (incr * incr);
            let size = (quick_n / 2.0 / second_round) as usize;
            let quick = QUICK_DIRECTIONS.get_or_init(|| unit_directions(QUICK_GRID));
            let winners = self.top(quick, size, 10.0);
            let directions = restrict(&hemisphere_rings(incr), &winners);
            self.top_clustered(&directions, 30)
        } else if incr == MAX_GRID {
            let directions = COARSE_DIRECTIONS.get_or_init(|| unit_directions(MAX_GRID));
            self.top_clustered(directions, 30)
        } else {
            self.top_clustered(&unit_directions(incr), 30)
        };
        let target = characteristic / 100.0;
        let refined: Vec<Direction> = unrefined
            .into_iter()
            .map(|d| self.refine(d, incr, target))
            .collect();
        set_solutions(refined)
    }
}

impl FftWorkspace {
    fn plan(&mut self, m: usize) -> Arc<dyn RealToComplex<f64>> {
        if let Some((_, p)) = self.plans.iter().find(|(n, _)| *n == m) {
            return p.clone();
        }
        let p = self.planner.plan_fft_forward(m);
        self.plans.push((m, p.clone()));
        p
    }

    fn sample(
        &mut self,
        projections: impl Iterator<Item = f64>,
        pmin: f64,
        pmax: f64,
        max_cell: f64,
    ) -> (f64, usize, f64) {
        let delta_p = self.transform(projections, pmin, pmax, max_cell);
        let (kval, kmax) = spectrum_peak(&self.spectrum);
        (kval, kmax, kmax as f64 / (self.hist.len() as f64 * delta_p))
    }

    fn transform(
        &mut self,
        projections: impl Iterator<Item = f64>,
        pmin: f64,
        pmax: f64,
        max_cell: f64,
    ) -> f64 {
        let m = smooth(1 + ((pmax - pmin) * GRANULARITY * max_cell) as usize).max(2);
        let delta_p = (pmax - pmin) / (m - 1) as f64;
        self.hist.clear();
        self.hist.resize(m, 0.0);
        for p in projections {
            let i = if delta_p > 0.0 {
                ((p - pmin) / delta_p + 0.5) as usize
            } else {
                0
            };
            self.hist[i.min(m - 1)] += 1.0;
        }
        let plan = self.plan(m);
        self.spectrum.resize(m / 2 + 1, Complex::default());
        self.scratch
            .resize(plan.get_scratch_len(), Complex::default());
        plan.process_with_scratch(&mut self.hist, &mut self.spectrum, &mut self.scratch)
            .expect("FFT buffer sizes");
        delta_p
    }
}

fn unit_directions(increment: f64) -> Vec<V3> {
    ring_directions(&hemisphere_rings(increment))
        .into_iter()
        .map(|(psi, phi)| polar(psi, phi))
        .collect()
}

/// Find the same first maximum as the scalar hypot scan. Squared magnitudes
/// cheaply narrow the candidates. Near ties use the original hypot and order.
fn spectrum_peak(spectrum: &[Complex<f64>]) -> (f64, usize) {
    let candidates = spectrum.iter().enumerate().skip(F0_CUTOFF);
    let peak2 = candidates
        .clone()
        .map(|(_, c)| c.norm_sqr())
        .fold(0.0, f64::max);
    // Include values within roundoff of the largest squared magnitude. A
    // non-finite maximum uses the complete hypot scan, avoiding inf - inf.
    let floor = if peak2.is_finite() {
        peak2 - peak2 * (8.0 * f64::EPSILON)
    } else {
        0.0
    };
    let (mut kval, mut kmax) = (0.0, 0);
    for (k, c) in candidates {
        if c.norm_sqr() >= floor {
            let amplitude = c.norm();
            if amplitude > kval {
                kval = amplitude;
                kmax = k;
            }
        }
    }
    (kval, kmax)
}

/// The hemisphere directions within `QUICK_GRID` (chord) of any quick-pass winner
/// (`restrict_target_angles_to_quick_winners`; equatorial winners also count
/// reversed).
fn restrict(rings: &[(f64, usize)], winners: &[Direction]) -> Vec<V3> {
    let mut queries: Vec<V3> = Vec::new();
    for w in winners {
        queries.push(w.dvec);
        if (std::f64::consts::FRAC_PI_2 - w.psi).abs() < 1e-4 {
            queries.push(scale(w.dvec, -1.0));
        }
    }
    let mut out = Vec::new();
    let two_pi = 2.0 * std::f64::consts::PI;
    // A chord of QUICK_GRID is an angle of 2 asin(QUICK_GRID / 2).
    let max_angle = 2.0 * (QUICK_GRID / 2.0).asin();
    for &(psi, n) in rings {
        let d_phi = two_pi / n as f64;
        let near: Vec<V3> = queries
            .iter()
            .filter(|q| (psi_phi(**q).0 - psi).abs() <= max_angle + 1e-9)
            .copied()
            .collect();
        if near.is_empty() {
            continue;
        }
        for y in 0..n {
            let phi = y as f64 * d_phi;
            let v = polar(psi, phi);
            if near
                .iter()
                .any(|q| norm([0, 1, 2].map(|i| q[i] - v[i])) < QUICK_GRID)
            {
                out.push(v);
            }
        }
    }
    out
}

/// rstbx `setSolutions`: sort by kval and drop any direction within 10° of a stronger
/// one (or its opposite).
fn set_solutions(mut sols: Vec<Direction>) -> Vec<Direction> {
    sols.sort_by(|a, b| b.kval.total_cmp(&a.kval));
    let drop: Vec<bool> = (0..sols.len())
        .map(|i| (0..i).any(|j| sols[i].is_nearly_collinear(&sols[j])))
        .collect();
    sols.into_iter()
        .zip(drop)
        .filter(|(_, d)| !d)
        .map(|(s, _)| s)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batched_grid_matches_scalar_direction_peaks() {
        let rlps: Vec<_> = (0..153)
            .map(|i| {
                let t = f64::from(i);
                [t.sin() / 3.0, (2.1 * t).cos() / 4.0, (0.7 * t).sin() / 8.0]
            })
            .collect();
        let dirs: Vec<_> = (0..19)
            .map(|i| polar(f64::from(i) * 0.079, f64::from(i) * 0.377))
            .collect();
        let mut scalar = Dps::new(&rlps, 90.0);
        let expected: Vec<_> = dirs.iter().map(|&d| scalar.sample(d)).collect();
        let mut batched = Dps::new(&rlps, 90.0);
        assert_eq!(batched.sample_grid(&dirs, |_, _| true), expected);
    }

    #[test]
    fn squared_peak_uses_scalar_hypot_and_first_tie() {
        let check = |bins: &[Complex<f64>]| {
            let mut full = vec![Complex::new(f64::MAX, 0.0); F0_CUTOFF];
            full.extend_from_slice(bins);
            let expected = bins.iter().enumerate().fold((0.0, 0), |best, (i, v)| {
                let amplitude = v.norm();
                if amplitude > best.0 {
                    (amplitude, i + F0_CUTOFF)
                } else {
                    best
                }
            });
            assert_eq!(spectrum_peak(&full), expected);
        };
        check(&[]);
        check(&[Complex::new(0.0, 0.0)]);
        check(&[Complex::new(3.0, 4.0), Complex::new(5.0, 0.0)]);
        check(&[Complex::new(3.0, 4.0), Complex::new(5.0_f64.next_up(), 0.0)]);
        for scale in [1e-180, 1.0, 1e180] {
            let bins: Vec<_> = (0..127)
                .map(|i| {
                    let angle = f64::from(i);
                    Complex::new(angle.sin() * scale, angle.cos() * scale)
                })
                .collect();
            check(&bins);
        }
    }

    #[test]
    fn smooth_sizes() {
        assert_eq!(smooth(7), 8);
        assert_eq!(smooth(11), 12);
        assert_eq!(smooth(31), 32);
        assert_eq!(smooth(77), 80);
    }

    #[test]
    fn grid_size() {
        // rstbx's test: 0.014 rad gives 32227 directions.
        assert_eq!(ring_directions(&hemisphere_rings(0.014)).len(), 32227);
    }

    #[test]
    fn finds_cell_axes() {
        // rlps of an orthorhombic 40 × 55 × 70 Å lattice in a thin shell (a still).
        let (a, b, c) = (40.0, 55.0, 70.0);
        let mut rlps = Vec::new();
        for h in -8i32..=8 {
            for k in -10i32..=10 {
                for l in -12i32..=12 {
                    let r = [f64::from(h) / a, f64::from(k) / b, f64::from(l) / c];
                    // A tilted Ewald-like slab through the origin.
                    let z = r[0] * 0.3 + r[1] * 0.2 - r[2];
                    if z.abs() < 0.004 && (h, k, l) != (0, 0, 0) && norm(r) < 0.3 {
                        rlps.push(r);
                    }
                }
            }
        }
        assert!(rlps.len() > 50, "{}", rlps.len());
        let mut dps = Dps::new(&rlps, 90.0);
        let sols = dps.search();
        assert!(sols.len() >= 3);
        let lens: Vec<f64> = sols.iter().take(6).map(|s| s.real).collect();
        // The FFT channel quantises the length to about 1/(p_max − p_min) ≈ 2 Å here.
        for want in [a, b, c] {
            assert!(
                lens.iter().any(|l| (l - want).abs() / want < 0.06),
                "{want} not in {lens:?}"
            );
        }
    }
}
