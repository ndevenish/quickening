//! Model structure factors `F_calc` as cctbx computes them by FFT: mmtbx's
//! `fmodel_from_xray_structure` → `f_model.manager.compute_f_calc` →
//! `miller.set.structure_factors_from_scatterers(algorithm="fft")` with the
//! `sf_and_grads_accuracy` defaults (`grid_resolution_factor = 1/3`, everything
//! else `None`).
//!
//! The algorithm is cctbx's (`cctbx/xray/structure_factors/manager.py`,
//! `from_scatterers_fft.py`, `cctbx/xray/sampling_base.h`,
//! `sampled_model_density.h`, `sampling_loop.h`, `cctbx/maptbx/gridding.h`,
//! `maptbx/structure_factors.h`), not exact structure factors:
//!
//! 1. The grid: `maptbx.crystal_gridding` without symmetry flags,
//!    `n = adjust(2·max_miller_indices(2·d_min·r) + 1)` with `r = 1/3` and
//!    every prime factor ≤ 5. `d_min` is the Miller set's own `d_min()`.
//! 2. The density of the scatterers as given (the asymmetric unit, in P1),
//!    each Gaussian term blurred by `u_extra = u_base − u_min`
//!    (`calc_u_base` with quality factor 100), sampled within a per-atom box
//!    where `|ρ| ≥ ρ_cutoff = mean |ρ(0)| · 10⁻³`, with `exp` taken from a
//!    linearly interpolated table of step 1/100. The map is complex when any
//!    scatterer has `f″ ≠ 0`.
//! 3. A 3D FFT (any accurate FFT: only rounding differs from cctbx's fftpack),
//!    the symmetry sum over the space group's operations (`from_map`), and
//!    `eliminate_u_extra_and_normalize`: `F · V/N · exp(2π² u_extra d*²)`.
//!
//! Every discrete step (grid, sampling boxes, table indices) follows cctbx's
//! arithmetic term by term, so the result agrees with cctbx to rounding.

use std::collections::HashMap;

use quicken_index::symmetry::{DEN, SpaceGroup};
use rayon::prelude::*;
use realfft::RealFftPlanner;
use realfft::num_complex::Complex64;

use super::eltbx::{Gaussian, n_gaussian};
use super::structure::{Structure, UnitCell, mat_vec};

const PI: f64 = std::f64::consts::PI;
/// scitbx `constants::two_pi_sq` (`2·π²`).
const TWO_PI_SQ: f64 = 2.0 * (PI * PI);
/// scitbx `constants::four_pi_sq` (`(2π)²`).
const FOUR_PI_SQ: f64 = (2.0 * PI) * (2.0 * PI);
/// scitbx `constants::eight_pi_sq`.
const EIGHT_PI_SQ: f64 = 2.0 * FOUR_PI_SQ;

/// The sampling parameters of `structure_factors.manager`, as mmtbx leaves them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FftParams {
    pub grid_resolution_factor: f64,
    pub quality_factor: f64,
    pub wing_cutoff: f64,
    pub exp_table_one_over_step_size: f64,
    pub max_prime: usize,
}

impl FftParams {
    /// `structure_factors.manager.__init__` for `d_min` with the mmtbx defaults
    /// (`grid_resolution_factor = 1/3`, `quality_factor`, `wing_cutoff`,
    /// `exp_table_one_over_step_size` all `None`), including its low-resolution
    /// customisation for `d_min ≥ 5`.
    pub fn for_d_min(d_min: f64) -> Self {
        let mut p = FftParams {
            grid_resolution_factor: 1.0 / 3.0,
            quality_factor: 100.0,
            wing_cutoff: 1.0e-3,
            exp_table_one_over_step_size: -100.0,
            max_prime: 5,
        };
        let sc = if d_min >= 10.0 {
            Some(3.0)
        } else if d_min >= 5.0 {
            Some(2.0)
        } else {
            None
        };
        if let Some(sc) = sc {
            p.quality_factor = 1000.0;
            p.wing_cutoff = 1.0e-4;
            p.grid_resolution_factor = sc / d_min;
        }
        p
    }
}

/// What the calculation used, for comparison with cctbx's
/// `sampled_model_density` accessors.
#[derive(Debug, Clone, PartialEq)]
pub struct FcalcStats {
    /// The Miller set's `d_min()`, which the manager uses.
    pub d_min: f64,
    pub n_real: [usize; 3],
    pub u_base: f64,
    pub u_min: f64,
    pub u_extra: f64,
    pub rho_cutoff: f64,
    pub anomalous: bool,
    pub n_contributing_scatterers: usize,
    pub n_anomalous_scatterers: usize,
    pub exp_table_size: usize,
    pub max_sampling_box_n_points: usize,
    pub sum_sampling_box_n_points: usize,
    pub max_sampling_box_edges: [i64; 3],
    pub excessive_sampling_radius_i_seqs: Vec<usize>,
}

/// cctbx's FFT structure factors `(re, im)` of `structure` at `indices`.
///
/// `d_min` is the resolution the scattering factors are chosen for
/// (`scattering_type_registry(table="n_gaussian", d_min)`, mmtbx's
/// `high_resolution`). The grid and sampling use the `d_min` of `indices`
/// themselves, as cctbx does. `indices` must not contain systematic absences.
pub fn f_calc(
    structure: &Structure,
    indices: &[[i32; 3]],
    d_min: f64,
) -> Result<Vec<[f64; 2]>, String> {
    f_calc_with_stats(structure, indices, d_min).map(|(f, _)| f)
}

/// [`f_calc`] and the sampling statistics.
pub fn f_calc_with_stats(
    structure: &Structure,
    indices: &[[i32; 3]],
    d_min: f64,
) -> Result<(Vec<[f64; 2]>, FcalcStats), String> {
    if indices.is_empty() {
        return Err("Empty miller_array.".into());
    }
    let cell = &structure.cell;
    let max_d_star_sq = indices
        .iter()
        .map(|&h| cell.d_star_sq(h))
        .fold(0.0f64, |m, v| if m < v { v } else { m });
    if !positive(max_d_star_sq) {
        return Err("the Miller set has no resolution (only 0,0,0?)".into());
    }
    let set_d_min = 1.0 / max_d_star_sq.sqrt();
    let params = FftParams::for_d_min(set_d_min);
    let n_real = determine_gridding(
        cell,
        set_d_min,
        params.grid_resolution_factor,
        params.max_prime,
    )?;
    let u_base = calc_u_base(
        set_d_min,
        params.grid_resolution_factor,
        params.quality_factor,
    )?;
    let group = SpaceGroup::from_name(&format!("hall:{}", structure.hall))?;
    let mut gaussians: HashMap<&str, Gaussian> = HashMap::new();
    for s in &structure.scatterers {
        if !gaussians.contains_key(s.scattering_type.as_str()) {
            gaussians.insert(&s.scattering_type, n_gaussian(&s.scattering_type, d_min)?);
        }
    }
    let mut density = SampledDensity::new(structure, &group, &gaussians, n_real, u_base, &params)?;
    density.stats.d_min = set_d_min;
    let n = n_real[0] * n_real[1] * n_real[2];
    let map = match density.map {
        DensityMap::Real(map) => SfMap::from_real(map, n_real),
        DensityMap::Complex(map) => SfMap::from_complex(map, n_real),
    };
    let multiplier = cell.volume / n as f64;
    let tppu = TWO_PI_SQ * density.stats.u_extra;
    let shifts: Vec<Complex64> = (0..DEN)
        .map(|t| {
            let angle = 2.0 * PI * f64::from(t) / f64::from(DEN);
            Complex64::new(angle.cos(), angle.sin())
        })
        .collect();
    let out: Result<Vec<[f64; 2]>, String> = indices
        .par_iter()
        .map(|&h| {
            let mut f = Complex64::new(0.0, 0.0);
            for op in &group.ops {
                let mut hr = [0i32; 3];
                for (j, v) in hr.iter_mut().enumerate() {
                    *v = h[0] * op.r[0][j] + h[1] * op.r[1][j] + h[2] * op.r[2][j];
                }
                let ht = (h[0] * op.t[0] + h[1] * op.t[1] + h[2] * op.t[2]).rem_euclid(DEN);
                f += map.get(hr)? * shifts[ht as usize];
            }
            f *= multiplier * (tppu * cell.d_star_sq(h)).exp();
            Ok([f.re, f.im])
        })
        .collect();
    Ok((out?, density.stats))
}

// --- Gridding ---------------------------------------------------------------

/// `maptbx.determine_gridding` without symmetry flags and with mandatory
/// factors (1, 1, 1).
pub fn determine_gridding(
    cell: &UnitCell,
    d_min: f64,
    resolution_factor: f64,
    max_prime: usize,
) -> Result<[usize; 3], String> {
    if !positive(d_min) || !positive(resolution_factor) || resolution_factor > 0.5 {
        return Err(format!(
            "determine_gridding: bad d_min {d_min} or resolution factor {resolution_factor}"
        ));
    }
    let max_h = max_miller_indices(cell, d_min * 2.0 * resolution_factor, 1.0e-4)?;
    let mut grid = [0usize; 3];
    for i in 0..3 {
        grid[i] = adjust_gridding(
            usize::try_from(max_h[i] * 2 + 1).map_err(|e| e.to_string())?,
            max_prime,
        );
    }
    Ok(grid)
}

/// `scitbx::fftpack::adjust_gridding` with mandatory factor 1.
fn adjust_gridding(min_grid: usize, max_prime: usize) -> usize {
    let mut grid = min_grid;
    if max_prime >= 2 {
        while !check_max_prime(max_prime, grid) {
            grid += 1;
        }
    }
    grid
}

fn check_max_prime(max_prime: usize, n: usize) -> bool {
    let mut red = n;
    while red > 0 && red.is_multiple_of(2) {
        red /= 2;
    }
    let mut factor = 3;
    while red > 1 {
        if factor > max_prime {
            return false;
        }
        while red.is_multiple_of(factor) {
            red /= factor;
        }
        factor += 2;
    }
    true
}

/// `uctbx::unit_cell::max_miller_indices`.
fn max_miller_indices(cell: &UnitCell, d_min: f64, tolerance: f64) -> Result<[i32; 3], String> {
    let g = &cell.r_metr_mx;
    let gv = |v: [f64; 3]| sym_mul_vec(g, v);
    let mut max_h = [0i32; 3];
    for (i, h) in max_h.iter_mut().enumerate() {
        let mut u = [0.0; 3];
        let mut v = [0.0; 3];
        u[(i + 1) % 3] = 1.0;
        v[(i + 2) % 3] = 1.0;
        let uxv = cross(gv(u), gv(v));
        let uxv2 = dot(uxv, gv(uxv));
        if uxv2 == 0.0 {
            return Err("max_miller_indices: degenerate cell".into());
        }
        let uxv_abs = uxv2.sqrt();
        *h = (uxv[i] / uxv_abs / d_min + tolerance) as i32;
    }
    Ok(max_h)
}

/// `scitbx::sym_mat3 * vec3`.
fn sym_mul_vec(m: &[f64; 6], v: [f64; 3]) -> [f64; 3] {
    [
        m[0] * v[0] + m[3] * v[1] + m[4] * v[2],
        m[3] * v[0] + m[1] * v[1] + m[5] * v[2],
        m[4] * v[0] + m[5] * v[1] + m[2] * v[2],
    ]
}

/// `scitbx::vec3 * sym_mat3` (a row vector times the matrix).
fn vec_mul_sym(v: [f64; 3], m: &[f64; 6]) -> [f64; 3] {
    [
        v[0] * m[0] + v[1] * m[3] + v[2] * m[4],
        v[1] * m[1] + v[0] * m[3] + v[2] * m[5],
        v[2] * m[2] + v[0] * m[4] + v[1] * m[5],
    ]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - b[1] * a[2],
        a[2] * b[0] - b[2] * a[0],
        a[0] * b[1] - b[0] * a[1],
    ]
}

/// `x > 0` (false for NaN).
fn positive(x: f64) -> bool {
    x > 0.0
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn length_sq(a: [f64; 3]) -> f64 {
    a[0] * a[0] + a[1] * a[1] + a[2] * a[2]
}

// --- Sampling parameters -------------------------------------------------------

/// `cctbx::xray::calc_u_base` (with `max_u_base = b_as_u(1000)`).
pub fn calc_u_base(
    d_min: f64,
    grid_resolution_factor: f64,
    quality_factor: f64,
) -> Result<f64, String> {
    if !positive(d_min) {
        return Err("calc_u_base: d_min must be positive".into());
    }
    let max_u_base = 1000.0 / EIGHT_PI_SQ;
    let numerator = quality_factor.log10() / EIGHT_PI_SQ;
    let sigma = 1.0 / (2.0 * grid_resolution_factor);
    let denominator = sigma * (sigma - 1.0) / (d_min * d_min);
    Ok(if max_u_base * denominator > numerator {
        numerator / denominator
    } else {
        max_u_base
    })
}

/// `uctbx::unit_cell::shortest_vector_sq`: the shortest lattice vector, by
/// search over small lattice combinations (cctbx reduces the cell; both give
/// the shortest vector).
fn shortest_vector_sq(cell: &UnitCell) -> f64 {
    let g = &cell.metr_mx;
    let mut best = f64::INFINITY;
    for i in -3i32..=3 {
        for j in -3i32..=3 {
            for k in -3i32..=3 {
                if (i, j, k) == (0, 0, 0) {
                    continue;
                }
                let v = [f64::from(i), f64::from(j), f64::from(k)];
                best = best.min(dot(v, sym_mul_vec(g, v)));
            }
        }
    }
    best
}

/// `adptbx::u_star_as_u_cart`: `u_star.tensor_transform(orth)`.
fn u_star_as_u_cart(cell: &UnitCell, u: &[f64; 6]) -> [f64; 6] {
    let c = &cell.orth;
    // mat3 * sym_mat3
    let ct = [
        c[0] * u[0] + c[1] * u[3] + c[2] * u[4],
        c[1] * u[1] + c[0] * u[3] + c[2] * u[5],
        c[2] * u[2] + c[0] * u[4] + c[1] * u[5],
        c[3] * u[0] + c[4] * u[3] + c[5] * u[4],
        c[4] * u[1] + c[3] * u[3] + c[5] * u[5],
        c[5] * u[2] + c[3] * u[4] + c[4] * u[5],
        c[6] * u[0] + c[7] * u[3] + c[8] * u[4],
        c[7] * u[1] + c[6] * u[3] + c[8] * u[5],
        c[8] * u[2] + c[6] * u[4] + c[7] * u[5],
    ];
    [
        ct[0] * c[0] + ct[1] * c[1] + ct[2] * c[2],
        ct[3] * c[3] + ct[4] * c[4] + ct[5] * c[5],
        ct[6] * c[6] + ct[7] * c[7] + ct[8] * c[8],
        ct[0] * c[3] + ct[1] * c[4] + ct[2] * c[5],
        ct[0] * c[6] + ct[1] * c[7] + ct[2] * c[8],
        ct[3] * c[6] + ct[4] * c[7] + ct[5] * c[8],
    ]
}

/// Eigenvalues of a symmetric 3×3 matrix (`adptbx::eigenvalues`), by cyclic
/// Jacobi rotations.
fn sym_eigenvalues(m: &[f64; 6]) -> [f64; 3] {
    let mut a = [[m[0], m[3], m[4]], [m[3], m[1], m[5]], [m[4], m[5], m[2]]];
    for _ in 0..100 {
        let off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
        if off == 0.0 {
            break;
        }
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q] == 0.0 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let t = if theta == 0.0 { 1.0 } else { t };
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for row in &mut a {
                let akp = row[p];
                let akq = row[q];
                row[p] = c * akp - s * akq;
                row[q] = s * akp + c * akq;
            }
            for k in 0..3 {
                let apk = a[p][k];
                let aqk = a[q][k];
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
        }
    }
    [a[0][0], a[1][1], a[2][2]]
}

// --- Exponent table -----------------------------------------------------------

/// cctbx's self-expanding, linearly interpolated exponent table
/// (`detail::exponent_table`): `table[i] = exp(i / one_over_step_size)`.
#[derive(Debug)]
struct ExpTable {
    one_over_step_size: f64,
    table: Vec<f64>,
}

impl ExpTable {
    const EXCESSIVE_RANGE_ERROR_LIMIT: usize = 1_000_000;

    fn new(one_over_step_size: f64) -> Self {
        ExpTable {
            one_over_step_size,
            table: Vec::new(),
        }
    }

    fn expand(&mut self, n: usize) -> Result<(), String> {
        if n > Self::EXCESSIVE_RANGE_ERROR_LIMIT {
            return Err("exponent_table: excessive range.".into());
        }
        for i in self.table.len()..n {
            self.table.push((i as f64 / self.one_over_step_size).exp());
        }
        Ok(())
    }

    /// `exponent_table::operator()(x)`.
    fn eval(&mut self, x: f64) -> Result<f64, String> {
        if self.one_over_step_size == 0.0 {
            return Ok(x.exp());
        }
        self.interpolate(x * self.one_over_step_size)
    }

    /// The table at `xs = x · one_over_step_size`.
    #[inline]
    fn interpolate(&mut self, xs: f64) -> Result<f64, String> {
        let i = xs as usize;
        if i + 1 >= self.table.len() {
            self.expand(i + 2)?;
        }
        let e = self.table[i];
        Ok(e + (xs - i as f64) * (self.table[i + 1] - e))
    }
}

// --- Gaussian Fourier transforms ---------------------------------------------

/// `detail::gaussian_fourier_transformed`: the real-space density of one
/// scatterer, `Σ as·exp(bs·r²)` (or `exp(r·BS·r)` when anisotropic).
#[derive(Debug, Clone)]
struct GaussianFt {
    anisotropic: bool,
    n_rho_real_terms: usize,
    as_real: [f64; 8],
    bs_real: [f64; 8],
    aniso_bs_real: [[f64; 6]; 8],
    as_imag: f64,
    bs_imag: f64,
    aniso_bs_imag: [f64; 6],
}

fn eight_pi_pow_3_2() -> f64 {
    8.0 * PI * PI.sqrt()
}

/// `isotropic_3d_gaussian_fourier_transform(a, b_all, as, bs)`.
fn iso_ft(a: f64, b_all: f64) -> Result<(f64, f64), String> {
    let d = b_all * b_all * b_all;
    if d <= 0.0 {
        return Err(format!(
            "isotropic_3d_gaussian_fourier_transform: b_all={b_all:.6}"
        ));
    }
    Ok((eight_pi_pow_3_2() * a / d.sqrt(), -FOUR_PI_SQ / b_all))
}

/// `anisotropic_3d_gaussian_fourier_transform(a, b_all, as, bs)`.
fn aniso_ft(a: f64, m: &[f64; 6]) -> Result<(f64, [f64; 6]), String> {
    // sym_mat3 (0,0)=m0 (1,1)=m1 (2,2)=m2 (0,1)=m3 (0,2)=m4 (1,2)=m5
    let d = m[0] * (m[1] * m[2] - m[5] * m[5]) - m[3] * (m[3] * m[2] - m[5] * m[4])
        + m[4] * (m[3] * m[5] - m[1] * m[4]);
    if !positive(d) {
        return Err(format!(
            "anisotropic_3d_gaussian_fourier_transform: determinant {d} ≤ 0"
        ));
    }
    let cfmt = [
        m[1] * m[2] - m[5] * m[5],
        m[0] * m[2] - m[4] * m[4],
        m[0] * m[1] - m[3] * m[3],
        -m[3] * m[2] + m[4] * m[5],
        m[3] * m[5] - m[4] * m[1],
        -m[0] * m[5] + m[4] * m[3],
    ];
    let q = d / -FOUR_PI_SQ;
    Ok((eight_pi_pow_3_2() * a / d.sqrt(), cfmt.map(|v| v / q)))
}

/// `compose_anisotropic_b_all(gaussian_b, u_extra, u_cart)`.
fn compose_b_all(gaussian_b: f64, u_extra: f64, u_cart: &[f64; 6]) -> [f64; 6] {
    let diag = gaussian_b + u_extra * EIGHT_PI_SQ;
    let b = u_cart.map(|u| EIGHT_PI_SQ * u);
    [
        diag + b[0],
        diag + b[1],
        diag + b[2],
        0.0 + b[3],
        0.0 + b[4],
        0.0 + b[5],
    ]
}

impl GaussianFt {
    fn empty(anisotropic: bool, n: usize) -> Self {
        GaussianFt {
            anisotropic,
            n_rho_real_terms: n,
            as_real: [0.0; 8],
            bs_real: [0.0; 8],
            aniso_bs_real: [[0.0; 6]; 8],
            as_imag: 0.0,
            bs_imag: 0.0,
            aniso_bs_imag: [0.0; 6],
        }
    }

    fn isotropic(
        g: &Gaussian,
        fp: f64,
        fdp: f64,
        w: f64,
        u_iso: f64,
        u_extra: f64,
    ) -> Result<Self, String> {
        let mut ft = Self::empty(false, g.a.len());
        let b_incl_extra = (u_iso + u_extra) * EIGHT_PI_SQ;
        let mut i = 0;
        while i < g.a.len() {
            (ft.as_real[i], ft.bs_real[i]) = iso_ft(w * g.a[i], g.b[i] + b_incl_extra)?;
            i += 1;
        }
        let c_fp = g.c + fp;
        if c_fp != 0.0 {
            (ft.as_real[i], ft.bs_real[i]) = iso_ft(w * c_fp, b_incl_extra)?;
            ft.n_rho_real_terms += 1;
        }
        if fdp != 0.0 {
            (ft.as_imag, ft.bs_imag) = iso_ft(w * fdp, b_incl_extra)?;
        }
        Ok(ft)
    }

    fn anisotropic(
        g: &Gaussian,
        fp: f64,
        fdp: f64,
        w: f64,
        u_cart: &[f64; 6],
        u_extra: f64,
    ) -> Result<Self, String> {
        let mut ft = Self::empty(true, g.a.len());
        let mut i = 0;
        while i < g.a.len() {
            (ft.as_real[i], ft.aniso_bs_real[i]) =
                aniso_ft(w * g.a[i], &compose_b_all(g.b[i], u_extra, u_cart))?;
            i += 1;
        }
        let c_fp = g.c + fp;
        if c_fp != 0.0 {
            (ft.as_real[i], ft.aniso_bs_real[i]) =
                aniso_ft(w * c_fp, &compose_b_all(0.0, u_extra, u_cart))?;
            ft.n_rho_real_terms += 1;
        }
        if fdp != 0.0 {
            (ft.as_imag, ft.aniso_bs_imag) =
                aniso_ft(w * fdp, &compose_b_all(0.0, u_extra, u_cart))?;
        }
        Ok(ft)
    }

    fn rho_real_0(&self) -> f64 {
        let mut r = 0.0;
        for a in &self.as_real[..self.n_rho_real_terms] {
            r += a;
        }
        r
    }

    /// `rho_real(d_sq)` (isotropic, through `exponent_table::operator()`).
    fn rho_real_iso(&self, exp: &mut ExpTable, d_sq: f64) -> Result<f64, String> {
        let mut r = 0.0;
        for i in 0..self.n_rho_real_terms {
            r += self.as_real[i] * exp.eval(self.bs_real[i] * d_sq)?;
        }
        Ok(r)
    }

    /// `rho_real(d)` (anisotropic).
    fn rho_real_aniso(&self, exp: &mut ExpTable, d: [f64; 3]) -> Result<f64, String> {
        let mut r = 0.0;
        for i in 0..self.n_rho_real_terms {
            r += self.as_real[i] * exp.eval(dot(vec_mul_sym(d, &self.aniso_bs_real[i]), d))?;
        }
        Ok(r)
    }

    fn rho_imag_iso(&self, exp: &mut ExpTable, d_sq: f64) -> Result<f64, String> {
        if self.as_imag == 0.0 {
            return Ok(0.0);
        }
        Ok(self.as_imag * exp.eval(self.bs_imag * d_sq)?)
    }

    fn rho_imag_aniso(&self, exp: &mut ExpTable, d: [f64; 3]) -> Result<f64, String> {
        if self.as_imag == 0.0 {
            return Ok(0.0);
        }
        Ok(self.as_imag * exp.eval(dot(vec_mul_sym(d, &self.aniso_bs_imag), d))?)
    }

    /// `max_d_sq_estimate(rho_cutoff, epsilon = 1e-3)`.
    fn max_d_sq_estimate(&self, rho_cutoff: f64) -> f64 {
        let epsilon = 1.0e-3;
        if self.n_rho_real_terms == 0 {
            return 0.0;
        }
        let mut max_a = 0.0f64;
        for a in &self.as_real[..self.n_rho_real_terms] {
            let a = a.abs();
            if max_a < a {
                max_a = a;
            }
        }
        if max_a <= rho_cutoff * epsilon {
            return 0.0;
        }
        let mut result = 0.0f64;
        for i in 0..self.n_rho_real_terms {
            let a = self.as_real[i].abs();
            if a <= rho_cutoff * epsilon {
                continue;
            }
            let v = (rho_cutoff / a).ln() / self.bs_real[i];
            if result < v {
                result = v;
            }
        }
        result
    }
}

/// `scitbx::math::iround`.
fn iround(x: f64) -> i64 {
    if x < 0.0 {
        (x - 0.5) as i64
    } else {
        (x + 0.5) as i64
    }
}

/// `detail::calc_box`: the grid box sampled for one scatterer.
#[derive(Debug)]
struct CalcBox {
    max_d_sq: f64,
    n_points: usize,
    box_min: [i64; 3],
    box_max: [i64; 3],
    box_edges: [i64; 3],
    excessive_radius: bool,
}

impl CalcBox {
    fn new(
        cell: &UnitCell,
        rho_cutoff: f64,
        max_d_sq_upper_bound: f64,
        grid_n: [usize; 3],
        coor_frac: [f64; 3],
        ft: &GaussianFt,
        exp: &mut ExpTable,
    ) -> Result<Self, String> {
        let mut b = CalcBox {
            max_d_sq: 0.0,
            n_points: 1,
            box_min: [0; 3],
            box_max: [0; 3],
            box_edges: [0; 3],
            excessive_radius: false,
        };
        let grid_n_f = grid_n.map(|n| n as f64);
        let max_d_sq_estimate = ft.max_d_sq_estimate(rho_cutoff);
        for i_bv in 0..3 {
            let mut d_frac = [0.0; 3];
            d_frac[i_bv] = 1.0 / grid_n_f[i_bv];
            let d_sq = length_sq(mat_vec(&cell.orth, d_frac));
            let gu_radius = (max_d_sq_estimate / d_sq).sqrt();
            let gu_site = coor_frac[i_bv] * grid_n_f[i_bv];
            let mut box_min_bound = iround(gu_site);
            let mut box_max_bound = box_min_bound;
            if (box_max_bound as f64) < gu_site {
                box_max_bound += 1;
            } else {
                box_min_bound -= 1;
            }
            let lo = box_min_bound.min(iround((gu_site - gu_radius).floor()));
            b.box_min[i_bv] = b.adjust_box_limit(
                cell,
                rho_cutoff,
                max_d_sq_upper_bound,
                &grid_n_f,
                coor_frac,
                ft,
                exp,
                i_bv,
                -1,
                box_min_bound,
                lo,
            )?;
            let hi = box_max_bound.max(iround((gu_site + gu_radius).ceil()));
            b.box_max[i_bv] = b.adjust_box_limit(
                cell,
                rho_cutoff,
                max_d_sq_upper_bound,
                &grid_n_f,
                coor_frac,
                ft,
                exp,
                i_bv,
                1,
                box_max_bound,
                hi,
            )?;
            b.box_edges[i_bv] = b.box_max[i_bv] - b.box_min[i_bv] + 1;
            b.n_points *= b.box_edges[i_bv] as usize;
        }
        Ok(b)
    }

    #[allow(clippy::too_many_arguments)]
    fn adjust_box_limit(
        &mut self,
        cell: &UnitCell,
        rho_cutoff: f64,
        max_d_sq_upper_bound: f64,
        grid_n_f: &[f64; 3],
        coor_frac: [f64; 3],
        ft: &GaussianFt,
        exp: &mut ExpTable,
        i_bv: usize,
        step: i64,
        box_bound: i64,
        mut box_limit: i64,
    ) -> Result<i64, String> {
        let mut d_frac = [0.0; 3];
        let mut just_enlarged = false;
        loop {
            d_frac[i_bv] = step as f64 * (box_limit as f64 / grid_n_f[i_bv] - coor_frac[i_bv]);
            let d_sq = length_sq(mat_vec(&cell.orth, d_frac));
            let abs_rho = ft.rho_real_iso(exp, d_sq)?.abs();
            if abs_rho < rho_cutoff {
                if just_enlarged {
                    box_limit -= step;
                    break;
                }
                if box_limit == box_bound {
                    break;
                }
                box_limit -= step;
            } else {
                if d_sq > max_d_sq_upper_bound {
                    self.excessive_radius = true;
                    if just_enlarged {
                        box_limit -= step;
                    }
                    break;
                }
                if self.max_d_sq < d_sq {
                    self.max_d_sq = d_sq;
                }
                box_limit += step;
                just_enlarged = true;
            }
        }
        Ok(box_limit)
    }
}

// --- The sampled density --------------------------------------------------------

#[derive(Debug)]
enum DensityMap {
    /// `n0 × n1 × n2`, row-major.
    Real(Vec<f64>),
    /// `n0 × n1 × n2`, row-major.
    Complex(Vec<Complex64>),
}

/// `xray::sampled_model_density` with `use_u_base_as_u_extra = false`,
/// `rho_cutoff = 0` (derived), `force_complex = false`.
#[derive(Debug)]
struct SampledDensity {
    map: DensityMap,
    stats: FcalcStats,
}

/// Per scatterer: the weight and the displacement it is sampled with.
#[derive(Debug, Clone, Copy)]
enum Displacement {
    Iso(f64),
    /// `u_cart` and its largest eigenvalue (the sampling radius).
    Aniso([f64; 6], f64),
}

impl SampledDensity {
    fn new(
        structure: &Structure,
        group: &SpaceGroup,
        gaussians: &HashMap<&str, Gaussian>,
        n_real: [usize; 3],
        u_base: f64,
        params: &FftParams,
    ) -> Result<Self, String> {
        let cell = &structure.cell;
        let order_z = group.ops.len();
        let mut stats = FcalcStats {
            d_min: 0.0,
            n_real,
            u_base,
            u_min: -1.0,
            u_extra: -1.0,
            rho_cutoff: 1.0,
            anomalous: false,
            n_contributing_scatterers: 0,
            n_anomalous_scatterers: 0,
            exp_table_size: 0,
            max_sampling_box_n_points: 0,
            sum_sampling_box_n_points: 0,
            max_sampling_box_edges: [0; 3],
            excessive_sampling_radius_i_seqs: Vec::new(),
        };
        let max_d_sq_upper_bound = shortest_vector_sq(cell);
        // weight() = occupancy · (1 / number of site symmetry operations).
        let weights: Vec<f64> = structure
            .scatterers
            .iter()
            .map(|s| {
                if s.multiplicity == 0 || !order_z.is_multiple_of(s.multiplicity) {
                    return Err(format!(
                        "scatterer {}: multiplicity {} does not divide order_z {order_z}",
                        s.label, s.multiplicity
                    ));
                }
                let n_site_ops = order_z / s.multiplicity;
                let wwo = if n_site_ops == 1 {
                    1.0
                } else {
                    1.0 / n_site_ops as f64
                };
                Ok(wwo * s.occupancy)
            })
            .collect::<Result<_, String>>()?;
        let mut displacements: Vec<Option<Displacement>> = Vec::with_capacity(weights.len());
        let mut u_min: Option<f64> = None;
        for (s, &w) in structure.scatterers.iter().zip(&weights) {
            if w == 0.0 {
                displacements.push(None);
                continue;
            }
            stats.n_contributing_scatterers += 1;
            if s.fdp != 0.0 {
                stats.n_anomalous_scatterers += 1;
            }
            let (disp, u) = match &s.u_star {
                Some(u_star) => {
                    let u_cart = u_star_as_u_cart(cell, u_star);
                    let ev = sym_eigenvalues(&u_cart);
                    let max = ev[0].max(ev[1]).max(ev[2]);
                    let min = ev[0].min(ev[1]).min(ev[2]);
                    (Displacement::Aniso(u_cart, max), min)
                }
                None => (Displacement::Iso(s.u_iso), s.u_iso),
            };
            displacements.push(Some(disp));
            u_min = Some(u_min.map_or(u, |m: f64| m.min(u)));
        }
        if let Some(u_min) = u_min {
            stats.u_min = u_min;
            stats.u_extra = u_base - u_min;
        }
        let u_extra = stats.u_extra;
        // rho_cutoff: mean |rho(0)| · wing_cutoff.
        let mut sum_abs_rho_real_0 = 0.0;
        for ((s, &w), disp) in structure
            .scatterers
            .iter()
            .zip(&weights)
            .zip(&displacements)
        {
            let Some(disp) = disp else { continue };
            let g = &gaussians[s.scattering_type.as_str()];
            let ft = match disp {
                Displacement::Iso(u) => GaussianFt::isotropic(g, s.fp, s.fdp, w, *u, u_extra)?,
                Displacement::Aniso(u_cart, _) => {
                    GaussianFt::anisotropic(g, s.fp, s.fdp, w, u_cart, u_extra)?
                }
            };
            sum_abs_rho_real_0 += ft.rho_real_0().abs();
        }
        if sum_abs_rho_real_0 != 0.0 {
            stats.rho_cutoff =
                sum_abs_rho_real_0 / stats.n_contributing_scatterers as f64 * params.wing_cutoff;
        }
        if !positive(stats.rho_cutoff) {
            return Err("sampled_model_density: rho_cutoff ≤ 0".into());
        }
        stats.anomalous = stats.n_anomalous_scatterers != 0;
        let n = n_real[0] * n_real[1] * n_real[2];
        let mut map = if stats.anomalous {
            DensityMap::Complex(vec![Complex64::new(0.0, 0.0); n])
        } else {
            DensityMap::Real(vec![0.0; n])
        };
        let mut exp = ExpTable::new(params.exp_table_one_over_step_size);
        let orth = cell.orth;
        let grid_f = n_real.map(|v| v as i64);
        for (i_seq, ((s, &w), disp)) in structure
            .scatterers
            .iter()
            .zip(&weights)
            .zip(&displacements)
            .enumerate()
        {
            let Some(disp) = disp else { continue };
            let g = &gaussians[s.scattering_type.as_str()];
            let coor = s.site;
            let u_radius = match disp {
                Displacement::Iso(u) => *u,
                Displacement::Aniso(_, max) => *max,
            };
            let mut ft = GaussianFt::isotropic(g, s.fp, s.fdp, w, u_radius, u_extra)?;
            let sbox = CalcBox::new(
                cell,
                stats.rho_cutoff,
                max_d_sq_upper_bound,
                n_real,
                coor,
                &ft,
                &mut exp,
            )?;
            if sbox.excessive_radius {
                stats.excessive_sampling_radius_i_seqs.push(i_seq);
            }
            stats.max_sampling_box_n_points = stats.max_sampling_box_n_points.max(sbox.n_points);
            stats.sum_sampling_box_n_points += sbox.n_points;
            for i in 0..3 {
                stats.max_sampling_box_edges[i] =
                    stats.max_sampling_box_edges[i].max(sbox.box_edges[i]);
            }
            if let Displacement::Aniso(u_cart, _) = disp {
                ft = GaussianFt::anisotropic(g, s.fp, s.fdp, w, u_cart, u_extra)?;
            }
            // The sampling loop (sampling_loop.h).
            let axis = |k: usize| {
                (sbox.box_min[k]..=sbox.box_max[k])
                    .map(|gp| {
                        (
                            gp.rem_euclid(grid_f[k]) as usize,
                            gp as f64 / grid_f[k] as f64 - coor[k],
                        )
                    })
                    .collect::<Vec<_>>()
            };
            let ax1 = axis(1);
            let ax2 = axis(2);
            let o1f1: Vec<f64> = ax1.iter().map(|&(_, f)| orth[1] * f).collect();
            let o4f1: Vec<f64> = ax1.iter().map(|&(_, f)| orth[4] * f).collect();
            let o2f2: Vec<f64> = ax2.iter().map(|&(_, f)| orth[2] * f).collect();
            let o5f2: Vec<f64> = ax2.iter().map(|&(_, f)| orth[5] * f).collect();
            let o8f2: Vec<f64> = ax2.iter().map(|&(_, f)| orth[8] * f).collect();
            let oss = exp.one_over_step_size;
            let fdp = s.fdp;
            for gp0 in sbox.box_min[0]..=sbox.box_max[0] {
                let g0 = gp0.rem_euclid(grid_f[0]) as usize;
                let f0 = gp0 as f64 / grid_f[0] as f64 - coor[0];
                let c00 = orth[0] * f0;
                for (i1, &(g1, _)) in ax1.iter().enumerate() {
                    let row = (g0 * n_real[1] + g1) * n_real[2];
                    let c01 = o1f1[i1] + c00;
                    let c11 = o4f1[i1];
                    for (i2, &(g2, _)) in ax2.iter().enumerate() {
                        let d = [o2f2[i2] + c01, o5f2[i2] + c11, o8f2[i2]];
                        let d_sq = length_sq(d);
                        if d_sq > sbox.max_d_sq {
                            continue;
                        }
                        let i_map = row + g2;
                        let (re, im) = if !ft.anisotropic {
                            let re = if oss == 0.0 {
                                let mut contr = 0.0;
                                for i in 0..ft.n_rho_real_terms {
                                    contr += ft.as_real[i] * (ft.bs_real[i] * d_sq).exp();
                                }
                                contr
                            } else {
                                let mut contr = 0.0;
                                let d_sq_et = d_sq * oss;
                                for i in 0..ft.n_rho_real_terms {
                                    let e = exp.interpolate(ft.bs_real[i] * d_sq_et)?;
                                    contr += ft.as_real[i] * e;
                                }
                                contr
                            };
                            let im = if fdp != 0.0 {
                                ft.rho_imag_iso(&mut exp, d_sq)?
                            } else {
                                0.0
                            };
                            (re, im)
                        } else {
                            let re = ft.rho_real_aniso(&mut exp, d)?;
                            let im = if fdp != 0.0 {
                                ft.rho_imag_aniso(&mut exp, d)?
                            } else {
                                0.0
                            };
                            (re, im)
                        };
                        match &mut map {
                            DensityMap::Real(m) => m[i_map] += re,
                            DensityMap::Complex(m) => {
                                m[i_map].re += re;
                                if fdp != 0.0 {
                                    m[i_map].im += im;
                                }
                            }
                        }
                    }
                }
            }
        }
        stats.exp_table_size = exp.table.len();
        Ok(SampledDensity { map, stats })
    }
}

// --- FFT ----------------------------------------------------------------------

/// The transformed map `Σ ρ(x) exp(+2πi h·x)` at every `h` the grid holds.
#[derive(Debug)]
struct SfMap {
    n_real: [usize; 3],
    /// Real map: the forward (`exp(−2πi h·x)`) transform, `n0 × n1 × (n2/2+1)`.
    /// Complex map: the backward transform, `n0 × n1 × n2`.
    data: Vec<Complex64>,
    half: bool,
}

impl SfMap {
    fn from_real(map: Vec<f64>, n: [usize; 3]) -> Self {
        let h2 = n[2] / 2 + 1;
        let mut planner = RealFftPlanner::<f64>::new();
        let r2c = planner.plan_fft_forward(n[2]);
        let mut data = vec![Complex64::new(0.0, 0.0); n[0] * n[1] * h2];
        data.par_chunks_mut(h2)
            .zip(map.par_chunks(n[2]))
            .for_each_init(
                || (r2c.make_input_vec(), r2c.make_scratch_vec()),
                |(input, scratch), (out, row)| {
                    input.copy_from_slice(row);
                    r2c.process_with_scratch(input, out, scratch).expect("r2c");
                },
            );
        // (n0, n1, h2) → (h2, n0, n1): transform along n1; → (n1, h2, n0): along n0;
        // → (n0, n1, h2).
        let data = rotate(&data, n[0], n[1], h2);
        let data = complex_rows(data, n[1], false);
        let data = rotate(&data, h2, n[0], n[1]);
        let data = complex_rows(data, n[0], false);
        let data = rotate(&data, n[1], h2, n[0]);
        SfMap {
            n_real: n,
            data,
            half: true,
        }
    }

    fn from_complex(map: Vec<Complex64>, n: [usize; 3]) -> Self {
        let data = complex_rows(map, n[2], true);
        let data = rotate(&data, n[0], n[1], n[2]);
        let data = complex_rows(data, n[1], true);
        let data = rotate(&data, n[2], n[0], n[1]);
        let data = complex_rows(data, n[0], true);
        let data = rotate(&data, n[1], n[2], n[0]);
        SfMap {
            n_real: n,
            data,
            half: false,
        }
    }

    /// `Σ ρ(x) exp(+2πi h·x)`.
    fn get(&self, h: [i32; 3]) -> Result<Complex64, String> {
        let n = self.n_real;
        for i in 0..3 {
            let lim = (n[i] as i64 + 1) / 2;
            if i64::from(h[i]).abs() >= lim
                || (n[i].is_multiple_of(2) && i64::from(h[i]).abs() * 2 == n[i] as i64)
            {
                return Err(format!(
                    "Miller index {h:?} not in structure factor map {n:?}"
                ));
            }
        }
        let idx = |h: [i32; 3], n2: usize| {
            let i0 = i64::from(h[0]).rem_euclid(n[0] as i64) as usize;
            let i1 = i64::from(h[1]).rem_euclid(n[1] as i64) as usize;
            let i2 = i64::from(h[2]).rem_euclid(n[2] as i64) as usize;
            (i0 * n[1] + i1) * n2 + i2
        };
        if self.half {
            let h2 = n[2] / 2 + 1;
            if h[2] >= 0 {
                Ok(self.data[idx(h, h2)].conj())
            } else {
                Ok(self.data[idx([-h[0], -h[1], -h[2]], h2)])
            }
        } else {
            Ok(self.data[idx(h, n[2])])
        }
    }
}

/// `(a, b, c) → (c, a, b)`, row-major.
fn rotate(input: &[Complex64], na: usize, nb: usize, nc: usize) -> Vec<Complex64> {
    let mut out = vec![Complex64::new(0.0, 0.0); input.len()];
    out.par_chunks_mut(na * nb)
        .enumerate()
        .for_each(|(k, plane)| {
            for i in 0..na {
                for j in 0..nb {
                    plane[i * nb + j] = input[(i * nb + j) * nc + k];
                }
            }
        });
    out
}

/// A complex DFT of every row of length `n`: `exp(−2πi)` (forward) or
/// `exp(+2πi)` (backward), unnormalised. Each is two real FFTs:
/// `DFT(a + ib) = DFT(a) + i·DFT(b)`.
fn complex_rows(mut data: Vec<Complex64>, n: usize, backward: bool) -> Vec<Complex64> {
    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(n);
    let h = n / 2 + 1;
    data.par_chunks_mut(n).for_each_init(
        || {
            (
                r2c.make_input_vec(),
                r2c.make_output_vec(),
                r2c.make_output_vec(),
                r2c.make_scratch_vec(),
            )
        },
        |(input, a, b, scratch), row| {
            // backward(z) = conj(forward(conj(z))).
            let sign = if backward { -1.0 } else { 1.0 };
            for (x, z) in input.iter_mut().zip(row.iter()) {
                *x = z.re;
            }
            r2c.process_with_scratch(input, a, scratch).expect("r2c");
            for (x, z) in input.iter_mut().zip(row.iter()) {
                *x = sign * z.im;
            }
            r2c.process_with_scratch(input, b, scratch).expect("r2c");
            for (k, z) in row.iter_mut().enumerate() {
                let (ak, bk) = if k < h {
                    (a[k], b[k])
                } else {
                    (a[n - k].conj(), b[n - k].conj())
                };
                let f = ak + Complex64::new(-bk.im, bk.re);
                *z = if backward { f.conj() } else { f };
            }
        },
    );
    data
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::reference::structure::Scatterer;
    use serde_json::Value;

    /// A case written by `tools/parity/gen_fcalc_oracle.py --test-data`.
    fn oracle_case(name: &str) -> (Structure, Vec<[i32; 3]>, f64, Vec<[f64; 2]>) {
        let path = format!(
            "{}/tests/data/fcalc_{name}.json",
            env!("CARGO_MANIFEST_DIR")
        );
        let v: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let nums = |v: &Value| -> Vec<f64> {
            v.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect()
        };
        let scatterers = v["scatterers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| Scatterer {
                label: s["label"].as_str().unwrap().into(),
                scattering_type: s["scattering_type"].as_str().unwrap().into(),
                site: nums(&s["site"]).try_into().unwrap(),
                occupancy: s["occupancy"].as_f64().unwrap(),
                u_iso: s["u_iso"].as_f64().unwrap(),
                u_star: (!s["u_star"].is_null()).then(|| nums(&s["u_star"]).try_into().unwrap()),
                fp: s["fp"].as_f64().unwrap(),
                fdp: s["fdp"].as_f64().unwrap(),
                multiplicity: s["multiplicity"].as_u64().unwrap() as usize,
            })
            .collect();
        let structure = Structure {
            cell: UnitCell::new(nums(&v["cell"]).try_into().unwrap()).unwrap(),
            hall: v["hall"].as_str().unwrap().into(),
            scatterers,
        };
        let indices = v["indices"]
            .as_array()
            .unwrap()
            .iter()
            .map(|h| {
                let h: Vec<i32> = h
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_i64().unwrap() as i32)
                    .collect();
                h.try_into().unwrap()
            })
            .collect();
        let f = v["f_calc"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| nums(f).try_into().unwrap())
            .collect();
        (structure, indices, v["d_min"].as_f64().unwrap(), f)
    }

    /// Every F within 1e-9 of max|F| of mmtbx's (cctbx 2026.11); the oracle
    /// script measures ~1e-15.
    fn check_oracle(name: &str, anomalous: bool) {
        let (structure, indices, d_min, want) = oracle_case(name);
        assert_eq!(structure.has_anomalous(), anomalous);
        let (got, stats) = f_calc_with_stats(&structure, &indices, d_min).unwrap();
        assert_eq!(stats.anomalous, anomalous);
        let max_f = want.iter().map(|f| f[0].hypot(f[1])).fold(0.0, f64::max);
        let worst = got
            .iter()
            .zip(&want)
            .map(|(g, w)| (g[0] - w[0]).hypot(g[1] - w[1]) / max_f)
            .fold(0.0, f64::max);
        assert!(worst < 1e-9, "{name}: |dF|/max|F| = {worst:e}");
    }

    #[test]
    fn oracle_centric_anomalous_special_position() {
        check_oracle("small_p21c_anom", true);
    }

    #[test]
    fn oracle_centred_monoclinic_anisotropic() {
        check_oracle("small_c2_anom", true);
    }

    #[test]
    fn oracle_trigonal_without_anomalous() {
        check_oracle("small_p31", false);
    }

    #[test]
    fn oracle_low_resolution() {
        check_oracle("p212121_lowres", true);
    }

    #[test]
    fn gridding_primes() {
        assert!(check_max_prime(5, 120));
        assert!(!check_max_prime(5, 7 * 8));
        assert_eq!(adjust_gridding(77, 5), 80);
        assert_eq!(adjust_gridding(1, 5), 1);
    }

    #[test]
    fn complex_rows_match_dft() {
        let n = 12;
        let row: Vec<Complex64> = (0..n)
            .map(|i| Complex64::new((i as f64 * 0.37).sin(), (i as f64 * 1.1).cos()))
            .collect();
        for backward in [false, true] {
            let out = complex_rows(row.clone(), n, backward);
            let s = if backward { 1.0 } else { -1.0 };
            for (k, o) in out.iter().enumerate() {
                let mut want = Complex64::new(0.0, 0.0);
                for (j, z) in row.iter().enumerate() {
                    let a = s * 2.0 * PI * (k * j) as f64 / n as f64;
                    want += z * Complex64::new(a.cos(), a.sin());
                }
                assert!((o - want).norm() < 1e-12, "{k} {o} {want}");
            }
        }
    }

    #[test]
    fn eigenvalues_of_symmetric() {
        let ev = sym_eigenvalues(&[2.0, 3.0, 4.0, 0.5, 0.1, -0.3]);
        let mut ev = ev.to_vec();
        ev.sort_by(f64::total_cmp);
        // trace and determinant are invariant
        assert!((ev.iter().sum::<f64>() - 9.0).abs() < 1e-12);
        let det = 2.0 * (3.0 * 4.0 - 0.09) - 0.5 * (0.5 * 4.0 + 0.03) + 0.1 * (-0.15 - 0.3);
        assert!((ev[0] * ev[1] * ev[2] - det).abs() < 1e-12);
    }
}
