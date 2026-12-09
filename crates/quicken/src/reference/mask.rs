//! The bulk-solvent mask structure factors `F_mask` of an atomic model, as mmtbx
//! computes them for `fmodel_from_xray_structure` (`fm.fmodel.arrays.core.f_mask()`).
//!
//! The mmtbx call chain, with the default `mmtbx.masks.mask_master_params`:
//!
//! - `mmtbx.f_model.manager` builds `mmtbx.masks.manager(f_obs, mask_params)` and
//!   calls `shell_f_masks(xray_structure, force_update=True)`;
//! - `manager._load_xrs` drops scatterers with `occupancy <= 0`
//!   (`ignore_zero_occupancy_atoms=True`) and those of scattering type `H` or `D`
//!   (`ignore_hydrogens=True`);
//! - `use_asu_masks=True`: `mmtbx.masks.asu_mask` builds the C++
//!   `mmtbx::masks::atom_mask` on the grid `maptbx.crystal_gridding(unit_cell,
//!   space_group_info, symmetry_flags=use_space_group_symmetry, step=0.6)`, with
//!   `solvent_radius=0.95`, `shrink_truncation_radius=0.7` and the atomic radii of
//!   `cctbx.masks.vdw_radii_from_xray_structure`;
//! - `atom_mask::compute`: a grid point is protein (layer 0) when it lies within
//!   an atom's van der Waals radius (`dist² < r²`), "contact" (layer 1) when within
//!   `r + solvent_radius`, else solvent; a contact point becomes solvent when any
//!   grid point within `shrink_truncation_radius` (`dist² < 0.7²`, strict) of it
//!   was solvent before the shrink, else protein;
//! - `atom_mask::structure_factors(indices)` of the reflections with
//!   `d >= Fmask_res_high = 3.0` Å: `V/(N·order_z)` times the FFT of the asu mask
//!   weighted by site multiplicity, summed over the space group; the other
//!   reflections get `F_mask = 0`.
//!
//! The asu mask is the asymmetric unit of a symmetric whole-cell mask, so this
//! port computes the whole cell directly, periodically, and transforms it:
//! `F_mask(h) = V/N · Σ_cell m(x) · exp(2πi h·x)`. The transform is a separable
//! partial DFT over the low-resolution reflections only.

use quicken_index::symmetry::{DEN, SpaceGroup};
use rayon::prelude::*;

use super::eltbx::vdw_radius;
use super::structure::{Structure, UnitCell};

/// `mask.solvent_radius`.
pub const SOLVENT_RADIUS: f64 = 0.95;
/// `mask.shrink_truncation_radius`.
pub const SHRINK_TRUNCATION_RADIUS: f64 = 0.7;
/// `mask.step` (Å).
pub const GRID_STEP: f64 = 0.6;
/// `mask.Fmask_res_high`: `F_mask = 0` for `d < 3` Å.
pub const FMASK_RES_HIGH: f64 = 3.0;

/// The whole-cell bulk-solvent mask.
#[derive(Debug, Clone, PartialEq)]
pub struct SolventMask {
    /// The grid, as cctbx's `n_real`.
    pub n_real: [usize; 3],
    /// 1 for solvent, 0 for protein, at `(i·n1 + j)·n2 + k` for the grid point
    /// `(i/n0, j/n1, k/n2)`.
    pub data: Vec<u8>,
    /// The number of solvent points: `contact_surface_fraction · N`.
    pub n_solvent: usize,
    /// The number of points outside every atom's `r + solvent_radius` before the
    /// shrink: `accessible_surface_fraction · N`.
    pub n_accessible: usize,
}

/// `F_mask` for `indices`, as (re, im). `d_min` is the high resolution of the
/// F_model set; with the default (step-based) gridding it does not change the mask.
pub fn f_mask(
    structure: &Structure,
    indices: &[[i32; 3]],
    d_min: f64,
) -> Result<Vec<[f64; 2]>, String> {
    let _ = d_min;
    let mask = solvent_mask(structure)?;
    let cell = &structure.cell;
    let selected: Vec<bool> = indices
        .iter()
        .map(|&h| cell.d(h) >= FMASK_RES_HIGH)
        .collect();
    Ok(transform(&mask, cell, indices, &selected))
}

/// The solvent mask of `structure` on mmtbx's grid.
pub fn solvent_mask(structure: &Structure) -> Result<SolventMask, String> {
    let sg = SpaceGroup::from_name(&format!("hall:{}", structure.hall))?;
    let cell = &structure.cell;
    let n = gridding(cell, &sg, GRID_STEP)?;
    let (n0, n1, n2) = (n[0] as i64, n[1] as i64, n[2] as i64);
    let total = n.iter().product::<usize>();

    // Layers: 0 protein, 1 contact, 2 accessible solvent.
    let mut layer = vec![2u8; total];
    let g = &cell.metr_mx;
    let (mr1, mr5, mr9) = (g[0], g[1], g[2]);
    let (tmr2, tmr3, tmr6) = (g[3] * 2.0, g[4] * 2.0, g[5] * 2.0);
    let rp = [cell.r_params[0], cell.r_params[1], cell.r_params[2]];
    let s = [1.0 / n[0] as f64, 1.0 / n[1] as f64, 1.0 / n[2] as f64];
    for sc in &structure.scatterers {
        // `occupancies > 0` (NaN fails it too).
        let occupied = sc.occupancy > 0.0;
        if !occupied || matches!(sc.scattering_type.trim(), "H" | "D") {
            continue;
        }
        let r = vdw_radius(&sc.scattering_type)?;
        let radsq = r * r;
        let prot_cutoff = r + SOLVENT_RADIUS;
        let cutsq = prot_cutoff * prot_cutoff;
        for op in &sg.ops {
            let mut x = [0.0; 3];
            for (i, xi) in x.iter_mut().enumerate() {
                let v = (op.r[i][0] as f64 * sc.site[0]
                    + op.r[i][1] as f64 * sc.site[1]
                    + op.r[i][2] as f64 * sc.site[2])
                    + op.t[i] as f64 / DEN as f64;
                *xi = v - v.floor();
            }
            let lo = |d: usize| ((n[d] as f64) * (x[d] - prot_cutoff * rp[d])).floor() as i64;
            let hi = |d: usize| 1 + ((n[d] as f64) * (x[d] + prot_cutoff * rp[d])).ceil() as i64;
            for i in lo(0)..hi(0) {
                let dx = x[0] - i as f64 * s[0];
                let ii = i.rem_euclid(n0) as usize;
                for j in lo(1)..hi(1) {
                    let dy = x[1] - j as f64 * s[1];
                    let row = (ii * n[1] + j.rem_euclid(n1) as usize) * n[2];
                    for k in lo(2)..hi(2) {
                        let dz = x[2] - k as f64 * s[2];
                        let dist = mr1 * dx * dx
                            + mr5 * dy * dy
                            + mr9 * dz * dz
                            + tmr2 * dx * dy
                            + tmr3 * dx * dz
                            + tmr6 * dy * dz;
                        let new = if dist < radsq {
                            0
                        } else if dist < cutsq {
                            1
                        } else {
                            continue;
                        };
                        let p = &mut layer[row + k.rem_euclid(n2) as usize];
                        if *p > new {
                            *p = new;
                        }
                    }
                }
            }
        }
    }

    let neighbours = find_neighbours(cell, n, SHRINK_TRUNCATION_RADIUS);
    let plane = n[1] * n[2];
    let data: Vec<u8> = layer
        .par_chunks(plane)
        .enumerate()
        .flat_map_iter(|(i, slab)| {
            let (layer, neighbours) = (&layer, &neighbours);
            slab.iter().enumerate().map(move |(jk, &l)| match l {
                0 => 0,
                2 => 1,
                _ => {
                    let (j, k) = ((jk / n[2]) as i64, (jk % n[2]) as i64);
                    let solvent = neighbours.iter().any(|&[p0, p1, p2]| {
                        let a = (i as i64 + p0).rem_euclid(n0) as usize;
                        let b = (j + p1).rem_euclid(n1) as usize;
                        let c = (k + p2).rem_euclid(n2) as usize;
                        layer[(a * n[1] + b) * n[2] + c] == 2
                    });
                    u8::from(solvent)
                }
            })
        })
        .collect();
    let n_solvent = data.iter().map(|&v| v as usize).sum();
    let n_accessible = layer.iter().filter(|&&l| l == 2).count();
    Ok(SolventMask {
        n_real: n,
        data,
        n_solvent,
        n_accessible,
    })
}

/// `find_neighbors` (atom_mask.cpp): grid offsets with `|Δx|² < r²`.
fn find_neighbours(cell: &UnitCell, n: [usize; 3], radius: f64) -> Vec<[i64; 3]> {
    let mut low = [0i64; 3];
    let mut high = [0i64; 3];
    for i in 0..3 {
        let x = radius * cell.r_params[i] * n[i] as f64;
        low[i] = (-x).floor() as i64;
        high[i] = x.ceil() as i64;
    }
    let rsq = radius * radius;
    let mut table = Vec::new();
    for p0 in low[0]..=high[0] {
        for p1 in low[1]..=high[1] {
            for p2 in low[2]..=high[2] {
                let frac = [
                    p0 as f64 / n[0] as f64,
                    p1 as f64 / n[1] as f64,
                    p2 as f64 / n[2] as f64,
                ];
                let x = cell.orthogonalize(frac);
                if x[0] * x[0] + x[1] * x[1] + x[2] * x[2] < rsq {
                    table.push([p0, p1, p2]);
                }
            }
        }
    }
    table
}

/// `V/N · Σ_cell m(x) exp(2πi h·x)` for the selected indices, 0 elsewhere.
fn transform(
    mask: &SolventMask,
    cell: &UnitCell,
    indices: &[[i32; 3]],
    selected: &[bool],
) -> Vec<[f64; 2]> {
    let n = mask.n_real;
    // Friedel: F(-h) = conj F(h); compute h0 >= 0 only.
    let canon = |h: [i32; 3]| {
        if h[0] < 0 || (h[0] == 0 && (h[1] < 0 || (h[1] == 0 && h[2] < 0))) {
            ([-h[0], -h[1], -h[2]], true)
        } else {
            (h, false)
        }
    };
    let mut hmax = [0i64; 3];
    for (h, _) in indices.iter().zip(selected).filter(|(_, s)| **s) {
        let (c, _) = canon(*h);
        for d in 0..3 {
            hmax[d] = hmax[d].max((c[d] as i64).abs());
        }
    }
    let nh = hmax[0] as usize + 1;
    let nk = 2 * hmax[1] as usize + 1;
    let nl = 2 * hmax[2] as usize + 1;
    let tw: Vec<Vec<[f64; 2]>> = (0..3)
        .map(|d| {
            (0..n[d])
                .map(|m| {
                    let a = std::f64::consts::TAU * m as f64 / n[d] as f64;
                    [a.cos(), a.sin()]
                })
                .collect()
        })
        .collect();
    let plane = n[1] * n[2];
    let maskf: Vec<f64> = mask.data.iter().map(|&v| v as f64).collect();

    // a[h][j·n2 + k] = Σ_i m[i][j][k] e^{2πi h i/n0}, h in 0..=hmax0.
    let a: Vec<Vec<[f64; 2]>> = (0..nh)
        .into_par_iter()
        .map(|h| {
            let mut re = vec![0.0; plane];
            let mut im = vec![0.0; plane];
            for i in 0..n[0] {
                let [c, s] = tw[0][(h * i) % n[0]];
                let m = &maskf[i * plane..(i + 1) * plane];
                for ((r, x), &v) in re.iter_mut().zip(im.iter_mut()).zip(m) {
                    *r += v * c;
                    *x += v * s;
                }
            }
            re.into_iter().zip(im).map(|(r, x)| [r, x]).collect()
        })
        .collect();

    // c[h][k][l] = Σ_j Σ_kz a[h][j][kz] e^{2πi (k j/n1 + l kz/n2)}.
    let wrap = |v: i64, m: usize| v.rem_euclid(m as i64) as usize;
    let c: Vec<Vec<[f64; 2]>> = a
        .par_iter()
        .map(|ah| {
            let mut out = vec![[0.0; 2]; nk * nl];
            let mut b = vec![[0.0; 2]; n[2]];
            for ki in 0..nk {
                let k = ki as i64 - hmax[1];
                b.iter_mut().for_each(|v| *v = [0.0; 2]);
                for j in 0..n[1] {
                    let [tc, ts] = tw[1][wrap(k * j as i64, n[1])];
                    let row = &ah[j * n[2]..(j + 1) * n[2]];
                    for (bv, av) in b.iter_mut().zip(row) {
                        bv[0] += av[0] * tc - av[1] * ts;
                        bv[1] += av[0] * ts + av[1] * tc;
                    }
                }
                for li in 0..nl {
                    let l = li as i64 - hmax[2];
                    let mut sum = [0.0; 2];
                    for (kz, bv) in b.iter().enumerate() {
                        let [tc, ts] = tw[2][wrap(l * kz as i64, n[2])];
                        sum[0] += bv[0] * tc - bv[1] * ts;
                        sum[1] += bv[0] * ts + bv[1] * tc;
                    }
                    out[ki * nl + li] = sum;
                }
            }
            out
        })
        .collect();

    let scale = cell.volume / (n[0] * n[1] * n[2]) as f64;
    indices
        .iter()
        .zip(selected)
        .map(|(&h, &sel)| {
            if !sel {
                return [0.0, 0.0];
            }
            let (hc, conj) = canon(h);
            let ki = (hc[1] as i64 + hmax[1]) as usize;
            let li = (hc[2] as i64 + hmax[2]) as usize;
            let v = c[hc[0] as usize][ki * nl + li];
            let im = if conj { -v[1] } else { v[1] };
            [v[0] * scale, im * scale]
        })
        .collect()
}

/// `maptbx.crystal_gridding(unit_cell, space_group_info,
/// symmetry_flags=use_space_group_symmetry, step=step).n_real()`
/// (`cctbx::maptbx::determine_gridding`, max_prime 5).
pub fn gridding(cell: &UnitCell, sg: &SpaceGroup, step: f64) -> Result<[usize; 3], String> {
    let d_min = 2.0 * step;
    let resolution_factor = 0.5;
    let mandatory = refine_gridding(sg, [1, 1, 1]);
    let max_h = max_miller_indices(cell, d_min * 2.0 * resolution_factor, 1e-4);
    let mut grid = [0i64; 3];
    for i in 0..3 {
        grid[i] = adjust_gridding(max_h[i] * 2 + 1, 5, mandatory[i])?;
    }
    let g_limit = grid.iter().copied().max().unwrap_or(0) + 1;
    let mut best_size = 0i64;
    let mut best = [0i64; 3];
    let mut l0 = grid[0];
    while l0 < g_limit {
        let mut l1 = grid[1];
        while l1 < g_limit {
            let mut l2 = grid[2];
            while l2 < g_limit {
                let lp = [l0, l1, l2];
                let mut trial = [0i64; 3];
                for i in 0..3 {
                    trial[i] = adjust_gridding(lp[i], 5, mandatory[i])?;
                }
                let trial = refine_gridding(sg, trial);
                if best_size == 0 && trial == grid {
                    return Ok(grid.map(|v| v as usize));
                }
                let size = trial.iter().product::<i64>();
                if best_size == 0 || size < best_size {
                    best = trial;
                    best_size = size;
                }
                l2 += mandatory[2];
            }
            l1 += mandatory[1];
        }
        l0 += mandatory[0];
    }
    Ok(best.map(|v| v as usize))
}

fn gcd(mut a: i64, mut b: i64) -> i64 {
    loop {
        if b == 0 {
            return a.abs();
        }
        let next = a % b;
        a = b;
        b = next;
    }
}

fn lcm(a: i64, b: i64) -> i64 {
    if a == 0 || b == 0 {
        return 0;
    }
    (a / gcd(a, b) * b).abs()
}

/// `space_group::refine_gridding`.
fn refine_gridding(sg: &SpaceGroup, grid: [i64; 3]) -> [i64; 3] {
    let norm_den = |num: i64, den: i64| den / gcd(num, den);
    let mut prev = grid;
    let mut refined = grid;
    loop {
        for op in &sg.ops {
            let g = refined;
            let mut result = [0i64; 3];
            for ir in 0..3 {
                result[ir] = lcm(g[ir], norm_den(op.t[ir] as i64, DEN as i64));
                for ic in 0..3 {
                    result[ir] = lcm(result[ir], norm_den(op.r[ir][ic] as i64, g[ic]));
                }
            }
            refined = result;
        }
        if refined == prev {
            return refined;
        }
        prev = refined;
    }
}

/// `unit_cell::max_miller_indices`.
fn max_miller_indices(cell: &UnitCell, d_min: f64, tolerance: f64) -> [i64; 3] {
    let g = &cell.r_metr_mx;
    let gv = |v: [f64; 3]| {
        [
            g[0] * v[0] + g[3] * v[1] + g[4] * v[2],
            g[3] * v[0] + g[1] * v[1] + g[5] * v[2],
            g[4] * v[0] + g[5] * v[1] + g[2] * v[2],
        ]
    };
    let mut out = [0i64; 3];
    for i in 0..3 {
        let mut u = [0.0; 3];
        let mut v = [0.0; 3];
        u[(i + 1) % 3] = 1.0;
        v[(i + 2) % 3] = 1.0;
        let (a, b) = (gv(u), gv(v));
        let uxv = [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ];
        let guxv = gv(uxv);
        let uxv2 = uxv[0] * guxv[0] + uxv[1] * guxv[1] + uxv[2] * guxv[2];
        out[i] = (uxv[i] / uxv2.sqrt() / d_min + tolerance) as i64;
    }
    out
}

/// `scitbx::fftpack::adjust_gridding`.
fn adjust_gridding(min_grid: i64, max_prime: i64, mandatory: i64) -> Result<i64, String> {
    let mandatory = mandatory.max(1);
    let check = |n: i64| {
        let mut r = n;
        while r % 2 == 0 && r > 0 {
            r /= 2;
        }
        let mut f = 3;
        while r > 1 {
            if f > max_prime {
                return false;
            }
            while r % f == 0 {
                r /= f;
            }
            f += 2;
        }
        true
    };
    let mut grid = (min_grid / mandatory) * mandatory;
    if grid < min_grid {
        grid += mandatory;
    }
    if !check(mandatory) {
        return Err("adjust_gridding: mandatory_factor contains prime > max_prime".into());
    }
    while !check(grid) {
        grid += mandatory;
    }
    Ok(grid)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::structure::Scatterer;
    use serde_json::Value;

    /// Cases written by `tools/parity/gen_fmask_oracle.py --write-test-data`.
    const CASES: &[(&str, &str)] = &[
        (
            "p21_mono_d2",
            include_str!("../../tests/data/fmask/p21_mono_d2.json"),
        ),
        (
            "p21_mono_d1p4",
            include_str!("../../tests/data/fmask/p21_mono_d1p4.json"),
        ),
        (
            "p61_hex_d2p5",
            include_str!("../../tests/data/fmask/p61_hex_d2p5.json"),
        ),
        (
            "c2_anom_d1p8",
            include_str!("../../tests/data/fmask/c2_anom_d1p8.json"),
        ),
        (
            "i222_d2p2",
            include_str!("../../tests/data/fmask/i222_d2p2.json"),
        ),
        (
            "r3_hex_d2",
            include_str!("../../tests/data/fmask/r3_hex_d2.json"),
        ),
        (
            "p1_tric_d2",
            include_str!("../../tests/data/fmask/p1_tric_d2.json"),
        ),
    ];

    fn floats(v: &Value) -> Vec<f64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect()
    }

    fn load(text: &str) -> (Structure, Vec<[i32; 3]>, f64, Value) {
        let case: Value = serde_json::from_str(text).unwrap();
        let cell = UnitCell::new(floats(&case["cell"]).try_into().unwrap()).unwrap();
        let scatterers = case["scatterers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| Scatterer {
                label: s["label"].as_str().unwrap().to_string(),
                scattering_type: s["scattering_type"].as_str().unwrap().to_string(),
                site: floats(&s["site"]).try_into().unwrap(),
                occupancy: s["occupancy"].as_f64().unwrap(),
                u_iso: s["u_iso"].as_f64().unwrap(),
                u_star: None,
                fp: s["fp"].as_f64().unwrap(),
                fdp: s["fdp"].as_f64().unwrap(),
                multiplicity: s["multiplicity"].as_u64().unwrap() as usize,
            })
            .collect();
        let structure = Structure {
            cell,
            hall: case["hall"].as_str().unwrap().to_string(),
            scatterers,
        };
        let indices = case["indices"]
            .as_array()
            .unwrap()
            .iter()
            .map(|h| {
                let v = h.as_array().unwrap();
                [0, 1, 2].map(|i| v[i].as_i64().unwrap() as i32)
            })
            .collect();
        let d_min = case["d_min"].as_f64().unwrap();
        (structure, indices, d_min, case["expected"].clone())
    }

    #[test]
    fn matches_mmtbx() {
        for (name, text) in CASES {
            let (structure, indices, d_min, expected) = load(text);
            let mask = solvent_mask(&structure).unwrap();
            let n_real: Vec<usize> = expected["n_real"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            assert_eq!(mask.n_real.to_vec(), n_real, "{name}: grid");
            assert_eq!(
                mask.n_solvent as u64,
                expected["n_solvent"].as_u64().unwrap(),
                "{name}: solvent"
            );
            assert_eq!(
                mask.n_accessible as u64,
                expected["n_accessible"].as_u64().unwrap(),
                "{name}: accessible"
            );
            let want: Vec<[f64; 2]> = expected["f_mask"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| floats(v).try_into().unwrap())
                .collect();
            let got = f_mask(&structure, &indices, d_min).unwrap();
            assert_eq!(got.len(), want.len());
            let max = want.iter().map(|w| w[0].hypot(w[1])).fold(0.0, f64::max);
            for (h, (g, w)) in indices.iter().zip(got.iter().zip(&want)) {
                assert_eq!(*g == [0.0, 0.0], *w == [0.0, 0.0], "{name} {h:?}: zero set");
                let diff = (g[0] - w[0]).hypot(g[1] - w[1]);
                assert!(diff <= 1e-12 * max, "{name} {h:?}: {g:?} vs {w:?}");
            }
        }
    }

    /// The mask is invariant under the space group.
    #[test]
    fn mask_is_symmetric() {
        let (structure, ..) = load(CASES[2].1);
        let sg = SpaceGroup::from_name(&format!("hall:{}", structure.hall)).unwrap();
        let mask = solvent_mask(&structure).unwrap();
        let n = mask.n_real.map(|v| v as i64);
        let at = |p: [i64; 3]| {
            let q = [0, 1, 2].map(|d| p[d].rem_euclid(n[d]) as usize);
            mask.data[(q[0] * mask.n_real[1] + q[1]) * mask.n_real[2] + q[2]]
        };
        for op in &sg.ops {
            for i in 0..n[0] {
                for j in 0..n[1] {
                    for k in 0..n[2] {
                        let p = [i, j, k];
                        let q = [0, 1, 2].map(|r| {
                            (0..3).map(|c| op.r[r][c] as i64 * p[c]).sum::<i64>()
                                + op.t[r] as i64 * n[r] / DEN as i64
                        });
                        assert_eq!(at(p), at(q));
                    }
                }
            }
        }
    }

    #[test]
    fn gridding_helpers() {
        assert_eq!(adjust_gridding(91, 5, 1).unwrap(), 96);
        assert_eq!(adjust_gridding(7, 5, 2).unwrap(), 8);
        assert!(adjust_gridding(7, 5, 7).is_err());
        assert_eq!(gcd(-4, 6), 2);
        assert_eq!(lcm(4, 6), 12);
    }
}
