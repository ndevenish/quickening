//! R-free flags for the merged MTZ (`FreeR_flag`), as `dials.merge` makes them with
//! cctbx's `generate_r_free_flags` (CCP4 convention, on the lattice symmetry), but
//! seeded.
//!
//! cctbx (`miller.set.generate_r_free_flags_on_lattice_symmetry`, `format="ccp4"`):
//!
//! 1. The fraction is capped by `max_free`: `min(n·fraction, max_free) / n`, `n` the
//!    reflections of the set (the merged non-anomalous indices, or the complete set
//!    with `relative_to_complete_set`).
//! 2. The set goes to its Niggli cell, takes the lattice symmetry found there
//!    (`sgtbx::lattice_symmetry::group`, below) and is merged in it, Friedel mates
//!    together.
//! 3. Each of those reflections gets `random.randint(0, iround(1 / fraction) − 1)`
//!    (`r_free_utils.assign_random_r_free_flags`), Python's unseeded generator. With
//!    CCP4 flags the shells (`use_dataman_shells`, `n_shells`) are not used: cctbx
//!    refuses the combination.
//! 4. The flags are expanded back, so reflections related by the lattice symmetry or
//!    by Friedel's law share one.
//!
//! quicken keeps 1, 2 and 4, and replaces the draw by a hash: a reflection's flag
//! is a 64-bit hash of its class (the largest index of its orbit under the lattice
//! symmetry, the space group and the inversion, in the Niggli basis) and
//! `r_free_flags.seed`, mapped onto `0 ..= flag_max`. The flags are uniform as
//! cctbx's are, but fixed: the same reflection gets the same flag in every run, for
//! any input order, and in partial or incremental merges (only `flag_max` depends on
//! the number of reflections, through `max_free`).
//!
//! **The lattice symmetry** (`cctbx/sgtbx/lattice_symmetry.cpp`, Le Page 1982):
//! cctbx tests the 81 two-fold axes a reduced cell can have (`TWO_FOLDS`, from
//! `lattice_symmetry.h`): direct axis `u`, reciprocal `h`, rotation
//! `R = 2 u hᵀ / (u·h) − I`. An axis is a candidate when the angle δ between `u` and
//! `h` in Cartesian space is at most `max_delta`. Candidates are added in order of
//! increasing δ; the group is closed after each, and the loop stops at the first
//! that makes it non-crystallographic. With `enforce_max_delta_for_generated_two_folds`
//! (cctbx's default), an axis is skipped if a two-fold the closure generates has
//! δ > `max_delta`.

use quicken_index::crystal::Crystal;
use quicken_index::known::z2p;
use quicken_index::linalg::{M3, V3, dot, inverse, mat_mul, transpose};
use quicken_index::symmetry::SpaceGroup;

use super::cell::Cell;

type IM3 = [[i32; 3]; 3];

const I3: IM3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

/// `(u, h, R)` for each two-fold of a reduced cell, `R` row-major
/// (cctbx's `reduced_cell_two_folds`).
#[rustfmt::skip]
const TWO_FOLDS: [([i32; 3], [i32; 3], [i32; 9]); 81] = [
    ([-1,1,1], [0,1,1], [-1,-1,-1,0,0,1,0,1,0]),
    ([1,-2,1], [0,1,0], [-1,-1,0,0,1,0,0,-1,-1]),
    ([-1,2,0], [0,1,0], [-1,-1,0,0,1,0,0,0,-1]),
    ([-1,2,1], [0,1,0], [-1,-1,0,0,1,0,0,1,-1]),
    ([1,-1,1], [0,-1,1], [-1,-1,1,0,0,-1,0,-1,0]),
    ([-1,-1,2], [0,0,1], [-1,0,-1,0,-1,-1,0,0,1]),
    ([-1,0,2], [0,0,1], [-1,0,-1,0,-1,0,0,0,1]),
    ([-1,1,2], [0,0,1], [-1,0,-1,0,-1,1,0,0,1]),
    ([0,-1,1], [1,-1,1], [-1,0,0,-1,0,-1,1,-1,0]),
    ([0,1,1], [-1,1,1], [-1,0,0,-1,0,1,-1,1,0]),
    ([0,1,0], [1,-2,1], [-1,0,0,-1,1,-1,0,0,-1]),
    ([0,1,0], [-1,2,0], [-1,0,0,-1,1,0,0,0,-1]),
    ([0,1,0], [-1,2,1], [-1,0,0,-1,1,1,0,0,-1]),
    ([0,-1,2], [0,0,1], [-1,0,0,0,-1,-1,0,0,1]),
    ([0,0,1], [-1,-1,2], [-1,0,0,0,-1,0,-1,-1,1]),
    ([0,0,1], [-1,0,2], [-1,0,0,0,-1,0,-1,0,1]),
    ([0,0,1], [-1,1,2], [-1,0,0,0,-1,0,-1,1,1]),
    ([0,0,1], [0,-1,2], [-1,0,0,0,-1,0,0,-1,1]),
    ([0,0,1], [0,0,1], [-1,0,0,0,-1,0,0,0,1]),
    ([0,0,1], [0,1,2], [-1,0,0,0,-1,0,0,1,1]),
    ([0,0,1], [1,-1,2], [-1,0,0,0,-1,0,1,-1,1]),
    ([0,0,1], [1,0,2], [-1,0,0,0,-1,0,1,0,1]),
    ([0,0,1], [1,1,2], [-1,0,0,0,-1,0,1,1,1]),
    ([0,1,2], [0,0,1], [-1,0,0,0,-1,1,0,0,1]),
    ([0,-1,1], [0,-1,1], [-1,0,0,0,0,-1,0,-1,0]),
    ([0,1,1], [0,1,1], [-1,0,0,0,0,1,0,1,0]),
    ([0,1,0], [0,-2,1], [-1,0,0,0,1,-1,0,0,-1]),
    ([0,-2,1], [0,1,0], [-1,0,0,0,1,0,0,-1,-1]),
    ([0,1,0], [0,1,0], [-1,0,0,0,1,0,0,0,-1]),
    ([0,2,1], [0,1,0], [-1,0,0,0,1,0,0,1,-1]),
    ([0,1,0], [0,2,1], [-1,0,0,0,1,1,0,0,-1]),
    ([0,-1,1], [-1,-1,1], [-1,0,0,1,0,-1,-1,-1,0]),
    ([0,1,1], [1,1,1], [-1,0,0,1,0,1,1,1,0]),
    ([0,1,0], [-1,-2,1], [-1,0,0,1,1,-1,0,0,-1]),
    ([0,1,0], [1,2,0], [-1,0,0,1,1,0,0,0,-1]),
    ([0,1,0], [1,2,1], [-1,0,0,1,1,1,0,0,-1]),
    ([1,-1,2], [0,0,1], [-1,0,1,0,-1,-1,0,0,1]),
    ([1,0,2], [0,0,1], [-1,0,1,0,-1,0,0,0,1]),
    ([1,1,2], [0,0,1], [-1,0,1,0,-1,1,0,0,1]),
    ([-1,-1,1], [0,-1,1], [-1,1,-1,0,0,-1,0,-1,0]),
    ([-1,-2,1], [0,1,0], [-1,1,0,0,1,0,0,-1,-1]),
    ([1,2,0], [0,1,0], [-1,1,0,0,1,0,0,0,-1]),
    ([1,2,1], [0,1,0], [-1,1,0,0,1,0,0,1,-1]),
    ([1,1,1], [0,1,1], [-1,1,1,0,0,1,0,1,0]),
    ([-1,1,0], [-1,1,1], [0,-1,-1,-1,0,1,0,0,-1]),
    ([-1,0,1], [-1,1,1], [0,-1,-1,0,-1,0,-1,1,0]),
    ([-1,1,1], [-1,1,0], [0,-1,0,-1,0,0,-1,1,-1]),
    ([-1,1,0], [-1,1,0], [0,-1,0,-1,0,0,0,0,-1]),
    ([1,-1,1], [-1,1,0], [0,-1,0,-1,0,0,1,-1,-1]),
    ([-1,1,0], [1,-1,1], [0,-1,1,-1,0,-1,0,0,-1]),
    ([1,0,1], [1,-1,1], [0,-1,1,0,-1,0,1,-1,0]),
    ([-1,1,1], [-1,0,1], [0,0,-1,-1,-1,1,-1,0,0]),
    ([-1,0,1], [-1,0,1], [0,0,-1,0,-1,0,-1,0,0]),
    ([-1,-1,1], [-1,0,1], [0,0,-1,1,-1,-1,-1,0,0]),
    ([1,-1,1], [1,0,1], [0,0,1,-1,-1,-1,1,0,0]),
    ([1,0,1], [1,0,1], [0,0,1,0,-1,0,1,0,0]),
    ([1,1,1], [1,0,1], [0,0,1,1,-1,1,1,0,0]),
    ([-1,0,1], [-1,-1,1], [0,1,-1,0,-1,0,-1,-1,0]),
    ([1,1,0], [-1,-1,1], [0,1,-1,1,0,-1,0,0,-1]),
    ([-1,-1,1], [1,1,0], [0,1,0,1,0,0,-1,-1,-1]),
    ([1,1,0], [1,1,0], [0,1,0,1,0,0,0,0,-1]),
    ([1,1,1], [1,1,0], [0,1,0,1,0,0,1,1,-1]),
    ([1,0,1], [1,1,1], [0,1,1,0,-1,0,1,1,0]),
    ([1,1,0], [1,1,1], [0,1,1,1,0,1,0,0,-1]),
    ([1,0,0], [-2,1,1], [1,-1,-1,0,-1,0,0,0,-1]),
    ([1,0,0], [-2,1,0], [1,-1,0,0,-1,0,0,0,-1]),
    ([1,0,0], [2,-1,1], [1,-1,1,0,-1,0,0,0,-1]),
    ([1,0,0], [-2,0,1], [1,0,-1,0,-1,0,0,0,-1]),
    ([-2,1,1], [1,0,0], [1,0,0,-1,-1,0,-1,0,-1]),
    ([-2,1,0], [1,0,0], [1,0,0,-1,-1,0,0,0,-1]),
    ([2,-1,1], [1,0,0], [1,0,0,-1,-1,0,1,0,-1]),
    ([-2,0,1], [1,0,0], [1,0,0,0,-1,0,-1,0,-1]),
    ([1,0,0], [1,0,0], [1,0,0,0,-1,0,0,0,-1]),
    ([2,0,1], [1,0,0], [1,0,0,0,-1,0,1,0,-1]),
    ([-2,-1,1], [1,0,0], [1,0,0,1,-1,0,-1,0,-1]),
    ([2,1,0], [1,0,0], [1,0,0,1,-1,0,0,0,-1]),
    ([2,1,1], [1,0,0], [1,0,0,1,-1,0,1,0,-1]),
    ([1,0,0], [2,0,1], [1,0,1,0,-1,0,0,0,-1]),
    ([1,0,0], [-2,-1,1], [1,1,-1,0,-1,0,0,0,-1]),
    ([1,0,0], [2,1,0], [1,1,0,0,-1,0,0,0,-1]),
    ([1,0,0], [2,1,1], [1,1,1,0,-1,0,0,0,-1]),
];

/// What the flags are made from (`r_free_flags`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    pub fraction: f64,
    pub max_free: Option<i64>,
    pub use_lattice_symmetry: bool,
    pub lattice_symmetry_max_delta: f64,
    pub seed: u64,
}

fn imul(a: &IM3, b: &IM3) -> IM3 {
    let mut r = [[0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}

fn itranspose(m: &IM3) -> IM3 {
    let mut r = [[0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = m[j][i];
        }
    }
    r
}

fn ivec(m: &IM3, v: [i32; 3]) -> [i32; 3] {
    [0, 1, 2].map(|i| (0..3).map(|k| m[i][k] * v[k]).sum())
}

fn idet(m: &IM3) -> i32 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// The adjugate: `m · adj(m) = det(m) · I`.
fn iadj(m: &IM3) -> IM3 {
    let c = |i: usize, j: usize| {
        let (i1, i2, j1, j2) = ((i + 1) % 3, (i + 2) % 3, (j + 1) % 3, (j + 2) % 3);
        m[i1][j1] * m[i2][j2] - m[i1][j2] * m[i2][j1]
    };
    let mut r = [[0; 3]; 3];
    for (i, row) in r.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = c(j, i);
        }
    }
    r
}

fn to_f64(m: &IM3) -> M3 {
    m.map(|row| row.map(f64::from))
}

/// The nearest integer matrix, if every entry is within 1e-6 of it.
fn to_int(m: &M3) -> Option<IM3> {
    let mut r = [[0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let v = m[i][j].round();
            if (m[i][j] - v).abs() > 1e-6 || v.abs() > 1e6 {
                return None;
            }
            r[i][j] = v as i32;
        }
    }
    Some(r)
}

/// libtbx's `iround`: halves away from zero.
pub fn iround(x: f64) -> i64 {
    if x < 0.0 {
        (x - 0.5) as i64
    } else {
        (x + 0.5) as i64
    }
}

/// The largest flag value, and the fraction after `max_free`, for a set of
/// `n` reflections (`generate_r_free_flags_on_lattice_symmetry`, then
/// `assign_random_r_free_flags`).
pub fn flag_max(n: usize, fraction: f64, max_free: Option<i64>) -> Result<(i64, f64), String> {
    if n == 0 {
        return Err("An array of size zero is given for Free R flag generation".into());
    }
    if !(fraction > 0.0 && fraction < 0.5) {
        return Err("R-free flags fraction must be greater than 0 and less than 0.5.".into());
    }
    let mut fraction = fraction;
    if let Some(max_free) = max_free {
        fraction = (n as f64 * fraction).min(max_free as f64) / n as f64;
    }
    // As assign_random_r_free_flags' assertions.
    if !(fraction > 0.0 && fraction < 0.5) {
        return Err(format!(
            "R-free flags: max_free={} leaves a fraction of {fraction} of {n} reflections",
            max_free.map_or("None".into(), |m| m.to_string())
        ));
    }
    Ok((iround(1.0 / fraction) - 1, fraction))
}

/// Cartesian basis vectors (rows) of a cell, a along x, b in the xy plane.
fn basis(params: &[f64; 6]) -> M3 {
    let [a, b, c, al, be, ga] = *params;
    let (ca, cb, cg) = (
        al.to_radians().cos(),
        be.to_radians().cos(),
        ga.to_radians().cos(),
    );
    let sg = ga.to_radians().sin();
    let cy = (ca - cb * cg) / sg;
    let cz = (1.0 - cb * cb - cy * cy).max(0.0).sqrt();
    [
        [a, 0.0, 0.0],
        [b * cg, b * sg, 0.0],
        [c * cb, c * cy, c * cz],
    ]
}

/// `Σ_i v_i m_i`: coordinates `v` in the basis of `m`'s rows.
fn combine(v: [f64; 3], m: &M3) -> V3 {
    [0, 1, 2].map(|j| (0..3).map(|i| v[i] * m[i][j]).sum())
}

/// cos δ of a two-fold with direct axis `u` and reciprocal axis `h`, in a
/// basis with direct vectors `direct` and reciprocal vectors `recip` (rows).
fn cos_delta(u: [f64; 3], h: [f64; 3], direct: &M3, recip: &M3) -> f64 {
    let t = combine(u, direct);
    let tau = combine(h, recip);
    dot(t, tau).abs() / (dot(t, t) * dot(tau, tau)).sqrt()
}

/// The closure of `group` with `extra`, or `None` if it is not a finite
/// crystallographic point group.
fn close(group: &[IM3], extra: &[IM3]) -> Option<Vec<IM3>> {
    let mut g: Vec<IM3> = vec![I3];
    for e in group.iter().chain(extra) {
        if !g.contains(e) {
            g.push(*e);
        }
    }
    let mut i = 0;
    while i < g.len() {
        let mut j = 0;
        while j <= i {
            for p in [imul(&g[i], &g[j]), imul(&g[j], &g[i])] {
                if g.contains(&p) {
                    continue;
                }
                // Every element of a crystallographic point group has order
                // 1, 2, 3, 4 or 6, and the group at most 48 elements.
                let mut q = p;
                let finite = (0..6).any(|_| {
                    let one = q == I3;
                    q = imul(&q, &p);
                    one
                });
                if !finite || g.len() >= 48 {
                    return None;
                }
                g.push(p);
            }
            j += 1;
        }
        i += 1;
    }
    Some(g)
}

/// The largest δ (degrees) of the proper two-folds of `group` (direct-space
/// rotations in the basis of `direct`), as `lattice_symmetry::find_max_delta`.
fn max_delta(group: &[IM3], direct: &M3, recip: &M3) -> f64 {
    let mut min_cos: f64 = 1.0;
    for r in group {
        if r[0][0] + r[1][1] + r[2][2] != -1 || idet(r) != 1 {
            continue;
        }
        // R + I = 2 u hᵀ / (u·h): its columns lie along u, its rows along h.
        let p = [0, 1, 2].map(|i| [0, 1, 2].map(|j| r[i][j] + i32::from(i == j)));
        let u = (0..3)
            .map(|j| [p[0][j], p[1][j], p[2][j]])
            .find(|c| *c != [0; 3])
            .expect("a two-fold has R + I ≠ 0");
        let h = *p.iter().find(|r| **r != [0; 3]).expect("R + I ≠ 0");
        min_cos = min_cos.min(cos_delta(u.map(f64::from), h.map(f64::from), direct, recip));
    }
    if min_cos > 1.0 - f64::EPSILON {
        0.0
    } else {
        min_cos.acos().to_degrees()
    }
}

/// cctbx's lattice symmetry of a reduced cell (direct vectors as the rows of
/// `direct`): direct-space rotations, the identity first.
pub fn lattice_group(direct: &M3, max_delta_deg: f64) -> Vec<IM3> {
    let recip = transpose(&inverse(direct).expect("a cell has a volume"));
    let min_cos = max_delta_deg.to_radians().cos().min(1.0 - f64::EPSILON);
    let mut candidates: Vec<(f64, usize)> = TWO_FOLDS
        .iter()
        .enumerate()
        .filter_map(|(i, (u, h, _))| {
            let c = cos_delta(u.map(f64::from), h.map(f64::from), direct, &recip);
            (c >= min_cos).then_some((c, i))
        })
        .collect();
    // af::sort_permutation(reverse=true): decreasing cos δ.
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut group = vec![I3];
    for (_, i) in candidates {
        let r = TWO_FOLDS[i].2;
        let r = [[r[0], r[1], r[2]], [r[3], r[4], r[5]], [r[6], r[7], r[8]]];
        let Some(expanded) = close(&group, &[r]) else {
            break;
        };
        if max_delta(&expanded, direct, &recip) > max_delta_deg {
            continue;
        }
        group = expanded;
    }
    group
}

/// The R-free classes of a space group's reflections in a cell: indices
/// related by the lattice symmetry (with `use_lattice_symmetry`), by the
/// space group or by Friedel's law share a class, and so a flag.
#[derive(Debug, Clone)]
pub struct Classes {
    /// Conventional index → primitive index times `z_det`: `adj(Zᵀ)`.
    to_primitive: IM3,
    z_det: i32,
    /// Primitive → Niggli index.
    to_niggli: IM3,
    /// The group acting on Niggli Miller indices, inversion included.
    group: Vec<IM3>,
    /// The order of the lattice symmetry's rotation group.
    pub lattice_order: usize,
}

impl Classes {
    pub fn new(
        cell: &Cell,
        space_group: &SpaceGroup,
        use_lattice_symmetry: bool,
        max_delta_deg: f64,
    ) -> Result<Self, String> {
        let symbol = space_group.lattice_symbol();
        let z = z2p(symbol)
            .ok_or_else(|| format!("R-free flags: unsupported lattice centring {symbol}"))?;
        let z_det = idet(&z);
        let z_inv = inverse(&to_f64(&z)).expect("z2p is invertible");
        let conventional = basis(&cell.params);
        // Primitive vector i = Σ_j a_z_j (Z⁻¹)_ji.
        let primitive = mat_mul(&transpose(&z_inv), &conventional);
        let niggli = Crystal::new(primitive[0], primitive[1], primitive[2])
            .niggli_reduced()
            .ok_or("R-free flags: the Niggli reduction did not converge")?;
        let direct = [niggli.a, niggli.b, niggli.c];
        let to_niggli = to_int(&mat_mul(
            &direct,
            &inverse(&primitive).expect("a basis has a volume"),
        ))
        .ok_or("R-free flags: the Niggli cell is not a basis of the lattice")?;
        let lattice: Vec<IM3> = if use_lattice_symmetry {
            lattice_group(&direct, max_delta_deg)
        } else {
            vec![I3]
        };
        let lattice_order = lattice.len();
        // A direct rotation R acts on Miller indices as Rᵀ.
        let mut gens: Vec<IM3> = lattice.iter().map(itranspose).collect();
        gens.push(I3.map(|row| row.map(|v| -v)));
        // The space group's rotations (h' = Rᵀ h) in the Niggli basis:
        // N Z⁻ᵀ Rᵀ Zᵀ N⁻¹.
        let n = to_f64(&to_niggli);
        let n_inv = inverse(&n).expect("a basis change");
        let left = mat_mul(&n, &transpose(&z_inv));
        let right = mat_mul(&transpose(&to_f64(&z)), &n_inv);
        for op in &space_group.ops {
            let m = mat_mul(&mat_mul(&left, &to_f64(&itranspose(&op.r))), &right);
            gens.push(to_int(&m).ok_or(
                "R-free flags: a space-group rotation is not integral in the Niggli cell",
            )?);
        }
        let group = close(&[], &gens).ok_or(
            "R-free flags: the lattice symmetry and the space group do not form a point group",
        )?;
        Ok(Self {
            to_primitive: iadj(&itranspose(&z)),
            z_det,
            to_niggli,
            group,
            lattice_order,
        })
    }

    /// The class of a conventional Miller index: the largest index of its
    /// orbit, in the Niggli basis.
    pub fn class(&self, h: [i32; 3]) -> [i32; 3] {
        let p = ivec(&self.to_primitive, h);
        if p.iter().any(|v| v % self.z_det != 0) {
            // Not a reflection of the centred lattice: its own class.
            return h;
        }
        let n = ivec(&self.to_niggli, p.map(|v| v / self.z_det));
        self.group
            .iter()
            .map(|g| ivec(g, n))
            .max()
            .expect("the group has the identity")
    }
}

/// splitmix64's finaliser.
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// The flag of a class: uniform in `0 ..= flag_max`, fixed by the class and
/// the seed.
pub fn flag(class: [i32; 3], seed: u64, flag_max: i64) -> i32 {
    let mut x = mix(seed ^ 0x5246_5245_4546_4c47); // "RFREEFLG"
    for v in class {
        x = mix(x ^ u64::from(v as u32));
    }
    (((x as u128) * (flag_max as u128 + 1)) >> 64) as i32
}

/// The flags of `hkl` (conventional ASU indices of `cell` and `group`), and
/// the largest flag value, for a set of `n_set` reflections.
pub fn flags(
    hkl: &[[i32; 3]],
    n_set: usize,
    cell: &Cell,
    group: &SpaceGroup,
    settings: &Settings,
) -> Result<(Vec<i32>, i64, Classes), String> {
    let (flag_max, _) = flag_max(n_set, settings.fraction, settings.max_free)?;
    let classes = Classes::new(
        cell,
        group,
        settings.use_lattice_symmetry,
        settings.lattice_symmetry_max_delta,
    )?;
    let flags = hkl
        .iter()
        .map(|&h| flag(classes.class(h), settings.seed, flag_max))
        .collect();
    Ok((flags, flag_max, classes))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn classes(params: [f64; 6], sg: &str, lattice: bool) -> Classes {
        let cell = Cell::new(params).unwrap();
        let group = SpaceGroup::from_name(sg).unwrap();
        Classes::new(&cell, &group, lattice, 5.0).unwrap()
    }

    #[test]
    fn table_rotations_are_the_two_folds() {
        for (u, h, r) in TWO_FOLDS {
            let n: i32 = (0..3).map(|i| u[i] * h[i]).sum();
            assert!(n == 1 || n.abs() == 2);
            for i in 0..3 {
                for j in 0..3 {
                    assert_eq!(2 * u[i] * h[j], n * (r[3 * i + j] + i32::from(i == j)));
                }
            }
        }
    }

    #[test]
    fn lattice_orders() {
        // Holohedries: rotation subgroups of m-3m, 6/mmm, 4/mmm, mmm, 2/m, -1.
        let order = |params, sg| classes(params, sg, true).lattice_order;
        assert_eq!(order([50.0, 50.0, 50.0, 90.0, 90.0, 90.0], "P 2 3"), 24);
        assert_eq!(order([50.0, 50.0, 80.0, 90.0, 90.0, 120.0], "P 31"), 12);
        assert_eq!(order([50.0, 50.0, 80.0, 90.0, 90.0, 90.0], "P 41"), 8);
        assert_eq!(
            order([51.5, 76.8, 107.6, 90.0, 90.0, 90.0], "P 21 21 21"),
            4
        );
        // Orders from cctbx's lattice_symmetry_group on the Niggli cell.
        assert_eq!(order([40.0, 60.0, 90.0, 90.0, 125.0, 90.0], "P 1 2 1"), 2);
        assert_eq!(order([37.0, 53.0, 71.0, 90.0, 112.0, 90.0], "P 1 2 1"), 2);
        // Within 5° of orthorhombic: C 2 2 2 in another basis.
        assert_eq!(order([51.5, 76.8, 107.6, 90.0, 101.0, 90.0], "P 1 2 1"), 4);
        assert_eq!(order([43.0, 61.0, 77.0, 90.0, 95.0, 90.0], "P 1 2 1"), 4);
        assert_eq!(order([51.5, 76.8, 107.6, 81.0, 101.0, 97.0], "P 1"), 1);
        // A monoclinic C cell that is metrically orthorhombic F: the lattice
        // knows, the space group does not.
        assert_eq!(
            order(
                [60.0, 60.0 * 3f64.sqrt(), 40.0, 90.0, 90.0, 90.0],
                "C 1 2 1"
            ),
            12
        );
        // Within 5° of tetragonal.
        assert_eq!(order([50.0, 50.5, 80.0, 90.0, 90.0, 90.0], "P 21 21 21"), 8);
        assert_eq!(
            classes([50.0, 50.0, 80.0, 90.0, 90.0, 120.0], "P 31", false).lattice_order,
            1
        );
    }

    #[test]
    fn classes_join_lattice_and_friedel_mates() {
        // P 3₁ in a hexagonal lattice: (h, k, l), (k, h, −l) and Friedel mates.
        let c = classes([50.0, 50.0, 80.0, 90.0, 90.0, 120.0], "P 31", true);
        assert_eq!(c.class([1, 2, 3]), c.class([2, 1, -3]));
        assert_eq!(c.class([1, 2, 3]), c.class([-1, -2, -3]));
        assert_ne!(c.class([1, 2, 3]), c.class([1, 2, 4]));
        let p = classes([50.0, 50.0, 80.0, 90.0, 90.0, 120.0], "P 31", false);
        assert_ne!(p.class([1, 2, 3]), p.class([2, 1, -3]));
        assert_eq!(p.class([1, 2, 3]), p.class([-1, -2, -3]));
        // C centring: (h, k, l) with h + k odd is not a reflection.
        let m = classes([51.5, 76.8, 107.6, 90.0, 101.0, 90.0], "C 1 2 1", true);
        assert_eq!(m.class([1, 1, 2]), m.class([-1, -1, -2]));
        assert_eq!(m.class([1, 0, 2]), [1, 0, 2]);
    }

    #[test]
    fn flag_values() {
        assert_eq!(flag_max(30321, 0.05, Some(2000)).unwrap().0, 19);
        // 143,552 reflections: 2000 / 143552 → 1 / 71.8 → 0 ..= 71.
        assert_eq!(flag_max(143_552, 0.05, Some(2000)).unwrap().0, 71);
        assert_eq!(flag_max(100, 0.1, None).unwrap().0, 9);
        assert!(flag_max(100, 0.5, None).is_err());
        assert!(flag_max(0, 0.05, None).is_err());
        let mut counts = [0usize; 20];
        for h in 0..50 {
            for k in 0..50 {
                for l in 0..20 {
                    counts[flag([h, k, l], 7, 19) as usize] += 1;
                }
            }
        }
        // 50,000 draws: 2,500 ± 49 per value.
        assert!(counts.iter().all(|&n| n.abs_diff(2500) < 250), "{counts:?}");
        assert_ne!(flag([1, 2, 3], 0, 1000), flag([1, 2, 3], 1, 1000));
    }
}
