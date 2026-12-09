//! Indexing with a known unit cell and space group (DIALS `known_symmetry`,
//! `SymmetryHandler`, `filter_known_symmetry`; docs/dials-indexing.md §3.4, §4.2).
//!
//! DIALS works through cctbx: the Le Page lattice symmetry of each candidate's reduced
//! cell, its subgroups of the target Bravais type, their reference and best cells, and
//! change-of-basis operators back to the user's setting. quicken matches the target
//! directly instead (docs/indexing.md §4.2): it looks for a basis of the candidate
//! lattice, made of short lattice vectors, that has the user's cell (within the length
//! and angle tolerances) and the user's centring, and whose Le Page δ — the largest
//! angle between a two-fold axis of the target's lattice symmetry (holohedry) and the
//! normal of its reciprocal-lattice plane — is at most `max_delta`. That basis is the
//! crystal in the user's setting; symmetrising its metric gives the constrained model.

use crate::crystal::Crystal;
use crate::linalg::{M3, V3, angle, inverse, mat_mul, mat_vec, norm, sym_pow, transpose};
use crate::symmetry::SpaceGroup;

/// An integer 3 × 3 matrix.
pub type IM3 = [[i32; 3]; 3];

const I_IDENTITY: IM3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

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

pub fn imat_vec(m: &IM3, v: [i32; 3]) -> [i32; 3] {
    [0, 1, 2].map(|i| (0..3).map(|k| m[i][k] * v[k]).sum())
}

fn to_f64(m: &IM3) -> M3 {
    m.map(|r| r.map(f64::from))
}

fn gcd(a: i32, b: i32) -> i32 {
    if b == 0 { a.abs() } else { gcd(b, a % b) }
}

/// cctbx's change of coordinates from a centred (conventional) setting to its primitive
/// setting, `x_p = Z · x_z` (`lattice_tr::conventional_z2p_matrices`).
pub fn z2p(centring: char) -> Option<IM3> {
    Some(match centring {
        'P' => I_IDENTITY,
        'A' => [[-1, 0, 0], [0, -1, 1], [0, 1, 1]],
        'B' => [[-1, 0, 1], [0, -1, 0], [1, 0, 1]],
        'C' => [[1, 1, 0], [1, -1, 0], [0, 0, -1]],
        'I' => [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
        'R' => [[1, 0, 1], [-1, 1, 1], [0, -1, 1]],
        'F' => [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
        _ => return None,
    })
}

/// The metric `G` (`xᵀ·G·x` = length² of fractional `x`) of a cell.
fn metric(cell: &[f64; 6]) -> M3 {
    let [a, b, c, al, be, ga] = *cell;
    let (ca, cb, cg) = (
        al.to_radians().cos(),
        be.to_radians().cos(),
        ga.to_radians().cos(),
    );
    [
        [a * a, a * b * cg, a * c * cb],
        [a * b * cg, b * b, b * c * ca],
        [a * c * cb, b * c * ca, c * c],
    ]
}

/// `Rᵀ · G · R`.
fn congruence(r: &IM3, g: &M3) -> M3 {
    let rf = to_f64(r);
    mat_mul(&transpose(&rf), &mat_mul(g, &rf))
}

/// The average of `Rᵀ·G·R` over `ops`: the nearest metric they leave invariant.
fn average_metric(ops: &[IM3], g: &M3) -> M3 {
    let mut out = [[0.0; 3]; 3];
    for r in ops {
        let t = congruence(r, g);
        for i in 0..3 {
            for j in 0..3 {
                out[i][j] += t[i][j] / ops.len() as f64;
            }
        }
    }
    out
}

/// A basis of the candidate lattice in the target setting: rows `V` of the conventional
/// basis in terms of the candidate's basis vectors (`D = V·N`, Miller indices
/// `h_D = V·h_N`), and its Le Page δ (degrees).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Match {
    pub v: IM3,
    pub delta: f64,
}

/// The target symmetry (`indexing.known_symmetry`).
#[derive(Debug, Clone, PartialEq)]
pub struct KnownSymmetry {
    pub space_group: SpaceGroup,
    /// The target cell, in the space group's setting; without one, candidates need
    /// only the target's lattice symmetry (Bravais type).
    pub unit_cell: Option<[f64; 6]>,
    pub relative_length_tolerance: f64,
    pub absolute_angle_tolerance: f64,
    pub max_delta: f64,
    z2p: IM3,
    n_centring: i32,
    /// The distinct rotation parts of the space group.
    point_ops: Vec<IM3>,
    /// The proper rotations of its Laue group.
    laue_rotations: Vec<IM3>,
    /// Two-fold axes of the target's holohedry: direct `u` and reciprocal `h`
    /// (conventional coordinates).
    twofolds: Vec<([i32; 3], [i32; 3])>,
    /// Whether each conventional axis lies along one of those two-folds.
    axis_on_twofold: [bool; 3],
    /// An orthonormal basis of the reciprocal metrics `G*` the point group allows.
    metric_basis: Vec<M3>,
}

impl KnownSymmetry {
    /// DIALS' default tolerances: 10% in lengths, 5° in angles, Le Page δ ≤ 5°.
    pub fn new(
        unit_cell: Option<[f64; 6]>,
        space_group: SpaceGroup,
    ) -> Result<KnownSymmetry, String> {
        let centring = space_group
            .hall
            .trim()
            .trim_start_matches('-')
            .chars()
            .next()
            .map(|c| c.to_ascii_uppercase())
            .ok_or("empty Hall symbol")?;
        let z2p = z2p(centring)
            .ok_or_else(|| format!("unsupported lattice centring {centring} in known symmetry"))?;
        let n_centring = idet(&z2p);
        let mut point_ops: Vec<IM3> = space_group.ops.iter().map(|o| o.r).collect();
        point_ops.sort();
        point_ops.dedup();
        let mut laue_rotations: Vec<IM3> = point_ops
            .iter()
            .map(|r| {
                if idet(r) > 0 {
                    *r
                } else {
                    r.map(|row| row.map(|v| -v))
                }
            })
            .collect();
        laue_rotations.sort();
        laue_rotations.dedup();

        if let Some(cell) = &unit_cell {
            let g = metric(cell);
            let sym = average_metric(&point_ops, &g);
            let tol = 1e-3 * (0..3).map(|i| sym[i][i]).fold(0.0, f64::max);
            for i in 0..3 {
                for j in 0..3 {
                    if (sym[i][j] - g[i][j]).abs() > tol.max(1e-2 * g[i][i].max(g[j][j])) {
                        return Err(format!(
                            "unit cell {cell:?} is not compatible with space group {}",
                            space_group.xhm
                        ));
                    }
                }
            }
        }

        // The holohedry's two-folds: those that keep a generic metric of the point
        // group and the centred lattice.
        let generic = average_metric(
            &point_ops,
            &[[1.3, 0.21, 0.13], [0.21, 1.7, 0.17], [0.13, 0.17, 2.1]],
        );
        let adj_z = iadj(&z2p);
        let mut twofolds = Vec::new();
        for code in 0..3i32.pow(9) {
            let mut r = [[0; 3]; 3];
            let mut c = code;
            for row in &mut r {
                for v in row.iter_mut() {
                    *v = c % 3 - 1;
                    c /= 3;
                }
            }
            if r[0][0] + r[1][1] + r[2][2] != -1 || idet(&r) != 1 || imul(&r, &r) != I_IDENTITY {
                continue;
            }
            let t = congruence(&r, &generic);
            if (0..3).any(|i| (0..3).any(|j| (t[i][j] - generic[i][j]).abs() > 1e-9)) {
                continue;
            }
            let in_p = imul(&imul(&z2p, &r), &adj_z);
            if in_p.iter().flatten().any(|v| v % n_centring != 0) {
                continue;
            }
            let axis = |m: IM3| -> [i32; 3] {
                let p = [0, 1, 2].map(|j| [0, 1, 2].map(|i| m[i][j] + i32::from(i == j)));
                let v = p.into_iter().find(|v| *v != [0; 3]).unwrap_or([0; 3]);
                let g = gcd(gcd(v[0], v[1]), v[2]).max(1);
                v.map(|x| x / g)
            };
            twofolds.push((axis(r), axis(itranspose(&r))));
        }

        let axis_on_twofold = [0, 1, 2].map(|i| {
            twofolds
                .iter()
                .any(|(u, _)| (0..3).all(|j| (j == i) == (u[j] != 0)))
        });

        // Allowed reciprocal metrics: invariant under h → Rᵀ h, i.e. R·G*·Rᵀ = G*.
        let mut metric_basis: Vec<M3> = Vec::new();
        for (i, j) in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)] {
            let mut e = [[0.0; 3]; 3];
            e[i][j] = 1.0;
            e[j][i] = 1.0;
            let ops_t: Vec<IM3> = point_ops.iter().map(itranspose).collect();
            let mut x = average_metric(&ops_t, &e);
            for b in &metric_basis {
                let d: f64 = (0..3)
                    .flat_map(|i| (0..3).map(move |j| (i, j)))
                    .map(|(i, j)| x[i][j] * b[i][j])
                    .sum();
                for i in 0..3 {
                    for j in 0..3 {
                        x[i][j] -= d * b[i][j];
                    }
                }
            }
            let n = x.iter().flatten().map(|v| v * v).sum::<f64>().sqrt();
            if n > 1e-6 {
                metric_basis.push(x.map(|r| r.map(|v| v / n)));
            }
        }

        Ok(KnownSymmetry {
            space_group,
            unit_cell,
            relative_length_tolerance: 0.1,
            absolute_angle_tolerance: 5.0,
            max_delta: 5.0,
            z2p,
            n_centring,
            point_ops,
            laue_rotations,
            twofolds,
            axis_on_twofold,
            metric_basis,
        })
    }

    /// The cell edge lengths of the primitive setting (cctbx
    /// `change_of_basis_op_to_primitive_setting`), as `real_space_grid_search` uses.
    pub fn primitive_lengths(&self) -> Option<[f64; 3]> {
        // Primitive basis vectors are the columns of Z⁻¹ (conventional coordinates).
        let zi = inverse(&to_f64(&self.z2p)).expect("z2p is invertible");
        let g = metric(self.unit_cell.as_ref()?);
        Some([0, 1, 2].map(|j| {
            let x = [zi[0][j], zi[1][j], zi[2][j]];
            let gx = mat_vec(&g, x);
            (0..3).map(|i| x[i] * gx[i]).sum::<f64>().sqrt()
        }))
    }

    /// `max_cell` with a known cell: 1.3 × the longest primitive edge.
    pub fn max_cell(&self) -> Option<f64> {
        Some(1.3 * self.primitive_lengths()?.into_iter().fold(0.0, f64::max))
    }

    /// Whether `v` (rows of the conventional basis in the candidate's basis) gives the
    /// target's centred lattice: `det V` is the number of lattice points per
    /// conventional cell, and `Z·V⁻ᵀ` is integer.
    fn centring_ok(&self, v: &IM3) -> bool {
        idet(v) == self.n_centring
            && imul(&self.z2p, &itranspose(&iadj(v)))
                .iter()
                .flatten()
                .all(|x| x % self.n_centring == 0)
    }

    /// The orthonormal basis of allowed reciprocal metrics, for refinement.
    pub fn metric_basis(&self) -> &[M3] {
        &self.metric_basis
    }

    /// `space_group_hall_symbol` as cctbx writes it.
    pub fn hall_symbol(&self) -> String {
        let h = self.space_group.hall.trim();
        if h.starts_with('-') {
            h.to_string()
        } else {
            format!(" {h}")
        }
    }

    /// The Le Page δ (degrees) of basis `d` (rows) for the target's two-folds.
    fn delta(&self, d: &M3) -> Option<f64> {
        let dinv = inverse(d)?;
        let mut worst = 0.0f64;
        for (u, h) in &self.twofolds {
            let t = mat_vec(&transpose(d), u.map(f64::from));
            let r = mat_vec(&dinv, h.map(f64::from));
            let a = angle(t, r).to_degrees();
            worst = worst.max(a.min(180.0 - a));
        }
        Some(worst)
    }

    /// The best basis of `crystal`'s lattice in the target setting: the user's
    /// centring, the user's cell (if given) within the tolerances, and the smallest Le
    /// Page δ, if that is within `max_delta`.
    pub fn find(&self, crystal: &Crystal) -> Option<Match> {
        match &self.unit_cell {
            Some(cell) => self.find_cell(crystal, cell),
            None => self.find_lattice(crystal),
        }
    }

    /// Without a cell: the conventional axes that lie along two-folds of the target
    /// are taken from the candidate lattice's own two-folds (Le Page: direct and
    /// reciprocal rows with indices ≤ 2 in the reduced basis, within `max_delta`), the
    /// others from all short lattice vectors. Ties in δ go to the shortest basis.
    fn find_lattice(&self, crystal: &Crystal) -> Option<Match> {
        if self.twofolds.is_empty() && self.n_centring == 1 {
            // Triclinic: the reduced basis.
            return Some(Match {
                v: I_IDENTITY,
                delta: 0.0,
            });
        }
        let n = crystal.a_inv();
        let ninv = inverse(&n)?;
        let nt = transpose(&n);
        let small: Vec<[i32; 3]> = (-2..=2)
            .flat_map(|i| (-2..=2).flat_map(move |j| (-2..=2).map(move |k| [i, j, k])))
            .filter(|v| *v != [0; 3])
            .collect();
        let mut axes: Vec<[i32; 3]> = Vec::new();
        for u in &small {
            if gcd(gcd(u[0], u[1]), u[2]) != 1 || u.iter().find(|x| **x != 0) < Some(&0) {
                continue;
            }
            let t = mat_vec(&nt, u.map(f64::from));
            let is_twofold = small.iter().any(|h| {
                let uh = (0..3).map(|i| u[i] * h[i]).sum::<i32>().abs();
                if uh != 1 && uh != 2 {
                    return false;
                }
                let a = angle(t, mat_vec(&ninv, h.map(f64::from))).to_degrees();
                a.min(180.0 - a) <= self.max_delta
            });
            if is_twofold {
                axes.push(*u);
            }
        }
        if axes.len() < self.twofolds.len() {
            return None;
        }
        let along: Vec<[i32; 3]> = axes
            .iter()
            .flat_map(|u| [1, -1, 2, -2].map(|k| u.map(|x| k * x)))
            .collect();
        let rows: [&[[i32; 3]]; 3] = [0, 1, 2].map(|i| {
            if self.axis_on_twofold[i] {
                &along[..]
            } else {
                &small[..]
            }
        });
        let mut best: Option<(f64, f64, Match)> = None;
        for &v0 in rows[0] {
            for &v1 in rows[1] {
                for &v2 in rows[2] {
                    let v = [v0, v1, v2];
                    if !self.centring_ok(&v) {
                        continue;
                    }
                    let d = v.map(|r| mat_vec(&nt, r.map(f64::from)));
                    let Some(delta) = self.delta(&d) else {
                        continue;
                    };
                    if delta > self.max_delta {
                        continue;
                    }
                    let size: f64 = d.iter().map(|t| norm(*t)).sum();
                    let better = best.as_ref().is_none_or(|b| {
                        delta < b.0 - 1e-6 || (delta < b.0 + 1e-6 && size < b.1 - 1e-6)
                    });
                    if better {
                        best = Some((delta, size, Match { v, delta }));
                    }
                }
            }
        }
        best.map(|b| b.2)
    }

    /// With a cell: bases of short lattice vectors with the target's lengths and
    /// angles, within the tolerances.
    fn find_cell(&self, crystal: &Crystal, target: &[f64; 6]) -> Option<Match> {
        let n = crystal.a_inv();
        let similar =
            |l: f64, t: f64| (l.min(t) / l.max(t) - 1.0).abs() <= self.relative_length_tolerance;
        let mut rows: [Vec<([i32; 3], V3)>; 3] = Default::default();
        for i in -2..=2 {
            for j in -2..=2 {
                for k in -2..=2 {
                    if (i, j, k) == (0, 0, 0) {
                        continue;
                    }
                    let v = [i, j, k];
                    let t = mat_vec(&transpose(&n), v.map(f64::from));
                    let l = norm(t);
                    for (axis, list) in rows.iter_mut().enumerate() {
                        if similar(l, target[axis]) {
                            list.push((v, t));
                        }
                    }
                }
            }
        }
        let mut best: Option<(f64, f64, Match)> = None;
        for &(v0, t0) in &rows[0] {
            for &(v1, t1) in &rows[1] {
                let gamma = angle(t0, t1).to_degrees();
                if (gamma - target[5]).abs() > self.absolute_angle_tolerance {
                    continue;
                }
                for &(v2, t2) in &rows[2] {
                    let v = [v0, v1, v2];
                    if !self.centring_ok(&v) {
                        continue;
                    }
                    let alpha = angle(t1, t2).to_degrees();
                    let beta = angle(t0, t2).to_degrees();
                    if (alpha - target[3]).abs() > self.absolute_angle_tolerance
                        || (beta - target[4]).abs() > self.absolute_angle_tolerance
                    {
                        continue;
                    }
                    let d = [t0, t1, t2];
                    let Some(delta) = self.delta(&d) else {
                        continue;
                    };
                    if delta > self.max_delta {
                        continue;
                    }
                    let misfit = [t0, t1, t2]
                        .iter()
                        .zip(target)
                        .map(|(t, l)| (norm(*t) / l - 1.0).abs())
                        .sum::<f64>()
                        + [alpha, beta, gamma]
                            .iter()
                            .zip(&target[3..])
                            .map(|(a, t)| (a - t).abs().to_radians())
                            .sum::<f64>();
                    if best.as_ref().is_none_or(|b| (delta, misfit) < (b.0, b.1)) {
                        best = Some((delta, misfit, Match { v, delta }));
                    }
                }
            }
        }
        best.map(|b| b.2)
    }

    /// `apply_symmetry`: `crystal` in the target setting with its metric symmetrised,
    /// and `V` (Miller indices `h_target = V·h`).
    pub fn symmetrize(&self, crystal: &Crystal) -> Option<(Crystal, IM3)> {
        let m = self.find(crystal)?;
        let d = mat_mul(&to_f64(&m.v), &crystal.a_inv());
        let g = mat_mul(&d, &transpose(&d));
        let g_sym = average_metric(&self.point_ops, &g);
        let s = mat_mul(&sym_pow(&g_sym, 0.5)?, &sym_pow(&g, -0.5)?);
        let [a, b, c] = mat_mul(&s, &d);
        let mut out = Crystal::new(a, b, c);
        out.mosaicity = crystal.mosaicity;
        out.symmetric = true;
        Some((out, m.v))
    }

    /// The smallest rotation (degrees) between `a` and `b` over the proper rotations
    /// of the Laue group (DIALS `difference_rotation_matrix_axis_angle`, with `b`'s
    /// symmetry).
    pub fn misorientation_deg(&self, a: &Crystal, b: &Crystal) -> f64 {
        let d = b.a_inv();
        self.laue_rotations
            .iter()
            .filter_map(|r| {
                let [x, y, z] = mat_mul(&to_f64(&itranspose(r)), &d);
                let other = Crystal::new(x, y, z);
                (crate::linalg::det(&[x, y, z]) > 0.0).then(|| a.misorientation_deg(&other))
            })
            .fold(f64::INFINITY, f64::min)
    }
}

/// One representative space group for each Bravais lattice, highest symmetry first
/// (by holohedry order, then centring).
pub const BRAVAIS: [(&str, &str); 14] = [
    ("cF", "F 2 3"),
    ("cI", "I 2 3"),
    ("cP", "P 2 3"),
    ("hP", "P 6"),
    ("tI", "I 4"),
    ("tP", "P 4"),
    ("hR", "R 3"),
    ("oF", "F 2 2 2"),
    ("oI", "I 2 2 2"),
    ("oC", "C 2 2 2"),
    ("oP", "P 2 2 2"),
    ("mC", "C 1 2 1"),
    ("mP", "P 1 2 1"),
    ("aP", "P 1"),
];

/// The highest-symmetry Bravais lattice `crystal`'s lattice has within `max_delta`
/// (Le Page), with the crystal in that lattice's conventional setting (symmetrised)
/// and its δ (as DIALS reports a cluster's "highest possible metric symmetry").
pub fn highest_lattice_symmetry(
    crystal: &Crystal,
    max_delta: f64,
) -> Option<(&'static str, Crystal, f64)> {
    for (name, sg) in BRAVAIS {
        let Ok(group) = SpaceGroup::from_name(sg) else {
            continue;
        };
        let Ok(mut ks) = KnownSymmetry::new(None, group) else {
            continue;
        };
        ks.max_delta = max_delta;
        if let Some(m) = ks.find(crystal)
            && let Some((c, _)) = ks.symmetrize(crystal)
        {
            return Some((name, c, m.delta));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::{axis_angle, normalize};

    fn rotated(basis: M3, r: &M3) -> Crystal {
        let [a, b, c] = basis.map(|v| mat_vec(r, v));
        Crystal::new(a, b, c)
    }

    #[test]
    fn body_centred_cubic_from_its_niggli_cell() {
        let ks = KnownSymmetry::new(
            Some([51.0, 51.0, 51.0, 90.0, 90.0, 90.0]),
            SpaceGroup::from_name("I23").unwrap(),
        )
        .unwrap();
        let p = ks.primitive_lengths().unwrap();
        assert!((p[0] - 51.0 * 3f64.sqrt() / 2.0).abs() < 1e-9, "{p:?}");
        // 2-folds of m-3m: 3 along <100>, 6 along <110>.
        assert_eq!(ks.twofolds.len(), 9);
        assert_eq!(ks.metric_basis().len(), 1);
        let r = axis_angle(normalize([1.0, -2.0, 0.5]), 0.8);
        // Slightly distorted, then the primitive Niggli cell.
        let h = 25.5;
        let x = rotated([[h, h, h * 1.01], [-h, h, h], [h, -h, h]], &r);
        let niggli = x.niggli_reduced().unwrap();
        let m = ks.find(&niggli).unwrap();
        assert!(m.delta < 1.0, "{m:?}");
        let (c, v) = ks.symmetrize(&niggli).unwrap();
        let uc = c.unit_cell();
        for k in 0..3 {
            assert!(
                (uc[k] - uc[0]).abs() < 1e-9 && (uc[k + 3] - 90.0).abs() < 1e-9,
                "{uc:?}"
            );
        }
        assert_eq!(idet(&v), 2);
        // Indices transform consistently: h_conv = V h for a lattice point.
        let rlp = mat_vec(&niggli.a_matrix(), [1.0, 2.0, -1.0]);
        let h_conv = imat_vec(&v, [1, 2, -1]);
        let back = mat_vec(&c.a_inv(), rlp);
        for k in 0..3 {
            assert!(
                (back[k] - f64::from(h_conv[k])).abs() < 0.02,
                "{back:?} {h_conv:?}"
            );
        }
        // Body centring: h + k + l even.
        assert_eq!((h_conv[0] + h_conv[1] + h_conv[2]).rem_euclid(2), 0);
        // The same lattice in a basis related by the 3-fold along [111] is 0° away;
        // by a 4-fold (not in m-3) it is not.
        let d = c.a_inv();
        let c3 = Crystal::new(d[1], d[2], d[0]);
        assert!(ks.misorientation_deg(&c, &c3) < 1e-6);
        assert!(c.misorientation_deg(&c3) > 100.0);
        let c4 = Crystal::new(d[1], crate::linalg::scale(d[0], -1.0), d[2]);
        assert!(ks.misorientation_deg(&c, &c4) > 80.0);
    }

    #[test]
    fn rejects_the_wrong_cell() {
        let ks = KnownSymmetry::new(
            Some([51.7, 76.6, 107.4, 90.0, 90.0, 90.0]),
            SpaceGroup::from_name("P212121").unwrap(),
        )
        .unwrap();
        assert_eq!(ks.twofolds.len(), 3);
        assert_eq!(ks.metric_basis().len(), 3);
        let r = axis_angle(normalize([0.3, 1.0, -0.2]), 1.1);
        let good = rotated([[76.0, 0.0, 0.0], [0.0, 52.0, 0.0], [0.0, 0.0, 108.0]], &r);
        let m = ks.find(&good.niggli_reduced().unwrap()).unwrap();
        assert!(m.delta < 1e-6);
        // Monoclinic-looking (β = 98°): δ = 8° > 5°.
        let b = 98f64.to_radians();
        let mono = rotated(
            [
                [51.7, 0.0, 0.0],
                [0.0, 76.6, 0.0],
                [107.4 * b.cos(), 0.0, 107.4 * b.sin()],
            ],
            &r,
        );
        assert!(ks.find(&mono).is_none());
        let wrong = rotated([[40.0, 0.0, 0.0], [0.0, 76.6, 0.0], [0.0, 0.0, 107.4]], &r);
        assert!(ks.find(&wrong).is_none());
        assert!(
            KnownSymmetry::new(
                Some([50.0, 60.0, 70.0, 90.0, 100.0, 90.0]),
                SpaceGroup::from_name("P212121").unwrap()
            )
            .is_err()
        );
    }

    #[test]
    fn lattice_symmetry_without_a_cell() {
        let r = axis_angle(normalize([1.0, -2.0, 0.5]), 0.8);
        let h = 25.5;
        let bcc = rotated([[h, h, h * 1.01], [-h, h, h], [h, -h, h]], &r)
            .niggli_reduced()
            .unwrap();
        let sg = |s: &str| SpaceGroup::from_name(s).unwrap();
        // Body-centred cubic: matches I23, its subgroups' lattices, not P or F cubic.
        let i23 = KnownSymmetry::new(None, sg("I23")).unwrap();
        let (c, _) = i23.symmetrize(&bcc).unwrap();
        let uc = c.unit_cell();
        assert!(
            (uc[0] - 51.17).abs() < 0.2 && (uc[3] - 90.0).abs() < 1e-9,
            "{uc:?}"
        );
        assert!(
            KnownSymmetry::new(None, sg("P23"))
                .unwrap()
                .find(&bcc)
                .is_none()
        );
        assert!(
            KnownSymmetry::new(None, sg("F23"))
                .unwrap()
                .find(&bcc)
                .is_none()
        );
        for sub in ["I4", "I222", "R3", "C2", "P1"] {
            let ks = KnownSymmetry::new(None, sg(sub)).unwrap();
            assert!(ks.find(&bcc).is_some(), "{sub}");
        }
        // A monoclinic C lattice from its reduced cell.
        let b = 104f64.to_radians();
        let mono = [
            [60.0, 0.0, 0.0],
            [0.0, 40.0, 0.0],
            [70.0 * b.cos(), 0.0, 70.0 * b.sin()],
        ];
        let prim = rotated(
            [
                crate::linalg::scale(crate::linalg::add(mono[0], mono[1]), 0.5),
                crate::linalg::scale(crate::linalg::sub(mono[0], mono[1]), 0.5),
                mono[2],
            ],
            &r,
        )
        .niggli_reduced()
        .unwrap();
        let c2 = KnownSymmetry::new(None, sg("C2")).unwrap();
        let m = c2.find(&prim).unwrap();
        assert!(m.delta < 1e-6, "{m:?}");
        let d = mat_mul(&to_f64(&m.v), &prim.a_inv());
        assert!((norm(d[1]) - 40.0).abs() < 1e-6, "b along the two-fold");
        assert!(
            KnownSymmetry::new(None, sg("P222"))
                .unwrap()
                .find(&prim)
                .is_none()
        );
    }

    #[test]
    fn suggests_the_lattice() {
        let r = axis_angle(normalize([0.2, 1.0, -0.7]), 0.4);
        let h = 25.5;
        let bcc = rotated([[h, h, h * 1.004], [-h, h, h], [h, -h, h]], &r)
            .niggli_reduced()
            .unwrap();
        let (name, c, delta) = highest_lattice_symmetry(&bcc, 3.0).unwrap();
        assert_eq!(name, "cI");
        assert!(delta < 1.0);
        assert!(
            (c.unit_cell()[0] - 51.07).abs() < 0.2,
            "{:?}",
            c.unit_cell()
        );
        let tri = rotated([[40.0, 0.0, 0.0], [7.0, 50.0, 0.0], [5.0, 9.0, 60.0]], &r)
            .niggli_reduced()
            .unwrap();
        assert_eq!(highest_lattice_symmetry(&tri, 3.0).unwrap().0, "aP");
        let ortho = rotated([[40.0, 0.0, 0.0], [0.0, 50.0, 0.0], [0.0, 0.0, 60.0]], &r);
        assert_eq!(highest_lattice_symmetry(&ortho, 3.0).unwrap().0, "oP");
    }
}
