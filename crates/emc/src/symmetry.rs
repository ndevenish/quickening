//! The crystal's Cartesian frame and its Laue group as rotations.
//!
//! The model's frame is the crystal's reciprocal Cartesian frame of dxtbx: `q = B·h`
//! with `B` the transpose of cctbx's fractionalisation matrix (real-space `a` along x,
//! `b` in the xy plane, `c*` along z), so that a DIALS crystal with `A = U·B` has the
//! orientation `R = Uᵀ` (lab → crystal). The Laue group's rotations, as Cartesian
//! rotations of reciprocal space, are what the model is symmetrised under, and
//! orientations `R` and `g·R` (g in the group) are equivalent.

use quicken_index::symmetry::SpaceGroup;

use crate::quaternion::{M3, Quat, canonical, from_matrix, inverse, mat_mul, transpose};

/// dxtbx's `B` for a cell `a, b, c` (Å), `α, β, γ` (degrees): columns `a*, b*, c*`.
pub fn b_matrix(cell: [f64; 6]) -> Result<M3, String> {
    let [a, b, c, al, be, ga] = cell;
    let (ca, cb, cg) = (
        al.to_radians().cos(),
        be.to_radians().cos(),
        ga.to_radians().cos(),
    );
    let sg = ga.to_radians().sin();
    let v2 = 1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg;
    if v2.is_nan() || v2 <= 0.0 || [a, b, c].iter().any(|&x| x.is_nan() || x <= 0.0) {
        return Err(format!("invalid unit cell {cell:?}"));
    }
    let volume = a * b * c * v2.sqrt();
    // cctbx's orthogonalisation matrix (columns a, b, c in Cartesian).
    let o = [
        [a, b * cg, c * cb],
        [0.0, b * sg, c * (ca - cb * cg) / sg],
        [0.0, 0.0, volume / (a * b * sg)],
    ];
    let f = inverse(&o).ok_or("singular cell")?;
    Ok(transpose(&f))
}

/// The proper rotations of the space group's Laue group, as Cartesian rotations
/// `B·Rᵀ·B⁻¹` of reciprocal space (improper operations negated), deduplicated, as
/// canonical quaternions with the identity first.
pub fn laue_rotations(group: &SpaceGroup, b: &M3) -> Result<Vec<Quat>, String> {
    let b_inv = inverse(b).ok_or("singular B")?;
    let mut out: Vec<Quat> = vec![crate::quaternion::IDENTITY];
    for op in &group.ops {
        let mut r = op.r.map(|row| row.map(f64::from));
        let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
            - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
            + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
        if det < 0.0 {
            r = r.map(|row| row.map(|v| -v));
        }
        let m = mat_mul(&mat_mul(b, &transpose(&r)), &b_inv);
        // The cell must fit the group (metric symmetry): M must be orthogonal.
        let mmt = mat_mul(&m, &transpose(&m));
        let err = (0..3)
            .flat_map(|i| (0..3).map(move |j| (i, j)))
            .map(|(i, j)| (mmt[i][j] - f64::from(u8::from(i == j))).abs())
            .fold(0.0, f64::max);
        if err > 1e-6 {
            return Err(format!(
                "the cell does not have the symmetry of {} (operation off by {err:.1e})",
                group.xhm
            ));
        }
        let q = canonical(from_matrix(&m));
        if !out.iter().any(|p| crate::quaternion::angle(*p, q) < 1e-9) {
            out.push(q);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn laue_group_orders() {
        for (sg, cell, order) in [
            ("P1", [10.0, 11.0, 12.0, 80.0, 85.0, 95.0], 1),
            ("C2", [20.0, 10.0, 12.0, 90.0, 110.0, 90.0], 2),
            ("P212121", [20.0, 30.0, 40.0, 90.0, 90.0, 90.0], 4),
            ("P43212", [79.1, 79.1, 37.9, 90.0, 90.0, 90.0], 8),
            ("P3", [50.0, 50.0, 60.0, 90.0, 90.0, 120.0], 3),
            ("P6122", [50.0, 50.0, 60.0, 90.0, 90.0, 120.0], 12),
            ("R3:H", [50.0, 50.0, 60.0, 90.0, 90.0, 120.0], 3),
            ("I23", [51.07, 51.07, 51.07, 90.0, 90.0, 90.0], 12),
            ("P4mm", [40.0, 40.0, 50.0, 90.0, 90.0, 90.0], 8),
            ("F432", [100.0, 100.0, 100.0, 90.0, 90.0, 90.0], 24),
        ] {
            let g = SpaceGroup::from_name(sg).unwrap();
            let b = b_matrix(cell).unwrap();
            let rots = laue_rotations(&g, &b).unwrap();
            assert_eq!(rots.len(), order, "{sg}");
        }
        let g = SpaceGroup::from_name("P43212").unwrap();
        let b = b_matrix([79.1, 70.0, 37.9, 90.0, 90.0, 90.0]).unwrap();
        assert!(laue_rotations(&g, &b).is_err());
    }
}
