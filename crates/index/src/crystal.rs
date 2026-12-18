//! A P1 crystal model (dxtbx `Crystal`): real-space basis vectors in the lab frame,
//! Niggli reduction, and dxtbx JSON.

use crate::linalg::{
    M3, V3, add, angle, cross, dot, from_cols, inverse, mat_mul, norm, scale, sub, transpose,
};

/// A crystal: real-space vectors `a, b, c` (Å, lab frame). `A = UB` has columns
/// `a*, b*, c*`, so `A⁻¹` has rows `a, b, c` and `h = A⁻¹ · rlp`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Crystal {
    pub a: V3,
    pub b: V3,
    pub c: V3,
    /// `MosaicCrystalSauter2014` parameters, once known.
    pub mosaicity: Option<Mosaicity>,
    /// In the known symmetry's setting, with its metric constrained
    /// ([`crate::known`]); otherwise P1.
    pub symmetric: bool,
}

/// `ML_half_mosaicity_deg`, `ML_domain_size_ang`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mosaicity {
    pub half_mosaicity_deg: f64,
    pub domain_size_ang: f64,
}

impl Crystal {
    pub fn new(a: V3, b: V3, c: V3) -> Crystal {
        Crystal {
            a,
            b,
            c,
            mosaicity: None,
            symmetric: false,
        }
    }

    /// `A⁻¹` (rows `a, b, c`).
    pub fn a_inv(&self) -> M3 {
        [self.a, self.b, self.c]
    }

    /// `A = UB` (columns `a*, b*, c*`).
    pub fn a_matrix(&self) -> M3 {
        inverse(&self.a_inv()).expect("crystal basis is singular")
    }

    /// The crystal with `A = m`.
    pub fn from_a_matrix(m: &M3) -> Option<Crystal> {
        let [a, b, c] = inverse(m)?;
        Some(Crystal::new(a, b, c))
    }

    pub fn volume(&self) -> f64 {
        dot(self.a, cross(self.b, self.c)).abs()
    }

    /// `a, b, c` (Å), `α, β, γ` (degrees).
    pub fn unit_cell(&self) -> [f64; 6] {
        [
            norm(self.a),
            norm(self.b),
            norm(self.c),
            angle(self.b, self.c).to_degrees(),
            angle(self.a, self.c).to_degrees(),
            angle(self.a, self.b).to_degrees(),
        ]
    }

    /// dxtbx's `U`: `A = U·B` with `B` the transpose of cctbx's fractionalisation
    /// matrix for this cell.
    pub fn u_matrix(&self) -> M3 {
        let [a, b, c, al, be, ga] = self.unit_cell();
        let (ca, cb, cg) = (
            al.to_radians().cos(),
            be.to_radians().cos(),
            ga.to_radians().cos(),
        );
        let sg = ga.to_radians().sin();
        let v = self.volume();
        let o = [
            [a, b * cg, c * cb],
            [0.0, b * sg, c * (ca - cb * cg) / sg],
            [0.0, 0.0, v / (a * b * sg)],
        ];
        let f = inverse(&o).expect("cell orthogonalisation matrix");
        mat_mul(&from_cols(self.a, self.b, self.c), &f)
    }

    /// The rotation (degrees) between this crystal's `U` and `other`'s, as DIALS
    /// `difference_rotation_matrix_axis_angle` in P1.
    pub fn misorientation_deg(&self, other: &Crystal) -> f64 {
        let r = mat_mul(&other.u_matrix(), &transpose(&self.u_matrix()));
        let tr = r[0][0] + r[1][1] + r[2][2];
        ((tr - 1.0) / 2.0).clamp(-1.0, 1.0).acos().to_degrees()
    }

    /// The Niggli-reduced cell of the same lattice (Křivý & Gruber 1976, cctbx's
    /// relative ε = 1e-5), or `None` if it does not converge.
    pub fn niggli_reduced(&self) -> Option<Crystal> {
        let (mut a, mut b, mut c) = (self.a, self.b, self.c);
        let eps = 1e-5 * self.volume().powf(2.0 / 3.0);
        let neg = |v: V3| scale(v, -1.0);
        for _ in 0..1000 {
            let (ga, gb, gc) = (dot(a, a), dot(b, b), dot(c, c));
            let (xi, eta, zeta) = (2.0 * dot(b, c), 2.0 * dot(a, c), 2.0 * dot(a, b));
            // A1
            if ga > gb + eps || ((ga - gb).abs() < eps && xi.abs() > eta.abs() + eps) {
                (a, b, c) = (b, a, neg(c));
                continue;
            }
            // A2
            if gb > gc + eps || ((gb - gc).abs() < eps && eta.abs() > zeta.abs() + eps) {
                (a, b, c) = (neg(a), c, b);
                continue;
            }
            // A3 / A4: all of ξ, η, ζ positive, or all ≤ 0.
            let pos = |v: f64| v > eps;
            let negv = |v: f64| v < -eps;
            let n_neg = [xi, eta, zeta].iter().filter(|v| negv(**v)).count();
            let n_pos = [xi, eta, zeta].iter().filter(|v| pos(**v)).count();
            if n_pos + n_neg == 3 && n_neg % 2 == 0 && n_neg > 0 {
                // ξηζ > 0 with two negatives: make all positive.
                let s = |v: f64| if negv(v) { -1.0 } else { 1.0 };
                (a, b, c) = (scale(a, s(xi)), scale(b, s(eta)), scale(c, s(zeta)));
            } else if !(n_pos + n_neg == 3 && n_neg % 2 == 0) {
                // ξηζ ≤ 0: make all ≤ 0, keeping det = +1.
                let mut f = [1.0f64; 3];
                let mut free = None;
                for (k, v) in [xi, eta, zeta].into_iter().enumerate() {
                    if pos(v) {
                        f[k] = -1.0;
                    } else if !negv(v) {
                        free = Some(k);
                    }
                }
                if f[0] * f[1] * f[2] < 0.0
                    && let Some(k) = free
                {
                    f[k] = -1.0;
                }
                (a, b, c) = (scale(a, f[0]), scale(b, f[1]), scale(c, f[2]));
            }
            let (xi, eta, zeta) = (2.0 * dot(b, c), 2.0 * dot(a, c), 2.0 * dot(a, b));
            let sign = |v: f64| if v > 0.0 { 1.0 } else { -1.0 };
            // A5
            if xi.abs() > gb + eps
                || ((xi - gb).abs() < eps && 2.0 * eta < zeta - eps)
                || ((xi + gb).abs() < eps && zeta < -eps)
            {
                c = sub(c, scale(b, sign(xi)));
                continue;
            }
            // A6
            if eta.abs() > ga + eps
                || ((eta - ga).abs() < eps && 2.0 * xi < zeta - eps)
                || ((eta + ga).abs() < eps && zeta < -eps)
            {
                c = sub(c, scale(a, sign(eta)));
                continue;
            }
            // A7
            if zeta.abs() > ga + eps
                || ((zeta - ga).abs() < eps && 2.0 * xi < eta - eps)
                || ((zeta + ga).abs() < eps && eta < -eps)
            {
                b = sub(b, scale(a, sign(zeta)));
                continue;
            }
            // A8
            let s = xi + eta + zeta + ga + gb;
            if s < -eps || (s.abs() < eps && 2.0 * (ga + eta) + zeta > eps) {
                c = add(c, add(a, b));
                continue;
            }
            return Some(Crystal {
                a,
                b,
                c,
                mosaicity: self.mosaicity,
                symmetric: false,
            });
        }
        None
    }

    /// dxtbx's crystal JSON (P1). Without mosaicity it is a plain `Crystal`.
    pub fn to_json(&self) -> serde_json::Value {
        self.to_json_with_hall(" P 1")
    }

    /// dxtbx's crystal JSON with space group `hall` (as cctbx writes it, e.g.
    /// `" P 2ac 2ab"`).
    pub fn to_json_with_hall(&self, hall: &str) -> serde_json::Value {
        let mut m = serde_json::Map::new();
        m.insert("__id__".into(), "crystal".into());
        m.insert("real_space_a".into(), self.a.to_vec().into());
        m.insert("real_space_b".into(), self.b.to_vec().into());
        m.insert("real_space_c".into(), self.c.to_vec().into());
        m.insert("space_group_hall_symbol".into(), hall.into());
        if let Some(mos) = self.mosaicity {
            m.insert(
                "ML_half_mosaicity_deg".into(),
                mos.half_mosaicity_deg.into(),
            );
            m.insert("ML_domain_size_ang".into(), mos.domain_size_ang.into());
        }
        serde_json::Value::Object(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn niggli_of_a_skewed_basis() {
        // A 40 × 50 × 60 Å orthorhombic lattice in a skewed basis.
        let (a, b, c) = ([40.0, 0.0, 0.0], [0.0, 50.0, 0.0], [0.0, 0.0, 60.0]);
        let x = Crystal::new(
            add(b, scale(a, 2.0)),
            add(a, b),
            add(c, add(a, scale(b, -3.0))),
        );
        let n = x.niggli_reduced().unwrap();
        let p = n.unit_cell();
        for (got, want) in p.iter().zip([40.0, 50.0, 60.0, 90.0, 90.0, 90.0]) {
            assert!((got - want).abs() < 1e-6, "{p:?}");
        }
        assert!((n.volume() - x.volume()).abs() < 1e-6);
        // Right-handed basis kept.
        assert!(dot(n.a, cross(n.b, n.c)) > 0.0);
    }

    #[test]
    fn u_is_a_rotation() {
        let r = crate::linalg::axis_angle(crate::linalg::normalize([1.0, 2.0, -1.0]), 0.4);
        let m = |v| crate::linalg::mat_vec(&r, v);
        let x = Crystal::new(
            m([40.0, 0.0, 0.0]),
            m([10.0, 50.0, 0.0]),
            m([5.0, -3.0, 60.0]),
        );
        let u = x.u_matrix();
        let utu = mat_mul(&transpose(&u), &u);
        for (i, row) in utu.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                assert!((v - f64::from(u8::from(i == j))).abs() < 1e-12);
            }
        }
        let r2 = crate::linalg::axis_angle([0.0, 0.0, 1.0], 3f64.to_radians());
        let m2 = |v| crate::linalg::mat_vec(&r2, v);
        let y = Crystal::new(m2(x.a), m2(x.b), m2(x.c));
        assert!((x.misorientation_deg(&y) - 3.0).abs() < 1e-9);
    }

    #[test]
    fn niggli_of_body_centred_cubic() {
        // I-centred cubic, a = 51: the primitive Niggli cell is rhombohedral,
        // 44.17 Å, 109.47°.
        let h = 25.5;
        let x = Crystal::new([h, h, h], [-h, h, h], [h, -h, h]);
        let p = x.niggli_reduced().unwrap().unit_cell();
        assert!(
            (p[0] - 44.167).abs() < 1e-2 && (p[1] - p[0]).abs() < 1e-6,
            "{p:?}"
        );
        assert!((p[3] - 109.47).abs() < 1e-2, "{p:?}");
    }
}

/// A refined sweep owns its scan points separately so indexing can continue
/// copying the small static basis during lattice searches.
#[derive(Debug, Clone, PartialEq)]
pub struct RefinedCrystal {
    pub basis: Crystal,
    pub a_at_scan_points: Vec<M3>,
    pub b_covariance: Option<Box<[f64; 81]>>,
}

impl RefinedCrystal {
    pub fn from_json(value: &serde_json::Value) -> Result<Self, String> {
        let vector = |key: &str| {
            serde_json::from_value::<V3>(value[key].clone())
                .map_err(|e| format!("crystal {key}: {e}"))
        };
        let basis = Crystal::new(
            vector("real_space_a")?,
            vector("real_space_b")?,
            vector("real_space_c")?,
        );
        if inverse(&basis.a_inv()).is_none() {
            return Err("singular crystal basis".into());
        }
        let mut a_at_scan_points = Vec::new();
        if let Some(points) = value.get("A_at_scan_points") {
            for point in points.as_array().ok_or("expected A_at_scan_points array")? {
                let a: [f64; 9] = serde_json::from_value(point.clone())
                    .map_err(|e| format!("A_at_scan_points: {e}"))?;
                a_at_scan_points.push(std::array::from_fn(|i| {
                    std::array::from_fn(|j| a[3 * i + j])
                }));
            }
        }
        let b_covariance = if let Some(cov) = value.get("B_covariance") {
            let flat: Vec<f64> =
                serde_json::from_value(cov.clone()).map_err(|e| format!("B_covariance: {e}"))?;
            Some(
                flat.into_boxed_slice()
                    .try_into()
                    .map_err(|_| "expected 81 B_covariance elements")?,
            )
        } else {
            None
        };
        Ok(Self {
            basis,
            a_at_scan_points,
            b_covariance,
        })
    }

    /// Update only the basis and scan model, retaining symmetry and metadata.
    pub fn write_into(&self, value: &mut serde_json::Value) -> Result<(), String> {
        let obj = value.as_object_mut().ok_or("expected crystal object")?;
        for (key, v) in ["real_space_a", "real_space_b", "real_space_c"]
            .into_iter()
            .zip(self.basis.a_inv())
        {
            obj.insert(key.into(), v.into());
        }
        obj.remove("A_at_scan_points");
        if !self.a_at_scan_points.is_empty() {
            obj.insert(
                "A_at_scan_points".into(),
                self.a_at_scan_points
                    .iter()
                    .map(|m| serde_json::Value::from(m.as_flattened().to_vec()))
                    .collect(),
            );
        }
        obj.remove("B_covariance");
        if let Some(c) = &self.b_covariance {
            obj.insert("B_covariance".into(), c.to_vec().into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod refined_tests {
    use super::*;
    #[test]
    fn scan_points_and_covariance_roundtrip() {
        let mut json = serde_json::json!({"real_space_a":[1.,0.,0.],"real_space_b":[0.,2.,0.],"real_space_c":[0.,0.,3.],"space_group_hall_symbol":" P 1",
            "A_at_scan_points":[[1.,2.,3.,4.,5.,6.,7.,8.,9.]],"B_covariance":vec![0.1;81]});
        let original = json.clone();
        let c = RefinedCrystal::from_json(&json).unwrap();
        assert_eq!(c.a_at_scan_points[0][1], [4., 5., 6.]);
        json.as_object_mut().unwrap().remove("A_at_scan_points");
        c.write_into(&mut json).unwrap();
        assert_eq!(json, original);
        json["B_covariance"] = serde_json::json!([1., 2.]);
        assert!(RefinedCrystal::from_json(&json).is_err());
    }
}
