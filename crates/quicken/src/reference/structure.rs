//! An atomic model as cctbx's `xray.structure` holds it, and the unit cell
//! arithmetic (`uctbx.unit_cell`) the model structure factors need.
//!
//! The unit cell follows `cctbx/uctbx/uctbx.cpp` term by term. cctbx's own
//! builds may contract some products into fused multiply-adds, so values agree
//! with it to rounding, not always bit for bit.

/// One scatterer: `xray.scatterer` with the flags the model path uses.
#[derive(Debug, Clone, PartialEq)]
pub struct Scatterer {
    /// The PDB atom label, for messages.
    pub label: String,
    /// The scattering type (`C`, `Fe2+`, …), a key of [`super::eltbx::n_gaussian`].
    pub scattering_type: String,
    /// Fractional coordinates.
    pub site: [f64; 3],
    pub occupancy: f64,
    /// Isotropic displacement `u_iso` (Å²), used when `u_star` is `None`.
    pub u_iso: f64,
    /// Anisotropic displacement `u_star` (`u11 u22 u33 u12 u13 u23`, fractional),
    /// used instead of `u_iso` when present.
    pub u_star: Option<[f64; 6]>,
    /// Inelastic form factor corrections `f'` and `f''` (0 when unset).
    pub fp: f64,
    pub fdp: f64,
    /// The site multiplicity (`scatterer.multiplicity()`): the number of distinct
    /// symmetry copies in the cell, `order_z` for a general position. cctbx
    /// weights a scatterer by `occupancy · multiplicity / order_z`.
    pub multiplicity: usize,
}

/// An `xray.structure`: the cell, the space group and the scatterers.
#[derive(Debug, Clone, PartialEq)]
pub struct Structure {
    pub cell: UnitCell,
    /// The space group's Hall symbol.
    pub hall: String,
    pub scatterers: Vec<Scatterer>,
}

impl Structure {
    /// Whether any scatterer has `f'' ≠ 0`: cctbx then computes an anomalous set.
    pub fn has_anomalous(&self) -> bool {
        self.scatterers.iter().any(|s| s.fdp != 0.0)
    }
}

/// `uctbx.unit_cell`.
#[derive(Debug, Clone, PartialEq)]
pub struct UnitCell {
    /// a, b, c (Å), α, β, γ (°).
    pub params: [f64; 6],
    pub cos_ang: [f64; 3],
    pub sin_ang: [f64; 3],
    pub volume: f64,
    /// a*, b*, c* (Å⁻¹), α*, β*, γ* (°).
    pub r_params: [f64; 6],
    pub r_cos_ang: [f64; 3],
    pub r_sin_ang: [f64; 3],
    /// The metrical matrix `(aa, bb, cc, ab, ac, bc)`.
    pub metr_mx: [f64; 6],
    /// The reciprocal metrical matrix `(a*a*, b*b*, c*c*, a*b*, a*c*, b*c*)`.
    pub r_metr_mx: [f64; 6],
    /// Fractional to Cartesian, row-major.
    pub orth: [f64; 9],
    /// Cartesian to fractional, row-major.
    pub frac: [f64; 9],
}

impl UnitCell {
    /// `unit_cell::initialize`.
    pub fn new(params: [f64; 6]) -> Result<Self, String> {
        if params.iter().any(|&p| p.is_nan() || p <= 0.0) {
            return Err("Unit cell parameter is zero or negative.".into());
        }
        let mut cos_ang = [0.0; 3];
        let mut sin_ang = [0.0; 3];
        for i in 0..3 {
            if params[i + 3] >= 180.0 {
                return Err("Unit cell angle is greater than or equal to 180 degrees.".into());
            }
            let rad = deg_as_rad(params[i + 3]);
            cos_ang[i] = rad.cos();
            sin_ang[i] = rad.sin();
            if sin_ang[i] == 0.0 {
                return Err("Unit cell angle is zero or or extremely close to zero.".into());
            }
        }
        // init_volume
        let mut d = 1.0;
        for c in cos_ang {
            d -= c * c;
        }
        d += 2.0 * cos_ang[0] * cos_ang[1] * cos_ang[2];
        if d < 0.0 {
            return Err("Square of unit cell volume is negative.".into());
        }
        let volume = params[0] * params[1] * params[2] * d.sqrt();
        if volume.is_nan() || volume <= 0.0 {
            return Err("Unit cell volume is zero or negative.".into());
        }
        // init_reciprocal
        let mut r_params = [0.0; 6];
        let mut r_cos_ang = [0.0; 3];
        let mut r_sin_ang = [0.0; 3];
        for i in 0..3 {
            r_params[i] = params[(i + 1) % 3] * params[(i + 2) % 3] * sin_ang[i] / volume;
        }
        for i in 0..3 {
            let denom = sin_ang[(i + 1) % 3] * sin_ang[(i + 2) % 3];
            if denom == 0.0 {
                return Err("Error computing reciprocal unit cell angles.".into());
            }
            r_cos_ang[i] = (cos_ang[(i + 1) % 3] * cos_ang[(i + 2) % 3] - cos_ang[i]) / denom;
        }
        for i in 0..3 {
            if !(-1.0..=1.0).contains(&r_cos_ang[i]) {
                return Err("Error computing reciprocal unit cell angles.".into());
            }
            let a_rad = r_cos_ang[i].acos();
            r_params[i + 3] = rad_as_deg(a_rad);
            r_sin_ang[i] = a_rad.sin();
            r_cos_ang[i] = a_rad.cos();
        }
        let metr_mx = metrical_matrix(&params, &cos_ang);
        let r_metr_mx = metrical_matrix(&r_params, &r_cos_ang);
        // init_orth_and_frac_matrices
        let s1rca2 = (1.0 - r_cos_ang[0] * r_cos_ang[0]).sqrt();
        if s1rca2 == 0.0 {
            return Err(
                "Reciprocal unit cell alpha angle is zero or extremely close to zero.".into(),
            );
        }
        let (p, c, s) = (&params, &cos_ang, &sin_ang);
        let orth = [
            p[0],
            c[2] * p[1],
            c[1] * p[2],
            0.0,
            s[2] * p[1],
            -s[1] * r_cos_ang[0] * p[2],
            0.0,
            0.0,
            s[1] * p[2] * s1rca2,
        ];
        let frac = [
            1.0 / p[0],
            -c[2] / (s[2] * p[0]),
            -(c[2] * s[1] * r_cos_ang[0] + c[1] * s[2]) / (s[1] * s1rca2 * s[2] * p[0]),
            0.0,
            1.0 / (s[2] * p[1]),
            r_cos_ang[0] / (s1rca2 * s[2] * p[1]),
            0.0,
            0.0,
            1.0 / (s[1] * s1rca2 * p[2]),
        ];
        Ok(Self {
            params,
            cos_ang,
            sin_ang,
            volume,
            r_params,
            r_cos_ang,
            r_sin_ang,
            metr_mx,
            r_metr_mx,
            orth,
            frac,
        })
    }

    /// `d_star_sq(h)`: `h·G*·h` with cctbx's term order.
    pub fn d_star_sq(&self, h: [i32; 3]) -> f64 {
        let g = &self.r_metr_mx;
        let h = h.map(f64::from);
        (h[0] * h[0]) * g[0]
            + (h[1] * h[1]) * g[1]
            + (h[2] * h[2]) * g[2]
            + (2.0 * h[0] * h[1]) * g[3]
            + (2.0 * h[0] * h[2]) * g[4]
            + (2.0 * h[1] * h[2]) * g[5]
    }

    /// `d(h)`.
    pub fn d(&self, h: [i32; 3]) -> f64 {
        1.0 / self.d_star_sq(h).sqrt()
    }

    /// `fractionalize(x)`: `frac · x`.
    pub fn fractionalize(&self, x: [f64; 3]) -> [f64; 3] {
        mat_vec(&self.frac, x)
    }

    /// `orthogonalize(x)`: `orth · x`.
    pub fn orthogonalize(&self, x: [f64; 3]) -> [f64; 3] {
        mat_vec(&self.orth, x)
    }
}

fn metrical_matrix(params: &[f64; 6], cos_ang: &[f64; 3]) -> [f64; 6] {
    [
        params[0] * params[0],
        params[1] * params[1],
        params[2] * params[2],
        params[0] * params[1] * cos_ang[2],
        params[0] * params[2] * cos_ang[1],
        params[1] * params[2] * cos_ang[0],
    ]
}

/// `scitbx::mat3 * vec3`.
pub fn mat_vec(m: &[f64; 9], x: [f64; 3]) -> [f64; 3] {
    [
        m[0] * x[0] + m[1] * x[1] + m[2] * x[2],
        m[3] * x[0] + m[4] * x[1] + m[5] * x[2],
        m[6] * x[0] + m[7] * x[1] + m[8] * x[2],
    ]
}

/// scitbx `constants::pi_180`.
const PI_180: f64 = std::f64::consts::PI / 180.0;

pub fn deg_as_rad(deg: f64) -> f64 {
    deg * PI_180
}

pub fn rad_as_deg(rad: f64) -> f64 {
    rad / PI_180
}

/// `adptbx::b_as_u`: `B / (8π²)`.
pub fn b_as_u(b: f64) -> f64 {
    b / EIGHT_PI_SQ
}

/// `adptbx::u_as_b`: `8π²·U`.
pub fn u_as_b(u: f64) -> f64 {
    u * EIGHT_PI_SQ
}

/// scitbx `constants::eight_pi_sq` (`2·4·π²`; the powers of two are exact).
pub const EIGHT_PI_SQ: f64 = 8.0 * (std::f64::consts::PI * std::f64::consts::PI);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orthorhombic_cell() {
        let cell = UnitCell::new([51.4, 76.8, 107.4, 90.0, 90.0, 90.0]).unwrap();
        let v = cell.volume;
        assert!((v - 51.4 * 76.8 * 107.4).abs() < 1e-6 * v);
        let x = cell.orthogonalize([0.25, 0.5, 0.75]);
        let f = cell.fractionalize(x);
        for (a, b) in f.iter().zip([0.25, 0.5, 0.75]) {
            assert!((a - b).abs() < 1e-14);
        }
        let d = cell.d([1, 2, 3]);
        let want = 1.0
            / ((1.0 / 51.4f64).powi(2) + (2.0 / 76.8f64).powi(2) + (3.0 / 107.4f64).powi(2)).sqrt();
        assert!((d - want).abs() < 1e-12 * want);
    }
}
