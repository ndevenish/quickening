//! Static model composition. Angular increments are in mrad and reciprocal
//! metric coefficients in 10^-5 inverse square Angstroms.
use super::*;
use crate::{crystal::Crystal, known::KnownSymmetry, symmetry::SpaceGroup};

pub const SLOTS: usize = 20;
pub const NAMES: [&str; SLOTS] = [
    "Mu1",
    "Mu2",
    "nu",
    "Dist",
    "Shift1",
    "Shift2",
    "Tau1",
    "Tau2",
    "Tau3",
    "Gamma1",
    "Gamma2",
    "Phi1",
    "Phi2",
    "Phi3",
    "g_param_0",
    "g_param_1",
    "g_param_2",
    "g_param_3",
    "g_param_4",
    "g_param_5",
];

pub fn metric_basis(hall: &str) -> Result<Vec<M3>, String> {
    let symmetry = KnownSymmetry::new(
        None,
        SpaceGroup::from_name(&format!("hall:{}", hall.trim()))?,
    )?;
    Ok(symmetry
        .metric_basis()
        .iter()
        .map(|&m| {
            let largest = m.as_flattened().iter().map(|x| x.abs()).fold(0., f64::max);
            m.map(|row| scale(row, 1e-5 / largest))
        })
        .collect())
}

#[derive(Clone, Debug)]
pub struct Model {
    pub crystal: Crystal,
    pub metric: Vec<M3>,
    pub panel: Panel,
    pub beam: V3,
    pub polarization_normal: V3,
    pub axis: Option<V3>,
    pub fixed: M3,
    pub setting: M3,
    /// Global parameter indices. Sharing a model shares its free indices.
    pub columns: [Option<usize>; SLOTS],
    /// Slots whose value is a weighted sum of parameters `(index, weight)`,
    /// in place of `columns`: scan-varying smoother samples at one frame.
    pub varying: Vec<(usize, Vec<(usize, f64)>)>,
}

#[derive(Clone, Debug)]
pub struct State {
    pub panel: Panel,
    pub beam: V3,
    pub polarization_normal: V3,
    pub a: M3,
    pub setting: M3,
    pub axis: Option<V3>,
    pub(super) fa: M3,
    pub(super) d_inv: M3,
    pub(super) derivatives: Vec<(usize, Derivative)>,
    /// Distinct derivatives before smoother weighting, each with the number
    /// of consecutive `derivatives` entries it covers; entry `c` is
    /// `scales[c]` times its base.
    pub(super) bases: Vec<(Derivative, usize)>,
    pub(super) scales: Vec<f64>,
}

#[derive(Clone, Debug)]
pub(super) enum Derivative {
    Beam(V3),
    Panel(M3),
    Setting(V3),
    Crystal(M3),
    Cell { fa: M3, b: M3 },
}

impl Derivative {
    fn scaled(&self, w: f64) -> Self {
        let m = |m: &M3| m.map(|r| scale(r, w));
        match self {
            Self::Beam(v) => Self::Beam(scale(*v, w)),
            Self::Panel(p) => Self::Panel(m(p)),
            Self::Setting(v) => Self::Setting(scale(*v, w)),
            Self::Crystal(c) => Self::Crystal(m(c)),
            Self::Cell { fa, b } => Self::Cell { fa: m(fa), b: m(b) },
        }
    }
}

// For R = R₂ R₁ R₀, the generator for angle i is its axis carried
// through all subsequent rotations. d(Rv)/dθᵢ = generator × Rv.
fn rotations(axes: M3, values: &[f64]) -> (M3, M3) {
    let mut r = IDENTITY;
    let mut generators = [[0.; 3]; 3];
    for i in (0..values.len()).rev() {
        generators[i] = scale(mat_vec(&r, axes[i]), 1e-3);
        r = mat_mul(&r, &axis_angle(axes[i], values[i] * 1e-3));
    }
    (r, generators)
}

fn turn(axis: V3, m: &M3) -> M3 {
    transpose(&transpose(m).map(|v| cross(axis, v)))
}

// dxtbx uses a lower triangular B with Bᵀ B = G*. Factor in reverse order.
fn factor(g: M3) -> Option<M3> {
    let mut b = [[0.; 3]; 3];
    for i in (0..3).rev() {
        for j in (0..=i).rev() {
            let x = g[i][j] - (i + 1..3).map(|k| b[k][i] * b[k][j]).sum::<f64>();
            if i == j && !(x.is_finite() && x > 0.) {
                return None;
            }
            b[i][j] = if i == j { x.sqrt() } else { x / b[i][i] };
        }
    }
    Some(b)
}

impl Model {
    pub fn compose(&self, params: &[f64]) -> Option<State> {
        let mut p = self.columns.map(|i| i.map_or(0., |k| params[k]));
        let mut combination: [&[(usize, f64)]; SLOTS] = [&[]; SLOTS];
        for (slot, weights) in &self.varying {
            p[*slot] = weights.iter().map(|&(k, w)| w * params[k]).sum();
            combination[*slot] = weights;
        }
        let mut derivatives = Vec::new();
        let mut bases = Vec::new();
        let mut scales = Vec::new();
        let mut push = |i: usize, d: Derivative| {
            if !combination[i].is_empty() {
                for &(k, w) in combination[i] {
                    derivatives.push((k, d.scaled(w)));
                    scales.push(w);
                }
                bases.push((d, combination[i].len()));
            } else if let Some(k) = self.columns[i] {
                derivatives.push((k, d.clone()));
                scales.push(1.);
                bases.push((d, 1));
            }
        };
        let s = normalize(self.beam);
        let spindle = mat_vec(&self.setting, self.axis.unwrap_or(IDENTITY[0]));
        let mut side = cross(s, spindle);
        if norm_sq(side) < 1e-20 {
            side = cross(
                s,
                if s[0].abs() < 0.9 {
                    IDENTITY[0]
                } else {
                    IDENTITY[1]
                },
            );
        }
        let side = normalize(side);
        let (br, bg) = rotations([cross(side, s), side, [0.; 3]], &p[..2]);
        let len = norm(self.beam) + p[2];
        if len <= 0. {
            return None;
        }
        let beam = if p[..3] == [0.; 3] {
            self.beam
        } else {
            scale(mat_vec(&br, s), len)
        };
        push(0, Derivative::Beam(cross(bg[0], beam)));
        push(1, Derivative::Beam(cross(bg[1], beam)));
        push(2, Derivative::Beam(normalize(beam)));
        let (sr, sg) = rotations(
            [cross(scale(side, -1.), spindle), scale(side, -1.), [0.; 3]],
            &p[9..11],
        );
        let setting = mat_mul(&sr, &self.setting);
        push(9, Derivative::Setting(sg[0]));
        push(10, Derivative::Setting(sg[1]));

        let mut panel = self.panel.clone();
        let (f, l) = (panel.fast, panel.slow);
        let n = cross(f, l);
        let (dr, dg) = rotations([n, f, l], &p[6..9]);
        let foot = scale(n, dot(panel.origin, n) + p[3]);
        let shift = add(
            sub(panel.origin, scale(n, dot(panel.origin, n))),
            add(scale(f, p[4]), scale(l, p[5])),
        );
        let offset = mat_vec(&dr, shift);
        let origin = if p[3..9] == [0.; 6] {
            panel.origin
        } else {
            add(foot, offset)
        };
        let (fast, slow) = (mat_vec(&dr, f), mat_vec(&dr, l));
        panel = Panel::new(
            origin,
            fast,
            slow,
            panel.pixel_size,
            panel.image_size,
            panel.parallax,
        )
        .ok()?;
        let d_inv = inverse(&from_cols(fast, slow, origin))?;
        for (i, v) in [n, fast, slow].into_iter().enumerate() {
            push(i + 3, Derivative::Panel(from_cols([0.; 3], [0.; 3], v)));
            push(
                i + 6,
                Derivative::Panel(turn(dg[i], &from_cols(fast, slow, offset))),
            );
        }

        let (r, axes) = rotations(IDENTITY, &p[11..14]);
        let u = mat_mul(&r, &self.crystal.u_matrix());
        let a0 = self.crystal.a_matrix();
        let mut g = mat_mul(&transpose(&a0), &a0);
        for (e, &v) in self.metric.iter().zip(&p[14..]) {
            for (a, b) in g.as_flattened_mut().iter_mut().zip(e.as_flattened()) {
                *a += v * b;
            }
        }
        let b = factor(g)?;
        let a = if p[11..].iter().all(|&v| v == 0.) {
            a0
        } else {
            mat_mul(&u, &b)
        };
        let fa = mat_mul(&self.fixed, &a);
        for (i, axis) in axes.into_iter().enumerate() {
            push(
                i + 11,
                Derivative::Crystal(mat_mul(&self.fixed, &turn(axis, &a))),
            );
        }
        let inv = inverse(&b)?;
        for (i, e) in self.metric.iter().enumerate() {
            // X = dB B⁻¹ is lower triangular. X + Xᵀ = B⁻ᵀ dG B⁻¹.
            let mut x = mat_mul(&transpose(&inv), &mat_mul(e, &inv));
            for (k, row) in x.iter_mut().enumerate() {
                row[k] *= 0.5;
                row[k + 1..].fill(0.);
            }
            let db = mat_mul(&x, &b);
            push(
                i + 14,
                Derivative::Cell {
                    fa: mat_mul(&self.fixed, &mat_mul(&u, &db)),
                    b: db,
                },
            );
        }
        Some(State {
            panel,
            beam,
            polarization_normal: normalize(mat_vec(&br, self.polarization_normal)),
            a,
            setting,
            axis: self.axis,
            fa,
            d_inv,
            derivatives,
            bases,
            scales,
        })
    }
}

impl State {
    pub fn covariance(&self, cov: &[f64], n: usize) -> Option<Box<[f64; 81]>> {
        let mut out = None;
        for (i, d) in &self.derivatives {
            if let Derivative::Cell { b, .. } = d {
                let a = out.get_or_insert_with(|| Box::new([0.; 81]));
                for (j, other) in &self.derivatives {
                    if let Derivative::Cell { b: c, .. } = other {
                        for (k, &x) in b.as_flattened().iter().enumerate() {
                            for (l, &y) in c.as_flattened().iter().enumerate() {
                                a[k * 9 + l] += x * y * cov[i * n + j];
                            }
                        }
                    }
                }
            }
        }
        out
    }
}
