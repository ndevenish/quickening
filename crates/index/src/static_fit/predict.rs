//! Crossing selection and analytic centroid derivatives at the current model.
use super::*;
use model::Derivative;
use std::f64::consts::TAU;

#[derive(Clone, Copy, Debug)]
pub struct Prediction {
    pub s1: V3,
    /// Panel millimetres followed by phi (scan) or delta psi (still).
    pub value: V3,
    pub entering: bool,
}

struct Still {
    s: V3,
    length: f64,
    q: V3,
    radius: f64,
    along: f64,
    unit: V3,
    sin: f64,
    cos: f64,
    transverse: f64,
}

impl Still {
    fn new(beam: V3, q: V3) -> Option<(Self, V3, f64)> {
        let length = norm(beam);
        let s = scale(beam, length.recip());
        let radius = norm(q);
        let along = dot(q, s);
        let v = sub(q, scale(s, along));
        let transverse = norm(v);
        let sin = radius / (2. * length);
        if transverse <= 1e-15 || sin >= 1. {
            return None;
        }
        let cos = (1. - sin * sin).sqrt();
        let unit = scale(v, transverse.recip());
        let ray = add(beam, scale(sub(scale(unit, cos), scale(s, sin)), radius));
        let psi = -along.atan2(transverse) - sin.asin();
        Some((
            Self {
                s,
                length,
                q,
                radius,
                along,
                unit,
                sin,
                cos,
                transverse,
            },
            ray,
            psi,
        ))
    }

    fn gradient(&self, db: V3, dq: V3) -> (V3, f64) {
        let dl = dot(self.s, db);
        let ds = scale(sub(db, scale(self.s, dl)), self.length.recip());
        let dr = dot(self.q, dq) / self.radius;
        let da = dot(dq, self.s) + dot(self.q, ds);
        let dv = sub(dq, add(scale(self.s, da), scale(ds, self.along)));
        let dt = dot(dv, self.unit);
        let du = scale(sub(dv, scale(self.unit, dt)), self.transverse.recip());
        let di = (0.5 * dr - self.sin * dl) / self.length;
        let dc = -di * self.sin / self.cos;
        let dpsi = (self.along * dt - self.transverse * da) / self.radius.powi(2) - di / self.cos;
        let ray = add(
            db,
            sub(
                add(
                    scale(self.unit, dr * self.cos + self.radius * dc),
                    scale(du, self.radius * self.cos),
                ),
                add(
                    scale(self.s, dr * self.sin + self.radius * di),
                    scale(ds, self.radius * self.sin),
                ),
            ),
        );
        (ray, dpsi)
    }
}

impl State {
    /// Predict `obs`; a non-empty `jac` (3 rows of `n`) receives the centroid
    /// derivatives in parameter columns.
    pub fn predict(&self, obs: &Observation, jac: &mut [f64]) -> Option<Prediction> {
        self.predict_into(obs, jac, false)
    }

    /// Free parameter columns in the order [`State::predict_compact`] writes them.
    pub(super) fn columns(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.derivatives.iter().map(|(k, _)| *k)
    }

    /// As [`State::predict`], but column `c` of `jac` (3 rows of at least
    /// `self.columns().len()`) holds this state's `c`th derivative; entries
    /// past the derivatives are left untouched.
    pub(super) fn predict_compact(&self, obs: &Observation, jac: &mut [f64]) -> Option<Prediction> {
        self.predict_into(obs, jac, true)
    }

    fn predict_into(
        &self,
        obs: &Observation,
        jac: &mut [f64],
        compact: bool,
    ) -> Option<Prediction> {
        let h = obs.hkl.map(f64::from);
        let q = mat_vec(&self.fa, h);
        let mut rot = IDENTITY;
        let mut tangent = [0.; 3];
        let mut still = None;
        let (ray, angle) = if let Some(axis) = self.axis {
            let s = mat_vec(&transpose(&self.setting), self.beam);
            let parallel = scale(axis, dot(axis, q));
            let x = dot(s, sub(q, parallel));
            let y = dot(s, cross(axis, q));
            let c = (-0.5 * norm_sq(q) - dot(s, parallel)) / x.hypot(y);
            if !(-1.0..=1.0).contains(&c) {
                return None;
            }
            let root = y.atan2(x) + if obs.entering { c.acos() } else { -c.acos() };
            let phi = root + TAU * ((obs.mm[2] - root) / TAU).round();
            rot = mat_mul(&self.setting, &axis_angle(axis, phi));
            let r = mat_vec(&rot, q);
            tangent = cross(mat_vec(&self.setting, axis), r);
            (add(self.beam, r), phi)
        } else {
            let (st, r, psi) = Still::new(self.beam, q)?;
            still = Some(st);
            (r, psi)
        };
        let v = mat_vec(&self.d_inv, ray);
        if v[2] <= 0. || !v[2].is_finite() {
            return None;
        }
        let xy = scale(v, v[2].recip());
        if !jac.is_empty() {
            let n = jac.len() / 3;
            let denom = dot(ray, tangent);
            if still.is_none() && denom.abs() < 1e-14 {
                return None;
            }
            // Smoother samples share a base derivative: compute it once and
            // scale it for each sample.
            let mut c = 0;
            for (d, count) in &self.bases {
                let mut db = [0.; 3];
                let mut dq = [0.; 3];
                let mut panel = [0.; 3];
                let mut setting = [0.; 3];
                match d {
                    Derivative::Beam(b) => db = *b,
                    Derivative::Panel(m) => panel = mat_vec(m, v),
                    Derivative::Setting(axis) => setting = cross(*axis, sub(ray, self.beam)),
                    Derivative::Crystal(m) | Derivative::Cell { fa: m, .. } => dq = mat_vec(m, h),
                }
                let (dr, da) = if let Some(st) = &still {
                    st.gradient(db, dq)
                } else {
                    let d = add(add(db, mat_vec(&rot, dq)), setting);
                    // Differentiate |s1|² = |s0|² along the observed branch.
                    let da = (dot(self.beam, db) - dot(ray, d)) / denom;
                    (add(d, scale(tangent, da)), da)
                };
                let dv = mat_vec(&self.d_inv, sub(dr, panel));
                let value = [
                    (dv[0] - xy[0] * dv[2]) / v[2],
                    (dv[1] - xy[1] * dv[2]) / v[2],
                    da,
                ];
                for _ in 0..*count {
                    let idx = if compact { c } else { self.derivatives[c].0 };
                    let w = self.scales[c];
                    jac[idx] = w * value[0];
                    jac[n + idx] = w * value[1];
                    jac[2 * n + idx] = w * value[2];
                    c += 1;
                }
            }
        }
        Some(Prediction {
            s1: ray,
            value: [xy[0], xy[1], angle],
            entering: obs.entering,
        })
    }
}
