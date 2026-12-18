//! Rotation scaling. All scan ranges and intervals are in degrees.
pub mod fit;
pub mod input;
pub mod pipeline;
pub mod rounds;
pub mod selection;
#[derive(Clone, Copy, Debug)]
pub struct Grid {
    pub count: usize,
    pub interval: f64,
    pub norm: f64,
}

impl Grid {
    fn new(span: f64, width: f64, interval: f64) -> Self {
        let limit = interval + 1e-5;
        let bins = if span <= limit {
            1
        } else if span < 2. * limit {
            2
        } else {
            (span / limit) as usize + 1
        };
        let interval = span / bins as f64;
        Self {
            count: bins + if bins < 3 { 1 } else { 2 },
            interval,
            norm: 0.999 * width / interval,
        }
    }

    /// DIALS resets the smoother origin and extent on each selection.
    pub fn weights(self, z: f64, range: [f64; 2]) -> Weights {
        let bins = self.count - if self.count <= 3 { 1 } else { 2 };
        let extent = (((range[1] - range[0]) * self.norm * 1e10).round() / 1e10)
            .ceil()
            .max(1.);
        let x = (z - range[0]) * self.norm * bins as f64 / extent;
        let offset = if self.count <= 3 {
            0
        } else {
            (x - 1.5).round() as isize + 1
        };
        let first = offset.clamp(0, self.count as isize - 2) as usize;
        let end = (offset + 3).clamp(2, self.count as isize) as usize;
        let mut values = [0.; 3];
        let mut sum = 0.;
        for j in first..end {
            let pos = j as f64 - if self.count <= 3 { 0. } else { 0.5 };
            let dx = (x - pos) / if self.count == 2 { 0.65 } else { 0.7 };
            values[j - first] = (-dx * dx).exp();
            sum += values[j - first];
        }
        Weights {
            first,
            values: values.map(|v| v / sum),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Weights {
    pub first: usize,
    pub values: [f64; 3],
}
impl Weights {
    fn dot(self, p: &[f64]) -> f64 {
        self.values
            .iter()
            .zip(&p[self.first..])
            .map(|(w, v)| w * v)
            .sum()
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Model {
    Kb,
    Physical {
        scale: Grid,
        decay: Grid,
        absorption: bool,
    },
}

impl Model {
    pub fn automatic(width: f64, images: usize, max_angle: f64) -> Option<Self> {
        let width = width.abs();
        let span = width * images as f64;
        if span == 0. {
            return None;
        }
        if span < 1. {
            return Some(Self::Kb);
        }
        let (s, d) = if span < 5. {
            (1., 1.5)
        } else if span < 10. {
            (2., 3.)
        } else if span < 25. {
            (4., 5.)
        } else if span < 90. {
            (8., 10.)
        } else {
            (15., 20.)
        };
        Some(Self::Physical {
            scale: Grid::new(span, width, s),
            decay: Grid::new(span, width, d),
            absorption: span > 60. && max_angle >= 0.999_f64.acos(),
        })
    }

    pub fn counts(self) -> [usize; 3] {
        match self {
            Self::Kb => [1, 1, 0],
            Self::Physical {
                scale,
                decay,
                absorption,
            } => [scale.count, decay.count, if absorption { 24 } else { 0 }],
        }
    }

    pub fn restraints(self) -> Vec<f64> {
        let [s, d, a] = self.counts();
        let mut r = vec![0.; s + d + a];
        if matches!(self, Self::Physical { .. }) {
            r[s..s + d].fill(0.1);
            r[s + d..].fill(5e5);
        }
        r
    }

    pub fn local(self, z: f64, range: [f64; 2], d: f64) -> Local {
        let one = Weights {
            first: 0,
            values: [1., 0., 0.],
        };
        let (scale, decay) = match self {
            Self::Kb => (one, one),
            Self::Physical { scale, decay, .. } => {
                (scale.weights(z, range), decay.weights(z, range))
            }
        };
        Local {
            scale,
            decay,
            q: 0.5 / (d * d),
            counts: self.counts(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Local {
    scale: Weights,
    decay: Weights,
    q: f64,
    counts: [usize; 3],
}
impl Local {
    /// Derivatives are emitted only for the local support of each smoother.
    /// The scale with the absorption term `1 + Σ h·x` supplied as `surface`.
    pub fn evaluate_surface(self, p: &[f64], surface: f64) -> f64 {
        let [s, d, _] = self.counts;
        let k = self.scale.dot(&p[..s]);
        let b = (self.decay.dot(&p[s..s + d]) * self.q).exp();
        k * b * surface
    }

    /// The smoothed scale times the decay factor, without absorption.
    pub fn kb(self, p: &[f64]) -> f64 {
        let [s, d, _] = self.counts;
        self.scale.dot(&p[..s]) * (self.decay.dot(&p[s..s + d]) * self.q).exp()
    }

    pub fn evaluate(self, p: &[f64], basis: &[f64], mut derivative: impl FnMut(usize, f64)) -> f64 {
        let [s, d, a] = self.counts;
        assert_eq!(basis.len(), a);
        let k = self.scale.dot(&p[..s]);
        let b = (self.decay.dot(&p[s..s + d]) * self.q).exp();
        let surface = 1.
            + basis
                .iter()
                .zip(&p[s + d..])
                .map(|(h, x)| h * x)
                .sum::<f64>();
        let g = k * b * surface;
        for (weights, offset, factor) in [(self.scale, 0, b * surface), (self.decay, s, self.q * g)]
        {
            for (j, w) in weights.values.into_iter().enumerate() {
                if w != 0. {
                    derivative(offset + weights.first + j, w * factor);
                }
            }
        }
        for (j, h) in basis.iter().enumerate() {
            derivative(s + d + j, h * k * b);
        }
        g
    }
}

/// Real harmonics in increasing l, then m=-l..l. Recur on associated
/// Legendre functions without the Condon–Shortley phase (it cancels).
pub fn harmonics(directions: [[f64; 3]; 2]) -> [f64; 24] {
    let mut out = [0.; 24];
    for [x, y, z] in directions {
        let phi = y.atan2(x);
        let mut diagonal = 1.;
        for m in 0..=4 {
            let (sin, cos) = (m as f64 * phi).sin_cos();
            let (mut prev, mut val) = (0., diagonal);
            for l in m..=4 {
                if l > 0 {
                    let center = l * l + l - 1;
                    let mut norm = (2 * l + 1) as f64 / (4. * std::f64::consts::PI);
                    for j in l - m + 1..=l + m {
                        norm /= j as f64;
                    }
                    let term = 0.5 * norm.sqrt() * val;
                    if m == 0 {
                        out[center] += term;
                    } else {
                        // Match scaling_helper.h's rounded sqrt(2).
                        let real = term * (1_414_213_562.0 / 1e9);
                        out[center - m] += real * sin;
                        out[center + m] += real * cos;
                    }
                }
                (prev, val) = (
                    val,
                    ((2 * l + 1) as f64 * z * val - (l + m) as f64 * prev) / (l + 1 - m) as f64,
                );
            }
            diagonal *= (2 * m + 1) as f64 * (1. - z * z).max(0.).sqrt();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn boundaries() {
        assert!(Model::automatic(0., 10, 1.).is_none());
        for (n, c) in [
            (99, [1, 1, 0]),
            (100, [2, 2, 0]),
            (101, [3, 2, 0]),
            (5999, [10, 8, 0]),
            (6000, [10, 8, 0]),
            (6001, [10, 9, 24]),
            (36000, [26, 20, 24]),
        ] {
            assert_eq!(Model::automatic(-0.01, n, 1.).unwrap().counts(), c);
        }
        assert_eq!(Model::automatic(1., 90, 0.01).unwrap().counts()[2], 0);
    }
    #[test]
    fn dials_components() {
        let data: serde_json::Value =
            serde_json::from_str(include_str!("../rotation_fixture.json")).unwrap();
        for row in data["samples"].as_array().unwrap() {
            let v = |k: &str| serde_json::from_value(row[k].clone()).unwrap();
            for (h, r) in harmonics([v("s0"), v("s1")])
                .iter()
                .zip(row["harmonics"].as_array().unwrap())
            {
                assert!((h - r.as_f64().unwrap()).abs() < 1e-10, "{h} {r}");
            }
        }
        for row in data["smooth"].as_array().unwrap() {
            let f = |k: &str| row[k].as_f64().unwrap();
            let Model::Physical { scale, .. } =
                Model::automatic(0.01, (f("span") * 100.).round() as usize, 1.).unwrap()
            else {
                panic!()
            };
            assert_eq!(scale.count, f("n") as usize);
            assert!((scale.interval - f("step")).abs() < 1e-12);
            assert!((10. * scale.norm - f("norm")).abs() < 1e-12);
            let w = scale.weights(f("x") / scale.norm, [0., f("span") * 100.]);
            let mut dense = vec![0.; scale.count];
            for (a, b) in dense[w.first..].iter_mut().zip(w.values) {
                *a = b;
            }
            for (a, b) in dense.iter().zip(row["weights"].as_array().unwrap()) {
                assert!((a - b.as_f64().unwrap()).abs() < 1e-12, "{row} {dense:?}");
            }
        }
    }
    #[test]
    fn derivatives() {
        for n in [5, 100, 3600] {
            let model = Model::automatic(0.1, n, 1.).unwrap();
            let local = model.local(2.3, [0., n as f64], 1.4);
            let [s, d, a] = model.counts();
            let mut p = vec![0.03; s + d + a];
            p[..s].fill(1.1);
            let h = vec![0.13; a];
            let mut grad = vec![0.; p.len()];
            local.evaluate(&p, &h, |i, g| grad[i] = g);
            for i in 0..p.len() {
                let eval = |v| {
                    let mut x = p.clone();
                    x[i] += v;
                    local.evaluate(&x, &h, |_, _| {})
                };
                assert!(((eval(1e-6) - eval(-1e-6)) / 2e-6 - grad[i]).abs() < 1e-8);
            }
        }
    }
}
