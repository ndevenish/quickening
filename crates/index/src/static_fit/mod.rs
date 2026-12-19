//! Joint static refinement of monochromatic stills or scans.
use crate::{detector::Panel, linalg::*};
use rayon::prelude::*;
mod candidate;
mod model;
mod predict;
pub mod reject;
pub use model::{Model, NAMES, SLOTS, State, metric_basis};
pub use predict::Prediction;

#[derive(Clone, Copy, Debug)]
pub struct Observation {
    pub model: usize,
    pub mm: V3,
    pub hkl: [i32; 3],
    pub entering: bool,
    pub weights: V3,
}

#[derive(Debug)]
pub struct ResultFit {
    pub states: Vec<State>,
    pub history: Vec<V3>,
    pub objective: Vec<f64>,
    pub covariance: Vec<f64>,
    pub parameters: Vec<f64>,
}

struct Equations {
    matrix: Vec<f64>,
    rhs: Vec<f64>,
    sq: V3,
    objective: f64,
}
impl Equations {
    fn new(n: usize) -> Self {
        Self {
            matrix: vec![0.; n * (n + 1) / 2],
            rhs: vec![0.; n],
            sq: [0.; 3],
            objective: 0.,
        }
    }

    fn add(&mut self, other: Self) {
        self.objective += other.objective;
        self.sq = add(self.sq, other.sq);
        for (x, y) in self.rhs.iter_mut().zip(other.rhs) {
            *x += y;
        }
        for (x, y) in self.matrix.iter_mut().zip(other.matrix) {
            *x += y;
        }
    }

    fn factor(&self, mu: f64) -> Option<Vec<f64>> {
        let n = self.rhs.len();
        let mut l = vec![0.; n * n];
        let mut k = 0;
        for i in 0..n {
            for j in i..n {
                let mut v = self.matrix[k];
                k += 1;
                for s in 0..i {
                    v -= l[i * n + s] * l[j * n + s];
                }
                l[j * n + i] = if i == j {
                    (v + mu).sqrt()
                } else {
                    v / l[i * n + i]
                };
            }
            if !l[i * n + i].is_finite() || l[i * n + i] <= 0. {
                return None;
            }
        }
        Some(l)
    }
}

fn solve(l: &[f64], mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for i in 0..n {
        for j in 0..i {
            b[i] -= l[i * n + j] * b[j];
        }
        b[i] /= l[i * n + i];
    }
    for i in (0..n).rev() {
        for j in i + 1..n {
            b[i] -= l[j * n + i] * b[j];
        }
        b[i] /= l[i * n + i];
    }
    b
}

fn evaluate(states: &[State], obs: &[Observation], n: usize) -> Option<Equations> {
    // Fixed partition and merge order make results independent of scheduling.
    let mut total = Equations::new(n);
    for batch in obs.chunks(4096 * 32) {
        let partial: Vec<_> = batch
            .par_chunks(4096)
            .map(|chunk| {
                let mut eq = Equations::new(n);
                let mut jac = vec![0.; 3 * n];
                for o in chunk {
                    if states.len() > 1 {
                        jac.fill(0.);
                    }
                    let p = states[o.model].predict(o, &mut jac)?;
                    let r = sub(p.value, o.mm);
                    let sq = r.map(|x| x * x);
                    eq.sq = add(eq.sq, sq);
                    eq.objective += 0.5 * dot(sq, o.weights);
                    if n > 0 {
                        crate::equations::update(
                            false,
                            &jac,
                            &r,
                            &o.weights,
                            &mut eq.matrix,
                            &mut eq.rhs,
                        );
                    }
                }
                eq.objective.is_finite().then_some(eq)
            })
            .collect();
        for eq in partial {
            total.add(eq?);
        }
    }
    Some(total)
}

pub fn fit(
    models: &[Model],
    obs: &[Observation],
    n: usize,
    limit: usize,
    cutoff: V3,
) -> Result<ResultFit, String> {
    if n == 0 {
        return Err("no free refinement parameters".into());
    }
    if n > 512 {
        return Err("static fit exceeds 512 coupled parameters".into());
    }
    if obs.len() * 3 <= n {
        return Err("insufficient observations for static refinement".into());
    }
    if obs.iter().any(|o| o.model >= models.len())
        || models.iter().any(|m| {
            m.columns.iter().flatten().any(|&i| i >= n)
                || m.metric.len() > 6
                || m.varying
                    .iter()
                    .any(|(s, w)| *s >= SLOTS || w.iter().any(|&(k, _)| k >= n))
        })
    {
        return Err("invalid model or parameter index".into());
    }
    let compose = |p: &[f64]| {
        models
            .iter()
            .map(|m| m.compose(p))
            .collect::<Option<Vec<_>>>()
    };
    let mut parameters = vec![0.; n];
    let mut states = compose(&parameters).ok_or("invalid starting geometry")?;
    let mut eq = evaluate(&states, obs, n).ok_or("failed to predict selected observations")?;
    let diagonal = |i: usize| i * n - i * i.saturating_sub(1) / 2;
    let mut mu = 1e-3 * (0..n).map(|i| eq.matrix[diagonal(i)]).fold(0., f64::max);
    if (0..n).any(|i| eq.matrix[diagonal(i)] <= 0.) {
        return Err("unconstrained free parameter in static fit".into());
    }
    let mut nu = 2.;
    let mut history: Vec<V3> = Vec::new();
    let mut objective = Vec::new();
    let mut iterations = 0;
    let factor = loop {
        let l = eq.factor(mu).ok_or("singular normal equations")?;
        let rms = eq.sq.map(|x| (x / obs.len() as f64).sqrt());
        let converged = history.last().is_some_and(|prev| {
            (0..3).all(|i| prev[i] == 0. || (rms[i] - prev[i]).abs() < 1e-4 * prev[i])
        });
        let step = solve(&l, eq.rhs.clone());
        let expected = 0.5
            * step
                .iter()
                .zip(&eq.rhs)
                .map(|(&d, &r)| d * (mu * d + r))
                .sum::<f64>();
        history.push(rms);
        objective.push(eq.objective);
        if iterations >= limit
            || converged
            || (0..3).all(|i| rms[i] < cutoff[i])
            || expected <= 0.
            || nu > 8192.
        {
            break l;
        }
        let trial = parameters
            .iter()
            .zip(step)
            .map(|(p, d)| p + d)
            .collect::<Vec<_>>();
        iterations += 1;
        if let Some(next) = compose(&trial)
            && let Some(test) = evaluate(&next, obs, 0)
            && test.objective < eq.objective
        {
            let rho = (eq.objective - test.objective) / expected;
            mu *= (1. / 3f64).max(1. - (2. * rho - 1.).powi(3));
            nu = 2.;
            states = next;
            parameters = trial;
            eq = evaluate(&states, obs, n).ok_or("invalid Jacobian after refinement step")?;
        } else {
            history.pop();
            objective.pop();
            mu *= nu;
            nu *= 2.;
        }
    };
    let variance = 2. * eq.objective / (obs.len() * 3 - n) as f64;
    let mut covariance = Vec::with_capacity(n * n);
    for i in 0..n {
        let mut b = vec![0.; n];
        b[i] = variance;
        covariance.extend(solve(&factor, b));
    }
    Ok(ResultFit {
        states,
        history,
        objective,
        covariance,
        parameters,
    })
}

#[cfg(test)]
mod tests;
