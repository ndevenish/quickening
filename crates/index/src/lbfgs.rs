//! A port of scitbx's L-BFGS (`scitbx/lbfgs.h`, `scitbx.lbfgs.run`): Nocedal's limited
//! memory BFGS with Moré and Thuente's line search (`mcsrch`, `mcstep`), the
//! traditional and drop convergence tests, and the post-step `callback_after_step`
//! hook DIALS' scaling refinery uses.
//!
//! The DIALS stills outlier passes depend on where this minimiser stops, not only on
//! the minimum: rstbx fits the Rayleigh σ of Sauter–Poon with an L1 functional but an
//! L2 gradient, so the result is wherever the line search gives up, and the outlier cut
//! that follows is discontinuous in σ. Keeping the algorithm keeps the cut.

/// How the minimisation is judged converged (`termination_parameters`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Termination {
    /// `||g|| ≤ eps · max(1, ||x||)`.
    Traditional { eps: f64 },
    /// A plateau in `f` (`drop_convergence_test`).
    Drop {
        n_test_points: usize,
        max_drop_eps: f64,
        iteration_coefficient: f64,
    },
}

/// `core_parameters`, `termination_parameters` and `exception_handling_parameters`.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    pub m: usize,
    pub maxfev: usize,
    pub gtol: f64,
    pub xtol: f64,
    pub stpmin: f64,
    pub stpmax: f64,
    pub termination: Termination,
    pub min_iterations: usize,
    pub max_iterations: Option<usize>,
    pub max_calls: Option<usize>,
    pub ignore_step_at_lower_bound: bool,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            m: 5,
            maxfev: 20,
            gtol: 0.9,
            xtol: 1e-16,
            stpmin: 1e-20,
            stpmax: 1e20,
            termination: Termination::Traditional { eps: 1e-5 },
            min_iterations: 0,
            max_iterations: None,
            max_calls: None,
            ignore_step_at_lower_bound: false,
        }
    }
}

/// A line-search failure that scitbx raises (and its callers do not ignore), or an
/// error from the function itself.
#[derive(Debug, Clone, PartialEq)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

/// Why the minimisation stopped.
#[derive(Debug, Clone, PartialEq)]
pub enum StopReason {
    /// The per-step callback reported convergence (DIALS' `callback_after_step`).
    Callback,
    /// `||g|| ≤ eps · max(1, ||x||)` (`traditional_convergence_test`).
    Traditional,
    /// A plateau in `f` (`drop_convergence_test`).
    Drop,
    /// The completed-step count reached `max_iterations`.
    MaxIterations,
    /// The function-call count passed `max_calls`.
    MaxCalls,
    /// A line-search failure scitbx surfaced (and the caller did not raise).
    LineSearch(String),
    /// The starting gradient is zero and no post-step test stopped the run
    /// (the traditional test passes at a zero gradient, so only with the drop
    /// test or `min_iterations` > 0).
    ZeroGradient,
}

/// The fitted point, the stop reason, and the work actually done.
#[derive(Debug, Clone)]
pub struct Outcome {
    pub x: Vec<f64>,
    pub stop: StopReason,
    /// Completed steps; the failing step (if any) is not counted.
    pub iterations: usize,
    /// `fg` evaluations, including the initial one.
    pub function_calls: usize,
}

const FTOL: f64 = 1e-4;
const NOT_DESCENT: &str = "The search direction is not a descent direction.";

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn traditional(x: &[f64], g: &[f64], eps: f64) -> bool {
    dot(g, g).sqrt() <= eps * dot(x, x).sqrt().max(1.0)
}

/// `drop_convergence_test`.
struct DropTest {
    n: usize,
    eps: f64,
    coeff: f64,
    y: Vec<f64>,
    max_drop: f64,
    max_f: f64,
}

impl DropTest {
    fn check(&mut self, f: f64) -> bool {
        if let Some(&last) = self.y.last() {
            self.max_drop = self.max_drop.max(last - f);
        }
        self.max_f = self.max_f.max(f.abs());
        self.y.push(f);
        if self.y.len() < self.n {
            return false;
        }
        if self.max_f == 0.0 {
            return true;
        }
        let k = self.y.len();
        let xs: Vec<f64> = (k - self.n + 1..=k).map(|v| v as f64).collect();
        let ys: Vec<f64> = self.y[k - self.n..]
            .iter()
            .map(|v| v / self.max_f)
            .collect();
        let (mx, my) = (
            xs.iter().sum::<f64>() / self.n as f64,
            ys.iter().sum::<f64>() / self.n as f64,
        );
        let sxy: f64 = xs.iter().zip(&ys).map(|(x, y)| (x - mx) * (y - my)).sum();
        let sxx: f64 = xs.iter().map(|x| (x - mx).powi(2)).sum();
        let slope = sxy / sxx;
        let tol = self.max_drop * self.eps * (k as f64).powf(self.coeff);
        -slope * self.max_f <= tol
    }
}

enum Failure {
    Rounding,
    LowerBound,
    Other(String),
}

/// The best point seen over all evaluations (`x_min`, restored on an error),
/// and the last gradient evaluated (scitbx's `g` when it filters an error).
struct Tracker<F> {
    fg: F,
    f_min: f64,
    x_min: Vec<f64>,
    g_last: Vec<f64>,
}

impl<F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), Error>> Tracker<F> {
    fn eval(&mut self, x: &[f64]) -> Result<(f64, Vec<f64>), Error> {
        let (f, g) = (self.fg)(x)?;
        if f < self.f_min {
            self.f_min = f;
            self.x_min = x.to_vec();
        }
        self.g_last.clone_from(&g);
        Ok((f, g))
    }
}

/// `mcstep`: a safeguarded step, updating the interval of uncertainty.
#[allow(clippy::too_many_arguments)]
fn mcstep(
    stx: &mut f64,
    fx: &mut f64,
    dx: &mut f64,
    sty: &mut f64,
    fy: &mut f64,
    dy: &mut f64,
    stp: &mut f64,
    fp: f64,
    dp: f64,
    brackt: &mut bool,
    stpmin: f64,
    stpmax: f64,
) -> i32 {
    if (*brackt && (*stp <= stx.min(*sty) || *stp >= stx.max(*sty)))
        || *dx * (*stp - *stx) >= 0.0
        || stpmax < stpmin
    {
        return 0;
    }
    let max3 = |a: f64, b: f64, c: f64| a.max(b).max(c);
    let sgnd = dp * (*dx / dx.abs());
    let (info, bound, stpf);
    if fp > *fx {
        info = 1;
        bound = true;
        let theta = 3.0 * (*fx - fp) / (*stp - *stx) + *dx + dp;
        let s = max3(theta.abs(), dx.abs(), dp.abs());
        let mut gamma = s * ((theta / s).powi(2) - (*dx / s) * (dp / s)).sqrt();
        if *stp < *stx {
            gamma = -gamma;
        }
        let p = (gamma - *dx) + theta;
        let q = ((gamma - *dx) + gamma) + dp;
        let r = p / q;
        let stpc = *stx + r * (*stp - *stx);
        let stpq = *stx + ((*dx / ((*fx - fp) / (*stp - *stx) + *dx)) / 2.0) * (*stp - *stx);
        stpf = if (stpc - *stx).abs() < (stpq - *stx).abs() {
            stpc
        } else {
            stpc + (stpq - stpc) / 2.0
        };
        *brackt = true;
    } else if sgnd < 0.0 {
        info = 2;
        bound = false;
        let theta = 3.0 * (*fx - fp) / (*stp - *stx) + *dx + dp;
        let s = max3(theta.abs(), dx.abs(), dp.abs());
        let mut gamma = s * ((theta / s).powi(2) - (*dx / s) * (dp / s)).sqrt();
        if *stp > *stx {
            gamma = -gamma;
        }
        let p = (gamma - dp) + theta;
        let q = ((gamma - dp) + gamma) + *dx;
        let r = p / q;
        let stpc = *stp + r * (*stx - *stp);
        let stpq = *stp + (dp / (dp - *dx)) * (*stx - *stp);
        stpf = if (stpc - *stp).abs() > (stpq - *stp).abs() {
            stpc
        } else {
            stpq
        };
        *brackt = true;
    } else if dp.abs() < dx.abs() {
        info = 3;
        bound = true;
        let theta = 3.0 * (*fx - fp) / (*stp - *stx) + *dx + dp;
        let s = max3(theta.abs(), dx.abs(), dp.abs());
        let mut gamma = s * 0f64.max((theta / s).powi(2) - (*dx / s) * (dp / s)).sqrt();
        if *stp > *stx {
            gamma = -gamma;
        }
        let p = (gamma - dp) + theta;
        let q = (gamma + (*dx - dp)) + gamma;
        let r = p / q;
        let stpc = if r < 0.0 && gamma != 0.0 {
            *stp + r * (*stx - *stp)
        } else if *stp > *stx {
            stpmax
        } else {
            stpmin
        };
        let stpq = *stp + (dp / (dp - *dx)) * (*stx - *stp);
        stpf = if *brackt {
            if (*stp - stpc).abs() < (*stp - stpq).abs() {
                stpc
            } else {
                stpq
            }
        } else if (*stp - stpc).abs() > (*stp - stpq).abs() {
            stpc
        } else {
            stpq
        };
    } else {
        info = 4;
        bound = false;
        stpf = if *brackt {
            let theta = 3.0 * (fp - *fy) / (*sty - *stp) + *dy + dp;
            let s = max3(theta.abs(), dy.abs(), dp.abs());
            let mut gamma = s * ((theta / s).powi(2) - (*dy / s) * (dp / s)).sqrt();
            if *stp > *sty {
                gamma = -gamma;
            }
            let p = (gamma - dp) + theta;
            let q = ((gamma - dp) + gamma) + *dy;
            let r = p / q;
            *stp + r * (*sty - *stp)
        } else if *stp > *stx {
            stpmax
        } else {
            stpmin
        };
    }
    if fp > *fx {
        *sty = *stp;
        *fy = fp;
        *dy = dp;
    } else {
        if sgnd < 0.0 {
            *sty = *stx;
            *fy = *fx;
            *dy = *dx;
        }
        *stx = *stp;
        *fx = fp;
        *dx = dp;
    }
    let mut new = stpf.min(stpmax).max(stpmin);
    if *brackt && bound {
        new = if *sty > *stx {
            (*stx + 0.66 * (*sty - *stx)).min(new)
        } else {
            (*stx + 0.66 * (*sty - *stx)).max(new)
        };
    }
    *stp = new;
    info
}

/// The line search result: the new point, its `f` and `g`, the step and evaluations.
type LineResult = (Vec<f64>, f64, Vec<f64>, f64, usize);

/// `mcsrch`: a step along `s` from `x0` satisfying the sufficient decrease and
/// curvature conditions.
#[allow(clippy::too_many_arguments)]
fn mcsrch<F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), Error>>(
    t: &mut Tracker<F>,
    x0: &[f64],
    f0: f64,
    g0: &[f64],
    s: &[f64],
    mut stp: f64,
    cfg: &Settings,
) -> Result<Result<LineResult, Failure>, Error> {
    let dginit = dot(g0, s);
    if dginit >= 0.0 {
        return Ok(Err(Failure::Other(NOT_DESCENT.into())));
    }
    let (mut brackt, mut stage1, mut nfev, mut infoc) = (false, true, 0usize, 1);
    let finit = f0;
    let dgtest = FTOL * dginit;
    let mut width = cfg.stpmax - cfg.stpmin;
    let mut width1 = 2.0 * width;
    let (mut stx, mut fx, mut dgx) = (0.0f64, finit, dginit);
    let (mut sty, mut fy, mut dgy) = (0.0f64, finit, dginit);
    loop {
        let (stmin, stmax) = if brackt {
            (stx.min(sty), stx.max(sty))
        } else {
            (stx, stp + 4.0 * (stp - stx))
        };
        stp = stp.max(cfg.stpmin).min(cfg.stpmax);
        if (brackt && (stp <= stmin || stp >= stmax))
            || nfev + 1 >= cfg.maxfev
            || infoc == 0
            || (brackt && stmax - stmin <= cfg.xtol * stmax)
        {
            stp = stx;
        }
        let x: Vec<f64> = x0.iter().zip(s).map(|(a, b)| a + stp * b).collect();
        let (f, g) = t.eval(&x)?;
        nfev += 1;
        let dg = dot(&g, s);
        let ftest1 = finit + stp * dgtest;
        if (brackt && (stp <= stmin || stp >= stmax)) || infoc == 0 {
            return Ok(Err(Failure::Rounding));
        }
        if stp == cfg.stpmax && f <= ftest1 && dg <= dgtest {
            return Ok(Err(Failure::Other("step at the upper bound".into())));
        }
        if stp == cfg.stpmin && (f > ftest1 || dg >= dgtest) {
            return Ok(Err(Failure::LowerBound));
        }
        if nfev >= cfg.maxfev {
            return Ok(Err(Failure::Other("maxfev reached".into())));
        }
        if brackt && stmax - stmin <= cfg.xtol * stmax {
            return Ok(Err(Failure::Other("interval below xtol".into())));
        }
        if f <= ftest1 && dg.abs() <= cfg.gtol * (-dginit) {
            return Ok(Ok((x, f, g, stp, nfev)));
        }
        if stage1 && f <= ftest1 && dg >= FTOL.min(cfg.gtol) * dginit {
            stage1 = false;
        }
        if stage1 && f <= fx && f > ftest1 {
            let fm = f - stp * dgtest;
            let mut fxm = fx - stx * dgtest;
            let mut fym = fy - sty * dgtest;
            let dgm = dg - dgtest;
            let mut dgxm = dgx - dgtest;
            let mut dgym = dgy - dgtest;
            infoc = mcstep(
                &mut stx,
                &mut fxm,
                &mut dgxm,
                &mut sty,
                &mut fym,
                &mut dgym,
                &mut stp,
                fm,
                dgm,
                &mut brackt,
                stmin,
                stmax,
            );
            fx = fxm + stx * dgtest;
            fy = fym + sty * dgtest;
            dgx = dgxm + dgtest;
            dgy = dgym + dgtest;
        } else {
            infoc = mcstep(
                &mut stx,
                &mut fx,
                &mut dgx,
                &mut sty,
                &mut fy,
                &mut dgy,
                &mut stp,
                f,
                dg,
                &mut brackt,
                stmin,
                stmax,
            );
        }
        if brackt {
            if (sty - stx).abs() >= 0.66 * width1 {
                stp = stx + 0.5 * (sty - stx);
            }
            width1 = width;
            width = (sty - stx).abs();
        }
    }
}

/// scitbx's `exception_handling_parameters.filter` with its defaults, which
/// every `scitbx.lbfgs.run` caller in DIALS and rstbx uses: a line-search
/// failure either stops the run at the best point seen or is an error. `g` is
/// the last gradient evaluated, a line-search trial point's after a step at
/// the lower bound, not the best point's.
/// Rounding errors always stop. A step at the lower bound, or a search
/// direction that is not a descent direction, stops if the traditional test
/// (eps 1e-5) passes at the best point; the lower bound also stops when
/// `ignore_step_at_lower_bound` is set. Everything else is an error.
fn classify(
    failure: Failure,
    x_min: &[f64],
    g: &[f64],
    cfg: &Settings,
) -> Result<StopReason, Error> {
    const LOWER_BOUND: &str = "The step is at the lower bound stpmin()";
    Ok(match failure {
        Failure::Rounding => {
            StopReason::LineSearch("Rounding errors prevent further progress.".into())
        }
        Failure::LowerBound if traditional(x_min, g, 1e-5) || cfg.ignore_step_at_lower_bound => {
            StopReason::LineSearch(LOWER_BOUND.into())
        }
        Failure::LowerBound => {
            return Err(Error("line search: step at the lower bound".into()));
        }
        Failure::Other(m) if m.contains(NOT_DESCENT) && traditional(x_min, g, 1e-5) => {
            StopReason::LineSearch(NOT_DESCENT.into())
        }
        Failure::Other(m) => return Err(Error(format!("line search: {m}"))),
    })
}

/// scitbx's post-step tests, in `run_c_plus_plus` order: the callback, then
/// the traditional or drop test, then `max_iterations`, then `max_calls`.
#[allow(clippy::too_many_arguments)]
fn post_step<C: FnMut(&[f64], f64, &[f64]) -> bool>(
    x: &[f64],
    f: f64,
    g: &[f64],
    iter: usize,
    nfun: usize,
    cfg: &Settings,
    drop: &mut Option<DropTest>,
    on_step: &mut C,
) -> Option<StopReason> {
    if on_step(x, f, g) {
        return Some(StopReason::Callback);
    }
    let converged = match (drop, cfg.termination) {
        (_, Termination::Traditional { eps }) => {
            iter >= cfg.min_iterations && traditional(x, g, eps)
        }
        (Some(d), _) => d.check(f),
        (None, _) => false,
    };
    if converged {
        return Some(match cfg.termination {
            Termination::Traditional { .. } => StopReason::Traditional,
            Termination::Drop { .. } => StopReason::Drop,
        });
    }
    if cfg.max_iterations.is_some_and(|m| iter >= m) {
        return Some(StopReason::MaxIterations);
    }
    if cfg.max_calls.is_some_and(|m| nfun > m) {
        return Some(StopReason::MaxCalls);
    }
    None
}

/// Minimise from `x0`; `fg` returns `f` and its gradient. After each completed step
/// `on_step(x, f, g)` is called with the accepted point, exactly where scitbx's
/// `run_c_plus_plus` fires `callback_after_step`; returning `true` stops the run. On
/// a line-search failure scitbx surfaces, the result is the best `x` seen and the
/// `LineSearch` reason.
pub fn minimise<F, C>(x0: &[f64], fg: F, cfg: &Settings, mut on_step: C) -> Result<Outcome, Error>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), Error>,
    C: FnMut(&[f64], f64, &[f64]) -> bool,
{
    let n = x0.len();
    let mut t = Tracker {
        fg,
        f_min: f64::INFINITY,
        x_min: x0.to_vec(),
        g_last: Vec::new(),
    };
    let mut x = x0.to_vec();
    let (mut f, mut g) = t.eval(&x)?;
    let mut drop = match cfg.termination {
        Termination::Drop {
            n_test_points,
            max_drop_eps,
            iteration_coefficient,
        } => {
            let mut d = DropTest {
                n: n_test_points.max(cfg.min_iterations),
                eps: max_drop_eps,
                coeff: iteration_coefficient,
                y: Vec::new(),
                max_drop: 0.0,
                max_f: 0.0,
            };
            d.check(f);
            Some(d)
        }
        Termination::Traditional { .. } => None,
    };
    let gnorm = dot(&g, &g).sqrt();
    if gnorm == 0.0 {
        // scitbx's `minimizer.run` returns false here without raising, so
        // `run_c_plus_plus` goes on to the post-step hooks at iteration 0: the
        // callback, then the convergence tests. If none stops it, the next
        // `run` returns false again and the loop ends.
        let stop = post_step(&x, f, &g, 0, 1, cfg, &mut drop, &mut on_step)
            .unwrap_or(StopReason::ZeroGradient);
        return Ok(Outcome {
            x,
            stop,
            iterations: 0,
            function_calls: 1,
        });
    }
    let stp1 = 1.0 / gnorm;
    let mut pairs: std::collections::VecDeque<(Vec<f64>, Vec<f64>)> = Default::default();
    let (mut iter, mut nfun) = (0usize, 1usize);
    loop {
        iter += 1;
        // Search direction: the two-loop recursion with H₀ = (y·s)/(y·y) of the latest pair.
        let mut d: Vec<f64> = g.iter().map(|v| -v).collect();
        if let Some((s_l, y_l)) = pairs.back() {
            let h0 = dot(y_l, s_l) / dot(y_l, y_l);
            let mut alpha = Vec::with_capacity(pairs.len());
            for (s, y) in pairs.iter().rev() {
                let a = dot(s, &d) / dot(y, s);
                for i in 0..n {
                    d[i] -= a * y[i];
                }
                alpha.push(a);
            }
            for v in &mut d {
                *v *= h0;
            }
            for ((s, y), a) in pairs.iter().zip(alpha.iter().rev()) {
                let beta = dot(y, &d) / dot(y, s);
                for i in 0..n {
                    d[i] += (a - beta) * s[i];
                }
            }
        }
        let stp = if iter == 1 { stp1 } else { 1.0 };
        match mcsrch(&mut t, &x, f, &g, &d, stp, cfg)? {
            Ok((xn, fnew, gn, stp, nfev)) => {
                nfun += nfev;
                let s: Vec<f64> = d.iter().map(|v| stp * v).collect();
                let y: Vec<f64> = gn.iter().zip(&g).map(|(a, b)| a - b).collect();
                if pairs.len() == cfg.m {
                    pairs.pop_front();
                }
                pairs.push_back((s, y));
                (x, f, g) = (xn, fnew, gn);
            }
            Err(failure) => {
                let x_min = t.x_min.clone();
                let stop = classify(failure, &x_min, &t.g_last, cfg)?;
                return Ok(Outcome {
                    x: x_min,
                    stop,
                    iterations: iter.saturating_sub(1),
                    function_calls: nfun,
                });
            }
        }
        if let Some(stop) = post_step(&x, f, &g, iter, nfun, cfg, &mut drop, &mut on_step) {
            return Ok(Outcome {
                x,
                stop,
                iterations: iter,
                function_calls: nfun,
            });
        }
    }
}

/// Minimise from `x0`; `fg` returns `f` and its gradient. Returns the final `x`, or on
/// a line-search failure scitbx ignores, the best `x` seen.
pub fn minimize<F>(x0: &[f64], fg: F, cfg: &Settings) -> Result<Vec<f64>, Error>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), Error>,
{
    minimise(x0, fg, cfg, |_, _, _| false).map(|o| o.x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rosenbrock() {
        let fg = |x: &[f64]| {
            let (a, b) = (x[0], x[1]);
            let f = (1.0 - a).powi(2) + 100.0 * (b - a * a).powi(2);
            let g = vec![
                -2.0 * (1.0 - a) - 400.0 * a * (b - a * a),
                200.0 * (b - a * a),
            ];
            Ok((f, g))
        };
        let x = minimize(&[-1.2, 1.0], fg, &Settings::default()).unwrap();
        assert!(
            (x[0] - 1.0).abs() < 1e-4 && (x[1] - 1.0).abs() < 1e-4,
            "{x:?}"
        );
    }

    #[test]
    fn callback_sees_the_accepted_point_and_can_stop() {
        let fg = |x: &[f64]| Ok((x[0] * x[0], vec![2.0 * x[0]]));
        let mut calls = 0usize;
        let o = minimise(&[2.0], fg, &Settings::default(), |x, f, g| {
            calls += 1;
            // The accepted point of the first step, not the starting point.
            assert!(x[0].abs() < 2.0);
            assert!(f < 4.0);
            assert_eq!(g[0], 2.0 * x[0]);
            true
        })
        .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(o.stop, StopReason::Callback);
        assert_eq!(o.iterations, 1);
        assert!(o.x[0].abs() < 2.0);
    }

    #[test]
    fn zero_starting_gradient_runs_the_post_step_tests() {
        // As scitbx: no line-search error; the callback sees the start point,
        // then the traditional test stops the run.
        let fg = |x: &[f64]| Ok(((x[0] - 1.0).powi(2), vec![2.0 * (x[0] - 1.0)]));
        let mut seen = Vec::new();
        let o = minimise(&[1.0], fg, &Settings::default(), |x, f, _| {
            seen.push((x[0], f));
            false
        })
        .unwrap();
        assert_eq!(seen, [(1.0, 0.0)]);
        assert_eq!(o.stop, StopReason::Traditional);
        assert_eq!((o.x, o.iterations, o.function_calls), (vec![1.0], 0, 1));

        let cfg = Settings {
            min_iterations: 1,
            ..Settings::default()
        };
        let o = minimise(&[1.0], fg, &cfg, |_, _, _| false).unwrap();
        assert_eq!(o.stop, StopReason::ZeroGradient);
        let o = minimise(&[1.0], fg, &cfg, |_, _, _| true).unwrap();
        assert_eq!(o.stop, StopReason::Callback);
    }

    #[test]
    fn line_search_failures_follow_the_scitbx_filter() {
        let cfg = Settings::default();
        let converged = ([10.0], [1e-5]);
        let not_converged = ([10.0], [1e-3]);
        let descent = || Failure::Other(NOT_DESCENT.into());
        assert_eq!(
            classify(descent(), &converged.0, &converged.1, &cfg),
            Ok(StopReason::LineSearch(NOT_DESCENT.into()))
        );
        assert!(classify(descent(), &not_converged.0, &not_converged.1, &cfg).is_err());
        assert!(
            classify(
                Failure::LowerBound,
                &not_converged.0,
                &not_converged.1,
                &cfg
            )
            .is_err()
        );
        let ignoring = Settings {
            ignore_step_at_lower_bound: true,
            ..Settings::default()
        };
        assert!(
            classify(
                Failure::LowerBound,
                &not_converged.0,
                &not_converged.1,
                &ignoring
            )
            .is_ok()
        );
        assert!(classify(Failure::Rounding, &not_converged.0, &not_converged.1, &cfg).is_ok());
        let other = Failure::Other("Number of function evaluations has reached maxfev().".into());
        assert!(classify(other, &converged.0, &converged.1, &cfg).is_err());
    }
}
