//! The DIALS scaling refinery: an L-BFGS run with the DIALS
//! `scaling_refiner` journal and stopping rules (packet 4b).
//!
//! DIALS runs its LBFGS with the default settings (`m = 5`, `maxfev = 20`,
//! `gtol = 0.9`, `xtol = 1e-16`, traditional test at `1e-5`) and a
//! `callback_after_step` that, after every completed step, appends a journal
//! row — the fit-table size, the rmsd `sqrt(f/n)`, the objective `f` and the
//! parameter vector at the accepted point — and stops when the relative rmsd
//! change between the two newest rows is below `rmsd_tolerance` (0.0001). The
//! stop reason is the callback message followed by the scitbx stop line.

use quicken_index::lbfgs::{self, Settings, StopReason};

use super::objective::{FixedIhObjective, KbObjective};

/// An objective the refinery minimises: its fit-table size (for the rmsd) and
/// its value and gradient at a parameter vector.
pub trait Objective {
    fn n_rows(&self) -> usize;
    fn evaluate(&mut self, x: &[f64]) -> (f64, Vec<f64>);
}

impl Objective for KbObjective {
    fn n_rows(&self) -> usize {
        self.n_rows
    }
    fn evaluate(&mut self, x: &[f64]) -> (f64, Vec<f64>) {
        KbObjective::evaluate(self, x)
    }
}

impl Objective for FixedIhObjective {
    fn n_rows(&self) -> usize {
        self.n_rows()
    }
    fn evaluate(&mut self, x: &[f64]) -> (f64, Vec<f64>) {
        FixedIhObjective::evaluate(self, x)
    }
}

/// The DIALS `rmsd_tolerance` default.
pub const RMSD_TOLERANCE: f64 = 0.0001;

/// The DIALS `RMSD_CONVERGED` message.
pub const RMSD_CONVERGED: &str = "RMSD no longer decreasing";

/// One row of the DIALS refinery journal, appended after each completed step.
#[derive(Debug, Clone)]
pub struct JournalRow {
    pub num_reflections: usize,
    pub rmsd: f64,
    pub objective: f64,
    pub parameter_vector: Vec<f64>,
}

/// A refinery run: the fitted vector, the journal, and the DIALS stop reason.
#[derive(Debug, Clone)]
pub struct Refinement {
    pub x: Vec<f64>,
    pub journal: Vec<JournalRow>,
    pub reason: String,
    /// Completed steps (the journal length).
    pub iterations: usize,
    /// `fg` evaluations, including the initial one.
    pub function_calls: usize,
}

/// Refine a KB model with the DIALS stopping rules.
pub fn refine(
    obj: &mut impl Objective,
    x0: &[f64],
    rmsd_tolerance: f64,
) -> Result<Refinement, lbfgs::Error> {
    let n = obj.n_rows();
    let mut journal: Vec<JournalRow> = Vec::new();
    let mut fg = |x: &[f64]| -> Result<(f64, Vec<f64>), lbfgs::Error> { Ok(obj.evaluate(x)) };
    // The DIALS `callback_after_step`: journal the accepted point, then
    // `test_rmsd_convergence` on the two newest rows.
    let mut on_step = |x: &[f64], f: f64, _g: &[f64]| -> bool {
        let rmsd = (f / n as f64).sqrt();
        journal.push(JournalRow {
            num_reflections: n,
            rmsd,
            objective: f,
            parameter_vector: x.to_vec(),
        });
        let r1 = journal.last().unwrap();
        if journal.len() < 2 {
            return false;
        }
        let r2 = &journal[journal.len() - 2];
        if r2.rmsd > 0.0 {
            ((r2.rmsd - r1.rmsd) / r2.rmsd).abs() < rmsd_tolerance
        } else {
            true
        }
    };
    let outcome = lbfgs::minimise(x0, &mut fg, &Settings::default(), &mut on_step)?;
    let reason = match &outcome.stop {
        StopReason::Callback => {
            format!("{RMSD_CONVERGED}\nlbfgs minimizer stop: callback_after_step is True")
        }
        StopReason::Traditional => "lbfgs minimizer stop: traditional_convergence_test".into(),
        StopReason::Drop => "lbfgs minimizer stop: drop_convergence_test".into(),
        StopReason::MaxIterations => "lbfgs minimizer stop: max_iterations".into(),
        StopReason::MaxCalls => "lbfgs minimizer stop: max_calls".into(),
        StopReason::LineSearch(m) => m.clone(),
        StopReason::ZeroGradient => "lbfgs minimizer stop: zero gradient".into(),
    };
    let iterations = journal.len();
    Ok(Refinement {
        x: outcome.x,
        journal,
        reason,
        iterations,
        function_calls: outcome.function_calls,
    })
}
