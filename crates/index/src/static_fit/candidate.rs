//! In-memory bridge for the DIALS rotation-indexing candidate evaluator.
use super::{Model, NAMES, Observation, SLOTS, fit, metric_basis};
use crate::{
    crystal::Crystal,
    detector::Panel,
    linalg::{M3, V3, normalize},
};
use serde::Deserialize;
use std::ffi::{CStr, c_char};

#[derive(Deserialize)]
struct Candidate {
    a: M3,
    hall: String,
    origin: V3,
    fast: V3,
    slow: V3,
    pixel_size: [f64; 2],
    image_size: [usize; 2],
    beam: V3,
    polarization_normal: V3,
    axis: V3,
    fixed: M3,
    setting: M3,
    free: Vec<String>,
    cutoff: V3,
}

impl Candidate {
    fn fit(self, rows: &[[f64; 10]]) -> Option<V3> {
        let metric = metric_basis(&self.hall).ok()?;
        let mut columns = [None; SLOTS];
        for (i, name) in self.free.iter().enumerate() {
            let slot = NAMES.iter().enumerate().position(|(k, &suffix)| {
                let prefix = match k {
                    0..3 => "Beam1",
                    3..9 => "Detector1",
                    11..20 => "Crystal1",
                    _ => return false,
                };
                name.strip_prefix(prefix) == Some(suffix)
            })?;
            if columns[slot].replace(i).is_some() {
                return None;
            }
        }
        // The DIALS independent metric coordinates can use a different basis.
        // A complete set of free coordinates spans the same symmetry subspace.
        let cell = columns[14..].iter().flatten().count();
        if cell != 0
            && (cell != metric.len() || columns[14 + metric.len()..].iter().any(Option::is_some))
        {
            return None;
        }
        let model = Model {
            crystal: Crystal::from_a_matrix(&self.a)?,
            metric,
            panel: Panel::new(
                self.origin,
                self.fast,
                self.slow,
                self.pixel_size,
                self.image_size,
                None,
            )
            .ok()?,
            beam: self.beam,
            polarization_normal: self.polarization_normal,
            axis: Some(normalize(self.axis)),
            fixed: self.fixed,
            setting: self.setting,
            columns,
            varying: Vec::new(),
        };
        let observations = rows
            .iter()
            .map(|r| Observation {
                model: 0,
                hkl: [r[0] as i32, r[1] as i32, r[2] as i32],
                mm: [r[3], r[4], r[5]],
                weights: [r[6], r[7], r[8]],
                entering: r[9] != 0.,
            })
            .collect::<Vec<_>>();
        // DIALS may fork workers between evaluations. Keep Rayon threads
        // scoped to this call and let DIALS parallelise across candidates.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .ok()?;
        let fit = pool
            .install(|| fit(&[model], &observations, self.free.len(), 4, self.cutoff))
            .ok()?;
        fit.history.last().copied()
    }
}

/// Fit a prepared rotation candidate. Returns false if DIALS should fit it.
///
/// # Safety
/// `model` points to a NUL-terminated JSON string, `rows` to `len` observations
/// of ten doubles each, and `rmsds` to three exclusive writable doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn quicken_rotation_candidate_v1(
    model: *const c_char,
    len: usize,
    rows: *const [f64; 10],
    rmsds: *mut V3,
) -> bool {
    let model = unsafe { CStr::from_ptr(model) };
    let rows = unsafe { std::slice::from_raw_parts(rows, len) };
    match serde_json::from_slice::<Candidate>(model.to_bytes())
        .ok()
        .and_then(|model| model.fit(rows))
    {
        Some(result) => {
            unsafe { rmsds.write(result) };
            true
        }
        None => false,
    }
}
