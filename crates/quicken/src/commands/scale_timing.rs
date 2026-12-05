//! The timing report of `quicken scale` (PLAN M7): per-stage wall time, peak RSS and
//! machine/build details, so a run can be compared against the reference DIALS logs
//! (`run-1.time` + `run-1/scale.log` in the parity bundle). Written when
//! `output.timing` is set (empty = no report); see `quicken scale --help`. Its JSON
//! Schema ([`crate::schemas`]) is generated from these types.

use schemars::JsonSchema;
use serde::Serialize;
use std::time::Instant;

use super::machine::{Build, Machine};

pub const SCHEMA_ID: &str = crate::schemas::schema_id!("scale", "timing", "1");

/// `schema`: bump on an incompatible change (and the schema file's name).
pub const SCHEMA_VERSION: u32 = 1;

/// One `quicken scale` run: the machine, build and data, then the wall time and
/// peak RSS, then the per-stage breakdown.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[schemars(title = "quicken scale timing")]
pub struct Results {
    /// The `$id` of this file's JSON Schema.
    #[serde(rename = "$schema")]
    #[schemars(extend("const" = SCHEMA_ID))]
    pub schema_id: &'static str,
    /// The layout version, bumped on an incompatible change.
    #[schemars(extend("const" = SCHEMA_VERSION))]
    pub schema: u32,
    /// UTC, ISO 8601.
    pub timestamp: String,
    /// `quicken` (the DIALS side is written by the reference harness).
    pub command: &'static str,
    /// A description of the input (the pairs' paths).
    pub source: String,
    pub machine: Machine,
    pub build: Build,
    /// The SIMD level used.
    pub simd: String,
    pub data: Data,
    /// Total wall time from command start to the end of the output write.
    pub wall_seconds: f64,
    /// Peak RSS of the run (Linux only; null elsewhere).
    pub peak_rss_mb: Option<f64>,
    /// Per-stage wall times, in run order. Each stage's time is the elapsed time
    /// since the previous boundary.
    pub stages: Vec<Stage>,
}

#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct Data {
    pub n_input_pairs: usize,
    pub n_datasets: usize,
    pub n_observations: usize,
}

#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct Stage {
    pub name: String,
    pub seconds: f64,
}

/// Per-stage wall-time accumulator. A stage records the time since the previous
/// boundary; the final boundary is `finish` (the whole-run wall time, measured by
/// the caller). Disabled by passing it an empty file — every call is a no-op then.
#[derive(Debug)]
pub struct Tally {
    enabled: bool,
    stages: Vec<Stage>,
    current: Instant,
}

impl Tally {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            stages: Vec::new(),
            current: Instant::now(),
        }
    }

    /// Records the elapsed time since the previous boundary under `name` (the
    /// stage that just completed).
    pub fn stage(&mut self, name: &str) {
        if !self.enabled {
            return;
        }
        let now = Instant::now();
        self.stages.push(Stage {
            name: name.into(),
            seconds: now.duration_since(self.current).as_secs_f64(),
        });
        self.current = now;
    }

    /// The recorded stages, in run order.
    pub fn stages(&self) -> Vec<Stage> {
        self.stages.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::Tally;

    #[test]
    fn stages_accumulate_in_order() {
        let mut t = Tally::new(true);
        t.stage("load");
        t.stage("prepare");
        let stages = t.stages();
        assert_eq!(stages.len(), 2);
        assert_eq!(stages[0].name, "load");
        assert_eq!(stages[1].name, "prepare");
        assert!(stages.iter().all(|s| s.seconds >= 0.0));
    }

    #[test]
    fn disabled_tally_is_a_no_op() {
        let mut t = Tally::new(false);
        t.stage("load");
        t.stage("prepare");
        assert!(t.stages().is_empty());
    }
}
