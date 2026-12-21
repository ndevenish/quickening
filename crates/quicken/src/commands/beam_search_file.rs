//! The `output.json` report of `search_beam_position` (docs/quicken-beam-search-plan.md
//! §2.4). Its JSON Schema ([`crate::schemas`]) is generated from these types; their doc
//! comments are its descriptions.

use schemars::JsonSchema;
use serde::Serialize;

/// The schema's `$id`.
pub const SCHEMA_ID: &str = crate::schemas::schema_id!("search_beam_position", "output", "1");

/// The schema version, written into the file.
pub const SCHEMA_VERSION: u32 = 1;

/// The beam-centre search of every sweep.
#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct SearchFile {
    /// The `$id` of this file's schema.
    #[serde(rename = "$schema")]
    pub schema: String,
    pub schema_version: u32,
    pub quicken_version: String,
    /// The worst of the sweeps' confidences.
    pub confidence: Confidence,
    pub sweeps: Vec<SweepSearch>,
    pub seconds: f64,
}

/// How well the chosen centre is supported.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    /// Full indexing from the header passed an independent check.
    HeaderVerified,
    /// Candidates from two or more independent sources (the header and its error
    /// variants; point symmetry; the grid; Sauter–Poon) refine to the chosen centre.
    Agreed,
    /// The chosen centre passes, from one source only.
    Single,
    /// Narrow sweep with acceptable indexing but no independent evidence.
    Unverified,
    /// No candidate passes: the header is kept.
    Failed,
}

/// Where a candidate centre comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    /// The imported centre.
    Header,
    /// The header with fast and slow swapped.
    Swapped,
    /// The header mirrored about the detector's centre line along fast.
    MirroredFast,
    /// The header mirrored about the detector's centre line along slow.
    MirroredSlow,
    /// The header mirrored about the detector's centre.
    MirroredBoth,
    /// The detector's midpoint.
    Midpoint,
    /// The header as if the centre in pixels had been recorded where millimetres
    /// belong.
    PixelsAsMm,
    /// The header as if the centre in millimetres had been recorded where pixels
    /// belong.
    MmAsPixels,
    /// A point-symmetry maximum of the strong spots.
    PointSymmetry,
    /// Local Sauter–Poon origin search using directional FFT phases.
    SauterPoon,
    /// A point of the wide grid.
    Grid,
}

impl Source {
    /// The independent source family: the header and its error variants; point
    /// symmetry; the grid; Sauter–Poon.
    pub fn family(self) -> u8 {
        match self {
            Source::PointSymmetry => 1,
            Source::Grid => 2,
            Source::SauterPoon => 3,
            _ => 0,
        }
    }
}

/// One sweep's search.
#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct SweepSearch {
    /// The experiment's index in the input.
    pub experiment: usize,
    /// The imported centre, absolute (fast, slow) px.
    pub header_px: [f64; 2],
    /// Strong spots in the sweep, and how many each candidate indexed.
    pub spots: usize,
    pub spots_indexed_per_candidate: usize,
    /// The point-symmetry estimates, best first; empty when declined.
    pub point_symmetry: Vec<PointSymmetryEstimate>,
    /// Why point symmetry gave no estimate, if it did not.
    pub point_symmetry_declined: Option<String>,
    /// Full indexing from the header, before any fallback search.
    pub header_trial: Candidate,
    pub header_friedel: Check,
    /// Local phase peaks from disjoint halves of the spots, empty if skipped or unavailable.
    pub sauter_poon: Vec<PhasePeak>,
    /// Split directional FFT peaks and rotation residual verified the narrow-sweep fit.
    pub verified_by_sauter_poon: bool,
    /// Every fallback candidate checked, in the order checked.
    pub candidates: Vec<Candidate>,
    /// The chosen candidate's index in `candidates`; null without a fallback selection.
    pub chosen: Option<usize>,
    /// The centre written: the chosen candidate's refined centre, or the header.
    pub centre_px: [f64; 2],
    pub confidence: Confidence,
    /// The sources whose candidates refine to the chosen centre.
    pub converged_sources: Vec<Source>,
    /// The chosen centre against the point-symmetry estimate.
    pub point_symmetry_check: Check,
    /// The chosen indexing against its ±1 offsets in Friedel-pair correlation.
    pub friedel_check: Check,
}

/// Sauter–Poon local maximum from one half of the spots.
#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct PhasePeak {
    pub centre_px: [f64; 2],
    /// Sum of cosines of the phases at reciprocal zero.
    pub score: f64,
    /// Number of directional FFT peaks contributing to the score.
    pub directions: usize,
}

/// A point-symmetry estimate.
#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct PointSymmetryEstimate {
    /// Absolute (fast, slow) px.
    pub centre_px: [f64; 2],
    /// 1σ (px) from the even/odd image split; null when a half failed.
    pub sigma_px: Option<f64>,
    /// Spots used.
    pub n: usize,
}

/// One candidate centre and its check by indexing.
#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct Candidate {
    /// Every source that proposed it (candidates within 1 px are merged).
    pub sources: Vec<Source>,
    /// Absolute (fast, slow) px.
    pub start_px: [f64; 2],
    /// Spots indexed of those tried; 0 if indexing failed.
    pub indexed: usize,
    pub indexed_fraction: f64,
    /// Positional RMSD (px) of the last refinement cycle, and the rotation RMSD (°).
    pub rmsd_px: Option<f64>,
    pub rmsd_phi_deg: Option<f64>,
    /// The refined centre, absolute (fast, slow) px.
    pub refined_px: Option<[f64; 2]>,
    /// The refined cell (a, b, c in Å; α, β, γ in °).
    pub cell: Option<[f64; 6]>,
    /// Whether it passes the acceptance rule's indexing limits.
    pub passed: bool,
    /// Why the point-symmetry or Friedel check refused it, if one did.
    pub refused: Option<String>,
    /// Why indexing failed, if it did.
    pub error: Option<String>,
    pub seconds: f64,
}

/// An independent check of the chosen centre.
#[derive(Debug, Clone, PartialEq, Serialize, JsonSchema)]
pub struct Check {
    pub result: CheckResult,
    /// What was measured, for the log.
    pub detail: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CheckResult {
    Passed,
    Failed,
    /// The check could not be made (no point-symmetry estimate; too few Friedel pairs).
    NotAvailable,
}

impl Check {
    pub fn not_available(detail: impl Into<String>) -> Check {
        Check {
            result: CheckResult::NotAvailable,
            detail: detail.into(),
        }
    }
    pub fn failed(&self) -> bool {
        self.result == CheckResult::Failed
    }
    pub fn passed(&self) -> bool {
        self.result == CheckResult::Passed
    }
}
