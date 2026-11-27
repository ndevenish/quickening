//! The `output.cells` file of `screen` (docs/indexing.md §2.4): its types and its JSON
//! Schema, checked in at `schemas/quicken-screen-cells.v1.schema.json`.
//!
//! Doc comments on these types are the schema's descriptions.

use schemars::JsonSchema;
use serde::Serialize;

use crate::params::screen::{Cell, Uncertainty};

/// The schema's `$id`, also written as `$schema` in every file.
pub const SCHEMA_ID: &str =
    "https://github.com/ndevenish/quickening/schemas/quicken-screen-cells.v1.schema.json";

/// `schema_version`: bump on an incompatible change (and the schema file's name).
pub const SCHEMA_VERSION: u32 = 1;

/// The result of choosing between candidate unit cells (`quicken screen
/// cell.candidate=… output.cells=…`). Written whatever the outcome; `status` says which.
/// Fields after `frames` belong to stages of the analysis and are `null` when the
/// analysis stopped before that stage (see `status`). New fields may be added without a
/// version bump.
#[derive(Debug, Serialize, JsonSchema)]
#[schemars(
    title = "quicken screen output.cells",
    extend("$id" = SCHEMA_ID)
)]
pub struct CellsFile {
    /// The `$id` of this file's JSON Schema.
    #[serde(rename = "$schema")]
    #[schemars(extend("const" = SCHEMA_ID))]
    pub schema: &'static str,
    /// Bumped on an incompatible change.
    #[schemars(extend("const" = SCHEMA_VERSION))]
    pub schema_version: u32,
    #[schemars(extend("const" = "quicken screen"))]
    pub program: &'static str,
    pub quicken_version: &'static str,
    pub status: Status,
    /// One line for a person; also the last `Cell:` log line.
    pub summary: String,
    pub warnings: Vec<Warning>,
    /// `cell.decisive`: the ln Bayes factor the best candidate must beat the runner-up
    /// by in 95% of the frame bootstrap.
    pub decisive_threshold: f64,
    /// The input files, in order.
    pub inputs: Vec<String>,
    /// The first file's header beam centre (fast, slow pixels).
    pub header_beam_centre_px: Option<[f64; 2]>,
    pub frames_screened: usize,
    /// Frames sampled with at least `cell.min_spots` spots, before the filters.
    pub frames_with_min_spots: usize,
    pub parameters: Parameters,
    /// Spots removed by the ring, hot-pixel and recurrence filters.
    pub spots_left_out: SpotsLeftOut,
    /// Frames still with at least `cell.min_spots` spots after the filters.
    pub frames: usize,
    /// Rings found across the dataset, as `[d_min, d_max]` (Å). Null with status
    /// `too_few_frames`.
    pub rings_found_d: Option<Vec<[f64; 2]>>,
    /// The resolution window used, `[d_max, d_min]` (Å).
    pub d_range: Option<[f64; 2]>,
    /// Every excluded d range, `[d_min, d_max]` (Å): given, ice and found.
    pub d_excluded: Option<Vec<[f64; 2]>>,
    /// Spots in the window, over `frames`. Null with status `too_few_frames` or
    /// `no_spots`.
    pub spots: Option<usize>,
    /// The best candidate's name. Null unless the candidates were fitted (status
    /// `decisive`, `not_decisive` or `no_fit`).
    pub best: Option<String>,
    /// The runner-up's name; null if not fitted or with one candidate.
    pub runner_up: Option<String>,
    /// ln Bayes factor of the best candidate over the runner-up; null if no runner-up.
    pub ln_bayes_factor: Option<f64>,
    /// Its frame-bootstrap 5th percentile; null if no runner-up.
    pub ln_bayes_factor_bootstrap_5pct: Option<f64>,
    /// Every candidate as given, then the decoy (if `cell.decoy`). Null if not fitted.
    pub candidates: Option<Vec<CandidateFit>>,
    /// Only with `cell.histogram=True` (MBs), for `tools/plot_cells.py`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub histogram: Option<Histogram>,
}

/// The outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// The best candidate beats the runner-up by `cell.decisive` in 95% of a frame
    /// bootstrap, fits better than no lattice, and beats the decoy.
    Decisive,
    /// The candidates were fitted, but the best is not decisive.
    NotDecisive,
    /// No candidate fits better than no lattice.
    NoFit,
    /// Too few frames with enough spots to compare cells.
    TooFewFrames,
    /// No spots in the resolution window.
    NoSpots,
}

/// A warning, also logged.
#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct Warning {
    pub code: WarningCode,
    /// For a person.
    pub message: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WarningCode {
    /// Two candidates have similar lines, so this test may not tell them apart.
    SimilarLines,
    /// The best candidate fits no better than no lattice.
    NoCandidateFits,
    /// The decoy (a wrong cell) scores as well as a candidate.
    DecoyCompetitive,
}

impl WarningCode {
    /// As written in the file.
    pub fn as_str(self) -> &'static str {
        match self {
            WarningCode::SimilarLines => "similar_lines",
            WarningCode::NoCandidateFits => "no_candidate_fits",
            WarningCode::DecoyCompetitive => "decoy_competitive",
        }
    }
}

/// The parameters that affect the result.
#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct Parameters {
    /// The `cell` PHIL scope.
    pub cell: Cell,
    /// The `geometry.uncertainty` PHIL scope.
    pub geometry_uncertainty: Uncertainty,
}

#[derive(Debug, Clone, Copy, Default, Serialize, JsonSchema)]
pub struct SpotsLeftOut {
    pub rings: usize,
    pub hot_pixels: usize,
    pub recurring: usize,
}

/// One candidate's fit.
#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct CandidateFit {
    pub name: String,
    /// As given: a, b, c (Å), α, β, γ (°).
    pub unit_cell: [f64; 6],
    /// Hermann–Mauguin symbol.
    pub space_group: String,
    /// The decoy: a perturbed copy of a candidate, which should not fit.
    pub decoy: bool,
    /// Log-likelihood ratio against no lattice, at the best fit.
    pub ln_lr: f64,
    /// The log prior of the fitted geometry.
    pub log_prior: f64,
    /// Posterior probability among the candidates; null for the decoy.
    pub posterior: Option<f64>,
    /// `unit_cell` edges × `scale`, which also carries any distance or mean-wavelength
    /// error.
    pub implied_unit_cell: [f64; 6],
    /// The fitted beam-centre offset from the header (fast, slow pixels).
    pub beam_offset_px: [f64; 2],
    /// The fitted beam centre (fast, slow pixels) on the first file; null without a
    /// header beam centre.
    pub beam_centre_px: Option<[f64; 2]>,
    /// The fitted q scale.
    pub scale: f64,
    /// The fitted fraction of spots on lines.
    pub w: f64,
    /// The fitted line width (1/Å).
    pub sigma: f64,
}

/// The pooled q histogram at the best fit's geometry, its background, the exclusions
/// and each candidate's lines.
#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct Histogram {
    /// Bin centres (1/Å).
    pub q: Vec<f64>,
    pub count: Vec<u32>,
    /// The smooth background, in spots per bin.
    pub background: Vec<f64>,
    /// `[q_min, q_max]` (1/Å).
    pub q_range: [f64; 2],
    /// Excluded q ranges, `[q_min, q_max]` (1/Å).
    pub q_excluded: Vec<[f64; 2]>,
    pub lines: Vec<Lines>,
}

/// One candidate's lines.
#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct Lines {
    pub name: String,
    /// (1/Å).
    pub q: Vec<f64>,
    pub multiplicity: Vec<u32>,
}

/// The JSON Schema of `output.cells` (draft 2020-12), pretty-printed with a final
/// newline.
pub fn schema() -> String {
    let generator = schemars::generate::SchemaSettings::draft2020_12()
        .for_serialize()
        .into_generator();
    let schema = generator.into_root_schema_for::<CellsFile>();
    serde_json::to_string_pretty(&schema).expect("a schema serialises") + "\n"
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHECKED_IN: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../schemas/quicken-screen-cells.v1.schema.json"
    );

    /// The checked-in schema matches the types, so output changes show up as schema
    /// diffs. `QUICKEN_UPDATE_SCHEMAS=1 cargo test` rewrites it.
    #[test]
    fn schema_is_checked_in() {
        let now = schema();
        if std::env::var_os("QUICKEN_UPDATE_SCHEMAS").is_some() {
            std::fs::write(CHECKED_IN, &now).unwrap();
            return;
        }
        let old = std::fs::read_to_string(CHECKED_IN).unwrap_or_default();
        assert!(
            old == now,
            "{CHECKED_IN} is out of date: if the output change is intended, rerun with \
             QUICKEN_UPDATE_SCHEMAS=1 (and bump the schema version if it is incompatible)"
        );
    }

    /// Files as written at each stage, from early stop to a full fit with the
    /// histogram, validate against the schema.
    #[test]
    fn files_validate() {
        let schema: serde_json::Value = serde_json::from_str(&schema()).unwrap();
        let validator = jsonschema::validator_for(&schema).unwrap();
        let params = crate::params::screen::MASTER
            .resolve(&[], &["cell.candidate=\"a: 10 20 30 90 90 90 P1\"".into()])
            .unwrap();
        let params = crate::params::screen::Params::from_value(&params.value).unwrap();
        let mut f = CellsFile {
            schema: SCHEMA_ID,
            schema_version: SCHEMA_VERSION,
            program: "quicken screen",
            quicken_version: env!("CARGO_PKG_VERSION"),
            status: Status::TooFewFrames,
            summary: "too few".into(),
            warnings: Vec::new(),
            decisive_threshold: params.cell.decisive,
            inputs: vec!["x.nxs".into()],
            header_beam_centre_px: None,
            frames_screened: 3,
            frames_with_min_spots: 2,
            parameters: Parameters {
                cell: params.cell.clone(),
                geometry_uncertainty: params.geometry.uncertainty.clone(),
            },
            spots_left_out: SpotsLeftOut::default(),
            frames: 2,
            rings_found_d: None,
            d_range: None,
            d_excluded: None,
            spots: None,
            best: None,
            runner_up: None,
            ln_bayes_factor: None,
            ln_bayes_factor_bootstrap_5pct: None,
            candidates: None,
            histogram: None,
        };
        let check = |f: &CellsFile| {
            let v = serde_json::to_value(f).unwrap();
            let errors: Vec<String> = validator.iter_errors(&v).map(|e| e.to_string()).collect();
            assert!(errors.is_empty(), "{errors:#?}");
        };
        check(&f);
        f.status = Status::Decisive;
        f.header_beam_centre_px = Some([720.0, 721.5]);
        f.warnings.push(Warning {
            code: WarningCode::DecoyCompetitive,
            message: "m".into(),
        });
        f.rings_found_d = Some(vec![[3.9, 3.91]]);
        f.d_range = Some([15.0, 2.5]);
        f.d_excluded = Some(vec![[3.9, 3.91]]);
        f.spots = Some(100);
        f.best = Some("a".into());
        f.ln_bayes_factor = None;
        let fit = CandidateFit {
            name: "a".into(),
            unit_cell: [10.0, 20.0, 30.0, 90.0, 90.0, 90.0],
            space_group: "P 1".into(),
            decoy: false,
            ln_lr: 12.0,
            log_prior: -1.0,
            posterior: Some(1.0),
            implied_unit_cell: [10.1, 20.2, 30.3, 90.0, 90.0, 90.0],
            beam_offset_px: [0.5, -0.5],
            beam_centre_px: Some([720.5, 721.0]),
            scale: 1.01,
            w: 0.2,
            sigma: 1e-4,
        };
        f.candidates = Some(vec![
            fit.clone(),
            CandidateFit {
                decoy: true,
                posterior: None,
                ..fit
            },
        ]);
        check(&f);
        f.histogram = Some(Histogram {
            q: vec![0.1, 0.2],
            count: vec![3, 4],
            background: vec![2.5, 3.5],
            q_range: [0.05, 0.25],
            q_excluded: vec![],
            lines: vec![Lines {
                name: "a".into(),
                q: vec![0.15],
                multiplicity: vec![2],
            }],
        });
        check(&f);
        // A real file to check too, e.g. from a run on data.
        if let Some(path) = std::env::var_os("QUICKEN_VALIDATE_CELLS") {
            let v: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
            let errors: Vec<String> = validator.iter_errors(&v).map(|e| e.to_string()).collect();
            assert!(errors.is_empty(), "{errors:#?}");
        }
        // And the schema is not vacuous.
        let mut v = serde_json::to_value(&f).unwrap();
        v["status"] = "maybe".into();
        assert!(!validator.is_valid(&v));
        v["status"] = "decisive".into();
        v.as_object_mut().unwrap().remove("best");
        assert!(!validator.is_valid(&v));
    }

    #[test]
    fn warning_codes_as_written() {
        for c in [
            WarningCode::SimilarLines,
            WarningCode::NoCandidateFits,
            WarningCode::DecoyCompetitive,
        ] {
            assert_eq!(serde_json::to_value(c).unwrap(), c.as_str());
        }
    }

    #[test]
    fn schema_has_id_and_version() {
        let v: serde_json::Value = serde_json::from_str(&schema()).unwrap();
        assert_eq!(v["$id"], SCHEMA_ID);
        assert_eq!(v["$schema"], "https://json-schema.org/draft/2020-12/schema");
        assert!(
            SCHEMA_ID.contains(&format!(".v{SCHEMA_VERSION}.")),
            "the schema's file name carries the version"
        );
    }
}
