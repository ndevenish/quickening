//! The `output.beam_centre` file of `screen` (docs/spotfinding.md §4). Its JSON Schema
//! ([`crate::schemas`]) is generated from these types; their doc comments are its
//! descriptions.

use schemars::JsonSchema;
use serde::Serialize;

use crate::params::screen::BeamCentre;

/// The schema's `$id`, also written as `$schema` in every file.
pub const SCHEMA_ID: &str = crate::schemas::schema_id!("screen", "beam_centre", "1");

/// `schema_version`: bump on an incompatible change (and the schema file's name).
pub const SCHEMA_VERSION: u32 = 1;

/// The beam-centre estimates of `quicken screen … output.beam_centre=…`, and the centre
/// to use. Coordinates are full-resolution pixels (fast, slow), pixel `i` spanning
/// `[i, i + 1)`, as `fast_slow_beam_centre=` takes them. Files with the same detector
/// and beam (size, pixel size, orientation, distance within 0.5 mm, wavelength within
/// 0.1%) are pooled (`beam_centre.pool`), since the centre belongs to the beam and
/// detector, not the file. New fields may be added without a version bump.
#[derive(Debug, Serialize, JsonSchema)]
#[schemars(title = "quicken screen output.beam_centre")]
pub struct BeamCentreFile {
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
    /// The input files, in order (`file` 1, 2, …).
    pub inputs: Vec<String>,
    /// The `beam_centre` PHIL scope.
    pub parameters: BeamCentre,
    /// The centre for every file, when they all have the same one; null otherwise (see
    /// each file's `recommended`) or with no estimate.
    pub recommended: Option<Recommendation>,
    pub warnings: Vec<Warning>,
    /// Per input file, in order.
    pub files: Vec<FileBeamCentre>,
    /// The groups of files estimated together, including one-file groups.
    pub pools: Vec<Pool>,
}

/// The centre to use, and how sure it is.
#[derive(Debug, Clone, PartialEq, Serialize, JsonSchema)]
pub struct Recommendation {
    /// Absolute (fast, slow) px: `fast_slow_beam_centre=` takes it.
    pub centre_px: [f64; 2],
    /// 1σ (px); null if no estimate behind it has an uncertainty.
    pub sigma_px: Option<f64>,
    pub confidence: Confidence,
    /// The methods that agree on it.
    pub methods: Vec<Method>,
    /// Where it comes from: the file's own estimates or its pool's.
    pub source: Source,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    File,
    Pool,
}

/// How far the independent methods agree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    /// Two or more methods agree within their uncertainties.
    Agreed,
    /// Only one method gave an estimate.
    Single,
    /// Several methods, and no two agree: the centre is the most robust method's
    /// (average background, then the per-frame ring median, the cell fit, the virtual
    /// powder, point symmetry). Check it.
    Conflict,
}

/// An estimation method (docs/spotfinding.md §4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Method {
    /// Rings (solvent, water) of the average of a sample of frames.
    AverageBackground,
    /// The median of the per-frame ring fits (within `beam_centre.max_offset`).
    RingFitMedian,
    /// The fitted beam offset of a decisive candidate cell (`cell.candidate`): its
    /// powder lines.
    CellFit,
    /// Rings in the spots of all frames.
    VirtualPowder,
    /// The 180° symmetry of the spots of all frames.
    PointSymmetry,
}

/// One method's estimate.
#[derive(Debug, Clone, PartialEq, Serialize, JsonSchema)]
pub struct Estimate {
    pub method: Method,
    /// Absolute (fast, slow) px.
    pub centre_px: [f64; 2],
    /// From the header centre (of the file; of the pool's first file for a pool).
    pub offset_px: [f64; 2],
    /// 1σ (px): from the even/odd frame split, the fit, or the median's spread; null
    /// when unknown (a half failed; the cell fit).
    pub sigma_px: Option<f64>,
    /// Frames, spots or ring fits behind it.
    pub n: usize,
    /// The average background's rings (d, Å); otherwise null.
    pub rings_d: Option<Vec<f64>>,
}

/// The estimates' best-agreeing group.
#[derive(Debug, Clone, PartialEq, Serialize, JsonSchema)]
pub struct Consensus {
    /// Inverse-variance mean of the group; null with no estimates.
    pub centre_px: Option<[f64; 2]>,
    pub sigma_px: Option<f64>,
    /// Null with no estimates.
    pub confidence: Option<Confidence>,
    /// The methods in the group.
    pub methods: Vec<Method>,
}

/// One input file.
#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct FileBeamCentre {
    /// 1-based position on the command line.
    pub file: u32,
    pub path: String,
    /// Its pool's number; null if not estimated (no beam centre in the header).
    pub pool: Option<u32>,
    pub header_centre_px: Option<[f64; 2]>,
    pub frames: usize,
    /// This file's own estimates.
    pub estimates: Vec<Estimate>,
    pub consensus: Consensus,
    /// The centre to use for this file: its pool's, unless the file's own estimates
    /// disagree with it (warning `beam_moved`) or the pool has none. Null with no
    /// estimate at all.
    pub recommended: Option<Recommendation>,
}

/// Files estimated together.
#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct Pool {
    pub pool: u32,
    pub files: Vec<u32>,
    pub frames: usize,
    /// The first file's header centre, which `offset_px` is from.
    pub reference_centre_px: [f64; 2],
    /// From all its files' frames together (the file's own for a one-file pool).
    pub estimates: Vec<Estimate>,
    pub consensus: Consensus,
}

#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct Warning {
    pub code: WarningCode,
    /// For a person.
    pub message: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WarningCode {
    /// A file's own estimates disagree with its pool's: the beam or detector moved.
    BeamMoved,
    /// The methods disagree (`confidence: conflict`).
    Conflict,
    /// A header centre is far (over 3 px, beyond the uncertainty) from the estimate.
    HeaderOff,
}

impl WarningCode {
    pub fn as_str(self) -> &'static str {
        match self {
            WarningCode::BeamMoved => "beam_moved",
            WarningCode::Conflict => "conflict",
            WarningCode::HeaderOff => "header_off",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files_validate() {
        let validator = crate::schemas::tests::validator("screen", "beam_centre");
        let params = crate::params::screen::MASTER.resolve(&[], &[]).unwrap();
        let params = crate::params::screen::Params::from_value(&params.value).unwrap();
        let est = Estimate {
            method: Method::AverageBackground,
            centre_px: [719.3, 723.0],
            offset_px: [0.3, -1.0],
            sigma_px: Some(0.12),
            n: 200,
            rings_d: Some(vec![3.7]),
        };
        let cons = Consensus {
            centre_px: Some([719.3, 723.0]),
            sigma_px: Some(0.12),
            confidence: Some(Confidence::Single),
            methods: vec![Method::AverageBackground],
        };
        let rec = Recommendation {
            centre_px: [719.3, 723.0],
            sigma_px: None,
            confidence: Confidence::Single,
            methods: vec![Method::AverageBackground],
            source: Source::Pool,
        };
        let mut f = BeamCentreFile {
            schema: SCHEMA_ID,
            schema_version: SCHEMA_VERSION,
            program: "quicken screen",
            quicken_version: crate::VERSION,
            inputs: vec!["a.nxs".into(), "b.nxs".into()],
            parameters: params.beam_centre.clone(),
            recommended: Some(rec.clone()),
            warnings: vec![Warning {
                code: WarningCode::BeamMoved,
                message: "m".into(),
            }],
            files: vec![
                FileBeamCentre {
                    file: 1,
                    path: "a.nxs".into(),
                    pool: Some(1),
                    header_centre_px: Some([719.0, 724.0]),
                    frames: 10,
                    estimates: vec![est.clone()],
                    consensus: cons.clone(),
                    recommended: Some(rec),
                },
                FileBeamCentre {
                    file: 2,
                    path: "b.nxs".into(),
                    pool: None,
                    header_centre_px: None,
                    frames: 10,
                    estimates: vec![],
                    consensus: Consensus {
                        centre_px: None,
                        sigma_px: None,
                        confidence: None,
                        methods: vec![],
                    },
                    recommended: None,
                },
            ],
            pools: vec![Pool {
                pool: 1,
                files: vec![1],
                frames: 10,
                reference_centre_px: [719.0, 724.0],
                estimates: vec![est],
                consensus: cons,
            }],
        };
        let check = |f: &BeamCentreFile| {
            crate::schemas::tests::check(&validator, &serde_json::to_value(f).unwrap());
        };
        check(&f);
        f.recommended = None;
        check(&f);
        let mut v = serde_json::to_value(&f).unwrap();
        v["files"][0]["estimates"][0]["method"] = "guess".into();
        assert!(!validator.is_valid(&v));
    }
}
