//! `.expt` JSON (dxtbx `ExperimentList.to_dict` / `as_json`), docs/formats.md §1.

pub mod history;
pub mod mask;

use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::model::{Beam, Detector, Experiment, ExperimentList, Goniometer, ImageSequence, Scan};

/// An error reading or writing `.expt`.
#[derive(Debug)]
pub enum ExptError {
    Io(std::io::Error),
    Json(serde_json::Error),
    /// Valid JSON that quicken does not accept (legacy shapes, bad indices).
    Unsupported(String),
}

impl std::fmt::Display for ExptError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ExptError::Io(e) => write!(f, "{e}"),
            ExptError::Json(e) => write!(f, "invalid experiment list JSON: {e}"),
            ExptError::Unsupported(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for ExptError {}

impl From<std::io::Error> for ExptError {
    fn from(e: std::io::Error) -> Self {
        ExptError::Io(e)
    }
}
impl From<serde_json::Error> for ExptError {
    fn from(e: serde_json::Error) -> Self {
        ExptError::Json(e)
    }
}

fn unsupported(m: impl Into<String>) -> ExptError {
    ExptError::Unsupported(m.into())
}

#[derive(Serialize, Deserialize)]
struct ExperimentJson {
    #[serde(rename = "__id__")]
    id: String,
    #[serde(default)]
    identifier: String,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    beam: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    detector: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    goniometer: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    scan: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    crystal: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    profile: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    scaling_model: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    imageset: Option<usize>,
}

#[derive(Deserialize)]
struct ListIn {
    #[serde(rename = "__id__")]
    id: String,
    #[serde(default)]
    experiment: Vec<ExperimentJson>,
    #[serde(default)]
    history: Vec<String>,
    #[serde(default)]
    imageset: Vec<Value>,
    #[serde(default)]
    beam: Vec<Value>,
    #[serde(default)]
    detector: Vec<Detector>,
    #[serde(default)]
    goniometer: Vec<Goniometer>,
    #[serde(default)]
    scan: Vec<Value>,
    #[serde(default)]
    crystal: Vec<Value>,
    #[serde(default)]
    profile: Vec<Value>,
    #[serde(default)]
    scaling_model: Vec<Value>,
}

#[derive(Serialize)]
struct ListOut<'a> {
    #[serde(rename = "__id__")]
    id: &'static str,
    experiment: Vec<ExperimentJson>,
    history: &'a [String],
    imageset: &'a [ImageSequence],
    beam: &'a [Beam],
    detector: &'a [Detector],
    goniometer: &'a [Goniometer],
    scan: &'a [Scan],
    crystal: &'a [Value],
    profile: &'a [Value],
    scaling_model: &'a [Value],
}

fn convert_imageset(v: Value, base: Option<&Path>) -> Result<ImageSequence, ExptError> {
    let kind = v
        .get("__id__")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if kind != "ImageSequence" {
        return Err(unsupported(format!(
            "legacy imageset type '{kind}'; re-import with \
             `dials.import convert_stills_to_sequences=True`"
        )));
    }
    let mut s: ImageSequence = serde_json::from_value(v)?;
    if let Some(base) = base {
        let resolve = |p: &mut String| {
            if !p.is_empty() && Path::new(p).is_relative() {
                *p = base.join(&*p).to_string_lossy().into_owned();
            }
        };
        resolve(&mut s.template);
        for p in [
            &mut s.mask,
            &mut s.gain,
            &mut s.pedestal,
            &mut s.dx,
            &mut s.dy,
        ]
        .into_iter()
        .flatten()
        {
            resolve(p);
        }
    }
    Ok(s)
}

fn convert_scan(v: Value) -> Result<Scan, ExptError> {
    if v.get("properties").is_none() {
        return Err(unsupported(
            "scan without 'properties' (pre-properties .expt); re-import with current DIALS",
        ));
    }
    Ok(serde_json::from_value(v)?)
}

fn convert_beam(v: Value) -> Result<Beam, ExptError> {
    match v.get("__id__").and_then(Value::as_str) {
        None | Some("monochromatic") => Ok(serde_json::from_value(v)?),
        Some(other) => Err(unsupported(format!("unsupported beam type '{other}'"))),
    }
}

/// Parse `.expt` JSON text. Relative paths are resolved against `base` (the directory of
/// the file) when given.
pub fn from_str(text: &str, base: Option<&Path>) -> Result<ExperimentList, ExptError> {
    let raw: ListIn = serde_json::from_str(text)?;
    if raw.id != "ExperimentList" {
        return Err(unsupported(format!("not an ExperimentList: '{}'", raw.id)));
    }
    let list = ExperimentList {
        experiments: raw
            .experiment
            .into_iter()
            .map(|e| Experiment {
                identifier: e.identifier,
                beam: e.beam,
                detector: e.detector,
                goniometer: e.goniometer,
                scan: e.scan,
                crystal: e.crystal,
                profile: e.profile,
                scaling_model: e.scaling_model,
                imageset: e.imageset,
            })
            .collect(),
        history: raw.history,
        imagesets: raw
            .imageset
            .into_iter()
            .map(|v| convert_imageset(v, base))
            .collect::<Result<_, _>>()?,
        beams: raw
            .beam
            .into_iter()
            .map(convert_beam)
            .collect::<Result<_, _>>()?,
        detectors: raw.detector,
        goniometers: raw.goniometer,
        scans: raw
            .scan
            .into_iter()
            .map(convert_scan)
            .collect::<Result<_, _>>()?,
        crystals: raw.crystal,
        profiles: raw.profile,
        scaling_models: raw.scaling_model,
    };
    list.validate().map_err(unsupported)?;
    Ok(list)
}

/// Read an `.expt` file.
pub fn read(path: &Path) -> Result<ExperimentList, ExptError> {
    let text = std::fs::read_to_string(path)?;
    let base = path.parent().map(|p| {
        if p.as_os_str().is_empty() {
            PathBuf::from(".")
        } else {
            p.to_path_buf()
        }
    });
    from_str(&text, base.as_deref())
}

/// Write `list` as dxtbx does (`indent=2`), streaming. The history is written as stored:
/// call [`history::append`] first.
pub fn to_writer<W: Write>(list: &ExperimentList, w: W) -> Result<(), ExptError> {
    list.validate().map_err(unsupported)?;
    let out = ListOut {
        id: "ExperimentList",
        experiment: list
            .experiments
            .iter()
            .map(|e| ExperimentJson {
                id: "Experiment".into(),
                identifier: e.identifier.clone(),
                beam: e.beam,
                detector: e.detector,
                goniometer: e.goniometer,
                scan: e.scan,
                crystal: e.crystal,
                profile: e.profile,
                scaling_model: e.scaling_model,
                imageset: e.imageset,
            })
            .collect(),
        history: &list.history,
        imageset: &list.imagesets,
        beam: &list.beams,
        detector: &list.detectors,
        goniometer: &list.goniometers,
        scan: &list.scans,
        crystal: &list.crystals,
        profile: &list.profiles,
        scaling_model: &list.scaling_models,
    };
    let mut w = BufWriter::new(w);
    serde_json::to_writer_pretty(&mut w, &out)?;
    w.flush()?;
    Ok(())
}

/// Write `list` to `path`, appending the history entry for `program` (e.g.
/// `quicken.import`) at `version`.
pub fn write(
    list: &mut ExperimentList,
    path: &Path,
    program: &str,
    version: &str,
) -> Result<(), ExptError> {
    history::append(&mut list.history, program, version);
    let f = std::fs::File::create(path)?;
    to_writer(list, f)
}

/// Serialize to a string (without touching the history).
pub fn to_string(list: &ExperimentList) -> Result<String, ExptError> {
    let mut v = Vec::new();
    to_writer(list, &mut v)?;
    Ok(String::from_utf8(v).expect("JSON is UTF-8"))
}
