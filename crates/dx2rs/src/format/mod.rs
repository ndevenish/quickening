//! Model readers for NXmx and numbered rotation images.
pub mod attenuation;
pub mod nxmx;
pub mod sequence;
pub mod units;

use std::fmt;
use std::path::Path;

use crate::model::ExperimentList;

/// A format reader error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormatError(pub String);

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for FormatError {}

pub type Result<T> = std::result::Result<T, FormatError>;

/// How well a format understands a file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Confidence {
    No,
    Generic,
    Specific,
}

/// A file format that can produce models.
pub trait Format: fmt::Debug {
    fn experiments(&self) -> Result<ExperimentList>;
}

impl Format for nxmx::Nxmx {
    fn experiments(&self) -> Result<ExperimentList> {
        nxmx::Nxmx::experiments(self)
    }
}

type Opener = fn(&Path) -> Result<Box<dyn Format>>;
type Understand = fn(&Path) -> Confidence;

/// Registered formats, most specific first: `(name, understand, open)`.
const REGISTRY: &[(&str, Understand, Opener)] = &[
    (
        "sequence",
        |p| {
            if sequence::accepts(p) {
                Confidence::Specific
            } else {
                Confidence::No
            }
        },
        |p| Ok(Box::new(sequence::Sequence(p.into()))),
    ),
    (
        "NXmx",
        |p| {
            if !sequence::accepts(p) && nxmx::Nxmx::understand(p) {
                Confidence::Specific
            } else {
                Confidence::No
            }
        },
        |p| Ok(Box::new(nxmx::Nxmx::open(p)?)),
    ),
];

/// Open `path` with the most specific format that understands it.
pub fn open(path: &Path) -> Result<Box<dyn Format>> {
    let best = REGISTRY
        .iter()
        .map(|(n, u, o)| (u(path), *n, *o))
        .filter(|(c, _, _)| *c != Confidence::No)
        .max_by_key(|(c, _, _)| *c);
    match best {
        Some((_, _, open)) => open(path),
        None => Err(FormatError(format!(
            "{}: not a supported image format",
            path.display()
        ))),
    }
}
