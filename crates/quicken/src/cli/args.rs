//! Positional-argument classification (PLAN §5).
//!
//! Every positional argument is one of: an input file (data or models), a `.phil`
//! parameter file, or a `key=value` PHIL assignment. Anything else is an error. See docs/phil.md §1.

use std::fmt;
use std::path::{Path, PathBuf};

/// Extensions recognised as input data or models.
pub const INPUT_EXTENSIONS: &[&str] = &[
    "img", "smv", "cbf", "mccd", "tif", "tiff", "expt", "refl", "nxs", "h5", "nx5", "hdf5",
    "parquet", "pq", "csv", "json", "pdb", "ent", "mtz",
];

/// A classified positional argument.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Positional {
    /// An existing data or model file.
    Input(PathBuf),
    /// A `.phil` parameter file.
    PhilFile(PathBuf),
    /// A `key=value` assignment, kept as the original text for the PHIL parser.
    Assignment(String),
}

/// An argument that is none of the accepted kinds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassifyError {
    pub arg: String,
    pub reason: String,
}

impl fmt::Display for ClassifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "argument '{}': {}", self.arg, self.reason)
    }
}

impl std::error::Error for ClassifyError {}

fn has_extension(path: &Path, exts: &[&str]) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| exts.iter().any(|x| x.eq_ignore_ascii_case(e)))
}

/// Classify one positional argument.
pub fn classify(arg: &str) -> Result<Positional, ClassifyError> {
    let raw = arg.strip_prefix("template=").unwrap_or(arg);
    let path = Path::new(raw);
    if dx2rs::format::sequence::accepts(path)
        && !raw.contains('=')
        && (path.is_file()
            || path
                .file_name()
                .is_some_and(|s| s.to_string_lossy().contains('#')))
    {
        return Ok(Positional::Input(path.to_owned()));
    }
    let err = |reason: &str| ClassifyError {
        arg: arg.to_string(),
        reason: reason.to_string(),
    };
    if path.is_file() && has_extension(path, INPUT_EXTENSIONS) {
        return Ok(Positional::Input(path.to_path_buf()));
    }
    if has_extension(path, &["phil"]) {
        return if path.is_file() {
            Ok(Positional::PhilFile(path.to_path_buf()))
        } else {
            Err(err("parameter file not found"))
        };
    }
    if let Some((key, _)) = arg.split_once('=')
        && !key.trim().is_empty()
    {
        return Ok(Positional::Assignment(arg.to_string()));
    }
    if has_extension(path, INPUT_EXTENSIONS) {
        return Err(err("file not found"));
    }
    if path.exists() {
        return Err(err(&format!(
            "not a recognised input (expected one of: {})",
            INPUT_EXTENSIONS
                .iter()
                .map(|e| format!(".{e}"))
                .collect::<Vec<_>>()
                .join(", ")
        )));
    }
    Err(err(
        "not an existing input file, a .phil file, or a key=value assignment",
    ))
}

/// Classified positional arguments, in command-line order within each kind.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Classified {
    pub inputs: Vec<PathBuf>,
    pub phil_files: Vec<PathBuf>,
    pub assignments: Vec<String>,
}

/// Classify all positional arguments, collecting every error.
pub fn classify_all<S: AsRef<str>>(args: &[S]) -> Result<Classified, Vec<ClassifyError>> {
    let mut out = Classified::default();
    let mut errors = Vec::new();
    for a in args {
        match classify(a.as_ref()) {
            Ok(Positional::Input(p)) => out.inputs.push(p),
            Ok(Positional::PhilFile(p)) => out.phil_files.push(p),
            Ok(Positional::Assignment(s)) => out.assignments.push(s),
            Err(e) => errors.push(e),
        }
    }
    if errors.is_empty() {
        Ok(out)
    } else {
        Err(errors)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assignments_and_errors() {
        assert_eq!(
            classify("sigma_strong=4"),
            Ok(Positional::Assignment("sigma_strong=4".into()))
        );
        assert!(classify("missing.phil").is_err());
        assert!(classify("missing.nxs").is_err());
        assert!(classify("=4").is_err());
        assert!(classify("banana").is_err());
    }

    #[test]
    fn numbered_templates() {
        let args = [
            "template=run_#####.cbf",
            "template=other_###.img",
            "sweep.###",
            "output.experiments=out.expt",
        ]
        .map(str::to_owned);
        let parsed = classify_all(&args).unwrap();
        assert_eq!(
            parsed.inputs,
            ["run_#####.cbf", "other_###.img", "sweep.###"].map(PathBuf::from)
        );
        assert_eq!(parsed.assignments, ["output.experiments=out.expt"]);
    }

    #[test]
    fn files() {
        let dir = std::env::temp_dir().join(format!("quicken-args-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let nxs = dir.join("x.nxs");
        let phil = dir.join("p.phil");
        let txt = dir.join("notes.txt");
        for p in [&nxs, &phil, &txt] {
            std::fs::write(p, b"").unwrap();
        }
        let s = |p: &Path| p.to_str().unwrap().to_string();
        assert_eq!(classify(&s(&nxs)), Ok(Positional::Input(nxs.clone())));
        assert_eq!(classify(&s(&phil)), Ok(Positional::PhilFile(phil.clone())));
        assert!(classify(&s(&txt)).is_err());
        let all = classify_all(&[s(&nxs), "a=1".into(), s(&phil)]).unwrap();
        assert_eq!(all.inputs, vec![nxs]);
        assert_eq!(all.phil_files, vec![phil]);
        assert_eq!(all.assignments, vec!["a=1".to_string()]);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
