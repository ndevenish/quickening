//! PHIL parameters for each subcommand (docs/phil.md).
//!
//! Each command embeds a master PHIL text (copied from DIALS where the parameter exists
//! there) and a frozen list of the DIALS program's parameter paths, so a DIALS parameter
//! quicken doesn't implement is reported as such instead of as unknown (docs/phil.md §6).

pub mod bench;
pub mod find_spots;
pub mod import;
pub mod index;
pub mod integrate;
pub mod merge;
pub mod scale;
pub mod screen;
pub mod search_beam_position;
pub mod sim;
pub mod symmetry;
pub mod two_theta_refine;
pub mod xia2;

use std::path::PathBuf;

use phil_rs::{ArgumentInterpreter, Scope, ShowOptions, Value};

/// A command's embedded parameter definitions.
#[derive(Debug, Clone, Copy)]
pub struct Master {
    /// The DIALS program name, for messages (`dials.find_spots`).
    pub dials_program: &'static str,
    pub text: &'static str,
    /// One DIALS definition path per line; `#` comments.
    pub dials_paths: &'static str,
}

/// Parameters merged from the master, `.phil` files and `key=value` arguments.
#[derive(Debug, Clone)]
pub struct Resolved {
    pub scope: Scope,
    pub value: Value,
}

/// An error in the user's parameters, ready to print.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamError(pub String);

impl std::fmt::Display for ParamError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ParamError {}

impl Master {
    /// The parsed master scope. The embedded text is tested, so this cannot fail.
    pub fn scope(&self) -> Scope {
        phil_rs::parse_with_source(self.text, Some("master".into())).expect("valid master PHIL")
    }

    fn dials_scope(&self) -> Scope {
        let text: String = self
            .dials_paths
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(|p| format!("{p} = None\n"))
            .collect();
        phil_rs::parse(&text).expect("valid DIALS path list")
    }

    /// If `path` is a DIALS parameter of this program, its full path.
    pub fn dials_parameter(&self, path: &str) -> Option<String> {
        let dials = self.dials_scope();
        ArgumentInterpreter::new(&dials)
            .strict()
            .resolve_path(path, path)
            .ok()
            .map(|(p, _)| p)
    }

    fn unsupported(&self, path: &str, shown: &str) -> ParamError {
        match self.dials_parameter(path) {
            Some(full) => ParamError(format!(
                "{shown}: known {} parameter ({full}), not supported by quicken",
                self.dials_program
            )),
            None => ParamError(format!("Unknown parameter: {shown}")),
        }
    }

    /// Merge `.phil` files and `key=value` assignments (in that order) into the master and
    /// extract typed values. Warnings (ambiguities resolved by expert level) are logged.
    pub fn resolve(
        &self,
        phil_files: &[PathBuf],
        assignments: &[String],
    ) -> Result<Resolved, ParamError> {
        let master = self.scope();
        let mut sources = Vec::new();
        for f in phil_files {
            let s =
                phil_rs::parse_file(f).map_err(|e| ParamError(format!("{}: {e}", f.display())))?;
            sources.push(s);
        }
        let interpreter = ArgumentInterpreter::new(&master);
        for a in assignments {
            match interpreter.process_arg(a) {
                Ok(r) => {
                    for w in r.warnings {
                        tracing::warn!("{w}");
                    }
                    sources.push(r.scope);
                }
                Err(e)
                    if e.message
                        .starts_with("Unknown command line parameter definition") =>
                {
                    let path = a.split('=').next().unwrap_or(a).trim();
                    return Err(self.unsupported(path, a));
                }
                Err(e) => return Err(ParamError(e.message)),
            }
        }
        let fetched = master.fetch(&sources).map_err(|e| ParamError(e.message))?;
        if let Some((path, d)) = fetched.unused.first() {
            let shown = format!(
                "{path}{}",
                phil_rs::Object::Definition(d.clone()).where_str()
            );
            return Err(self.unsupported(path, &shown));
        }
        let value = fetched.scope.extract().map_err(|errors| {
            ParamError(
                errors
                    .iter()
                    .map(|e| e.message.clone())
                    .collect::<Vec<_>>()
                    .join("\n"),
            )
        })?;
        Ok(Resolved {
            scope: fetched.scope,
            value,
        })
    }
}

impl Resolved {
    /// The effective parameters as PHIL (for `-c` and provenance).
    pub fn as_phil(&self, attributes_level: u8, expert_level: Option<i64>) -> String {
        self.scope.as_str(&ShowOptions {
            attributes_level,
            expert_level,
            ..Default::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const M: Master = find_spots::MASTER;

    #[test]
    fn suffix_assignment() {
        let r = M.resolve(&[], &["sigma_strong=4".into()]).unwrap();
        assert_eq!(
            r.value.get("spotfinder.threshold.dispersion.sigma_strong"),
            Some(&Value::Float(4.0))
        );
    }

    #[test]
    fn unsupported_dials_parameter() {
        let e = M
            .resolve(&[], &["per_image_statistics=True".into()])
            .unwrap_err();
        assert_eq!(
            e.0,
            "per_image_statistics=True: known dials.find_spots parameter (per_image_statistics), not supported by quicken"
        );
        let e = M.resolve(&[], &["force_2d=True".into()]).unwrap_err();
        assert!(e.0.contains("spotfinder.force_2d"), "{e}");
        let e = M.resolve(&[], &["banana=1".into()]).unwrap_err();
        assert_eq!(e.0, "Unknown parameter: banana=1");
    }

    #[test]
    fn show_config_round_trips() {
        let r = M
            .resolve(
                &[],
                &["sigma_strong=4".into(), "algorithm=dispersion".into()],
            )
            .unwrap();
        let text = r.as_phil(0, None);
        let dir = std::env::temp_dir().join(format!("quicken-params-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("p.phil");
        std::fs::write(&f, &text).unwrap();
        let again = M.resolve(&[f], &[]).unwrap();
        assert_eq!(again.as_phil(0, None), text);
        assert_eq!(again.value, r.value);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
