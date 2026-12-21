//! JSON Schemas of quicken's own JSON outputs, checked in under `schemas/` and printed
//! by `quicken <command> --show-schema=<output>` (PLAN §5). Each is generated from the
//! types (or column lists) that write the output; a test fails when a checked-in file
//! differs, so an output change shows up as a schema diff.
//!
//! Not here: `.expt` and `.refl`, which are DIALS formats.

use quicken_screen::ColType;

use crate::commands::{
    beam_centre_file, beam_search_file, bench_file, cells_file, find_spots, overlays_file,
    scale_timing,
};

/// The `$id` of a schema: where the `schemas/` files are published, then
/// `quicken-<command>-<output>.v<version>.schema.json`, its file name there.
macro_rules! schema_id {
    ($command:literal, $output:literal, $version:literal) => {
        concat!(
            "https://github.com/ndevenish/quickening/schemas/quicken-",
            $command,
            "-",
            $output,
            ".v",
            $version,
            ".schema.json"
        )
    };
}
pub(crate) use schema_id;

/// One output's schema.
#[derive(Debug, Clone, Copy)]
pub struct OutputSchema {
    /// The subcommand that writes it.
    pub command: &'static str,
    /// The name for `--show-schema`.
    pub output: &'static str,
    /// The schema as pretty-printed JSON with a final newline.
    pub generate: fn() -> String,
}

/// Every output with a schema.
pub const SCHEMAS: &[OutputSchema] = &[
    OutputSchema {
        command: "search_beam_position",
        output: "output",
        generate: || typed::<beam_search_file::SearchFile>(beam_search_file::SCHEMA_ID),
    },
    OutputSchema {
        command: "screen",
        output: "beam_centre",
        generate: || typed::<beam_centre_file::BeamCentreFile>(beam_centre_file::SCHEMA_ID),
    },
    OutputSchema {
        command: "screen",
        output: "cells",
        generate: || typed::<cells_file::CellsFile>(cells_file::SCHEMA_ID),
    },
    OutputSchema {
        command: "screen",
        output: "overlays",
        generate: || typed::<overlays_file::Record>(overlays_file::SCHEMA_ID),
    },
    OutputSchema {
        command: "screen",
        output: "table",
        generate: || {
            let mut columns = quicken_screen::table::frame_columns();
            columns.insert(0, ("file".into(), ColType::U32));
            table(
                SCREEN_TABLE_ID,
                "quicken screen output.table (.json)",
                "The per-frame screening table (docs/spotfinding.md §4), one object per \
                 frame in image order. `file` (the input's 1-based position) only with \
                 several inputs.",
                &columns,
                &["file"],
            )
        },
    },
    OutputSchema {
        command: "find_spots",
        output: "hits",
        generate: || {
            table(
                HITS_ID,
                "quicken find_spots output.hits (.json)",
                "The per-image hit table (docs/spotfinding.md §2), one object per image \
                 in image order.",
                &find_spots::hit_columns(),
                &[],
            )
        },
    },
    OutputSchema {
        command: "find_spots",
        output: "spots",
        generate: || {
            table(
                SPOTS_ID,
                "quicken find_spots output.spots (.json)",
                "The spots as a flat table with the .refl column names, vectors split \
                 (docs/spotfinding.md §2), one object per spot.",
                &find_spots::spot_columns(),
                &[],
            )
        },
    },
    OutputSchema {
        command: "bench",
        output: "results",
        generate: || typed::<bench_file::Results>(bench_file::SCHEMA_ID),
    },
    OutputSchema {
        command: "scale",
        output: "timing",
        generate: || typed::<scale_timing::Results>(scale_timing::SCHEMA_ID),
    },
];

const SCREEN_TABLE_ID: &str = schema_id!("screen", "table", "1");
const HITS_ID: &str = schema_id!("find_spots", "hits", "1");
const SPOTS_ID: &str = schema_id!("find_spots", "spots", "1");

/// The schema of `command`'s `output`, or an error naming the ones it has.
pub fn find(command: &str, output: &str) -> Result<&'static OutputSchema, String> {
    if let Some(s) = SCHEMAS
        .iter()
        .find(|s| s.command == command && s.output == output)
    {
        return Ok(s);
    }
    let names: Vec<&str> = SCHEMAS
        .iter()
        .filter(|s| s.command == command)
        .map(|s| s.output)
        .collect();
    Err(if names.is_empty() {
        format!("quicken {command} has no output schemas")
    } else {
        format!(
            "no schema for '{output}': {command} has {}",
            names.join(", ")
        )
    })
}

fn pretty(v: &serde_json::Value) -> String {
    serde_json::to_string_pretty(v).expect("a schema serialises") + "\n"
}

/// The schema of a serialised type (draft 2020-12), with its `$id` first.
fn typed<T: schemars::JsonSchema>(id: &str) -> String {
    let schema = schemars::generate::SchemaSettings::draft2020_12()
        .for_serialize()
        .into_generator()
        .into_root_schema_for::<T>();
    let mut v = serde_json::json!({ "$id": id });
    v.as_object_mut().unwrap().extend(
        schema
            .to_value()
            .as_object()
            .expect("an object schema")
            .clone(),
    );
    pretty(&v)
}

/// The schema of a table written as `.json` (`quicken_screen::TableWriter`): an array
/// of row objects. Integer columns are integers; float columns are numbers, or null for
/// NaN. Columns in `optional` may be absent.
fn table(
    id: &str,
    title: &str,
    description: &str,
    columns: &[(String, ColType)],
    optional: &[&str],
) -> String {
    let mut properties = serde_json::Map::new();
    for (name, t) in columns {
        let p = match t {
            ColType::U32 => {
                serde_json::json!({"type": "integer", "minimum": 0, "maximum": u32::MAX})
            }
            ColType::U64 => serde_json::json!({"type": "integer", "minimum": 0}),
            ColType::I32 => {
                serde_json::json!({"type": "integer", "minimum": i32::MIN, "maximum": i32::MAX})
            }
            ColType::F64 => serde_json::json!({"type": ["number", "null"]}),
        };
        properties.insert(name.clone(), p);
    }
    let required: Vec<&str> = columns
        .iter()
        .map(|(n, _)| n.as_str())
        .filter(|n| !optional.contains(n))
        .collect();
    pretty(&serde_json::json!({
        "$id": id,
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": title,
        "description": description,
        "type": "array",
        "items": {
            "type": "object",
            "properties": properties,
            "required": required,
        },
    }))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A validator for a registered output's schema.
    pub(crate) fn validator(command: &str, output: &str) -> jsonschema::Validator {
        let s: serde_json::Value =
            serde_json::from_str(&(find(command, output).unwrap().generate)()).unwrap();
        jsonschema::validator_for(&s).unwrap()
    }

    /// Fails with every error if `v` doesn't validate.
    pub(crate) fn check(validator: &jsonschema::Validator, v: &serde_json::Value) {
        let errors: Vec<String> = validator.iter_errors(v).map(|e| e.to_string()).collect();
        assert!(errors.is_empty(), "{errors:#?}\n{v:#}");
    }

    const BASE: &str = "https://github.com/ndevenish/quickening/schemas/";

    /// The `$id` and the file name under `schemas/`.
    fn id(s: &OutputSchema) -> (String, String) {
        let v: serde_json::Value = serde_json::from_str(&(s.generate)()).unwrap();
        let id = v["$id"].as_str().unwrap().to_string();
        let name = id
            .strip_prefix(BASE)
            .expect("ids start with BASE")
            .to_string();
        (id, name)
    }

    fn dir() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../schemas")
    }

    /// The checked-in schemas match the types. `QUICKEN_UPDATE_SCHEMAS=1 cargo test`
    /// rewrites them.
    #[test]
    fn schemas_are_checked_in() {
        let update = std::env::var_os("QUICKEN_UPDATE_SCHEMAS").is_some();
        let mut stale = Vec::new();
        for s in SCHEMAS {
            let path = dir().join(id(s).1);
            let now = (s.generate)();
            if update {
                std::fs::write(&path, &now).unwrap();
            } else if std::fs::read_to_string(&path).unwrap_or_default() != now {
                stale.push(path.display().to_string());
            }
        }
        assert!(
            stale.is_empty(),
            "out of date: {stale:?}. If the output change is intended, rerun with \
             QUICKEN_UPDATE_SCHEMAS=1 (and bump the schema version if it is incompatible)"
        );
        // No leftover files from renamed or re-versioned schemas.
        let mut files: Vec<String> = std::fs::read_dir(dir())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        files.sort();
        let mut want: Vec<String> = SCHEMAS.iter().map(|s| id(s).1).collect();
        want.sort();
        assert_eq!(files, want, "schemas/ holds exactly the registered schemas");
    }

    #[test]
    fn schemas_are_well_formed() {
        for s in SCHEMAS {
            let v: serde_json::Value = serde_json::from_str(&(s.generate)()).unwrap();
            assert_eq!(v["$schema"], "https://json-schema.org/draft/2020-12/schema");
            let (id, name) = id(s);
            assert!(
                name.starts_with(&format!("quicken-{}-{}.v", s.command, s.output)),
                "{id}"
            );
            jsonschema::validator_for(&v).unwrap();
        }
    }

    #[test]
    fn find_names_the_choices() {
        assert!(find("screen", "cells").is_ok());
        let e = find("screen", "x").unwrap_err();
        assert!(e.contains("beam_centre, cells, overlays, table"), "{e}");
        assert!(
            find("import", "x")
                .unwrap_err()
                .contains("no output schemas")
        );
    }

    /// `QUICKEN_VALIDATE=<command>:<output>:<file>` validates a real file, e.g. from a
    /// run on data (each line of JSON Lines `overlays`).
    #[test]
    fn validate_given_file() {
        let Some(arg) = std::env::var_os("QUICKEN_VALIDATE") else {
            return;
        };
        let arg = arg.to_string_lossy();
        let mut parts = arg.splitn(3, ':');
        let (Some(command), Some(output), Some(path)) = (parts.next(), parts.next(), parts.next())
        else {
            panic!("QUICKEN_VALIDATE=<command>:<output>:<file>");
        };
        let v = validator(command, output);
        let text = std::fs::read_to_string(path).unwrap();
        if output == "overlays" {
            for line in text.lines() {
                check(&v, &serde_json::from_str(line).unwrap());
            }
        } else {
            check(&v, &serde_json::from_str(&text).unwrap());
        }
    }

    /// Tables as `TableWriter` writes them validate.
    #[test]
    fn tables_validate() {
        use quicken_screen::{FrameRow, TableWriter};
        let dir = std::env::temp_dir().join(format!("quicken-schemas-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let read = |p: &std::path::Path| -> serde_json::Value {
            serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
        };
        let row = FrameRow {
            image: 1,
            n_spots: 3,
            n_strong: 40,
            strong_fraction: 1e-5,
            total_intensity: 100.0,
            d_min: f64::NAN,
            fwhm_med: 2.0,
            fwhm_radial_med: 2.1,
            fwhm_tangential_med: 1.9,
            ellipticity_med: 0.1,
            hfr_med: 1.0,
            background: 0.5,
            n_rings: 0,
            ice_score: f64::NAN,
            beam_dx: f64::NAN,
            beam_dy: f64::NAN,
        };
        let v = validator("screen", "table");
        // One input, and several (a first `file` column).
        let p = dir.join("t.json");
        let mut w = TableWriter::create(&p).unwrap();
        w.push(row).unwrap();
        w.finish().unwrap();
        check(&v, &read(&p));
        let mut cols = quicken_screen::table::frame_columns();
        cols.insert(0, ("file".into(), ColType::U32));
        let mut w = TableWriter::with_columns(&p, cols).unwrap();
        let mut vals = vec![2.0];
        vals.extend((0..quicken_screen::COLUMNS.len()).map(|i| row.get(i)));
        w.push_values(&vals).unwrap();
        w.finish().unwrap();
        check(&v, &read(&p));
        let mut bad = read(&p);
        bad[0]["n_spots"] = (-1).into();
        assert!(!v.is_valid(&bad));

        for (output, cols) in [
            ("hits", find_spots::hit_columns()),
            ("spots", find_spots::spot_columns()),
        ] {
            let mut w = TableWriter::with_columns(&p, cols.clone()).unwrap();
            let row: Vec<f64> = cols
                .iter()
                .map(|(_, t)| if *t == ColType::F64 { f64::NAN } else { 1.0 })
                .collect();
            w.push_values(&row).unwrap();
            w.finish().unwrap();
            check(&validator("find_spots", output), &read(&p));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
