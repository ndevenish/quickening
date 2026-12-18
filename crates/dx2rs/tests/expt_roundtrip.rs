//! `.expt` files written by current DIALS round-trip to semantically identical JSON,
//! apart from the one history entry quicken appends (PLAN M1).
//!
//! Small references are committed in `tests/data`; larger ones (the albion still
//! sequence) are read from `$QUICKEN_REF_DIR` (default `/Users/nickd/dials/data/quicken_ref`,
//! made by `tools/parity/make_references.sh`) and skipped when absent.

use std::path::{Path, PathBuf};

use dx2rs::ExperimentKind;
use dx2rs::serialize;
use serde_json::Value;

fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

fn ref_dir() -> PathBuf {
    std::env::var_os("QUICKEN_REF_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/Users/nickd/dials/data/quicken_ref"))
}

fn round_trip(path: &Path) -> dx2rs::ExperimentList {
    let original_text = std::fs::read_to_string(path).unwrap();
    let original: Value = serde_json::from_str(&original_text).unwrap();
    let mut list = serialize::from_str(&original_text, None).unwrap();
    let parsed = list.clone();
    serialize::history::append(&mut list.history, "quicken.test", "0.0.0");
    let written = serialize::to_string(&list).unwrap();
    let mut ours: Value = serde_json::from_str(&written).unwrap();

    // History: everything preserved, plus one entry of the right shape.
    let hist = ours["history"].as_array_mut().unwrap();
    let last = hist.pop().unwrap();
    let parts: Vec<&str> = last.as_str().unwrap().split('|').collect();
    assert_eq!(parts.len(), 3, "{last}");
    assert!(parts[0].ends_with('Z') && parts[0].len() == 20, "{last}");
    assert_eq!(parts[1], "quicken.test");
    assert!(parts[2].starts_with('v'));
    assert_eq!(ours, original, "{}", path.display());

    // Key order matches dxtbx at the top level and in each model.
    let keys = |v: &Value| v.as_object().unwrap().keys().cloned().collect::<Vec<_>>();
    assert_eq!(keys(&ours), keys(&original));
    for model in [
        "beam",
        "detector",
        "goniometer",
        "scan",
        "imageset",
        "experiment",
    ] {
        for (a, b) in ours[model]
            .as_array()
            .unwrap()
            .iter()
            .zip(original[model].as_array().unwrap())
        {
            assert_eq!(keys(a), keys(b), "{model}");
        }
    }
    // And the text is identical up to the history line (Python and Rust print these
    // floats the same way).
    let without_history = |s: &str| {
        s.lines()
            .filter(|l| !l.contains("|dials.") && !l.contains("|quicken."))
            .map(|l| l.trim_end_matches(','))
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert_eq!(without_history(&written), without_history(&original_text));
    parsed
}

#[test]
fn rotation_multi_axis() {
    let l = round_trip(&data("thaumatin_rotation.expt"));
    let e = &l.experiments[0];
    assert_eq!(l.kind(e), ExperimentKind::Rotation);
    let g = l.goniometer(e).unwrap();
    assert_eq!(g.multi_axis.as_ref().unwrap().scan_axis, 2);
    assert_eq!(g.rotation_axis, [1.0, 0.0, 0.0]);
    let s = l.scan(e).unwrap();
    assert_eq!(s.num_images(), 100);
    assert!(s.oscillation_width() > 0.0);
}

#[test]
fn still_sequence_multi_panel() {
    let l = round_trip(&data("sacla_still_sequence.expt"));
    assert_eq!(l.detectors[0].panels.len(), 8);
    assert!(
        l.experiments
            .iter()
            .all(|e| l.kind(e) == ExperimentKind::Still)
    );
    assert!(l.imagesets[0].single_file_indices.is_some() || l.experiments.len() == 3);
}

#[test]
fn eiger_still() {
    round_trip(&data("dectris_eiger.expt"));
}

#[test]
fn albion_still_sequence() {
    let p = ref_dir().join("albion_still_sequence.expt");
    if !p.exists() {
        eprintln!("skipping: {} not found", p.display());
        return;
    }
    let l = round_trip(&p);
    assert_eq!(l.experiments.len(), 1600);
    assert_eq!(l.beams.len(), 1);
}

#[test]
fn legacy_shapes_rejected() {
    let text = std::fs::read_to_string(data("dectris_eiger.expt")).unwrap();
    let legacy = text.replace("\"ImageSequence\"", "\"ImageSet\"");
    let e = serialize::from_str(&legacy, None).unwrap_err();
    assert!(e.to_string().contains("convert_stills_to_sequences"), "{e}");
    let mut v: Value = serde_json::from_str(&text).unwrap();
    v["scan"][0].as_object_mut().unwrap().remove("properties");
    let e = serialize::from_str(&v.to_string(), None).unwrap_err();
    assert!(e.to_string().contains("properties"), "{e}");
}

#[test]
fn relative_paths_resolve_against_expt_dir() {
    let text = std::fs::read_to_string(data("dectris_eiger.expt")).unwrap();
    let mut v: Value = serde_json::from_str(&text).unwrap();
    v["imageset"][0]["template"] = Value::String("sub/x.h5".into());
    let l = serialize::from_str(&v.to_string(), Some(Path::new("/data/run"))).unwrap();
    assert_eq!(l.imagesets[0].template, "/data/run/sub/x.h5");
}

#[test]
fn varying_beam_and_setting_rotation() {
    let text = std::fs::read_to_string(data("thaumatin_rotation.expt")).unwrap();
    let mut original: Value = serde_json::from_str(&text).unwrap();
    let beams = vec![[0., 0., -1.], [0., 0.001, -0.999]];
    let settings = vec![
        dx2rs::geometry::IDENTITY,
        dx2rs::geometry::axis_angle([0., 1., 0.], 0.02),
    ];
    original["beam"][0]["s0_at_scan_points"] = serde_json::json!(beams);
    original["goniometer"][0]["setting_rotation_at_scan_points"] = serde_json::json!(settings);
    let list = serialize::from_str(&original.to_string(), None).unwrap();
    assert_eq!(list.beams[0].s0_at_scan_points, beams);
    assert_eq!(
        list.goniometers[0].setting_rotation_at_scan_points,
        settings
    );
    let result: Value = serde_json::from_str(&serialize::to_string(&list).unwrap()).unwrap();
    assert_eq!(result, original);
}
