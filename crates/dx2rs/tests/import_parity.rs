//! NXmx import matches `dials.import` (PLAN M2): the experiment list quicken builds from
//! each reference NeXus file equals the DIALS-written `.expt`, apart from experiment
//! identifiers (random), history, and floats within 1e-9 relative.
//!
//! Needs the reference data (`$DIALS_DATA`, the albion directory) and `.expt` files from
//! `tools/parity/make_references.sh`; each case is skipped when its files are absent.

use std::path::{Path, PathBuf};

use serde_json::Value;

fn ref_dir() -> PathBuf {
    std::env::var_os("QUICKEN_REF_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/Users/nickd/dials/data/quicken_ref"))
}

fn dials_data() -> PathBuf {
    std::env::var_os("DIALS_DATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/Users/nickd/dials/data/dials_data"))
}

/// Compare JSON values; floats within a relative tolerance. Returns the first difference.
fn diff(a: &Value, b: &Value, path: &str) -> Option<String> {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            let kx: Vec<_> = x.keys().collect();
            let ky: Vec<_> = y.keys().collect();
            if kx != ky {
                return Some(format!("{path}: keys {kx:?} vs {ky:?}"));
            }
            x.iter()
                .find_map(|(k, v)| diff(v, &y[k], &format!("{path}.{k}")))
        }
        (Value::Array(x), Value::Array(y)) => {
            if x.len() != y.len() {
                return Some(format!("{path}: length {} vs {}", x.len(), y.len()));
            }
            x.iter()
                .zip(y)
                .enumerate()
                .find_map(|(i, (p, q))| diff(p, q, &format!("{path}[{i}]")))
        }
        (Value::Number(x), Value::Number(y)) => {
            let (p, q) = (x.as_f64().unwrap(), y.as_f64().unwrap());
            let tol = 1e-9 * p.abs().max(q.abs()).max(1e-300) + 1e-12;
            ((p - q).abs() > tol).then(|| format!("{path}: {p} vs {q}"))
        }
        _ => (a != b).then(|| format!("{path}: {a} vs {b}")),
    }
}

fn check(nexus: &Path, reference: &str) {
    let expt = ref_dir().join(reference);
    if !nexus.exists() || !expt.exists() {
        eprintln!(
            "skipping: {} or {} not found",
            nexus.display(),
            expt.display()
        );
        return;
    }
    let list = dx2rs::format::open(nexus).unwrap().experiments().unwrap();
    let mut ours: Value =
        serde_json::from_str(&dx2rs::serialize::to_string(&list).unwrap()).unwrap();
    let mut theirs: Value = serde_json::from_str(&std::fs::read_to_string(&expt).unwrap()).unwrap();
    for v in [&mut ours, &mut theirs] {
        v["history"] = Value::Array(vec![]);
        for e in v["experiment"].as_array_mut().unwrap() {
            let id = e["identifier"].as_str().unwrap();
            assert_eq!(id.len(), 36);
            e["identifier"] = Value::String(String::new());
        }
    }
    if let Some(d) = diff(&ours, &theirs, "") {
        panic!("{}: {d}", nexus.display());
    }
}

#[test]
fn thaumatin_rotation() {
    check(
        &dials_data().join("thaumatin_i03_rotation/thau_2_1.nxs"),
        "thaumatin_rotation.expt",
    );
}

#[test]
fn albion_still_sequence() {
    let dir = std::env::var_os("ALBION_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/Users/nickd/dials/data/i24_albion_ssx"));
    check(&dir.join("albion_3055.nxs"), "albion_still_sequence.expt");
}

#[test]
fn sacla_multi_panel_stills() {
    check(
        &dials_data().join("image_examples/SACLA-MPCCD-run197287-0-nexus.h5"),
        "sacla_still_sequence.expt",
    );
}

#[test]
fn grid_scans() {
    // Two orthogonal grid scans (omega 0° and 90°) sharing their data files; only the
    // `.nxs` and `_meta.h5` files are needed for import.
    let dir = dials_data().join("thaumatin_i03_grid_scans");
    check(&dir.join("thau_3_113.nxs"), "grid_scan_113.expt");
    check(&dir.join("thau_3_114.nxs"), "grid_scan_114.expt");
}

/// The beam centre in pixels matches dxtbx's `Panel.get_beam_centre_px` on the
/// `dials.import` models (values printed by dxtbx, 2026-11-27).
#[test]
fn beam_centre_px() {
    let albion = std::env::var_os("ALBION_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/Users/nickd/dials/data/i24_albion_ssx"));
    for (nexus, want) in [
        (
            dials_data().join("thaumatin_i03_rotation/thau_2_1.nxs"),
            [2046.790438220, 2210.141818159],
        ),
        (
            albion.join("albion_3055.nxs"),
            [1640.369230769, 1664.102564103],
        ),
    ] {
        if !nexus.exists() {
            eprintln!("skipping: {} not found", nexus.display());
            continue;
        }
        let list = dx2rs::format::open(&nexus).unwrap().experiments().unwrap();
        let c = list.detectors[0]
            .panel(0)
            .beam_centre_px(list.beams[0].s0())
            .unwrap();
        assert!(
            (c[0] - want[0]).abs() < 1e-6 && (c[1] - want[1]).abs() < 1e-6,
            "{}: {c:?} vs {want:?}",
            nexus.display()
        );
    }
}
