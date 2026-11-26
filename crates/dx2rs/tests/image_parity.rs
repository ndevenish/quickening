//! Pixel parity with dxtbx (PLAN M3): the values quicken reads (raw chunks, decoded, then
//! [`ValueMap`](dx2rs::image::ValueMap)) hash identically to dxtbx's `get_raw_data` for
//! the reference frames.
//!
//! Needs the reference data and the hash files from `tools/parity/image_hashes.py` (and,
//! for the VDS/source type-mismatch fixtures, `tools/parity/make_vds_fixtures.py`); each
//! case is skipped when its files are absent. Thaumatin checks a few frames by default;
//! set `QUICKEN_ALL_FRAMES=1` to check every frame in the hash file.

use std::path::{Path, PathBuf};

use dx2rs::image::{ImageSource, NexusImageSource, PixelType};
use serde_json::Value;
use sha2::{Digest, Sha256};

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

fn albion_dir() -> PathBuf {
    std::env::var_os("ALBION_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/Users/nickd/dials/data/i24_albion_ssx"))
}

/// Check the frames of `master` listed in `hashes` (all of them, or only `subset` unless
/// `QUICKEN_ALL_FRAMES` is set) against dxtbx.
fn check(master: &Path, hashes: &Path, pixel_type: PixelType, subset: Option<&[usize]>) {
    if !master.exists() || !hashes.exists() {
        eprintln!(
            "skipping: {} or {} not found",
            master.display(),
            hashes.display()
        );
        return;
    }
    let reference: Value = serde_json::from_str(&std::fs::read_to_string(hashes).unwrap()).unwrap();
    let src = NexusImageSource::open(master).unwrap();
    assert_eq!(
        src.n_images() as u64,
        reference["n_images"].as_u64().unwrap()
    );
    assert_eq!(src.pixel_type(), pixel_type, "{}", master.display());
    let map = src.value_map();
    let all = std::env::var_os("QUICKEN_ALL_FRAMES").is_some();
    let frames = reference["frames"].as_object().unwrap();
    let mut checked = 0;
    for (k, want) in frames {
        let i: usize = k.parse().unwrap();
        if !all && subset.is_some_and(|s| !s.contains(&i)) {
            continue;
        }
        let values = map.values(&src.image(i).unwrap());
        let (s, f) = src.shape();
        let shape = [s as u64, f as u64];
        assert_eq!(
            want["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap())
                .collect::<Vec<_>>(),
            shape,
            "frame {i} shape"
        );
        let mut h = Sha256::new();
        for v in &values {
            h.update(v.to_le_bytes());
        }
        let got = format!("{:x}", h.finalize());
        if got != want["sha256"].as_str().unwrap() {
            let sum: i64 = values.iter().map(|&v| i64::from(v)).sum();
            let n1 = values.iter().filter(|&&v| v == -1).count();
            let n2 = values.iter().filter(|&&v| v == -2).count();
            let max = values.iter().max().unwrap();
            panic!(
                "{} frame {i}: hash differs from dxtbx; ours sum {sum} n(-1) {n1} n(-2) {n2} \
                 max {max}; dxtbx sum {} n(-1) {} n(-2) {} max {}",
                master.display(),
                want["sum"],
                want["n_minus1"],
                want["n_minus2"],
                want["max"]
            );
        }
        checked += 1;
    }
    assert!(checked > 0, "{}: no frames checked", hashes.display());
}

#[test]
fn thaumatin_u16() {
    check(
        &dials_data().join("thaumatin_i03_rotation/thau_2_1.nxs"),
        &ref_dir().join("thaumatin_image_hashes.json"),
        PixelType::U16,
        Some(&[0, 1, 50, 98, 99]),
    );
}

#[test]
fn albion_u32() {
    check(
        &albion_dir().join("albion_3055.nxs"),
        &ref_dir().join("albion_image_hashes.json"),
        PixelType::U32,
        None,
    );
}

#[test]
fn vds_u16_source_u32() {
    // The VDS declares u16 over u32 storage: HDF5 clamps values above 65535 for dxtbx.
    let d = ref_dir().join("vds_mismatch");
    check(
        &d.join("vds_u16_src_u32.nxs"),
        &d.join("vds_u16_src_u32.hashes.json"),
        PixelType::U32,
        None,
    );
}

#[test]
fn vds_u32_source_u16() {
    let d = ref_dir().join("vds_mismatch");
    check(
        &d.join("vds_u32_src_u16.nxs"),
        &d.join("vds_u32_src_u16.hashes.json"),
        PixelType::U16,
        None,
    );
}

/// `Nxmx::static_mask` matches dxtbx's `get_static_mask` (from `static_masks.py`).
#[test]
fn static_masks() {
    let reference = ref_dir().join("static_masks.json");
    if !reference.exists() {
        eprintln!("skipping: {} not found", reference.display());
        return;
    }
    let all: Value = serde_json::from_str(&std::fs::read_to_string(&reference).unwrap()).unwrap();
    for (master, want) in all.as_object().unwrap() {
        let master = Path::new(master);
        if !master.exists() {
            eprintln!("skipping: {} not found", master.display());
            continue;
        }
        let nx = dx2rs::format::nxmx::Nxmx::open(master).unwrap();
        let got = nx.static_mask().unwrap();
        let Some(want) = want.as_array() else {
            assert!(
                got.is_none(),
                "{}: dxtbx has no static mask",
                master.display()
            );
            continue;
        };
        let got = got.unwrap_or_else(|| panic!("{}: no static mask", master.display()));
        assert_eq!(got.len(), want.len(), "{}: modules", master.display());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let n_masked = g.iter().filter(|&&v| !v).count() as u64;
            let bytes: Vec<u8> = g.iter().map(|&v| u8::from(v)).collect();
            let hash = format!("{:x}", Sha256::digest(&bytes));
            assert_eq!(
                (n_masked, hash.as_str()),
                (
                    w["n_masked"].as_u64().unwrap(),
                    w["sha256"].as_str().unwrap()
                ),
                "{} module {i}",
                master.display()
            );
        }
    }
}
