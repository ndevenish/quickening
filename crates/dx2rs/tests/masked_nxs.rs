//! `nxmx::write_masked_copy` on a minimal synthetic NXmx master file.

use std::path::{Path, PathBuf};

use dx2rs::format::nxmx::{PIXEL_MASK_OVER_RESPONDING, write_masked_copy};
use quicken_h5io::hdf5::types::VarLenUnicode;
use quicken_h5io::hdf5::{self, Group};

const H: usize = 4;
const W: usize = 5;

fn dir(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("masked_nxs")
        .join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn group(parent: &Group, name: &str, class: &str) -> Group {
    let g = parent.create_group(name).unwrap();
    let v: VarLenUnicode = class.parse().unwrap();
    g.new_attr::<VarLenUnicode>()
        .create("NX_class")
        .unwrap()
        .write_scalar(&v)
        .unwrap();
    g
}

/// `master.nxs` in `d` with `/entry/data/data` an external link to `data.h5//data`, and
/// optionally a `pixel_mask`.
fn master(d: &Path, pixel_mask: Option<&[u32]>) -> PathBuf {
    let f = hdf5::File::create(d.join("data.h5")).unwrap();
    f.new_dataset::<u16>()
        .shape((2, H, W))
        .create("data")
        .unwrap()
        .write_raw(&(0..(2 * H * W) as u16).collect::<Vec<_>>())
        .unwrap();
    drop(f);
    let p = d.join("master.nxs");
    let f = hdf5::File::create(&p).unwrap();
    let entry = group(&f, "entry", "NXentry");
    let v: VarLenUnicode = "NXmx".parse().unwrap();
    entry
        .new_dataset::<VarLenUnicode>()
        .create("definition")
        .unwrap()
        .write_scalar(&v)
        .unwrap();
    let inst = group(&entry, "instrument", "NXinstrument");
    let det = group(&inst, "detector", "NXdetector");
    group(&inst, "beam", "NXbeam");
    if let Some(m) = pixel_mask {
        det.new_dataset::<u32>()
            .shape((H, W))
            .create("pixel_mask")
            .unwrap()
            .write_raw(m)
            .unwrap();
    }
    let data = group(&entry, "data", "NXdata");
    data.link_external("data.h5", "data", "data").unwrap();
    p
}

fn read_mask(p: &Path) -> Vec<u32> {
    let f = hdf5::File::open(p).unwrap();
    let ds = f.dataset("entry/instrument/detector/pixel_mask").unwrap();
    assert_eq!(ds.shape(), [H, W]);
    ds.read_raw().unwrap()
}

fn hot(pixels: &[usize]) -> Vec<bool> {
    (0..H * W).map(|i| pixels.contains(&i)).collect()
}

#[test]
fn new_mask_in_another_directory() {
    let a = dir("new_a");
    let b = dir("new_b");
    let input = master(&a, None);
    let out = b.join("masked.nxs");
    let n = write_masked_copy(
        &input,
        &out,
        &hot(&[1, 7]),
        (H, W),
        PIXEL_MASK_OVER_RESPONDING,
    )
    .unwrap();
    assert_eq!(n, 2);
    let mut want = vec![0u32; H * W];
    want[1] = 8;
    want[7] = 8;
    assert_eq!(read_mask(&out), want);
    // The data link now names the input's directory, so the copy reads the same data.
    let f = hdf5::File::open(&out).unwrap();
    let (file, obj) = quicken_h5io::external_link(&f.group("entry/data").unwrap(), "data").unwrap();
    assert_eq!(Path::new(&file), a.canonicalize().unwrap().join("data.h5"));
    assert_eq!(obj, "data");
    let v: Vec<u16> = f.dataset("entry/data/data").unwrap().read_raw().unwrap();
    assert_eq!(v[5], 5);
    // The input is untouched.
    let f = hdf5::File::open(&input).unwrap();
    assert!(!f.link_exists("entry/instrument/detector/pixel_mask"));
}

#[test]
fn merges_an_existing_mask() {
    let a = dir("merge");
    let mut m = vec![0u32; H * W];
    m[0] = 1; // gap
    m[7] = 2; // dead, and also hot
    let input = master(&a, Some(&m));
    let out = a.join("masked.nxs");
    let n = write_masked_copy(
        &input,
        &out,
        &hot(&[7, 9]),
        (H, W),
        PIXEL_MASK_OVER_RESPONDING,
    )
    .unwrap();
    assert_eq!(n, 3);
    m[7] = 2 | 8;
    m[9] = 8;
    assert_eq!(read_mask(&out), m);
    // Same directory: the relative link is kept.
    let f = hdf5::File::open(&out).unwrap();
    let (file, _) = quicken_h5io::external_link(&f.group("entry/data").unwrap(), "data").unwrap();
    assert_eq!(file, "data.h5");
}

#[test]
fn refuses_bad_input() {
    let a = dir("refuse");
    let input = master(&a, None);
    let e = write_masked_copy(&input, &input, &hot(&[]), (H, W), 8).unwrap_err();
    assert!(e.to_string().contains("overwrite the input"), "{e}");
    let out = a.join("wrong_size.nxs");
    let e = write_masked_copy(&input, &out, &hot(&[]), (H, W + 1), 8).unwrap_err();
    assert!(e.to_string().contains("pixels for a"), "{e}");
    assert!(!out.exists());
}
