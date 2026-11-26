//! `quicken_nxsubset::write` on small synthetic DLS-shaped NeXus files: a master whose
//! `data` is a VDS over external links to two data files, scan axes hard-linked between
//! `NXtransformations` and `NXdata`.

use std::path::{Path, PathBuf};

use quicken_h5io::hdf5::{self, Group, dataset::Layout, types::VarLenUnicode};
use quicken_nxsubset::{Block, ORIGINAL_IMAGE, write};

const H: usize = 4;
const W: usize = 5;

fn dir(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("nxsubset")
        .join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn frame(i: usize) -> Vec<u16> {
    (0..H * W).map(|p| (i * 100 + p) as u16).collect()
}

fn class(g: &Group, c: &str) {
    let v: VarLenUnicode = c.parse().unwrap();
    g.new_attr::<VarLenUnicode>()
        .create("NX_class")
        .unwrap()
        .write_scalar(&v)
        .unwrap();
}

fn attr(ds: &hdf5::Dataset, name: &str, value: &str) {
    let v: VarLenUnicode = value.parse().unwrap();
    ds.new_attr::<VarLenUnicode>()
        .create(name)
        .unwrap()
        .write_scalar(&v)
        .unwrap();
}

/// A data file of frames `first..first + n`, chunked per frame, uncompressed.
fn data_file(path: &Path, n: usize, first: usize) {
    let f = hdf5::File::create(path).unwrap();
    let v: Vec<u16> = (first..first + n).flat_map(frame).collect();
    f.new_dataset_builder()
        .chunk((1, H, W))
        .with_data(&ndarray::Array3::from_shape_vec((n, H, W), v).unwrap())
        .create("data")
        .unwrap();
}

/// A master of 10 frames: 6 in `m_000001.h5`, 4 in `m_000002.h5`. `extra` adds an
/// unknown per-frame dataset.
fn master(d: &Path, extra: bool) -> PathBuf {
    data_file(&d.join("m_000001.h5"), 6, 0);
    data_file(&d.join("m_000002.h5"), 4, 6);
    let p = d.join("m.nxs");
    let f = hdf5::File::create(&p).unwrap();
    let entry = f.create_group("entry").unwrap();
    class(&entry, "NXentry");
    let data = entry.create_group("data").unwrap();
    class(&data, "NXdata");
    data.link_external("m_000001.h5", "data", "data_000001")
        .unwrap();
    data.link_external("m_000002.h5", "data", "data_000002")
        .unwrap();
    let ds = data
        .new_dataset::<u16>()
        .shape((10, H, W))
        .layout(Layout::Virtual)
        .virtual_map(
            ".",
            "/entry/data/data_000001",
            (6, H, W),
            (.., .., ..),
            (10, H, W),
            (0..6, .., ..),
        )
        .virtual_map(
            ".",
            "/entry/data/data_000002",
            (4, H, W),
            (.., .., ..),
            (10, H, W),
            (6..10, .., ..),
        )
        .create("data")
        .unwrap();
    attr(&ds, "long_name", "frames");
    let sample = entry.create_group("sample").unwrap();
    class(&sample, "NXsample");
    let t = sample.create_group("transformations").unwrap();
    class(&t, "NXtransformations");
    let omega: Vec<f64> = (0..10).map(|i| i as f64 * 0.5).collect();
    let o = t
        .new_dataset_builder()
        .with_data(&omega)
        .create("omega")
        .unwrap();
    attr(&o, "units", "deg");
    attr(&o, "transformation_type", "rotation");
    o.new_attr::<f64>()
        .shape(3)
        .create("vector")
        .unwrap()
        .write(&[-1.0, 0.0, 0.0])
        .unwrap();
    let sam_x: Vec<f32> = (0..10).map(|i| i as f32).collect();
    t.new_dataset_builder()
        .with_data(&sam_x)
        .create("sam_x")
        .unwrap();
    data.link_hard("/entry/sample/transformations/omega", "omega")
        .unwrap();
    let det = entry.create_group("instrument").unwrap();
    let module = det.create_group("module").unwrap();
    class(&module, "NXdetector_module");
    module
        .new_dataset_builder()
        .with_data(&[0i64, 0])
        .create("data_origin")
        .unwrap();
    if extra {
        det.new_dataset_builder()
            .with_data(&[0u8; 10])
            .create("count_time")
            .unwrap();
    }
    p
}

fn read_f64(f: &hdf5::File, path: &str) -> Vec<f64> {
    f.dataset(path).unwrap().read_raw().unwrap()
}

#[test]
fn subset_of_a_dls_master() {
    let d = dir("dls");
    let input = master(&d, false);
    let out = d.join("sub.nxs");
    let frames = [1, 2, 3, 5, 6, 9];
    let r = write(&input, &out, &frames).unwrap();
    let b = |file: &str, src, dst, len| Block {
        file: file.into(),
        dataset: "data".into(),
        src_shape: vec![
            if file == "m_000001.h5" { 6 } else { 4 },
            H as u64,
            W as u64,
        ],
        src,
        dst,
        len,
    };
    // 1-3 and 5 are not consecutive; 5 and 6 are, but cross a file boundary.
    assert_eq!(
        r.blocks,
        [
            b("m_000001.h5", 1, 0, 3),
            b("m_000001.h5", 5, 3, 1),
            b("m_000002.h5", 0, 4, 1),
            b("m_000002.h5", 3, 5, 1),
        ]
    );
    let mut pf = r.per_frame.clone();
    pf.sort();
    assert_eq!(
        pf,
        ["/entry/data/omega", "/entry/sample/transformations/sam_x"]
    );

    // Read from another working directory: the VDS's relative sources resolve against
    // the master's folder.
    let f = hdf5::File::open(&out).unwrap();
    let data = f.dataset("/entry/data/data").unwrap();
    assert_eq!(data.shape(), [6, H, W]);
    let v: Vec<u16> = data.read_raw().unwrap();
    let want: Vec<u16> = frames.iter().flat_map(|&i| frame(i)).collect();
    assert_eq!(v, want);
    let long_name: VarLenUnicode = data.attr("long_name").unwrap().read_scalar().unwrap();
    assert_eq!(long_name.as_str(), "frames");

    let omega = read_f64(&f, "/entry/sample/transformations/omega");
    assert_eq!(omega, [0.5, 1.0, 1.5, 2.5, 3.0, 4.5]);
    assert_eq!(read_f64(&f, "/entry/data/omega"), omega);
    // Still one object under both names, with its attributes.
    let a = f.dataset("/entry/data/omega").unwrap().loc_info().unwrap();
    let b = f
        .dataset("/entry/sample/transformations/omega")
        .unwrap()
        .loc_info()
        .unwrap();
    assert_eq!(a.token, b.token);
    let o = f.dataset("/entry/data/omega").unwrap();
    let units: VarLenUnicode = o.attr("units").unwrap().read_scalar().unwrap();
    assert_eq!(units.as_str(), "deg");
    let vector: Vec<f64> = o.attr("vector").unwrap().read_raw().unwrap();
    assert_eq!(vector, [-1.0, 0.0, 0.0]);
    let sam_x = f.dataset("/entry/sample/transformations/sam_x").unwrap();
    assert_eq!(sam_x.dtype().unwrap().size(), 4, "keeps f32");
    assert_eq!(
        read_f64(&f, "/entry/sample/transformations/sam_x"),
        [1.0, 2.0, 3.0, 5.0, 6.0, 9.0]
    );
    let original: Vec<i64> = f
        .dataset(&format!("/entry/data/{ORIGINAL_IMAGE}"))
        .unwrap()
        .read_raw()
        .unwrap();
    assert_eq!(original, [2, 3, 4, 6, 7, 10]);
    assert_eq!(
        read_f64(&f, "/entry/instrument/module/data_origin"),
        [0.0, 0.0]
    );
    drop((data, o, sam_x, f));

    // A subset of the subset keeps the first file's image numbers.
    let out2 = d.join("sub2.nxs");
    let r2 = write(&out, &out2, &[0, 4]).unwrap();
    assert_eq!(r2.blocks.len(), 2);
    let f = hdf5::File::open(&out2).unwrap();
    let v: Vec<u16> = f.dataset("/entry/data/data").unwrap().read_raw().unwrap();
    assert_eq!(v, [frame(1), frame(6)].concat());
    let original: Vec<i64> = f
        .dataset(&format!("/entry/data/{ORIGINAL_IMAGE}"))
        .unwrap()
        .read_raw()
        .unwrap();
    assert_eq!(original, [2, 7]);
}

#[test]
fn reads_from_another_working_directory() {
    let d = dir("cwd");
    let input = master(&d, false);
    let out = d.join("sub.nxs");
    write(&input, &out, &[7, 8]).unwrap();
    let elsewhere = dir("cwd_elsewhere");
    let prev = std::env::current_dir().unwrap();
    std::env::set_current_dir(&elsewhere).unwrap();
    let f = hdf5::File::open(&out).unwrap();
    let v: hdf5::Result<Vec<u16>> = f.dataset("/entry/data/data").unwrap().read_raw();
    std::env::set_current_dir(prev).unwrap();
    assert_eq!(v.unwrap(), [frame(7), frame(8)].concat());
}

#[test]
fn refuses_unknown_per_frame_datasets() {
    let d = dir("unknown");
    let input = master(&d, true);
    let e = write(&input, &d.join("sub.nxs"), &[0]).unwrap_err();
    assert!(e.0.contains("/entry/instrument/count_time"), "{e}");
    assert!(!d.join("sub.nxs").exists());
}

#[test]
fn refuses_other_folders_and_linked_files() {
    let d = dir("where");
    let input = master(&d, false);
    let other = dir("where_other");
    let e = write(&input, &other.join("sub.nxs"), &[0]).unwrap_err();
    assert!(e.0.contains("input's folder"), "{e}");
    for f in ["m.nxs", "m_000001.h5"] {
        let e = write(&input, &d.join(f), &[0]).unwrap_err();
        assert!(e.0.contains("refusing to overwrite"), "{f}: {e}");
    }
    assert!(write(&input, &d.join("x.nxs"), &[10]).is_err());
    assert!(write(&input, &d.join("x.nxs"), &[2, 1]).is_err());
}

#[test]
fn refuses_inline_image_data() {
    let d = dir("inline");
    let p = d.join("inline.nxs");
    let f = hdf5::File::create(&p).unwrap();
    let entry = f.create_group("entry").unwrap();
    class(&entry, "NXentry");
    let data = entry.create_group("data").unwrap();
    class(&data, "NXdata");
    data.new_dataset::<u16>()
        .shape((3, H, W))
        .create("data")
        .unwrap();
    drop((data, entry, f));
    let e = write(&p, &d.join("sub.nxs"), &[0]).unwrap_err();
    assert!(e.0.contains("inline"), "{e}");
}
