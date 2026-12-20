//! `NexusImageSource` on small synthetic HDF5 files (docs/ingest.md §3): supported layouts
//! decode exactly, and every unsupported layout aborts with an error naming the rule.

use std::ffi::CString;
use std::path::{Path, PathBuf};

use dx2rs::image::{ImageBuf, ImageSource, NexusImageSource};
use quicken_codecs::bslz4;
use quicken_h5io::File;
use quicken_h5io::chunk::{dcpl_with_filter, disable_filter_plugins, write_chunk};
use quicken_h5io::hdf5::dataset::DatasetCreate;
use quicken_h5io::hdf5::dataset::Layout;
use quicken_h5io::hdf5::{self, Hyperslab};

const N: usize = 3;
const H: usize = 16;
const W: usize = 24;
/// Bitshuffle compression codes (the filter's last parameter).
const LZ4: u32 = 2;
const ZSTD: u32 = 3;

fn tmp(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("image_layouts");
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn frame(i: usize) -> Vec<u16> {
    (0..H * W)
        .map(|p| {
            if p == 5 {
                65535
            } else {
                ((p * 7 + i * 1000) % 300) as u16
            }
        })
        .collect()
}

fn bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Without filter plugins, creating a dataset with the bitshuffle filter stores the
/// parameters as given and calls no plugin code.
fn without_filter_plugins() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| disable_filter_plugins(bslz4::FILTER_ID as i32).unwrap());
}

/// A u16 dataset with the bitshuffle filter (version 0.4, 2-byte elements, default block
/// size, `compression`); chunks are written pre-compressed.
fn filtered(
    f: &hdf5::File,
    name: &str,
    shape: (usize, usize, usize),
    chunk: (usize, usize, usize),
    compression: u32,
) -> hdf5::Dataset {
    without_filter_plugins();
    let dcpl = dcpl_with_filter(bslz4::FILTER_ID as i32, &[0, 4, 2, 0, compression]).unwrap();
    f.new_dataset::<u16>()
        .set_dcpl(&dcpl)
        .shape(shape)
        .chunk(chunk)
        .create(name)
        .unwrap()
}

/// A `(n, H, W)` u16 dataset, chunked per frame with the bitshuffle/LZ4 filter, holding
/// frames `first..first + n`.
fn write_source(f: &hdf5::File, name: &str, n: usize, first: usize) {
    let ds = filtered(f, name, (n, H, W), (1, H, W), LZ4);
    for i in 0..n {
        let c = bslz4::encode(&bytes(&frame(first + i)), 2, 0);
        write_chunk(&ds, &[i as u64, 0, 0], 0, &c).unwrap();
    }
}

fn open(path: &Path, data: &str) -> Result<NexusImageSource, String> {
    let f = File::open(path).map_err(|e| e.to_string())?;
    NexusImageSource::from_dataset(&f, data, Some(16)).map_err(|e| e.0)
}

fn assert_frames(src: &NexusImageSource, n: usize) {
    assert_eq!(src.n_images(), n);
    assert_eq!(src.shape(), (H, W));
    for i in 0..n {
        assert_eq!(src.image(i).unwrap(), ImageBuf::U16(frame(i)), "frame {i}");
    }
    let (direct, sources) = src.direct_read_sources();
    assert_eq!(
        direct, sources,
        "every source reads its chunks without HDF5"
    );
}

fn assert_rejects(path: &Path, data: &str, needle: &str) {
    match open(path, data) {
        Ok(_) => panic!("{data}: accepted; expected an error containing {needle:?}"),
        Err(e) => assert!(e.contains(needle), "{data}: error {e:?} lacks {needle:?}"),
    }
}

#[test]
fn chunked_dataset() {
    let p = tmp("chunked.h5");
    let f = hdf5::File::create(&p).unwrap();
    write_source(&f, "data", N, 0);
    drop(f);
    let src = open(&p, "data").unwrap();
    assert_frames(&src, N);
    let m = src.value_map();
    let v = m.values(&src.image(0).unwrap());
    assert_eq!(v[5], -1, "65535 at bit depth 16 is masked");
}

#[test]
fn unfiltered_chunked_dataset() {
    let p = tmp("unfiltered.h5");
    let f = hdf5::File::create(&p).unwrap();
    let ds = f
        .new_dataset::<u16>()
        .shape((N, H, W))
        .chunk((1, H, W))
        .create("data")
        .unwrap();
    for i in 0..N {
        write_chunk(&ds, &[i as u64, 0, 0], 0, &bytes(&frame(i))).unwrap();
    }
    drop(f);
    assert_frames(&open(&p, "data").unwrap(), N);
}

#[test]
fn raw_chunk_with_optional_filter_skipped() {
    let p = tmp("skipped.h5");
    let f = hdf5::File::create(&p).unwrap();
    write_source(&f, "data", N, 0);
    let ds = f.dataset("data").unwrap();
    // Frame 1 stored unfiltered (filter mask bit 0), as HDF5 does when an optional
    // filter fails.
    write_chunk(&ds, &[1, 0, 0], 1, &bytes(&frame(1))).unwrap();
    drop((ds, f));
    assert_frames(&open(&p, "data").unwrap(), N);
}

#[test]
fn whole_frame_vds_with_external_links() {
    // The DLS layout: VDS sources "." + data_00000N, external links to the data files.
    let d1 = tmp("vds_000001.h5");
    let d2 = tmp("vds_000002.h5");
    write_source(&hdf5::File::create(&d1).unwrap(), "data", 2, 0);
    write_source(&hdf5::File::create(&d2).unwrap(), "data", 1, 2);
    let p = tmp("vds_master.h5");
    let f = hdf5::File::create(&p).unwrap();
    f.link_external("vds_000001.h5", "data", "data_000001")
        .unwrap();
    f.link_external("vds_000002.h5", "data", "data_000002")
        .unwrap();
    f.new_dataset::<u16>()
        .shape((N, H, W))
        .layout(Layout::Virtual)
        .virtual_map(
            ".",
            "/data_000001",
            (2, H, W),
            (.., .., ..),
            (N, H, W),
            (0..2, .., ..),
        )
        .virtual_map(
            ".",
            "/data_000002",
            (1, H, W),
            (.., .., ..),
            (N, H, W),
            (2..3, .., ..),
        )
        .create("data")
        .unwrap();
    drop(f);
    assert_frames(&open(&p, "data").unwrap(), N);
}

#[test]
fn vds_with_direct_file_names_and_offset_source() {
    // Sources named directly (not "."), and a source range not starting at frame 0.
    let d = tmp("direct_src.h5");
    write_source(&hdf5::File::create(&d).unwrap(), "frames", 5, 0);
    let p = tmp("direct_master.h5");
    let f = hdf5::File::create(&p).unwrap();
    f.new_dataset::<u16>()
        .shape((N, H, W))
        .layout(Layout::Virtual)
        .virtual_map(
            "direct_src.h5",
            "frames",
            (5, H, W),
            (0..N, .., ..),
            (N, H, W),
            (.., .., ..),
        )
        .create("data")
        .unwrap();
    drop(f);
    assert_frames(&open(&p, "data").unwrap(), N);
}

#[test]
fn rejects_contiguous() {
    let p = tmp("contiguous.h5");
    let f = hdf5::File::create(&p).unwrap();
    f.new_dataset::<u16>()
        .shape((N, H, W))
        .create("data")
        .unwrap();
    drop(f);
    assert_rejects(&p, "data", "Contiguous layout");
}

#[test]
fn rejects_sub_frame_chunks() {
    let p = tmp("subframe.h5");
    let f = hdf5::File::create(&p).unwrap();
    filtered(&f, "data", (N, H, W), (1, H / 2, W), LZ4);
    drop(f);
    assert_rejects(&p, "data", "only one chunk per frame");
}

#[test]
fn rejects_other_filters() {
    let p = tmp("filters.h5");
    let f = hdf5::File::create(&p).unwrap();
    f.new_dataset::<u16>()
        .shape((N, H, W))
        .chunk((1, H, W))
        .deflate(4)
        .create("deflate")
        .unwrap();
    filtered(&f, "bitshuffle_zstd", (N, H, W), (1, H, W), ZSTD);
    drop(f);
    for name in ["deflate", "bitshuffle_zstd"] {
        assert_rejects(&p, name, "only bitshuffle with LZ4");
    }
}

#[test]
fn rejects_split_frame_vds() {
    // Two sources each supplying half of every frame's rows (a module mosaic).
    let d = tmp("half.h5");
    let f = hdf5::File::create(&d).unwrap();
    filtered(&f, "data", (N, H / 2, W), (1, H / 2, W), LZ4);
    drop(f);
    let p = tmp("split_master.h5");
    let f = hdf5::File::create(&p).unwrap();
    f.new_dataset::<u16>()
        .shape((N, H, W))
        .layout(Layout::Virtual)
        .virtual_map(
            "half.h5",
            "data",
            (N, H / 2, W),
            (.., .., ..),
            (N, H, W),
            (.., 0..H / 2, ..),
        )
        .virtual_map(
            "half.h5",
            "data",
            (N, H / 2, W),
            (.., .., ..),
            (N, H, W),
            (.., H / 2..H, ..),
        )
        .create("data")
        .unwrap();
    drop(f);
    assert_rejects(&p, "data", "frames split across sources");
}

#[test]
fn rejects_strided_vds() {
    let d = tmp("strided_src.h5");
    write_source(&hdf5::File::create(&d).unwrap(), "data", 2, 0);
    let p = tmp("strided_master.h5");
    let f = hdf5::File::create(&p).unwrap();
    let every_other = Hyperslab::try_new(ndarray::s![0..4;2, .., ..]).unwrap();
    f.new_dataset::<u16>()
        .shape((4, H, W))
        .layout(Layout::Virtual)
        .virtual_map(
            "strided_src.h5",
            "data",
            (2, H, W),
            (.., .., ..),
            (4, H, W),
            every_other,
        )
        .create("data")
        .unwrap();
    drop(f);
    assert_rejects(&p, "data", "strided selection");
}

/// Create `data` in `f` as a VDS mapping frames `0..∞` of `src_file//data` (an unlimited
/// count, as written by a filewriter that is still running) onto frames `0..∞`.
/// hdf5-metno collapses such selections to `ALL` and chunks resizable datasets, so this
/// uses the C API.
fn create_unlimited_vds(f: &hdf5::File, src_file: &str) {
    use hdf5_sys::h5d::{H5Dclose, H5Dcreate2};
    use hdf5_sys::h5p::{H5P_DEFAULT, H5Pset_virtual};
    use hdf5_sys::h5s::{
        H5S_UNLIMITED, H5S_seloper_t, H5Sclose, H5Screate_simple, H5Sselect_hyperslab,
    };
    use hdf5_sys::h5t::H5T_NATIVE_USHORT;
    let dcpl = DatasetCreate::try_new().unwrap();
    let dims = [N as u64, H as u64, W as u64];
    let max = [H5S_UNLIMITED, H as u64, W as u64];
    let (start, stride) = ([0u64; 3], [1u64; 3]);
    let count = [H5S_UNLIMITED, 1, 1];
    let block = [1, H as u64, W as u64];
    let file = CString::new(src_file).unwrap();
    let name = CString::new("data").unwrap();
    hdf5::sync::sync(|| unsafe {
        let space = |select: bool| {
            let sp = H5Screate_simple(3, dims.as_ptr(), max.as_ptr());
            assert!(sp >= 0);
            if select {
                let r = H5Sselect_hyperslab(
                    sp,
                    H5S_seloper_t::H5S_SELECT_SET,
                    start.as_ptr(),
                    stride.as_ptr(),
                    count.as_ptr(),
                    block.as_ptr(),
                );
                assert!(r >= 0);
            }
            sp
        };
        let (v, src, ext) = (space(true), space(true), space(false));
        assert!(H5Pset_virtual(dcpl.id(), v, file.as_ptr(), name.as_ptr(), src) >= 0);
        let ds = H5Dcreate2(
            f.id(),
            name.as_ptr(),
            *H5T_NATIVE_USHORT,
            ext,
            H5P_DEFAULT,
            dcpl.id(),
            H5P_DEFAULT,
        );
        assert!(ds >= 0);
        H5Dclose(ds);
        for sp in [v, src, ext] {
            H5Sclose(sp);
        }
    });
}

#[test]
fn rejects_unlimited_vds() {
    let d = tmp("unlimited_src.h5");
    write_source(&hdf5::File::create(&d).unwrap(), "data", N, 0);
    let p = tmp("unlimited_master.h5");
    let f = hdf5::File::create(&p).unwrap();
    create_unlimited_vds(&f, "unlimited_src.h5");
    drop(f);
    assert_rejects(&p, "data", "unlimited selection");
}

#[test]
fn unmapped_frame_is_an_error() {
    let d = tmp("gap_src.h5");
    write_source(&hdf5::File::create(&d).unwrap(), "data", 2, 0);
    let p = tmp("gap_master.h5");
    let f = hdf5::File::create(&p).unwrap();
    f.new_dataset::<u16>()
        .shape((N, H, W))
        .layout(Layout::Virtual)
        .virtual_map(
            "gap_src.h5",
            "data",
            (2, H, W),
            (.., .., ..),
            (N, H, W),
            (0..2, .., ..),
        )
        .create("data")
        .unwrap();
    drop(f);
    let src = open(&p, "data").unwrap();
    assert!(src.image(1).is_ok());
    let e = src.image(2).unwrap_err().0;
    assert!(e.contains("not mapped"), "{e}");
}

#[test]
fn unwritten_chunk_is_an_error() {
    let p = tmp("unwritten.h5");
    let f = hdf5::File::create(&p).unwrap();
    let ds = filtered(&f, "data", (N, H, W), (1, H, W), LZ4);
    let c = bslz4::encode(&bytes(&frame(0)), 2, 0);
    write_chunk(&ds, &[0, 0, 0], 0, &c).unwrap();
    drop((ds, f));
    let src = open(&p, "data").unwrap();
    assert!(src.image(0).is_ok());
    let e = src.image(1).unwrap_err().0;
    assert!(e.contains("not written"), "{e}");
}

fn nx_group(parent: &hdf5::Group, name: &str, class: &str) -> hdf5::Group {
    let g = parent.create_group(name).unwrap();
    let v: hdf5::types::VarLenUnicode = class.parse().unwrap();
    g.new_attr::<hdf5::types::VarLenUnicode>()
        .create("NX_class")
        .unwrap()
        .write_scalar(&v)
        .unwrap();
    g
}

/// An Eiger filewriter master (`detectorSpecific/eiger_fw_version`, no VDS): NXdata
/// holds `data_000001`, `data_000002` as external links to one data file each, which
/// dxtbx concatenates in name order (`FormatNXmxEigerFilewriter`). A `data_000002`
/// sorted after `data_000001` regardless of creation order, and other NXdata members
/// left out.
#[test]
fn eiger_filewriter_data_files_concatenate() {
    let dir = tmp("filewriter");
    std::fs::create_dir_all(&dir).unwrap();
    for (name, n, first) in [("fw_data_000001.h5", 3, 0), ("fw_data_000002.h5", 2, 3)] {
        let f = hdf5::File::create(dir.join(name)).unwrap();
        write_source(&f, "data", n, first);
    }
    let p = dir.join("fw_master.h5");
    let f = hdf5::File::create(&p).unwrap();
    let entry = nx_group(&f, "entry", "NXentry");
    let v: hdf5::types::VarLenUnicode = "NXmx".parse().unwrap();
    entry
        .new_dataset::<hdf5::types::VarLenUnicode>()
        .create("definition")
        .unwrap()
        .write_scalar(&v)
        .unwrap();
    let inst = nx_group(&entry, "instrument", "NXinstrument");
    let det = nx_group(&inst, "detector", "NXdetector");
    nx_group(&inst, "beam", "NXbeam");
    let spec = nx_group(&det, "detectorSpecific", "NXcollection");
    let fw: hdf5::types::VarLenUnicode = "release-2020.2.6".parse().unwrap();
    spec.new_dataset::<hdf5::types::VarLenUnicode>()
        .create("eiger_fw_version")
        .unwrap()
        .write_scalar(&fw)
        .unwrap();
    det.new_dataset::<u32>()
        .create("bit_depth_image")
        .unwrap()
        .write_scalar(&16u32)
        .unwrap();
    let data = nx_group(&entry, "data", "NXdata");
    data.link_external("fw_data_000002.h5", "data", "data_000002")
        .unwrap();
    data.link_external("fw_data_000001.h5", "data", "data_000001")
        .unwrap();
    data.new_dataset::<f64>().shape(5).create("omega").unwrap();
    drop((data, spec, det, inst, entry, f));
    let src = NexusImageSource::open(&p).unwrap();
    assert_frames(&src, 5);
}
