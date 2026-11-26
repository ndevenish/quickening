//! Write a NeXus file holding a subset of another's frames (`quicken screen`
//! `output.nxs`, docs/spotfinding.md §4).
//!
//! The output is a byte copy of the input master file, in the same folder so that its
//! relative external links (`_meta.h5`, data files) stay valid, edited in place:
//!
//! - the image dataset becomes a virtual dataset over only the selected frames, mapped
//!   straight to the underlying data files (never VDS on VDS), one mapping per run of
//!   frames that is consecutive in one source;
//! - every per-frame array (scan axes, grid positions: datasets in `NXtransformations`
//!   or `NXdata` whose length is the frame count) is cut to the same frames. Any other
//!   dataset of that length is an error rather than a guess;
//! - `NXdata/original_image` records the 1-based image number in the original file of
//!   each frame (subsetting a subset keeps the first file's numbers).
//!
//! Replaced datasets keep their attributes and every hard-linked name. HDF5 does not
//! reclaim the unlinked space, a few KB for a master file without image data (one with
//! image data inline is refused).
//!
//! This crate knows HDF5 and NeXus only. Whether a subset is meaningful (it is not for
//! a rotation sweep) is the caller's decision.

use std::ffi::{CStr, CString, c_char, c_void};
use std::fmt;
use std::path::{Path, PathBuf};

use hdf5_sys::h5::{H5_index_t, H5_iter_order_t, herr_t, hsize_t};
use hdf5_sys::h5a::{
    H5Acreate2, H5Aget_name, H5Aget_space, H5Aget_type, H5Aopen_by_idx, H5Aread, H5Awrite,
};
use hdf5_sys::h5d::{
    H5D_fill_value_t, H5Dcreate2, H5Dget_create_plist, H5Dget_space, H5Dget_type, H5Dopen2,
    H5Dread, H5Dwrite,
};
use hdf5_sys::h5i::{H5Idec_ref, hid_t};
use hdf5_sys::h5l::{H5L_info2_t, H5L_type_t, H5Lcreate_hard, H5Ldelete, H5Lvisit2};
use hdf5_sys::h5o::{
    H5O_INFO_BASIC, H5O_INFO_NUM_ATTRS, H5O_info2_t, H5O_token_t, H5O_type_t, H5Oget_info_by_name3,
    H5Oget_info3,
};
use hdf5_sys::h5p::{
    H5P_CLS_DATASET_CREATE, H5P_DEFAULT, H5Pcreate, H5Pfill_value_defined, H5Pget_fill_value,
    H5Pset_fill_value, H5Pset_virtual,
};
use hdf5_sys::h5s::{
    H5S_ALL, H5S_seloper_t, H5Screate_simple, H5Sget_simple_extent_dims,
    H5Sget_simple_extent_ndims, H5Sget_simple_extent_npoints, H5Sselect_hyperslab,
};
use hdf5_sys::h5t::{
    H5T_class_t, H5T_direction_t, H5Tdetect_class, H5Tget_class, H5Tget_native_type, H5Tget_size,
    H5Tis_variable_str, H5Treclaim,
};
use quicken_h5io::chunk::{self, Layout, Selection, VdsMapping};
use quicken_h5io::{self as h5, hdf5};

/// The dataset beside the image data that records original image numbers.
pub const ORIGINAL_IMAGE: &str = "original_image";

/// Why the subset could not be written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<h5::Error> for Error {
    fn from(e: h5::Error) -> Error {
        Error(e.to_string())
    }
}

type Result<T> = std::result::Result<T, Error>;

fn fail<T>(m: impl Into<String>) -> Result<T> {
    Err(Error(m.into()))
}

/// What [`write`] wrote.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Report {
    /// Frames in the output.
    pub n_frames: usize,
    /// The new VDS's mappings.
    pub blocks: Vec<Block>,
    /// The per-frame arrays cut to the selected frames (one name each).
    pub per_frame: Vec<String>,
}

/// One mapping of the output VDS: output frames `dst..dst + len` are frames
/// `src..src + len` of `dataset` in `file` (as stored: relative to the master's folder).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    pub file: String,
    pub dataset: String,
    /// The source dataset's extent, as the input's mapping recorded it.
    pub src_shape: Vec<u64>,
    pub src: u64,
    pub dst: u64,
    pub len: u64,
}

/// Input frames `start..start + len` are `src..src + len` of a source dataset.
#[derive(Debug, Clone)]
struct Run {
    start: u64,
    len: u64,
    file: String,
    dataset: String,
    src_shape: Vec<u64>,
    src: u64,
}

/// What the input holds, found before anything is written.
#[derive(Debug)]
struct Plan {
    n_images: u64,
    /// Rows and columns of a frame.
    frame: (u64, u64),
    nxdata: String,
    /// Every name of the image dataset.
    data: Vec<String>,
    runs: Vec<Run>,
    /// Every name of each per-frame array.
    per_frame: Vec<Vec<String>>,
    /// Files the input links to (external links, VDS sources), which the output must
    /// not overwrite.
    linked: Vec<PathBuf>,
}

/// Write `output`: `input` with only `frames` (0-based, strictly increasing). `output`
/// must be in `input`'s folder; an existing file is replaced, unless the input links
/// to it.
pub fn write(input: &Path, output: &Path, frames: &[usize]) -> Result<Report> {
    if frames.is_empty() {
        return fail("no frames selected");
    }
    if !frames.windows(2).all(|w| w[0] < w[1]) {
        return fail("the selected frames must be strictly increasing");
    }
    let dir = folder(input)?;
    if folder(output)? != dir {
        return fail(format!(
            "{}: must be in the input's folder ({}), so that the input's relative links \
             stay valid",
            output.display(),
            dir.display()
        ));
    }
    let plan = hdf5::sync::sync(|| make_plan(input))?;
    let last = *frames.last().expect("not empty") as u64;
    if last >= plan.n_images {
        return fail(format!(
            "frame {last} selected, but {} has {} frames",
            input.display(),
            plan.n_images
        ));
    }
    if let Ok(out) = output.canonicalize()
        && (out == input.canonicalize().map_err(|e| io(input, e))? || plan.linked.contains(&out))
    {
        return fail(format!(
            "{}: refusing to overwrite the input or a file it links to",
            output.display()
        ));
    }
    let blocks = blocks(&plan.runs, frames)?;
    std::fs::copy(input, output).map_err(|e| io(output, e))?;
    let r = hdf5::sync::sync(|| apply(input, output, &plan, &blocks, frames));
    if r.is_err() {
        let _ = std::fs::remove_file(output);
    }
    r?;
    Ok(Report {
        n_frames: frames.len(),
        blocks,
        per_frame: plan.per_frame.iter().map(|p| p[0].clone()).collect(),
    })
}

fn io(p: &Path, e: std::io::Error) -> Error {
    Error(format!("{}: {e}", p.display()))
}

/// The canonical folder holding `p` (which need not exist).
fn folder(p: &Path) -> Result<PathBuf> {
    let parent = match p.parent() {
        Some(d) if !d.as_os_str().is_empty() => d,
        _ => Path::new("."),
    };
    parent.canonicalize().map_err(|e| io(parent, e))
}

fn join(group: &str, name: &str) -> String {
    if group.ends_with('/') {
        format!("{group}{name}")
    } else {
        format!("{group}/{name}")
    }
}

fn split(path: &str) -> (&str, &str) {
    match path.rfind('/') {
        Some(0) => ("/", &path[1..]),
        Some(i) => (&path[..i], &path[i + 1..]),
        None => (".", path),
    }
}

/// `(first frame, frame count)` of a selection covering whole `frame`-sized frames.
fn whole_frames(
    sel: &Selection,
    extent: &[u64],
    frame: (u64, u64),
) -> std::result::Result<(u64, u64), String> {
    let dims: Vec<(u64, u64)> = match sel {
        Selection::All => extent.iter().map(|&e| (0, e)).collect(),
        Selection::Regular(s) => {
            let mut out = Vec::new();
            for d in 0..s.start.len() {
                let Some(count) = s.count[d] else {
                    return Err("an unlimited selection".into());
                };
                if count > 1 && s.stride[d] != s.block[d] {
                    return Err(format!("a strided selection in dimension {d}"));
                }
                out.push((s.start[d], count * s.block[d]));
            }
            out
        }
        Selection::Other(what) => return Err(what.clone()),
    };
    if dims.len() != 3 || dims[1] != (0, frame.0) || dims[2] != (0, frame.1) {
        return Err(format!("a selection {dims:?} that is not of whole frames"));
    }
    Ok(dims[0])
}

fn make_plan(input: &Path) -> Result<Plan> {
    let file = h5::File::open(input)?;
    let dir = input.parent().unwrap_or(Path::new("."));
    let root = file.root();
    let Some(entry) = h5::children_of_class(&root, "NXentry")?.into_iter().next() else {
        return fail(format!("{}: no NXentry", input.display()));
    };
    let Some(nxdata) = h5::children_of_class(&entry, "NXdata")?.into_iter().next() else {
        return fail(format!("{}: no NXdata", input.display()));
    };
    let signal = h5::attr_string(&nxdata, "signal")
        .ok()
        .flatten()
        .unwrap_or_else(|| "data".into());
    let data_path = join(&nxdata.name(), &signal);
    let ds = file.dataset(&data_path)?;
    let shape: Vec<u64> = ds.shape().iter().map(|&x| x as u64).collect();
    let [n_images, h, w] = shape[..] else {
        return fail(format!(
            "{data_path}: image data of shape {shape:?}; only (N, H, W) is supported"
        ));
    };
    let frame = (h, w);
    let inline = || {
        fail(format!(
            "{}: the master file holds image data inline ({data_path}); only files whose \
             data is in separate files are supported",
            input.display()
        ))
    };

    let mut linked: Vec<PathBuf> = h5::external_links(&file)
        .into_iter()
        .map(|(_, _, f)| dir.join(f))
        .collect();
    let runs = if let Some((f, obj)) = h5::external_link(&nxdata, &signal) {
        vec![Run {
            start: 0,
            len: n_images,
            file: f,
            dataset: obj,
            src_shape: shape.clone(),
            src: 0,
        }]
    } else if chunk::layout(&ds)? == Layout::Virtual {
        let mut runs = Vec::new();
        for (i, m) in chunk::virtual_mappings(&ds)?.into_iter().enumerate() {
            runs.push(
                run_of(&file, &shape, frame, &m)
                    .map_err(|e| Error(format!("{data_path}: VDS mapping {i}: {e}")))?,
            );
            if m.file != "." {
                linked.push(dir.join(&m.file));
            }
        }
        runs.sort_by_key(|r| r.start);
        runs
    } else {
        return inline();
    };
    if runs.iter().any(|r| r.file == ".") {
        return inline();
    }
    let linked = linked
        .into_iter()
        .filter_map(|p| p.canonicalize().ok())
        .collect();

    // Every dataset, by object, with all its names.
    let objects = datasets(&file)?;
    let data_token = token(&file, &data_path).ok();
    let mut data = vec![data_path.clone()];
    let mut per_frame = Vec::new();
    let mut unknown = Vec::new();
    let mut classes: Vec<(String, Option<String>)> = Vec::new();
    let mut class_of = |group: &str| -> Option<String> {
        if let Some((_, c)) = classes.iter().find(|(g, _)| g == group) {
            return c.clone();
        }
        let c = file.group(group).ok().and_then(|g| h5::nx_class(&g));
        classes.push((group.to_string(), c.clone()));
        c
    };
    for (tok, names) in objects {
        if Some(tok) == data_token {
            data = names;
            continue;
        }
        let Ok(d) = file.dataset(&names[0]) else {
            continue;
        };
        if d.shape().first().map(|&x| x as u64) != Some(n_images) {
            continue;
        }
        let parents: Vec<Option<String>> = names.iter().map(|p| class_of(split(p).0)).collect();
        let is = |c: &str| parents.iter().any(|p| p.as_deref() == Some(c));
        if is("NXtransformations") || is("NXdata") {
            per_frame.push(names);
        } else if !parents
            .iter()
            .all(|p| p.as_deref() == Some("NXdetector_module"))
        {
            unknown.push(names[0].clone());
        }
    }
    if !unknown.is_empty() {
        return fail(format!(
            "{}: datasets of length {n_images} (the frame count) that are not scan axes \
             or NXdata fields: {}; not subsetting them could leave mismatched lengths",
            input.display(),
            unknown.join(", ")
        ));
    }
    Ok(Plan {
        n_images,
        frame,
        nxdata: nxdata.name(),
        data,
        runs,
        per_frame,
        linked,
    })
}

/// A VDS mapping as a run of whole frames from a dataset outside the master file
/// (`file` stays `.` when the source is in the master itself).
fn run_of(
    file: &h5::File,
    shape: &[u64],
    frame: (u64, u64),
    m: &VdsMapping,
) -> std::result::Result<Run, String> {
    if m.file.contains('%') || m.dataset.contains('%') {
        return Err("printf-style source names are not supported".into());
    }
    let (start, len) = whole_frames(&m.vds, shape, frame)?;
    // An `All` source selection records no extent; it is the whole source, which must
    // then hold exactly the mapped frames.
    let src_shape = match m.src {
        Selection::All => vec![len, frame.0, frame.1],
        _ => m.src_shape.clone(),
    };
    let (src, src_len) = whole_frames(&m.src, &src_shape, frame)?;
    if len != src_len {
        return Err(format!("{len} frames mapped from {src_len}"));
    }
    let (f, dataset) = if m.file == "." {
        // DLS: the source is an external link in the master (data_00000N).
        let (group, name) = split(&m.dataset);
        let g = file.group(group).map_err(|e| e.to_string())?;
        h5::external_link(&g, name).unwrap_or_else(|| (".".into(), m.dataset.clone()))
    } else {
        (m.file.clone(), m.dataset.clone())
    };
    Ok(Run {
        start,
        len,
        file: f,
        dataset,
        src_shape,
        src,
    })
}

/// The output VDS's mappings: runs of `frames` consecutive in one source.
fn blocks(runs: &[Run], frames: &[usize]) -> Result<Vec<Block>> {
    let mut out: Vec<Block> = Vec::new();
    for (dst, &f) in frames.iter().enumerate() {
        let f = f as u64;
        let i = runs.partition_point(|r| r.start + r.len <= f);
        let Some(r) = runs.get(i).filter(|r| r.start <= f) else {
            return fail(format!("frame {f} is not mapped to any source"));
        };
        let src = r.src + f - r.start;
        match out.last_mut() {
            Some(b) if b.file == r.file && b.dataset == r.dataset && b.src + b.len == src => {
                b.len += 1
            }
            _ => out.push(Block {
                file: r.file.clone(),
                dataset: r.dataset.clone(),
                src_shape: r.src_shape.clone(),
                src,
                dst: dst as u64,
                len: 1,
            }),
        }
    }
    Ok(out)
}

// ---- Raw HDF5 -------------------------------------------------------------------------

/// An HDF5 identifier, released on drop.
struct Id(hid_t);

impl Drop for Id {
    fn drop(&mut self) {
        if self.0 >= 0 {
            unsafe { H5Idec_ref(self.0) };
        }
    }
}

fn id(v: hid_t, what: impl FnOnce() -> String) -> Result<Id> {
    if v < 0 { fail(what()) } else { Ok(Id(v)) }
}

fn check(r: herr_t, what: impl FnOnce() -> String) -> Result<()> {
    if r < 0 { fail(what()) } else { Ok(()) }
}

fn cstr(s: &str) -> CString {
    CString::new(s).expect("HDF5 names have no NUL")
}

/// An object's identity in its file (`H5O_token_t`, which is opaque bytes).
type Token = [u8; 16];

fn token_bytes(t: H5O_token_t) -> Token {
    // SAFETY: H5O_token_t is `#[repr(C)]` around `[u8; H5O_MAX_TOKEN_SIZE]` (16).
    unsafe { std::mem::transmute::<H5O_token_t, Token>(t) }
}

fn token(file: &h5::File, path: &str) -> Result<Token> {
    let mut info: H5O_info2_t = unsafe { std::mem::zeroed() };
    let p = cstr(path);
    check(
        unsafe {
            H5Oget_info_by_name3(
                file.inner.id(),
                p.as_ptr(),
                &mut info,
                H5O_INFO_BASIC,
                H5P_DEFAULT,
            )
        },
        || format!("{path}: cannot read object info"),
    )?;
    Ok(token_bytes(info.token))
}

/// Every dataset reachable by hard links (external links are not followed), with all
/// its names, in visit order.
fn datasets(file: &h5::File) -> Result<Vec<(Token, Vec<String>)>> {
    extern "C" fn visit(
        _g: hid_t,
        name: *const c_char,
        info: *const H5L_info2_t,
        data: *mut c_void,
    ) -> herr_t {
        unsafe {
            if (*info).type_ == H5L_type_t::H5L_TYPE_HARD {
                let names = &mut *(data as *mut Vec<String>);
                names.push(format!("/{}", CStr::from_ptr(name).to_string_lossy()));
            }
        }
        0
    }
    let mut links: Vec<String> = Vec::new();
    check(
        unsafe {
            H5Lvisit2(
                file.inner.id(),
                H5_index_t::H5_INDEX_NAME,
                H5_iter_order_t::H5_ITER_INC,
                Some(visit),
                (&mut links as *mut Vec<String>).cast(),
            )
        },
        || format!("{}: cannot walk the file", file.path.display()),
    )?;
    let mut out: Vec<(Token, Vec<String>)> = Vec::new();
    for l in links {
        let mut info: H5O_info2_t = unsafe { std::mem::zeroed() };
        let p = cstr(&l);
        let r = unsafe {
            H5Oget_info_by_name3(
                file.inner.id(),
                p.as_ptr(),
                &mut info,
                H5O_INFO_BASIC,
                H5P_DEFAULT,
            )
        };
        if r < 0 || info.type_ != H5O_type_t::H5O_TYPE_DATASET {
            continue;
        }
        let t = token_bytes(info.token);
        match out.iter_mut().find(|(k, _)| *k == t) {
            Some((_, names)) => names.push(l),
            None => out.push((t, vec![l])),
        }
    }
    Ok(out)
}

fn dims(space: hid_t) -> Vec<hsize_t> {
    unsafe {
        let n = H5Sget_simple_extent_ndims(space).max(0) as usize;
        let mut d = vec![0; n];
        H5Sget_simple_extent_dims(space, d.as_mut_ptr(), std::ptr::null_mut());
        d
    }
}

/// Copy every attribute of `from` to `to`.
fn copy_attrs(from: hid_t, to: hid_t, label: &str) -> Result<()> {
    let mut info: H5O_info2_t = unsafe { std::mem::zeroed() };
    check(
        unsafe { H5Oget_info3(from, &mut info, H5O_INFO_NUM_ATTRS) },
        || format!("{label}: cannot count attributes"),
    )?;
    let dot = cstr(".");
    for i in 0..info.num_attrs {
        let what = || format!("{label}: attribute {i}");
        unsafe {
            let a = id(
                H5Aopen_by_idx(
                    from,
                    dot.as_ptr(),
                    H5_index_t::H5_INDEX_NAME,
                    H5_iter_order_t::H5_ITER_INC,
                    i,
                    H5P_DEFAULT,
                    H5P_DEFAULT,
                ),
                what,
            )?;
            let n = H5Aget_name(a.0, 0, std::ptr::null_mut());
            let mut name = vec![0 as c_char; n.max(0) as usize + 1];
            H5Aget_name(a.0, name.len(), name.as_mut_ptr());
            let t = id(H5Aget_type(a.0), what)?;
            let mem = id(
                H5Tget_native_type(t.0, H5T_direction_t::H5T_DIR_ASCEND),
                what,
            )?;
            let s = id(H5Aget_space(a.0), what)?;
            let npts = H5Sget_simple_extent_npoints(s.0).max(0) as usize;
            let mut buf = vec![0u8; npts * H5Tget_size(mem.0)];
            check(H5Aread(a.0, mem.0, buf.as_mut_ptr().cast()), what)?;
            let b = id(
                H5Acreate2(to, name.as_ptr(), t.0, s.0, H5P_DEFAULT, H5P_DEFAULT),
                what,
            )?;
            let w = H5Awrite(b.0, mem.0, buf.as_ptr().cast());
            if H5Tis_variable_str(mem.0) > 0 || H5Tdetect_class(mem.0, H5T_class_t::H5T_VLEN) > 0 {
                H5Treclaim(mem.0, s.0, H5P_DEFAULT, buf.as_mut_ptr().cast());
            }
            check(w, what)?;
        }
    }
    Ok(())
}

/// Replace the dataset with names `names` by the one `make` creates at `names[0]` (given
/// the old dataset, still open), keeping its attributes and all its names.
fn replace(
    fid: hid_t,
    names: &[String],
    make: impl FnOnce(hid_t, &CStr) -> Result<Id>,
) -> Result<()> {
    let first = cstr(&names[0]);
    let old = id(
        unsafe { H5Dopen2(fid, first.as_ptr(), H5P_DEFAULT) },
        || format!("{}: cannot open", names[0]),
    )?;
    for n in names {
        let c = cstr(n);
        check(unsafe { H5Ldelete(fid, c.as_ptr(), H5P_DEFAULT) }, || {
            format!("{n}: cannot unlink")
        })?;
    }
    let new = make(old.0, &first)?;
    copy_attrs(old.0, new.0, &names[0])?;
    for n in &names[1..] {
        let c = cstr(n);
        check(
            unsafe {
                H5Lcreate_hard(
                    fid,
                    first.as_ptr(),
                    fid,
                    c.as_ptr(),
                    H5P_DEFAULT,
                    H5P_DEFAULT,
                )
            },
            || format!("{n}: cannot link to {}", names[0]),
        )?;
    }
    Ok(())
}

/// A new VDS of `blocks` at `name`, with `old`'s type and fill value.
fn make_vds(fid: hid_t, old: hid_t, name: &CStr, plan: &Plan, blocks: &[Block]) -> Result<Id> {
    let label = || name.to_string_lossy().into_owned();
    let (h, w) = plan.frame;
    let n: u64 = blocks.iter().map(|b| b.len).sum();
    unsafe {
        let t = id(H5Dget_type(old), label)?;
        let dcpl = id(H5Pcreate(*H5P_CLS_DATASET_CREATE), label)?;
        let old_dcpl = id(H5Dget_create_plist(old), label)?;
        let mut fill = H5D_fill_value_t::H5D_FILL_VALUE_UNDEFINED;
        H5Pfill_value_defined(old_dcpl.0, &mut fill);
        if fill == H5D_fill_value_t::H5D_FILL_VALUE_USER_DEFINED {
            let mut v = vec![0u8; H5Tget_size(t.0)];
            check(
                H5Pget_fill_value(old_dcpl.0, t.0, v.as_mut_ptr().cast()),
                label,
            )?;
            check(H5Pset_fill_value(dcpl.0, t.0, v.as_ptr().cast()), label)?;
        }
        let vdims = [n, h, w];
        for b in blocks {
            let what = || format!("{}: mapping {} // {}", label(), b.file, b.dataset);
            let vs = id(H5Screate_simple(3, vdims.as_ptr(), std::ptr::null()), what)?;
            let count = [1, 1, 1];
            let block = [b.len, h, w];
            check(
                H5Sselect_hyperslab(
                    vs.0,
                    H5S_seloper_t::H5S_SELECT_SET,
                    [b.dst, 0, 0].as_ptr(),
                    std::ptr::null(),
                    count.as_ptr(),
                    block.as_ptr(),
                ),
                what,
            )?;
            let ss = id(
                H5Screate_simple(
                    b.src_shape.len() as i32,
                    b.src_shape.as_ptr(),
                    std::ptr::null(),
                ),
                what,
            )?;
            check(
                H5Sselect_hyperslab(
                    ss.0,
                    H5S_seloper_t::H5S_SELECT_SET,
                    [b.src, 0, 0].as_ptr(),
                    std::ptr::null(),
                    count.as_ptr(),
                    block.as_ptr(),
                ),
                what,
            )?;
            let (f, d) = (cstr(&b.file), cstr(&b.dataset));
            check(
                H5Pset_virtual(dcpl.0, vs.0, f.as_ptr(), d.as_ptr(), ss.0),
                what,
            )?;
        }
        let space = id(H5Screate_simple(3, vdims.as_ptr(), std::ptr::null()), label)?;
        id(
            H5Dcreate2(
                fid,
                name.as_ptr(),
                t.0,
                space.0,
                H5P_DEFAULT,
                dcpl.0,
                H5P_DEFAULT,
            ),
            || format!("{}: cannot create the VDS", label()),
        )
    }
}

/// A new dataset at `name` holding rows `frames` of `old` (numeric only).
fn make_subset(fid: hid_t, old: hid_t, name: &CStr, frames: &[usize]) -> Result<Id> {
    let label = || name.to_string_lossy().into_owned();
    unsafe {
        let t = id(H5Dget_type(old), label)?;
        let class = H5Tget_class(t.0);
        if !matches!(class, H5T_class_t::H5T_INTEGER | H5T_class_t::H5T_FLOAT) {
            return fail(format!("{}: a per-frame array of type {class:?}", label()));
        }
        let mem = id(
            H5Tget_native_type(t.0, H5T_direction_t::H5T_DIR_ASCEND),
            label,
        )?;
        let space = id(H5Dget_space(old), label)?;
        let mut d = dims(space.0);
        let row = H5Tget_size(mem.0) * d[1..].iter().product::<u64>() as usize;
        let mut buf = vec![0u8; row * d[0] as usize];
        check(
            H5Dread(
                old,
                mem.0,
                H5S_ALL,
                H5S_ALL,
                H5P_DEFAULT,
                buf.as_mut_ptr().cast(),
            ),
            || format!("{}: cannot read", label()),
        )?;
        let out: Vec<u8> = frames
            .iter()
            .flat_map(|&f| &buf[f * row..(f + 1) * row])
            .copied()
            .collect();
        d[0] = frames.len() as u64;
        let s = id(
            H5Screate_simple(d.len() as i32, d.as_ptr(), std::ptr::null()),
            label,
        )?;
        let new = id(
            H5Dcreate2(
                fid,
                name.as_ptr(),
                t.0,
                s.0,
                H5P_DEFAULT,
                H5P_DEFAULT,
                H5P_DEFAULT,
            ),
            || format!("{}: cannot create", label()),
        )?;
        check(
            H5Dwrite(
                new.0,
                mem.0,
                H5S_ALL,
                H5S_ALL,
                H5P_DEFAULT,
                out.as_ptr().cast(),
            ),
            || format!("{}: cannot write", label()),
        )?;
        Ok(new)
    }
}

fn apply(
    input: &Path,
    output: &Path,
    plan: &Plan,
    blocks: &[Block],
    frames: &[usize],
) -> Result<()> {
    let file = hdf5::File::open_rw(output).map_err(|e| io_h5(output, e))?;
    let fid = file.id();
    replace(fid, &plan.data, |old, name| {
        make_vds(fid, old, name, plan, blocks)
    })?;
    for names in &plan.per_frame {
        replace(fid, names, |old, name| make_subset(fid, old, name, frames))?;
    }
    let original = join(&plan.nxdata, ORIGINAL_IMAGE);
    if !file.link_exists(&original) {
        let numbers: Vec<i64> = frames.iter().map(|&f| f as i64 + 1).collect();
        let ds = file
            .new_dataset_builder()
            .with_data(&numbers)
            .create(original.as_str())
            .map_err(|e| io_h5(output, e))?;
        let text = |name: &str, value: &str| -> Result<()> {
            let v: hdf5::types::VarLenUnicode = value.parse().expect("no NUL");
            ds.new_attr::<hdf5::types::VarLenUnicode>()
                .create(name)
                .and_then(|a| a.write_scalar(&v))
                .map_err(|e| io_h5(output, e))
        };
        text(
            "description",
            "The 1-based image number of each frame in the original file",
        )?;
        let name = input
            .file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into());
        text("original_file", &name)?;
    }
    Ok(())
}

fn io_h5(p: &Path, e: hdf5::Error) -> Error {
    Error(format!("{}: {e}", p.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(start: u64, len: u64, file: &str, src: u64) -> Run {
        Run {
            start,
            len,
            file: file.into(),
            dataset: "/data".into(),
            src_shape: vec![len + src, 4, 4],
            src,
        }
    }

    #[test]
    fn blocks_split_at_gaps_and_sources() {
        let runs = [run(0, 4, "a.h5", 0), run(4, 4, "b.h5", 2)];
        let b = blocks(&runs, &[1, 2, 3, 4, 5, 7]).unwrap();
        let got: Vec<(&str, u64, u64, u64)> = b
            .iter()
            .map(|b| (b.file.as_str(), b.src, b.dst, b.len))
            .collect();
        assert_eq!(
            got,
            [("a.h5", 1, 0, 3), ("b.h5", 2, 3, 2), ("b.h5", 5, 5, 1)]
        );
        assert!(blocks(&runs, &[8]).is_err());
    }
}
