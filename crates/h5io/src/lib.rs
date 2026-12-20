//! A thin layer over `hdf5-metno` for what quicken needs: metadata reads that tolerate the
//! type variations found in real NeXus files (fixed/variable strings, any numeric type),
//! link inspection, and (M3) raw chunk access.
//!
//! The HDF5 C library is not reentrant; `hdf5-metno` serialises calls through a global
//! lock, so all HDF5 work should happen on dedicated reader threads (docs/ingest.md §1).
//! Chunks can be read without the lock through [`chunk::ChunkIndex`].

pub mod chunk;

use std::fmt;
use std::path::{Path, PathBuf};

pub use hdf5;
use hdf5::types::{FixedAscii, FixedUnicode, TypeDescriptor, VarLenAscii, VarLenUnicode};
use hdf5::{Attribute, Dataset, Group, Location};

/// An HDF5 error with the path it concerns.
#[derive(Debug)]
pub struct Error {
    pub path: String,
    pub message: String,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.path, self.message)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn err(path: impl Into<String>, e: impl fmt::Display) -> Error {
    Error {
        path: path.into(),
        message: e.to_string(),
    }
}

/// An open HDF5 file.
#[derive(Debug, Clone)]
pub struct File {
    pub inner: hdf5::File,
    pub path: PathBuf,
}

impl File {
    pub fn open(path: &Path) -> Result<File> {
        let inner = hdf5::File::open(path).map_err(|e| err(path.display().to_string(), e))?;
        Ok(File {
            inner,
            path: path.to_path_buf(),
        })
    }

    pub fn group(&self, path: &str) -> Result<Group> {
        self.inner.group(path).map_err(|e| err(path, e))
    }

    pub fn dataset(&self, path: &str) -> Result<Dataset> {
        self.inner.dataset(path).map_err(|e| err(path, e))
    }

    pub fn root(&self) -> Group {
        self.inner.as_group().expect("file root is a group")
    }
}

/// Whether `name` exists under `group` and resolves to an object (following links).
pub fn exists(group: &Group, name: &str) -> bool {
    group.link_exists(name) && group.loc_type_by_name(name).is_ok()
}

fn is_string(td: &TypeDescriptor) -> bool {
    matches!(
        td,
        TypeDescriptor::FixedAscii(_)
            | TypeDescriptor::FixedUnicode(_)
            | TypeDescriptor::VarLenAscii
            | TypeDescriptor::VarLenUnicode
    )
}

macro_rules! read_strings {
    ($obj:expr, $td:expr, $path:expr) => {{
        match $td {
            TypeDescriptor::VarLenUnicode => $obj
                .read_raw::<VarLenUnicode>()
                .map(|v| v.into_iter().map(|s| s.as_str().to_string()).collect()),
            TypeDescriptor::VarLenAscii => $obj
                .read_raw::<VarLenAscii>()
                .map(|v| v.into_iter().map(|s| s.as_str().to_string()).collect()),
            TypeDescriptor::FixedAscii(_) => $obj
                .read_raw::<FixedAscii<1024>>()
                .map(|v| v.into_iter().map(|s| s.as_str().to_string()).collect()),
            TypeDescriptor::FixedUnicode(_) => $obj
                .read_raw::<FixedUnicode<1024>>()
                .map(|v| v.into_iter().map(|s| s.as_str().to_string()).collect()),
            other => return Err(err($path, format!("not a string ({other:?})"))),
        }
        .map(|v: Vec<String>| {
            v.into_iter()
                .map(|s| s.trim_end_matches('\0').to_string())
                .collect()
        })
        .map_err(|e| err($path, e))
    }};
}

/// Strings in a dataset (fixed or variable length, ASCII or UTF-8), flattened.
pub fn read_strings(ds: &Dataset) -> Result<Vec<String>> {
    let td = ds
        .dtype()
        .and_then(|t| t.to_descriptor())
        .map_err(|e| err(ds.name(), e))?;
    read_strings!(ds, td, ds.name())
}

/// A scalar or single-element string dataset.
pub fn read_string(ds: &Dataset) -> Result<String> {
    read_strings(ds)?
        .into_iter()
        .next()
        .ok_or_else(|| err(ds.name(), "empty string dataset"))
}

/// Numeric dataset values converted to `f64`, flattened.
pub fn read_f64(ds: &Dataset) -> Result<Vec<f64>> {
    ds.read_raw::<f64>().map_err(|e| err(ds.name(), e))
}

/// Numeric dataset values converted to `i64`, flattened.
pub fn read_i64(ds: &Dataset) -> Result<Vec<i64>> {
    ds.read_raw::<i64>().map_err(|e| err(ds.name(), e))
}

/// Whether the dataset holds strings.
pub fn is_string_dataset(ds: &Dataset) -> bool {
    ds.dtype()
        .and_then(|t| t.to_descriptor())
        .is_ok_and(|td| is_string(&td))
}

/// An attribute of `loc`, if present.
pub fn attr(loc: &Location, name: &str) -> Option<Attribute> {
    loc.attr(name).ok()
}

/// A string attribute (fixed or variable length; a one-element array is accepted).
pub fn attr_string(loc: &Location, name: &str) -> Result<Option<String>> {
    let Some(a) = attr(loc, name) else {
        return Ok(None);
    };
    let path = format!("{}@{name}", loc.name());
    let td = a
        .dtype()
        .and_then(|t| t.to_descriptor())
        .map_err(|e| err(&path, e))?;
    if !is_string(&td) {
        return Err(err(path, "attribute is not a string"));
    }
    let v: Vec<String> = read_strings!(a, td, path.clone())?;
    Ok(v.into_iter().next())
}

/// A numeric attribute as `f64` values.
pub fn attr_f64(loc: &Location, name: &str) -> Result<Option<Vec<f64>>> {
    let Some(a) = attr(loc, name) else {
        return Ok(None);
    };
    a.read_raw::<f64>()
        .map(Some)
        .map_err(|e| err(format!("{}@{name}", loc.name()), e))
}

/// The NeXus class of a group (`NX_class` attribute).
pub fn nx_class(g: &Group) -> Option<String> {
    attr_string(g, "NX_class").ok().flatten()
}

/// Child groups of `g` with the given `NX_class`, in name order.
pub fn children_of_class(g: &Group, class: &str) -> Result<Vec<Group>> {
    let mut out = Vec::new();
    for name in g.member_names().map_err(|e| err(g.name(), e))? {
        if let Ok(child) = g.group(&name)
            && nx_class(&child).as_deref() == Some(class)
        {
            out.push(child);
        }
    }
    Ok(out)
}

/// The target of an external link `name` in `group`: `(file, object path)`.
pub fn external_link(group: &Group, name: &str) -> Option<(String, String)> {
    use hdf5_sys::h5l::{H5L_info2_t, H5L_type_t, H5Lget_info2, H5Lget_val, H5Lunpack_elink_val};
    use std::ffi::{CStr, CString};
    let cname = CString::new(name).ok()?;
    hdf5::sync::sync(|| unsafe {
        let id = group.id();
        let mut info: H5L_info2_t = std::mem::zeroed();
        if H5Lget_info2(id, cname.as_ptr(), &mut info, hdf5_sys::h5p::H5P_DEFAULT) < 0 {
            return None;
        }
        if info.type_ != H5L_type_t::H5L_TYPE_EXTERNAL {
            return None;
        }
        let size = *info.u.val_size();
        let mut buf = vec![0u8; size];
        if H5Lget_val(
            id,
            cname.as_ptr(),
            buf.as_mut_ptr().cast(),
            size,
            hdf5_sys::h5p::H5P_DEFAULT,
        ) < 0
        {
            return None;
        }
        let mut flags = 0u32;
        let mut file = std::ptr::null();
        let mut obj = std::ptr::null();
        if H5Lunpack_elink_val(buf.as_ptr().cast(), size, &mut flags, &mut file, &mut obj) < 0 {
            return None;
        }
        Some((
            CStr::from_ptr(file).to_string_lossy().into_owned(),
            CStr::from_ptr(obj).to_string_lossy().into_owned(),
        ))
    })
}

/// Every external link in the file (`(group path, link name, target file)`), found by a
/// recursive walk that does not follow external links.
pub fn external_links(file: &File) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    fn walk(g: &Group, out: &mut Vec<(String, String, String)>, depth: usize) {
        if depth > 16 {
            return;
        }
        let Ok(names) = g.member_names() else { return };
        for n in names {
            if let Some((f, _)) = external_link(g, &n) {
                out.push((g.name(), n, f));
            } else if let Ok(child) = g.group(&n) {
                walk(&child, out, depth + 1);
            }
        }
    }
    walk(&file.root(), &mut out, 0);
    out
}

/// Copy the object `name` of `src` (a dataset or a whole group) to `name` in
/// `dst`, which may be in another file. Chunked datasets are copied as stored:
/// their compressed chunks are not decoded or re-encoded.
pub fn copy_object(src: &Group, name: &str, dst: &Group) -> Result<()> {
    use hdf5_sys::h5o::H5Ocopy;
    use hdf5_sys::h5p::H5P_DEFAULT;
    let at = format!("{}/{name}", src.name());
    let c = std::ffi::CString::new(name).map_err(|e| err(&at, e))?;
    let r = hdf5::sync::sync(|| unsafe {
        // SAFETY: both ids are open groups held by the borrows; `c` is a
        // NUL-terminated name that outlives the call.
        H5Ocopy(
            src.id(),
            c.as_ptr(),
            dst.id(),
            c.as_ptr(),
            H5P_DEFAULT,
            H5P_DEFAULT,
        )
    });
    if r < 0 {
        return Err(err(at, format!("copy to {} failed", dst.name())));
    }
    Ok(())
}
