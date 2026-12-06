//! Raw storage access for the image fast path (docs/ingest.md §3): dataset layout,
//! filter pipeline, element type, direct chunk reads that bypass the filter pipeline,
//! and virtual dataset mappings.

use std::ffi::{CStr, c_char, c_uint};

use hdf5::Dataset;
use hdf5::dataset::DatasetCreate;
use hdf5::types::{IntSize, TypeDescriptor};
use hdf5_sys::h5::{hsize_t, htri_t};
use hdf5_sys::h5d::{H5D_layout_t, H5Dget_create_plist, H5Dread_chunk, H5Dwrite_chunk};
use hdf5_sys::h5i::hid_t;
use hdf5_sys::h5p::{
    H5P_DEFAULT, H5Pclose, H5Pget_chunk, H5Pget_filter2, H5Pget_layout, H5Pget_nfilters,
    H5Pget_virtual_count, H5Pget_virtual_dsetname, H5Pget_virtual_filename,
    H5Pget_virtual_srcspace, H5Pget_virtual_vspace, H5Pset_filter,
};
use hdf5_sys::h5s::{
    H5S_UNLIMITED, H5S_sel_type, H5Sclose, H5Sget_regular_hyperslab, H5Sget_select_type,
    H5Sget_simple_extent_dims, H5Sget_simple_extent_ndims, H5Sis_regular_hyperslab,
};

use crate::{Result, err};

/// Storage layout of a dataset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    Compact,
    Contiguous,
    Chunked,
    Virtual,
}

/// One filter of a dataset's pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Filter {
    pub id: i32,
    /// `H5Z_FLAG_OPTIONAL` (1) if the filter may be skipped for a chunk.
    pub flags: u32,
    pub name: String,
    pub params: Vec<u32>,
}

/// The element type of a numeric dataset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElemType {
    Unsigned(usize),
    Signed(usize),
    Float(usize),
    /// h5py's boolean: an 8-bit enum `{FALSE = 0, TRUE = 1}`.
    Bool,
}

impl ElemType {
    pub fn size(self) -> usize {
        match self {
            ElemType::Unsigned(n) | ElemType::Signed(n) | ElemType::Float(n) => n,
            ElemType::Bool => 1,
        }
    }
}

impl std::fmt::Display for ElemType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ElemType::Unsigned(n) => write!(f, "u{}", n * 8),
            ElemType::Signed(n) => write!(f, "i{}", n * 8),
            ElemType::Float(n) => write!(f, "f{}", n * 8),
            ElemType::Bool => f.write_str("bool"),
        }
    }
}

/// The element type, or an error for non-numeric datasets.
pub fn elem_type(ds: &Dataset) -> Result<ElemType> {
    let td = ds
        .dtype()
        .and_then(|t| t.to_descriptor())
        .map_err(|e| err(ds.name(), e))?;
    let size = |s: IntSize| s as usize;
    Ok(match td {
        TypeDescriptor::Unsigned(s) => ElemType::Unsigned(size(s)),
        TypeDescriptor::Integer(s) => ElemType::Signed(size(s)),
        TypeDescriptor::Float(s) => ElemType::Float(s as usize),
        TypeDescriptor::Boolean => ElemType::Bool,
        other => return Err(err(ds.name(), format!("not a numeric dataset ({other:?})"))),
    })
}

/// A dataset creation property list, closed on drop.
struct Dcpl(hid_t);

impl Dcpl {
    fn of(ds: &Dataset) -> Result<Dcpl> {
        let id = unsafe { H5Dget_create_plist(ds.id()) };
        if id < 0 {
            return Err(err(ds.name(), "cannot get the creation property list"));
        }
        Ok(Dcpl(id))
    }
}

impl Drop for Dcpl {
    fn drop(&mut self) {
        unsafe { H5Pclose(self.0) };
    }
}

/// A dataspace, closed on drop.
struct Space(hid_t);

impl Drop for Space {
    fn drop(&mut self) {
        unsafe { H5Sclose(self.0) };
    }
}

/// The storage layout of `ds`.
pub fn layout(ds: &Dataset) -> Result<Layout> {
    hdf5::sync::sync(|| {
        let p = Dcpl::of(ds)?;
        Ok(match unsafe { H5Pget_layout(p.0) } {
            H5D_layout_t::H5D_COMPACT => Layout::Compact,
            H5D_layout_t::H5D_CONTIGUOUS => Layout::Contiguous,
            H5D_layout_t::H5D_CHUNKED => Layout::Chunked,
            H5D_layout_t::H5D_VIRTUAL => Layout::Virtual,
            other => return Err(err(ds.name(), format!("unknown layout {other:?}"))),
        })
    })
}

/// Chunk dimensions of a chunked dataset.
pub fn chunk_dims(ds: &Dataset) -> Result<Vec<usize>> {
    hdf5::sync::sync(|| {
        let p = Dcpl::of(ds)?;
        let mut dims = [0 as hsize_t; 32];
        let n = unsafe { H5Pget_chunk(p.0, 32, dims.as_mut_ptr()) };
        if n < 0 {
            return Err(err(ds.name(), "not a chunked dataset"));
        }
        Ok(dims[..n as usize].iter().map(|&d| d as usize).collect())
    })
}

/// The filter pipeline of `ds`, in application order.
pub fn filters(ds: &Dataset) -> Result<Vec<Filter>> {
    hdf5::sync::sync(|| {
        let p = Dcpl::of(ds)?;
        let n = unsafe { H5Pget_nfilters(p.0) };
        if n < 0 {
            return Err(err(ds.name(), "cannot read the filter pipeline"));
        }
        let mut out = Vec::new();
        for i in 0..n as c_uint {
            let mut flags: c_uint = 0;
            let mut nparams: usize = 32;
            let mut params = [0 as c_uint; 32];
            let mut name = [0 as c_char; 256];
            let mut config: c_uint = 0;
            let id = unsafe {
                H5Pget_filter2(
                    p.0,
                    i,
                    &mut flags,
                    &mut nparams,
                    params.as_mut_ptr(),
                    name.len(),
                    name.as_mut_ptr(),
                    &mut config,
                )
            };
            if id < 0 {
                return Err(err(ds.name(), format!("cannot read filter {i}")));
            }
            let name = unsafe { CStr::from_ptr(name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            out.push(Filter {
                id,
                flags,
                name,
                params: params[..nparams.min(32)].to_vec(),
            });
        }
        Ok(out)
    })
}

unsafe extern "C" {
    /// `H5Dget_chunk_storage_size` (HDF5 ≥ 1.10.2), which hdf5-sys does not bind.
    fn H5Dget_chunk_storage_size(
        dset_id: hid_t,
        offset: *const hsize_t,
        chunk_nbytes: *mut hsize_t,
    ) -> hdf5_sys::h5::herr_t;
}

/// Read the stored (still filtered) bytes of the chunk at element offset `offset` into
/// `buf`, bypassing the filter pipeline. Returns the chunk's filter mask: bit `i` set
/// means filter `i` was skipped when the chunk was written.
///
/// The chunk's size comes from `H5Dget_chunk_storage_size`, a lookup in the chunk
/// index. (`H5Dget_chunk_info_by_coord` would also give the mask, but in HDF5 2.2 it
/// walks every chunk of the dataset: 0.13 ms a call at 4,620 chunks, under the
/// library lock, which made reading a large `.refl` slower the more threads read it.)
pub fn read_chunk(ds: &Dataset, offset: &[u64], buf: &mut Vec<u8>) -> Result<u32> {
    hdf5::sync::sync(|| {
        let mut mask: c_uint = 0;
        let mut size: hsize_t = 0;
        let off: Vec<hsize_t> = offset.to_vec();
        // HDF5 fails, or gives 0 bytes, for a chunk never written.
        let r = unsafe { H5Dget_chunk_storage_size(ds.id(), off.as_ptr(), &mut size) };
        if r < 0 || size == 0 {
            return Err(err(
                ds.name(),
                format!("chunk at {offset:?} is not written"),
            ));
        }
        buf.resize(size as usize, 0);
        let mut bufsize = size as usize;
        let r = unsafe {
            H5Dread_chunk(
                ds.id(),
                H5P_DEFAULT,
                off.as_ptr(),
                &mut mask,
                buf.as_mut_ptr().cast(),
                &mut bufsize,
            )
        };
        if r < 0 {
            return Err(err(
                ds.name(),
                format!("cannot read the chunk at {offset:?}"),
            ));
        }
        buf.truncate(bufsize);
        Ok(mask)
    })
}

/// Where each stored chunk of a dataset is in its file, so chunks can be read with
/// positional reads of the file and no HDF5 call: many threads at once, outside the
/// library lock ([`ChunkIndex::read`]).
#[derive(Debug, Clone, Default)]
pub struct ChunkIndex {
    /// Chunk offset (elements) → (file address, stored bytes, filter mask).
    chunks: std::collections::HashMap<Vec<u64>, (u64, u64, u32)>,
}

/// [`ChunkIndex::of`]'s visitor data: the rank, and per chunk (offset, address,
/// size, filter mask).
type Found = (usize, Vec<(Vec<u64>, u64, u64, u32)>);

impl ChunkIndex {
    /// The index of every written chunk of `ds`, from one pass over its chunk index
    /// (`H5Dchunk_iter`). Addresses are absolute file offsets (the user block added).
    pub fn of(ds: &Dataset) -> Result<ChunkIndex> {
        unsafe extern "C" fn visit(
            offset: *const hsize_t,
            filter_mask: c_uint,
            addr: hdf5_sys::h5::haddr_t,
            size: hsize_t,
            data: *mut std::ffi::c_void,
        ) -> std::ffi::c_int {
            let (rank, out) = unsafe { &mut *data.cast::<Found>() };
            let offset = unsafe { std::slice::from_raw_parts(offset, *rank) }.to_vec();
            out.push((offset, addr, size, filter_mask));
            0
        }
        hdf5::sync::sync(|| {
            let rank = ds.ndim();
            let mut found: Found = (rank, Vec::new());
            let r = unsafe {
                hdf5_sys::h5d::H5Dchunk_iter(
                    ds.id(),
                    H5P_DEFAULT,
                    Some(visit),
                    (&raw mut found).cast(),
                )
            };
            if r < 0 {
                return Err(err(ds.name(), "cannot list the chunks"));
            }
            let base = user_block(ds)?;
            Ok(ChunkIndex {
                chunks: found
                    .1
                    .into_iter()
                    .map(|(offset, addr, size, mask)| (offset, (base + addr, size, mask)))
                    .collect(),
            })
        })
    }

    /// The number of chunks.
    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// Read the stored bytes of the chunk at element offset `offset` from `file` (the
    /// dataset's file, opened for reading) into `buf`; returns its filter mask, as
    /// [`read_chunk`].
    pub fn read(
        &self,
        file: &std::fs::File,
        name: &str,
        offset: &[u64],
        buf: &mut Vec<u8>,
    ) -> Result<u32> {
        use std::os::unix::fs::FileExt;
        let &(addr, size, mask) = self
            .chunks
            .get(offset)
            .ok_or_else(|| err(name, format!("chunk at {offset:?} is not written")))?;
        buf.resize(size as usize, 0);
        file.read_exact_at(buf, addr)
            .map_err(|e| err(name, format!("reading the chunk at {offset:?}: {e}")))?;
        Ok(mask)
    }
}

/// The size of the user block of `ds`'s file: the base of its addresses.
fn user_block(ds: &Dataset) -> Result<u64> {
    use hdf5_sys::h5f::{H5Fclose, H5Fget_create_plist};
    let file = unsafe { hdf5_sys::h5i::H5Iget_file_id(ds.id()) };
    if file < 0 {
        return Err(err(ds.name(), "cannot find the dataset's file"));
    }
    let fcpl = unsafe { H5Fget_create_plist(file) };
    let mut size: hsize_t = 0;
    let r = if fcpl < 0 {
        -1
    } else {
        unsafe { hdf5_sys::h5p::H5Pget_userblock(fcpl, &mut size) }
    };
    unsafe {
        if fcpl >= 0 {
            H5Pclose(fcpl);
        }
        H5Fclose(file);
    }
    if r < 0 {
        return Err(err(ds.name(), "cannot read the file's user block size"));
    }
    Ok(size)
}

/// Write already-filtered bytes as the chunk at element offset `offset`, bypassing the
/// filter pipeline. `filter_mask` bit `i` set records that filter `i` was skipped.
pub fn write_chunk(ds: &Dataset, offset: &[u64], filter_mask: u32, data: &[u8]) -> Result<()> {
    hdf5::sync::sync(|| {
        let off: Vec<hsize_t> = offset.to_vec();
        let r = unsafe {
            H5Dwrite_chunk(
                ds.id(),
                H5P_DEFAULT,
                filter_mask,
                off.as_ptr(),
                data.len(),
                data.as_ptr().cast(),
            )
        };
        if r < 0 {
            return Err(err(
                ds.name(),
                format!("cannot write the chunk at {offset:?}"),
            ));
        }
        Ok(())
    })
}

/// A dataset creation property list with `filter_id` (parameters `params`) as an optional
/// filter, without requiring the filter to be available. Pass it to a dataset builder's
/// `set_dcpl` to create a dataset whose chunks are written pre-filtered with
/// [`write_chunk`] (e.g. bitshuffle/LZ4 when no plugin is loaded). As in h5py and
/// `hdf5-metno`, user filters are marked optional.
pub fn dcpl_with_filter(filter_id: i32, params: &[u32]) -> Result<DatasetCreate> {
    hdf5::sync::sync(|| {
        let dcpl = DatasetCreate::try_new().map_err(|e| err("<dcpl>", e))?;
        let r = unsafe {
            H5Pset_filter(
                dcpl.id(),
                filter_id,
                hdf5_sys::h5z::H5Z_FLAG_OPTIONAL,
                params.len(),
                params.as_ptr(),
            )
        };
        if r < 0 {
            return Err(err("<dcpl>", format!("cannot add filter {filter_id}")));
        }
        Ok(dcpl)
    })
}

unsafe extern "C" {
    // hdf5-metno-sys 0.12.7 declares the argument as `*mut c_int`; the C API takes
    // `unsigned int`.
    fn H5PLset_loading_state(plugin_control_mask: c_uint) -> hdf5_sys::h5::herr_t;
}

/// Stop HDF5 loading filter plugins in this process, and unregister `filter_id` if a
/// plugin for it is already loaded. quicken never needs filter plugins (it reads raw
/// chunks); tests use this to create filtered datasets identically whether or not
/// `HDF5_PLUGIN_PATH` is set. (hdf5plugin's plugins, loaded through `HDF5_PLUGIN_PATH`
/// without Python's `import hdf5plugin`, decode but fail when creating a dataset.)
pub fn disable_filter_plugins(filter_id: i32) -> Result<()> {
    hdf5::sync::sync(|| unsafe {
        if H5PLset_loading_state(0) < 0 {
            return Err(err("<plugins>", "cannot disable plugin loading"));
        }
        if hdf5_sys::h5z::H5Zfilter_avail(filter_id) > 0
            && hdf5_sys::h5z::H5Zunregister(filter_id) < 0
        {
            return Err(err(
                "<plugins>",
                format!("cannot unregister filter {filter_id}"),
            ));
        }
        Ok(())
    })
}

/// A regular hyperslab selection, per dimension. A count of `None` is unlimited.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hyperslab {
    pub start: Vec<u64>,
    pub stride: Vec<u64>,
    pub count: Vec<Option<u64>>,
    pub block: Vec<u64>,
}

/// A dataspace selection of a VDS mapping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Selection {
    /// The whole extent.
    All,
    Regular(Hyperslab),
    /// Points, an irregular hyperslab, or none.
    Other(String),
}

/// One mapping of a virtual dataset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VdsMapping {
    /// Source file name as stored (`.` is the VDS's own file).
    pub file: String,
    /// Source dataset path as stored.
    pub dataset: String,
    pub vds: Selection,
    pub src: Selection,
    /// The source dataspace's extent as recorded in the mapping.
    pub src_shape: Vec<u64>,
}

fn space_selection(sp: &Space) -> Selection {
    unsafe {
        match H5Sget_select_type(sp.0) {
            H5S_sel_type::H5S_SEL_ALL => Selection::All,
            H5S_sel_type::H5S_SEL_HYPERSLABS => {
                let regular: htri_t = H5Sis_regular_hyperslab(sp.0);
                if regular <= 0 {
                    return Selection::Other("an irregular hyperslab".into());
                }
                let n = H5Sget_simple_extent_ndims(sp.0).max(0) as usize;
                let mut v = [vec![0 as hsize_t; n], vec![0; n], vec![0; n], vec![0; n]];
                let [a, b, c, d] = &mut v;
                if H5Sget_regular_hyperslab(
                    sp.0,
                    a.as_mut_ptr(),
                    b.as_mut_ptr(),
                    c.as_mut_ptr(),
                    d.as_mut_ptr(),
                ) < 0
                {
                    return Selection::Other("an unreadable hyperslab".into());
                }
                let [start, stride, count, block] = v;
                Selection::Regular(Hyperslab {
                    start,
                    stride,
                    count: count
                        .into_iter()
                        .map(|c| (c != H5S_UNLIMITED).then_some(c))
                        .collect(),
                    block,
                })
            }
            H5S_sel_type::H5S_SEL_POINTS => Selection::Other("a point selection".into()),
            H5S_sel_type::H5S_SEL_NONE => Selection::Other("an empty selection".into()),
            _ => Selection::Other("an unknown selection".into()),
        }
    }
}

fn space_dims(sp: &Space) -> Vec<u64> {
    unsafe {
        let n = H5Sget_simple_extent_ndims(sp.0).max(0) as usize;
        let mut dims = vec![0 as hsize_t; n];
        H5Sget_simple_extent_dims(sp.0, dims.as_mut_ptr(), std::ptr::null_mut());
        dims
    }
}

fn plist_string(
    f: unsafe extern "C" fn(hid_t, usize, *mut c_char, usize) -> isize,
    p: hid_t,
    i: usize,
) -> Option<String> {
    unsafe {
        let n = f(p, i, std::ptr::null_mut(), 0);
        if n < 0 {
            return None;
        }
        let mut buf = vec![0 as c_char; n as usize + 1];
        f(p, i, buf.as_mut_ptr(), buf.len());
        Some(CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned())
    }
}

/// The mappings of a virtual dataset.
pub fn virtual_mappings(ds: &Dataset) -> Result<Vec<VdsMapping>> {
    hdf5::sync::sync(|| {
        let p = Dcpl::of(ds)?;
        let mut n = 0usize;
        if unsafe { H5Pget_virtual_count(p.0, &mut n) } < 0 {
            return Err(err(ds.name(), "not a virtual dataset"));
        }
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let vspace = Space(unsafe { H5Pget_virtual_vspace(p.0, i) });
            let sspace = Space(unsafe { H5Pget_virtual_srcspace(p.0, i) });
            if vspace.0 < 0 || sspace.0 < 0 {
                return Err(err(ds.name(), format!("cannot read VDS mapping {i}")));
            }
            let file = plist_string(H5Pget_virtual_filename, p.0, i)
                .ok_or_else(|| err(ds.name(), format!("VDS mapping {i}: no file name")))?;
            let dataset = plist_string(H5Pget_virtual_dsetname, p.0, i)
                .ok_or_else(|| err(ds.name(), format!("VDS mapping {i}: no dataset name")))?;
            out.push(VdsMapping {
                file,
                dataset,
                vds: space_selection(&vspace),
                src: space_selection(&sspace),
                src_shape: space_dims(&sspace),
            });
        }
        Ok(out)
    })
}
