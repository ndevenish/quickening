//! DIALS `.refl` files: HDF5, `file_version` 1 (docs/formats.md §2.1), as written by
//! `dials/util/table_as_hdf5_file.py`.
//!
//! The writer compresses every column with bitshuffle/LZ4, writing the filtered chunks
//! directly ([`quicken_h5io::chunk::write_chunk`]), so no filter plugin is needed to
//! write; DIALS needs `hdf5plugin` to read, as for its own files. It does not write
//! `/nx_reflections` (NeXus links and region references to the same columns), which
//! DIALS' decoder ignores. The reader takes the last group under `/dials`, as DIALS
//! does, and decodes the column types quicken writes.

use std::path::Path;

use quicken_codecs::bslz4;
use quicken_h5io::chunk::{
    ChunkIndex, ElemType, chunk_dims, dcpl_with_filter, elem_type, filters, read_chunk, write_chunk,
};
use quicken_h5io::hdf5::plist::group_create::LinkCreationOrder;
use quicken_h5io::hdf5::types::{H5Type, VarLenUnicode};
use quicken_h5io::hdf5::{self, Dataset, Group};

use crate::table::{Column, ReflectionTable, Shoebox};

/// An error reading or writing a `.refl` file.
#[derive(Debug)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

fn e(context: impl std::fmt::Display, err: impl std::fmt::Display) -> Error {
    Error(format!("{context}: {err}"))
}

/// Attach a context (usually an HDF5 path) to an error.
trait Ctx<T> {
    fn ctx(self, context: &str) -> Result<T>;
}

impl<T, E: std::fmt::Display> Ctx<T> for std::result::Result<T, E> {
    fn ctx(self, context: &str) -> Result<T> {
        self.map_err(|err| e(context, err))
    }
}

/// Target uncompressed bytes per chunk.
const CHUNK_BYTES: usize = 1 << 20;

/// Write `tables` to a new `.refl` file at `path` (replacing any file there).
pub fn write(path: &Path, tables: &[ReflectionTable]) -> Result<()> {
    let file = hdf5::File::with_options()
        .with_fapl(|p| {
            // Readable by HDF5 ≥ 1.10 (DIALS writes with libver="latest").
            p.libver_bounds(
                hdf5::file::LibraryVersion::V110,
                hdf5::file::LibraryVersion::latest(),
            )
        })
        .create(path)
        .ctx(&path.display().to_string())?;
    encode(&file, tables)?;
    file.close().ctx(&path.display().to_string())
}

/// Encode `tables` into `root` (a file's root group, or any group that other content
/// shares, PLAN §6.3): the format attributes on `root`, then one `group_N` per table
/// under `dials/processing`.
pub fn encode(root: &Group, tables: &[ReflectionTable]) -> Result<()> {
    let h = (root.name()).to_string();
    write_attr_str(root, "file_type", "dials_processed_data")?;
    if quicken_h5io::exists(root, "file_version") {
        root.delete_attr("file_version").ctx(&h)?;
    }
    root.new_attr::<i64>()
        .create("file_version")
        .and_then(|a| a.write_scalar(&1i64))
        .ctx(&h)?;
    let tracked = |parent: &Group, name: &str| -> Result<Group> {
        if quicken_h5io::exists(parent, name) {
            return parent.group(name).map_err(|err| e(name, err));
        }
        parent
            .create_group_builder()
            .with_gcpl(|g| g.link_creation_order(LinkCreationOrder::Indexed))
            .create(name)
            .map_err(|err| e(name, err))
    };
    let processing = tracked(&tracked(root, "dials")?, "processing")?;
    for table in tables {
        let n = processing.len();
        let group = processing
            .create_group(&format!("group_{n}"))
            .map_err(|err| e(processing.name(), err))?;
        encode_table(&group, table)?;
    }
    Ok(())
}

fn write_attr_str(loc: &Group, name: &str, value: &str) -> Result<()> {
    let h = (format!("{}@{name}", loc.name())).to_string();
    if quicken_h5io::exists(loc, name) {
        loc.delete_attr(name).ctx(&h)?;
    }
    let v: VarLenUnicode = value.parse().ctx(&h)?;
    loc.new_attr::<VarLenUnicode>()
        .create(name)
        .and_then(|a| a.write_scalar(&v))
        .ctx(&h)
}

fn encode_table(group: &Group, table: &ReflectionTable) -> Result<()> {
    let h = (group.name()).to_string();
    let ids: Vec<u64> = table.identifiers.keys().copied().collect();
    let names = table
        .identifiers
        .values()
        .map(|s| s.parse::<VarLenUnicode>())
        .collect::<std::result::Result<Vec<_>, _>>()
        .ctx(&h)?;
    group
        .new_attr::<VarLenUnicode>()
        .shape(names.len())
        .create("identifiers")
        .and_then(|a| a.write(&names))
        .ctx(&h)?;
    group
        .new_attr::<u64>()
        .shape(ids.len())
        .create("experiment_ids")
        .and_then(|a| a.write(&ids))
        .ctx(&h)?;
    for (name, column) in table.columns() {
        match column {
            Column::Int(v) => write_flat::<i32, 1>(group, name, v)?,
            Column::SizeT(v) => write_flat::<u64, 1>(group, name, v)?,
            Column::Double(v) => write_flat::<f64, 1>(group, name, v)?,
            Column::Vec3Double(v) => write_flat::<f64, 3>(group, name, v.as_flattened())?,
            Column::Int6(v) => write_flat::<i32, 6>(group, name, v.as_flattened())?,
            Column::MillerIndex(v) => write_flat::<i32, 3>(group, name, v.as_flattened())?,
            Column::Bool(v) => write_column::<bool, 1>(group, name, v.iter().map(|&x| [x]))?,
            Column::Shoebox(v) => write_shoeboxes(group, name, v)?,
        }
    }
    Ok(())
}

/// Little-endian bytes of a scalar.
trait Scalar: H5Type + Copy + Default {
    const SIZE: usize;
    fn put(self, out: &mut Vec<u8>);
}

/// A [`Scalar`] whose in-memory bytes are its little-endian bytes.
trait Plain: Scalar {
    fn le_bytes(values: &[Self]) -> &[u8];
}

// Plain reinterprets memory as little-endian bytes.
const _: () = assert!(cfg!(target_endian = "little"));

macro_rules! scalar {
    ($($t:ty),*) => {$(
        impl Scalar for $t {
            const SIZE: usize = size_of::<$t>();
            fn put(self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
        }
        impl Plain for $t {
            fn le_bytes(values: &[Self]) -> &[u8] {
                // SAFETY: a primitive number has no padding and every byte is
                // initialised; on a little-endian target its bytes are its
                // little-endian encoding. u8 has alignment 1.
                unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
            }
        }
    )*};
}
scalar!(i32, u64, f64, f32, u8);

/// A shoebox column as DIALS' `encode_shoebox` writes it: a group of the flat
/// `shoebox_data`, `shoebox_background` (f32) and `shoebox_mask` (u8), then `bbox`
/// (N, 6) and `panel`.
fn write_shoeboxes(group: &Group, name: &str, v: &[Shoebox]) -> Result<()> {
    let h = (format!("{}/{name}", group.name())).to_string();
    let g = group.create_group(name).ctx(&h)?;
    let total: usize = v.iter().map(|s| s.data.len()).sum();
    let flat = |f: fn(&Shoebox) -> &[f32]| {
        let mut out = Vec::with_capacity(total);
        for s in v {
            out.extend_from_slice(f(s));
        }
        out
    };
    let data = flat(|s| &s.data);
    write_flat::<f32, 1>(&g, "shoebox_data", &data)?;
    let bg = flat(|s| &s.background);
    write_flat::<f32, 1>(&g, "shoebox_background", &bg)?;
    let mask: Vec<u8> = v.iter().flat_map(|s| s.mask.iter().copied()).collect();
    write_flat::<u8, 1>(&g, "shoebox_mask", &mask)?;
    let bbox: Vec<[i32; 6]> = v.iter().map(|s| s.bbox).collect();
    write_flat::<i32, 6>(&g, "bbox", bbox.as_flattened())?;
    write_column::<u64, 1>(&g, "panel", v.iter().map(|s| [s.panel]))
}

/// Read a shoebox group back into shoeboxes.
fn read_shoeboxes(g: &Group) -> Result<Column> {
    let h = (g.name()).to_string();
    let ds = |name: &str| g.dataset(name).ctx(&h);
    let f32s = |name: &str| -> Result<Vec<f32>> {
        Ok(read_bytes(&ds(name)?, 4)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
    };
    let data = f32s("shoebox_data")?;
    let bg = f32s("shoebox_background")?;
    let mask = read_bytes(&ds("shoebox_mask")?, 1)?;
    let (Column::Int6(bbox), Column::SizeT(panel)) =
        (decode_column(&ds("bbox")?)?, decode_column(&ds("panel")?)?)
    else {
        return Err(e(&h, "unexpected shoebox bbox or panel types"));
    };
    let mut out = Vec::with_capacity(bbox.len());
    let mut at = 0;
    for (bbox, panel) in bbox.into_iter().zip(panel) {
        let mut s = Shoebox {
            panel,
            bbox,
            data: Vec::new(),
            background: Vec::new(),
            mask: Vec::new(),
        };
        let n = s.size();
        if at + n > data.len() || at + n > bg.len() || at + n > mask.len() {
            return Err(e(&h, "shoebox arrays shorter than the bounding boxes"));
        }
        s.data = data[at..at + n].to_vec();
        s.background = bg[at..at + n].to_vec();
        s.mask = mask[at..at + n].to_vec();
        at += n;
        out.push(s);
    }
    Ok(Column::Shoebox(out))
}

impl Scalar for bool {
    const SIZE: usize = 1;
    fn put(self, out: &mut Vec<u8>) {
        out.push(u8::from(self));
    }
}

/// Write rows of `W` scalars as an `(N,)` (`W = 1`) or `(N, W)` dataset, compressed
/// with bitshuffle/LZ4. An `(N, W)` dataset is chunked `(R, 1)`, one component per
/// chunk, as DIALS writes it: the components compress better apart than interleaved.
fn write_column<T: Scalar, const W: usize>(
    group: &Group,
    name: &str,
    rows: impl ExactSizeIterator<Item = [T; W]>,
) -> Result<()> {
    let mut sink = ColumnSink::create::<T, W>(group, name, rows.len())?;
    sink.push(rows)?;
    sink.write_pending()?;
    sink.finish()
}

/// [`write_column`] from `W` scalars per row, stored flat, copying whole runs of
/// bytes instead of one element at a time.
fn write_flat<T: Plain, const W: usize>(group: &Group, name: &str, values: &[T]) -> Result<()> {
    debug_assert_eq!(values.len() % W, 0);
    let mut sink = ColumnSink::create::<T, W>(group, name, values.len() / W)?;
    sink.push_flat::<T, W>(values)?;
    sink.write_pending()?;
    sink.finish()
}

/// One column dataset being written chunk by chunk: rows are buffered until a
/// whole chunk row is ready (`chunk_rows` rows, one chunk per component), and the
/// last (edge) chunks are padded and written by [`ColumnSink::finish`]. The
/// dataset's extent, `n` rows, is fixed at creation.
struct ColumnSink {
    /// `None` for an empty column (stored contiguous, nothing to write).
    ds: Option<Dataset>,
    h: String,
    width: usize,
    elem_size: usize,
    chunk_rows: usize,
    n: usize,
    /// Rows written to the file or buffered.
    rows: usize,
    /// The first row of the buffered chunk.
    start: usize,
    buf: Vec<u8>,
    /// Whole chunks not yet compressed and written: their offsets and bytes.
    pending: Vec<(Vec<u64>, Vec<u8>)>,
}

impl ColumnSink {
    fn create<T: Scalar, const W: usize>(group: &Group, name: &str, n: usize) -> Result<Self> {
        let h = (format!("{}/{name}", group.name())).to_string();
        let shape: Vec<usize> = if W == 1 { vec![n] } else { vec![n, W] };
        let row_bytes = W * T::SIZE;
        // Each chunk holds one component: CHUNK_BYTES of it.
        let chunk_rows = (CHUNK_BYTES / T::SIZE).clamp(1, n.max(1));
        let ds = if n == 0 {
            // A chunk may not exceed a fixed empty extent: store it contiguous.
            group.new_dataset::<T>().shape(shape).create(name).ctx(&h)?;
            None
        } else {
            let chunk: Vec<usize> = if W == 1 {
                vec![chunk_rows]
            } else {
                vec![chunk_rows, 1]
            };
            let dcpl = dcpl_with_filter(
                bslz4::FILTER_ID as i32,
                &[0, 4, T::SIZE as u32, 0, bslz4::COMPRESS_LZ4],
            )
            .ctx(&h)?;
            Some(
                group
                    .new_dataset::<T>()
                    .set_dcpl(&dcpl)
                    .shape(shape)
                    .chunk(chunk)
                    .create(name)
                    .ctx(&h)?,
            )
        };
        Ok(Self {
            ds,
            h,
            width: W,
            elem_size: T::SIZE,
            chunk_rows,
            n,
            rows: 0,
            start: 0,
            buf: Vec::with_capacity(if n == 0 { 0 } else { chunk_rows * row_bytes }),
            pending: Vec::new(),
        })
    }

    fn push<T: Scalar, const W: usize>(
        &mut self,
        rows: impl Iterator<Item = [T; W]>,
    ) -> Result<()> {
        debug_assert_eq!((W, T::SIZE), (self.width, self.elem_size));
        for row in rows {
            if self.rows == self.n {
                return Err(e(
                    &self.h,
                    format!("more than the {} rows declared", self.n),
                ));
            }
            for x in row {
                x.put(&mut self.buf);
            }
            self.rows += 1;
            if self.rows - self.start == self.chunk_rows {
                self.flush()?;
            }
        }
        Ok(())
    }

    /// [`ColumnSink::push`] for rows stored flat, `W` scalars each.
    fn push_flat<T: Plain, const W: usize>(&mut self, values: &[T]) -> Result<()> {
        debug_assert_eq!((W, T::SIZE), (self.width, self.elem_size));
        let mut rest = values;
        while !rest.is_empty() {
            if self.rows == self.n {
                return Err(e(
                    &self.h,
                    format!("more than the {} rows declared", self.n),
                ));
            }
            let take = (self.chunk_rows - (self.rows - self.start))
                .min(rest.len() / W)
                .min(self.n - self.rows);
            if take == 0 {
                return Err(e(
                    &self.h,
                    format!("{} values are not whole rows of {W}", values.len()),
                ));
            }
            let (head, tail) = rest.split_at(take * W);
            self.buf.extend_from_slice(T::le_bytes(head));
            rest = tail;
            self.rows += take;
            if self.rows - self.start == self.chunk_rows {
                self.flush()?;
            }
        }
        Ok(())
    }

    /// Queue the buffered chunk row (one chunk per component) for writing.
    fn flush(&mut self) -> Result<()> {
        if self.ds.is_none() {
            return Ok(());
        }
        // Edge chunks are written whole.
        let chunk_bytes = self.chunk_rows * self.width * self.elem_size;
        self.buf.resize(chunk_bytes, 0);
        if self.width == 1 {
            let raw = std::mem::replace(&mut self.buf, Vec::with_capacity(chunk_bytes));
            self.pending.push((vec![self.start as u64], raw));
        } else {
            // The buffer is row-major; each chunk is one component's column.
            let (w, size) = (self.width, self.elem_size);
            for c in 0..w {
                let mut component = Vec::with_capacity(self.chunk_rows * size);
                for row in self.buf.chunks_exact(w * size) {
                    component.extend_from_slice(&row[c * size..(c + 1) * size]);
                }
                self.pending
                    .push((vec![self.start as u64, c as u64], component));
            }
            self.buf.clear();
        }
        self.start += self.chunk_rows;
        Ok(())
    }

    /// Compress the queued chunks in parallel and write them in order.
    fn write_pending(&mut self) -> Result<()> {
        use rayon::prelude::*;
        let pending = std::mem::take(&mut self.pending);
        let size = self.elem_size;
        let encoded: Vec<Vec<u8>> = pending
            .par_iter()
            .map(|(_, raw)| bslz4::encode(raw, size, 0))
            .collect();
        if let Some(ds) = &self.ds {
            for ((offset, _), data) in pending.iter().zip(&encoded) {
                write_chunk(ds, offset, 0, data).ctx(&self.h)?;
            }
        }
        Ok(())
    }

    fn finish(mut self) -> Result<()> {
        if self.rows != self.n {
            return Err(e(
                &self.h,
                format!("{} rows written of the {} declared", self.rows, self.n),
            ));
        }
        if self.rows > self.start {
            self.flush()?;
        }
        self.write_pending()
    }
}

/// Write one reflection table to a new `.refl` file in pieces, so the whole table
/// need not be in memory: declare the row count and identifiers up front, then
/// [`TableWriter::append`] tables whose rows follow on, then [`TableWriter::finish`].
/// The first appended table fixes the column names and types; every later one must
/// have the same. The file is the same as [`write`] gives for the concatenated table.
/// Shoebox columns are not supported.
pub struct TableWriter {
    file: hdf5::File,
    group: Group,
    path: String,
    nrows: usize,
    written: usize,
    /// Column name, its type name, and its sink; empty until the first append.
    columns: Vec<(String, &'static str, ColumnSink)>,
}

impl std::fmt::Debug for TableWriter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TableWriter")
            .field("path", &self.path)
            .field("nrows", &self.nrows)
            .field("written", &self.written)
            .finish_non_exhaustive()
    }
}

impl TableWriter {
    /// Create `path` (replacing any file there) for a table of `nrows` rows.
    pub fn create(
        path: &Path,
        nrows: usize,
        identifiers: &std::collections::BTreeMap<u64, String>,
    ) -> Result<Self> {
        let h = path.display().to_string();
        let file = hdf5::File::with_options()
            .with_fapl(|p| {
                p.libver_bounds(
                    hdf5::file::LibraryVersion::V110,
                    hdf5::file::LibraryVersion::latest(),
                )
            })
            .create(path)
            .ctx(&h)?;
        let mut header = ReflectionTable::new();
        header.identifiers = identifiers.clone();
        // The format attributes, groups and identifiers, with no columns yet.
        encode(&file, &[header])?;
        let group = file.group("dials/processing/group_0").ctx(&h)?;
        Ok(Self {
            file,
            group,
            path: h,
            nrows,
            written: 0,
            columns: Vec::new(),
        })
    }

    /// Append the rows of `table`.
    pub fn append(&mut self, table: &ReflectionTable) -> Result<()> {
        if self.columns.is_empty() {
            for (name, column) in table.columns() {
                let n = self.nrows;
                let g = &self.group;
                let sink = match column {
                    Column::Int(_) => ColumnSink::create::<i32, 1>(g, name, n)?,
                    Column::SizeT(_) => ColumnSink::create::<u64, 1>(g, name, n)?,
                    Column::Double(_) => ColumnSink::create::<f64, 1>(g, name, n)?,
                    Column::Vec3Double(_) => ColumnSink::create::<f64, 3>(g, name, n)?,
                    Column::Int6(_) => ColumnSink::create::<i32, 6>(g, name, n)?,
                    Column::MillerIndex(_) => ColumnSink::create::<i32, 3>(g, name, n)?,
                    Column::Bool(_) => ColumnSink::create::<bool, 1>(g, name, n)?,
                    Column::Shoebox(_) => {
                        return Err(e(&self.path, "TableWriter cannot write shoeboxes"));
                    }
                };
                self.columns
                    .push((name.to_owned(), column.type_name(), sink));
            }
        }
        let names: Vec<&str> = table.columns().map(|(n, _)| n).collect();
        if names.len() != self.columns.len()
            || names.iter().zip(&self.columns).any(|(a, (b, _, _))| a != b)
        {
            return Err(e(
                &self.path,
                format!("appended columns {names:?} differ from the first table's"),
            ));
        }
        for ((_, type_name, _), (name, column)) in self.columns.iter().zip(table.columns()) {
            if column.type_name() != *type_name {
                return Err(e(
                    &self.path,
                    format!(
                        "column {name} is {}, expected {type_name}",
                        column.type_name()
                    ),
                ));
            }
        }
        // Buffer each column's rows into whole chunks (in parallel: the
        // columns are independent), compress every queued chunk in parallel,
        // then write them in column and chunk order (HDF5 calls are serialised
        // by the library's lock).
        use rayon::prelude::*;
        let columns: Vec<&Column> = table.columns().map(|(_, c)| c).collect();
        self.columns.par_iter_mut().zip(columns).try_for_each(
            |((_, _, sink), column)| match column {
                Column::Int(v) => sink.push(v.iter().map(|&x| [x])),
                Column::SizeT(v) => sink.push(v.iter().map(|&x| [x])),
                Column::Double(v) => sink.push(v.iter().map(|&x| [x])),
                Column::Vec3Double(v) => sink.push(v.iter().copied()),
                Column::Int6(v) => sink.push(v.iter().copied()),
                Column::MillerIndex(v) => sink.push(v.iter().copied()),
                Column::Bool(v) => sink.push(v.iter().map(|&x| [x])),
                Column::Shoebox(_) => unreachable!("rejected when the columns were created"),
            },
        )?;
        let queued: Vec<(usize, Vec<u64>, Vec<u8>)> = self
            .columns
            .iter_mut()
            .enumerate()
            .flat_map(|(i, (_, _, sink))| {
                std::mem::take(&mut sink.pending)
                    .into_iter()
                    .map(move |(offset, raw)| (i, offset, raw))
            })
            .collect();
        let encoded: Vec<Vec<u8>> = queued
            .par_iter()
            .map(|(i, _, raw)| bslz4::encode(raw, self.columns[*i].2.elem_size, 0))
            .collect();
        for ((i, offset, _), data) in queued.iter().zip(&encoded) {
            let sink = &self.columns[*i].2;
            if let Some(ds) = &sink.ds {
                write_chunk(ds, offset, 0, data).ctx(&sink.h)?;
            }
        }
        self.written += table.nrows();
        Ok(())
    }

    /// Flush the edge chunks and close the file; every declared row must be written.
    pub fn finish(self) -> Result<()> {
        if self.written != self.nrows {
            return Err(e(
                &self.path,
                format!(
                    "{} rows written of the {} declared",
                    self.written, self.nrows
                ),
            ));
        }
        for (_, _, sink) in self.columns {
            sink.finish()?;
        }
        drop(self.group);
        self.file.close().ctx(&self.path)
    }
}

/// The `shoebox` column of a one-table file, decoded for chosen rows a window of
/// pixels at a time ([`ShoeboxReader::visit`]). Holds only the bounding boxes and
/// panels between calls, not the pixels.
#[derive(Debug)]
pub struct ShoeboxReader {
    _file: hdf5::File,
    bbox: Vec<[i32; 6]>,
    panel: Vec<u64>,
    data: Flat,
    background: Flat,
    mask: Flat,
}

impl ShoeboxReader {
    /// Pixels decoded together by [`ShoeboxReader::visit`], unless one box is larger.
    pub const WINDOW_PIXELS: usize = 1 << 21;
    /// An upper bound on the bytes a [`ShoeboxReader::visit`] window holds: the raw
    /// pixel ranges, their decoded chunks and the shoeboxes built from them.
    pub const WINDOW_BYTES: u64 = 64 << 20;
    /// Bytes held per table row between calls (bounding box and panel).
    pub const ROW_BYTES: u64 = 32;

    pub fn open(path: &Path) -> Result<Self> {
        let (file, groups) = open_tables(path)?;
        let [group] = groups.as_slice() else {
            return Err(e(path.display(), "expected one reflection table"));
        };
        let boxes = group.group("shoebox").map_err(|_| {
            e(
                path.display(),
                "missing shoebox column: rerun quicken fs output.shoeboxes=True or dials.find_spots, then preserve shoeboxes through indexing and refinement",
            )
        })?;
        let h = boxes.name();
        let ds = |name: &str| boxes.dataset(name).ctx(&h);
        let (Column::Int6(bbox), Column::SizeT(panel)) =
            (decode_column(&ds("bbox")?)?, decode_column(&ds("panel")?)?)
        else {
            return Err(e(&h, "unexpected shoebox bbox or panel types"));
        };
        if bbox.len() != panel.len() {
            return Err(e(&h, "shoebox bbox and panel lengths differ"));
        }
        Ok(Self {
            bbox,
            panel,
            data: Flat::open(ds("shoebox_data")?, 4)?,
            background: Flat::open(ds("shoebox_background")?, 4)?,
            mask: Flat::open(ds("shoebox_mask")?, 1)?,
            _file: file,
        })
    }

    /// Rows in the table.
    pub fn len(&self) -> usize {
        self.bbox.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bbox.is_empty()
    }

    /// Decode the shoeboxes of `rows` (ascending, distinct) and pass them to `f` in
    /// row order, in batches of about [`ShoeboxReader::WINDOW_PIXELS`] pixels.
    pub fn visit(
        &mut self,
        rows: &[usize],
        f: impl FnMut(Vec<(usize, Shoebox)>) -> Result<()>,
    ) -> Result<()> {
        self.visit_in(rows, Self::WINDOW_PIXELS, f)
    }

    fn visit_in(
        &mut self,
        rows: &[usize],
        window_pixels: usize,
        mut f: impl FnMut(Vec<(usize, Shoebox)>) -> Result<()>,
    ) -> Result<()> {
        if !rows.is_sorted_by(|a, b| a < b) {
            return Err(e("shoebox", "rows must be ascending and distinct"));
        }
        if rows.last().is_some_and(|&r| r >= self.bbox.len()) {
            return Err(e("shoebox", "row beyond the end of the table"));
        }
        let size = |bbox: [i32; 6]| {
            Shoebox {
                panel: 0,
                bbox,
                data: Vec::new(),
                background: Vec::new(),
                mask: Vec::new(),
            }
            .size()
        };
        let total = self.data.len.min(self.background.len).min(self.mask.len);
        // (row, first pixel, pixels) of the window being gathered.
        let mut window: Vec<(usize, usize, usize)> = Vec::new();
        let mut at = 0;
        let mut next = 0;
        for &row in rows {
            while next < row {
                at += size(self.bbox[next]);
                next += 1;
            }
            let n = size(self.bbox[row]);
            if at + n > total {
                return Err(e(
                    "shoebox",
                    "shoebox arrays shorter than the bounding boxes",
                ));
            }
            if window
                .first()
                .is_some_and(|&(_, start, _)| at + n - start > window_pixels)
            {
                f(self.window(&window)?)?;
                window.clear();
            }
            window.push((row, at, n));
        }
        if !window.is_empty() {
            f(self.window(&window)?)?;
        }
        Ok(())
    }

    fn window(&mut self, rows: &[(usize, usize, usize)]) -> Result<Vec<(usize, Shoebox)>> {
        let start = rows[0].1;
        let &(_, last, n) = rows.last().expect("a window has rows");
        let range = start..last + n;
        let f32s = |bytes: &[u8]| -> Vec<f32> {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()
        };
        let data = self.data.read(range.clone())?;
        let background = self.background.read(range.clone())?;
        let mask = self.mask.read(range)?;
        Ok(rows
            .iter()
            .map(|&(row, at, n)| {
                let (a, b) = (at - start, at - start + n);
                (
                    row,
                    Shoebox {
                        panel: self.panel[row],
                        bbox: self.bbox[row],
                        data: f32s(&data[4 * a..4 * b]),
                        background: f32s(&background[4 * a..4 * b]),
                        mask: mask[a..b].to_vec(),
                    },
                )
            })
            .collect())
    }
}

/// A 1-D dataset read by element range: whole bitshuffle/LZ4 chunks decoded in
/// parallel, keeping the last one for the next range, or through HDF5 when
/// unfiltered.
#[derive(Debug)]
struct Flat {
    ds: Dataset,
    elem: usize,
    len: usize,
    /// Elements per chunk, for a filtered dataset.
    chunk: Option<usize>,
    last: Option<(usize, Vec<u8>)>,
}

impl Flat {
    fn open(ds: Dataset, elem: usize) -> Result<Self> {
        let h = ds.name();
        let shape = ds.shape();
        let [len] = shape[..] else {
            return Err(e(&h, "expected a 1-D shoebox array"));
        };
        let fl = filters(&ds).ctx(&h)?;
        let chunk = if fl.is_empty() {
            None
        } else if fl.len() == 1 && fl[0].id == bslz4::FILTER_ID as i32 {
            let [n] = chunk_dims(&ds).ctx(&h)?[..] else {
                return Err(e(&h, "expected 1-D chunks"));
            };
            Some(n)
        } else {
            return Err(e(
                &h,
                format!(
                    "unsupported filters {:?}",
                    fl.iter().map(|f| &f.name).collect::<Vec<_>>()
                ),
            ));
        };
        Ok(Self {
            ds,
            elem,
            len,
            chunk,
            last: None,
        })
    }

    /// The little-endian bytes of elements `range`.
    fn read(&mut self, range: std::ops::Range<usize>) -> Result<Vec<u8>> {
        let h = self.ds.name();
        if range.is_empty() {
            return Ok(Vec::new());
        }
        let Some(cn) = self.chunk else {
            return Ok(match self.elem {
                1 => self.ds.read_slice_1d::<u8, _>(range).ctx(&h)?.to_vec(),
                _ => self
                    .ds
                    .read_slice_1d::<u32, _>(range)
                    .ctx(&h)?
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect(),
            });
        };
        let (first, end) = (range.start / cn, range.end.div_ceil(cn));
        // Read the missing chunks through HDF5 (serialised by its lock), then
        // decode them in parallel.
        let raw = (first..end)
            .filter(|&k| self.last.as_ref().is_none_or(|(c, _)| *c != k))
            .map(|k| {
                let mut raw = Vec::new();
                let mask = read_chunk(&self.ds, &[(k * cn) as u64], &mut raw).ctx(&h)?;
                Ok((k, mask, raw))
            })
            .collect::<Result<Vec<_>>>()?;
        use rayon::prelude::*;
        let elem = self.elem;
        let mut decoded = raw
            .into_par_iter()
            .map(|(k, mask, raw)| {
                if mask & 1 != 0 {
                    return Ok((k, raw));
                }
                let mut dec = vec![0u8; cn * elem];
                bslz4::decode(&raw, elem, &mut dec).ctx(&h)?;
                Ok((k, dec))
            })
            .collect::<Result<Vec<_>>>()?;
        if let Some(last) = self.last.take().filter(|(k, _)| (first..end).contains(k)) {
            decoded.push(last);
            decoded.sort_unstable_by_key(|(k, _)| *k);
        }
        let mut out = Vec::with_capacity(range.len() * elem);
        for (k, chunk) in &decoded {
            let base = k * cn;
            let a = range.start.max(base) - base;
            let b = range.end.min(base + cn) - base;
            if chunk.len() < b * elem {
                return Err(e(&h, format!("chunk {k} is shorter than its extent")));
            }
            out.extend_from_slice(&chunk[a * elem..b * elem]);
        }
        self.last = decoded.pop().filter(|(k, _)| *k == end - 1);
        Ok(out)
    }
}

/// Read every table of a `.refl` file (the groups of the last group under `/dials`).
pub fn read(path: &Path) -> Result<Vec<ReflectionTable>> {
    read_columns(path, |_| true)
}

/// As [`read`], decoding only the columns whose names `wanted` accepts.
/// Members of a one-table file's table left unread by [`read_deferring`], to
/// be written back by [`write_with_deferred`].
#[derive(Clone, Debug)]
pub struct Deferred {
    path: std::path::PathBuf,
    group: String,
    nrows: usize,
    names: Vec<String>,
}

impl Deferred {
    /// Whether the member `name` (a column or shoebox group) was deferred.
    pub fn contains(&self, name: &str) -> bool {
        self.names.iter().any(|n| n == name)
    }
}

/// Read a one-table file without the members `defer` selects (such as the
/// `shoebox` group), which stay in the file to be written back later.
pub fn read_deferring(
    path: &Path,
    defer: impl Fn(&str) -> bool,
) -> Result<(ReflectionTable, Deferred)> {
    let h = path.display().to_string();
    let (_file, groups) = open_tables(path)?;
    let [group] = groups.as_slice() else {
        return Err(e(
            &h,
            format!("expected one reflection table, found {}", groups.len()),
        ));
    };
    let names: Vec<String> = group
        .member_names()
        .ctx(&h)?
        .into_iter()
        .filter(|n| defer(n))
        .collect();
    let table = decode_table(group, &|n: &str| !defer(n))?;
    if !names.is_empty() && table.columns().next().is_none() {
        return Err(e(&h, "no columns left after deferring"));
    }
    let nrows = table.nrows();
    Ok((
        table,
        Deferred {
            path: path.to_path_buf(),
            group: group.name(),
            nrows,
            names,
        },
    ))
}

/// Write `table` with the deferred members for its rows: output row `i` is
/// source row `rows[i]`, or row `i` when `rows` is `None`. When the output
/// rows are all source rows in order the members are copied as stored,
/// without decoding; otherwise they are decoded and their rows selected.
pub fn write_with_deferred(
    path: &Path,
    mut table: ReflectionTable,
    deferred: &Deferred,
    rows: Option<&[usize]>,
) -> Result<()> {
    let h = deferred.path.display().to_string();
    let identity = match rows {
        None => true,
        Some(r) => r.len() == deferred.nrows && r.iter().enumerate().all(|(i, &j)| i == j),
    };
    if table.nrows() != rows.map_or(deferred.nrows, <[usize]>::len) {
        return Err(e(&h, "the output rows do not match the deferred columns"));
    }
    let file = hdf5::File::open(&deferred.path).ctx(&h)?;
    let src = file.group(&deferred.group).ctx(&h)?;
    if !identity {
        let rows = rows.unwrap_or_default();
        for name in &deferred.names {
            let column = match src.dataset(name) {
                Ok(ds) => decode_column(&ds)
                    .map_err(|err| e(format!("{}/{name}", deferred.group), err))?,
                Err(_) => read_shoeboxes(&src.group(name).ctx(&h)?)?,
            };
            if column.len() != deferred.nrows {
                return Err(e(
                    &h,
                    format!("{name} has {} rows, not {}", column.len(), deferred.nrows),
                ));
            }
            table.insert(name, column.select(rows)).ctx(&h)?;
        }
        return write(path, &[table]);
    }
    write(path, &[table])?;
    let out = hdf5::File::open_rw(path).ctx(&path.display().to_string())?;
    let dst = out
        .group("dials/processing/group_0")
        .ctx(&path.display().to_string())?;
    for name in &deferred.names {
        quicken_h5io::copy_object(&src, name, &dst).map_err(|err| e(&h, err))?;
    }
    out.close().ctx(&path.display().to_string())
}

pub fn read_columns(path: &Path, wanted: impl Fn(&str) -> bool) -> Result<Vec<ReflectionTable>> {
    let (_file, groups) = open_tables(path)?;
    groups.iter().map(|g| decode_table(g, &wanted)).collect()
}

/// Read the wanted columns of a file's one table, decoding them in parallel
/// through a [`TableReader`] (chunk reads outside the HDF5 lock). Like
/// [`read_columns`] for a one-table file, without shoebox columns.
pub fn read_table(path: &Path, wanted: impl Fn(&str) -> bool) -> Result<ReflectionTable> {
    use rayon::prelude::*;
    let reader = TableReader::open(path, wanted)?;
    let names: Vec<&str> = reader.names().collect();
    let columns: Vec<Column> = names
        .par_iter()
        .map(|name| reader.read(name, 0..reader.nrows()))
        .collect::<Result<_>>()?;
    let mut table = ReflectionTable::new();
    table.identifiers = reader.identifiers.clone();
    for (name, column) in names.into_iter().zip(columns) {
        table.insert(name, column).ctx(&reader.path)?;
    }
    Ok(table)
}

fn decode_table(group: &Group, wanted: &impl Fn(&str) -> bool) -> Result<ReflectionTable> {
    let h = (group.name()).to_string();
    let mut table = ReflectionTable::new();
    table.identifiers = read_identifiers(group)?;
    for name in group.member_names().ctx(&h)? {
        if !wanted(&name) {
            continue;
        }
        let Ok(ds) = group.dataset(&name) else {
            let g = group.group(&name).ctx(&h)?;
            if quicken_h5io::exists(&g, "num_frames") {
                // Frame-sliced shoeboxes are not decoded.
                continue;
            }
            table.insert(name, read_shoeboxes(&g)?).ctx(&h)?;
            continue;
        };
        let column =
            decode_column(&ds).map_err(|err| e(format!("{}/{name}", group.name()), err))?;
        table.insert(name, column).ctx(&h)?;
    }
    Ok(table)
}

/// The dataset's elements as little-endian bytes in row-major order, decoding
/// bitshuffle/LZ4 chunks directly (no filter plugin needed).
fn read_bytes(ds: &Dataset, elem: usize) -> Result<Vec<u8>> {
    let h = (ds.name()).to_string();
    let shape = ds.shape();
    let total: usize = shape.iter().product();
    if total == 0 {
        return Ok(Vec::new());
    }
    let fl = filters(ds).ctx(&h)?;
    if fl.is_empty() {
        let raw: Vec<u8> = match elem {
            1 => ds
                .read_raw::<bool>()
                .ctx(&h)?
                .iter()
                .map(|&x| u8::from(x))
                .collect(),
            4 => ds
                .read_raw::<u32>()
                .ctx(&h)?
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect(),
            8 => ds
                .read_raw::<u64>()
                .ctx(&h)?
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect(),
            _ => return Err(e(ds.name(), format!("unsupported element size {elem}"))),
        };
        return Ok(raw);
    }
    if fl.len() != 1 || fl[0].id != bslz4::FILTER_ID as i32 {
        return Err(e(
            ds.name(),
            format!(
                "unsupported filters {:?}",
                fl.iter().map(|f| &f.name).collect::<Vec<_>>()
            ),
        ));
    }
    let cdims = chunk_dims(ds).ctx(&h)?;
    let cn: usize = cdims.iter().product();
    let mut out = vec![0u8; total * elem];
    // Iterate over chunk origins (1-D or 2-D).
    let (rows, cols) = match shape.len() {
        1 => (shape[0], 1),
        2 => (shape[0], shape[1]),
        d => {
            return Err(e(
                ds.name(),
                format!("{d}-dimensional columns are not supported"),
            ));
        }
    };
    let (crows, ccols) = if cdims.len() == 1 {
        (cdims[0], 1)
    } else {
        (cdims[0], cdims[1])
    };
    // Read a batch of chunks through HDF5 (serialised by its lock), then
    // decompress the batch in parallel and copy it into place.
    use rayon::prelude::*;
    let origins: Vec<(usize, usize)> = (0..rows)
        .step_by(crows)
        .flat_map(|r0| (0..cols).step_by(ccols).map(move |c0| (r0, c0)))
        .collect();
    for batch in origins.chunks(64) {
        let raw = batch
            .iter()
            .map(|&(r0, c0)| {
                let offset: Vec<u64> = if shape.len() == 1 {
                    vec![r0 as u64]
                } else {
                    vec![r0 as u64, c0 as u64]
                };
                let mut raw = Vec::new();
                let mask = read_chunk(ds, &offset, &mut raw).ctx(&h)?;
                Ok((mask, raw))
            })
            .collect::<Result<Vec<_>>>()?;
        let decoded = raw
            .into_par_iter()
            .map(|(mask, raw)| {
                if mask & 1 != 0 {
                    return Ok(raw);
                }
                let mut dec = vec![0u8; cn * elem];
                bslz4::decode(&raw, elem, &mut dec).ctx(&h)?;
                Ok(dec)
            })
            .collect::<Result<Vec<_>>>()?;
        for (&(r0, c0), chunk) in batch.iter().zip(&decoded) {
            let nr = crows.min(rows - r0);
            let n = ccols.min(cols - c0);
            if n == cols {
                // The chunk spans whole rows, so it is one contiguous block.
                let dst = r0 * cols * elem;
                out[dst..dst + nr * n * elem].copy_from_slice(&chunk[..nr * n * elem]);
                continue;
            }
            let src = chunk[..nr * ccols * elem].chunks_exact(ccols * elem);
            let dst = out[(r0 * cols + c0) * elem..].chunks_mut(cols * elem);
            for (src, dst) in src.zip(dst) {
                dst[..n * elem].copy_from_slice(&src[..n * elem]);
            }
        }
    }
    Ok(out)
}

/// One table of a `.refl` file opened for reading row ranges of its columns, so
/// a file larger than memory can be read block by block and from several threads
/// at once. Only the chunks that cover a range are read, by positional reads of the
/// file from each column's chunk index (built on the column's first read), and
/// decompressed by the caller's thread: no HDF5 call, so no HDF5 lock, per chunk.
///
/// Columns stored without a filter (DIALS and quicken compress every non-empty
/// column) are read whole on first use and kept.
pub struct TableReader {
    path: String,
    nrows: usize,
    /// The table's `experiment_ids` → `identifiers` map.
    pub identifiers: std::collections::BTreeMap<u64, String>,
    columns: std::collections::BTreeMap<String, ColumnReader>,
    // Keeps the file open for the datasets.
    _file: hdf5::File,
}

/// The file a [`TableReader`] reads chunks from, opened for positional reads.
type RawFile = std::sync::Arc<std::fs::File>;

impl std::fmt::Debug for TableReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TableReader")
            .field("path", &self.path)
            .field("nrows", &self.nrows)
            .field("columns", &self.columns.keys().collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}

struct ColumnReader {
    ds: Dataset,
    h: String,
    /// The file, for chunk reads outside HDF5.
    raw: RawFile,
    /// Where the column's chunks are in `raw`; built on first read.
    index: std::sync::OnceLock<ChunkIndex>,
    elem: ElemType,
    /// Elements per row: 1 for an `(N,)` dataset.
    cols: usize,
    /// The second dimension of an `(N, W)` dataset.
    width: Option<usize>,
    /// Chunk rows and columns; `None` for an unfiltered dataset.
    chunk: Option<(usize, usize)>,
    whole: std::sync::OnceLock<Vec<u8>>,
}

impl TableReader {
    /// Open the single table of `path`, with the columns whose names `wanted`
    /// accepts (shoebox groups are skipped). Fails if the file holds more than
    /// one table.
    pub fn open(path: &Path, wanted: impl Fn(&str) -> bool) -> Result<Self> {
        let h = path.display().to_string();
        let (file, mut groups) = open_tables(path)?;
        let raw: RawFile = std::sync::Arc::new(std::fs::File::open(path).ctx(&h)?);
        if groups.len() != 1 {
            return Err(e(
                &h,
                format!("{} reflection tables, expected one", groups.len()),
            ));
        }
        let group = groups.pop().expect("one group");
        let identifiers = read_identifiers(&group)?;
        let mut columns = std::collections::BTreeMap::new();
        let mut nrows = None;
        for name in group.member_names().ctx(&h)? {
            if !wanted(&name) {
                continue;
            }
            let Ok(ds) = group.dataset(&name) else {
                continue;
            };
            let column = ColumnReader::new(ds, raw.clone())?;
            let rows = column.ds.shape().first().copied().unwrap_or(0);
            if *nrows.get_or_insert(rows) != rows {
                return Err(e(&column.h, "columns differ in length"));
            }
            columns.insert(name, column);
        }
        Ok(Self {
            path: h,
            nrows: nrows.unwrap_or(0),
            identifiers,
            columns,
            _file: file,
        })
    }

    /// The file's path, for messages.
    pub fn path(&self) -> &str {
        &self.path
    }

    /// The number of rows (0 if none of the wanted columns exist).
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Whether the table has column `name` (among those wanted at [`Self::open`]).
    pub fn has(&self, name: &str) -> bool {
        self.columns.contains_key(name)
    }

    /// The names of the columns opened, in name order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.columns.keys().map(String::as_str)
    }

    /// A row count of at least `target` rounded down to a whole number of every
    /// opened column's chunks, so that consecutive ranges of it starting at a
    /// multiple of it decode each chunk once. `target` itself if the chunk rows
    /// have no common multiple of at most `4·target`.
    pub fn aligned_rows(&self, target: usize) -> usize {
        fn gcd(a: usize, b: usize) -> usize {
            if b == 0 { a } else { gcd(b, a % b) }
        }
        let mut lcm = 1;
        for c in self.columns.values() {
            if let Some((rows, _)) = c.chunk {
                lcm = lcm / gcd(lcm, rows) * rows;
                if lcm > 4 * target {
                    return target;
                }
            }
        }
        (target / lcm).max(1) * lcm
    }

    /// Rows `rows` of column `name`.
    pub fn read(&self, name: &str, rows: std::ops::Range<usize>) -> Result<Column> {
        let column = self
            .columns
            .get(name)
            .ok_or_else(|| e(&self.path, format!("no column {name}")))?;
        if rows.start > rows.end || rows.end > self.nrows {
            return Err(e(
                &column.h,
                format!("rows {rows:?} outside the table's {}", self.nrows),
            ));
        }
        let bytes = column.read_rows(rows)?;
        typed_column(&column.h, column.elem, column.width, &bytes)
    }
}

impl ColumnReader {
    fn new(ds: Dataset, raw: RawFile) -> Result<Self> {
        let h = ds.name();
        let elem = elem_type(&ds).map_err(|err| e(&h, err))?;
        let shape = ds.shape();
        let width = match shape.len() {
            1 => None,
            2 => Some(shape[1]),
            d => return Err(e(&h, format!("{d}-dimensional columns are not supported"))),
        };
        let fl = filters(&ds).ctx(&h)?;
        let chunk = if fl.is_empty() || shape.iter().product::<usize>() == 0 {
            None
        } else {
            if fl.len() != 1 || fl[0].id != bslz4::FILTER_ID as i32 {
                return Err(e(
                    &h,
                    format!(
                        "unsupported filters {:?}",
                        fl.iter().map(|f| &f.name).collect::<Vec<_>>()
                    ),
                ));
            }
            let cdims = chunk_dims(&ds).ctx(&h)?;
            Some((cdims[0], cdims.get(1).copied().unwrap_or(1)))
        };
        Ok(Self {
            ds,
            h,
            elem,
            cols: width.unwrap_or(1),
            width,
            chunk,
            raw,
            index: std::sync::OnceLock::new(),
            whole: std::sync::OnceLock::new(),
        })
    }

    /// The little-endian bytes of `rows`, row-major.
    fn read_rows(&self, rows: std::ops::Range<usize>) -> Result<Vec<u8>> {
        let elem = self.elem.size();
        let row_bytes = self.cols * elem;
        let Some((crows, ccols)) = self.chunk else {
            if self.whole.get().is_none() {
                // A racing thread reads the same bytes; the first to finish is kept.
                let _ = self.whole.set(read_bytes(&self.ds, elem)?);
            }
            let whole = self.whole.get().expect("just set");
            return Ok(whole[rows.start * row_bytes..rows.end * row_bytes].to_vec());
        };
        if self.index.get().is_none() {
            // A racing thread builds the same index; the first to finish is kept.
            let _ = self.index.set(ChunkIndex::of(&self.ds).ctx(&self.h)?);
        }
        let index = self.index.get().expect("just set");
        let mut out = vec![0u8; rows.len() * row_bytes];
        let mut raw = Vec::new();
        let mut dec = vec![0u8; crows * ccols * elem];
        let mut r0 = rows.start / crows * crows;
        while r0 < rows.end {
            // The rows of this chunk row that are wanted.
            let first = rows.start.max(r0);
            let last = rows.end.min(r0 + crows);
            for c0 in (0..self.cols).step_by(ccols) {
                let offset: Vec<u64> = if self.width.is_none() {
                    vec![r0 as u64]
                } else {
                    vec![r0 as u64, c0 as u64]
                };
                let mask = index
                    .read(&self.raw, &self.h, &offset, &mut raw)
                    .ctx(&self.h)?;
                let chunk: &[u8] = if mask & 1 != 0 {
                    &raw
                } else {
                    bslz4::decode(&raw, elem, &mut dec).ctx(&self.h)?;
                    &dec
                };
                let n = ccols.min(self.cols - c0);
                if chunk.len() < crows * ccols * elem {
                    return Err(e(&self.h, format!("short chunk at {offset:?}")));
                }
                for r in first..last {
                    let src = ((r - r0) * ccols) * elem;
                    let dst = ((r - rows.start) * self.cols + c0) * elem;
                    out[dst..dst + n * elem].copy_from_slice(&chunk[src..src + n * elem]);
                }
            }
            r0 += crows;
        }
        Ok(out)
    }
}

/// Open `path` and return its table groups (the groups of the last group under
/// `/dials`, in numeric order).
fn open_tables(path: &Path) -> Result<(hdf5::File, Vec<Group>)> {
    let h = (path.display()).to_string();
    let file = hdf5::File::open(path).ctx(&h)?;
    let root: &Group = &file;
    let file_type = quicken_h5io::attr_string(root, "file_type").ctx(&h)?;
    if file_type.as_deref() != Some("dials_processed_data") {
        return Err(e(path.display(), "not a DIALS reflection file"));
    }
    let version = root
        .attr("file_version")
        .and_then(|a| a.read_scalar::<i64>())
        .ctx(&h)?;
    if version != 1 {
        return Err(e(
            path.display(),
            format!("file_version {version} is not supported (only 1)"),
        ));
    }
    let dials = root.group("dials").ctx(&h)?;
    let names = dials.member_names().ctx(&h)?;
    let last = names
        .last()
        .ok_or_else(|| e(path.display(), "no groups under /dials"))?;
    let processing = dials.group(last).ctx(&h)?;
    let mut groups = processing.member_names().ctx(&h)?;
    // group_0, group_1, … in numeric order.
    groups.sort_by_key(|g| {
        g.strip_prefix("group_")
            .and_then(|n| n.parse::<u64>().ok())
            .unwrap_or(u64::MAX)
    });
    let groups = groups
        .iter()
        .map(|g| processing.group(g).ctx(&h))
        .collect::<Result<Vec<_>>>()?;
    Ok((file, groups))
}

/// A table group's `experiment_ids` → `identifiers` map.
fn read_identifiers(group: &Group) -> Result<std::collections::BTreeMap<u64, String>> {
    let h = (group.name()).to_string();
    let ids: Vec<u64> = group
        .attr("experiment_ids")
        .and_then(|a| a.read_raw())
        .ctx(&h)?;
    let names = group.attr("identifiers").ctx(&h)?;
    if names.size() == 0 {
        // h5py stores an empty list as float64, which does not read as strings
        // (xia2's group tables have no identifiers).
        return Ok(Default::default());
    }
    let names: Vec<VarLenUnicode> = names.read_raw().ctx(&h)?;
    Ok(ids
        .into_iter()
        .zip(names)
        .map(|(i, s)| (i, s.as_str().to_owned()))
        .collect())
}

fn decode_column(ds: &Dataset) -> Result<Column> {
    let t = elem_type(ds).map_err(|err| e(ds.name(), err))?;
    let shape = ds.shape();
    let bytes = read_bytes(ds, t.size())?;
    typed_column(&ds.name(), t, shape.get(1).copied(), &bytes)
}

/// Little-endian `bytes` as a column of element type `t`, `(N,)` or `(N, width)`.
fn typed_column(h: &str, t: ElemType, width: Option<usize>, bytes: &[u8]) -> Result<Column> {
    let words4 = || bytes.as_chunks::<4>().0.iter().copied();
    let words8 = || bytes.as_chunks::<8>().0.iter().copied();
    Ok(match (t, width) {
        (ElemType::Signed(4), None) => Column::Int(words4().map(i32::from_le_bytes).collect()),
        (ElemType::Unsigned(8), None) => Column::SizeT(words8().map(u64::from_le_bytes).collect()),
        (ElemType::Float(8), None) => Column::Double(words8().map(f64::from_le_bytes).collect()),
        (ElemType::Float(8), Some(3)) => {
            let v: Vec<f64> = words8().map(f64::from_le_bytes).collect();
            Column::Vec3Double(v.as_chunks::<3>().0.to_vec())
        }
        (ElemType::Bool, None) => Column::Bool(bytes.iter().map(|&b| b != 0).collect()),
        (ElemType::Signed(4), Some(3)) => {
            let v: Vec<i32> = words4().map(i32::from_le_bytes).collect();
            Column::MillerIndex(v.as_chunks::<3>().0.to_vec())
        }
        (ElemType::Signed(4), Some(6)) => {
            let v: Vec<i32> = words4().map(i32::from_le_bytes).collect();
            Column::Int6(v.as_chunks::<6>().0.to_vec())
        }
        _ => {
            return Err(e(
                h,
                format!("unsupported column type {t} with row width {width:?}"),
            ));
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table::flags;

    fn tmp(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("quicken-refl-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    fn table(n: usize) -> ReflectionTable {
        let mut t = ReflectionTable::new();
        let i = |k: usize| k as i32;
        t.insert("id", Column::Int((0..n).map(|k| i(k % 3)).collect()))
            .unwrap();
        t.insert("flags", Column::SizeT(vec![flags::STRONG; n]))
            .unwrap();
        t.insert(
            "intensity.sum.value",
            Column::Double((0..n).map(|k| k as f64 * 0.25 - 3.0).collect()),
        )
        .unwrap();
        t.insert(
            "xyzobs.px.value",
            Column::Vec3Double((0..n).map(|k| [k as f64, 1.5, -0.1 * k as f64]).collect()),
        )
        .unwrap();
        t.insert(
            "bbox",
            Column::Int6((0..n).map(|k| [i(k), i(k) + 2, -1, 4, 0, 1]).collect()),
        )
        .unwrap();
        t.insert(
            "miller_index",
            Column::MillerIndex((0..n).map(|k| [i(k), -i(k), 3]).collect()),
        )
        .unwrap();
        t.insert(
            "entering",
            Column::Bool((0..n).map(|k| k % 2 == 0).collect()),
        )
        .unwrap();
        t.insert(
            "shoebox",
            Column::Shoebox(
                (0..n)
                    .map(|k| {
                        let w = 1 + (k % 3) as i32;
                        let size = (w * 2) as usize;
                        Shoebox {
                            panel: (k % 2) as u64,
                            bbox: [i(k), i(k) + w, 5, 7, 0, 1],
                            data: (0..size).map(|j| (k + j) as f32 * 0.5).collect(),
                            background: vec![0.25; size],
                            mask: (0..size).map(|j| (j % 2 * 5) as u8).collect(),
                        }
                    })
                    .collect(),
            ),
        )
        .unwrap();
        t.identifiers = [(0, "a".to_owned()), (1, "b".into()), (2, "ü".into())].into();
        t
    }

    #[test]
    fn shoebox_reader_matches_the_whole_column() {
        // About 600 k pixels: several 1 MiB chunks of f32 and of u8.
        let boxes: Vec<Shoebox> = (0..3000)
            .map(|k| {
                let (w, h, d) = (1 + k % 13, 1 + k % 7, 1 + k % 5);
                let n = (w * h * d) as usize;
                Shoebox {
                    panel: (k % 2) as u64,
                    bbox: [k, k + w, 0, h, 2, 2 + d],
                    data: (0..n).map(|j| (k as usize * 31 + j) as f32).collect(),
                    background: (0..n).map(|j| j as f32 * 0.25).collect(),
                    mask: (0..n).map(|j| (j + k as usize) as u8).collect(),
                }
            })
            .collect();
        let mut t = ReflectionTable::new();
        t.insert("shoebox", Column::Shoebox(boxes.clone())).unwrap();
        let path = tmp("shoebox_reader.refl");
        write(&path, &[t]).unwrap();
        let mut reader = ShoeboxReader::open(&path).unwrap();
        assert_eq!(reader.len(), boxes.len());
        let rows: Vec<usize> = (0..boxes.len())
            .filter(|r| r % 7 == 0 || r % 11 == 3 || *r == boxes.len() - 1)
            .collect();
        // Windows smaller than some boxes, smaller than a chunk, and the default.
        for window in [100, 5000, ShoeboxReader::WINDOW_PIXELS] {
            let mut seen = Vec::new();
            let mut batches = 0;
            reader
                .visit_in(&rows, window, |batch| {
                    batches += 1;
                    seen.extend(batch);
                    Ok(())
                })
                .unwrap();
            assert_eq!(seen.len(), rows.len(), "window {window}");
            for ((row, sb), &want) in seen.iter().zip(&rows) {
                assert_eq!(*row, want);
                assert_eq!(sb, &boxes[want], "row {want}, window {window}");
            }
            assert!(window < ShoeboxReader::WINDOW_PIXELS || batches == 1);
            assert!(window > 100 || batches > 100);
        }
        assert!(reader.visit(&[5, 5], |_| Ok(())).is_err());
        assert!(reader.visit(&[boxes.len()], |_| Ok(())).is_err());
        std::fs::remove_file(path).unwrap();
    }

    /// `table(n)` without the shoebox column, its rows split at `cuts`.
    fn pieces(n: usize, cuts: &[usize]) -> (ReflectionTable, Vec<ReflectionTable>) {
        let mut whole = table(n);
        whole.remove("shoebox");
        let mut bounds = vec![0];
        bounds.extend_from_slice(cuts);
        bounds.push(n);
        let parts = bounds
            .windows(2)
            .map(|w| {
                let rows: Vec<usize> = (w[0]..w[1]).collect();
                let mut part = ReflectionTable::new();
                for (name, column) in whole.columns() {
                    part.insert(name, column.select(&rows)).unwrap();
                }
                part
            })
            .collect();
        (whole, parts)
    }

    #[test]
    fn table_writer_matches_a_single_write() {
        // Pieces that straddle chunk boundaries (131072 rows of 8 bytes), an empty
        // piece, and a whole table in one piece.
        for (n, cuts) in [
            (300_001, vec![1, 131_071, 131_072, 131_072, 200_000]),
            (7, vec![]),
            (0, vec![]),
        ] {
            let (whole, parts) = pieces(n, &cuts);
            let one = tmp(&format!("w{n}.refl"));
            write(&one, std::slice::from_ref(&whole)).unwrap();
            let streamed = tmp(&format!("s{n}.refl"));
            let mut w = TableWriter::create(&streamed, n, &whole.identifiers).unwrap();
            for part in &parts {
                w.append(part).unwrap();
            }
            w.finish().unwrap();
            let mut back = read(&streamed).unwrap();
            assert_eq!(back.len(), 1);
            let back = back.pop().unwrap();
            assert_eq!(back.identifiers, whole.identifiers, "{n} rows");
            if n > 0 {
                assert_eq!(back, whole, "{n} rows");
                assert_eq!(read(&one).unwrap(), vec![whole], "{n} rows");
            }
        }
    }

    #[test]
    fn table_writer_rejects_mismatches() {
        let (whole, parts) = pieces(10, &[4]);
        // Too few rows.
        let mut w = TableWriter::create(&tmp("few.refl"), 10, &whole.identifiers).unwrap();
        w.append(&parts[0]).unwrap();
        assert!(w.finish().is_err());
        // Too many rows.
        let mut w = TableWriter::create(&tmp("many.refl"), 5, &whole.identifiers).unwrap();
        assert!(w.append(&parts[1]).is_err());
        // A different column set.
        let mut w = TableWriter::create(&tmp("cols-differ.refl"), 10, &whole.identifiers).unwrap();
        w.append(&parts[0]).unwrap();
        let mut other = parts[1].clone();
        other.remove("entering");
        assert!(w.append(&other).is_err());
    }

    #[test]
    fn read_columns_decodes_only_the_wanted_columns() {
        let path = tmp("cols.refl");
        write(&path, &[table(5)]).unwrap();
        let back = read_columns(&path, |n| n == "id" || n == "miller_index").unwrap();
        let names: Vec<&str> = back[0].columns().map(|(n, _)| n).collect();
        assert_eq!(names, ["id", "miller_index"]);
        assert_eq!(back[0].get("id"), table(5).get("id"));
        assert_eq!(back[0].identifiers, table(5).identifiers);
    }

    #[test]
    fn table_reader_reads_row_ranges() {
        // Ranges inside one chunk, across chunk boundaries (131072 rows of 8 bytes,
        // fewer for the wider columns), empty, and the whole table.
        let n = 300_001;
        let (whole, _) = pieces(n, &[]);
        let path = tmp("ranges.refl");
        write(&path, std::slice::from_ref(&whole)).unwrap();
        let reader = TableReader::open(&path, |name| name != "bbox").unwrap();
        assert_eq!(reader.nrows(), n);
        assert_eq!(reader.identifiers, whole.identifiers);
        assert!(reader.has("miller_index") && !reader.has("bbox"));
        for range in [
            0..1,
            5..5,
            131_070..131_075,
            43_000..262_200,
            299_990..n,
            0..n,
        ] {
            let rows: Vec<usize> = range.clone().collect();
            for (name, column) in whole.columns().filter(|(name, _)| *name != "bbox") {
                let got = reader.read(name, range.clone()).unwrap();
                assert_eq!(got, column.select(&rows), "{name} {range:?}");
            }
        }
        assert!(reader.read("id", 0..n + 1).is_err());
        assert!(reader.read("bbox", 0..1).is_err());
        // An empty table: columns are stored unfiltered.
        let (empty, _) = pieces(0, &[]);
        let path = tmp("ranges-empty.refl");
        write(&path, &[empty]).unwrap();
        let reader = TableReader::open(&path, |_| true).unwrap();
        assert_eq!(reader.nrows(), 0);
        assert_eq!(reader.read("id", 0..0).unwrap(), Column::Int(vec![]));
        // Two tables in one file are refused.
        let path = tmp("ranges-two.refl");
        write(&path, &[table(2), table(2)]).unwrap();
        assert!(TableReader::open(&path, |_| true).is_err());
    }

    #[test]
    fn deferred_shoeboxes_are_copied_or_selected() {
        for n in [1, 7, 300_001] {
            let src = tmp(&format!("deferred{n}.refl"));
            let t = table(n);
            write(&src, std::slice::from_ref(&t)).unwrap();
            let (read_back, deferred) = read_deferring(&src, |c| c == "shoebox").unwrap();
            assert!(deferred.contains("shoebox") && read_back.get("shoebox").is_none());

            // All rows in order: the group is copied as stored.
            let out = tmp(&format!("deferred{n}-copy.refl"));
            write_with_deferred(&out, read_back.clone(), &deferred, None).unwrap();
            assert_eq!(read(&out).unwrap(), vec![t.clone()]);
            let all: Vec<usize> = (0..n).collect();
            write_with_deferred(&out, read_back.clone(), &deferred, Some(&all)).unwrap();
            assert_eq!(read(&out).unwrap(), vec![t.clone()]);

            // Reordered and dropped rows: the shoeboxes follow their rows.
            let rows: Vec<usize> = (0..n).rev().step_by(2).collect();
            let mut picked = ReflectionTable::new();
            picked.identifiers = read_back.identifiers.clone();
            for (name, c) in read_back.columns() {
                picked.insert(name, c.select(&rows)).unwrap();
            }
            write_with_deferred(&out, picked, &deferred, Some(&rows)).unwrap();
            let mut expected = ReflectionTable::new();
            expected.identifiers = t.identifiers.clone();
            for (name, c) in t.columns() {
                expected.insert(name, c.select(&rows)).unwrap();
            }
            assert_eq!(read(&out).unwrap(), vec![expected]);
        }
    }

    #[test]
    fn round_trip() {
        // Several chunks with a partial last one (1 MiB of 8-byte rows = 131072 rows).
        for n in [0, 1, 7, 300_001] {
            let path = tmp(&format!("t{n}.refl"));
            let t = table(n);
            write(&path, &[t.clone(), table(2)]).unwrap();
            let back = read(&path).unwrap();
            assert_eq!(back, vec![t, table(2)], "{n} rows");
        }
    }
}
