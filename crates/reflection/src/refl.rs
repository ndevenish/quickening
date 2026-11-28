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
    ElemType, chunk_dims, dcpl_with_filter, elem_type, filters, read_chunk, write_chunk,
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
            Column::Int(v) => write_column::<i32, 1>(group, name, v.iter().map(|&x| [x]))?,
            Column::SizeT(v) => write_column::<u64, 1>(group, name, v.iter().map(|&x| [x]))?,
            Column::Double(v) => write_column::<f64, 1>(group, name, v.iter().map(|&x| [x]))?,
            Column::Vec3Double(v) => write_column::<f64, 3>(group, name, v.iter().copied())?,
            Column::Int6(v) => write_column::<i32, 6>(group, name, v.iter().copied())?,
            Column::MillerIndex(v) => write_column::<i32, 3>(group, name, v.iter().copied())?,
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

macro_rules! scalar {
    ($($t:ty),*) => {$(
        impl Scalar for $t {
            const SIZE: usize = size_of::<$t>();
            fn put(self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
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
    write_column::<f32, 1>(&g, "shoebox_data", data.iter().map(|&x| [x]))?;
    let bg = flat(|s| &s.background);
    write_column::<f32, 1>(&g, "shoebox_background", bg.iter().map(|&x| [x]))?;
    let mask: Vec<u8> = v.iter().flat_map(|s| s.mask.iter().copied()).collect();
    write_column::<u8, 1>(&g, "shoebox_mask", mask.iter().map(|&x| [x]))?;
    write_column::<i32, 6>(&g, "bbox", v.iter().map(|s| s.bbox))?;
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

/// Write rows of `W` scalars as an `(N,)` (`W = 1`) or `(N, W)` dataset, chunked by
/// whole rows and compressed with bitshuffle/LZ4.
fn write_column<T: Scalar, const W: usize>(
    group: &Group,
    name: &str,
    rows: impl ExactSizeIterator<Item = [T; W]>,
) -> Result<()> {
    let h = (format!("{}/{name}", group.name())).to_string();
    let n = rows.len();
    let shape: Vec<usize> = if W == 1 { vec![n] } else { vec![n, W] };
    if n == 0 {
        // A chunk may not exceed a fixed empty extent: store it contiguous.
        group.new_dataset::<T>().shape(shape).create(name).ctx(&h)?;
        return Ok(());
    }
    let row_bytes = W * T::SIZE;
    let chunk_rows = (CHUNK_BYTES / row_bytes).clamp(1, n);
    let chunk: Vec<usize> = if W == 1 {
        vec![chunk_rows]
    } else {
        vec![chunk_rows, W]
    };
    let dcpl = dcpl_with_filter(
        bslz4::FILTER_ID as i32,
        &[0, 4, T::SIZE as u32, 0, bslz4::COMPRESS_LZ4],
    )
    .ctx(&h)?;
    let ds = group
        .new_dataset::<T>()
        .set_dcpl(&dcpl)
        .shape(shape)
        .chunk(chunk)
        .create(name)
        .ctx(&h)?;
    let mut rows = rows.peekable();
    let mut buf = Vec::with_capacity(chunk_rows * row_bytes);
    let mut start = 0;
    while rows.peek().is_some() {
        buf.clear();
        for row in rows.by_ref().take(chunk_rows) {
            for x in row {
                x.put(&mut buf);
            }
        }
        // Edge chunks are written whole.
        buf.resize(chunk_rows * row_bytes, 0);
        let offset: Vec<u64> = if W == 1 {
            vec![start as u64]
        } else {
            vec![start as u64, 0]
        };
        write_chunk(&ds, &offset, 0, &bslz4::encode(&buf, T::SIZE, 0)).ctx(&h)?;
        start += chunk_rows;
    }
    Ok(())
}

/// Read every table of a `.refl` file (the groups of the last group under `/dials`).
pub fn read(path: &Path) -> Result<Vec<ReflectionTable>> {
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
    groups
        .iter()
        .map(|g| decode_table(&processing.group(g).ctx(&h)?))
        .collect()
}

fn decode_table(group: &Group) -> Result<ReflectionTable> {
    let h = (group.name()).to_string();
    let mut table = ReflectionTable::new();
    let ids: Vec<u64> = group
        .attr("experiment_ids")
        .and_then(|a| a.read_raw())
        .ctx(&h)?;
    let names: Vec<VarLenUnicode> = group
        .attr("identifiers")
        .and_then(|a| a.read_raw())
        .ctx(&h)?;
    table.identifiers = ids
        .into_iter()
        .zip(names)
        .map(|(i, s)| (i, s.as_str().to_owned()))
        .collect();
    for name in group.member_names().ctx(&h)? {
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
    let mut raw = Vec::new();
    let mut dec = vec![0u8; cn * elem];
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
    for r0 in (0..rows).step_by(crows) {
        for c0 in (0..cols).step_by(ccols) {
            let offset: Vec<u64> = if shape.len() == 1 {
                vec![r0 as u64]
            } else {
                vec![r0 as u64, c0 as u64]
            };
            let mask = read_chunk(ds, &offset, &mut raw).ctx(&h)?;
            let chunk: &[u8] = if mask & 1 != 0 {
                &raw
            } else {
                bslz4::decode(&raw, elem, &mut dec).ctx(&h)?;
                &dec
            };
            for r in 0..crows.min(rows - r0) {
                let n = ccols.min(cols - c0);
                let src = &chunk[r * ccols * elem..(r * ccols + n) * elem];
                let dst = ((r0 + r) * cols + c0) * elem;
                out[dst..dst + n * elem].copy_from_slice(src);
            }
        }
    }
    Ok(out)
}

fn decode_column(ds: &Dataset) -> Result<Column> {
    let t = elem_type(ds).map_err(|err| e(ds.name(), err))?;
    let shape = ds.shape();
    let bytes = read_bytes(ds, t.size())?;
    let words4 = || bytes.as_chunks::<4>().0.iter().copied();
    let words8 = || bytes.as_chunks::<8>().0.iter().copied();
    let width = shape.get(1).copied();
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
                ds.name(),
                format!("unsupported column type {t} with shape {shape:?}"),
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
