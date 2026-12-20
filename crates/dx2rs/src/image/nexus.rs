//! Frames of an NXmx file, read as raw bitshuffle/LZ4 chunks (docs/ingest.md §3).
//!
//! Supported layouts: a chunked `(N, H, W)` dataset with one `(1, H, W)` chunk per frame
//! and the bitshuffle/LZ4 filter, either directly or through a whole-frame virtual dataset
//! whose mappings each map complete frames. The frame → source table is built once at open.
//! Anything else is rejected with an error naming the dataset and the rule it breaks.

use std::path::{Path, PathBuf};

use quicken_codecs::bslz4;
use quicken_h5io::chunk::{self, ElemType, Layout, Selection, VdsMapping};
use quicken_h5io::{self as h5, File, hdf5};

use super::{
    DeclaredType, ImageBuf, ImageError, ImageSource, PixelType, RawChunk, Result, ValueMap,
};
use crate::format::nxmx::Nxmx;

fn ierr(m: impl Into<String>) -> ImageError {
    ImageError(m.into())
}

/// A chunked source dataset.
#[derive(Debug)]
struct Source {
    ds: hdf5::Dataset,
    /// Where each frame's chunk is in the dataset's file, built at the first read:
    /// chunks are then read with positional reads, outside the HDF5 library lock,
    /// so reader threads do not queue on it (docs/validation.md, integration thread
    /// scaling). `None` if the index could not be built or did not reproduce HDF5's
    /// bytes; those reads go through HDF5.
    direct: std::sync::OnceLock<Option<(std::fs::File, chunk::ChunkIndex)>>,
    /// `file//dataset`, for messages.
    label: String,
    /// Whether the dataset has the bitshuffle/LZ4 filter (else every chunk is raw pixels).
    filtered: bool,
    /// Whether the bitshuffle filter is optional (chunks may be stored raw).
    optional: bool,
}

/// Frames `[start, start + len)` of the image stack come from frames
/// `[src_start, src_start + len)` of `sources[source]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Segment {
    start: usize,
    len: usize,
    source: usize,
    src_start: usize,
}

/// NXmx image frames read as raw chunks.
#[derive(Debug)]
pub struct NexusImageSource {
    path: PathBuf,
    data_path: String,
    n_images: usize,
    shape: (usize, usize),
    pixel_type: PixelType,
    value_map: ValueMap,
    sources: Vec<Source>,
    segments: Vec<Segment>,
}

// hdf5-metno handles are reference-counted ids and every HDF5 call takes the library's
// global lock, so the source can be shared across reader threads.
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<NexusImageSource>();
};

/// The `(frame start, frame count, slow, fast)` of a selection that covers whole frames,
/// or why it does not.
fn whole_frames(
    sel: &Selection,
    extent: &[u64],
    shape: (usize, usize),
) -> std::result::Result<(usize, usize), String> {
    let (h, w) = (shape.0 as u64, shape.1 as u64);
    let dims: Vec<(u64, u64)> = match sel {
        Selection::All => extent.iter().map(|&e| (0, e)).collect(),
        Selection::Regular(s) => {
            let mut out = Vec::new();
            for d in 0..s.start.len() {
                let Some(count) = s.count[d] else {
                    return Err("an unlimited selection".into());
                };
                // Contiguous only: one block, or blocks that abut (stride == block).
                if count > 1 && s.stride[d] != s.block[d] {
                    return Err(format!("a strided selection in dimension {d}"));
                }
                out.push((s.start[d], count * s.block[d]));
            }
            out
        }
        Selection::Other(what) => return Err(what.clone()),
    };
    if dims.len() != 3 {
        return Err(format!("a {}-dimensional selection", dims.len()));
    }
    if dims[1] != (0, h) || dims[2] != (0, w) {
        return Err(format!(
            "a selection of rows {}..{} and columns {}..{} (frames are {h} × {w}): \
             frames split across sources are not supported yet",
            dims[1].0,
            dims[1].0 + dims[1].1,
            dims[2].0,
            dims[2].0 + dims[2].1
        ));
    }
    Ok((dims[0].0 as usize, dims[0].1 as usize))
}

impl NexusImageSource {
    /// Open the image data of an NXmx file.
    pub fn open(path: &Path) -> Result<NexusImageSource> {
        let nx = Nxmx::open(path)?;
        Self::from_nxmx(&nx)
    }

    pub fn from_nxmx(nx: &Nxmx) -> Result<NexusImageSource> {
        let paths = nx.data_paths()?;
        let paths: Vec<&str> = paths.iter().map(String::as_str).collect();
        Self::from_datasets(nx.file(), &paths, nx.bit_depth()?)
    }

    /// The `(N, H, W)` image stack at `data_path` in `master`, with dxtbx's bit depth.
    pub fn from_dataset(
        master: &File,
        data_path: &str,
        bit_depth: Option<u32>,
    ) -> Result<NexusImageSource> {
        Self::from_datasets(master, &[data_path], bit_depth)
    }

    /// The image stacks at `data_paths` in `master`, concatenated in that order (an
    /// Eiger filewriter's `data_000001`, `data_000002`, …): each `(N_i, H, W)` with the
    /// same frame size and type, and each a chunked dataset or a whole-frame VDS.
    pub fn from_datasets(
        master: &File,
        data_paths: &[&str],
        bit_depth: Option<u32>,
    ) -> Result<NexusImageSource> {
        let master_path = &master.path;
        let Some(&data_path) = data_paths.first() else {
            return Err(ierr(format!("{}: no image data", master_path.display())));
        };
        let mut sources = Vec::new();
        let mut segments = Vec::new();
        let mut frame = None;
        let mut declared = None;
        let mut offset = 0;
        for &path in data_paths {
            let ds = master.dataset(path)?;
            let master_label = format!("{}//{path}", master_path.display());
            let shape = ds.shape();
            if shape.len() != 3 {
                return Err(ierr(format!(
                    "{master_label}: image data has shape {shape:?}; only (N, H, W) is supported"
                )));
            }
            let this_frame = (shape[1], shape[2]);
            if *frame.get_or_insert(this_frame) != this_frame {
                return Err(ierr(format!(
                    "{master_label}: frames are {} × {}, not {} × {} as in {data_path}",
                    this_frame.0,
                    this_frame.1,
                    frame.unwrap().0,
                    frame.unwrap().1
                )));
            }
            let this_declared = match chunk::elem_type(&ds)? {
                ElemType::Unsigned(n) => DeclaredType::Unsigned(n),
                ElemType::Signed(n) => DeclaredType::Signed(n),
                t @ (ElemType::Float(_) | ElemType::Bool) => {
                    return Err(ierr(format!(
                        "{master_label}: {t} image data is not supported"
                    )));
                }
            };
            if *declared.get_or_insert(this_declared) != this_declared {
                return Err(ierr(format!(
                    "{master_label}: {this_declared:?} images, not {:?} as in {data_path}",
                    declared.unwrap()
                )));
            }
            let frame = this_frame;
            match chunk::layout(&ds)? {
                Layout::Virtual => {
                    let dir = master_path.parent().unwrap_or(Path::new("."));
                    for (i, m) in chunk::virtual_mappings(&ds)?.iter().enumerate() {
                        let (src_ds, src_label) = open_mapping_source(master, dir, m)
                            .map_err(|e| ierr(format!("{master_label}: VDS mapping {i}: {e}")))?;
                        let rule = |e: String| {
                            ierr(format!(
                                "{master_label}: VDS mapping {i} ({src_label}) has {e}; only \
                                 mappings of whole frames are supported"
                            ))
                        };
                        let (start, len) = whole_frames(
                            &m.vds,
                            &shape.iter().map(|&x| x as u64).collect::<Vec<_>>(),
                            frame,
                        )
                        .map_err(rule)?;
                        // An `All` source selection covers the source's current extent,
                        // which the mapping does not record.
                        let src_extent: Vec<u64> = match m.src {
                            chunk::Selection::All => {
                                src_ds.shape().iter().map(|&x| x as u64).collect()
                            }
                            _ => m.src_shape.clone(),
                        };
                        let (src_start, src_len) =
                            whole_frames(&m.src, &src_extent, frame).map_err(rule)?;
                        if len != src_len {
                            return Err(rule(format!(
                                "{len} virtual frames mapped from {src_len} source frames"
                            )));
                        }
                        let source = sources.len();
                        sources.push(check_source(src_ds, src_label, frame)?);
                        segments.push(Segment {
                            start: offset + start,
                            len,
                            source,
                            src_start,
                        });
                    }
                }
                _ => {
                    let source = sources.len();
                    sources.push(check_source(ds.clone(), master_label.clone(), frame)?);
                    segments.push(Segment {
                        start: offset,
                        len: shape[0],
                        source,
                        src_start: 0,
                    });
                }
            }
            offset += shape[0];
        }
        let (frame, declared) = (frame.expect("one dataset"), declared.expect("one dataset"));
        let master_label = format!("{}//{data_path}", master_path.display());
        let shape = [offset, frame.0, frame.1];
        segments.sort_by_key(|s| s.start);
        for w in segments.windows(2) {
            if w[0].start + w[0].len > w[1].start {
                return Err(ierr(format!(
                    "{master_label}: VDS mappings overlap at frame {}",
                    w[1].start
                )));
            }
        }

        // Element size from the first frame's chunk header, cross-checked against the
        // filter parameters and the declared types (ingest §4.1).
        let mut src = Self {
            path: master_path.clone(),
            data_path: data_path.to_string(),
            n_images: shape[0],
            shape: frame,
            pixel_type: PixelType::U16,
            value_map: ValueMap {
                declared,
                bit_depth,
            },
            sources,
            segments,
        };
        if let Some(first) = src.segments.first() {
            let mut raw = RawChunk::default();
            src.read_raw(first.start, &mut raw)?;
            let es = src.chunk_elem_size(&raw)?;
            src.pixel_type = PixelType::from_size(es).ok_or_else(|| {
                ierr(format!(
                    "{master_label}: {es}-byte pixels are not supported (u16 and u32 only)"
                ))
            })?;
            let s = &src.sources[first.source];
            let stored = chunk::elem_type(&s.ds)?;
            let filter_es = chunk::filters(&s.ds)?
                .first()
                .and_then(|f| f.params.get(2).copied());
            let declared_es = match declared {
                DeclaredType::Unsigned(n) | DeclaredType::Signed(n) => n,
            };
            if stored.size() != es
                || filter_es.is_some_and(|f| f as usize != es)
                || declared_es != es
            {
                tracing::warn!(
                    "{}: element sizes disagree: chunk header {es} bytes, source dtype {stored}, \
                     filter elem_size {filter_es:?}, declared dtype {declared:?}; decoding \
                     {es}-byte elements",
                    s.label
                );
            }
        }
        Ok(src)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn data_path(&self) -> &str {
        &self.data_path
    }

    /// How many source datasets read their chunks directly from the file, and how many
    /// source datasets there are. A source decides at its first read, so call this
    /// after reading from every source (tests check no source fell back to HDF5).
    #[doc(hidden)]
    pub fn direct_read_sources(&self) -> (usize, usize) {
        let direct = self
            .sources
            .iter()
            .filter(|s| matches!(s.direct.get(), Some(Some(_))))
            .count();
        (direct, self.sources.len())
    }

    fn locate(&self, index: usize) -> Result<(&Source, usize)> {
        let i = self.segments.partition_point(|s| s.start + s.len <= index);
        match self.segments.get(i) {
            Some(s) if s.start <= index => {
                Ok((&self.sources[s.source], s.src_start + index - s.start))
            }
            _ => Err(ierr(format!(
                "{}//{}: frame {index} is not mapped to any source",
                self.path.display(),
                self.data_path
            ))),
        }
    }

    fn frame_pixels(&self) -> usize {
        self.shape.0 * self.shape.1
    }

    /// The element size a chunk holds, checked against the frame size.
    fn chunk_elem_size(&self, raw: &RawChunk) -> Result<usize> {
        let n = self.frame_pixels();
        let bytes = if raw.compressed {
            bslz4::Header::parse(&raw.bytes)
                .map_err(|e| ierr(format!("frame {}: {e}", raw.index)))?
                .uncompressed as usize
        } else {
            raw.bytes.len()
        };
        if n == 0 || !bytes.is_multiple_of(n) || !matches!(bytes / n, 1 | 2 | 4 | 8) {
            return Err(ierr(format!(
                "frame {}: chunk holds {bytes} bytes, inconsistent with a {} × {} frame",
                raw.index, self.shape.0, self.shape.1
            )));
        }
        Ok(bytes / n)
    }
}

impl Source {
    /// The direct-read index, built on first use (see [`Source::direct`]'s field).
    /// The first build checks the chunk at `offset` against HDF5's own read, which
    /// catches a file driver whose addresses are not plain file offsets.
    fn direct(&self, offset: &[u64]) -> Option<&(std::fs::File, chunk::ChunkIndex)> {
        self.direct
            .get_or_init(|| {
                let index = chunk::ChunkIndex::of(&self.ds).ok()?;
                let file = std::fs::File::open(self.ds.filename()).ok()?;
                let (mut direct, mut library) = (Vec::new(), Vec::new());
                let a = index.read(&file, &self.label, offset, &mut direct).ok()?;
                let b = chunk::read_chunk(&self.ds, offset, &mut library).ok()?;
                (a == b && direct == library).then_some((file, index))
            })
            .as_ref()
    }
}

/// Open the dataset a VDS mapping refers to, relative to the master file.
fn open_mapping_source(
    master: &File,
    dir: &Path,
    m: &VdsMapping,
) -> std::result::Result<(hdf5::Dataset, String), String> {
    if m.file.contains('%') || m.dataset.contains('%') {
        return Err(format!(
            "printf-style source names ({} // {}) are not supported",
            m.file, m.dataset
        ));
    }
    if m.file == "." {
        // Usually an external link in the master (DLS: data_00000N → file.h5//data).
        let ds = master
            .dataset(&m.dataset)
            .map_err(|e| format!("source {}: {e}", m.dataset))?;
        let label = match h5::external_link(
            &master
                .group(parent(&m.dataset))
                .map_err(|e| e.to_string())?,
            basename(&m.dataset),
        ) {
            Some((f, p)) => format!("{}//{p}", dir.join(f).display()),
            None => format!("{}//{}", master.path.display(), m.dataset),
        };
        Ok((ds, label))
    } else {
        let p = Path::new(&m.file);
        let p = if p.is_absolute() {
            p.to_path_buf()
        } else {
            dir.join(p)
        };
        let f = File::open(&p).map_err(|e| e.to_string())?;
        let ds = f.dataset(&m.dataset).map_err(|e| e.to_string())?;
        Ok((ds, format!("{}//{}", p.display(), m.dataset)))
    }
}

fn parent(p: &str) -> &str {
    match p.rfind('/') {
        Some(0) => "/",
        Some(i) => &p[..i],
        None => ".",
    }
}

fn basename(p: &str) -> &str {
    p.rsplit('/').next().unwrap_or(p)
}

/// Check that a source dataset has the supported layout: chunked one frame per chunk,
/// either bitshuffle/LZ4 filtered or unfiltered.
fn check_source(ds: hdf5::Dataset, label: String, frame: (usize, usize)) -> Result<Source> {
    let fail = |rule: String| Err(ierr(format!("{label}: {rule}")));
    let shape = ds.shape();
    if shape.len() != 3 || (shape[1], shape[2]) != frame {
        return fail(format!(
            "shape {shape:?} does not hold {} × {} frames",
            frame.0, frame.1
        ));
    }
    match chunk::layout(&ds)? {
        Layout::Chunked => {}
        other => {
            return fail(format!(
                "{other:?} layout; only chunked bitshuffle/LZ4 data with one chunk per frame \
                 is supported"
            ));
        }
    }
    let dims = chunk::chunk_dims(&ds)?;
    if dims != [1, frame.0, frame.1] {
        return fail(format!(
            "chunks of {dims:?}; only one chunk per frame ([1, {}, {}]) is supported",
            frame.0, frame.1
        ));
    }
    let filters = chunk::filters(&ds)?;
    let ok = filters.is_empty()
        || filters.len() == 1
            && filters[0].id == bslz4::FILTER_ID as i32
            && filters[0].params.get(4) == Some(&bslz4::COMPRESS_LZ4);
    if !ok {
        let names: Vec<String> = filters
            .iter()
            .map(|f| format!("{} (id {}, params {:?})", f.name, f.id, f.params))
            .collect();
        return fail(format!(
            "filters [{}]; only bitshuffle with LZ4 (id 32008, compression 2) or no filter \
             is supported",
            names.join(", ")
        ));
    }
    match chunk::elem_type(&ds)? {
        ElemType::Float(_) => return fail("floating-point data is not supported".into()),
        ElemType::Bool => return fail("boolean data is not supported".into()),
        ElemType::Unsigned(_) | ElemType::Signed(_) => {}
    }
    Ok(Source {
        direct: std::sync::OnceLock::new(),
        filtered: !filters.is_empty(),
        optional: filters.first().is_some_and(|f| f.flags & 1 != 0),
        ds,
        label,
    })
}

impl ImageSource for NexusImageSource {
    fn n_images(&self) -> usize {
        self.n_images
    }

    fn shape(&self) -> (usize, usize) {
        self.shape
    }

    fn pixel_type(&self) -> PixelType {
        self.pixel_type
    }

    fn value_map(&self) -> ValueMap {
        self.value_map
    }

    fn read_raw(&self, index: usize, out: &mut RawChunk) -> Result<()> {
        if index >= self.n_images {
            return Err(ierr(format!(
                "frame {index} out of range (0..{})",
                self.n_images
            )));
        }
        let (src, frame) = self.locate(index)?;
        let offset = [frame as u64, 0, 0];
        let mask = match src.direct(&offset) {
            Some((file, index)) => index.read(file, &src.label, &offset, &mut out.bytes),
            None => chunk::read_chunk(&src.ds, &offset, &mut out.bytes),
        }
        .map_err(|e| ierr(format!("{}: frame {frame}: {}", src.label, e.message)))?;
        if src.filtered && mask & 1 != 0 && !src.optional {
            return Err(ierr(format!(
                "{}: frame {frame}: the mandatory filter was skipped",
                src.label
            )));
        }
        out.index = index;
        out.compressed = src.filtered && mask & 1 == 0;
        Ok(())
    }

    fn decode_into(&self, raw: &RawChunk, out: &mut ImageBuf) -> Result<()> {
        self.decode_into_parts(raw, out, 1)
    }

    fn decode_into_parts(&self, raw: &RawChunk, out: &mut ImageBuf, parts: usize) -> Result<()> {
        let es = self.chunk_elem_size(raw)?;
        if es != self.pixel_type.size() {
            return Err(ierr(format!(
                "frame {}: {es}-byte pixels, but the dataset's frames are {}-byte",
                raw.index,
                self.pixel_type.size()
            )));
        }
        out.reset(self.pixel_type, self.frame_pixels());
        let bytes = out.as_bytes_mut();
        if raw.compressed && parts > 1 {
            decode_parallel(&raw.bytes, es, bytes, parts)
                .map_err(|e| ierr(format!("frame {}: {e}", raw.index)))?;
        } else if raw.compressed {
            bslz4::decode(&raw.bytes, es, bytes)
                .map_err(|e| ierr(format!("frame {}: {e}", raw.index)))?;
        } else {
            bytes.copy_from_slice(&raw.bytes);
        }
        if cfg!(target_endian = "big") {
            return Err(ierr("big-endian hosts are not supported"));
        }
        Ok(())
    }
}

impl NexusImageSource {
    /// Read stored pixels in order, decoding one bitshuffle block at a time.
    pub fn chunk_pixels<'a>(&self, raw: &'a RawChunk) -> Result<ChunkPixels<'a>> {
        let size = self.chunk_elem_size(raw)?;
        if size != self.pixel_type.size() {
            return Err(ierr(format!(
                "frame {}: {size}-byte pixels, but the dataset's frames are {}-byte",
                raw.index,
                self.pixel_type.size(),
            )));
        }
        ChunkPixels::new(raw, size, self.frame_pixels())
    }
}

/// Sequential stored pixel reader for a raw NeXus frame.
#[derive(Debug)]
pub struct ChunkPixels<'a> {
    raw: &'a RawChunk,
    size: usize,
    index: Option<bslz4::BlockIndex>,
    scratch: Vec<u8>,
    decoded: Vec<u8>,
    block: usize,
    offset: usize,
    end: usize,
}

impl<'a> ChunkPixels<'a> {
    fn new(raw: &'a RawChunk, size: usize, pixels: usize) -> Result<Self> {
        let index = if raw.compressed {
            Some(
                bslz4::BlockIndex::build(&raw.bytes, size)
                    .map_err(|e| ierr(format!("frame {}: {e}", raw.index)))?,
            )
        } else {
            None
        };
        let bytes = index.as_ref().map_or(raw.bytes.len(), |i| i.n_elems * size);
        if bytes != pixels * size {
            return Err(ierr(format!(
                "frame {}: expected {} bytes, got {bytes}",
                raw.index,
                pixels * size,
            )));
        }
        let scratch = index
            .as_ref()
            .map_or_else(Vec::new, |i| vec![0; i.scratch_len()]);
        let decoded = index
            .as_ref()
            .map_or_else(Vec::new, |i| vec![0; i.block_elems * size]);
        Ok(Self {
            raw,
            size,
            scratch,
            decoded,
            block: 0,
            offset: 0,
            end: if index.is_none() { bytes } else { 0 },
            index,
        })
    }

    /// Return the next stored pixel, or an error for truncated or corrupt data.
    #[inline]
    pub fn read(&mut self) -> Result<u32> {
        if self.offset == self.end {
            self.refill()?;
        }
        let bytes = if self.index.is_some() {
            &self.decoded
        } else {
            &self.raw.bytes
        };
        let i = self.offset;
        self.offset += self.size;
        Ok(if self.size == 2 {
            u32::from(u16::from_le_bytes(bytes[i..i + 2].try_into().unwrap()))
        } else {
            u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap())
        })
    }

    #[cold]
    fn refill(&mut self) -> Result<()> {
        let exhausted = || ierr(format!("frame {}: no more pixels", self.raw.index));
        let index = self.index.as_ref().ok_or_else(exhausted)?;
        let block = if self.block == index.blocks.len() {
            &index.leftover
        } else {
            index.blocks.get(self.block).ok_or_else(exhausted)?
        };
        if block.elems.is_empty() {
            return Err(exhausted());
        }
        let end = block.elems.len() * self.size;
        bslz4::decode_blocks(
            &self.raw.bytes,
            index,
            self.block..self.block + 1,
            &mut self.decoded[..end],
            &mut self.scratch,
        )
        .map_err(|e| ierr(format!("frame {}: {e}", self.raw.index)))?;
        self.block += 1;
        self.end = end;
        self.offset = 0;
        Ok(())
    }
}

/// [`bslz4::decode`] as up to `parts` runs of whole blocks, decoded in parallel on the
/// current rayon pool; the same bytes.
fn decode_parallel(chunk: &[u8], es: usize, out: &mut [u8], parts: usize) -> bslz4::Result<()> {
    use rayon::prelude::*;
    let index = bslz4::BlockIndex::build(chunk, es)?;
    if out.len() != index.n_elems * es {
        return Err(bslz4::Error(format!(
            "output is {} bytes, chunk holds {}",
            out.len(),
            index.n_elems * es
        )));
    }
    // Runs of blocks (the last also copies the raw leftover), and their output bytes.
    let nb = index.blocks.len();
    let mut jobs = Vec::with_capacity(parts);
    let mut rest = out;
    let mut start = 0;
    for p in 0..parts {
        let end = if p + 1 == parts {
            nb + 1
        } else {
            (p + 1) * nb / parts
        };
        if end <= start {
            continue;
        }
        let elems = |b: usize| {
            if b < nb {
                index.blocks[b].elems.start
            } else {
                index.leftover.elems.start
            }
        };
        let len = if end > nb {
            index.n_elems - elems(start)
        } else {
            elems(end) - elems(start)
        };
        let (dst, tail) = rest.split_at_mut(len * es);
        rest = tail;
        jobs.push((start..end, dst));
        start = end;
    }
    jobs.into_par_iter().try_for_each(|(blocks, dst)| {
        let mut scratch = vec![0u8; index.scratch_len()];
        bslz4::decode_blocks(chunk, &index, blocks, dst, &mut scratch)
    })
}

#[cfg(test)]
mod decode_parallel_tests {
    use super::*;

    #[test]
    fn chunk_reader_matches_raw_pixels() {
        for size in [2, 4] {
            let count = 1237;
            let bytes: Vec<u8> = (0..count * size).map(|i| (i % 251) as u8).collect();
            for compressed in [false, true] {
                let raw = RawChunk {
                    index: 12,
                    bytes: if compressed {
                        bslz4::encode(&bytes, size, 128)
                    } else {
                        bytes.clone()
                    },
                    compressed,
                };
                let mut reader = ChunkPixels::new(&raw, size, count).unwrap();
                for pixel in bytes.chunks_exact(size) {
                    let mut padded = [0; 4];
                    padded[..size].copy_from_slice(pixel);
                    assert_eq!(reader.read().unwrap(), u32::from_le_bytes(padded));
                }
                assert!(reader.read().is_err());
            }
        }
    }

    #[test]
    fn equals_the_serial_decode() {
        for (es, n) in [
            (2, 3 * 4096 + 1000 + 5),
            (4, 2 * 2048 + 3),
            (2, 13),
            (4, 4096),
        ] {
            let data: Vec<u8> = (0..n * es)
                .map(|i| (i * 7 % 251) as u8 & if i % 5 == 0 { 0xff } else { 0x03 })
                .collect();
            let chunk = bslz4::encode(&data, es, 0);
            let mut want = vec![0u8; n * es];
            bslz4::decode(&chunk, es, &mut want).unwrap();
            assert_eq!(want, data);
            for parts in [2, 3, 4, 7, 64] {
                let mut got = vec![0u8; n * es];
                decode_parallel(&chunk, es, &mut got, parts).unwrap();
                assert_eq!(got, want, "es {es} n {n} parts {parts}");
            }
            assert!(decode_parallel(&chunk, es, &mut vec![0u8; n * es - es], 3).is_err());
        }
    }
}
