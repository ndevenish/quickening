//! The bitshuffle/LZ4 HDF5 filter's chunk format (filter id 32008; formats.md §4).
//!
//! ```text
//! chunk  = header block* last_block? leftover
//! header = u64 BE uncompressed bytes, u32 BE block size in bytes
//! block  = u32 BE compressed size n, then n bytes of LZ4 (raw block format)
//! ```
//!
//! Blocks decode independently into known element ranges ([`BlockIndex`]), which is what
//! lets the decode stream into a threshold band or run in parallel (ingest §2).
//! Whole-chunk [`decode`] is the staged reference built on [`decode_blocks`].
//!
//! LZ4 blocks decode with the C reference library (`lz4-sys`, compiled from its bundled
//! source into a static library), 4.3–5× faster than `lz4_flex` on Eiger frames on
//! aarch64 (validation.md); encoding, used only for tests and synthetic data, stays on
//! `lz4_flex`.

use std::fmt;
use std::ops::Range;

use crate::bitshuffle;

/// HDF5 filter id of bitshuffle.
pub const FILTER_ID: u32 = 32008;
/// Bitshuffle filter parameter 4 (compression) value for LZ4.
pub const COMPRESS_LZ4: u32 = 2;
/// Block sizes are multiples of this many elements (`BSHUF_BLOCKED_MULT`).
pub const BLOCKED_MULT: usize = 8;
/// Header length in bytes.
pub const HEADER_LEN: usize = 12;

/// A malformed chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

/// Decompress one raw LZ4 block into `dst`, returning the bytes written. Uses
/// `LZ4_decompress_safe`, which never reads past `src` or writes past `dst`, so
/// malformed input is an error.
pub fn lz4_decompress(src: &[u8], dst: &mut [u8]) -> Result<usize> {
    let (Ok(n), Ok(cap)) = (i32::try_from(src.len()), i32::try_from(dst.len())) else {
        return Err(bad("LZ4 block larger than 2 GiB"));
    };
    // SAFETY: the pointers and lengths describe the two live slices, and
    // LZ4_decompress_safe stays within both for any input.
    let got = unsafe {
        lz4_sys::LZ4_decompress_safe(src.as_ptr().cast(), dst.as_mut_ptr().cast(), n, cap)
    };
    usize::try_from(got).map_err(|_| bad("malformed LZ4 block"))
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "bitshuffle/LZ4 chunk: {}", self.0)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

fn bad(m: impl Into<String>) -> Error {
    Error(m.into())
}

/// The chunk header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    /// Uncompressed size in bytes.
    pub uncompressed: u64,
    /// Block size in bytes.
    pub block_bytes: u32,
}

impl Header {
    pub fn parse(chunk: &[u8]) -> Result<Header> {
        if chunk.len() < HEADER_LEN {
            return Err(bad(format!(
                "{} bytes, shorter than the header",
                chunk.len()
            )));
        }
        Ok(Header {
            uncompressed: u64::from_be_bytes(chunk[0..8].try_into().unwrap()),
            block_bytes: u32::from_be_bytes(chunk[8..12].try_into().unwrap()),
        })
    }
}

/// The default block size in elements (`bshuf_default_block_size`).
pub fn default_block_size(elem_size: usize) -> usize {
    const TARGET_BLOCK_BYTES: usize = 8192;
    let b = TARGET_BLOCK_BYTES / elem_size / BLOCKED_MULT * BLOCKED_MULT;
    b.max(128)
}

/// One compressed block: where its bytes are and which elements it produces.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    /// Byte range of the LZ4 payload in the chunk (after the size prefix).
    pub bytes: Range<usize>,
    /// Element range this block decodes into.
    pub elems: Range<usize>,
}

/// The layout of a chunk: its blocks and the trailing raw elements.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockIndex {
    pub elem_size: usize,
    /// Total elements in the chunk.
    pub n_elems: usize,
    /// Elements per full block.
    pub block_elems: usize,
    pub blocks: Vec<Block>,
    /// The final `n_elems % 8` elements, stored raw: (byte range, element range).
    pub leftover: Block,
}

impl BlockIndex {
    /// Walk the block size prefixes of `chunk`, whose elements are `elem_size` bytes.
    pub fn build(chunk: &[u8], elem_size: usize) -> Result<BlockIndex> {
        if elem_size == 0 {
            return Err(bad("element size 0"));
        }
        let h = Header::parse(chunk)?;
        let total = usize::try_from(h.uncompressed).map_err(|_| bad("size overflows usize"))?;
        if !total.is_multiple_of(elem_size) {
            return Err(bad(format!(
                "uncompressed size {total} is not a multiple of the element size {elem_size}"
            )));
        }
        let n_elems = total / elem_size;
        let block_bytes = h.block_bytes as usize;
        let block_elems = if block_bytes == 0 {
            default_block_size(elem_size)
        } else {
            if !block_bytes.is_multiple_of(elem_size) {
                return Err(bad(format!(
                    "block size {block_bytes} bytes is not a multiple of the element size {elem_size}"
                )));
            }
            block_bytes / elem_size
        };
        if block_elems == 0 || !block_elems.is_multiple_of(BLOCKED_MULT) {
            return Err(bad(format!(
                "block size {block_elems} elements is not a positive multiple of 8"
            )));
        }
        let n_full = n_elems / block_elems;
        let last = (n_elems % block_elems) / BLOCKED_MULT * BLOCKED_MULT;
        let n_blocks = n_full + usize::from(last > 0);
        let mut blocks = Vec::with_capacity(n_blocks);
        let mut pos = HEADER_LEN;
        let mut elem = 0;
        for i in 0..n_blocks {
            let len = if i < n_full { block_elems } else { last };
            let Some(prefix) = chunk.get(pos..pos + 4) else {
                return Err(bad(format!("truncated at block {i} of {n_blocks}")));
            };
            let n = u32::from_be_bytes(prefix.try_into().unwrap()) as usize;
            pos += 4;
            if pos + n > chunk.len() {
                return Err(bad(format!("block {i} of {n_blocks} overruns the chunk")));
            }
            blocks.push(Block {
                bytes: pos..pos + n,
                elems: elem..elem + len,
            });
            pos += n;
            elem += len;
        }
        let left = n_elems - elem;
        let left_bytes = left * elem_size;
        if pos + left_bytes != chunk.len() {
            return Err(bad(format!(
                "{} bytes after the blocks, expected {left_bytes} leftover bytes",
                chunk.len() - pos
            )));
        }
        Ok(BlockIndex {
            elem_size,
            n_elems,
            block_elems,
            blocks,
            leftover: Block {
                bytes: pos..pos + left_bytes,
                elems: elem..n_elems,
            },
        })
    }

    /// Bytes of scratch space that [`decode_blocks`] needs.
    pub fn scratch_len(&self) -> usize {
        2 * self.block_elems * self.elem_size
    }
}

/// Decode blocks `range` of `chunk` into `out`, the bytes of elements
/// `index.blocks[range.start].elems.start ..` (little-endian, as stored).
/// `scratch` must be at least [`BlockIndex::scratch_len`] bytes.
/// Including `index.blocks.len()` in the range also copies the raw leftover.
pub fn decode_blocks(
    chunk: &[u8],
    index: &BlockIndex,
    range: Range<usize>,
    out: &mut [u8],
    scratch: &mut [u8],
) -> Result<()> {
    let es = index.elem_size;
    let nb = index.blocks.len();
    if range.start > range.end || range.end > nb + 1 {
        return Err(bad(format!("block range {range:?} outside 0..={nb}")));
    }
    let first = if range.start < nb {
        index.blocks[range.start].elems.start
    } else {
        index.leftover.elems.start
    };
    let (lz, tmp) = scratch[..index.scratch_len()].split_at_mut(index.block_elems * es);
    for b in range.clone() {
        if b == nb {
            let l = &index.leftover;
            let dst = (l.elems.start - first) * es..(l.elems.end - first) * es;
            out.get_mut(dst)
                .ok_or_else(|| bad("output too short"))?
                .copy_from_slice(&chunk[l.bytes.clone()]);
            continue;
        }
        let blk = &index.blocks[b];
        let n = blk.elems.len();
        let nbytes = n * es;
        let got = lz4_decompress(&chunk[blk.bytes.clone()], &mut lz[..nbytes])
            .map_err(|e| bad(format!("block {b}: LZ4: {}", e.0)))?;
        if got != nbytes {
            return Err(bad(format!(
                "block {b}: LZ4 produced {got} bytes, expected {nbytes}"
            )));
        }
        let dst = (blk.elems.start - first) * es..(blk.elems.end - first) * es;
        let dst = out.get_mut(dst).ok_or_else(|| bad("output too short"))?;
        bitshuffle::unshuffle_with(&lz[..nbytes], dst, &mut tmp[..nbytes], n, es);
    }
    Ok(())
}

/// Decode a whole chunk into `out` (exactly `n_elems · elem_size` bytes).
pub fn decode(chunk: &[u8], elem_size: usize, out: &mut [u8]) -> Result<()> {
    let index = BlockIndex::build(chunk, elem_size)?;
    if out.len() != index.n_elems * elem_size {
        return Err(bad(format!(
            "output is {} bytes, chunk holds {}",
            out.len(),
            index.n_elems * elem_size
        )));
    }
    let mut scratch = vec![0u8; index.scratch_len()];
    decode_blocks(chunk, &index, 0..index.blocks.len() + 1, out, &mut scratch)
}

/// Encode `data` (elements of `elem_size` bytes) as a bitshuffle/LZ4 chunk with the given
/// block size in elements (0 = default), as the HDF5 filter writes it.
pub fn encode(data: &[u8], elem_size: usize, block_elems: usize) -> Vec<u8> {
    assert!(elem_size > 0 && data.len().is_multiple_of(elem_size));
    let block_elems = if block_elems == 0 {
        default_block_size(elem_size)
    } else {
        block_elems
    };
    assert!(block_elems.is_multiple_of(BLOCKED_MULT));
    let n_elems = data.len() / elem_size;
    let mut out = Vec::with_capacity(HEADER_LEN + data.len() / 2);
    out.extend_from_slice(&(data.len() as u64).to_be_bytes());
    out.extend_from_slice(&((block_elems * elem_size) as u32).to_be_bytes());
    let mut sh = vec![0u8; block_elems * elem_size];
    let mut elem = 0;
    while n_elems - elem >= BLOCKED_MULT {
        let n = (n_elems - elem).min(block_elems) / BLOCKED_MULT * BLOCKED_MULT;
        let src = &data[elem * elem_size..(elem + n) * elem_size];
        bitshuffle::shuffle(src, &mut sh[..n * elem_size], n, elem_size);
        let c = lz4_flex::block::compress(&sh[..n * elem_size]);
        out.extend_from_slice(&(c.len() as u32).to_be_bytes());
        out.extend_from_slice(&c);
        elem += n;
    }
    out.extend_from_slice(&data[elem * elem_size..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(n: usize, elem_size: usize) -> Vec<u8> {
        // Mostly small counts with some structure, like a diffraction image.
        let mut s = 12345u64;
        (0..n)
            .flat_map(|i| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                let v = (s >> 60) + if i % 97 == 0 { 40000 } else { 0 };
                v.to_le_bytes()[..elem_size].to_vec()
            })
            .collect()
    }

    #[test]
    fn round_trip_sizes() {
        for es in [1, 2, 4] {
            for n in [0, 7, 8, 9, 100, 4096, 4096 * 3 + 13, 10_000] {
                let data = frame(n, es);
                let c = encode(&data, es, 0);
                let mut back = vec![0u8; data.len()];
                decode(&c, es, &mut back).unwrap();
                assert_eq!(data, back, "elem {es}, n {n}");
            }
        }
    }

    #[test]
    fn header_and_index() {
        let data = frame(5000, 2);
        let c = encode(&data, 2, 0);
        let h = Header::parse(&c).unwrap();
        assert_eq!(h.uncompressed, 10_000);
        assert_eq!(h.block_bytes, 8192);
        let idx = BlockIndex::build(&c, 2).unwrap();
        assert_eq!(idx.block_elems, 4096);
        // 4096 + 904 (= 5000 - 4096 = 904, a multiple of 8) + 0 leftover.
        assert_eq!(idx.blocks.len(), 2);
        assert_eq!(idx.blocks[1].elems, 4096..5000);
        assert_eq!(idx.leftover.elems, 5000..5000);
    }

    #[test]
    fn partial_ranges_match_whole() {
        let data = frame(4096 * 5 + 21, 4);
        let c = encode(&data, 4, 1024);
        let idx = BlockIndex::build(&c, 4).unwrap();
        let mut scratch = vec![0u8; idx.scratch_len()];
        for start in 0..=idx.blocks.len() {
            for end in start..=idx.blocks.len() + 1 {
                let first = if start < idx.blocks.len() {
                    idx.blocks[start].elems.start
                } else {
                    idx.leftover.elems.start
                };
                let last = if end == 0 {
                    first
                } else if end - 1 < idx.blocks.len() {
                    idx.blocks[end - 1].elems.end
                } else {
                    idx.leftover.elems.end
                };
                let mut out = vec![0u8; (last - first) * 4];
                decode_blocks(&c, &idx, start..end, &mut out, &mut scratch).unwrap();
                assert_eq!(out, data[first * 4..last * 4]);
            }
        }
    }

    #[test]
    fn rejects_malformed() {
        let data = frame(1000, 2);
        let c = encode(&data, 2, 0);
        let mut out = vec![0u8; 2000];
        assert!(decode(&c[..5], 2, &mut out).is_err());
        assert!(decode(&c[..c.len() - 1], 2, &mut out).is_err());
        assert!(decode(&c, 4, &mut vec![0u8; 2000]).is_err());
        let mut extra = c.clone();
        extra.push(0);
        assert!(decode(&extra, 2, &mut out).is_err());
        let mut corrupt = c.clone();
        corrupt[HEADER_LEN + 4] ^= 0xFF;
        corrupt[HEADER_LEN + 5] ^= 0xFF;
        // Corrupt LZ4 may or may not error, but must not panic.
        let _ = decode(&corrupt, 2, &mut out);
    }
}
