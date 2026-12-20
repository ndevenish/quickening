//! Sparse rotation frames. Route disjoint destination slices to the
//! bitshuffle blocks that supply them, including the final raw tail.
use super::super::integrate::{Frame, corrected_pixel};
use super::Images;
use dx2rs::image::{ImageBuf, PixelType, RawChunk};
use quicken_codecs::bslz4::{self, BlockIndex};
use quicken_integrate::{rotation_pixels::OpenBox, shoebox::VALID};
use rayon::prelude::*;

/// Reuse two buffers across the pass. Decode-ahead can run on a different
/// worker every frame, so fresh buffers accumulate in many allocator arenas.
#[derive(Default)]
pub(super) struct Input {
    raw: RawChunk,
    decoded: Option<ImageBuf>,
    blocks: Option<BlockIndex>,
}

impl Input {
    pub(super) fn read(
        &mut self,
        images: &Images<'_>,
        frame: i32,
        rows: usize,
        parts: usize,
        narrow: bool,
    ) -> Result<(), String> {
        let source = images.source;
        let raw = &mut self.raw;
        source
            .read_raw((frame - images.first) as usize, raw)
            .map_err(|e| e.to_string())?;
        let (s, f) = source.shape();
        if (f, s) != images.size {
            return Err("detector dimensions disagree with image source".into());
        }
        let pixels = s * f;
        let ty = source.pixel_type();
        // Bound routing metadata and retain parallel decode-ahead when
        // crowded rows are likely to touch nearly every detector block.
        let routing_limit = if narrow { pixels / 32 } else { pixels / 128 };
        if cfg!(target_endian = "little") && raw.compressed && rows <= routing_limit {
            let header = bslz4::Header::parse(&raw.bytes).map_err(|e| e.to_string())?;
            if header.uncompressed != (pixels * ty.size()) as u64 {
                return Err("compressed frame size mismatch".into());
            }
            // Avoid multiplying unusual block sizes by the worker count.
            if header.block_bytes == 0 || (1024..=65536).contains(&header.block_bytes) {
                let block = if header.block_bytes == 0 {
                    bslz4::default_block_size(ty.size())
                } else {
                    header.block_bytes as usize / ty.size()
                };
                // Allow for clustered rows from overlapping boxes. Beyond
                // eight rows per block, favour staged decode-ahead.
                // Strip rows cluster in a small fraction of the detector.
                if narrow || rows <= 8 * pixels.div_ceil(block) {
                    let index =
                        BlockIndex::build(&raw.bytes, ty.size()).map_err(|e| e.to_string())?;
                    self.blocks = Some(index);
                    return Ok(());
                }
            }
        }
        self.blocks = None;
        let buf = self
            .decoded
            .get_or_insert_with(|| ImageBuf::new(ty, pixels));
        source
            .decode_into_parts(raw, buf, parts)
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub(super) fn copy<T: Send>(
        &self,
        images: &Images<'_>,
        frame: i32,
        active: &mut [(T, OpenBox)],
    ) -> Result<(), String> {
        let map = images.source.value_map();
        match &self.blocks {
            None => {
                let buf = self.decoded.as_ref().ok_or("missing decoded frame")?;
                let image = Frame::new(
                    buf,
                    map,
                    images.mask,
                    images.trusted,
                    images.correction,
                    images.size,
                );
                active
                    .par_iter_mut()
                    .try_for_each(|(_, b)| b.push(frame, &image))
            }
            Some(index) => {
                let raw = &self.raw;
                let used = scatter(
                    raw,
                    index,
                    images.source.pixel_type(),
                    frame,
                    images.size,
                    active,
                    |stored, i| {
                        corrected_pixel(
                            stored,
                            i,
                            map,
                            images.mask,
                            images.trusted,
                            images.correction,
                        )
                    },
                )?;
                tracing::debug!(
                    "Frame {frame}: decoded {used} of {} blocks",
                    index.blocks.len() + usize::from(!index.leftover.elems.is_empty())
                );
                Ok(())
            }
        }
    }
}

struct Segment<'a> {
    start: usize,
    data: &'a mut [f32],
    mask: &'a mut [u8],
}

/// A worker's block decode buffer and scratch, kept across frames.
struct BlockBuffers {
    ty: PixelType,
    block_elems: usize,
    buf: ImageBuf,
    scratch: Vec<u8>,
}

thread_local! {
    static BLOCK_BUFFERS: std::cell::RefCell<Option<BlockBuffers>> =
        const { std::cell::RefCell::new(None) };
}

/// Route each open box's rows to the blocks that hold them and decode only
/// those blocks. Workers borrow the per-block segment lists, which are
/// allocated and freed on the calling thread: a worker freeing memory from
/// another thread's allocator arena waits on that arena's lock, and at 43
/// workers that was most of the strip pass's system time
/// (docs/validation.md). Each worker keeps its decode buffers across frames.
fn scatter<T>(
    raw: &RawChunk,
    index: &BlockIndex,
    ty: PixelType,
    frame: i32,
    size: (usize, usize),
    active: &mut [(T, OpenBox)],
    correct: impl Fn(u32, usize) -> (f32, bool) + Sync,
) -> Result<usize, String> {
    let mut bins: Vec<Vec<Segment<'_>>> = (0..=index.blocks.len()).map(|_| Vec::new()).collect();
    for (_, b) in active {
        b.visit_rows(frame, size, |mut start, mut data, mut mask| {
            while !data.is_empty() {
                // A short compressed block and the raw tail can share
                // the same quotient, but have distinct block indices.
                let block = if start >= index.leftover.elems.start {
                    index.blocks.len()
                } else {
                    start / index.block_elems
                };
                let end = index.blocks.get(block).unwrap_or(&index.leftover).elems.end;
                let n = data.len().min(end - start);
                let (d, rest) = data.split_at_mut(n);
                let (m, more) = mask.split_at_mut(n);
                bins[block].push(Segment {
                    start,
                    data: d,
                    mask: m,
                });
                data = rest;
                mask = more;
                start += n;
            }
        })?;
    }
    bins.par_iter_mut()
        .enumerate()
        .filter(|(_, rows)| !rows.is_empty())
        .map(|(block, rows)| {
            let elems = &index.blocks.get(block).unwrap_or(&index.leftover).elems;
            BLOCK_BUFFERS.with_borrow_mut(|slot| {
                let fits = slot
                    .as_ref()
                    .is_some_and(|b| b.ty == ty && b.block_elems == index.block_elems);
                let BlockBuffers { buf, scratch, .. } = if fits {
                    slot.as_mut().expect("checked above")
                } else {
                    slot.insert(BlockBuffers {
                        ty,
                        block_elems: index.block_elems,
                        buf: ImageBuf::new(ty, index.block_elems),
                        scratch: vec![0; index.scratch_len()],
                    })
                };
                bslz4::decode_blocks(
                    &raw.bytes,
                    index,
                    block..block + 1,
                    &mut buf.as_bytes_mut()[..elems.len() * ty.size()],
                    scratch,
                )
                .map_err(|e| e.to_string())?;
                for row in rows.iter_mut() {
                    for (j, (d, m)) in row.data.iter_mut().zip(row.mask.iter_mut()).enumerate() {
                        let i = row.start + j;
                        let (value, valid) = correct(buf.get(i - elems.start), i);
                        *d = value;
                        *m |= u8::from(valid) * VALID;
                    }
                }
                Ok(1usize)
            })
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use dx2rs::image::{DeclaredType, ValueMap};
    use quicken_integrate::shoebox::FOREGROUND;

    #[test]
    fn sparse_matches_staged_across_blocks_and_raw_tail() {
        // 75 pixels, four whole blocks, eight compressed pixels and
        // three raw pixels. Leave the second block untouched.
        for ty in [PixelType::U16, PixelType::U32] {
            let size = (15, 5);
            let mut full = ImageBuf::new(ty, 75);
            for (i, d) in full.as_bytes_mut().chunks_exact_mut(ty.size()).enumerate() {
                let v = if i == 73 { u32::MAX } else { i as u32 };
                d.copy_from_slice(&v.to_ne_bytes()[..ty.size()]);
            }
            let raw = RawChunk {
                index: 0,
                bytes: bslz4::encode(full.as_bytes_mut(), ty.size(), 16),
                compressed: true,
            };
            let index = BlockIndex::build(&raw.bytes, ty.size()).unwrap();
            let map = ValueMap {
                declared: DeclaredType::Unsigned(ty.size()),
                bit_depth: Some((ty.size() * 8) as u32),
            };
            let mut mask = [true; 75];
            mask[70] = false;
            let correct = |v, i| corrected_pixel(v, i, map, Some(&mask), [0., 71.], (2., 1.));
            let image = Frame::new(&full, map, Some(&mask), [0., 71.], (2., 1.), size);
            let boxes = [
                [-2, 8, -1, 1, 0, 1],
                [0, 17, 3, 5, 0, 1],
                [10, 15, 4, 6, 0, 1],
            ];
            let make = |bbox: [i32; 6]| {
                OpenBox::new(
                    bbox,
                    &vec![FOREGROUND; ((bbox[1] - bbox[0]) * (bbox[3] - bbox[2])) as usize],
                )
                .unwrap()
            };
            let mut sparse = boxes.map(|bbox| ((), make(bbox)));
            let used = scatter(&raw, &index, ty, 0, size, &mut sparse, correct).unwrap();
            assert_eq!(used, 5);
            for (bbox, (_, b)) in boxes.into_iter().zip(sparse) {
                let mut staged = make(bbox);
                staged.push(0, &image).unwrap();
                let expected = staged
                    .finish(quicken_integrate::rotation_pixels::Finish::glm(71.))
                    .unwrap()
                    .pixels;
                let actual = b
                    .finish(quicken_integrate::rotation_pixels::Finish::glm(71.))
                    .unwrap()
                    .pixels;
                assert_eq!(actual.data, expected.data);
                assert_eq!(actual.mask, expected.mask);
            }
        }
    }
}
