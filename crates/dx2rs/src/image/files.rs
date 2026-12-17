//! Numbered, one-file-per-frame diffraction images. Frame indices are absolute
//! (image number minus one), as in scan ranges and reflection z coordinates.
use super::*;
use crate::format::sequence::{Encoding, Layout, Template};
use std::{fs::File, io::Read, path::Path};

#[derive(Debug)]
pub struct FileSequence {
    template: Template,
    first: usize,
    end: usize,
    layout: Layout,
}

impl FileSequence {
    pub fn open(path: &Path, range: [i64; 2]) -> Result<Self> {
        let [a, b] = range;
        if a < 1 || b < a || b > i64::from(i32::MAX) {
            return Err(ImageError(format!("invalid sequence range {range:?}")));
        }
        let template = Template::parse(path)?.0;
        let layout = Layout::open(&template.path(a as usize))?;
        Ok(Self {
            template,
            first: a as usize - 1,
            end: b as usize,
            layout,
        })
    }
}

impl ImageSource for FileSequence {
    fn n_images(&self) -> usize {
        self.end
    }
    fn shape(&self) -> (usize, usize) {
        (self.layout.height, self.layout.width)
    }
    fn pixel_type(&self) -> PixelType {
        match self.layout.encoding {
            Encoding::U16 { bias: 0 } => PixelType::U16,
            _ => PixelType::U32,
        }
    }
    fn value_map(&self) -> ValueMap {
        // Preserve signed i32 bit patterns, including negative CBF sentinels
        // and bias-subtracted CCD values, without HDF5 signed clamping.
        ValueMap {
            declared: DeclaredType::Unsigned(self.pixel_type().size()),
            bit_depth: None,
        }
    }
    fn read_raw(&self, index: usize, out: &mut RawChunk) -> Result<()> {
        if !(self.first..self.end).contains(&index) {
            return Err(ImageError(format!("image index {index} outside sequence")));
        }
        let path = self.template.path(index + 1);
        out.index = index;
        // RawChunk::compressed denotes the NeXus bitshuffle/LZ4 filter.
        // File payloads carry their own encoding in the header.
        out.compressed = false;
        out.bytes.clear();
        let limit = self.layout.width
            * self.layout.height
            * if self.layout.encoding == Encoding::ByteOffset {
                15
            } else {
                2
            }
            + 65536;
        File::open(&path)
            .and_then(|f| f.take(limit as u64 + 1).read_to_end(&mut out.bytes))
            .map_err(|e| ImageError(format!("{}: {e}", path.display())))?;
        if out.bytes.len() > limit {
            return Err(ImageError(format!("{}: oversized frame", path.display())));
        }
        Ok(())
    }
    fn decode_into(&self, chunk: &RawChunk, out: &mut ImageBuf) -> Result<()> {
        let layout = Layout::parse(&chunk.bytes)?;
        if (layout.width, layout.height, layout.encoding)
            != (self.layout.width, self.layout.height, self.layout.encoding)
        {
            return Err(ImageError(format!(
                "image {}: pixel layout changed",
                chunk.index + 1
            )));
        }
        let bytes = chunk
            .bytes
            .get(layout.offset..layout.offset + layout.bytes)
            .ok_or_else(|| ImageError(format!("image {}: truncated data", chunk.index + 1)))?;
        out.reset(self.pixel_type(), layout.width * layout.height);
        match (layout.encoding, out) {
            (Encoding::ByteOffset, ImageBuf::U32(dst)) => byte_offset(bytes, dst)?,
            (Encoding::U16 { bias: 0 }, ImageBuf::U16(dst)) => {
                bytemuck::cast_slice_mut(dst).copy_from_slice(bytes);
                #[cfg(target_endian = "big")]
                for x in dst {
                    *x = x.swap_bytes();
                }
            }
            (Encoding::U16 { bias }, ImageBuf::U32(dst)) => {
                for (x, p) in dst.iter_mut().zip(bytes.as_chunks::<2>().0) {
                    *x = (i32::from(u16::from_le_bytes(*p)) - bias) as u32;
                }
            }
            _ => unreachable!(),
        }
        Ok(())
    }
}

/// CBF byte-offset deltas use the minimum signed value to escape to
/// the next wider integer. Accumulate modulo 2^32 for signed 32-bit data.
fn byte_offset(mut src: &[u8], dst: &mut [u32]) -> Result<()> {
    #[inline]
    fn take<const N: usize>(src: &mut &[u8]) -> Result<[u8; N]> {
        let (v, rest) = src
            .split_first_chunk()
            .ok_or_else(|| ImageError("truncated CBF delta".into()))?;
        *src = rest;
        Ok(*v)
    }
    let mut prev = 0u32;
    for x in dst {
        let mut d = i32::from(i8::from_le_bytes(take(&mut src)?));
        if d == -128 {
            d = i32::from(i16::from_le_bytes(take(&mut src)?));
            if d == -32768 {
                d = i32::from_le_bytes(take(&mut src)?);
                if d == i32::MIN {
                    d = i64::from_le_bytes(take(&mut src)?) as i32;
                }
            }
        }
        prev = prev.wrapping_add(d as u32);
        *x = prev;
    }
    if !src.is_empty() {
        return Err(ImageError("extra CBF deltas".into()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn escapes_and_truncation() {
        let mut bytes = vec![255, 1, 128, 128, 0, 128, 0, 128];
        bytes.extend((-70000i32).to_le_bytes());
        bytes.extend([128, 0, 128, 0, 0, 0, 128]);
        bytes.extend(70000i64.to_le_bytes());
        let mut dst = [0; 5];
        byte_offset(&bytes, &mut dst).unwrap();
        assert_eq!(dst, [u32::MAX, 0, 128, (-69872i32) as u32, 128]);
        for n in 0..bytes.len() {
            assert!(byte_offset(&bytes[..n], &mut dst).is_err());
        }
    }
}
