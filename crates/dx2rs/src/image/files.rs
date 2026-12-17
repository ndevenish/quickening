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
            (Encoding::ByteOffset, ImageBuf::U32(dst)) => {
                quicken_codecs::cbf::decode(bytes, dst)
                    .map_err(|e| ImageError(format!("image {}: {e}", chunk.index + 1)))?
            }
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
