//! Image access (PLAN §4.4, docs/ingest.md).
//!
//! [`ImageSource`] splits reading a frame's stored bytes ([`ImageSource::read_raw`]: I/O,
//! under the HDF5 lock, on a reader thread) from decoding them
//! ([`ImageSource::decode_into`]: CPU, parallel, no HDF5). Pixels stay in their stored
//! type ([`ImageBuf`]); [`ValueMap`] defines the values dxtbx would produce from them.

pub mod files;
pub mod nexus;
mod source;
pub use source::{SequentialSource, Source};

use std::fmt;

pub use nexus::NexusImageSource;

/// An image access error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageError(pub String);

impl fmt::Display for ImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ImageError {}

impl From<quicken_h5io::Error> for ImageError {
    fn from(e: quicken_h5io::Error) -> Self {
        ImageError(e.to_string())
    }
}

impl From<crate::format::FormatError> for ImageError {
    fn from(e: crate::format::FormatError) -> Self {
        ImageError(e.0)
    }
}

pub type Result<T> = std::result::Result<T, ImageError>;

/// The stored pixel type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelType {
    U16,
    U32,
}

impl PixelType {
    pub fn size(self) -> usize {
        match self {
            PixelType::U16 => 2,
            PixelType::U32 => 4,
        }
    }

    pub fn from_size(n: usize) -> Option<PixelType> {
        match n {
            2 => Some(PixelType::U16),
            4 => Some(PixelType::U32),
            _ => None,
        }
    }
}

/// A decoded frame in its stored type, row-major `slow × fast`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImageBuf {
    U16(Vec<u16>),
    U32(Vec<u32>),
}

impl ImageBuf {
    pub fn new(t: PixelType, n: usize) -> ImageBuf {
        match t {
            PixelType::U16 => ImageBuf::U16(vec![0; n]),
            PixelType::U32 => ImageBuf::U32(vec![0; n]),
        }
    }

    pub fn pixel_type(&self) -> PixelType {
        match self {
            ImageBuf::U16(_) => PixelType::U16,
            ImageBuf::U32(_) => PixelType::U32,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            ImageBuf::U16(v) => v.len(),
            ImageBuf::U32(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Resize and retype in place (reusing the allocation when the type matches).
    pub fn reset(&mut self, t: PixelType, n: usize) {
        match (self, t) {
            (ImageBuf::U16(v), PixelType::U16) => v.resize(n, 0),
            (ImageBuf::U32(v), PixelType::U32) => v.resize(n, 0),
            (s, t) => *s = ImageBuf::new(t, n),
        }
    }

    /// The pixel bytes (native endianness).
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        match self {
            ImageBuf::U16(v) => bytemuck::cast_slice_mut(v),
            ImageBuf::U32(v) => bytemuck::cast_slice_mut(v),
        }
    }

    /// Stored values widened to `u32`.
    pub fn get(&self, i: usize) -> u32 {
        match self {
            ImageBuf::U16(v) => u32::from(v[i]),
            ImageBuf::U32(v) => v[i],
        }
    }
}

/// A frame's stored bytes, as read from the file.
#[derive(Debug, Clone, Default)]
pub struct RawChunk {
    /// Image index (0-based, in the source's frame order).
    pub index: usize,
    pub bytes: Vec<u8>,
    /// Whether the bytes are bitshuffle/LZ4 compressed (an optional filter may have been
    /// skipped for a chunk, leaving it raw).
    pub compressed: bool,
}

/// Numeric type of the dataset dxtbx reads through (the VDS when there is one).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeclaredType {
    Unsigned(usize),
    Signed(usize),
}

/// How stored values become the values dxtbx reports (ingest §4.3).
///
/// 1. When the declared (VDS) type differs from the stored type, HDF5 converts on read,
///    clamping values outside the declared type's range.
/// 2. Conversion to `i32` (`astype(np.int32)`: wraps).
/// 3. With a bit depth, `top − 1 → −1` and `top − 2 → −2` where `top = 2^31` for 32 bits,
///    else `2^bit_depth`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValueMap {
    pub declared: DeclaredType,
    pub bit_depth: Option<u32>,
}

impl ValueMap {
    /// The dxtbx value of a stored value.
    #[inline]
    pub fn value(&self, raw: u32) -> i32 {
        let v = i64::from(raw);
        let (lo, hi) = match self.declared {
            DeclaredType::Unsigned(n) => (0, (1i64 << (8 * n.min(4))) - 1),
            // Every stored u32 fits a wider signed declaration. Computing
            // the bounds of i64 by negating its sign bit would overflow.
            DeclaredType::Signed(n) if n > 4 => (0, i64::from(u32::MAX)),
            DeclaredType::Signed(n) => (-(1i64 << (8 * n - 1)), (1i64 << (8 * n - 1)) - 1),
        };
        let v = v.clamp(lo, hi) as u32 as i32;
        match self.bit_depth {
            Some(bd) => {
                let top: i64 = if bd == 32 { 1 << 31 } else { 1 << bd };
                let w = i64::from(v);
                if w == top - 1 {
                    -1
                } else if w == top - 2 {
                    -2
                } else {
                    v
                }
            }
            None => v,
        }
    }

    /// dxtbx values of a whole frame (the reference for tests; the pipeline applies
    /// [`ValueMap::value`] semantics as comparisons on stored values instead).
    pub fn values(&self, buf: &ImageBuf) -> Vec<i32> {
        match buf {
            ImageBuf::U16(v) => v.iter().map(|&x| self.value(u32::from(x))).collect(),
            ImageBuf::U32(v) => v.iter().map(|&x| self.value(x)).collect(),
        }
    }
}

/// Access to the frames of an imageset.
pub trait ImageSource: Send + Sync + fmt::Debug {
    fn n_images(&self) -> usize;
    /// `(slow, fast)` frame dimensions.
    fn shape(&self) -> (usize, usize);
    fn pixel_type(&self) -> PixelType;
    fn value_map(&self) -> ValueMap;
    /// Read frame `index`'s stored bytes into `out` (reusing its allocation).
    fn read_raw(&self, index: usize, out: &mut RawChunk) -> Result<()>;
    /// Decode a chunk read by [`ImageSource::read_raw`] into `out`.
    fn decode_into(&self, chunk: &RawChunk, out: &mut ImageBuf) -> Result<()>;

    /// [`ImageSource::decode_into`], split into up to `parts` jobs on the current rayon
    /// pool where the format allows (for single images on many threads). The default
    /// decodes in one piece.
    fn decode_into_parts(&self, chunk: &RawChunk, out: &mut ImageBuf, parts: usize) -> Result<()> {
        let _ = parts;
        self.decode_into(chunk, out)
    }

    /// Read and decode one frame (convenience; allocates).
    fn image(&self, index: usize) -> Result<ImageBuf> {
        let mut raw = RawChunk::default();
        self.read_raw(index, &mut raw)?;
        let (s, f) = self.shape();
        let mut buf = ImageBuf::new(self.pixel_type(), s * f);
        self.decode_into(&raw, &mut buf)?;
        Ok(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn value_map_u16_bit_depth_16() {
        let m = ValueMap {
            declared: DeclaredType::Unsigned(2),
            bit_depth: Some(16),
        };
        assert_eq!(m.value(0), 0);
        assert_eq!(m.value(65533), 65533);
        assert_eq!(m.value(65534), -2);
        assert_eq!(m.value(65535), -1);
        // A u32 stored value read through a u16 VDS clamps first.
        assert_eq!(m.value(70000), -1);
    }

    #[test]
    fn value_map_u32() {
        let m = ValueMap {
            declared: DeclaredType::Unsigned(4),
            bit_depth: Some(32),
        };
        assert_eq!(m.value(u32::MAX), -1);
        assert_eq!(m.value(u32::MAX - 1), -2);
        assert_eq!(m.value(0x7FFF_FFFF), -1);
        assert_eq!(m.value(0x7FFF_FFFE), -2);
        assert_eq!(m.value(0x8000_0000), i32::MIN);
        assert_eq!(m.value(50649), 50649);
        let none = ValueMap {
            bit_depth: None,
            ..m
        };
        assert_eq!(none.value(u32::MAX), -1);
        assert_eq!(none.value(0x7FFF_FFFF), i32::MAX);
    }

    #[test]
    fn value_map_signed_64_preserves_u32_before_i32_cast() {
        let map = ValueMap {
            declared: DeclaredType::Signed(8),
            bit_depth: None,
        };
        assert_eq!(map.value(42), 42);
        assert_eq!(map.value(1 << 31), i32::MIN);
        assert_eq!(map.value(u32::MAX), -1);
    }

    #[test]
    fn value_map_signed_declared() {
        let m = ValueMap {
            declared: DeclaredType::Signed(4),
            bit_depth: Some(32),
        };
        // HDF5 clamps u32 → i32 at i32::MAX, which bit depth 32 maps to -1.
        assert_eq!(m.value(u32::MAX), -1);
        assert_eq!(m.value(0x8000_0000), -1);
    }
}
