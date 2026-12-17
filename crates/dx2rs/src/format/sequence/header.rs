//! Restricted detector layouts. Validate each frame before decoding its payload.
use super::*;
use std::io::Read;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Encoding {
    ByteOffset,
    U16 { bias: i32 },
}

#[derive(Debug)]
pub(crate) struct Layout {
    pub width: usize,
    pub height: usize,
    pub offset: usize,
    pub bytes: usize,
    pub encoding: Encoding,
}

pub(super) fn read_header(path: &Path) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    fs::File::open(path)
        .and_then(|f| f.take(65536).read_to_end(&mut data))
        .map_err(|e| FormatError(format!("{}: {e}", path.display())))?;
    Ok(data)
}

pub(super) fn smv_fields(text: &str) -> std::collections::HashMap<&str, &str> {
    // Some ADSC headers override earlier SIZE fields.
    text.trim_start_matches('{')
        .split(';')
        .filter_map(|s| s.trim().split_once('='))
        .map(|(k, v)| (k.trim(), v.trim()))
        .collect()
}

pub(super) fn word(data: &[u8], pos: usize) -> i32 {
    // All MMX fields are within the validated 4096-byte header.
    i32::from_le_bytes(data[pos..pos + 4].try_into().unwrap())
}

pub(super) fn field<'a>(text: &'a str, key: &str) -> Result<&'a str> {
    text.lines()
        .find_map(|s| {
            s.trim_start_matches("# ")
                .strip_prefix(key)
                .filter(|rest| rest.starts_with(char::is_whitespace))
                .map(str::trim)
        })
        .ok_or_else(|| FormatError(format!("missing {key}")))
}

fn dimensions(width: usize, height: usize) -> Result<usize> {
    match width.checked_mul(height) {
        Some(n @ 1..=100_000_000) => Ok(n),
        _ => Err(FormatError(format!(
            "unsupported image size {width}x{height}"
        ))),
    }
}

impl Layout {
    pub fn open(path: &Path) -> Result<Self> {
        Self::parse(&read_header(path)?)
    }
    pub fn parse(data: &[u8]) -> Result<Self> {
        let header = &data[..data.len().min(65536)];
        if header.starts_with(b"###CBF:") {
            let marker = header
                .windows(4)
                .position(|x| x == b"\x0c\x1a\x04\xd5")
                .ok_or_else(|| FormatError("missing CBF binary marker".into()))?;
            let text = String::from_utf8_lossy(&header[..marker]);
            if !text.contains("conversions=\"x-CBF_BYTE_OFFSET\"")
                || field(&text, "X-Binary-Element-Type:")? != "\"signed 32-bit integer\""
                || field(&text, "X-Binary-Element-Byte-Order:")? != "LITTLE_ENDIAN"
            {
                return Err(FormatError(
                    "expected little-endian signed 32-bit byte-offset CBF".into(),
                ));
            }
            let size = |k| {
                field(&text, k)?
                    .parse::<usize>()
                    .map_err(|_| FormatError(format!("invalid {k}")))
            };
            let width = size("X-Binary-Size-Fastest-Dimension:")?;
            let height = size("X-Binary-Size-Second-Dimension:")?;
            let n = dimensions(width, height)?;
            let bytes = size("X-Binary-Size:")?;
            if size("X-Binary-Number-of-Elements:")? != n || !(n..=15 * n).contains(&bytes) {
                return Err(FormatError("inconsistent CBF sizes".into()));
            }
            return Ok(Self {
                width,
                height,
                offset: marker + 4,
                bytes,
                encoding: Encoding::ByteOffset,
            });
        }
        let (width, height, offset, bias) = if header.starts_with(b"{") {
            let end = header
                .iter()
                .position(|&b| b == b'}')
                .ok_or_else(|| FormatError("incomplete SMV header".into()))?;
            let text = String::from_utf8_lossy(&header[..end]);
            let fields = smv_fields(&text);
            let size = |k: &str| {
                fields
                    .get(k)
                    .and_then(|s| s.parse::<usize>().ok())
                    .ok_or_else(|| FormatError(format!("invalid SMV {k}")))
            };
            let offset = size("HEADER_BYTES")?;
            if fields.get("BYTE_ORDER") != Some(&"little_endian")
                || fields.get("TYPE") != Some(&"unsigned_short")
                || !(end + 1..=header.len()).contains(&offset)
            {
                return Err(FormatError(
                    "expected little-endian unsigned_short SMV".into(),
                ));
            }
            (size("SIZE1")?, size("SIZE2")?, offset, 0)
        } else if header.len() >= 4096
            && header.starts_with(b"II*\0")
            && &header[1028..1032] == b"MMX\0"
        {
            let w = |p| word(header, p);
            if w(4) != 8
                || w(1112) != 2
                || w(1116) != w(1104).saturating_mul(2)
                || w(1120) != 16
                || w(1136) != 1
                || (1140..1152).step_by(4).any(|p| w(p) != 0)
            {
                return Err(FormatError(
                    "unsupported MMX image orientation or depth".into(),
                ));
            }
            let width = w(1104) as usize;
            let height = w(1108) as usize;
            let n = dimensions(width, height)?;
            let count = u16::from_le_bytes([header[8], header[9]]) as usize;
            let entries = header
                .get(10..10 + 12 * count)
                .ok_or_else(|| FormatError("invalid MMX TIFF directory".into()))?;
            for (tag, value) in [
                (256, width),
                (257, height),
                (258, 16),
                (259, 1),
                (273, 4096),
                (274, 1),
                (278, height),
                (279, 2 * n),
                (34710, 1024),
            ] {
                if !entries.as_chunks::<12>().0.iter().any(|e| {
                    u16::from_le_bytes([e[0], e[1]]) == tag
                        && word(e, 4) == 1
                        && word(e, 8) as usize == value
                }) {
                    return Err(FormatError(format!("unsupported MMX TIFF tag {tag}")));
                }
            }
            (
                width,
                height,
                4096,
                (f64::from(w(1804)) * 0.001).round_ties_even() as i32,
            )
        } else {
            return Err(FormatError("unrecognised detector header".into()));
        };
        Ok(Self {
            width,
            height,
            offset,
            bytes: 2 * dimensions(width, height)?,
            encoding: Encoding::U16 { bias },
        })
    }
}
