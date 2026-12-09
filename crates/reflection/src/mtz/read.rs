//! A minimal reader for merged MTZ files: the cell, the space group record, and every
//! column as `f32` values with missing values as NaN.
//!
//! The layout is the one [`super::Mtz::write`] writes: the `MTZ ` stamp, the header's
//! word offset and the machine stamp in the first 80 bytes, the reflections row by row
//! as `f32` from byte 80, then the 80-character header records up to `END`. Both byte
//! orders are read (the machine stamp's real-number nibble: 4 little-endian, 1
//! big-endian). A value equal to a numeric `VALM` is missing, as iotbx treats it; with
//! `VALM NAN` only NaN is. Batch headers (unmerged files) are refused.

use std::fs;
use std::io;
use std::path::Path;

/// One column of a read file.
#[derive(Debug, Clone, PartialEq)]
pub struct Column {
    pub label: String,
    /// MTZ column type (`H`, `J`, `Q`, `F`, `K`, `M`, `G`, `L`, `I`, …).
    pub kind: char,
    /// One value per reflection; NaN where missing.
    pub values: Vec<f32>,
}

/// A merged MTZ file as read.
#[derive(Debug, Clone, PartialEq)]
pub struct MtzFile {
    /// The global `CELL`: a, b, c (Å), α, β, γ (°).
    pub cell: [f64; 6],
    /// `SYMINF`'s space-group number (0 if absent).
    pub space_group_number: u32,
    /// `SYMINF`'s Hermann–Mauguin symbol, without quotes (empty if absent).
    pub space_group_name: String,
    /// The `SYMM` operations as written.
    pub symops: Vec<String>,
    /// Every column in file order, `H`, `K`, `L` included.
    pub columns: Vec<Column>,
}

impl MtzFile {
    /// The column with this label.
    pub fn column(&self, label: &str) -> Option<&Column> {
        self.columns.iter().find(|c| c.label == label)
    }

    /// The number of reflections.
    pub fn n_reflections(&self) -> usize {
        self.columns.first().map_or(0, |c| c.values.len())
    }

    /// The Miller indices from the `H`, `K` and `L` columns.
    pub fn miller_indices(&self) -> io::Result<Vec<[i32; 3]>> {
        let get = |label: &str| {
            self.column(label)
                .ok_or_else(|| invalid(format!("MTZ file has no {label} column")))
        };
        let (h, k, l) = (get("H")?, get("K")?, get("L")?);
        Ok((0..self.n_reflections())
            .map(|i| [h.values[i] as i32, k.values[i] as i32, l.values[i] as i32])
            .collect())
    }
}

fn invalid(why: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why)
}

/// Read a merged MTZ file.
pub fn read(path: impl AsRef<Path>) -> io::Result<MtzFile> {
    let path = path.as_ref();
    parse(&fs::read(path)?).map_err(|e| invalid(format!("{}: {e}", path.display())))
}

/// Parse the bytes of a merged MTZ file.
pub fn parse(bytes: &[u8]) -> io::Result<MtzFile> {
    if bytes.len() < 80 || &bytes[0..4] != b"MTZ " {
        return Err(invalid("not an MTZ file (no MTZ stamp)".into()));
    }
    let little = match bytes[9] >> 4 {
        4 => true,
        1 => false,
        other => {
            return Err(invalid(format!(
                "unsupported MTZ machine stamp (real format {other})"
            )));
        }
    };
    let word = |at: usize| -> [u8; 4] { bytes[at..at + 4].try_into().unwrap() };
    let int = |at: usize| {
        if little {
            i32::from_le_bytes(word(at))
        } else {
            i32::from_be_bytes(word(at))
        }
    };
    let real = |at: usize| {
        if little {
            f32::from_le_bytes(word(at))
        } else {
            f32::from_be_bytes(word(at))
        }
    };
    let header_word = int(4);
    if header_word < 21 {
        return Err(invalid(format!("bad header offset {header_word}")));
    }
    let header_start = (header_word as usize - 1) * 4;
    if header_start > bytes.len() {
        return Err(invalid("header offset beyond the end of the file".into()));
    }
    let mut ncol = None;
    let mut nref = 0usize;
    let mut cell = None;
    let mut missing = None::<f32>;
    let mut space_group_number = 0;
    let mut space_group_name = String::new();
    let mut symops = Vec::new();
    let mut columns = Vec::new();
    let mut ended = false;
    for chunk in bytes[header_start..].chunks(80) {
        let record = String::from_utf8_lossy(chunk);
        let record = record.trim_end();
        let (key, rest) = record.split_at(record.len().min(4));
        let rest = rest.trim_start_matches(|c: char| c.is_ascii_alphabetic());
        let fields: Vec<&str> = rest.split_whitespace().collect();
        let number = |i: usize| -> io::Result<f64> {
            fields
                .get(i)
                .and_then(|f| f.parse().ok())
                .ok_or_else(|| invalid(format!("bad {key} record: {record}")))
        };
        match key {
            "NCOL" => {
                ncol = Some(number(0)? as usize);
                nref = number(1)? as usize;
                if fields.get(2).is_some_and(|f| f.parse::<usize>() != Ok(0)) {
                    return Err(invalid(
                        "MTZ file has batch headers (unmerged data); a merged file is needed"
                            .into(),
                    ));
                }
            }
            "CELL" => {
                let mut c = [0.0; 6];
                for (i, v) in c.iter_mut().enumerate() {
                    *v = number(i)?;
                }
                cell = Some(c);
            }
            "VALM" => {
                missing = match fields.first() {
                    Some(&"NAN") | None => None,
                    Some(v) => Some(
                        v.parse()
                            .map_err(|_| invalid(format!("bad VALM record: {record}")))?,
                    ),
                };
            }
            "SYMI" => {
                space_group_number = number(3).map(|n| n as u32).unwrap_or(0);
                if let (Some(a), Some(b)) = (record.find('\''), record.rfind('\''))
                    && b > a
                {
                    space_group_name = record[a + 1..b].trim().to_owned();
                }
            }
            "SYMM" => symops.push(rest.trim().to_owned()),
            "COLU" => {
                let (Some(label), Some(kind)) = (fields.first(), fields.get(1)) else {
                    return Err(invalid(format!("bad COLUMN record: {record}")));
                };
                let kind = kind
                    .chars()
                    .next()
                    .ok_or_else(|| invalid(format!("bad COLUMN record: {record}")))?;
                columns.push(Column {
                    label: (*label).to_owned(),
                    kind,
                    values: Vec::with_capacity(nref),
                });
            }
            "END" if record == "END" => {
                ended = true;
                break;
            }
            _ => {}
        }
    }
    if !ended {
        return Err(invalid("no END header record".into()));
    }
    let ncol = ncol.ok_or_else(|| invalid("no NCOL header record".into()))?;
    let cell = cell.ok_or_else(|| invalid("no CELL header record".into()))?;
    if columns.len() != ncol {
        return Err(invalid(format!(
            "NCOL says {ncol} columns, {} COLUMN records",
            columns.len()
        )));
    }
    if 80 + 4 * ncol * nref > header_start {
        return Err(invalid(format!(
            "{nref} reflections of {ncol} columns do not fit before the header"
        )));
    }
    for row in 0..nref {
        for (c, column) in columns.iter_mut().enumerate() {
            let v = real(80 + 4 * (row * ncol + c));
            let v = if missing.is_some_and(|m| v == m) {
                f32::NAN
            } else {
                v
            };
            column.values.push(v);
        }
    }
    Ok(MtzFile {
        cell,
        space_group_number,
        space_group_name,
        symops,
        columns,
    })
}

#[cfg(test)]
mod tests {
    use super::super::{Mtz, MtzColumn, MtzDataset, MtzSymmetry};
    use super::*;

    #[test]
    fn reads_what_the_writer_writes() {
        let mtz = Mtz {
            title: "test".into(),
            history: vec!["From a test".into()],
            cell: [51.8, 76.9, 107.6, 90.0, 90.0, 90.0],
            symmetry: MtzSymmetry {
                number: 19,
                lattice_type: 'P',
                hm: "P 21 21 21".into(),
                point_group: "222".into(),
                n_primitive: 4,
                symops: vec![
                    "x,y,z".into(),
                    "-x+1/2,-y,z+1/2".into(),
                    "x+1/2,-y+1/2,-z".into(),
                    "-x,y+1/2,-z+1/2".into(),
                ],
            },
            datasets: vec![MtzDataset {
                project: "p".into(),
                crystal: "c".into(),
                dataset: "d".into(),
                wavelength: 1.0,
            }],
            hkl: vec![[1, 2, 3], [-4, 5, 6]],
            columns: vec![
                MtzColumn {
                    label: "IMEAN".into(),
                    kind: 'J',
                    dataset: 1,
                    values: vec![10.5, f32::NAN],
                },
                MtzColumn {
                    label: "SIGIMEAN".into(),
                    kind: 'Q',
                    dataset: 1,
                    values: vec![1.25, 2.0],
                },
            ],
        };
        let mut bytes = Vec::new();
        mtz.write(&mut bytes).unwrap();
        let read = parse(&bytes).unwrap();
        assert_eq!(read.cell, mtz.cell);
        assert_eq!(read.space_group_number, 19);
        assert_eq!(read.space_group_name, "P 21 21 21");
        assert_eq!(read.symops.len(), 4);
        assert_eq!(read.miller_indices().unwrap(), mtz.hkl);
        let labels: Vec<_> = read.columns.iter().map(|c| c.label.as_str()).collect();
        assert_eq!(labels, ["H", "K", "L", "IMEAN", "SIGIMEAN"]);
        let imean = read.column("IMEAN").unwrap();
        assert_eq!(imean.kind, 'J');
        assert_eq!(imean.values[0], 10.5);
        assert!(imean.values[1].is_nan());
        assert_eq!(read.column("SIGIMEAN").unwrap().values, [1.25, 2.0]);
    }

    #[test]
    fn refuses_other_files() {
        assert!(parse(b"not an mtz").is_err());
        assert!(parse(&[0u8; 100]).is_err());
    }
}
