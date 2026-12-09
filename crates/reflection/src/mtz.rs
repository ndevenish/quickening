//! A minimal writer for merged MTZ files: one crystal and dataset per wavelength, no
//! batch headers, missing values as NaN.
//!
//! DIALS writes its merged MTZ through gemmi (`dials.algorithms.merging.merge`,
//! `MergedMTZCreator`), so this writer follows gemmi 0.7.5's `Mtz::write_to_stream`
//! (`src/mtz.cpp`) record by record: given the same values it writes the same bytes.
//! That means:
//!
//! - an 80-byte file header (`MTZ `, the header's word offset, the little-endian
//!   machine stamp), then the reflections row by row as little-endian `f32`, then the
//!   80-character header records, each truncated or padded with spaces to 80;
//! - a base dataset 0 (`HKL_base`) holding `H`, `K`, `L`, and every dataset's `DCELL`
//!   equal to the global cell, as gemmi's `set_cell_for_all` leaves them;
//! - `RESO` from the global cell and the Miller indices (gemmi's
//!   `calculate_min_max_1_d2`), `VALM NAN`, `SORT` all zero (rows are written in the
//!   given order, unsorted);
//! - each `COLUMN`'s range as gemmi computes it, NaN skipped;
//! - numbers formatted as gemmi's bundled `stb_sprintf` prints them (`mtz/stb.rs`), which
//!   rounds ties up and prints `NaN`, unlike the C library.
//!
//! The space group comes in as an [`MtzSymmetry`] (`quicken-index`'s
//! `SpaceGroup::ccp4_symmetry` gives gemmi's description and operation order), so this
//! module knows nothing of symmetry or merging.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

pub mod read;
mod stb;
use stb::fixed;

/// The value MTZ readers treat as missing (`VALM NAN`).
pub const MISSING: f32 = f32::NAN;

/// The space group as the `SYMINF` and `SYMM` records give it.
#[derive(Debug, Clone, PartialEq)]
pub struct MtzSymmetry {
    /// CCP4 space-group number.
    pub number: u32,
    /// CCP4 lattice type (`P`, `C`, … or `H` for the hexagonal setting of R).
    pub lattice_type: char,
    /// Hermann–Mauguin symbol; the record replaces its first letter by `lattice_type`.
    pub hm: String,
    /// Point group (`222`).
    pub point_group: String,
    /// The number of primitive operations.
    pub n_primitive: usize,
    /// Every operation as a triplet (`-x+1/2,-y,z+1/2`), centring included, in the
    /// order to write them. Written in upper case.
    pub symops: Vec<String>,
}

/// A crystal and dataset (`PROJECT`, `CRYSTAL`, `DATASET`, `DWAVEL`).
#[derive(Debug, Clone, PartialEq)]
pub struct MtzDataset {
    pub project: String,
    pub crystal: String,
    pub dataset: String,
    /// Wavelength in Å.
    pub wavelength: f64,
}

/// A data column: one value per reflection, [`MISSING`] where there is none.
#[derive(Debug, Clone, PartialEq)]
pub struct MtzColumn {
    pub label: String,
    /// MTZ column type (`J` intensity, `Q` σ, `I` integer, `K`/`M` I(±)/σ, …).
    pub kind: char,
    /// The dataset it belongs to: 0 is the base dataset, `i` is `datasets[i - 1]`.
    pub dataset: usize,
    pub values: Vec<f32>,
}

/// A merged MTZ file, ready to write.
#[derive(Debug, Clone, PartialEq)]
pub struct Mtz {
    pub title: String,
    /// `MTZHIST` lines, at most 80 characters each.
    pub history: Vec<String>,
    /// a, b, c (Å), α, β, γ (°).
    pub cell: [f64; 6],
    pub symmetry: MtzSymmetry,
    /// The datasets after the base dataset (ids 1, 2, …).
    pub datasets: Vec<MtzDataset>,
    /// The Miller indices, one per row: the `H`, `K` and `L` columns.
    pub hkl: Vec<[i32; 3]>,
    /// The columns after `H`, `K`, `L`, in file order.
    pub columns: Vec<MtzColumn>,
}

fn invalid(why: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, why)
}

impl Mtz {
    /// Write the file to `path`.
    pub fn write_to_file(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let mut w = BufWriter::with_capacity(1 << 20, File::create(path)?);
        self.write(&mut w)?;
        w.flush()
    }

    /// Write the file.
    pub fn write(&self, w: &mut impl Write) -> io::Result<()> {
        let n = self.hkl.len();
        for c in &self.columns {
            if c.values.len() != n {
                return Err(invalid(format!(
                    "MTZ column {} has {} values for {n} reflections",
                    c.label,
                    c.values.len()
                )));
            }
            if c.dataset > self.datasets.len() {
                return Err(invalid(format!(
                    "MTZ column {} names dataset {}",
                    c.label, c.dataset
                )));
            }
        }
        let ncol = self.columns.len() + 3;
        // The header's position in 4-byte words, counted from 1; -1 and a 64-bit
        // position when it does not fit in 32 bits.
        let words = (ncol * n) as i64 + 21;
        let (start32, start64) = match i32::try_from(words) {
            Ok(v) => (v, 0),
            Err(_) => (-1, words),
        };
        let mut head = [0u8; 80];
        head[..4].copy_from_slice(b"MTZ ");
        head[4..8].copy_from_slice(&start32.to_le_bytes());
        head[8..12].copy_from_slice(&0x0000_4144u32.to_le_bytes());
        head[12..20].copy_from_slice(&start64.to_le_bytes());
        w.write_all(&head)?;

        let mut row = Vec::with_capacity(ncol * 4);
        for (i, h) in self.hkl.iter().enumerate() {
            row.clear();
            for v in h {
                row.extend_from_slice(&(*v as f32).to_le_bytes());
            }
            for c in &self.columns {
                row.extend_from_slice(&c.values[i].to_le_bytes());
            }
            w.write_all(&row)?;
        }
        for r in self.header_records() {
            w.write_all(&r)?;
        }
        Ok(())
    }

    /// The header records, each 80 bytes.
    fn header_records(&self) -> Vec<[u8; 80]> {
        let mut out = Vec::new();
        let mut rec = |s: String| out.push(record(&s));
        let s = &self.symmetry;
        rec("VERS MTZ:V1.1".into());
        rec(format!("TITLE {}", self.title));
        rec(format!(
            "NCOL {:8} {:12} {:8}",
            self.columns.len() + 3,
            self.hkl.len(),
            0
        ));
        let cell =
            |w: usize, sep: &str| self.cell.map(|v| format!("{:>w$}", fixed(v, 4))).join(sep);
        rec(format!("CELL  {}", cell(9, " ")));
        rec(format!("SORT  {0:3} {0:3} {0:3} {0:3} {0:3}", 0));
        let pad = 20usize.saturating_sub(s.hm.len());
        rec(format!(
            "SYMINF {:3} {:2} {} {:5} {:pad$}'{}{}' PG{}",
            s.symops.len(),
            s.n_primitive,
            s.lattice_type,
            s.number,
            "",
            s.lattice_type,
            s.hm.get(1..).unwrap_or(""),
            s.point_group,
        ));
        for op in &s.symops {
            rec(format!("SYMM {}", op.to_uppercase()));
        }
        let (lo, hi) = self.resolution_range();
        rec(format!("RESO {:<20} {:<20}", fixed(lo, 12), fixed(hi, 12)));
        rec("VALM NAN".into());
        let hkl = |i: usize| self.hkl.iter().map(move |h| h[i] as f32);
        let mut column = |label: &str, kind: char, dataset: usize, range: [f32; 2]| {
            let label = if label.is_empty() { "_" } else { label };
            rec(format!(
                "COLUMN {label:<30} {kind} {:>17} {:>17} {dataset:4}",
                format17(range[0]),
                format17(range[1]),
            ));
        };
        for (i, label) in ["H", "K", "L"].into_iter().enumerate() {
            column(label, 'H', 0, min_max(hkl(i)));
        }
        for c in &self.columns {
            column(
                &c.label,
                c.kind,
                c.dataset,
                min_max(c.values.iter().copied()),
            );
        }
        rec(format!("NDIF {:8}", self.datasets.len() + 1));
        let base = MtzDataset {
            project: "HKL_base".into(),
            crystal: "HKL_base".into(),
            dataset: "HKL_base".into(),
            wavelength: 0.0,
        };
        for (id, d) in std::iter::once(&base).chain(&self.datasets).enumerate() {
            rec(format!("PROJECT {id:7} {}", d.project));
            rec(format!("CRYSTAL {id:7} {}", d.crystal));
            rec(format!("DATASET {id:7} {}", d.dataset));
            rec(format!("DCELL {id:9} {}", cell(10, "")));
            rec(format!("DWAVEL {id:8} {:>10}", fixed(d.wavelength, 5)));
        }
        rec("END".into());
        if !self.history.is_empty() {
            rec(format!("MTZHIST {:3}", self.history.len()));
            for h in &self.history {
                rec(h.clone());
            }
        }
        rec("MTZENDOFHEADERS".into());
        out
    }

    /// The smallest and largest 1/d² of the reflections (0, 0 with none), as gemmi's
    /// `calculate_min_max_1_d2` with one cell.
    fn resolution_range(&self) -> (f64, f64) {
        let r = Reciprocal::new(self.cell);
        let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
        for h in &self.hkl {
            let v = r.one_over_d2(h.map(|x| f64::from(x as f32)));
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }
        (if lo == f64::INFINITY { 0.0 } else { lo }, hi)
    }
}

/// One header record: `s` truncated or padded with spaces to 80 bytes.
fn record(s: &str) -> [u8; 80] {
    let mut r = [b' '; 80];
    let b = s.as_bytes();
    let n = b.len().min(80);
    r[..n].copy_from_slice(&b[..n]);
    r
}

/// The smallest and largest value, NaN skipped; NaN when every value is NaN (gemmi's
/// `calculate_min_max_disregarding_nans`).
fn min_max(values: impl Iterator<Item = f32>) -> [f32; 2] {
    let mut values = values.skip_while(|v| v.is_nan());
    let Some(first) = values.next() else {
        return [f32::NAN; 2];
    };
    let mut m = [first; 2];
    for v in values {
        if v < m[0] {
            m[0] = v;
        } else if v > m[1] {
            m[1] = v;
        }
    }
    m
}

/// `%.9f` of a float, cut to 17 characters, as gemmi's `format17`.
fn format17(f: f32) -> String {
    let mut s = fixed(f64::from(f), 9);
    s.truncate(17);
    s
}

/// The reciprocal cell parameters gemmi's `UnitCell::calculate_properties` derives, for
/// `calculate_1_d2_double`.
struct Reciprocal {
    ar: f64,
    br: f64,
    cr: f64,
    cos_alphar: f64,
    cos_betar: f64,
    cos_gammar: f64,
}

impl Reciprocal {
    fn new([a, b, c, alpha, beta, gamma]: [f64; 6]) -> Reciprocal {
        let rad = |x: f64| std::f64::consts::PI / 180.0 * x;
        let cos = |x: f64| if x == 90.0 { 0.0 } else { rad(x).cos() };
        let sin = |x: f64| if x == 90.0 { 1.0 } else { rad(x).sin() };
        let (ca, cb, cg) = (cos(alpha), cos(beta), cos(gamma));
        let (sa, sb, sg) = (sin(alpha), sin(beta), sin(gamma));
        let volume = a * b * c * (1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg).sqrt();
        Reciprocal {
            ar: b * c * sa / volume,
            br: a * c * sb / volume,
            cr: a * b * sg / volume,
            cos_alphar: (cb * cg - ca) / sg / sb,
            cos_betar: (ca * cg - cb) / (sa * sg),
            cos_gammar: (ca * cb - cg) / (sa * sb),
        }
    }

    fn one_over_d2(&self, [h, k, l]: [f64; 3]) -> f64 {
        let (arh, brk, crl) = (self.ar * h, self.br * k, self.cr * l);
        arh * arh
            + brk * brk
            + crl * crl
            + 2.0
                * (arh * brk * self.cos_gammar
                    + arh * crl * self.cos_betar
                    + brk * crl * self.cos_alphar)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p212121() -> MtzSymmetry {
        MtzSymmetry {
            number: 19,
            lattice_type: 'P',
            hm: "P 21 21 21".into(),
            point_group: "222".into(),
            n_primitive: 4,
            symops: [
                "x,y,z",
                "-x+1/2,-y,z+1/2",
                "x+1/2,-y+1/2,-z",
                "-x,y+1/2,-z+1/2",
            ]
            .map(String::from)
            .into(),
        }
    }

    fn small() -> Mtz {
        Mtz {
            title: "From test".into(),
            history: vec!["From quicken, run today".into()],
            cell: [51.5731, 76.869, 107.6474, 90.0, 90.0, 90.0],
            symmetry: p212121(),
            datasets: vec![MtzDataset {
                project: "AUTOMATIC".into(),
                crystal: "XTAL".into(),
                dataset: "NATIVE".into(),
                wavelength: 1.30419,
            }],
            hkl: vec![[0, 0, 4], [1, 2, -3], [35, 0, 1]],
            columns: vec![
                MtzColumn {
                    label: "IMEAN".into(),
                    kind: 'J',
                    dataset: 1,
                    values: vec![MISSING, -102013.73, 571037.56],
                },
                MtzColumn {
                    label: "N".into(),
                    kind: 'I',
                    dataset: 1,
                    values: vec![MISSING; 3],
                },
            ],
        }
    }

    fn text(r: &[u8; 80]) -> &str {
        std::str::from_utf8(r).unwrap().trim_end()
    }

    #[test]
    fn records_as_gemmi_writes_them() {
        let recs = small().header_records();
        let lines: Vec<&str> = recs.iter().map(text).collect();
        // From DIALS' merged.mtz of the ccp fixture (gemmi 0.7.5), and gemmi's formats.
        assert_eq!(lines[0], "VERS MTZ:V1.1");
        assert_eq!(lines[2], "NCOL        5            3        0");
        assert_eq!(
            lines[3],
            "CELL    51.5731   76.8690  107.6474   90.0000   90.0000   90.0000"
        );
        assert_eq!(lines[4], "SORT    0   0   0   0   0");
        assert_eq!(
            lines[5],
            "SYMINF   4  4 P    19           'P 21 21 21' PG222"
        );
        assert_eq!(lines[7], "SYMM -X+1/2,-Y,Z+1/2");
        assert_eq!(
            lines[12],
            "COLUMN H                              H       0.000000000      35.000000000    0"
        );
        assert_eq!(
            lines[15],
            "COLUMN IMEAN                          J -102013.726562500  571037.562500000    1"
        );
        assert_eq!(
            lines[16],
            "COLUMN N                              I               NaN               NaN    1"
        );
        assert_eq!(
            lines[21],
            "DCELL         0    51.5731   76.8690  107.6474   90.0000   90.0000   90.0000"
        );
        assert_eq!(lines[22], "DWAVEL        0    0.00000");
        assert_eq!(lines[27], "DWAVEL        1    1.30419");
        assert_eq!(
            &lines[28..],
            [
                "END",
                "MTZHIST   1",
                "From quicken, run today",
                "MTZENDOFHEADERS"
            ]
        );
    }

    #[test]
    fn resolution_record() {
        let mtz = small();
        let (lo, hi) = mtz.resolution_range();
        let d2 = |h: f64, k: f64, l: f64| {
            (h / 51.5731).powi(2) + (k / 76.869).powi(2) + (l / 107.6474).powi(2)
        };
        assert!((lo - d2(0.0, 0.0, 4.0)).abs() < 1e-15);
        assert!((hi - d2(35.0, 0.0, 1.0)).abs() < 1e-15);
        let recs = mtz.header_records();
        assert_eq!(text(&recs[10]), "RESO 0.001380743136       0.460649899948");
        let empty = Mtz {
            hkl: vec![],
            columns: vec![],
            ..small()
        };
        assert_eq!(empty.resolution_range(), (0.0, 0.0));
    }

    #[test]
    fn format17_cuts_and_rounds_as_gemmi() {
        assert_eq!(format17(1.0), "1.000000000");
        assert_eq!(format17(12345678.0), "12345678.00000000");
        assert_eq!(format17(-1e9), "-1000000000.00000");
        assert_eq!(format17(f32::INFINITY), "Inf");
        // 2^-10 = 0.0009765625: a tie at the ninth decimal, which stb rounds up.
        assert_eq!(format17(0.000_976_562_5), "0.000976563");
        // From DIALS' ccp-small merged.mtz (SIGIHALF1's maximum).
        assert_eq!(format17(11509.825), "11509.825195313");
    }

    #[test]
    fn long_records_are_cut_to_80() {
        let mtz = Mtz {
            title: "x".repeat(100),
            ..small()
        };
        let recs = mtz.header_records();
        assert_eq!(recs[1].len(), 80);
        assert!(text(&recs[1]).ends_with('x'));
    }

    #[test]
    fn file_layout() {
        let mtz = small();
        let mut b = Vec::new();
        mtz.write(&mut b).unwrap();
        assert_eq!(&b[..4], b"MTZ ");
        // 5 columns x 3 rows + 21 words: the header starts after the 80-byte head
        // (20 words) and the data.
        assert_eq!(i32::from_le_bytes(b[4..8].try_into().unwrap()), 36);
        assert_eq!(&b[8..12], &[0x44, 0x41, 0, 0]);
        assert_eq!(&b[140..153], b"VERS MTZ:V1.1");
        assert_eq!(b.len(), 80 + 15 * 4 + 32 * 80);
        // Row 2: 1, 2, -3, IMEAN, N.
        let row: Vec<f32> = b[100..120]
            .chunks(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(row[..4], [1.0, 2.0, -3.0, -102013.73]);
        assert!(row[4].is_nan());
        let mut bad = small();
        bad.columns[0].values.pop();
        assert!(bad.write(&mut Vec::new()).is_err());
    }
}
