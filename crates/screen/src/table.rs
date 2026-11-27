//! Tables written incrementally as Parquet (row groups), CSV or JSON, chosen by file
//! extension: the per-frame screening table (docs/spotfinding.md §4), and any table of
//! named numeric columns ([`TableWriter::with_columns`], e.g. `find_spots`' hit and spot
//! tables).

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::{ArrayRef, Float64Array, Int32Array, RecordBatch, UInt32Array, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;

/// One frame's screening results.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameRow {
    /// DIALS image number (1-based).
    pub image: u32,
    /// Spots after the size and peak–centroid filters.
    pub n_spots: u32,
    /// Strong pixels.
    pub n_strong: u64,
    /// Strong pixels ÷ usable pixels.
    pub strong_fraction: f64,
    /// Summed counts of the filtered spots.
    pub total_intensity: f64,
    /// Highest resolution (smallest d, Å) among the filtered spots; NaN without spots.
    pub d_min: f64,
    /// Median spot FWHM (px) from adaptive moments ([`crate::shape`]), and along and
    /// across the direction from the beam centre; NaN without measurable spots.
    pub fwhm_med: f64,
    pub fwhm_radial_med: f64,
    pub fwhm_tangential_med: f64,
    /// Median `1 − σ_minor/σ_major`.
    pub ellipticity_med: f64,
    /// Median half-flux radius (px).
    pub hfr_med: f64,
    /// Mean counts per usable pixel (sampled rows).
    pub background: f64,
    /// Powder rings found ([`crate::rings`]).
    pub n_rings: u32,
    /// Fraction of the strong ice lines on the detector with a ring (NaN when none are
    /// on it).
    pub ice_score: f64,
    /// Beam-centre offset from the rings (px, fast and slow), NaN without rings that
    /// constrain it.
    pub beam_dx: f64,
    pub beam_dy: f64,
}

/// Column names, in table order.
pub const COLUMNS: [&str; 16] = [
    "image",
    "n_spots",
    "n_strong",
    "strong_fraction",
    "total_intensity",
    "d_min",
    "fwhm_med",
    "fwhm_radial_med",
    "fwhm_tangential_med",
    "ellipticity_med",
    "hfr_med",
    "background",
    "n_rings",
    "ice_score",
    "beam_dx",
    "beam_dy",
];

/// The stored type of a column. Values pass through `f64`, which is exact for these
/// integer types up to 2⁵³.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColType {
    U32,
    U64,
    I32,
    F64,
}

impl ColType {
    fn arrow(self) -> DataType {
        match self {
            ColType::U32 => DataType::UInt32,
            ColType::U64 => DataType::UInt64,
            ColType::I32 => DataType::Int32,
            ColType::F64 => DataType::Float64,
        }
    }

    /// The value as text: integers without a fraction, non-finite floats as `null`.
    fn text(self, v: f64) -> String {
        match self {
            ColType::F64 => json_num(v),
            _ => format!("{}", v as i64),
        }
    }
}

/// The screening table's columns and types.
pub fn frame_columns() -> Vec<(String, ColType)> {
    COLUMNS
        .iter()
        .map(|&n| {
            let t = match data_type(n) {
                DataType::UInt32 => ColType::U32,
                DataType::UInt64 => ColType::U64,
                _ => ColType::F64,
            };
            (n.to_string(), t)
        })
        .collect()
}

/// Columns stored as integers; the rest are `f64`.
const INT_COLUMNS: [(&str, DataType); 3] = [
    ("image", DataType::UInt32),
    ("n_spots", DataType::UInt32),
    ("n_strong", DataType::UInt64),
];

fn data_type(name: &str) -> DataType {
    match name {
        "n_rings" => DataType::UInt32,
        _ => INT_COLUMNS
            .iter()
            .find(|(n, _)| *n == name)
            .map_or(DataType::Float64, |(_, t)| t.clone()),
    }
}

impl FrameRow {
    /// Column `i` (of [`COLUMNS`]) as `f64`.
    pub fn get(&self, i: usize) -> f64 {
        match i {
            0 => f64::from(self.image),
            1 => f64::from(self.n_spots),
            2 => self.n_strong as f64,
            3 => self.strong_fraction,
            4 => self.total_intensity,
            5 => self.d_min,
            6 => self.fwhm_med,
            7 => self.fwhm_radial_med,
            8 => self.fwhm_tangential_med,
            9 => self.ellipticity_med,
            10 => self.hfr_med,
            11 => self.background,
            12 => f64::from(self.n_rings),
            13 => self.ice_score,
            14 => self.beam_dx,
            15 => self.beam_dy,
            _ => panic!("column {i}"),
        }
    }
}

fn schema(columns: &[(String, ColType)]) -> Arc<Schema> {
    Arc::new(Schema::new(
        columns
            .iter()
            .map(|(n, t)| Field::new(n, t.arrow(), false))
            .collect::<Vec<_>>(),
    ))
}

fn batch(columns: &[(String, ColType)], rows: &[Vec<f64>]) -> RecordBatch {
    let cols: Vec<ArrayRef> = columns
        .iter()
        .enumerate()
        .map(|(i, (_, t))| -> ArrayRef {
            let vals = rows.iter().map(|r| r[i]);
            match t {
                ColType::U32 => Arc::new(UInt32Array::from_iter_values(vals.map(|v| v as u32))),
                ColType::U64 => Arc::new(UInt64Array::from_iter_values(vals.map(|v| v as u64))),
                ColType::I32 => Arc::new(Int32Array::from_iter_values(vals.map(|v| v as i32))),
                ColType::F64 => Arc::new(Float64Array::from_iter_values(vals)),
            }
        })
        .collect();
    RecordBatch::try_new(schema(columns), cols).expect("columns match the schema")
}

/// Table file formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Parquet,
    Csv,
    Json,
}

impl Format {
    pub fn from_path(p: &Path) -> Result<Format, String> {
        match p
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("parquet" | "pq") => Ok(Format::Parquet),
            Some("csv") => Ok(Format::Csv),
            Some("json") => Ok(Format::Json),
            _ => Err(format!(
                "{}: unknown table format (use .parquet, .csv or .json)",
                p.display()
            )),
        }
    }
}

enum Sink {
    Parquet(Box<ArrowWriter<File>>),
    Text(BufWriter<File>),
}

/// Writes rows as they arrive (in image order); Parquet buffers a row group.
pub struct TableWriter {
    path: PathBuf,
    format: Format,
    sink: Sink,
    columns: Vec<(String, ColType)>,
    pending: Vec<Vec<f64>>,
    rows: usize,
}

impl std::fmt::Debug for TableWriter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TableWriter")
            .field("path", &self.path)
            .field("format", &self.format)
            .field("rows", &self.rows)
            .finish()
    }
}

/// Rows per Parquet row group: small enough that a crash loses little.
const ROW_GROUP: usize = 1024;

fn ioerr(p: &Path, e: impl std::fmt::Display) -> String {
    format!("{}: {e}", p.display())
}

fn json_num(v: f64) -> String {
    if v.is_finite() {
        format!("{v}")
    } else {
        "null".into()
    }
}

impl TableWriter {
    /// A writer for the screening table ([`FrameRow`]s).
    pub fn create(path: &Path) -> Result<TableWriter, String> {
        TableWriter::with_columns(path, frame_columns())
    }

    /// A writer for rows of the given columns ([`TableWriter::push_values`]).
    pub fn with_columns(
        path: &Path,
        columns: Vec<(String, ColType)>,
    ) -> Result<TableWriter, String> {
        let format = Format::from_path(path)?;
        let file = File::create(path).map_err(|e| ioerr(path, e))?;
        let sink = match format {
            Format::Parquet => {
                let props = WriterProperties::builder()
                    .set_compression(Compression::SNAPPY)
                    .set_max_row_group_row_count(Some(ROW_GROUP))
                    .build();
                Sink::Parquet(Box::new(
                    ArrowWriter::try_new(file, schema(&columns), Some(props))
                        .map_err(|e| ioerr(path, e))?,
                ))
            }
            Format::Csv => {
                let mut w = BufWriter::new(file);
                let names: Vec<&str> = columns.iter().map(|(n, _)| n.as_str()).collect();
                writeln!(w, "{}", names.join(",")).map_err(|e| ioerr(path, e))?;
                Sink::Text(w)
            }
            Format::Json => {
                let mut w = BufWriter::new(file);
                write!(w, "[").map_err(|e| ioerr(path, e))?;
                Sink::Text(w)
            }
        };
        Ok(TableWriter {
            path: path.to_path_buf(),
            format,
            sink,
            columns,
            pending: Vec::new(),
            rows: 0,
        })
    }

    /// Add a screening row (a writer from [`TableWriter::create`]).
    pub fn push(&mut self, row: FrameRow) -> Result<(), String> {
        let values: Vec<f64> = (0..COLUMNS.len()).map(|i| row.get(i)).collect();
        self.push_values(&values)
    }

    /// Add a row: one value per column, in column order.
    pub fn push_values(&mut self, row: &[f64]) -> Result<(), String> {
        assert_eq!(row.len(), self.columns.len(), "one value per column");
        let path = self.path.clone();
        match &mut self.sink {
            Sink::Parquet(_) => {
                self.pending.push(row.to_vec());
                if self.pending.len() >= ROW_GROUP {
                    self.flush_group()?;
                }
            }
            Sink::Text(w) => {
                let vals: Vec<String> = self
                    .columns
                    .iter()
                    .zip(row)
                    .map(|((_, t), &v)| t.text(v))
                    .collect();
                let r = match self.format {
                    Format::Csv => {
                        let vals: Vec<String> = vals
                            .into_iter()
                            .map(|v| if v == "null" { "nan".into() } else { v })
                            .collect();
                        writeln!(w, "{}", vals.join(","))
                    }
                    _ => {
                        let fields: Vec<String> = self
                            .columns
                            .iter()
                            .zip(&vals)
                            .map(|((k, _), v)| format!("\"{k}\": {v}"))
                            .collect();
                        let sep = if self.rows == 0 { "\n" } else { ",\n" };
                        write!(w, "{sep}{{{}}}", fields.join(", "))
                    }
                };
                r.map_err(|e| ioerr(&path, e))?;
            }
        }
        self.rows += 1;
        Ok(())
    }

    fn flush_group(&mut self) -> Result<(), String> {
        if let Sink::Parquet(w) = &mut self.sink
            && !self.pending.is_empty()
        {
            w.write(&batch(&self.columns, &self.pending))
                .and_then(|()| w.flush())
                .map_err(|e| ioerr(&self.path, e))?;
            self.pending.clear();
        }
        Ok(())
    }

    /// Flush and close; returns the number of rows written.
    pub fn finish(mut self) -> Result<usize, String> {
        self.flush_group()?;
        let path = self.path.clone();
        match self.sink {
            Sink::Parquet(w) => {
                w.close().map_err(|e| ioerr(&path, e))?;
            }
            Sink::Text(mut w) => {
                if self.format == Format::Json {
                    writeln!(w, "\n]").map_err(|e| ioerr(&path, e))?;
                }
                w.flush().map_err(|e| ioerr(&path, e))?;
            }
        }
        Ok(self.rows)
    }
}

/// A table read back for selection: named numeric columns.
#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    pub names: Vec<String>,
    pub columns: Vec<Vec<f64>>,
}

impl Table {
    pub fn n_rows(&self) -> usize {
        self.columns.first().map_or(0, Vec::len)
    }

    pub fn column(&self, name: &str) -> Option<&[f64]> {
        self.names
            .iter()
            .position(|n| n == name)
            .map(|i| &self.columns[i][..])
    }

    /// Read a table written by [`TableWriter`] (Parquet or CSV).
    pub fn read(path: &Path) -> Result<Table, String> {
        match Format::from_path(path)? {
            Format::Parquet => {
                let file = File::open(path).map_err(|e| ioerr(path, e))?;
                let reader = ParquetRecordBatchReaderBuilder::try_new(file)
                    .and_then(|b| b.build())
                    .map_err(|e| ioerr(path, e))?;
                let mut t: Option<Table> = None;
                for batch in reader {
                    let batch = batch.map_err(|e| ioerr(path, e))?;
                    let t = t.get_or_insert_with(|| Table {
                        names: batch
                            .schema()
                            .fields()
                            .iter()
                            .map(|f| f.name().clone())
                            .collect(),
                        columns: vec![Vec::new(); batch.num_columns()],
                    });
                    for (i, col) in batch.columns().iter().enumerate() {
                        let col = arrow_cast_f64(col).map_err(|e| ioerr(path, e))?;
                        t.columns[i].extend(col);
                    }
                }
                Ok(t.unwrap_or(Table {
                    names: COLUMNS.iter().map(|s| s.to_string()).collect(),
                    columns: vec![Vec::new(); COLUMNS.len()],
                }))
            }
            Format::Csv => {
                let text = std::fs::read_to_string(path).map_err(|e| ioerr(path, e))?;
                let mut lines = text.lines();
                let names: Vec<String> = lines
                    .next()
                    .ok_or_else(|| ioerr(path, "empty file"))?
                    .split(',')
                    .map(str::to_string)
                    .collect();
                let mut columns = vec![Vec::new(); names.len()];
                for (n, line) in lines.enumerate() {
                    for (i, v) in line.split(',').enumerate() {
                        let v = v.trim().parse::<f64>().map_err(|_| {
                            ioerr(path, format!("line {}: bad number {v:?}", n + 2))
                        })?;
                        columns
                            .get_mut(i)
                            .ok_or_else(|| ioerr(path, format!("line {}: too many fields", n + 2)))?
                            .push(v);
                    }
                }
                Ok(Table { names, columns })
            }
            Format::Json => Err(format!(
                "{}: reading JSON tables is not supported (use Parquet or CSV)",
                path.display()
            )),
        }
    }
}

fn arrow_cast_f64(a: &ArrayRef) -> Result<Vec<f64>, String> {
    use arrow_array::Array;
    use arrow_array::cast::AsArray;
    use arrow_array::types::{Float64Type, Int32Type, Int64Type, UInt32Type, UInt64Type};
    Ok(match a.data_type() {
        DataType::Float64 => a.as_primitive::<Float64Type>().values().to_vec(),
        DataType::UInt32 => a
            .as_primitive::<UInt32Type>()
            .values()
            .iter()
            .map(|&v| f64::from(v))
            .collect(),
        DataType::UInt64 => a
            .as_primitive::<UInt64Type>()
            .values()
            .iter()
            .map(|&v| v as f64)
            .collect(),
        DataType::Int32 => a
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .map(|&v| f64::from(v))
            .collect(),
        DataType::Int64 => a
            .as_primitive::<Int64Type>()
            .values()
            .iter()
            .map(|&v| v as f64)
            .collect(),
        t => {
            return Err(format!(
                "column of type {t} is not numeric ({} rows)",
                a.len()
            ));
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(n: u32) -> Vec<FrameRow> {
        (1..=n)
            .map(|i| FrameRow {
                image: i,
                n_spots: i * 3 % 50,
                n_strong: u64::from(i) * 10,
                strong_fraction: f64::from(i) * 1e-4,
                total_intensity: f64::from(i) * 100.5,
                d_min: if i % 7 == 0 {
                    f64::NAN
                } else {
                    1.5 + f64::from(i) / 100.0
                },
                fwhm_med: 2.0 + f64::from(i % 5) / 10.0,
                fwhm_radial_med: f64::NAN,
                fwhm_tangential_med: 1.25,
                ellipticity_med: 0.1,
                hfr_med: 1.5,
                background: 0.25,
                n_rings: i % 3,
                ice_score: f64::NAN,
                beam_dx: -1.5,
                beam_dy: 2.0,
            })
            .collect()
    }

    fn round_trip(ext: &str, n: u32) {
        let dir = std::env::temp_dir().join(format!("quicken-screen-table-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(format!("t{n}.{ext}"));
        let mut w = TableWriter::create(&p).unwrap();
        let want = rows(n);
        for r in &want {
            w.push(*r).unwrap();
        }
        assert_eq!(w.finish().unwrap(), n as usize);
        let t = Table::read(&p).unwrap();
        assert_eq!(t.names, COLUMNS);
        assert_eq!(t.n_rows(), n as usize);
        for (i, r) in want.iter().enumerate() {
            for (c, col) in t.columns.iter().enumerate() {
                let (a, b) = (col[i], r.get(c));
                assert!(
                    a == b || (a.is_nan() && b.is_nan()),
                    "{ext} row {i} col {c}: {a} vs {b}"
                );
            }
        }
        std::fs::remove_file(&p).unwrap();
    }

    #[test]
    fn parquet_round_trip() {
        round_trip("parquet", 2500);
        round_trip("parquet", 0);
    }

    #[test]
    fn generic_columns_round_trip() {
        let dir = std::env::temp_dir().join(format!("quicken-generic-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for ext in ["parquet", "csv"] {
            let p = dir.join(format!("g.{ext}"));
            let cols = vec![
                ("id".to_string(), ColType::I32),
                ("n".to_string(), ColType::U64),
                ("x".to_string(), ColType::F64),
            ];
            let mut w = TableWriter::with_columns(&p, cols).unwrap();
            w.push_values(&[-1.0, 7.0, 0.125]).unwrap();
            w.push_values(&[3.0, 0.0, f64::NAN]).unwrap();
            assert_eq!(w.finish().unwrap(), 2);
            let t = Table::read(&p).unwrap();
            assert_eq!(t.names, ["id", "n", "x"]);
            assert_eq!(t.column("id").unwrap(), [-1.0, 3.0]);
            assert_eq!(t.column("n").unwrap(), [7.0, 0.0]);
            assert!(t.column("x").unwrap()[1].is_nan());
        }
    }

    #[test]
    fn csv_round_trip() {
        round_trip("csv", 30);
    }

    #[test]
    fn json_is_valid() {
        let dir = std::env::temp_dir().join(format!("quicken-screen-json-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.json");
        let mut w = TableWriter::create(&p).unwrap();
        for r in rows(8) {
            w.push(r).unwrap();
        }
        w.finish().unwrap();
        let text = std::fs::read_to_string(&p).unwrap();
        assert!(text.starts_with("[\n{\"image\": 1, "), "{text}");
        assert!(text.contains("\"d_min\": null"));
        assert!(text.trim_end().ends_with("}\n]"));
        std::fs::remove_file(&p).unwrap();
    }
}
