//! The per-frame table as text: a Unicode box table written a row at a time, so it can
//! stream as frames complete. Column widths are fixed up front from the column names
//! (table crates size columns from all the rows, which rules out streaming).

use std::io::{self, Write};

/// How one column is shown.
#[derive(Debug, Clone)]
struct Col {
    header: String,
    width: usize,
    kind: Kind,
}

#[derive(Debug, Clone, Copy)]
enum Kind {
    Int,
    Fixed(usize),
    Percent(usize),
}

impl Col {
    fn for_name(name: &str) -> Col {
        let (header, width, kind) = match name {
            "image" => ("image", 6, Kind::Int),
            "n_spots" => ("n_spots", 7, Kind::Int),
            "n_strong" => ("n_strong", 8, Kind::Int),
            "strong_fraction" => ("strong%", 7, Kind::Percent(3)),
            "total_intensity" => ("intensity", 10, Kind::Int),
            "d_min" => ("d_min", 5, Kind::Fixed(2)),
            "fwhm_med" => ("fwhm", 5, Kind::Fixed(2)),
            "fwhm_radial_med" => ("fwhm_rad", 8, Kind::Fixed(2)),
            "fwhm_tangential_med" => ("fwhm_tan", 8, Kind::Fixed(2)),
            "ellipticity_med" => ("ellip", 5, Kind::Fixed(2)),
            other => (other, other.len().max(8), Kind::Fixed(3)),
        };
        Col {
            header: header.into(),
            width,
            kind,
        }
    }

    fn format(&self, v: f64) -> String {
        if v.is_nan() {
            return "-".into();
        }
        let s = match self.kind {
            Kind::Int => format!("{v:.0}"),
            Kind::Fixed(p) => format!("{v:.p$}"),
            Kind::Percent(p) => format!("{:.p$}", 100.0 * v),
        };
        if s.chars().count() > self.width {
            format!("{v:.1e}")
        } else {
            s
        }
    }
}

/// Writes rows of a table as a box table. Call [`TextTable::finish`] to close the box.
#[derive(Debug)]
pub struct TextTable<W: Write> {
    out: W,
    cols: Vec<Col>,
    /// Add a column marking the rows that pass the selection.
    marked: bool,
}

impl<W: Write> TextTable<W> {
    /// Write the header for columns `names`, plus a `sel` column if `marked`.
    pub fn new(mut out: W, names: &[&str], marked: bool) -> io::Result<Self> {
        let mut cols: Vec<Col> = names.iter().map(|n| Col::for_name(n)).collect();
        if marked {
            cols.push(Col {
                header: "sel".into(),
                width: 3,
                kind: Kind::Int,
            });
        }
        for c in &mut cols {
            c.width = c.width.max(c.header.chars().count());
        }
        let mut header = String::new();
        rule(&cols, &mut header, '┌', '┬', '┐');
        line(&cols, &mut header, cols.iter().map(|c| c.header.clone()));
        rule(&cols, &mut header, '├', '┼', '┤');
        out.write_all(header.as_bytes())?;
        Ok(TextTable { out, cols, marked })
    }

    /// Write one row; `values` are in the column order given to [`TextTable::new`].
    /// `selected` fills the `sel` column, if there is one.
    pub fn row(&mut self, values: &[f64], selected: bool) -> io::Result<()> {
        debug_assert_eq!(values.len() + usize::from(self.marked), self.cols.len());
        let cells = self
            .cols
            .iter()
            .zip(values)
            .map(|(c, &v)| c.format(v))
            .chain(
                self.marked
                    .then(|| if selected { "✓" } else { "" }.to_string()),
            );
        let mut s = String::new();
        line(&self.cols, &mut s, cells);
        self.out.write_all(s.as_bytes())?;
        self.out.flush()
    }

    /// Close the box.
    pub fn finish(mut self) -> io::Result<W> {
        let mut s = String::new();
        rule(&self.cols, &mut s, '└', '┴', '┘');
        self.out.write_all(s.as_bytes())?;
        self.out.flush()?;
        Ok(self.out)
    }
}

fn rule(cols: &[Col], s: &mut String, left: char, mid: char, right: char) {
    s.push(left);
    for (i, c) in cols.iter().enumerate() {
        if i > 0 {
            s.push(mid);
        }
        s.extend(std::iter::repeat_n('─', c.width + 2));
    }
    s.push(right);
    s.push('\n');
}

fn line(cols: &[Col], s: &mut String, cells: impl Iterator<Item = String>) {
    s.push('│');
    for (c, cell) in cols.iter().zip(cells) {
        let pad = c.width.saturating_sub(cell.chars().count());
        s.push(' ');
        s.extend(std::iter::repeat_n(' ', pad));
        s.push_str(&cell);
        s.push_str(" │");
    }
    s.push('\n');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_table() {
        let mut t =
            TextTable::new(Vec::new(), &["image", "d_min", "strong_fraction"], true).unwrap();
        t.row(&[1.0, 2.345, 0.00123], true).unwrap();
        t.row(&[12.0, f64::NAN, 0.0], false).unwrap();
        let s = String::from_utf8(t.finish().unwrap()).unwrap();
        let expected = "\
┌────────┬───────┬─────────┬─────┐
│  image │ d_min │ strong% │ sel │
├────────┼───────┼─────────┼─────┤
│      1 │  2.35 │   0.123 │   ✓ │
│     12 │     - │   0.000 │     │
└────────┴───────┴─────────┴─────┘
";
        assert_eq!(s, expected);
    }

    #[test]
    fn too_wide_goes_scientific() {
        let c = Col::for_name("total_intensity");
        assert_eq!(c.format(123456.0), "123456");
        assert_eq!(c.format(1.5e12), "1.5e12");
    }
}
