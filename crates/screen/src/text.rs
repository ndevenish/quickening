//! The per-frame table as text, for the terminal: a legend explaining each column, then a
//! Unicode box table (comfy-table). The legend is right-aligned to the table's edge.

use comfy_table::presets::UTF8_FULL_CONDENSED;
use comfy_table::{CellAlignment, ContentArrangement, Table as Grid};

use crate::Table;

/// How one column is shown.
#[derive(Debug, Clone, Copy)]
struct Col {
    header: &'static str,
    kind: Kind,
    /// What the column means, with units.
    meaning: &'static str,
}

#[derive(Debug, Clone, Copy)]
enum Kind {
    Int,
    Fixed(usize),
    Percent(usize),
}

impl Col {
    fn for_name(name: &str) -> Option<Col> {
        let (header, kind, meaning) = match name {
            "file" => (
                "file",
                Kind::Int,
                "input file (1-based, in the order given)",
            ),
            "image" => ("image", Kind::Int, "DIALS image number (1-based)"),
            "n_spots" => (
                "n_spots",
                Kind::Int,
                "spots passing the size and peak–centroid filters",
            ),
            "n_strong" => ("n_px", Kind::Int, "strong pixels"),
            "strong_fraction" => ("%", Kind::Percent(3), "strong pixels, % of usable pixels"),
            "total_intensity" => (
                "intensity",
                Kind::Int,
                "summed counts of the spots (background-subtracted)",
            ),
            "d_min" => (
                "d_min",
                Kind::Fixed(2),
                "highest resolution among the spots (Å)",
            ),
            "fwhm_med" => ("fwhm", Kind::Fixed(2), "median FWHM of the spots (px)"),
            "fwhm_radial_med" => (
                "fwhm_rad",
                Kind::Fixed(2),
                "median spot FWHM radial to the beam centre (px)",
            ),
            "fwhm_tangential_med" => (
                "fwhm_tan",
                Kind::Fixed(2),
                "median spot FWHM tangential to the beam centre (px)",
            ),
            "ellipticity_med" => (
                "ellip",
                Kind::Fixed(2),
                "median spot ellipticity, 1 − σ_minor/σ_major",
            ),
            "hfr_med" => (
                "hfr",
                Kind::Fixed(2),
                "median half-flux radius of the spots (px)",
            ),
            "background" => ("bg", Kind::Fixed(2), "mean counts per usable pixel"),
            "n_rings" => ("n", Kind::Int, "powder rings"),
            "ice_score" => (
                "ice",
                Kind::Fixed(2),
                "fraction of the strong ice lines on the detector with a ring",
            ),
            "beam_dx" => (
                "dx",
                Kind::Fixed(1),
                "beam-centre offset from rings, fast (px)",
            ),
            "beam_dy" => (
                "dy",
                Kind::Fixed(1),
                "beam-centre offset from rings, slow (px)",
            ),
            _ => return None,
        };
        Some(Col {
            header,
            kind,
            meaning,
        })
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
        // Keep columns narrow: very large values in scientific notation.
        if s.len() > 10 { format!("{v:.3e}") } else { s }
    }
}

/// Render `table` as a legend and a box table. With `select` (the expression and a flag
/// per row), a `sel` column marks the rows that pass.
pub fn render(table: &Table, select: Option<(&str, &[bool])>) -> String {
    let cols: Vec<Option<Col>> = table.names.iter().map(|n| Col::for_name(n)).collect();
    let mut grid = Grid::new();
    grid.load_style(UTF8_FULL_CONDENSED)
        .set_content_arrangement(ContentArrangement::Disabled);
    let mut header: Vec<&str> = table
        .names
        .iter()
        .zip(&cols)
        .map(|(n, c)| c.map_or(n.as_str(), |c| c.header))
        .collect();
    if select.is_some() {
        header.push("sel");
    }
    grid.set_header(header);
    for r in 0..table.n_rows() {
        let mut row: Vec<String> = table
            .columns
            .iter()
            .zip(&cols)
            .map(|(v, c)| match c {
                Some(c) => c.format(v[r]),
                None if v[r].is_nan() => "-".into(),
                None => format!("{}", v[r]),
            })
            .collect();
        if let Some((_, pass)) = select {
            row.push(if pass[r] { "✓" } else { "" }.into());
        }
        grid.add_row(row);
    }
    for c in grid.column_iter_mut() {
        c.set_cell_alignment(CellAlignment::Right);
    }
    let body = group_header(&grid.to_string(), &table.names);

    // The legend: headers right-aligned, then the meaning, and the column's name for
    // `select` where the header shortens it.
    let mut entries: Vec<(String, String)> = Vec::new();
    for (name, c) in table.names.iter().zip(&cols) {
        if let Some(c) = c {
            let mut m = c.meaning.to_string();
            if c.header != name {
                m += &format!(" [{name}]");
            }
            entries.push((c.header.into(), m));
        }
    }
    if let Some((expr, _)) = select {
        entries.push(("sel".into(), format!("✓ = passes '{expr}'")));
    }
    entries.push(("-".into(), "no value (no spots, or none measurable)".into()));
    let key_w = entries.iter().map(|(k, _)| width(k)).max().unwrap_or(0);
    let lines: Vec<String> = entries
        .iter()
        .map(|(k, m)| format!("{k:>key_w$}  {m}"))
        .collect();
    let legend_w = lines.iter().map(|l| width(l)).max().unwrap_or(0);
    let table_w = body.lines().next().map_or(0, width);
    let indent = " ".repeat(table_w.saturating_sub(legend_w));
    let mut out = String::new();
    for l in &lines {
        out += &format!("{indent}{l}\n");
    }
    out.push('\n');
    out += &body;
    out.push('\n');
    out
}

/// Column groups: a title over a run of adjacent columns.
const GROUPS: [(&str, &[&str]); 3] = [
    ("Strong", &["n_strong", "strong_fraction"]),
    (
        "Spot shape",
        &[
            "fwhm_med",
            "fwhm_radial_med",
            "fwhm_tangential_med",
            "ellipticity_med",
            "hfr_med",
        ],
    ),
    ("Rings", &["n_rings", "ice_score", "beam_dx", "beam_dy"]),
];

/// Add a row above the headers of the rendered table `body` (columns `names`) with a
/// title spanning each run of columns in one of [`GROUPS`]. The joins are solid: there
/// are no dotted tee characters. comfy-table has no spans, so
/// this redraws the top border from the column positions it rendered.
fn group_header(body: &str, names: &[String]) -> String {
    let lines: Vec<Vec<char>> = body.lines().map(|l| l.chars().collect()).collect();
    let [top, header, ..] = &lines[..] else {
        return body.into();
    };
    // Column boundaries in the top border (one more than the columns; `sel` is extra).
    let bounds: Vec<usize> = top
        .iter()
        .enumerate()
        .filter(|&(_, c)| matches!(c, '┌' | '┬' | '┐'))
        .map(|(i, _)| i)
        .collect();
    // Runs (first column, last column, title) of adjacent columns in a group.
    let mut runs: Vec<(usize, usize, &str)> = Vec::new();
    for (i, name) in names.iter().enumerate() {
        let Some((title, _)) = GROUPS.iter().find(|(_, m)| m.contains(&name.as_str())) else {
            continue;
        };
        match runs.last_mut() {
            Some((_, last, t)) if *last + 1 == i && t == title => *last = i,
            _ => runs.push((i, i, title)),
        }
    }
    // Skip runs whose title doesn't fit.
    runs.retain(|&(a, b, t)| width(t) + 2 < bounds[b + 1] - bounds[a]);
    if runs.is_empty() {
        return body.into();
    }
    let mut new_top = top.clone();
    let mut title_row: Vec<char> = header
        .iter()
        .enumerate()
        .map(|(i, &c)| if bounds.contains(&i) { c } else { ' ' })
        .collect();
    let mut rule = title_row.clone();
    for &(a, b, title) in &runs {
        let (left, right) = (bounds[a], bounds[b + 1]);
        for i in left + 1..right {
            let interior = bounds.contains(&i);
            if interior {
                new_top[i] = '─';
                title_row[i] = ' ';
            }
            rule[i] = if interior { '┬' } else { '─' };
        }
        rule[left] = '├';
        rule[right] = '┤';
        let span = right - left - 1;
        let start = left + 1 + (span - width(title)) / 2;
        for (k, c) in title.chars().enumerate() {
            title_row[start + k] = c;
        }
    }
    let mut out = String::new();
    for l in [&new_top, &title_row, &rule] {
        out.extend(l.iter());
        out.push('\n');
    }
    for l in &lines[1..] {
        out.extend(l.iter());
        out.push('\n');
    }
    out.pop();
    out
}

/// Display width in columns (every character here is one column wide).
fn width(s: &str) -> usize {
    s.chars().count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legend_and_table() {
        let table = Table {
            names: vec![
                "image".into(),
                "n_strong".into(),
                "strong_fraction".into(),
                "d_min".into(),
            ],
            columns: vec![
                vec![1.0, 12.0],
                vec![104.0, 0.0],
                vec![0.00123, 0.0],
                vec![2.345, f64::NAN],
            ],
        };
        let s = render(&table, Some(("d_min < 3", &[true, false])));
        let expected = "\
image  DIALS image number (1-based)
 n_px  strong pixels [n_strong]
    %  strong pixels, % of usable pixels [strong_fraction]
d_min  highest resolution among the spots (Å)
  sel  ✓ = passes 'd_min < 3'
    -  no value (no spots, or none measurable)

┌───────┬──────────────┬───────┬─────┐
│       ┆    Strong    ┆       ┆     │
│       ├──────┬───────┤       ┆     │
│ image ┆ n_px ┆     % ┆ d_min ┆ sel │
╞═══════╪══════╪═══════╪═══════╪═════╡
│     1 ┆  104 ┆ 0.123 ┆  2.35 ┆   ✓ │
│    12 ┆    0 ┆ 0.000 ┆     - ┆     │
└───────┴──────┴───────┴───────┴─────┘
";
        assert_eq!(s, expected);
    }

    #[test]
    fn legend_right_aligned_to_a_wide_table() {
        let table = Table {
            names: crate::COLUMNS.iter().map(|n| n.to_string()).collect(),
            columns: vec![vec![1.0]; crate::COLUMNS.len()],
        };
        let s = render(&table, None);
        let lines: Vec<&str> = s.lines().collect();
        let blank = lines.iter().position(|l| l.is_empty()).unwrap();
        let table_w = width(lines[blank + 1]);
        let legend_w = lines[..blank].iter().map(|l| width(l)).max().unwrap();
        assert_eq!(legend_w, table_w);
        assert!(lines[0].starts_with(' '), "{:?}", lines[0]);
    }

    #[test]
    fn group_header_spans_the_shape_columns() {
        let names = ["image", "fwhm_med", "ellipticity_med"];
        let table = Table {
            names: names.iter().map(|n| n.to_string()).collect(),
            columns: vec![vec![1.0]; names.len()],
        };
        let s = render(&table, None);
        let grid: Vec<&str> = s.lines().skip_while(|l| !l.starts_with('┌')).collect();
        let expected = [
            "┌───────┬──────────────┐",
            "│       ┆  Spot shape  │",
            "│       ├──────┬───────┤",
            "│ image ┆ fwhm ┆ ellip │",
            "╞═══════╪══════╪═══════╡",
            "│     1 ┆ 1.00 ┆  1.00 │",
            "└───────┴──────┴───────┘",
        ];
        assert_eq!(grid, expected, "\n{}", grid.join("\n"));
    }

    #[test]
    fn huge_values_go_scientific() {
        let c = Col::for_name("total_intensity").unwrap();
        assert_eq!(c.format(123456.0), "123456");
        assert_eq!(c.format(1.5e12), "1.500e12");
    }
}
