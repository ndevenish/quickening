//! `dials.merge`'s reports: the per-shell merging-statistics table and table 1
//! for the log, and `merged.json`'s statistics in DIALS' layout.
//!
//! Ported from DIALS 3.dev (`dials.report.analysis`: `table_1_stats`,
//! `format_statistics`, `make_merging_statistics_summary`; `dials.report.plots`:
//! `ResolutionPlotsAndStats.statistics_tables`; iotbx `dataset_statistics.as_dict`
//! with DIALS' `ExtendedDatasetStatistics` additions; `dials.algorithms.merging.
//! reporting.generate_json_data`), keeping their quirks where they show in the
//! output:
//!
//! - Table 1 drops a value whose first column is `None`, and turns a completeness
//!   of exactly 0 into `None` (`v * 100 if v else None`).
//! - The Wilson B row is there only for a non-zero B.
//! - In the per-shell table of `merged.json`, a σ-weighted CC is starred wherever
//!   its critical value is set (DIALS tests the critical value, not the CC against
//!   it), and in a centric group the R_split header lands before R_anom (DIALS
//!   inserts it at a fixed offset from the end).
//! - The plots, xtriage's analysis, the unit-cell and orientation plots of DIALS'
//!   JSON are not written: they feed the HTML report, which quicken does not make.
//!
//! Where quicken has no R factors (`merging.r_factors=False`) the tables show
//! `None` or leave them out; DIALS always has them.

use serde_json::{Map, Value, json};

use super::statistics::{Binned, DatasetStatistics, MergingStats};

/// Python's `"%.{prec}f" % v`.
pub fn py_f(v: f64, prec: usize) -> String {
    if v.is_nan() {
        "nan".into()
    } else if v.is_infinite() {
        if v > 0.0 { "inf".into() } else { "-inf".into() }
    } else {
        format!("{v:.prec$}")
    }
}

/// A `%`-format of table 1: `[ ]%{width}.{prec}f` or `%{width}d`.
#[derive(Debug, Clone, Copy)]
struct Fmt {
    space: bool,
    width: usize,
    /// `None`: `d`.
    prec: Option<usize>,
}

impl Fmt {
    const fn f(space: bool, width: usize, prec: usize) -> Self {
        Fmt {
            space,
            width,
            prec: Some(prec),
        }
    }

    fn apply(self, v: f64, strip: bool) -> String {
        let body = match self.prec {
            Some(p) => py_f(v, p),
            None => format!("{}", v.trunc() as i64),
        };
        let space = if self.space && !strip { " " } else { "" };
        format!("{space}{body:>width$}", width = self.width)
    }

    /// The width `f % 0` has.
    fn blank(self, strip: bool) -> String {
        " ".repeat(self.apply(0.0, strip).chars().count())
    }
}

/// `dials.report.analysis.formats`: table 1's rows, in order.
const FORMATS: [(&str, Fmt); 26] = [
    ("High resolution limit", Fmt::f(true, 7, 2)),
    ("Low resolution limit", Fmt::f(true, 7, 2)),
    ("Completeness", Fmt::f(false, 7, 1)),
    ("Multiplicity", Fmt::f(false, 7, 1)),
    ("I/sigma", Fmt::f(false, 7, 1)),
    ("Rmerge(I)", Fmt::f(false, 7, 3)),
    ("Rmerge(I+/-)", Fmt::f(false, 7, 3)),
    ("Rmeas(I)", Fmt::f(false, 7, 3)),
    ("Rmeas(I+/-)", Fmt::f(false, 7, 3)),
    ("Rpim(I)", Fmt::f(false, 7, 3)),
    ("Rpim(I+/-)", Fmt::f(false, 7, 3)),
    ("Rsplit(I)", Fmt::f(false, 7, 3)),
    ("Rsplit(I) (σ-weighted)", Fmt::f(false, 7, 3)),
    ("CC half", Fmt::f(false, 7, 3)),
    ("CC half (σ-weighted)", Fmt::f(false, 7, 3)),
    ("Wilson B factor", Fmt::f(false, 7, 3)),
    ("Partial bias", Fmt::f(false, 7, 3)),
    ("Anomalous completeness", Fmt::f(false, 7, 1)),
    ("Anomalous multiplicity", Fmt::f(false, 7, 1)),
    ("Anomalous correlation", Fmt::f(false, 7, 3)),
    ("Anomalous correlation (σ-weighted)", Fmt::f(false, 7, 3)),
    ("Anomalous slope", Fmt::f(false, 7, 3)),
    ("dF/F", Fmt::f(false, 7, 3)),
    ("dI/s(dI)", Fmt::f(false, 7, 3)),
    (
        "Total observations",
        Fmt {
            space: false,
            width: 7,
            prec: None,
        },
    ),
    (
        "Total unique",
        Fmt {
            space: false,
            width: 7,
            prec: None,
        },
    ),
];

/// Table 1's values by row name: one value (a single overall figure), or
/// three (overall, low, high) or four (suggested, low, high, overall).
pub type Table1 = Vec<(&'static str, Vec<Option<f64>>)>;

fn set(stats: &mut Table1, key: &'static str, values: Vec<Option<f64>>) {
    match stats.iter_mut().find(|(k, _)| *k == key) {
        Some((_, v)) => *v = values,
        None => stats.push((key, values)),
    }
}

type Get = fn(&MergingStats) -> Option<f64>;
type GetBinned = fn(&DatasetStatistics) -> Option<&Binned>;

/// `table_1_stats`: from the full statistics `r` (normal and anomalous), the
/// cut statistics `s` where there is a suggested limit, and the Wilson B.
pub fn table_1_stats(
    r: &DatasetStatistics,
    r_anom: Option<&DatasetStatistics>,
    s: Option<&DatasetStatistics>,
    s_anom: Option<&DatasetStatistics>,
    wilson_b: Option<f64>,
) -> Table1 {
    let four = s.is_some();
    let mut stats = Table1::new();
    let key_to_var: [(&'static str, Get, bool); 11] = [
        ("I/sigma", |m| Some(m.i_over_sigma_mean), false),
        ("Completeness", |m| Some(m.completeness), true),
        ("Low resolution limit", |m| Some(m.d_max), false),
        ("Multiplicity", |m| Some(m.mean_redundancy), false),
        ("Rmerge(I)", |m| m.r_merge, false),
        ("Rmeas(I)", |m| m.r_meas, false),
        ("High resolution limit", |m| Some(m.d_min), false),
        ("Total observations", |m| Some(m.n_obs as f64), false),
        ("Rpim(I)", |m| m.r_pim, false),
        ("CC half", |m| Some(m.cc_one_half), false),
        ("Total unique", |m| Some(m.n_uniq as f64), false),
    ];
    let anom_key_to_var: [(&'static str, Get, bool); 6] = [
        ("Rmerge(I+/-)", |m| m.r_merge, false),
        ("Rpim(I+/-)", |m| m.r_pim, false),
        ("Rmeas(I+/-)", |m| m.r_meas, false),
        ("Anomalous completeness", |m| m.anom_completeness, true),
        ("Anomalous correlation", |m| Some(m.cc_anom), false),
        ("Anomalous multiplicity", |m| Some(m.mean_redundancy), false),
    ];
    let generate = |stats: &mut Table1,
                    keys: &[(&'static str, Get, bool)],
                    r: Option<&DatasetStatistics>,
                    s: Option<&DatasetStatistics>| {
        for &(key, get, completeness) in keys {
            let pick = |d: Option<&DatasetStatistics>, which: usize| {
                d.and_then(|d| match which {
                    0 => get(&d.overall),
                    1 => get(&d.bins[0]),
                    _ => get(d.bins.last().expect("bins")),
                })
            };
            let mut values = if four {
                vec![pick(s, 0), pick(s, 1), pick(s, 2), pick(r, 0)]
            } else {
                vec![pick(r, 0), pick(r, 1), pick(r, 2)]
            };
            if completeness {
                for v in &mut values {
                    *v = v.filter(|x| *x != 0.0).map(|x| x * 100.0);
                }
            }
            if values[0].is_some() {
                set(stats, key, values);
            }
        }
    };
    generate(&mut stats, &key_to_var, Some(r), s);
    if r.r_split.is_some() {
        let extra: [(&'static str, GetBinned); 4] = [
            ("Rsplit(I)", |d| d.r_split.as_ref()),
            ("Rsplit(I) (σ-weighted)", |d| d.weighted_r_split.as_ref()),
            ("CC half (σ-weighted)", |d| d.weighted_cc_data.as_ref()),
            ("Anomalous correlation (σ-weighted)", |d| {
                d.weighted_cc_anom_data.as_ref()
            }),
        ];
        for (key, get) in extra {
            let overall = |d: &DatasetStatistics| get(d).and_then(|b| b.value);
            let binned = |d: &DatasetStatistics, first: bool| {
                get(d).and_then(|b| {
                    if first {
                        *b.value_binned.first()?
                    } else {
                        *b.value_binned.last()?
                    }
                })
            };
            let values = match s {
                Some(s) => vec![overall(s), binned(s, true), binned(s, false), overall(r)],
                None => vec![overall(r), binned(r, true), binned(r, false)],
            };
            if values[0].is_some() {
                set(&mut stats, key, values);
            }
        }
    }
    if let Some(b) = wilson_b.filter(|b| *b != 0.0) {
        set(&mut stats, "Wilson B factor", vec![Some(b)]);
    }
    if let Some(a) = r_anom {
        let anomalous_rows = |stats: &mut Table1, d: &DatasetStatistics| {
            if let Some(p) = d.overall.anom_probability_plot_expected_delta {
                set(stats, "Anomalous slope", vec![p.slope]);
            }
            set(stats, "dF/F", vec![d.overall.anom_signal]);
            set(
                stats,
                "dI/s(dI)",
                vec![d.overall.delta_i_mean_over_sig_delta_i_mean],
            );
        };
        anomalous_rows(&mut stats, a);
        if let Some(sa) = s_anom {
            anomalous_rows(&mut stats, sa);
        }
        generate(&mut stats, &anom_key_to_var, Some(a), s_anom);
    }
    stats
}

/// `format_statistics`: the table-1 text, a header line and one line per row.
pub fn format_statistics(stats: &Table1) -> String {
    let columns = stats
        .iter()
        .find(|(k, _)| *k == "Completeness")
        .map_or(3, |(_, v)| v.len());
    let mut result = " ".repeat(44);
    match columns {
        3 => result.push_str(" Overall    Low     High"),
        4 => result.push_str("Suggested   Low    High  Overall"),
        _ => {}
    }
    result.push('\n');
    for (key, fmt) in FORMATS {
        let Some((_, row)) = stats.iter().find(|(k, _)| *k == key) else {
            continue;
        };
        let mut row = row.clone();
        if columns == 4 && row.len() == 1 {
            row.extend([None; 3]);
        }
        let formatted: Vec<String> = row
            .iter()
            .enumerate()
            .map(|(i, v)| match v {
                Some(v) => fmt.apply(*v, i > 0),
                None => fmt.blank(i > 0),
            })
            .collect();
        result.push_str(&format!("{key:<44}{}\n", formatted.join(" ")));
    }
    result
}

/// `table_1_summary`: the heading and table 1.
pub fn table_1_summary(stats: &Table1) -> String {
    format!(
        "\n            -------------Summary of merging statistics--------------           \n\n{}",
        format_statistics(stats)
    )
}

/// libtbx's `format_value(fmt, value)`: `None` right-aligned in the width of
/// `fmt % 0`.
fn format_value(v: Option<f64>, width: usize, prec: usize) -> String {
    match v {
        Some(v) => format!("{:>width$}", space_flag(v, prec)),
        None => format!("{:>width$}", "None"),
    }
}

/// `"% .{prec}f"`: a space in place of a plus sign.
fn space_flag(v: f64, prec: usize) -> String {
    let s = py_f(v, prec);
    if s.starts_with('-') {
        s
    } else {
        format!(" {s}")
    }
}

/// iotbx `merging_stats.format()`, split into its whitespace-separated words,
/// as DIALS' summary does.
fn format_words(m: &MergingStats) -> Vec<String> {
    let line = format!(
        "{:6} {:6} {:6} {:6}   {:5} {:6}  {:8}  {:6}  {}  {}  {}  {}  {:>5}{}  {:>5}{}",
        py_f(m.d_max, 2),
        py_f(m.d_min, 2),
        m.n_obs,
        m.n_uniq,
        py_f(m.mean_redundancy, 2),
        py_f(m.completeness * 100.0, 2),
        py_f(m.i_mean, 1),
        py_f(m.i_over_sigma_mean, 1),
        format_value(m.r_merge, 7, 3),
        format_value(m.r_meas, 7, 3),
        format_value(m.r_pim, 7, 3),
        m.r_anom
            .map_or(String::new(), |v| format_value(Some(v), 7, 3)),
        space_flag(m.cc_one_half, 3),
        if m.cc_one_half_significance == Some(true) {
            "*"
        } else {
            ""
        },
        space_flag(m.cc_anom, 3),
        if m.cc_anom_significance == Some(true) {
            "*"
        } else {
            ""
        },
    );
    line.split_whitespace().map(str::to_string).collect()
}

/// `make_merging_statistics_summary`: the per-shell table of the log.
pub fn merging_statistics_summary(d: &DatasetStatistics) -> String {
    let mut names: Vec<&str> = vec![
        "d_max", "d_min", "#obs", "#uniq", "mult.", "%comp", "<I>", "<I/sI>", "r_mrg", "r_meas",
        "r_pim", "r_anom", "cc1/2", "cc_ano",
    ];
    let r_split: Option<Vec<Option<f64>>> = d.r_split.as_ref().map(|b| {
        let mut v = b.value_binned.clone();
        v.push(b.value);
        v
    });
    if r_split.is_some() {
        names.insert(names.len() - 2, "r_splt");
    }
    let n_headers = names.len();
    let mut cols: Vec<Vec<String>> = vec![Vec::new(); n_headers];
    for (i, stats) in d.bins.iter().chain(std::iter::once(&d.overall)).enumerate() {
        let mut txt = format_words(stats);
        if let Some(r) = &r_split {
            let at = txt.len() - 2;
            txt.insert(at, r[i].map_or("None".into(), |v| py_f(v, 3)));
            if txt.len() < n_headers {
                let at = txt.len() - 3;
                txt.insert(at, "0.000".into());
            }
        } else if txt.len() < n_headers {
            let at = txt.len() - 2;
            txt.insert(at, "0.000".into());
        }
        for (j, t) in txt.into_iter().enumerate().take(n_headers) {
            cols[j].push(t);
        }
    }
    let width = |s: &str| s.chars().count();
    let mut max_lengths: Vec<usize> = cols
        .iter()
        .map(|c| c.iter().map(|s| width(s)).max().unwrap_or(0))
        .collect();
    let has_asterisk: Vec<bool> = cols
        .iter()
        .map(|c| c.iter().any(|v| v.contains('*')))
        .collect();
    let min_separator = 2;
    let mut header = String::new();
    for (i, name) in names.iter().enumerate() {
        let w = max_lengths[i].max(width(name));
        max_lengths[i] = w;
        if has_asterisk[i] {
            header.push_str(&format!("{name:>width$} ", width = w + min_separator - 1));
        } else {
            header.push_str(&format!("{name:>width$}", width = w + min_separator));
        }
    }
    let mut rows = vec![String::new(); d.bins.len() + 1];
    for (j, col) in cols.iter().enumerate() {
        for (i, value) in col.iter().enumerate() {
            let ml = max_lengths[j];
            if has_asterisk[j] {
                if value.contains('*') {
                    rows[i].push_str(&format!("{value:>width$}", width = ml + min_separator));
                } else {
                    rows[i].push_str(&format!("{value:>width$} ", width = ml + min_separator - 1));
                }
            } else {
                rows[i].push_str(&format!("{value:>width$}", width = ml + min_separator));
            }
        }
    }
    rows.insert(0, header);
    format!(
        "\n            ----------Merging statistics by resolution bin----------           \n\n{}\n\n",
        rows.join("\n")
    )
}

/// The resolution-limit line DIALS logs before table 1 when it has cut
/// statistics.
pub fn suggested_limit_line(cut: &DatasetStatistics) -> String {
    format!(
        "\nResolution limit suggested from CC½ fit (limit CC½=0.3): {}\n",
        py_f(cut.bins.last().expect("bins").d_min, 2)
    )
}

/// iotbx `merging_stats.as_dict()`.
fn stats_dict(m: &MergingStats) -> Map<String, Value> {
    let plot = |p: &Option<super::statistics::ProbabilityPlot>| {
        p.map_or(Value::Null, |p| {
            json!({
                "slope": p.slope,
                "intercept": p.intercept,
                "n_pairs": p.n_pairs,
                "expected_delta": p.expected_delta,
            })
        })
    };
    let mut d = Map::new();
    let mut put = |k: &str, v: Value| {
        d.insert(k.into(), v);
    };
    put("d_star_sq_min", json!(1.0 / (m.d_min * m.d_min)));
    put("d_star_sq_max", json!(1.0 / (m.d_max * m.d_max)));
    put("n_obs", json!(m.n_obs));
    put("n_uniq", json!(m.n_uniq));
    put("multiplicity", json!(m.mean_redundancy));
    put("completeness", json!(m.completeness * 100.0));
    put("i_mean", json!(m.i_mean));
    put("i_over_sigma_mean", json!(m.i_over_sigma_mean));
    put("r_merge", json!(m.r_merge));
    put("r_meas", json!(m.r_meas));
    put("r_pim", json!(m.r_pim));
    put("r_anom", json!(m.r_anom));
    put("cc_one_half", json!(m.cc_one_half));
    put(
        "cc_one_half_significance",
        json!(m.cc_one_half_significance),
    );
    put(
        "cc_one_half_critical_value",
        json!(m.cc_one_half_critical_value),
    );
    put("cc_anom", json!(m.cc_anom));
    put("anom_completeness", json!(m.anom_completeness));
    put("anom_signal", json!(m.anom_signal));
    put(
        "anom_probability_plot_all_data",
        plot(&m.anom_probability_plot_all_data),
    );
    put(
        "anom_probability_plot_expected_delta",
        plot(&m.anom_probability_plot_expected_delta),
    );
    put(
        "delta_i_mean_over_sig_delta_i_mean",
        json!(m.delta_i_mean_over_sig_delta_i_mean),
    );
    d
}

/// `dataset_statistics.as_dict()` with `ExtendedDatasetStatistics`' R_split:
/// each per-shell value as a list over the shells, then `overall`.
pub fn as_dict(d: &DatasetStatistics) -> Value {
    let mut out = Map::new();
    for b in &d.bins {
        for (k, v) in stats_dict(b) {
            match out.entry(k).or_insert_with(|| Value::Array(Vec::new())) {
                Value::Array(a) => a.push(v),
                _ => unreachable!("per-shell values are lists"),
            }
        }
    }
    let mut overall = stats_dict(&d.overall);
    if let Some(r) = &d.r_split {
        overall.insert("r_split".into(), json!(r.value));
    }
    out.insert("overall".into(), Value::Object(overall));
    if let Some(r) = &d.r_split {
        out.insert("r_split".into(), json!(r.value_binned));
    }
    Value::Object(out)
}

fn range(m: &MergingStats) -> String {
    format!("{} - {}", py_f(m.d_max, 2), py_f(m.d_min, 2))
}

fn opt_f(v: Option<f64>, prec: usize) -> String {
    v.map_or("None".into(), |v| py_f(v, prec))
}

/// `ResolutionPlotsAndStats.statistics_tables()`.
pub fn scaling_tables(
    d: &DatasetStatistics,
    anom: Option<&DatasetStatistics>,
    centric: bool,
) -> Value {
    let stats = [&d.overall, &d.bins[0], d.bins.last().expect("bins")];
    let strong = |s: &str| format!("<strong>{s}</strong>");
    let row = |label: &str, f: &dyn Fn(&MergingStats) -> String| {
        let mut r = vec![json!(strong(label))];
        r.extend(stats.iter().map(|s| json!(f(s))));
        Value::Array(r)
    };
    let mut overall = vec![
        json!(["", "Overall", "Low resolution", "High resolution"]),
        row("Resolution (Å)", &range),
        row("Observations", &|s| s.n_obs.to_string()),
        row("Unique reflections", &|s| s.n_uniq.to_string()),
        row("Multiplicity", &|s| py_f(s.mean_redundancy, 1)),
        row("Completeness", &|s| {
            format!("{}%", py_f(s.completeness * 100.0, 2))
        }),
        row("Mean I/σ(I)", &|s| py_f(s.i_over_sigma_mean, 1)),
        row("R<sub>merge</sub>", &|s| opt_f(s.r_merge, 3)),
        row("R<sub>meas</sub>", &|s| opt_f(s.r_meas, 3)),
        row("R<sub>pim</sub>", &|s| opt_f(s.r_pim, 3)),
    ];
    if let Some(r) = &d.r_split {
        let v = [
            r.value,
            r.value_binned.first().copied().flatten(),
            r.value_binned.last().copied().flatten(),
        ];
        let mut row = vec![json!(strong("R<sub>split</sub>"))];
        row.extend(v.iter().map(|x| json!(opt_f(*x, 3))));
        overall.push(Value::Array(row));
    }
    overall.push(row("CC<sub>½</sub>", &|s| py_f(s.cc_one_half, 3)));

    let mut headers: Vec<&str> = vec![
        "Resolution (Å)",
        "N(obs)",
        "N(unique)",
        "Multiplicity",
        "Completeness",
        "Mean I",
        "Mean I/σ(I)",
        "R<sub>merge</sub>",
        "R<sub>meas</sub>",
        "R<sub>pim</sub>",
        "R<sub>anom</sub>",
        "CC<sub>½</sub>",
    ];
    if !centric {
        headers.push("CC<sub>ano</sub>");
    }
    let mut weighted_cc = None;
    let mut weighted_cc_anom = None;
    if d.r_split.is_some() {
        headers.insert(headers.len() - 2, "R<sub>split</sub>");
        weighted_cc = d.weighted_cc_data.as_ref();
        headers.push("CC<sub>½</sub>(σ-w)");
        if !centric {
            headers.push("CC<sub>ano</sub>(σ-w)");
            weighted_cc_anom = d.weighted_cc_anom_data.as_ref();
        }
    }
    let safe = |v: Option<f64>| v.map_or(String::new(), |v| py_f(v, 3));
    let star = |b: bool| if b { "*" } else { "" };
    let weighted = |w: &Binned, i: usize| {
        let critical = w.critical_values();
        format!(
            "{}{}",
            py_f(w.value_binned[i].filter(|v| *v != 0.0).unwrap_or(0.0), 3),
            star(critical[i].is_some_and(|c| c != 0.0))
        )
    };
    let mut binned = vec![json!(headers)];
    for (i, b) in d.bins.iter().enumerate() {
        let mut row: Vec<Value> = vec![
            json!(range(b)),
            json!(b.n_obs),
            json!(b.n_uniq),
            json!(py_f(b.mean_redundancy, 2)),
            json!(py_f(100.0 * b.completeness, 2)),
            json!(py_f(b.i_mean, 1)),
            json!(py_f(b.i_over_sigma_mean, 1)),
            json!(safe(b.r_merge)),
            json!(safe(b.r_meas)),
            json!(safe(b.r_pim)),
            json!(safe(b.r_anom)),
        ];
        if let Some(r) = &d.r_split {
            row.push(json!(opt_f(r.value_binned[i], 3)));
        }
        row.push(json!(format!(
            "{}{}",
            py_f(b.cc_one_half, 3),
            star(b.cc_one_half_significance == Some(true))
        )));
        if !centric {
            row.push(json!(format!(
                "{}{}",
                py_f(b.cc_anom, 3),
                star(b.cc_anom_significance == Some(true))
            )));
        }
        if let Some(w) = weighted_cc {
            row.push(json!(weighted(w, i)));
        }
        if let Some(w) = weighted_cc_anom {
            row.push(json!(weighted(w, i)));
        }
        binned.push(Value::Array(row));
    }

    let o = &d.overall;
    let h = d.bins.last().expect("bins");
    let pair = |a: String, b: String| format!("{a} ({b})");
    let mut summary = Map::new();
    summary.insert(
        "Resolution range (Å)".into(),
        json!(pair(range(o), range(h))),
    );
    summary.insert(
        "Completeness (%)".into(),
        json!(pair(
            py_f(o.completeness * 100.0, 2),
            py_f(h.completeness * 100.0, 2)
        )),
    );
    summary.insert(
        "Multiplicity".into(),
        json!(pair(py_f(o.mean_redundancy, 2), py_f(h.mean_redundancy, 2))),
    );
    summary.insert(
        "CC-half".into(),
        json!(pair(py_f(o.cc_one_half, 4), py_f(h.cc_one_half, 4))),
    );
    summary.insert(
        "I/sigma".into(),
        json!(pair(
            py_f(o.i_over_sigma_mean, 2),
            py_f(h.i_over_sigma_mean, 2)
        )),
    );
    summary.insert(
        "Rmerge(I)".into(),
        json!(pair(opt_f(o.r_merge, 4), opt_f(h.r_merge, 4))),
    );
    match anom {
        Some(a) => {
            let (oa, ha) = (&a.overall, a.bins.last().expect("bins"));
            summary.insert(
                "Anomalous completeness (%)".into(),
                json!(pair(
                    opt_f(oa.anom_completeness.map(|c| c * 100.0), 2),
                    opt_f(ha.anom_completeness.map(|c| c * 100.0), 2)
                )),
            );
            summary.insert(
                "Anomalous multiplicity".into(),
                json!(pair(
                    py_f(oa.mean_redundancy, 2),
                    py_f(ha.mean_redundancy, 2)
                )),
            );
        }
        None => {
            summary.insert("Anomalous completeness (%)".into(), json!("-"));
            summary.insert("Anomalous multiplicity".into(), json!("-"));
        }
    }
    json!({
        "overall": overall,
        "resolution_binned": binned,
        "cc_half_significance_level": 0.01,
        "overall_summary_data": summary,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_formats() {
        assert_eq!(py_f(2.675, 2), "2.67"); // 2.67499999…
        assert_eq!(py_f(0.125, 2), "0.12"); // a tie: to even, as Python
        assert_eq!(py_f(-0.0001, 3), "-0.000");
        assert_eq!(py_f(f64::NAN, 1), "nan");
        assert_eq!(Fmt::f(true, 7, 2).apply(3.558, false), "    3.56");
        assert_eq!(Fmt::f(true, 7, 2).apply(3.558, true), "   3.56");
        assert_eq!(FORMATS[24].1.apply(285299.0, false), " 285299");
        assert_eq!(Fmt::f(false, 7, 3).blank(false), "       ");
        assert_eq!(format_value(None, 7, 3), "   None");
        assert_eq!(space_flag(0.289, 3), " 0.289");
    }

    #[test]
    fn table_1_layout() {
        let mut t: Table1 = vec![
            (
                "High resolution limit",
                vec![Some(3.56), Some(9.65), Some(3.56), Some(1.44)],
            ),
            (
                "Completeness",
                vec![Some(92.2), Some(99.8), Some(89.1), Some(54.9)],
            ),
            ("Wilson B factor", vec![Some(5.434)]),
            (
                "Total unique",
                vec![Some(16116.0), Some(867.0), Some(798.0), Some(143552.0)],
            ),
        ];
        let text = format_statistics(&t);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(
            lines[0],
            "                                            Suggested   Low    High  Overall"
        );
        assert_eq!(
            lines[1],
            "High resolution limit                           3.56    9.65    3.56    1.44"
        );
        assert_eq!(
            lines[2],
            "Completeness                                   92.2    99.8    89.1    54.9"
        );
        assert_eq!(
            lines[3],
            "Wilson B factor                               5.434                        "
        );
        assert_eq!(
            lines[4],
            "Total unique                                  16116     867     798  143552"
        );
        t.retain(|(k, _)| *k != "Completeness");
        assert!(
            format_statistics(&t)
                .starts_with(&format!("{} Overall    Low     High\n", " ".repeat(44)))
        );
    }
}
