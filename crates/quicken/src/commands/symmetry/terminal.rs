//! Human-readable terminal output, kept separate from the JSON and HTML schemas.
use super::*;
use std::fmt::Write;

const RESET: &str = "\x1b[0m";
const GREEN: &str = "\x1b[32m";
const AMBER: &str = "\x1b[33m";
const GREY: &str = "\x1b[90m";
const CYAN: &str = "\x1b[36m";
const WHITE: &str = "\x1b[1;37m";

pub(super) fn print(summary: &str, color: clap::ColorChoice) -> Result<(), String> {
    use std::io::Write;
    let choice = match color {
        clap::ColorChoice::Always => anstream::ColorChoice::AlwaysAnsi,
        clap::ColorChoice::Never => anstream::ColorChoice::Never,
        clap::ColorChoice::Auto => anstream::ColorChoice::Auto,
    };
    anstream::AutoStream::new(std::io::stdout(), choice)
        .lock()
        .write_all(summary.as_bytes())
        .map_err(|e| format!("writing symmetry report: {e}"))
}

// Display thresholds only. The scores and group selection are unchanged.
fn ink(score: f64) -> &'static str {
    if score >= 0.75 {
        GREEN
    } else if score >= 0.25 {
        AMBER
    } else {
        GREY
    }
}

fn bar(score: f64, width: usize) -> String {
    let units = (score.clamp(0., 1.) * (8 * width) as f64).round() as usize;
    let mut plot = "█".repeat(units / 8);
    if !units.is_multiple_of(8) {
        plot.push([' ', '▏', '▎', '▍', '▌', '▋', '▊', '▉'][units % 8]);
    }
    format!("│{}{plot:width$}{RESET}│", ink(score))
}

fn number(row: &Value, key: &str) -> f64 {
    row[key].as_f64().unwrap_or_default()
}

fn label<'a>(symbols: &'a Value, hall: &'a str) -> &'a str {
    symbols["labels"][hall].as_str().unwrap_or(hall)
}

fn heading(out: &mut String, title: &str, width: usize) {
    let rule = "─".repeat(width.saturating_sub(title.chars().count() + 3));
    if !out.is_empty() {
        out.push('\n');
    }
    writeln!(out, "  {CYAN}{title} {rule}{RESET}").unwrap();
}

pub(super) fn render(
    report: &Value,
    settings: &[Setting],
    cells: &[[f64; 6]],
    check: bool,
    width: usize,
) -> String {
    let symbols: Value =
        serde_json::from_str(include_str!("symbols.json")).expect("generated group labels");
    let width = width.clamp(48, 96);
    let compact = width < 72;
    let w = width
        .saturating_sub(if compact { 43 } else { 56 })
        .clamp(5, 32);
    let mut out = String::new();
    let hall = report["space_group_hall_symbol"].as_str().unwrap();
    let groups = report["subgroup_scores"].as_array().unwrap();
    let top = &groups[0];
    let laue = label(&symbols, top["patterson_group"].as_str().unwrap());
    heading(&mut out, "Rotation symmetry", width);
    let sweeps = settings.len();
    write!(
        out,
        "  {sweeps} sweep{}",
        if sweeps == 1 { "" } else { "s" }
    )
    .unwrap();
    let d = number(report, "d_min");
    if d > 0. {
        writeln!(out, "   ·   analysis limit {d:.3} Å").unwrap();
    } else {
        writeln!(out, "   ·   full resolution range").unwrap();
    }
    writeln!(
        out,
        "  Unrelated pairs {}   CC {:.3}",
        report["n_unrelated_pairs"],
        number(report, "cc_unrelated_pairs")
    )
    .unwrap();
    writeln!(
        out,
        "  Expected CC {:.3}   σ(CC) ≈ {:.3} / √N",
        number(report, "cc_true"),
        number(report, "cc_sig_fac")
    )
    .unwrap();

    heading(&mut out, "Symmetry elements", width);
    let mut elements: Vec<_> = report["sym_op_scores"].as_array().unwrap().iter().collect();
    elements.sort_by(|a, b| number(b, "likelihood").total_cmp(&number(a, "likelihood")));
    let extra = if compact { "" } else { "    Z-CC     Pairs" };
    writeln!(out, "  {:16}  {:>6}{extra}  Likelihood", "Operator", "CC").unwrap();
    for row in elements {
        let op = row["operator"].as_str().unwrap();
        if row["n_ref"] == 0 {
            writeln!(out, "  {op:16}  no pairs").unwrap();
            continue;
        }
        write!(out, "  {op:16}  {:6.3}", number(row, "cc")).unwrap();
        if !compact {
            write!(
                out,
                "  {:6.2}  {:8}",
                number(row, "z_cc"),
                row["n_ref"].as_u64().unwrap()
            )
            .unwrap();
        }
        let p = number(row, "likelihood");
        writeln!(out, "  {} {:5.1}%", bar(p, w), p * 100.).unwrap();
    }

    heading(&mut out, "Laue groups", width);
    let detail = if compact {
        ""
    } else {
        "       Δ°  Reindex (sweep 1)"
    };
    writeln!(
        out,
        "    {:13} {:<span$}{detail}",
        "Group",
        "Likelihood",
        span = w + 9
    )
    .unwrap();
    for (i, g) in groups.iter().enumerate() {
        let name = label(&symbols, g["patterson_group"].as_str().unwrap());
        let p = number(g, "likelihood");
        write!(
            out,
            "  {} {name:13} {} {:5.1}%",
            if i == 0 { "\x1b[32m▶\x1b[0m" } else { " " },
            bar(p, w),
            p * 100.
        )
        .unwrap();
        if !compact {
            write!(
                out,
                "  {:7.3}  {}",
                number(g, "max_angular_difference"),
                if i == 0 {
                    format!("{CYAN}{}{RESET}", g["cb_op"].as_str().unwrap())
                } else {
                    g["cb_op"].as_str().unwrap().to_owned()
                }
            )
            .unwrap();
        }
        out.push('\n');
    }
    writeln!(
        out,
        "  Selected {GREEN}{laue}{RESET}   ·   confidence {:.3}",
        number(top, "confidence")
    )
    .unwrap();

    heading(&mut out, "Systematic absences", width);
    if let Some(axes) = report["screw_axes"].as_array() {
        writeln!(
            out,
            "  {:13} {:>7} {:>7}  Score",
            "Axis / repeat", "Present", "Absent"
        )
        .unwrap();
        for axis in axes {
            let names = axis["axes"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| ["a", "b", "c"][v.as_u64().unwrap() as usize])
                .collect::<Vec<_>>()
                .join(",");
            let title = format!("{names} / {}", axis["repeat"]);
            let present = axis["present"].as_u64().unwrap();
            let absent = axis["absent"].as_u64().unwrap();
            let p = number(axis, "score");
            write!(out, "  {title:13} {present:7} {absent:7}  ").unwrap();
            if present == 0 || absent == 0 {
                writeln!(out, "{AMBER}insufficient data{RESET}").unwrap();
            } else {
                writeln!(out, "{} {p:.3}", bar(p, w)).unwrap();
            }
        }
        writeln!(out, "\n    {:13} Score", "Space group").unwrap();
        for g in report["space_groups"].as_array().unwrap() {
            let h = g["hall"].as_str().unwrap();
            let p = number(g, "score");
            writeln!(
                out,
                "  {} {:13} {} {p:.3}",
                if h == hall { "\x1b[32m▶\x1b[0m" } else { " " },
                label(&symbols, h),
                bar(p, w)
            )
            .unwrap();
        }
        if let Some(mate) = symbols["mates"][hall].as_str() {
            writeln!(out, "  {AMBER}Equal score for enantiomorph {mate}{RESET}").unwrap();
        }
    } else if check {
        writeln!(out, "  No applicable screw-axis tests for {laue}").unwrap();
    } else {
        writeln!(out, "  Disabled by systematic_absences.check=False").unwrap();
    }

    heading(&mut out, "Result", width);
    writeln!(
        out,
        "  Space group {WHITE}{}{RESET}   ·   Hall {hall}",
        label(&symbols, hall)
    )
    .unwrap();
    for (i, (s, &[a, b, c, alpha, beta, gamma])) in settings.iter().zip(cells).enumerate() {
        writeln!(
            out,
            "  Sweep {}   →   {CYAN}{}{RESET}",
            i + 1,
            report::triplet(s.cb, false)
        )
        .unwrap();
        write!(out, "    {WHITE}{a:.3}  {b:.3}  {c:.3} Å").unwrap();
        out.push_str(if compact { "\n    " } else { "    " });
        writeln!(out, "{alpha:.2}°  {beta:.2}°  {gamma:.2}°{RESET}").unwrap();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bars_have_fixed_width_and_fractional_blocks() {
        assert_eq!(bar(0., 4), format!("│{GREY}    {RESET}│"));
        assert_eq!(bar(0.375, 4), format!("│{AMBER}█▌  {RESET}│"));
        assert_eq!(bar(1., 4), format!("│{GREEN}████{RESET}│"));
    }
}
