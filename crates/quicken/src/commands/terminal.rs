//! Shared terminal styling and stdout colour policy.
use std::fmt::Write;
pub(super) const RESET: &str = "\x1b[0m";
pub(super) const GREEN: &str = "\x1b[32m";
pub(super) const AMBER: &str = "\x1b[33m";
pub(super) const GREY: &str = "\x1b[90m";
pub(super) const CYAN: &str = "\x1b[36m";
pub(super) const BOLD: &str = "\x1b[1m";
pub(super) const WHITE: &str = "\x1b[1;37m";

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
        .map_err(|e| format!("writing terminal report: {e}"))
}

pub(super) fn heading(out: &mut String, title: &str, width: usize) {
    let rule = "─".repeat(width.saturating_sub(title.chars().count() + 3));
    if !out.is_empty() {
        out.push('\n');
    }
    writeln!(out, "  {CYAN}{title} {rule}{RESET}").unwrap();
}
