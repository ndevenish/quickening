//! `.expt` history entries: `<ISO-8601 UTC>Z|<program>|v<version>`.

use std::time::{SystemTime, UNIX_EPOCH};

/// Format seconds since the Unix epoch as `YYYY-MM-DDTHH:MM:SSZ`.
pub fn iso8601(secs: i64) -> String {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

/// A history entry for `program` at `version` (without the `v`), now.
pub fn entry(program: &str, version: &str) -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    format!("{}|{program}|v{version}", iso8601(now))
}

/// Append an entry for `program` (e.g. `quicken.find_spots`) at `version`.
pub fn append(history: &mut Vec<String>, program: &str, version: &str) {
    history.push(entry(program, version));
}

/// A history entry for `program` at `version` (without the `v`) with comma-joined
/// flags, e.g. `...|quicken.scale|v0.1.0|scaled`.
///
/// Flags are omitted (not left as an empty trailing `|`) when the list is empty.
pub fn entry_with_flags(program: &str, version: &str, flags: &[&str]) -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    if flags.is_empty() {
        format!("{}|{program}|v{version}", iso8601(now))
    } else {
        format!("{}|{program}|v{version}|{}", iso8601(now), flags.join(","))
    }
}

/// Append an entry for `program` (e.g. `quicken.scale`) at `version` with flags.
pub fn append_with_flags(history: &mut Vec<String>, program: &str, version: &str, flags: &[&str]) {
    history.push(entry_with_flags(program, version, flags));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry_with_flags_appends_comma_joined_flags() {
        let line = entry_with_flags("quicken.scale", "0.1.0", &["scaled"]);
        assert!(line.ends_with("|quicken.scale|v0.1.0|scaled"), "{line}");
        let line = entry_with_flags("quicken.scale", "0.1.0", &[]);
        assert!(line.ends_with("|quicken.scale|v0.1.0"), "{line}");
        let line = entry_with_flags("quicken.scale", "0.1.0", &["a", "b"]);
        assert!(line.ends_with("|quicken.scale|v0.1.0|a,b"), "{line}");
    }

    #[test]
    fn dates() {
        assert_eq!(iso8601(0), "1970-01-01T00:00:00Z");
        assert_eq!(iso8601(1_795_708_224), "2026-11-26T15:50:24Z");
        assert_eq!(iso8601(951_782_400), "2000-02-29T00:00:00Z");
    }
}
