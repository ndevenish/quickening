//! Frame lists: selected DIALS image numbers (1-based) written as inclusive ranges, one
//! per line (`12`, `15-20`).

use std::fmt::Write;

/// Format sorted, de-duplicated image numbers as ranges.
pub fn format_ranges(images: &[u32]) -> String {
    let mut out = String::new();
    let mut i = 0;
    while i < images.len() {
        let start = images[i];
        let mut end = start;
        while i + 1 < images.len() && images[i + 1] == end + 1 {
            i += 1;
            end = images[i];
        }
        if start == end {
            writeln!(out, "{start}").unwrap();
        } else {
            writeln!(out, "{start}-{end}").unwrap();
        }
        i += 1;
    }
    out
}

/// Several files' frame lists: for each file with images, a line with its name and a
/// colon, then its ranges as [`format_ranges`].
pub fn format_file_ranges(files: &[(String, Vec<u32>)]) -> String {
    let mut out = String::new();
    for (name, images) in files.iter().filter(|(_, i)| !i.is_empty()) {
        writeln!(out, "{name}:").unwrap();
        out += &format_ranges(images);
    }
    out
}

/// Parse a frame list written by [`format_ranges`] (blank lines and `#` comments allowed).
pub fn parse_ranges(text: &str) -> Result<Vec<u32>, String> {
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let bad = || format!("line {}: expected N or N-M, got {line:?}", n + 1);
        let (a, b) = match line.split_once('-') {
            Some((a, b)) => (a.trim(), b.trim()),
            None => (line, line),
        };
        let (a, b): (u32, u32) = (a.parse().map_err(|_| bad())?, b.parse().map_err(|_| bad())?);
        if b < a {
            return Err(bad());
        }
        out.extend(a..=b);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges() {
        let v = [1, 2, 3, 5, 7, 8, 100];
        let s = format_ranges(&v);
        assert_eq!(s, "1-3\n5\n7-8\n100\n");
        assert_eq!(parse_ranges(&s).unwrap(), v);
        assert_eq!(format_ranges(&[]), "");
        assert!(parse_ranges("3-1").is_err());
        assert_eq!(parse_ranges("# c\n\n4 - 5\n").unwrap(), [4, 5]);
        let files = [
            ("a.nxs".to_string(), vec![1, 2, 4]),
            ("b.nxs".to_string(), vec![]),
            ("c.nxs".to_string(), vec![9]),
        ];
        assert_eq!(format_file_ranges(&files), "a.nxs:\n1-2\n4\nc.nxs:\n9\n");
    }
}
