//! Fuzzy subcommand resolution (PLAN §5).
//!
//! Rewrites the user's subcommand word (`fs`, `dials.find_spots`, `imp`) to a canonical
//! name before clap sees it. Rules, applied in order, stopping at the first rule with
//! any match:
//!
//! 1. Normalise: strip a leading `dials.`, treat `-`, `_` and `.` as equivalent.
//! 2. Exact match on a canonical name or alias.
//! 3. Word initials (`fs` → `find_spots`), for names of two or more words. Each word may
//!    contribute a prefix rather than only its initial (`ssxi` → `ssx_index`).
//! 4. Unique prefix (`imp` → `import`).
//! 5. Unique per-word prefix (`fi_sp` → `find_spots`).
//! 6. Typo: a unique name or alias at edit distance 1 (one character inserted, deleted,
//!    replaced, or two adjacent ones swapped: `scren` → `screen`), for inputs of at least
//!    [`MIN_TYPO_LEN`] characters. The caller reports the correction ([`resolve_typo`]).
//! 7. More than one candidate is an error listing them; no candidate is an error naming the
//!    closest names by edit distance. Nothing is guessed silently.
//!
//! This module has no quicken-specific dependencies, so it can move into a shared crate
//! (docs/phil.md §1).

use std::fmt;

/// One registered subcommand: its canonical name and any aliases.
#[derive(Debug, Clone, Copy)]
pub struct CommandName {
    pub name: &'static str,
    pub aliases: &'static [&'static str],
}

/// Why a subcommand word could not be resolved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolveError {
    /// More than one command matched at the first rule that matched anything.
    Ambiguous {
        input: String,
        candidates: Vec<&'static str>,
    },
    /// Nothing matched. `suggestions` are the closest names by edit distance.
    NoMatch {
        input: String,
        suggestions: Vec<&'static str>,
    },
}

impl fmt::Display for ResolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ResolveError::Ambiguous { input, candidates } => write!(
                f,
                "subcommand '{input}' is ambiguous; it could mean: {}",
                candidates.join(", ")
            ),
            ResolveError::NoMatch { input, suggestions } => {
                write!(f, "unknown subcommand '{input}'")?;
                if !suggestions.is_empty() {
                    write!(f, "; did you mean: {}?", suggestions.join(", "))?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for ResolveError {}

/// Normalise a command word: drop a leading `dials.`, lowercase, and map `-`/`.` to `_`.
pub fn normalise(input: &str) -> String {
    let lower = input.to_ascii_lowercase();
    let stripped = lower.strip_prefix("dials.").unwrap_or(&lower);
    stripped.replace(['-', '.'], "_")
}

fn words(name: &str) -> Vec<&str> {
    name.split('_').filter(|w| !w.is_empty()).collect()
}

/// Every (spelling, canonical) pair: canonical names and aliases, normalised.
fn spellings(table: &[CommandName]) -> Vec<(String, &'static str)> {
    let mut out = Vec::new();
    for c in table {
        out.push((normalise(c.name), c.name));
        for a in c.aliases {
            out.push((normalise(a), c.name));
        }
    }
    out
}

fn unique_targets(mut v: Vec<&'static str>) -> Vec<&'static str> {
    v.sort_unstable();
    v.dedup();
    v
}

fn decide(
    input: &str,
    candidates: Vec<&'static str>,
) -> Option<Result<&'static str, ResolveError>> {
    let candidates = unique_targets(candidates);
    match candidates.len() {
        0 => None,
        1 => Some(Ok(candidates[0])),
        _ => Some(Err(ResolveError::Ambiguous {
            input: input.to_string(),
            candidates,
        })),
    }
}

/// Shortest input corrected as a typo (rule 6): shorter words are too close to too
/// many names.
pub const MIN_TYPO_LEN: usize = 4;

/// Resolve `input` against `table`, returning the canonical command name.
#[cfg(test)]
pub fn resolve(input: &str, table: &[CommandName]) -> Result<&'static str, ResolveError> {
    resolve_typo(input, table).map(|(name, _)| name)
}

/// [`resolve`], also saying whether the name was corrected as a typo (rule 6), which the
/// caller should report.
pub fn resolve_typo(
    input: &str,
    table: &[CommandName],
) -> Result<(&'static str, bool), ResolveError> {
    match resolve_by_rules(input, table) {
        Some(r) => r.map(|name| (name, false)),
        None => typo(input, table),
    }
}

/// Rules 2–5; `None`: nothing matched.
fn resolve_by_rules(
    input: &str,
    table: &[CommandName],
) -> Option<Result<&'static str, ResolveError>> {
    let norm = normalise(input);
    let all = spellings(table);

    // 2. Exact match.
    let exact: Vec<_> = all
        .iter()
        .filter(|(s, _)| *s == norm)
        .map(|(_, c)| *c)
        .collect();
    if let Some(r) = decide(input, exact) {
        return Some(r);
    }

    // 3. Word initials, for multi-word names, when the input is a single word.
    if !norm.contains('_') {
        let initials: Vec<_> = all
            .iter()
            .filter(|(s, _)| {
                let w = words(s);
                w.len() >= 2 && concatenated_prefixes(&norm, &w)
            })
            .map(|(_, c)| *c)
            .collect();
        if let Some(r) = decide(input, initials) {
            return Some(r);
        }
    }

    // 4. Unique prefix.
    if !norm.is_empty() {
        let prefix: Vec<_> = all
            .iter()
            .filter(|(s, _)| s.starts_with(&norm))
            .map(|(_, c)| *c)
            .collect();
        if let Some(r) = decide(input, prefix) {
            return Some(r);
        }
    }

    // 5. Per-word prefix.
    let in_words = words(&norm);
    if in_words.len() >= 2 {
        let per_word: Vec<_> = all
            .iter()
            .filter(|(s, _)| {
                let w = words(s);
                w.len() == in_words.len() && w.iter().zip(&in_words).all(|(n, i)| n.starts_with(i))
            })
            .map(|(_, c)| *c)
            .collect();
        if let Some(r) = decide(input, per_word) {
            return Some(r);
        }
    }

    None
}

/// Rules 6 and 7: a typo of exactly one name, else an error with suggestions.
fn typo(input: &str, table: &[CommandName]) -> Result<(&'static str, bool), ResolveError> {
    let norm = normalise(input);
    let all = spellings(table);
    let mut scored: Vec<(usize, &'static str)> = all
        .iter()
        .map(|(s, c)| (edit_distance(&norm, s), *c))
        .collect();
    scored.sort();
    let best = scored.first().map(|(d, _)| *d).unwrap_or(usize::MAX);
    let nearest = unique_targets(
        scored
            .iter()
            .filter(|(d, _)| *d == best)
            .map(|(_, c)| *c)
            .collect(),
    );
    // 6. Typo.
    if best == 1
        && norm.len() >= MIN_TYPO_LEN
        && let [only] = nearest[..]
    {
        return Ok((only, true));
    }
    // 7. No match: suggest the closest names.
    let limit = (norm.len() / 2).max(2);
    Err(ResolveError::NoMatch {
        input: input.to_string(),
        suggestions: if best <= limit { nearest } else { Vec::new() },
    })
}

/// Whether `input` is a concatenation of non-empty prefixes of each word, in order.
fn concatenated_prefixes(input: &str, words: &[&str]) -> bool {
    match words.split_first() {
        None => input.is_empty(),
        Some((first, rest)) => (1..=first.len().min(input.len())).any(|n| {
            input.as_bytes()[..n] == first.as_bytes()[..n]
                && concatenated_prefixes(&input[n..], rest)
        }),
    }
}

/// Edit distance over bytes (command names are ASCII): insertions, deletions,
/// substitutions and swaps of adjacent characters (optimal string alignment).
fn edit_distance(a: &str, b: &str) -> usize {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let mut d = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    for (i, row) in d.iter_mut().enumerate() {
        row[0] = i;
    }
    for (j, v) in d[0].iter_mut().enumerate() {
        *v = j;
    }
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            let mut v = (d[i - 1][j - 1] + usize::from(a[i - 1] != b[j - 1]))
                .min(d[i - 1][j] + 1)
                .min(d[i][j - 1] + 1);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                v = v.min(d[i - 2][j - 2] + 1);
            }
            d[i][j] = v;
        }
    }
    d[a.len()][b.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    const TABLE: &[CommandName] = &[
        CommandName {
            name: "import",
            aliases: &[],
        },
        CommandName {
            name: "find_spots",
            aliases: &[],
        },
        CommandName {
            name: "screen",
            aliases: &[],
        },
        CommandName {
            name: "ssx_index",
            aliases: &[],
        },
        CommandName {
            name: "index",
            aliases: &[],
        },
    ];

    #[test]
    fn normalisation() {
        assert_eq!(normalise("dials.find_spots"), "find_spots");
        assert_eq!(normalise("Find-Spots"), "find_spots");
        assert_eq!(normalise("find.spots"), "find_spots");
    }

    #[test]
    fn rules() {
        let r = |s| resolve(s, TABLE);
        assert_eq!(r("find_spots"), Ok("find_spots"));
        assert_eq!(r("dials.find_spots"), Ok("find_spots"));
        assert_eq!(r("find-spots"), Ok("find_spots"));
        assert_eq!(r("fs"), Ok("find_spots"));
        assert_eq!(r("ssxi"), Ok("ssx_index"));
        assert_eq!(r("imp"), Ok("import"));
        assert_eq!(r("find"), Ok("find_spots"));
        assert_eq!(r("fi_sp"), Ok("find_spots"));
        assert_eq!(r("scr"), Ok("screen"));
        // `index` is exact even though `ssx_index` shares a word.
        assert_eq!(r("index"), Ok("index"));
    }

    #[test]
    fn ambiguous_and_unknown() {
        match resolve("i", TABLE) {
            Err(ResolveError::Ambiguous { candidates, .. }) => {
                assert_eq!(candidates, vec!["import", "index"])
            }
            other => panic!("expected ambiguity, got {other:?}"),
        }
        match resolve("fnd_spts", TABLE) {
            Err(ResolveError::NoMatch { suggestions, .. }) => {
                assert_eq!(suggestions, vec!["find_spots"])
            }
            other => panic!("expected no match, got {other:?}"),
        }
        assert!(matches!(
            resolve("zzzzzzzzz", TABLE),
            Err(ResolveError::NoMatch { suggestions, .. }) if suggestions.is_empty()
        ));
    }

    /// Rule 6: one edit from exactly one name resolves, and says so.
    #[test]
    fn typos() {
        let r = |s| resolve_typo(s, TABLE);
        assert_eq!(r("scren"), Ok(("screen", true)));
        assert_eq!(r("screeen"), Ok(("screen", true)));
        assert_eq!(r("sceren"), Ok(("screen", true)));
        assert_eq!(r("fnd_spots"), Ok(("find_spots", true)));
        assert_eq!(r("dials.imoprt"), Ok(("import", true)));
        // The earlier rules win and are not typos.
        assert_eq!(r("scr"), Ok(("screen", false)));
        // `indx` is a typo of `index` only (`ssx_index` is further).
        assert_eq!(r("indx"), Ok(("index", true)));
        // Two edits: not corrected.
        assert!(matches!(r("scrn"), Err(ResolveError::NoMatch { .. })));
        assert!(matches!(r("fnd_spts"), Err(ResolveError::NoMatch { .. })));
        // Words shorter than MIN_TYPO_LEN are not corrected, only suggested.
        assert_eq!(r("ndex"), Ok(("index", true)));
        const SHORT: &[CommandName] = &[CommandName {
            name: "dump",
            aliases: &[],
        }];
        match resolve_typo("dmp", SHORT) {
            Err(ResolveError::NoMatch { suggestions, .. }) => assert_eq!(suggestions, ["dump"]),
            other => panic!("expected no match, got {other:?}"),
        }
    }

    /// Two names one edit away: no guess.
    #[test]
    fn ambiguous_typo() {
        const T: &[CommandName] = &[
            CommandName {
                name: "scale",
                aliases: &[],
            },
            CommandName {
                name: "scalx",
                aliases: &[],
            },
        ];
        match resolve("scalz", T) {
            Err(ResolveError::NoMatch { suggestions, .. }) => {
                assert_eq!(suggestions, vec!["scale", "scalx"])
            }
            other => panic!("expected no match, got {other:?}"),
        }
    }

    #[test]
    fn edit_distances() {
        assert_eq!(edit_distance("scren", "screen"), 1);
        assert_eq!(edit_distance("sceren", "screen"), 1);
        assert_eq!(edit_distance("abc", "abc"), 0);
        assert_eq!(edit_distance("", "abc"), 3);
        assert_eq!(edit_distance("kitten", "sitting"), 3);
    }
}
