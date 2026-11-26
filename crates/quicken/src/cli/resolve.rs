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
//! 6. More than one candidate is an error listing them; no candidate is an error naming the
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

/// Resolve `input` against `table`, returning the canonical command name.
pub fn resolve(input: &str, table: &[CommandName]) -> Result<&'static str, ResolveError> {
    let norm = normalise(input);
    let all = spellings(table);

    // 2. Exact match.
    let exact: Vec<_> = all
        .iter()
        .filter(|(s, _)| *s == norm)
        .map(|(_, c)| *c)
        .collect();
    if let Some(r) = decide(input, exact) {
        return r;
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
            return r;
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
            return r;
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
            return r;
        }
    }

    // 6. No match: suggest the closest names.
    let mut scored: Vec<(usize, &'static str)> = all
        .iter()
        .map(|(s, c)| (edit_distance(&norm, s), *c))
        .collect();
    scored.sort();
    let best = scored.first().map(|(d, _)| *d).unwrap_or(usize::MAX);
    let limit = (norm.len() / 2).max(2);
    let suggestions = if best <= limit {
        unique_targets(
            scored
                .iter()
                .filter(|(d, _)| *d == best)
                .map(|(_, c)| *c)
                .collect(),
        )
    } else {
        Vec::new()
    };
    Err(ResolveError::NoMatch {
        input: input.to_string(),
        suggestions,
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

/// Levenshtein distance over bytes (command names are ASCII).
fn edit_distance(a: &str, b: &str) -> usize {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let sub = prev[j] + usize::from(ca != cb);
            cur[j + 1] = sub.min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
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
        match resolve("fnd_spots", TABLE) {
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
}
