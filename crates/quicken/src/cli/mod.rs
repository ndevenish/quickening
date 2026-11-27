//! Command-line pieces with no quicken-specific dependencies: subcommand resolution and
//! positional-argument classification (PLAN §5, docs/phil.md §1).

pub mod args;
pub mod resolve;

pub use args::classify_all;
pub use resolve::{CommandName, ResolveError, resolve_typo};

/// Rewrite the subcommand word of `argv` (the first argument after the program name, if it
/// does not start with `-`) to its canonical name. The second value is a note to show
/// when the word was corrected as a typo.
pub fn rewrite_subcommand(
    mut argv: Vec<String>,
    table: &[CommandName],
) -> Result<(Vec<String>, Option<String>), ResolveError> {
    let mut note = None;
    if let Some(word) = argv.get(1)
        && !word.starts_with('-')
        && word != "help"
    {
        let (name, typo) = resolve_typo(word, table)?;
        if typo {
            note = Some(format!("'{word}' taken as '{name}'"));
        }
        argv[1] = name.to_string();
    }
    Ok((argv, note))
}
