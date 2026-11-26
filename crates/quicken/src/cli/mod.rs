//! Command-line pieces with no quicken-specific dependencies: subcommand resolution and
//! positional-argument classification (PLAN §5, docs/phil.md §1).

pub mod args;
pub mod resolve;

pub use args::classify_all;
pub use resolve::{CommandName, ResolveError, resolve};

/// Rewrite the subcommand word of `argv` (the first argument after the program name, if it
/// does not start with `-`) to its canonical name.
pub fn rewrite_subcommand(
    mut argv: Vec<String>,
    table: &[CommandName],
) -> Result<Vec<String>, ResolveError> {
    if let Some(word) = argv.get(1)
        && !word.starts_with('-')
        && word != "help"
    {
        argv[1] = resolve(word, table)?.to_string();
    }
    Ok(argv)
}
