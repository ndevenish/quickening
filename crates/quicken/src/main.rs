//! The `quicken` executable.

mod cli;

use std::process::ExitCode;

use clap::{Args, Parser, Subcommand};
use tracing::{debug, error};

use cli::CommandName;

/// Fast DIALS-compatible processing.
#[derive(Debug, Parser)]
#[command(name = "quicken", version, about, propagate_version = true)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Import Nexus data into an experiment list.
    #[command(name = "import")]
    Import(CommonArgs),
    /// Find strong spots on images.
    #[command(name = "find_spots")]
    FindSpots(CommonArgs),
    /// Rapid per-frame screening: spot counts, spot sizes, rings, beam centre.
    #[command(name = "screen")]
    Screen(CommonArgs),
}

/// Subcommand names for the resolver. A test checks this matches the clap definitions.
const COMMANDS: &[CommandName] = &[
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
];

/// Program-level flags shared by every subcommand. Algorithm parameters are PHIL only.
#[derive(Debug, Args)]
struct CommonArgs {
    /// Increase log verbosity (repeatable).
    #[arg(short, long, action = clap::ArgAction::Count)]
    verbose: u8,
    /// Number of worker threads (default: all cores).
    #[arg(long)]
    nproc: Option<usize>,
    /// Print the effective parameters as PHIL and exit.
    #[arg(short = 'c', long)]
    show_config: bool,
    /// Expert level for parameter display.
    #[arg(short = 'e', long, default_value_t = 0)]
    expert_level: u32,
    /// Attributes level for parameter display.
    #[arg(short = 'a', long, default_value_t = 0)]
    attributes_level: u32,
    /// Input files (.nxs, .h5, .expt, .refl), parameter files (.phil) and key=value
    /// assignments.
    #[arg(value_name = "ARGS")]
    args: Vec<String>,
}

impl Command {
    fn common(&self) -> &CommonArgs {
        match self {
            Command::Import(c) | Command::FindSpots(c) | Command::Screen(c) => c,
        }
    }
    fn name(&self) -> &'static str {
        match self {
            Command::Import(_) => "import",
            Command::FindSpots(_) => "find_spots",
            Command::Screen(_) => "screen",
        }
    }
}

fn init_tracing(verbose: u8) {
    let level = match verbose {
        0 => tracing::Level::INFO,
        1 => tracing::Level::DEBUG,
        _ => tracing::Level::TRACE,
    };
    tracing_subscriber::fmt()
        .with_max_level(level)
        .with_writer(std::io::stderr)
        .with_target(false)
        .without_time()
        .init();
}

fn main() -> ExitCode {
    let argv = match cli::rewrite_subcommand(std::env::args().collect(), COMMANDS) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("quicken: {e}");
            return ExitCode::from(2);
        }
    };
    let cli = Cli::parse_from(argv);
    let common = cli.command.common();
    init_tracing(common.verbose);

    let classified = match cli::classify_all(&common.args) {
        Ok(c) => c,
        Err(errors) => {
            for e in errors {
                error!("{e}");
            }
            return ExitCode::from(2);
        }
    };
    debug!(
        command = cli.command.name(),
        ?classified,
        "parsed arguments"
    );
    error!("quicken {}: not implemented yet", cli.command.name());
    ExitCode::FAILURE
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn clap_definition_is_valid() {
        Cli::command().debug_assert();
    }

    #[test]
    fn resolver_table_matches_clap() {
        let mut clap_names: Vec<String> = Cli::command()
            .get_subcommands()
            .map(|c| c.get_name().to_string())
            .collect();
        let mut table: Vec<String> = COMMANDS.iter().map(|c| c.name.to_string()).collect();
        clap_names.sort();
        table.sort();
        assert_eq!(clap_names, table);
    }

    /// Every abbreviation documented in PLAN §5 resolves uniquely.
    #[test]
    fn documented_abbreviations() {
        for (input, expected) in [
            ("fs", "find_spots"),
            ("find-spots", "find_spots"),
            ("dials.find_spots", "find_spots"),
            ("imp", "import"),
            ("find", "find_spots"),
            ("fi_sp", "find_spots"),
            ("screen", "screen"),
        ] {
            assert_eq!(cli::resolve(input, COMMANDS), Ok(expected), "{input}");
        }
    }
}
