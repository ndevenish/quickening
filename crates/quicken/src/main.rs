//! The `quicken` executable.

mod cli;
mod commands;
mod params;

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
    /// Benchmark the kernels and pipeline on data or synthetic frames, writing JSON;
    /// with .json result files as input, compare them.
    #[command(name = "bench")]
    Bench(CommonArgs),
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
    CommandName {
        name: "bench",
        aliases: &[],
    },
];

/// Program-level flags shared by every subcommand. Algorithm parameters are PHIL only.
#[derive(Debug, Args)]
#[command(disable_help_flag = true)]
struct CommonArgs {
    /// Print help and the parameter table; with PATTERN, only parameters whose path
    /// contains it. Combine with -e for expert parameters and -v for full paths.
    #[arg(short = 'h', long = "help", num_args = 0..=1, value_name = "PATTERN", default_missing_value = "")]
    help: Option<String>,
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
            Command::Import(c) | Command::FindSpots(c) | Command::Screen(c) | Command::Bench(c) => {
                c
            }
        }
    }
    fn master(&self) -> Option<params::Master> {
        match self {
            Command::FindSpots(_) => Some(params::find_spots::MASTER),
            Command::Import(_) => Some(params::import::MASTER),
            Command::Screen(_) => Some(params::screen::MASTER),
            Command::Bench(_) => Some(params::bench::MASTER),
        }
    }
    fn name(&self) -> &'static str {
        match self {
            Command::Import(_) => "import",
            Command::FindSpots(_) => "find_spots",
            Command::Screen(_) => "screen",
            Command::Bench(_) => "bench",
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

fn terminal_width() -> usize {
    std::env::var("COLUMNS")
        .ok()
        .and_then(|c| c.parse().ok())
        .unwrap_or(100)
}

fn print_help(command: &Command) {
    use clap::CommandFactory;
    let common = command.common();
    let mut cmd = Cli::command();
    cmd.build();
    let sub = cmd
        .find_subcommand_mut(command.name())
        .expect("subcommand exists");
    println!("{}", sub.render_long_help());
    if let Some(master) = command.master() {
        let opt = phil_rs::HelpOptions {
            expert_level: i64::from(common.expert_level),
            filter: common.help.clone().filter(|p| !p.is_empty()),
            full_paths: common.verbose > 0,
            width: terminal_width(),
        };
        println!("Parameters (PHIL; set with key=value or a .phil file):\n");
        print!("{}", phil_rs::help_table(&master.scope(), &opt));
    }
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
    if common.help.is_some() {
        print_help(&cli.command);
        return ExitCode::SUCCESS;
    }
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

    let resolved = match cli.command.master() {
        Some(master) => match master.resolve(&classified.phil_files, &classified.assignments) {
            Ok(r) => Some(r),
            Err(e) => {
                error!("{e}");
                return ExitCode::from(2);
            }
        },
        None if classified.phil_files.is_empty() && classified.assignments.is_empty() => None,
        None => {
            error!("quicken {} takes no parameters yet", cli.command.name());
            return ExitCode::from(2);
        }
    };
    if common.show_config {
        if let Some(r) = &resolved {
            let expert = Some(i64::from(common.expert_level));
            print!("{}", r.as_phil(common.attributes_level as u8, expert));
        }
        return ExitCode::SUCCESS;
    }
    if let Some(r) = &resolved {
        debug!("effective parameters:\n{}", r.as_phil(0, None));
    }
    let value = resolved.as_ref().map(|r| &r.value);
    let result = match &cli.command {
        Command::Import(_) => params::import::Params::from_value(value.expect("master"))
            .map_err(|e| e.to_string())
            .and_then(|p| commands::import::run(&p, &classified.inputs)),
        Command::FindSpots(_) => params::find_spots::Params::from_value(value.expect("master"))
            .map_err(|e| e.to_string())
            .and_then(|_| Err("find_spots is not implemented yet".to_string())),
        Command::Screen(_) => params::screen::Params::from_value(value.expect("master"))
            .map_err(|e| e.to_string())
            .and_then(|p| commands::screen::run(&p, &classified.inputs, common.nproc)),
        Command::Bench(_) => params::bench::Params::from_value(value.expect("master"))
            .map_err(|e| e.to_string())
            .and_then(|p| commands::bench::run(&p, &classified.inputs, common.nproc)),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            error!("{e}");
            ExitCode::FAILURE
        }
    }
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
            ("bench", "bench"),
        ] {
            assert_eq!(cli::resolve(input, COMMANDS), Ok(expected), "{input}");
        }
    }
}
