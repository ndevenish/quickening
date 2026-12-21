//! The `quicken` executable.

mod cli;
mod commands;
mod params;
mod schemas;

use std::process::ExitCode;

use clap::{Args, CommandFactory, FromArgMatches, Parser, Subcommand};
use tracing::{debug, error};

use cli::CommandName;

/// The version: Cargo's, with git build metadata (see `build.rs`).
pub const VERSION: &str = env!("QUICKEN_VERSION");

/// Fast DIALS-compatible processing.
#[derive(Debug, Parser)]
#[command(name = "quicken", version = VERSION, about, propagate_version = true)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Import NXmx or numbered miniCBF, ADSC SMV and Rayonix MMX sweeps.
    #[command(name = "import")]
    Import(CommonArgs),
    /// Find strong spots on images.
    #[command(name = "find_spots")]
    FindSpots(CommonArgs),
    /// Rapid per-frame screening: spot counts, spot sizes, rings, beam centre.
    #[command(name = "screen")]
    Screen(CommonArgs),
    /// Index stills or rotation sweeps (rotation with FFT3D).
    #[command(name = "index")]
    Index(CommonArgs),
    /// Refine indexed stills or sweeps (static or scan-varying).
    Refine(CommonArgs),
    /// Integrate indexed stills or refined rotation sweeps.
    #[command(name = "integrate")]
    Integrate(CommonArgs),
    /// Benchmark the kernels and pipeline on data or synthetic frames, writing JSON;
    /// with .json result files as input, compare them.
    #[command(name = "bench")]
    Bench(CommonArgs),
    /// Scale stills or symmetrized rotation sweeps.
    #[command(name = "scale")]
    Scale(CommonArgs),
    /// Determine Laue and space groups for integrated rotation sweeps.
    #[command(disable_help_flag = true)]
    Symmetry {
        #[command(flatten)]
        common: CommonArgs,
        /// Colour the symmetry report on stdout.
        #[arg(long, alias = "colour", value_enum, default_value = "auto")]
        color: clap::ColorChoice,
    },
    /// Find the beam centre of rotation sweeps from their strong spots, checking each
    /// candidate by indexing.
    #[command(name = "search_beam_position")]
    SearchBeamPosition(CommonArgs),
    /// Merge scaled intensities (as dials.merge).
    #[command(name = "merge")]
    Merge(CommonArgs),
    /// Simulate NXmx data of a crystal (rotation or stills) from a PDB or MTZ file.
    #[command(name = "sim")]
    Sim(CommonArgs),
    /// Refine a single rotation cell from integrated or scaled .expt and .refl files.
    #[command(name = "two_theta_refine", disable_help_flag = true)]
    TwoThetaRefine {
        #[command(flatten)]
        common: CommonArgs,
        /// Colour the two-theta report on stdout.
        #[arg(long, alias = "colour", value_enum, default_value = "auto")]
        color: clap::ColorChoice,
    },
    /// Process rotation sweeps from images to merged intensities, as xia2 does.
    #[command(name = "xia2")]
    Xia2(CommonArgs),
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
        name: "index",
        aliases: &["ssx_index"],
    },
    CommandName {
        name: "refine",
        aliases: &[],
    },
    CommandName {
        name: "integrate",
        aliases: &["ssx_integrate"],
    },
    CommandName {
        name: "bench",
        aliases: &[],
    },
    CommandName {
        name: "scale",
        aliases: &["ssx_scale"],
    },
    CommandName {
        name: "symmetry",
        aliases: &[],
    },
    CommandName {
        name: "search_beam_position",
        aliases: &[],
    },
    CommandName {
        name: "merge",
        aliases: &[],
    },
    CommandName {
        name: "sim",
        aliases: &["simulate"],
    },
    CommandName {
        name: "two_theta_refine",
        aliases: &[],
    },
    CommandName {
        name: "xia2",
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
    /// find_spots: the output reflection file (shorthand for output.reflections=PATH).
    #[arg(short = 'o', value_name = "PATH")]
    output: Option<String>,
    /// Print the effective parameters as PHIL and exit.
    #[arg(short = 'c', long)]
    show_config: bool,
    /// Print the JSON Schema of a JSON output and exit: screen `beam_centre`, `cells`,
    /// `overlays`, `table`; find_spots `hits`, `spots`; bench `results`; scale `timing`;
    /// search_beam_position `output`.
    #[arg(long, value_name = "OUTPUT")]
    show_schema: Option<String>,
    /// Expert level for parameter display.
    #[arg(short = 'e', long, default_value_t = 0)]
    expert_level: u32,
    /// Attributes level for parameter display.
    #[arg(short = 'a', long, default_value_t = 0)]
    attributes_level: u32,
    /// Input files, numbered image templates (e.g. run_#####.cbf), parameter files (.phil) and key=value
    /// assignments.
    #[arg(value_name = "ARGS")]
    args: Vec<String>,
}

impl Command {
    fn common(&self) -> &CommonArgs {
        match self {
            Command::Import(c)
            | Command::FindSpots(c)
            | Command::Screen(c)
            | Command::Index(c)
            | Command::Refine(c)
            | Command::Integrate(c)
            | Command::Bench(c)
            | Command::Scale(c)
            | Command::Symmetry { common: c, .. }
            | Command::Merge(c)
            | Command::SearchBeamPosition(c)
            | Command::Sim(c)
            | Command::TwoThetaRefine { common: c, .. }
            | Command::Xia2(c) => c,
        }
    }
    fn master(&self) -> Option<params::Master> {
        Command::master_for(self.name())
    }
    fn master_for(name: &str) -> Option<params::Master> {
        match name {
            "find_spots" => Some(params::find_spots::MASTER),
            "import" => Some(params::import::MASTER),
            "screen" => Some(params::screen::MASTER),
            "refine" => Some(commands::refinement::MASTER),
            "index" => Some(params::index::MASTER),
            "integrate" => Some(params::integrate::MASTER),
            "bench" => Some(params::bench::MASTER),
            "scale" => Some(params::scale::MASTER),
            "symmetry" => Some(params::symmetry::MASTER),
            "merge" => Some(params::merge::MASTER),
            "search_beam_position" => Some(params::search_beam_position::MASTER),
            "sim" => Some(params::sim::MASTER),
            "two_theta_refine" => Some(params::two_theta_refine::MASTER),
            "xia2" => Some(params::xia2::MASTER),
            _ => None,
        }
    }
    fn name(&self) -> &'static str {
        match self {
            Command::Import(_) => "import",
            Command::FindSpots(_) => "find_spots",
            Command::Screen(_) => "screen",
            Command::Index(_) => "index",
            Command::Refine(_) => "refine",
            Command::Integrate(_) => "integrate",
            Command::Bench(_) => "bench",
            Command::Scale(_) => "scale",
            Command::Symmetry { .. } => "symmetry",
            Command::Merge(_) => "merge",
            Command::SearchBeamPosition(_) => "search_beam_position",
            Command::Sim(_) => "sim",
            Command::TwoThetaRefine { .. } => "two_theta_refine",
            Command::Xia2(_) => "xia2",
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

/// The widest help text, in columns; clap wraps to the smaller of this and the terminal.
const MAX_HELP_WIDTH: usize = 120;

/// The help width: `$COLUMNS`, else the terminal's width, else 100; at most
/// [`MAX_HELP_WIDTH`]. This is the rule clap uses, so the two parts of the help agree.
fn help_width() -> usize {
    std::env::var("COLUMNS")
        .ok()
        .and_then(|c| c.parse().ok())
        .or_else(|| terminal_size::terminal_size().map(|(w, _)| usize::from(w.0)))
        .unwrap_or(100)
        .min(MAX_HELP_WIDTH)
}

/// The PHIL parameter table for a subcommand's long help, styled like clap's help (clap
/// strips the styling when colour is off).
fn params_help(
    master: &params::Master,
    opt: phil_rs::HelpOptions,
    styles: &clap::builder::Styles,
) -> String {
    let s = |st: &clap::builder::styling::Style| {
        phil_rs::Style::new(st.render().to_string(), st.render_reset().to_string())
    };
    let opt = phil_rs::HelpOptions {
        style: phil_rs::HelpStyle {
            header: s(styles.get_header()),
            scope: s(styles.get_header()),
            name: s(styles.get_literal()),
            ty: s(styles.get_placeholder()),
            default: s(styles.get_valid()),
        },
        ..opt
    };
    format!(
        "{}\n\n{}",
        s(styles.get_header()).prefix
            + "Parameters (PHIL; set with key=value or a .phil file):"
            + &s(styles.get_header()).suffix,
        phil_rs::help_table(&master.scope(), &opt).trim_end()
    )
}

/// The clap command with each subcommand's PHIL parameters in its long help, so
/// `quicken help <command>` shows them too. `opt` selects the rows (filter, expert level).
fn cli_command(opt: &phil_rs::HelpOptions) -> clap::Command {
    let mut cmd = Cli::command().max_term_width(MAX_HELP_WIDTH);
    let styles = cmd.get_styles().clone();
    for c in COMMANDS {
        let Some(master) = Command::master_for(c.name) else {
            continue;
        };
        let mut text = params_help(&master, opt.clone(), &styles);
        if c.name == "index" {
            text = format!(
                "Stills\n{text}\n\nRotation sweeps\n{}",
                params_help(&commands::refinement::ROTATION_INDEX, opt.clone(), &styles)
            );
        }
        cmd = cmd.mut_subcommand(c.name, |s| s.after_long_help(text));
    }
    cmd
}

fn help_options(common: Option<&CommonArgs>) -> phil_rs::HelpOptions {
    phil_rs::HelpOptions {
        expert_level: common.map_or(0, |c| i64::from(c.expert_level)),
        filter: common
            .and_then(|c| c.help.clone())
            .filter(|p| !p.is_empty()),
        full_paths: common.is_some_and(|c| c.verbose > 0),
        width: help_width(),
        ..Default::default()
    }
}

/// `-h [PATTERN]`: clap's help for the subcommand with the parameter table filtered by
/// the pattern, -e and -v.
fn print_help(command: &Command) {
    let mut cmd = cli_command(&help_options(Some(command.common())));
    cmd.build();
    let sub = cmd
        .find_subcommand_mut(command.name())
        .expect("subcommand exists");
    anstream::println!("{}", sub.render_long_help().ansi());
}

fn main() -> ExitCode {
    let argv = match cli::rewrite_subcommand(std::env::args().collect(), COMMANDS) {
        Ok((a, note)) => {
            if let Some(n) = note {
                eprintln!("quicken: {n}");
            }
            a
        }
        Err(e) => {
            eprintln!("quicken: {e}");
            return ExitCode::from(2);
        }
    };
    let matches = cli_command(&help_options(None)).get_matches_from(argv);
    let cli = match Cli::from_arg_matches(&matches) {
        Ok(c) => c,
        Err(e) => e.exit(),
    };
    let common = cli.command.common();
    if common.help.is_some() {
        print_help(&cli.command);
        return ExitCode::SUCCESS;
    }
    init_tracing(common.verbose);
    if !matches!(cli.command, Command::Integrate(_)) {
        tracing::debug!(
            "SIMD level: {} (detected {})",
            quicken_accel::level().name(),
            quicken_accel::detected().name()
        );
    }
    if let Some(name) = &common.show_schema {
        return match schemas::find(cli.command.name(), name) {
            Ok(s) => {
                print!("{}", (s.generate)());
                ExitCode::SUCCESS
            }
            Err(e) => {
                error!("{e}");
                ExitCode::from(2)
            }
        };
    }

    let mut classified = match cli::classify_all(&common.args) {
        Ok(c) => c,
        Err(errors) => {
            for e in errors {
                error!("{e}");
            }
            return ExitCode::from(2);
        }
    };
    if let Some(out) = &common.output {
        if !matches!(cli.command, Command::FindSpots(_)) {
            error!("-o is only for find_spots");
            return ExitCode::from(2);
        }
        // Last, so it overrides output.reflections from PHIL files and assignments.
        classified
            .assignments
            .push(format!("output.reflections={out}"));
    }
    debug!(
        command = cli.command.name(),
        ?classified,
        "parsed arguments"
    );

    let rotation_index = matches!(cli.command, Command::Index(_))
        && match commands::refinement::rotation_inputs(&classified) {
            Ok(rotation) => rotation,
            Err(e) => {
                error!("{e}");
                return ExitCode::from(2);
            }
        };
    let master = if rotation_index {
        Some(commands::refinement::ROTATION_INDEX)
    } else {
        cli.command.master()
    };
    let resolved = match master {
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
            .and_then(|p| commands::find_spots::run(&p, &classified.inputs, common.nproc)),
        Command::Screen(_) => params::screen::Params::from_value(value.expect("master"))
            .map_err(|e| e.to_string())
            .and_then(|p| commands::screen::run(&p, &classified.inputs, common.nproc)),
        Command::Index(_) if rotation_index => {
            let params = value.expect("master");
            match commands::rotation_index::unsupported(params, &classified.inputs) {
                None => commands::rotation_index::run(params, &classified.inputs, common.nproc),
                Some(reason) => Err(format!(
                    "Not implemented: native rotation indexing does not support {reason}"
                )),
            }
        }
        Command::Refine(_) => {
            let params = value.expect("master");
            let static_only = params.get("refinement.parameterisation.scan_varying")
                == Some(&phil_rs::Value::Bool(false));
            if static_only
                || params.get("refinement.parameterisation.treat_single_image_as_still")
                    == Some(&phil_rs::Value::Bool(true))
                    && commands::refinement::single_image(&classified)
            {
                commands::static_refine::run(&classified.inputs, params, common.nproc)
            } else {
                commands::refinement::rotation_inputs(&classified).and_then(|scan| {
                    match scan
                        .then(|| commands::static_refine::unsupported(params, &classified.inputs))
                        .flatten()
                    {
                        Some(reason) => Err(format!(
                            "Not implemented: native refinement does not support {reason}"
                        )),
                        None => {
                            commands::static_refine::run(&classified.inputs, params, common.nproc)
                        }
                    }
                })
            }
        }
        Command::Index(_) => params::index::Params::from_value(value.expect("master"))
            .map_err(|e| e.to_string())
            .and_then(|p| commands::index::run(&p, &classified.inputs, common.nproc)),
        Command::Integrate(_) => params::integrate::Params::from_value(value.expect("master"))
            .map_err(|e| e.to_string())
            .and_then(|p| commands::integrate::run(&p, &classified.inputs, common.nproc)),
        Command::Bench(_) => params::bench::Params::from_value(value.expect("master"))
            .map_err(|e| e.to_string())
            .and_then(|p| commands::bench::run(&p, &classified.inputs, common.nproc)),
        Command::Scale(_) => params::scale::Params::from_value(value.expect("master"))
            .map_err(|e| e.to_string())
            .and_then(|p| commands::scale::run(&p, &classified.inputs, common.nproc)),
        Command::Symmetry { color, .. } => {
            params::symmetry::Params::from_value(value.expect("master"))
                .map_err(|e| e.to_string())
                .and_then(|p| commands::symmetry::run(&p, &classified.inputs, common.nproc, *color))
        }
        Command::Merge(_) => params::merge::Params::from_value(value.expect("master"))
            .map_err(|e| e.to_string())
            .and_then(|p| commands::merge::run(&p, &classified.inputs, common.nproc)),
        Command::SearchBeamPosition(_) => {
            params::search_beam_position::Params::from_value(value.expect("master"))
                .map_err(|e| e.to_string())
                .and_then(|p| commands::beam_search::run(&p, &classified.inputs, common.nproc))
        }
        Command::TwoThetaRefine { color, .. } => {
            params::two_theta_refine::Params::from_value(value.expect("master"))
                .map_err(|e| e.to_string())
                .and_then(|p| commands::two_theta_refine::run(&p, &classified.inputs, *color))
        }
        Command::Xia2(_) => params::xia2::Params::from_value(value.expect("master"))
            .map_err(|e| e.to_string())
            .and_then(|p| commands::xia2::run(&p, &classified.inputs, common.nproc)),
        Command::Sim(_) => params::sim::Params::from_value(value.expect("master"))
            .map_err(|e| e.to_string())
            .and_then(|p| {
                let phil = resolved
                    .as_ref()
                    .map_or(String::new(), |r| r.as_phil(0, None));
                commands::sim::run(&p, &classified.inputs, common.nproc, &phil)
            }),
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

    #[test]
    fn report_colour_options() {
        for (flag, expected) in [
            (None, clap::ColorChoice::Auto),
            (Some("--color=always"), clap::ColorChoice::Always),
            (Some("--colour=never"), clap::ColorChoice::Never),
        ] {
            for command in ["symmetry", "two_theta_refine"] {
                let args = ["quicken", command].into_iter().chain(flag);
                let (Command::Symmetry { color, .. } | Command::TwoThetaRefine { color, .. }) =
                    Cli::try_parse_from(args).unwrap().command
                else {
                    panic!("expected report command");
                };
                assert_eq!(color, expected);
            }
        }
    }

    #[test]
    fn clap_definition_is_valid() {
        Cli::command().debug_assert();
        cli_command(&help_options(None)).debug_assert();
    }

    #[test]
    fn every_command_has_parameters_in_long_help() {
        let mut cmd = cli_command(&help_options(None));
        for c in COMMANDS {
            let help = cmd
                .find_subcommand_mut(c.name)
                .expect("subcommand")
                .render_long_help()
                .to_string();
            assert!(help.contains("Parameters (PHIL"), "{}: {help}", c.name);
        }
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
            ("index", "index"),
            ("ref", "refine"),
            ("ind", "index"),
            ("dials.ssx_index", "index"),
            ("integrate", "integrate"),
            ("dials.ssx_integrate", "integrate"),
            ("ssx_scale", "scale"),
            ("merge", "merge"),
            ("dials.merge", "merge"),
            ("sim", "sim"),
            ("simulate", "sim"),
            ("dials.search_beam_position", "search_beam_position"),
            ("search", "search_beam_position"),
        ] {
            assert_eq!(
                cli::resolve_typo(input, COMMANDS),
                Ok((expected, false)),
                "{input}"
            );
        }
    }
}
