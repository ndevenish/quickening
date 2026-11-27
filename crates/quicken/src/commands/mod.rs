//! Subcommand implementations.

pub mod bench;
pub mod find_spots;
pub mod import;
pub mod screen;

use std::path::PathBuf;

use dx2rs::ExperimentList;

/// An error to report and exit with.
pub type CommandResult = Result<(), String>;

/// Load models from the single input (PLAN §5): an `.expt` file, or raw data imported in
/// memory.
pub fn load_experiments(inputs: &[PathBuf]) -> Result<ExperimentList, String> {
    let input = match inputs {
        [one] => one,
        [] => return Err("no input file given".into()),
        _ => return Err("only one input file is supported per invocation".into()),
    };
    let is_expt = input
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("expt"));
    if is_expt {
        dx2rs::serialize::read(input).map_err(|e| format!("{}: {e}", input.display()))
    } else {
        let format = dx2rs::format::open(input).map_err(|e| e.to_string())?;
        format
            .experiments()
            .map_err(|e| format!("{}: {e}", input.display()))
    }
}
