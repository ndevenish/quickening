//! `quicken import`: build an experiment list from image data (PLAN §4.3, M2).

use std::path::{Path, PathBuf};

use tracing::info;

use super::CommandResult;
use crate::params::import::Params;

pub fn run(params: &Params, inputs: &[PathBuf]) -> CommandResult {
    let mut list = super::load_experiments(inputs)?;
    let stills = list
        .experiments
        .iter()
        .filter(|e| list.kind(e) == dx2rs::ExperimentKind::Still)
        .count();
    info!(
        "{} experiments ({} still, {} rotation), {} images",
        list.len(),
        stills,
        list.len() - stills,
        list.experiments
            .iter()
            .filter_map(|e| list.scan(e))
            .map(dx2rs::Scan::num_images)
            .sum::<usize>()
    );
    let Some(out) = &params.output.experiments else {
        return Ok(());
    };
    dx2rs::serialize::write(&mut list, Path::new(out), "quicken.import", crate::VERSION)
        .map_err(|e| format!("{out}: {e}"))?;
    info!("Saved {} experiments to {out}", list.len());
    Ok(())
}
