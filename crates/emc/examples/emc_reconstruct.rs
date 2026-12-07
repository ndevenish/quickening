//! CPU reference entry point for a packet-1 sparse frame store.

use std::{collections::BTreeMap, path::Path};

use quicken_emc::{
    candidates::{CandidateParams, Matcher},
    model::Model,
    sampling::Sampling,
    schedule::{Candidates, Reconstruction, Schedule},
    store::FrameStore,
    symmetry::{b_matrix, laue_rotations},
};
use quicken_index::symmetry::SpaceGroup;
use serde::Deserialize;

#[derive(Deserialize)]
struct Config {
    cell: [f64; 6],
    space_group: String,
    radius: f64,
    sigma: f64,
    seed: u64,
    schedule: Schedule,
    candidates: Option<Candidates>,
    candidate_order: Option<u32>,
}

fn run() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (store_path, state_path) = match args.as_slice() {
        [store, state] | [store, state, _] => (Path::new(store), Path::new(state)),
        _ => return Err("usage: emc_reconstruct FRAMES.h5 STATE.h5 [CONFIG.json]".into()),
    };
    let store = FrameStore::read(store_path)?;
    let mut reconstruction = if let Some(config) = args.get(2) {
        let json = std::fs::read(config).map_err(|e| e.to_string())?;
        let config: Config = serde_json::from_slice(&json).map_err(|e| e.to_string())?;
        let group = SpaceGroup::from_name(&config.space_group)?;
        let b = b_matrix(config.cell)?;
        let rotations = laue_rotations(&group, &b)?;
        let candidates = match (config.candidates, config.candidate_order) {
            (Some(_), Some(_)) => return Err("supply candidate indices or a matching order".into()),
            (rows, None) => rows,
            (None, Some(order)) if order > 0 => {
                let sampling = Sampling::zone(order, &rotations);
                let matcher = Matcher::new(&sampling, b, &group)?;
                let params = CandidateParams::default();
                let indices = store
                    .frames
                    .iter()
                    .map(|frame| {
                        let peaks: Vec<_> = frame.peaks.iter().map(|peak| peak.q).collect();
                        matcher.candidates(&peaks, &params)
                    })
                    .collect();
                Some(Candidates { order, indices })
            }
            (None, Some(_)) => return Err("candidate order must be positive".into()),
        };
        let d_min = config
            .schedule
            .stages
            .last()
            .ok_or("schedule has no stages")?
            .d_min;
        let model = Model::gaussian(
            config.cell,
            d_min,
            config.radius,
            config.sigma,
            &rotations,
            config.seed,
            &BTreeMap::new(),
        )?;
        Reconstruction::new(model, &store, config.schedule, candidates)?
    } else {
        Reconstruction::load(state_path, &store)?
    };
    while reconstruction.step(&store)? {
        reconstruction.save(state_path)?;
        let record = reconstruction.history().last().unwrap();
        println!(
            "{}",
            serde_json::to_string(record).map_err(|e| e.to_string())?
        );
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("emc_reconstruct: {error}");
        std::process::exit(1);
    }
}
