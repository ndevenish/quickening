//! EMC reconstruction from a sparse frame store and optional checkpoint.

use std::path::{Path, PathBuf};

use quicken_emc::{
    candidates::{CandidateParams, Matcher},
    prior::{PriorMode, Priors, indexed_orientations},
    sampling::Sampling,
    schedule::{Candidates, Reconstruction, Schedule},
    seed,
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
    seed_mtz: Option<PathBuf>,
    seed_mtz_label: Option<String>,
    prior_expt: Option<PathBuf>,
    prior_mode: Option<PriorMode>,
    schedule: Schedule,
    candidates: Option<Candidates>,
    candidate_order: Option<u32>,
}

fn run() -> Result<(), String> {
    let mut args: Vec<_> = std::env::args().skip(1).collect();
    let use_cuda = args.first().is_some_and(|arg| arg == "--cuda");
    if use_cuda {
        args.remove(0);
    }
    #[cfg(feature = "cuda")]
    let cuda = use_cuda
        .then(|| quicken_emc::cuda::Cuda::new(0))
        .transpose()?;
    #[cfg(not(feature = "cuda"))]
    if use_cuda {
        return Err("--cuda requires building with --features cuda".into());
    }
    let (store_path, state_path) = match args.as_slice() {
        [store, state] | [store, state, _] => (Path::new(store), Path::new(state)),
        _ => return Err("usage: emc_reconstruct [--cuda] FRAMES.h5 STATE.h5 [CONFIG.json]".into()),
    };
    let store = FrameStore::read(store_path)?;
    let reconstruction = if let Some(config) = args.get(2) {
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
        let model = seed::from_cell(
            config.cell,
            &group,
            d_min,
            config.radius,
            config.sigma,
            config.seed,
            config
                .seed_mtz
                .as_deref()
                .map(|path| (path, config.seed_mtz_label.as_deref().unwrap_or("IMEAN"))),
        )?;
        let reconstruction = Reconstruction::new(model, &store, config.schedule, candidates)?;
        match (config.prior_expt, config.prior_mode) {
            (Some(path), Some(mode)) => reconstruction.with_priors(Priors {
                mode,
                orientations: indexed_orientations(&path)?,
            })?,
            (None, None) => reconstruction,
            _ => return Err("supply both prior_expt and prior_mode".into()),
        }
    } else {
        Reconstruction::load(state_path, &store)?
    };
    #[cfg(feature = "cuda")]
    if let Some(cuda) = cuda {
        let store = quicken_emc::cuda::PackedFrameStore::new(store)?;
        return run_steps(reconstruction, state_path, |run| {
            run.step_cuda_packed(&store, &cuda)
        });
    }
    run_steps(reconstruction, state_path, |run| run.step(&store))
}

fn run_steps(
    mut reconstruction: Reconstruction,
    state_path: &Path,
    mut step: impl FnMut(&mut Reconstruction) -> Result<bool, String>,
) -> Result<(), String> {
    while step(&mut reconstruction)? {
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
