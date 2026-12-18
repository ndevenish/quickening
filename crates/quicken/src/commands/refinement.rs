//! Refinement with DIALS model parameterisations, predictions and reflection handling.
use crate::{cli::args::Classified, params::Master};
use std::process::Command;

pub const MASTER: Master = Master {
    dials_program: "dials.refine",
    text: include_str!("../params/refine.phil"),
    dials_paths: "",
};

pub fn run(args: &Classified, workers: Option<usize>, verbosity: u8) -> super::CommandResult {
    if !["expt", "refl"].iter().all(|ext| {
        args.inputs
            .iter()
            .any(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case(ext)))
    }) {
        return Err("refine requires indexed .expt and .refl files".into());
    }
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let library = exe.with_file_name(format!(
        "{}quicken_index{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    ));
    let mut cmd = Command::new("python");
    cmd.arg("-c")
        .arg(include_str!("refinement.py"))
        .arg(if library.is_file() {
            tracing::info!("Dense refinement equations: quicken-index ({})",quicken_accel::level().name());
            library.into_os_string()
        } else {
            tracing::info!("Dense refinement equations: DIALS (build quicken-index alongside quicken for native SIMD)");
            Default::default()
        })
        .args(&args.inputs)
        .args(&args.phil_files)
        .args(&args.assignments);
    if let Some(n) = workers {
        cmd.arg(format!("refinement.mp.nproc={n}"));
        cmd.arg(format!("refinement.reflections.outlier.nproc={n}"));
    }
    for _ in 0..verbosity {
        cmd.arg("-v");
    }
    let status = cmd
        .status()
        .map_err(|e| format!("refine requires Python in the DIALS environment: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("refinement failed ({status})"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn refine_masks() {
        let r = MASTER
            .resolve(
                &[],
                &[
                    "beam.fix=all".into(),
                    "detector.fix=distance".into(),
                    "crystal.orientation.fix_list=Phi1,Phi3".into(),
                    "goniometer.fix=None".into(),
                ],
            )
            .unwrap();
        let text = r.as_phil(0, None);
        assert!(text.contains("*distance"));
        assert!(text.contains("Phi1"));
        assert!(MASTER.resolve(&[], &["detector.fix=bad".into()]).is_err());
    }
}
