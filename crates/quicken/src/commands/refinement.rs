//! Refinement with DIALS model parameterisations, predictions and reflection handling.
use crate::{cli::args::Classified, params::Master};

pub const MASTER: Master = Master {
    dials_program: "dials.refine",
    text: include_str!("../params/refine.phil"),
    dials_paths: "",
};

pub const ROTATION_INDEX: Master = Master {
    dials_program: "dials.index",
    text: include_str!("../params/rotation_index.phil"),
    dials_paths: "",
};

pub fn single_image(args: &Classified) -> bool {
    args.inputs
        .iter()
        .filter(|p| p.extension().is_some_and(|e| e == "expt"))
        .all(|p| {
            dx2rs::serialize::read(p).is_ok_and(|l| l.scans.iter().all(|s| s.num_images() == 1))
        })
}
pub fn rotation_inputs(args: &Classified) -> Result<bool, String> {
    let mut rotation = None;
    for path in &args.inputs {
        if !path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("expt"))
        {
            continue;
        }
        let list = dx2rs::serialize::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        for exp in &list.experiments {
            let scan = list.kind(exp) == dx2rs::ExperimentKind::Rotation;
            if rotation.replace(scan).is_some_and(|old| old != scan) {
                return Err(
                    "index requires separate invocations for stills and rotation sweeps".into(),
                );
            }
        }
    }
    Ok(rotation.unwrap_or(false))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rotation_defaults() {
        let r = ROTATION_INDEX.resolve(&[], &[]).unwrap();
        assert!(r.as_phil(0, None).contains("*fft3d"));
        ROTATION_INDEX
            .resolve(
                &[],
                &[
                    "method=fft1d".into(),
                    "known_symmetry.unit_cell=41,52,63,90,90,90".into(),
                ],
            )
            .unwrap();
    }
    #[test]
    fn varying_options() {
        let defaults = MASTER.resolve(&[], &[]).unwrap().as_phil(0, None);
        assert!(defaults.contains("scan_varying = Auto"));
        assert!(defaults.contains("*in_spindle_plane out_spindle_plane *wavelength"));
        assert!(defaults.contains("*all in_beam_plane out_beam_plane"));
        MASTER
            .resolve(
                &[],
                &[
                    "scan_varying=True".into(),
                    "crystal.unit_cell.force_static=True".into(),
                    "detector.force_static=False".into(),
                    "interval_width_degrees=12".into(),
                ],
            )
            .unwrap();
    }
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
