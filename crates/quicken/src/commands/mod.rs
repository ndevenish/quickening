//! Subcommand implementations.

pub mod beam_centre;
pub mod beam_centre_file;
pub mod bench;
pub mod bench_file;
pub mod cells;
pub mod cells_file;
pub mod find_spots;
pub mod import;
pub mod index;
pub mod integrate;
pub mod machine;
pub mod merge;
pub mod merge_checkpoint;
pub mod merge_output;
pub mod overlays_file;
pub mod refinement;
mod rotation;
pub mod rotation_index;
pub mod scale;
pub mod scale_checkpoint;
pub mod scale_timing;
pub mod screen;
pub mod sim;
pub mod static_refine;
pub mod suggest;
pub mod symmetry;

use std::path::{Path, PathBuf};

use dx2rs::ExperimentList;

/// An error to report and exit with.
pub type CommandResult = Result<(), String>;

/// AND DIALS mask files (an `.expt` imageset's `mask`, `spotfinder.lookup.mask`) into a
/// single panel's static mask (`true` = usable), as dxtbx's `get_mask` and
/// `dials.find_spots` do. `(w, h)` is the panel size.
pub(crate) fn with_external_masks(
    mut mask: Option<Vec<bool>>,
    files: &[&Path],
    (w, h): (usize, usize),
) -> Result<Option<Vec<bool>>, String> {
    for file in files {
        let panels = dx2rs::serialize::mask::read_dials_mask(file)?;
        let [p] = &panels[..] else {
            return Err(format!(
                "{}: a mask of {} panels for a single-panel detector",
                file.display(),
                panels.len()
            ));
        };
        if (p.fast, p.slow) != (w, h) {
            return Err(format!(
                "{}: a {}×{} mask for {w}×{h} images",
                file.display(),
                p.fast,
                p.slow
            ));
        }
        let n = p.mask.iter().filter(|&&m| !m).count();
        tracing::info!("Mask {}: {n} pixels masked", file.display());
        match &mut mask {
            Some(m) => m.iter_mut().zip(&p.mask).for_each(|(a, &b)| *a &= b),
            None => mask = Some(p.mask.clone()),
        }
    }
    Ok(mask)
}

/// Load models from an `.expt` file, or raw data imported in
/// memory.
pub fn load_experiments(inputs: &[PathBuf]) -> Result<ExperimentList, String> {
    if !inputs.is_empty() && inputs.iter().all(|p| dx2rs::format::sequence::accepts(p)) {
        return dx2rs::format::sequence::import(inputs).map_err(|e| e.to_string());
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn external_masks() {
        let dir = std::env::temp_dir().join(format!("quicken-mask-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let write = |name: &str, m: &[bool], fast: usize, slow: usize| {
            let p = dir.join(name);
            std::fs::write(
                &p,
                dx2rs::serialize::mask::dials_mask_pickle(&[(m, fast, slow)]),
            )
            .unwrap();
            p
        };
        let a = write("a.pkl", &[true, false, true, true, true, true], 3, 2);
        let b = write("b.pkl", &[true, true, true, true, true, false], 3, 2);
        let wrong = write("c.pkl", &[true; 6], 2, 3);
        // ANDed with each other and with the static mask.
        let got = with_external_masks(None, &[&a, &b], (3, 2)).unwrap();
        assert_eq!(got.unwrap(), [true, false, true, true, true, false]);
        let got = with_external_masks(
            Some(vec![false, true, true, true, true, true]),
            &[&a],
            (3, 2),
        );
        assert_eq!(
            got.unwrap().unwrap(),
            [false, false, true, true, true, true]
        );
        assert_eq!(with_external_masks(None, &[], (3, 2)).unwrap(), None);
        let e = with_external_masks(None, &[&wrong], (3, 2)).unwrap_err();
        assert!(e.contains("a 2×3 mask for 3×2 images"), "{e}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
