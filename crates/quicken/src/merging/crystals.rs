//! The per-crystal data the merge needs from an `.expt`: identifiers, unit
//! cells, the space group and the wavelengths. Everything else in the file
//! (scaling models, detectors, scans, profiles) is skipped while parsing, not
//! built and dropped.

use std::path::Path;

use serde::Deserialize;

use crate::scaling::dxtbx_unit_cell_from_vectors;

/// What the merge keeps of one experiment list.
#[derive(Debug, Clone, PartialEq)]
pub struct Summary {
    /// Each experiment's identifier, in file order.
    pub identifiers: Vec<String>,
    /// Each experiment's unit cell: the crystal's `recalculated_unit_cell`
    /// if it has one, else the cell of its real-space vectors (dxtbx's
    /// `get_recalculated_unit_cell() or get_unit_cell()`).
    pub cells: Vec<[f64; 6]>,
    /// Each experiment's beam wavelength (Å).
    pub wavelengths: Vec<f64>,
    /// The crystals' Hall symbol, trimmed. They must all agree.
    pub space_group_hall: String,
}

#[derive(Deserialize)]
struct List {
    experiment: Vec<Experiment>,
    #[serde(default)]
    crystal: Vec<Crystal>,
    #[serde(default)]
    beam: Vec<Beam>,
}

#[derive(Deserialize)]
struct Experiment {
    #[serde(default)]
    identifier: String,
    crystal: Option<usize>,
    beam: Option<usize>,
}

#[derive(Deserialize)]
struct Crystal {
    real_space_a: [f64; 3],
    real_space_b: [f64; 3],
    real_space_c: [f64; 3],
    space_group_hall_symbol: String,
    recalculated_unit_cell: Option<[f64; 6]>,
}

#[derive(Deserialize)]
struct Beam {
    wavelength: Option<f64>,
}

/// Read the summary of the experiment list at `path`.
pub fn read(path: &Path) -> Result<Summary, String> {
    // Parsing from memory is several times faster than from a reader (packet 8:
    // 0.70 GB of a 400k-crystal `.expt`). The bytes are freed once parsed.
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let list: List =
        serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    drop(bytes);
    summarise(list).map_err(|e| format!("{}: {e}", path.display()))
}

fn summarise(list: List) -> Result<Summary, String> {
    let n = list.experiment.len();
    let mut summary = Summary {
        identifiers: Vec::with_capacity(n),
        cells: Vec::with_capacity(n),
        wavelengths: Vec::with_capacity(n),
        space_group_hall: String::new(),
    };
    // Crystals are usually one per experiment, but may be shared.
    let cells: Vec<[f64; 6]> = list
        .crystal
        .iter()
        .map(|c| {
            c.recalculated_unit_cell.unwrap_or_else(|| {
                dxtbx_unit_cell_from_vectors(c.real_space_a, c.real_space_b, c.real_space_c)
            })
        })
        .collect();
    let mut hall: Option<&str> = None;
    for (i, experiment) in list.experiment.iter().enumerate() {
        let name = || {
            if experiment.identifier.is_empty() {
                format!("experiment {i}")
            } else {
                experiment.identifier.clone()
            }
        };
        let crystal = experiment
            .crystal
            .ok_or_else(|| format!("{}: no crystal", name()))?;
        let model = list
            .crystal
            .get(crystal)
            .ok_or_else(|| format!("{}: crystal index {crystal} out of range", name()))?;
        let group = quicken_index::scale_asu::canonical_hall(&model.space_group_hall_symbol);
        if *hall.get_or_insert(group) != group {
            return Err(format!(
                "{}: space group {group:?} differs from {:?}; the crystals must share one",
                name(),
                hall.unwrap_or_default()
            ));
        }
        let wavelength = experiment
            .beam
            .and_then(|b| list.beam.get(b))
            .and_then(|b| b.wavelength)
            .ok_or_else(|| format!("{}: no beam wavelength", name()))?;
        summary.identifiers.push(experiment.identifier.clone());
        summary.cells.push(cells[crystal]);
        summary.wavelengths.push(wavelength);
    }
    summary.space_group_hall = hall.ok_or("no experiments")?.to_owned();
    Ok(summary)
}

/// DIALS' `match_wavelengths`: each experiment joins the first group whose
/// first wavelength is within `tolerance` (Python's `math.isclose` with
/// `abs_tol`, so also within 1e-9 relative), else starts a group. Returns
/// the groups' first wavelengths.
pub fn wavelength_groups(wavelengths: impl IntoIterator<Item = f64>, tolerance: f64) -> Vec<f64> {
    let mut groups: Vec<f64> = Vec::new();
    for w in wavelengths {
        if !groups
            .iter()
            .any(|g| (w - g).abs() <= tolerance.max(1e-9 * w.abs().max(g.abs())))
        {
            groups.push(w);
        }
    }
    groups
}

/// The group index of each experiment, first-appearance order — the same
/// assignment `wavelength_groups` derives, as a `Vec<usize>` (one per input)
/// so the caller can keep the per-experiment wavelengths alongside.
pub fn wavelength_group_assignments(
    wavelengths: impl IntoIterator<Item = f64>,
    tolerance: f64,
) -> Vec<usize> {
    let mut groups: Vec<f64> = Vec::new();
    wavelengths
        .into_iter()
        .map(|w| {
            for (i, g) in groups.iter().enumerate() {
                if (w - g).abs() <= tolerance.max(1e-9 * w.abs().max(g.abs())) {
                    return i;
                }
            }
            groups.push(w);
            groups.len() - 1
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Result<Summary, String> {
        summarise(serde_json::from_str(text).map_err(|e| e.to_string())?)
    }

    const CRYSTAL: &str = r#""real_space_a": [10.0, 0.0, 0.0], "real_space_b": [0.0, 20.0, 0.0],
        "real_space_c": [0.0, 0.0, 30.0]"#;

    #[test]
    fn reads_what_the_merge_needs() {
        let text = format!(
            r#"{{"__id__": "ExperimentList",
            "experiment": [
              {{"identifier": "a", "crystal": 0, "beam": 0, "scaling_model": 0}},
              {{"identifier": "b", "crystal": 1, "beam": 0}}],
            "crystal": [
              {{{CRYSTAL}, "space_group_hall_symbol": " P 2ac 2ab"}},
              {{{CRYSTAL}, "space_group_hall_symbol": "P 2ac 2ab",
                "recalculated_unit_cell": [11.0, 21.0, 31.0, 90.0, 90.0, 90.0]}}],
            "beam": [{{"wavelength": 1.25}}],
            "scaling_model": [{{"__id__": "KB"}}]}}"#
        );
        let s = parse(&text).unwrap();
        assert_eq!(s.identifiers, ["a", "b"]);
        assert_eq!(s.cells[0], [10.0, 20.0, 30.0, 90.0, 90.0, 90.0]);
        assert_eq!(s.cells[1], [11.0, 21.0, 31.0, 90.0, 90.0, 90.0]);
        assert_eq!(s.wavelengths, [1.25, 1.25]);
        assert_eq!(s.space_group_hall, "P 2ac 2ab");
    }

    #[test]
    fn rejects_mixed_space_groups_and_missing_models() {
        let text = format!(
            r#"{{"experiment": [{{"identifier": "a", "crystal": 0, "beam": 0}},
                               {{"identifier": "b", "crystal": 1, "beam": 0}}],
            "crystal": [{{{CRYSTAL}, "space_group_hall_symbol": "P 1"}},
                        {{{CRYSTAL}, "space_group_hall_symbol": "P 2"}}],
            "beam": [{{"wavelength": 1.0}}]}}"#
        );
        assert!(parse(&text).unwrap_err().contains("differs"));
        let text =
            r#"{"experiment": [{"identifier": "a", "beam": 0}], "beam": [{"wavelength": 1.0}]}"#;
        assert!(parse(text).unwrap_err().contains("no crystal"));
        let text = format!(
            r#"{{"experiment": [{{"identifier": "a", "crystal": 0}}],
            "crystal": [{{{CRYSTAL}, "space_group_hall_symbol": "P 1"}}]}}"#
        );
        assert!(parse(&text).unwrap_err().contains("wavelength"));
        assert!(
            parse(r#"{"experiment": []}"#)
                .unwrap_err()
                .contains("no experiments")
        );
    }

    #[test]
    fn wavelengths_group_as_dials() {
        assert_eq!(wavelength_groups([1.0, 1.00005, 0.99995], 1e-4), [1.0]);
        assert_eq!(
            wavelength_groups([1.0, 1.2, 1.00005, 1.2], 1e-4),
            [1.0, 1.2]
        );
        assert!(wavelength_groups([], 1e-4).is_empty());
    }

    #[test]
    fn wave_assignments_match_the_group_order() {
        let wavelengths = [1.0, 1.2, 1.00005, 1.2, 0.777];
        let assignments = wavelength_group_assignments(wavelengths, 1e-4);
        assert_eq!(assignments, [0, 1, 0, 1, 2]);
        let mut first: Vec<f64> = Vec::new();
        for (w, g) in wavelengths.iter().zip(assignments) {
            if first.len() <= g {
                first.push(*w);
            }
        }
        assert_eq!(first, [1.0, 1.2, 0.777]);
    }
}
