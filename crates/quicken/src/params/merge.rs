//! `merge` parameters (`dials.merge`).

use serde::Deserialize;

use super::Master;

pub const MASTER: Master = Master {
    dials_program: "dials.merge",
    text: include_str!("merge.phil"),
    dials_paths: include_str!("dials_merge.paths"),
};

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Params {
    pub assess_space_group: bool,
    pub anomalous: bool,
    pub truncate: bool,
    pub french_wilson: FrenchWilson,
    pub d_min: Option<f64>,
    pub d_max: Option<f64>,
    pub wavelength_tolerance: f64,
    pub combine_partials: bool,
    pub partiality_threshold: f64,
    /// `a b c α β γ`.
    pub best_unit_cell: Option<String>,
    pub n_residues: i64,
    pub merging: Merging,
    pub r_free_flags: RFreeFlags,
    pub output: Output,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct FrenchWilson {
    pub implementation: FrenchWilsonImplementation,
    pub min_reflections: usize,
    pub fallback_to_flat_prior: bool,
}

/// `french_wilson.implementation`: quicken implements `dials` only.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FrenchWilsonImplementation {
    Dials,
    Cctbx,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Merging {
    pub n_bins: usize,
    pub r_factors: bool,
    pub retain_limit: Option<usize>,
    pub split: SplitMethod,
    pub split_seed: u64,
    pub cut_d_min: Option<f64>,
    pub block_rows: usize,
}

/// `merging.split`.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SplitMethod {
    Balanced,
    Crystal,
}

/// `r_free_flags` (dials.merge's, with `fraction` 0.05, and quicken's `seed`).
#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct RFreeFlags {
    pub generate: bool,
    pub fraction: f64,
    pub max_free: Option<i64>,
    pub lattice_symmetry_max_delta: f64,
    pub use_lattice_symmetry: bool,
    pub use_dataman_shells: bool,
    pub n_shells: i64,
    pub d_eps: f64,
    pub d_max: Option<f64>,
    pub d_min: Option<f64>,
    pub relative_to_complete_set: bool,
    pub seed: u64,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Output {
    /// `None`: no MTZ.
    pub mtz: Option<String>,
    pub json: Option<String>,
    pub crystal_names: Vec<String>,
    pub project_name: Option<String>,
    pub dataset_names: Vec<String>,
    pub additional_stats: bool,
    /// Optional checkpoint directory; empty = none.
    pub checkpoints: String,
}

impl Params {
    pub fn from_value(v: &phil_rs::Value) -> Result<Self, super::ParamError> {
        phil_rs::from_value(v).map_err(|e| super::ParamError(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults() {
        let r = MASTER.resolve(&[], &[]).unwrap();
        let p = Params::from_value(&r.value).unwrap();
        assert!(!p.assess_space_group);
        assert!(p.anomalous);
        assert!(p.truncate);
        assert_eq!(
            p.french_wilson.implementation,
            FrenchWilsonImplementation::Dials
        );
        assert_eq!(p.french_wilson.min_reflections, 200);
        assert!(p.french_wilson.fallback_to_flat_prior);
        assert_eq!((p.d_min, p.d_max), (None, None));
        assert_eq!(p.wavelength_tolerance, 1e-4);
        assert!(p.combine_partials);
        assert_eq!(p.partiality_threshold, 0.4);
        assert_eq!(p.best_unit_cell, None);
        assert_eq!(p.merging.block_rows, 1 << 17);
        assert_eq!(p.merging.n_bins, 20);
        assert!(p.merging.r_factors);
        assert_eq!(p.merging.retain_limit, None);
        assert_eq!(p.merging.split, SplitMethod::Balanced);
        assert_eq!(p.merging.split_seed, 0);
        assert_eq!(p.merging.cut_d_min, None);
        assert!(!p.output.additional_stats);
        assert_eq!(p.output.checkpoints, "");
        assert_eq!(p.output.mtz.as_deref(), Some("merged.mtz"));
        assert_eq!(p.output.json, None);
        assert_eq!(p.output.crystal_names, ["XTAL"]);
        assert_eq!(p.output.project_name.as_deref(), Some("AUTOMATIC"));
        assert_eq!(p.output.dataset_names, ["NATIVE"]);
        assert_eq!(p.n_residues, 200);
        let f = &p.r_free_flags;
        assert!(f.generate && f.use_lattice_symmetry && !f.use_dataman_shells);
        assert_eq!((f.fraction, f.max_free), (0.05, Some(2000)));
        assert_eq!((f.lattice_symmetry_max_delta, f.n_shells), (5.0, 20));
        assert_eq!((f.d_eps, f.d_min, f.d_max), (1e-4, None, None));
        assert!(!f.relative_to_complete_set);
        assert_eq!(f.seed, 0);
    }

    #[test]
    fn overrides() {
        // xia2's settings.
        let r = MASTER
            .resolve(
                &[],
                &[
                    "partiality_threshold=0.25".into(),
                    "combine_partials=False".into(),
                    "assess_space_group=False".into(),
                    "d_min=1.8".into(),
                    "best_unit_cell=51.5,76.8,107.6,90,90,90".into(),
                    "merging.block_rows=4096".into(),
                    "merging.n_bins=10".into(),
                    "merging.r_factors=False".into(),
                    "merging.retain_limit=1000000".into(),
                    "merging.split=crystal".into(),
                    "merging.cut_d_min=2.4".into(),
                    "output.additional_stats=True".into(),
                    "output.checkpoints=cp".into(),
                    "truncate=False".into(),
                    "french_wilson.min_reflections=10".into(),
                    "french_wilson.fallback_to_flat_prior=False".into(),
                    "output.mtz=None".into(),
                    "output.json=merged.json".into(),
                    "output.dataset_names=A".into(),
                    "r_free_flags.fraction=0.1".into(),
                    "r_free_flags.max_free=None".into(),
                ],
            )
            .unwrap();
        let p = Params::from_value(&r.value).unwrap();
        assert_eq!(p.partiality_threshold, 0.25);
        assert!(!p.combine_partials);
        assert_eq!(p.d_min, Some(1.8));
        assert!(p.best_unit_cell.as_deref().unwrap().starts_with("51.5"));
        assert_eq!(p.merging.block_rows, 4096);
        assert_eq!(p.merging.split, SplitMethod::Crystal);
        assert_eq!(p.merging.cut_d_min, Some(2.4));
        assert_eq!(p.merging.n_bins, 10);
        assert!(!p.merging.r_factors);
        assert_eq!(p.merging.retain_limit, Some(1_000_000));
        assert!(p.output.additional_stats);
        assert_eq!(p.output.checkpoints, "cp");
        assert!(!p.truncate);
        assert_eq!(p.french_wilson.min_reflections, 10);
        assert!(!p.french_wilson.fallback_to_flat_prior);
        assert_eq!(p.output.mtz, None);
        assert_eq!(p.output.json.as_deref(), Some("merged.json"));
        assert_eq!(p.output.dataset_names, ["A"]);
        assert_eq!(p.r_free_flags.fraction, 0.1);
        assert_eq!(p.r_free_flags.max_free, None);
    }

    #[test]
    fn rejects_unknown_and_unsupported() {
        let e = MASTER.resolve(&[], &["banana=1".into()]).unwrap_err();
        assert!(e.0.contains("Unknown parameter"), "{e}");
        for known in [
            "exclude_images=0:1:2",
            "r_free_flags.reference=free.mtz",
            "merging.use_internal_variance=True",
            "r_free_flags.extend=True",
            "output.html=report.html",
            "output.log=merge.log",
        ] {
            let e = MASTER.resolve(&[], &[known.into()]).unwrap_err();
            assert!(e.0.contains("not supported by quicken"), "{e}");
        }
        assert!(
            MASTER
                .resolve(&[], &["merging.block_rows=0".into()])
                .is_err()
        );
        assert!(MASTER.resolve(&[], &["merging.n_bins=4".into()]).is_err());
    }
}
