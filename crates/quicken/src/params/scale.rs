//! `scale` parameters (`dials.ssx_scale`).

use phil_rs::Auto;
use serde::Deserialize;

use super::Master;

pub const MASTER: Master = Master {
    dials_program: "dials.ssx_scale",
    text: include_str!("scale.phil"),
    dials_paths: include_str!("dials_ssx_scale.paths"),
};

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Params {
    pub model: String,
    pub d_min: Option<Auto<f64>>,
    #[serde(rename = "KB")]
    pub kb: Kb,
    pub output: Output,
    /// Worker threads (overridden by the command-line `--nproc`).
    pub nproc: Option<Auto<usize>>,
    pub anomalous: bool,
    pub overwrite_existing_models: bool,
    pub cold_start_mode: String,
    pub reflection_selection: ReflectionSelection,
    pub weighting: Weighting,
    pub cut_data: CutData,
    pub scaling_options: ScalingOptions,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Kb {
    pub decay_correction: bool,
    pub analytical_correction: bool,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Output {
    pub experiments: String,
    pub reflections: String,
    pub additional_stats: bool,
    /// Optional timing report; empty = no timing report.
    pub timing: String,
    /// Optional per-pass checkpoint directory; empty = none.
    pub checkpoints: String,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct ReflectionSelection {
    pub method: String,
    pub intensity_choice: String,
    #[serde(rename = "E2_range")]
    pub e2_range: [f64; 2],
    #[serde(rename = "Isigma_range")]
    pub isigma_range: [f64; 2],
    pub min_partiality: f64,
    /// Accepted, unused (no resolution cut in KB scaling).
    pub best_unit_cell: Option<String>,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Weighting {
    pub weighting_scheme: String,
    pub error_model: ErrorModel,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct ErrorModel {
    pub error_model: String,
    pub basic: Basic,
    pub reset_error_model: bool,
    pub grouping: String,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Basic {
    pub a: Option<f64>,
    pub b: Option<f64>,
    pub minimisation: String,
    pub stills: Stills,
    #[serde(rename = "min_Ih")]
    pub min_ih: f64,
    pub n_bins: usize,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Stills {
    #[serde(rename = "min_Isigma")]
    pub min_isigma: f64,
    pub min_multiplicity: usize,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct CutData {
    pub partiality_cutoff: f64,
    pub min_isigi: f64,
    pub small_scale_cutoff: Option<Auto<f64>>,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct ScalingOptions {
    pub nproc: Option<Auto<usize>>,
    pub reference: Option<String>,
    pub reference_model: ReferenceModel,
    pub full_matrix: bool,
    pub outlier_rejection: String,
    pub outlier_zmax: f64,
    pub emax: f64,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct ReferenceModel {
    pub k_sol: f64,
    pub b_sol: f64,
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
        assert_eq!(p.model, "automatic");
        assert!(p.kb.decay_correction);
        assert!(!p.kb.analytical_correction);
        assert_eq!(p.output.experiments, "scaled.expt");
        assert_eq!(p.output.reflections, "scaled.refl");
        assert!(p.output.additional_stats);
        assert_eq!(p.output.timing, "");
        assert_eq!(p.output.checkpoints, "");
        assert_eq!(p.nproc, Some(Auto::Auto));
        assert!(!p.anomalous);
        assert!(!p.overwrite_existing_models);
        assert_eq!(p.cold_start_mode, "dataset");
        assert_eq!(p.reflection_selection.method, "intensity_ranges");
        assert_eq!(p.reflection_selection.intensity_choice, "sum");
        assert_eq!(p.reflection_selection.e2_range, [0.8, 5.0]);
        assert_eq!(p.reflection_selection.isigma_range, [2.0, 0.0]);
        assert_eq!(p.reflection_selection.min_partiality, 0.25);
        assert_eq!(p.weighting.weighting_scheme, "invvar");
        assert_eq!(p.weighting.error_model.error_model, "basic");
        assert_eq!(p.weighting.error_model.basic.minimisation, "individual");
        assert_eq!(p.weighting.error_model.basic.stills.min_isigma, 2.0);
        assert_eq!(p.weighting.error_model.basic.stills.min_multiplicity, 4);
        assert_eq!(p.weighting.error_model.basic.min_ih, 25.0);
        assert_eq!(p.weighting.error_model.basic.n_bins, 10);
        assert!(p.weighting.error_model.reset_error_model);
        assert_eq!(p.weighting.error_model.grouping, "combined");
        assert_eq!(p.cut_data.partiality_cutoff, 0.25);
        assert_eq!(p.cut_data.min_isigi, -5.0);
        assert_eq!(p.cut_data.small_scale_cutoff, Some(Auto::Auto));
        assert_eq!(p.scaling_options.nproc, Some(Auto::Auto));
        assert_eq!(p.scaling_options.reference, None);
        assert_eq!(p.scaling_options.reference_model.k_sol, 0.35);
        assert_eq!(p.scaling_options.reference_model.b_sol, 46.0);
        assert_eq!(p.reflection_selection.best_unit_cell, None);
        assert!(!p.scaling_options.full_matrix);
        assert_eq!(p.scaling_options.outlier_rejection, "simple");
        assert_eq!(p.scaling_options.outlier_zmax, 4.0);
        assert_eq!(p.scaling_options.emax, 10.0);
    }

    #[test]
    fn automatic_resolution() {
        let r = MASTER.resolve(&[], &["d_min=auto".into()]).unwrap();
        assert_eq!(
            Params::from_value(&r.value).unwrap().d_min,
            Some(Auto::Auto)
        );
    }

    #[test]
    fn overrides() {
        let r = MASTER
            .resolve(
                &[],
                &[
                    "model=KB".into(),
                    "anomalous=False".into(),
                    "reflection_selection.method=intensity_ranges".into(),
                    "reflection_selection.E2_range=0.5 4.0".into(),
                    "weighting.error_model.reset_error_model=True".into(),
                    "scaling_options.nproc=4".into(),
                    "scaling_options.outlier_zmax=3.5".into(),
                    "cold_start_mode=joint".into(),
                    "output.experiments=out.expt".into(),
                    "output.reflections=out.refl".into(),
                    "output.timing=timing.json".into(),
                    "nproc=20".into(),
                ],
            )
            .unwrap();
        let p = Params::from_value(&r.value).unwrap();
        assert_eq!(p.reflection_selection.e2_range, [0.5, 4.0]);
        // nproc is the top-level thread count, not scaling_options.nproc
        assert_eq!(p.nproc, Some(Auto::Value(20)));
        assert_eq!(p.scaling_options.nproc, Some(Auto::Value(4)));
        assert_eq!(p.scaling_options.outlier_zmax, 3.5);
        assert_eq!(p.cold_start_mode, "joint");
        assert_eq!(p.output.experiments, "out.expt");
        assert_eq!(p.output.reflections, "out.refl");
        assert_eq!(p.output.timing, "timing.json");
    }

    #[test]
    fn rejects_unknown_and_unsupported() {
        let e = MASTER.resolve(&[], &["banana=1".into()]).unwrap_err();
        assert!(e.0.contains("Unknown parameter"), "{e}");
        let e = MASTER
            .resolve(&[], &["scaling_options.use_free_set=True".into()])
            .unwrap_err();
        assert!(e.0.contains("not supported by quicken"), "{e}");
        let e = MASTER
            .resolve(&[], &["reflection_selection.d_range=1.0 2.0".into()])
            .unwrap_err();
        assert!(e.0.contains("not supported by quicken"), "{e}");
    }
}
