//! `integrate` parameters (`dials.ssx_integrate`).

use phil_rs::Auto;
use serde::Deserialize;

use super::Master;

pub const MASTER: Master = Master {
    dials_program: "dials.ssx_integrate",
    text: include_str!("integrate.phil"),
    dials_paths: include_str!("dials_ssx_integrate.paths"),
};

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Params {
    pub algorithm: String,
    pub nproc: Option<Auto<usize>>,
    pub output: Output,
    pub profile: Profile,
    pub prediction: Prediction,
    pub integration: Integration,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Integration {
    pub background: Background,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Background {
    pub algorithm: BackgroundAlgorithm,
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
pub enum BackgroundAlgorithm {
    Auto,
    #[serde(rename = "simple")]
    Simple,
    #[serde(rename = "glm")]
    Glm,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Output {
    pub batch_size: usize,
    pub log: Option<String>,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Profile {
    pub ellipsoid: Ellipsoid,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Ellipsoid {
    pub rlp_mosaicity: RlpMosaicity,
    pub indexing: EllipsoidIndexing,
    pub refinement: Refinement,
    pub fixed: Fixed,
    pub prediction: EllipsoidPrediction,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Fixed {
    pub mode: FixedMode,
    pub profile: Option<std::path::PathBuf>,
    pub refine_orientation: bool,
    pub min_n_reflections: usize,
}

/// When crystals are integrated without refinement.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum FixedMode {
    Off,
    Fallback,
    Always,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct RlpMosaicity {
    pub model: String,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct EllipsoidIndexing {
    pub fail_on_bad_index: bool,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
#[allow(non_snake_case)]
pub struct Refinement {
    pub max_separation: f64,
    pub outlier_probability: f64,
    pub n_macro_cycles: usize,
    pub n_cycles: usize,
    pub min_n_reflections: usize,
    pub max_iter: usize,
    pub LL_tolerance: f64,
    pub mosaicity_max_limit: f64,
    pub max_cell_volume_change_fraction: f64,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct EllipsoidPrediction {
    pub d_min: Option<f64>,
    pub probability: f64,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Prediction {
    pub d_min: Option<f64>,
    pub d_max: Option<f64>,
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
    fn defaults_and_xia2_settings() {
        let r = MASTER.resolve(&[], &[]).unwrap();
        let p = Params::from_value(&r.value).unwrap();
        assert_eq!(p.algorithm, "ellipsoid");
        assert_eq!(
            p.integration.background.algorithm,
            BackgroundAlgorithm::Auto
        );
        assert_eq!(p.profile.ellipsoid.rlp_mosaicity.model, "simple6");
        assert_eq!(p.profile.ellipsoid.refinement.n_cycles, 1);
        assert_eq!(p.output.batch_size, 50);
        assert_eq!(p.profile.ellipsoid.fixed.mode, FixedMode::Off);
        let r = MASTER
            .resolve(
                &[],
                &["fixed.mode=fallback".into(), "fixed.profile=a.expt".into()],
            )
            .unwrap();
        let p = Params::from_value(&r.value).unwrap();
        assert_eq!(p.profile.ellipsoid.fixed.mode, FixedMode::Fallback);
        assert_eq!(
            p.profile.ellipsoid.fixed.profile.as_deref(),
            Some(std::path::Path::new("a.expt"))
        );
        // What xia2.ssx passes.
        let r = MASTER
            .resolve(
                &[],
                &[
                    "nproc=4".into(),
                    "algorithm=ellipsoid".into(),
                    "integration.background.algorithm=glm".into(),
                    "profile.ellipsoid.rlp_mosaicity.model=simple1".into(),
                    "prediction.d_min=1.8".into(),
                    "profile.ellipsoid.prediction.d_min=1.8".into(),
                    "output.batch_size=1000".into(),
                    "profile.ellipsoid.refinement.min_n_reflections=7".into(),
                ],
            )
            .unwrap();
        let p = Params::from_value(&r.value).unwrap();
        assert_eq!(p.nproc, Some(Auto::Value(4)));
        assert_eq!(p.integration.background.algorithm, BackgroundAlgorithm::Glm);
        assert_eq!(p.prediction.d_min, Some(1.8));
        assert_eq!(p.profile.ellipsoid.refinement.min_n_reflections, 7);
        assert_eq!(p.output.batch_size, 1000);
        let e = MASTER
            .resolve(&[], &["output.nuggets=/tmp".into()])
            .unwrap_err();
        assert!(e.0.contains("not supported by quicken"), "{e}");
    }
}
