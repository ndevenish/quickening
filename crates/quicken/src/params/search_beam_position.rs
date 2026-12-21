//! `search_beam_position` parameters (docs/quicken-beam-search-plan.md §2).

use serde::Deserialize;

use super::Master;

pub const MASTER: Master = Master {
    dials_program: "dials.search_beam_position",
    text: include_str!("search_beam_position.phil"),
    dials_paths: include_str!("dials_search_beam_position.paths"),
};

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Params {
    pub max_spots: usize,
    pub sauter_poon: bool,
    pub header_variants: bool,
    pub point_symmetry: PointSymmetry,
    pub grid: Grid,
    pub acceptance: Acceptance,
    pub output: Output,
}

impl Params {
    pub fn from_value(v: &phil_rs::Value) -> Result<Self, super::ParamError> {
        phil_rs::from_value(v).map_err(|e| super::ParamError(e.to_string()))
    }
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct PointSymmetry {
    pub peaks: usize,
    pub window: Option<f64>,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Grid {
    pub enable: bool,
    pub max_shift: f64,
    pub spacing: f64,
    pub max_trials: usize,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Acceptance {
    pub min_indexed_fraction: f64,
    pub max_rmsd: f64,
    pub indexed_fraction_tolerance: f64,
    pub rmsd_ratio: f64,
    pub converged: f64,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Output {
    pub experiments: Option<String>,
    pub json: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults() {
        let r = MASTER.resolve(&[], &[]).unwrap();
        let p = Params::from_value(&r.value).unwrap();
        assert_eq!(p.max_spots, 20000);
        assert_eq!(p.output.experiments.as_deref(), Some("optimised.expt"));
    }
}
