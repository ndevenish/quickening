use super::Master;
use serde::Deserialize;

pub const MASTER: Master = Master {
    dials_program: "dials.two_theta_refine",
    text: include_str!("two_theta_refine.phil"),
    dials_paths: "",
};

#[derive(Deserialize)]
pub struct Params {
    pub output: Output,
    pub refinement: Refinement,
}
#[derive(Deserialize)]
pub struct Output {
    pub experiments: String,
    pub json: Option<String>,
}
#[derive(Deserialize)]
pub struct Refinement {
    pub filter_integrated_centroids: bool,
    pub partiality_threshold: f64,
}

impl Params {
    pub fn from_value(v: &phil_rs::Value) -> Result<Self, super::ParamError> {
        phil_rs::from_value(v).map_err(|e| super::ParamError(e.to_string()))
    }
}
