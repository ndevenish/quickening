use phil_rs::Auto;
use serde::Deserialize;
pub const MASTER: super::Master = super::Master {
    dials_program: "dials.symmetry",
    text: include_str!("symmetry.phil"),
    dials_paths: include_str!("dials_symmetry.paths"),
};
#[derive(Deserialize)]
pub struct Params {
    pub nproc: Auto<usize>,
    pub seed: u64,
    pub d_min: Auto<f64>,
    pub partiality_threshold: f64,
    pub systematic_absences: Absences,
    pub output: Output,
}
#[derive(Deserialize)]
pub struct Absences {
    pub check: bool,
}
#[derive(Deserialize)]
pub struct Output {
    pub experiments: String,
    pub reflections: String,
    pub json: Option<String>,
    pub html: Option<String>,
    pub log: Option<String>,
}
impl Params {
    pub fn from_value(v: &phil_rs::Value) -> Result<Self, super::ParamError> {
        phil_rs::from_value(v).map_err(|e| super::ParamError(e.to_string()))
    }
}
