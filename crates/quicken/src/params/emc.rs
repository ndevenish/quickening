use std::path::PathBuf;

use serde::Deserialize;

use super::{Master, ParamError};

pub const MASTER: Master = Master {
    dials_program: "quicken emc",
    text: include_str!("emc.phil"),
    dials_paths: "",
};

#[derive(Debug, Deserialize)]
pub struct Params {
    pub unit_cell: Option<String>,
    pub space_group: Option<String>,
    pub d_min: f64,
    pub frames: Option<PathBuf>,
    pub backend: String,
    pub radius: Option<f64>,
    pub sigma: Option<f64>,
    pub radius_growth: Option<f64>,
    pub profile: Option<PathBuf>,
    pub voxel: Option<f64>,
    pub storage: String,
    pub schedule: Option<PathBuf>,
    pub screen: usize,
    pub candidate_order: Option<u32>,
    pub cap: Option<f32>,
    pub screen_clip: Option<f32>,
    pub background: Background,
    pub seed: Seed,
    pub prior: Prior,
    pub blanks: Blanks,
    pub input: Input,
    pub output: Output,
}

#[derive(Debug, Deserialize)]
pub struct Background {
    pub shape: bool,
    pub form: String,
    pub shape_prior: f64,
    pub template: Option<PathBuf>,
}

#[derive(Debug, Deserialize)]
pub struct Seed {
    pub mtz: Option<PathBuf>,
    pub label: String,
    pub random: u64,
}

#[derive(Debug, Deserialize)]
pub struct Blanks {
    pub max_spots: usize,
    pub template_frames: usize,
}

#[derive(Debug, Deserialize)]
pub struct Prior {
    pub expt: Option<PathBuf>,
    pub fixed: Option<bool>,
    pub concentration: f64,
}

#[derive(Debug, Deserialize)]
pub struct Input {
    pub store: Option<PathBuf>,
    pub state: Option<PathBuf>,
    pub strong: Option<PathBuf>,
}

#[derive(Debug, Deserialize)]
pub struct Output {
    pub store: Option<PathBuf>,
    pub state: Option<PathBuf>,
    pub mtz: Option<PathBuf>,
    pub expt: Option<PathBuf>,
    pub refl: Option<PathBuf>,
    pub hkl_tolerance: f64,
    pub diagnostics: Option<PathBuf>,
    pub min_probability: f32,
    pub frames: String,
    pub axes: Option<[f64; 3]>,
    pub shells: usize,
}

impl Params {
    pub fn from_value(v: &phil_rs::Value) -> Result<Self, ParamError> {
        phil_rs::from_value(v).map_err(|e| ParamError(e.to_string()))
    }
}
