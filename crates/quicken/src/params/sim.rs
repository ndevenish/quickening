//! `sim` parameters (docs/sim.md). quicken-only.

use serde::Deserialize;

use super::Master;

pub const MASTER: Master = Master {
    dials_program: "DIALS (no equivalent)",
    text: include_str!("sim.phil"),
    dials_paths: include_str!("sim.paths"),
};

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Params {
    pub mode: String,
    pub seed: u64,
    pub structure: Structure,
    pub intensity: Intensity,
    pub beam: Beam,
    pub detector: Detector,
    pub crystal: Crystal,
    pub rotation: Rotation,
    pub stills: Stills,
    pub background: Background,
    pub output: Output,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Structure {
    pub d_min: Option<f64>,
    pub labels: Option<String>,
    pub fill_missing: bool,
    pub b_extra: f64,
    pub k_sol: f64,
    pub b_sol: f64,
    pub unit_cell: Option<[f64; 6]>,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Intensity {
    pub scale: Option<f64>,
    pub cc_half_resolution: f64,
    pub cc_half: f64,
    pub relative_error: f64,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Beam {
    pub wavelength: f64,
    pub polarization_fraction: f64,
    pub divergence: f64,
    pub size: f64,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Detector {
    pub name: String,
    pub distance: f64,
    pub beam_centre: Option<[f64; 2]>,
    pub saturation_value: Option<u32>,
    pub exposure_time: f64,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Crystal {
    pub mosaicity: f64,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Rotation {
    pub axis: [f64; 3],
    pub start: f64,
    pub width: f64,
    pub n_images: usize,
    pub orientation: Option<[f64; 9]>,
    pub scale_variation: f64,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Stills {
    pub n_images: usize,
    pub hit_rate: f64,
    pub size_sigma: f64,
    pub cell_sigma: f64,
    pub domain_size: f64,
    pub bandwidth: f64,
    pub wavelength_sigma: f64,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Background {
    pub air: f64,
    pub ice: bool,
    pub ice_intensity: f64,
    pub ice_width: f64,
    pub ring: Vec<[f64; 3]>,
    pub beamstop: bool,
    pub beamstop_radius: f64,
    pub beamstop_arm_angle: f64,
    pub beamstop_arm_width: f64,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Output {
    pub nexus: String,
    pub experiments: Option<String>,
    pub reflections: Option<String>,
    pub bit_depth: String,
    pub log: Option<String>,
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
    fn defaults_and_assignments() {
        let r = MASTER.resolve(&[], &[]).unwrap();
        let p = Params::from_value(&r.value).unwrap();
        assert_eq!(p.mode, "rotation");
        assert_eq!(p.detector.name, "eiger2_16m");
        assert_eq!(p.output.bit_depth, "32");
        assert_eq!(p.rotation.axis, [1.0, 0.0, 0.0]);
        assert!(p.background.ring.is_empty() && p.background.beamstop && !p.background.ice);
        let r = MASTER
            .resolve(
                &[],
                &[
                    "mode=stills".into(),
                    "ring=3.5,0.05,0.5".into(),
                    "ring=2.0,0.01,1".into(),
                    "bit_depth=16".into(),
                    "unit_cell=10,20,30,90,90,90".into(),
                ],
            )
            .unwrap();
        let p = Params::from_value(&r.value).unwrap();
        assert_eq!(p.mode, "stills");
        assert_eq!(p.background.ring, vec![[3.5, 0.05, 0.5], [2.0, 0.01, 1.0]]);
        assert_eq!(p.output.bit_depth, "16");
        assert_eq!(
            p.structure.unit_cell,
            Some([10.0, 20.0, 30.0, 90.0, 90.0, 90.0])
        );
    }
}
