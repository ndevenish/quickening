//! `xia2` parameters (docs/quicken-xia2-plan.md §2.6).

use phil_rs::Auto;
use serde::Deserialize;

use super::Master;

pub const MASTER: Master = Master {
    dials_program: "xia2",
    text: include_str!("xia2.phil"),
    dials_paths: "",
};

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Params {
    pub image: Vec<String>,
    pub trust_beam_centre: bool,
    pub d_min: Option<f64>,
    pub space_group: Option<String>,
    pub unit_cell: Option<[f64; 6]>,
    pub remove_blanks: bool,
    pub nproc: Auto<usize>,
    pub output: Output,
}

impl Params {
    pub fn from_value(v: &phil_rs::Value) -> Result<Self, super::ParamError> {
        phil_rs::from_value(v).map_err(|e| super::ParamError(e.to_string()))
    }
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Output {
    pub json: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults() {
        let r = MASTER.resolve(&[], &[]).unwrap();
        let p = Params::from_value(&r.value).unwrap();
        assert!(p.image.is_empty());
        assert!(!p.trust_beam_centre);
        assert_eq!(p.output.json.as_deref(), Some("quicken-xia2.json"));
    }

    #[test]
    fn images_repeat() {
        let r = MASTER
            .resolve(&[], &["image=a.nxs".into(), "image=b.nxs".into()])
            .unwrap();
        let p = Params::from_value(&r.value).unwrap();
        assert_eq!(p.image, ["a.nxs", "b.nxs"]);
    }
}
