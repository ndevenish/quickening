//! `bench` parameters.

use serde::Deserialize;

use super::Master;

pub const MASTER: Master = Master {
    dials_program: "quicken.bench",
    text: include_str!("bench.phil"),
    dials_paths: "",
};

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Params {
    pub output: Output,
    pub kernels: bool,
    pub reference: bool,
    pub pipeline: bool,
    pub rotation: Rotation,
    pub frames: usize,
    pub pipeline_frames: usize,
    pub threads: Option<Vec<usize>>,
    pub synthetic: Synthetic,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Rotation {
    pub kernels: bool,
    pub boxes: usize,
    pub repeats: usize,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Output {
    pub json: Option<String>,
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PixelType {
    U16,
    U32,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Synthetic {
    pub size: [usize; 2],
    pub pixel_type: PixelType,
    pub spots: usize,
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
        let r = MASTER.resolve(&[], &["threads=1 4".into()]).unwrap();
        let p = Params::from_value(&r.value).unwrap();
        assert_eq!(p.threads, Some(vec![1, 4]));
        assert_eq!(p.synthetic.size, [4148, 4362]);
        assert_eq!(p.synthetic.pixel_type, PixelType::U16);
        assert!(p.kernels && p.pipeline && p.reference);
    }
}
