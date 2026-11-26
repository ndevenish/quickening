//! `import` parameters.

use serde::Deserialize;

use super::Master;

pub const MASTER: Master = Master {
    dials_program: "dials.import",
    text: include_str!("import.phil"),
    dials_paths: include_str!("dials_import.paths"),
};

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Params {
    pub output: Output,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Output {
    pub experiments: Option<String>,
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
    fn defaults() {
        let r = MASTER.resolve(&[], &[]).unwrap();
        let p = Params::from_value(&r.value).unwrap();
        assert_eq!(p.output.experiments.as_deref(), Some("imported.expt"));
    }
}
