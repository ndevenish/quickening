//! `find_spots` parameters.

use phil_rs::Auto;
use serde::Deserialize;

use super::Master;

pub const MASTER: Master = Master {
    dials_program: "dials.find_spots",
    text: include_str!("find_spots.phil"),
    dials_paths: include_str!("dials_find_spots.paths"),
};

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Params {
    pub output: Output,
    pub maximum_trusted_value: Option<f64>,
    pub spotfinder: Spotfinder,
    pub hits: Hits,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Output {
    pub reflections: Option<String>,
    pub shoeboxes: bool,
    pub experiments: Option<String>,
    pub hits: Option<String>,
    pub spots: Option<String>,
    pub log: Option<String>,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Spotfinder {
    pub lookup: Lookup,
    pub scan_range: Vec<[i64; 2]>,
    pub filter: Filter,
    pub mp: Mp,
    pub threshold: Threshold,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Lookup {
    pub mask: Option<String>,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Filter {
    pub min_spot_size: Option<Auto<u32>>,
    pub max_spot_size: Option<u32>,
    pub max_separation: Option<f64>,
    pub max_strong_pixel_fraction: Option<f64>,
    pub d_min: Option<f64>,
    pub d_max: Option<f64>,
    pub resolution_range: Vec<[f64; 2]>,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Mp {
    pub nproc: Option<Auto<usize>>,
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Algorithm {
    Dispersion,
    DispersionExtended,
    PoissonLocal,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Threshold {
    pub algorithm: Algorithm,
    pub dispersion: Dispersion,
    pub poisson_local: PoissonLocal,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Dispersion {
    pub gain: Option<f64>,
    pub kernel_size: [u32; 2],
    pub sigma_background: f64,
    pub sigma_strong: f64,
    pub min_local: i64,
    pub global_threshold: f64,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct PoissonLocal {
    pub kernel_size: [u32; 2],
    pub sigma_strong: f64,
    pub gain: Option<f64>,
    pub min_local: u32,
    pub min_count: i32,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Hits {
    pub min_spots: u32,
}

impl Params {
    pub fn from_value(v: &phil_rs::Value) -> Result<Self, super::ParamError> {
        phil_rs::from_value(v).map_err(|e| super::ParamError(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The master and the struct are in sync: defaults extract and deserialize.
    #[test]
    fn defaults() {
        let r = MASTER.resolve(&[], &[]).unwrap();
        let p = Params::from_value(&r.value).unwrap();
        assert_eq!(
            p.spotfinder.threshold.algorithm,
            Algorithm::DispersionExtended
        );
        assert_eq!(p.spotfinder.threshold.dispersion.kernel_size, [3, 3]);
        assert_eq!(p.spotfinder.filter.min_spot_size, Some(Auto::Auto));
        assert_eq!(p.spotfinder.threshold.dispersion.gain, None);
        assert!(p.spotfinder.scan_range.is_empty());
        assert!(p.spotfinder.filter.resolution_range.is_empty());
        assert_eq!(p.hits.min_spots, 30);
    }

    #[test]
    fn poisson_local_overrides() {
        let resolved = MASTER
            .resolve(
                &[],
                &[
                    "algorithm=poisson_local".into(),
                    "poisson_local.sigma_strong=4".into(),
                    "poisson_local.min_count=5".into(),
                ],
            )
            .unwrap();
        let threshold = Params::from_value(&resolved.value)
            .unwrap()
            .spotfinder
            .threshold;
        assert_eq!(threshold.algorithm, Algorithm::PoissonLocal);
        assert_eq!(threshold.poisson_local.sigma_strong, 4.0);
        assert_eq!(threshold.poisson_local.min_count, 5);
        assert_eq!(threshold.dispersion.sigma_strong, 3.0);
    }

    #[test]
    fn overrides() {
        let r = MASTER
            .resolve(
                &[],
                &[
                    "kernel_size=5,5".into(),
                    "scan_range=1,10".into(),
                    "scan_range=20,30".into(),
                    "min_spot_size=2".into(),
                    "spotfinder.filter.resolution_range=4.40 4.50".into(),
                    "spotfinder.filter.resolution_range=3.57 3.51".into(),
                ],
            )
            .unwrap();
        let p = Params::from_value(&r.value).unwrap();
        assert_eq!(p.spotfinder.threshold.dispersion.kernel_size, [5, 5]);
        assert_eq!(p.spotfinder.scan_range, vec![[1, 10], [20, 30]]);
        assert_eq!(p.spotfinder.filter.min_spot_size, Some(Auto::Value(2)));
        assert_eq!(
            p.spotfinder.filter.resolution_range,
            vec![[4.40, 4.50], [3.57, 3.51]]
        );
    }
}
