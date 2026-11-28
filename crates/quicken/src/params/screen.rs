//! `screen` parameters.

use phil_rs::Auto;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::Master;

pub const MASTER: Master = Master {
    dials_program: "quicken.screen",
    text: include_str!("screen.phil"),
    dials_paths: "",
};

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Params {
    pub output: Output,
    pub select: Option<String>,
    pub geometry: Geometry,
    pub beam_centre: BeamCentre,
    pub hot_pixels: HotPixels,
    pub images: Images,
    pub spotfinder: Spotfinder,
    pub cell: Cell,
    pub index: Index,
}

/// `index`: a cell suggestion from indexing a sample of hits (docs/indexing.md §4.3).
#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Index {
    pub sample: Option<usize>,
    pub min_spots: usize,
    pub max_delta: f64,
}

/// `cell`: the candidate-cell likelihood (docs/indexing.md §2).
#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema, PartialEq)]
pub struct Cell {
    pub candidate: Vec<String>,
    pub d_max: Option<f64>,
    pub d_min: Option<f64>,
    pub scale_uncertainty: f64,
    pub exclude_resolution_range: Vec<[f64; 2]>,
    pub exclude_ice: bool,
    pub min_spots: u32,
    pub max_recurrence: Option<f64>,
    pub ring_spots: Option<usize>,
    pub min_ring_frames: Option<f64>,
    pub max_frames: usize,
    pub search_frames: usize,
    pub decisive: f64,
    pub decoy: bool,
    pub decoys: usize,
    pub histogram: bool,
}

/// `geometry.uncertainty` (1σ).
#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema, PartialEq)]
pub struct Uncertainty {
    pub beam_centre: f64,
    pub distance: f64,
    pub wavelength: f64,
    pub wavelength_jitter: f64,
    pub bandwidth: f64,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct HotPixels {
    /// `None`: don't count.
    pub fraction: Option<f64>,
    pub min_frames: usize,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Geometry {
    pub fast_slow_beam_centre: Option<[f64; 2]>,
    pub uncertainty: Uncertainty,
}

/// `beam_centre`: the dataset beam-centre estimates (docs/spotfinding.md §4).
#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema, PartialEq)]
pub struct BeamCentre {
    pub max_offset: f64,
    pub estimate: bool,
    pub pool: bool,
    pub background_frames: usize,
    pub background_search: f64,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Output {
    pub table: Option<String>,
    /// `None`: don't print.
    pub print_table: Option<PrintTable>,
    pub selected: Option<String>,
    pub nxs: Option<String>,
    pub log: Option<String>,
    pub hot_pixel_mask: Option<String>,
    pub masked_nxs: Option<String>,
    pub images: Option<String>,
    pub overlays: Option<String>,
    pub cells: Option<String>,
    pub beam_centre: Option<String>,
}

/// `images`: how `output.images` draws the frames.
#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Images {
    pub which: ImagesWhich,
    pub format: ImageFormat,
    pub binning: usize,
    pub max_value: Option<f64>,
    pub resolution_rings: usize,
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ImagesWhich {
    All,
    Selected,
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ImageFormat {
    Png,
    Jpeg,
}

/// `output.print_table`.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PrintTable {
    All,
    Selected,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Spotfinder {
    pub lookup: Lookup,
    pub threshold: Threshold,
    pub filter: Filter,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Lookup {
    pub mask: Option<String>,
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
    pub poisson_local: PoissonLocal,
    /// DIALS' parameters, as in `find_spots`.
    pub dispersion: super::find_spots::Dispersion,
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
pub struct Filter {
    pub min_spot_size: Option<Auto<u32>>,
    pub max_spot_size: Option<u32>,
    pub max_separation: Option<f64>,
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
    fn defaults_and_suffixes() {
        let r = MASTER
            .resolve(
                &[],
                &[
                    "table=s.parquet".into(),
                    "select=n_spots >= 30".into(),
                    "sigma_strong=4".into(),
                ],
            )
            .unwrap();
        let p = Params::from_value(&r.value).unwrap();
        assert_eq!(p.output.table.as_deref(), Some("s.parquet"));
        assert_eq!(p.output.print_table, Some(PrintTable::All));
        let r = MASTER
            .resolve(&[], &["print_table=selected".into()])
            .unwrap();
        let p = Params::from_value(&r.value).unwrap();
        assert_eq!(p.output.print_table, Some(PrintTable::Selected));
        let r = MASTER.resolve(&[], &["print_table=None".into()]).unwrap();
        let p = Params::from_value(&r.value).unwrap();
        assert_eq!(p.output.print_table, None);
        let r = MASTER
            .resolve(
                &[],
                &[
                    "table=s.parquet".into(),
                    "select=n_spots >= 30".into(),
                    "sigma_strong=4".into(),
                ],
            )
            .unwrap();
        let p = Params::from_value(&r.value).unwrap();
        assert_eq!(p.output.table.as_deref(), Some("s.parquet"));
        assert_eq!(p.select.as_deref(), Some("n_spots >= 30"));
        assert_eq!(p.output.print_table, Some(PrintTable::All));
        assert_eq!(p.spotfinder.threshold.algorithm, Algorithm::PoissonLocal);
        let pl = &p.spotfinder.threshold.poisson_local;
        assert_eq!(
            (pl.kernel_size, pl.sigma_strong, pl.min_count),
            ([3, 3], 4.0, 3)
        );
        assert_eq!(p.spotfinder.filter.min_spot_size, Some(Auto::Auto));
        assert_eq!(p.geometry.fast_slow_beam_centre, None);
        assert_eq!(
            p.hot_pixels,
            HotPixels {
                fraction: Some(0.5),
                min_frames: 50
            }
        );
        assert_eq!((p.output.hot_pixel_mask, p.output.masked_nxs), (None, None));
        assert_eq!((p.output.images, p.output.overlays), (None, None));
        assert_eq!(
            p.images,
            Images {
                which: ImagesWhich::All,
                format: ImageFormat::Png,
                binning: 1,
                max_value: None,
                resolution_rings: 5
            }
        );
        assert_eq!(
            (
                p.beam_centre.max_offset,
                p.beam_centre.estimate,
                p.beam_centre.background_frames,
                p.beam_centre.background_search
            ),
            (16.0, true, 200, 64.0)
        );
        let r = MASTER
            .resolve(&[], &["fast_slow_beam_centre=1000.5,1100".into()])
            .unwrap();
        let p = Params::from_value(&r.value).unwrap();
        assert_eq!(p.geometry.fast_slow_beam_centre, Some([1000.5, 1100.0]));
    }

    #[test]
    fn cell_candidates() {
        let r = MASTER.resolve(&[], &[]).unwrap();
        let p = Params::from_value(&r.value).unwrap();
        assert!(p.cell.candidate.is_empty());
        assert!(p.cell.exclude_resolution_range.is_empty());
        let r = MASTER
            .resolve(
                &[],
                &[
                    "candidate=a: 10 10 10 90 90 90 P23".into(),
                    "candidate=b: 20 20 20 90 90 90 I23".into(),
                    "exclude_resolution_range=4.4,4.5".into(),
                    "wavelength_jitter=0".into(),
                ],
            )
            .unwrap();
        let p = Params::from_value(&r.value).unwrap();
        assert_eq!(p.cell.candidate.len(), 2);
        assert_eq!(p.cell.exclude_resolution_range, vec![[4.4, 4.5]]);
        assert_eq!(p.geometry.uncertainty.wavelength_jitter, 0.0);
    }

    #[test]
    fn dispersion_algorithms() {
        let r = MASTER
            .resolve(
                &[],
                &[
                    "algorithm=dispersion_extended".into(),
                    "dispersion.sigma_strong=4".into(),
                ],
            )
            .unwrap();
        let p = Params::from_value(&r.value).unwrap();
        let t = &p.spotfinder.threshold;
        assert_eq!(t.algorithm, Algorithm::DispersionExtended);
        assert_eq!(t.dispersion.sigma_strong, 4.0);
        assert_eq!(t.poisson_local.sigma_strong, 3.0);
        assert_eq!(p.spotfinder.lookup.mask, None);
        let r = MASTER.resolve(&[], &["lookup.mask=m.pkl".into()]).unwrap();
        let p = Params::from_value(&r.value).unwrap();
        assert_eq!(p.spotfinder.lookup.mask.as_deref(), Some("m.pkl"));
    }
}
