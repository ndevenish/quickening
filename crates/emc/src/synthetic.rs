//! Synthetic stills using the reference forward model and a known background.

use std::path::Path;

use crate::background::RadialBins;
use crate::detector::DetectorTable;
use crate::model::Model;
use crate::quaternion::{Quat, mat_vec, matrix};
use crate::rng::Rng;
use crate::store::{FrameStore, SparseFrame, StoreInfo};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub frames: u32,
    pub seed: u64,
    /// Average ratio of expected background to Bragg photons.
    pub background_ratio: f64,
    pub scale: f64,
    /// Fractional half width of uniformly distributed scales.
    pub scale_variation: f64,
}

#[derive(Debug)]
pub struct Synthetic {
    pub store: FrameStore,
    pub orientations: Vec<Quat>,
    pub scales: Vec<f32>,
    pub bragg_photons: f64,
    pub background_photons: f64,
}

/// Build a table using the detector, beam and panel rectangles in an experiment
/// list. No image data are needed. Multi-panel pixel IDs are flattened in panel order.
pub fn detector_from_expt(path: &Path, d_min: f64) -> Result<DetectorTable, String> {
    let list = crate::extract::load_experiments(path)?;
    let expt = list.experiments.first().ok_or("no experiments")?;
    let detector = list.detector(expt).ok_or("experiment without a detector")?;
    let beam = list.beam(expt).ok_or("experiment without a beam")?;
    DetectorTable::for_simulation(detector, beam, d_min)
}

/// Draw uniform orientations, or use supplied orientations for discretization-free
/// fixed-point checks. The background profile increases with detector radius.
pub fn generate(
    model: &Model,
    table: DetectorTable,
    settings: Settings,
    orientations: Option<&[Quat]>,
) -> Result<Synthetic, String> {
    if table.is_empty()
        || settings.frames == 0
        || !(settings.scale.is_finite() && settings.scale > 0.)
        || !(settings.background_ratio.is_finite() && settings.background_ratio >= 0.)
        || !(0.0..=1.0).contains(&settings.scale_variation)
        || orientations.is_some_and(|q| q.len() != settings.frames as usize)
    {
        return Err("invalid synthetic settings".into());
    }
    let mut rng = Rng::new(settings.seed);
    let orientations = orientations.map_or_else(
        || (0..settings.frames).map(|_| rng.quaternion()).collect(),
        <[Quat]>::to_vec,
    );
    let scales: Vec<_> = (0..settings.frames)
        .map(|_| settings.scale * (1. + settings.scale_variation * (2. * rng.uniform() - 1.)))
        .collect();
    let seeds: Vec<_> = (0..settings.frames).map(|_| rng.next_u64()).collect();
    let bins = RadialBins::uniform(&table, 16);
    let bin_of: Vec<_> = (0..table.len()).map(|i| bins.bin_of(i as u32)).collect();
    let radial: Vec<_> = (0..bins.len())
        .map(|i| 1. + (i as f64 / bins.len() as f64).powi(2))
        .collect();
    let radial_sum: f64 = table
        .correction
        .iter()
        .zip(&bin_of)
        .map(|(&c, &b)| c * radial[b])
        .sum();
    let expected: Vec<_> = orientations
        .par_iter()
        .zip(&scales)
        .map(|(&q, &scale)| {
            let rotation = matrix(q);
            table
                .q
                .iter()
                .zip(&table.correction)
                .map(|(&q, &c)| c * scale * f64::from(model.sample(mat_vec(&rotation, q))))
                .sum::<f64>()
        })
        .collect();
    let bragg_photons: f64 = expected.iter().sum();
    let background_photons = settings.background_ratio * bragg_photons;
    let multipliers: Vec<_> = (0..settings.frames)
        .map(|_| 0.8 + 0.4 * rng.uniform())
        .collect();
    let mean = background_photons / multipliers.iter().sum::<f64>() / radial_sum;
    let frames = orientations
        .par_iter()
        .enumerate()
        .map(|(k, &q)| {
            let mut rng = Rng::new(seeds[k]);
            let rotation = matrix(q);
            let multiplier = multipliers[k];
            let profile: Vec<_> = radial.iter().map(|&r| r * mean * multiplier).collect();
            let mut frame = SparseFrame {
                image: k as u32,
                background: profile,
                ..SparseFrame::default()
            };
            for (i, ((&q, &c), &bin)) in table
                .q
                .iter()
                .zip(&table.correction)
                .zip(&bin_of)
                .enumerate()
            {
                let w = f64::from(model.sample(mat_vec(&rotation, q)));
                let count = rng.poisson(c * (frame.background[bin] + scales[k] * w));
                match count {
                    0 => (),
                    1 => frame.ones.push(i as u32),
                    n => {
                        frame.multi.push(i as u32);
                        frame
                            .multi_count
                            .push(u32::try_from(n).map_err(|_| "synthetic count overflow")?);
                    }
                }
            }
            Ok(frame)
        })
        .collect::<Result<_, String>>()?;
    let info = StoreInfo {
        source: "synthetic".into(),
        data: String::new(),
        d_min: Some(model.d_min),
        d_max: None,
        epsilon: 1e-5,
        peak_min_pixels: 2,
        peak_max_pixels: 200,
    };
    Ok(Synthetic {
        store: FrameStore {
            shape: None,
            info,
            table,
            bins,
            frames,
        },
        orientations,
        scales: scales.into_iter().map(|s| s as f32).collect(),
        bragg_photons,
        background_photons,
    })
}

pub use crate::seed::mtz_heights;

#[cfg(test)]
mod tests {
    use super::*;
    use quicken_reflection::mtz::{Mtz, MtzColumn, MtzSymmetry};
    use std::collections::BTreeMap;

    #[test]
    fn reads_merged_intensity_column() {
        let mtz = Mtz {
            title: "Synthetic input".into(),
            history: Vec::new(),
            cell: [12., 14., 16., 81., 97., 108.],
            symmetry: MtzSymmetry {
                number: 1,
                lattice_type: 'P',
                hm: "P 1".into(),
                point_group: "1".into(),
                n_primitive: 1,
                symops: vec!["x,y,z".into()],
            },
            datasets: Vec::new(),
            hkl: vec![[1, 0, 1], [1, 1, 1], [2, 0, 1]],
            columns: vec![MtzColumn {
                label: "IMEAN".into(),
                kind: 'J',
                dataset: 0,
                values: vec![3., -1., f32::NAN],
            }],
        };
        let path =
            std::env::temp_dir().join(format!("quicken-emc-truth-{}.mtz", std::process::id()));
        mtz.write_to_file(&path).unwrap();
        let heights = mtz_heights(&path, "IMEAN").unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(heights, BTreeMap::from([([1, 0, 1], 3.), ([1, 1, 1], 0.)]));
    }
}
