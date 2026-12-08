//! Frame extraction (plan packet 1): read an imported still sequence, and in one pass
//! per frame keep its non-zero usable pixels as detector-table entries, estimate its
//! radial background and find its candidate peaks.

use std::path::{Path, PathBuf};

use dx2rs::ExperimentList;
use dx2rs::image::{ImageBuf, ImageSource, NexusImageSource, RawChunk, ValueMap};
use quicken_index::detector::Geometry;
use rayon::prelude::*;

use crate::background::{PoissonThreshold, RadialBins, estimate};
use crate::detector::{DetectorTable, index_geometry};
use crate::peaks::{PeakParams, find_peaks};
use crate::store::{FrameStore, SparseFrame, StoreInfo};

/// Extraction settings.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractParams {
    /// Resolution limits of the detector table (Å); `None` = the whole detector.
    pub d_min: Option<f64>,
    pub d_max: Option<f64>,
    /// Radial background bins, equal in |q|.
    pub background_bins: usize,
    /// The outlier tail probability ([Lan18]: 10⁻⁵).
    pub epsilon: f64,
    pub peaks: PeakParams,
    /// Images to extract (0-based in the imageset); `None` = all.
    pub images: Option<Vec<usize>>,
    pub threads: usize,
}

impl Default for ExtractParams {
    fn default() -> Self {
        ExtractParams {
            d_min: None,
            d_max: None,
            background_bins: 100,
            epsilon: 1e-5,
            peaks: PeakParams::default(),
            images: None,
            threads: std::thread::available_parallelism().map_or(1, usize::from),
        }
    }
}

/// Read an experiment list from an `.expt`, or import a Nexus file in memory.
pub fn load_experiments(input: &Path) -> Result<ExperimentList, String> {
    if input
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("expt"))
    {
        dx2rs::serialize::read(input).map_err(|e| format!("{}: {e}", input.display()))
    } else {
        dx2rs::format::open(input)
            .and_then(|f| f.experiments())
            .map_err(|e| format!("{}: {e}", input.display()))
    }
}

/// The geometry and pixel source of a single-imageset still sequence.
#[derive(Debug)]
pub struct Setup {
    pub table: DetectorTable,
    pub geometry: Geometry,
    pub source: NexusImageSource,
    pub data: PathBuf,
    /// The imageset's images (indices into the data file), 0-based.
    pub images: Vec<usize>,
    pub trusted: (f64, f64),
}

/// Build the detector table for `list`'s single imageset.
pub fn setup(
    list: &ExperimentList,
    d_min: Option<f64>,
    d_max: Option<f64>,
) -> Result<Setup, String> {
    let [imageset] = &list.imagesets[..] else {
        return Err(format!("need one imageset, found {}", list.imagesets.len()));
    };
    let expt = list.experiments.first().ok_or("no experiments")?;
    if list.kind(expt) == dx2rs::ExperimentKind::Rotation {
        return Err("rotation data: EMC is for still sequences".into());
    }
    let detector = list.detector(expt).ok_or("experiment without a detector")?;
    let beam = list.beam(expt).ok_or("experiment without a beam")?;
    let [panel] = &detector.panels[..] else {
        return Err("single-panel detectors only".into());
    };
    let data = PathBuf::from(&imageset.template);
    let source = NexusImageSource::open(&data).map_err(|e| e.to_string())?;
    let (h, w) = source.shape();
    if panel.image_size != [w, h] {
        return Err(format!("panel {:?} vs images {w}×{h}", panel.image_size));
    }
    let images: Vec<usize> = match &imageset.single_file_indices {
        Some(ix) => ix.clone(),
        None => (0..source.n_images()).collect(),
    };
    let nx = dx2rs::format::nxmx::Nxmx::open(&data).map_err(|e| e.to_string())?;
    let pixel_mask = nx
        .static_mask()
        .map_err(|e| e.to_string())?
        .and_then(|mut m| (!m.is_empty()).then(|| m.swap_remove(0)))
        .filter(|m| m.len() == w * h);
    let static_mask = panel.static_mask(pixel_mask)?;
    let table = DetectorTable::build(detector, beam, static_mask.as_deref(), d_min, d_max)?;
    let geometry = index_geometry(detector, beam)?;
    Ok(Setup {
        table,
        geometry,
        source,
        data,
        images,
        trusted: (panel.trusted_range[0], panel.trusted_range[1]),
    })
}

/// The per-frame work, given a decoded image.
#[derive(Debug)]
pub struct FrameProcessor<'a> {
    pub table: &'a DetectorTable,
    pub geometry: &'a Geometry,
    pub bins: &'a RadialBins,
    pub sum_c: Vec<f64>,
    pub threshold: &'a PoissonThreshold,
    pub peaks: PeakParams,
    pub trusted: (f64, f64),
    pub map: ValueMap,
}

impl FrameProcessor<'_> {
    /// Process one image (`image` is its 0-based index, recorded in the frame).
    pub fn process(&self, image: u32, buf: &ImageBuf) -> SparseFrame {
        let t = self.table;
        let mut counts: Vec<(u32, u32)> = Vec::new();
        let mut untrusted = Vec::new();
        for (k, &p) in t.pixel.iter().enumerate() {
            let v = self.map.value(buf.get(p as usize));
            let vf = f64::from(v);
            if vf < self.trusted.0 || vf > self.trusted.1 {
                untrusted.push(k as u32);
            } else if v > 0 {
                counts.push((k as u32, v as u32));
            }
        }
        let bg = estimate(
            &counts,
            &untrusted,
            t,
            self.bins,
            &self.sum_c,
            self.threshold,
            100,
        );
        let outliers: Vec<(u32, u32, f64)> = counts
            .iter()
            .zip(&bg.outlier)
            .filter(|&(_, &o)| o)
            .map(|(&(i, k), _)| {
                let b = bg.b[self.bins.bin_of(i)];
                (i, k, t.correction[i as usize] * b)
            })
            .collect();
        let (peaks, big) = find_peaks(&outliers, t, self.geometry, self.peaks);
        let mut masked = untrusted;
        masked.extend(big);
        masked.sort_unstable();
        let mut frame = SparseFrame {
            image,
            background: bg.b,
            peaks,
            masked,
            background_iterations: bg.iterations,
            ..Default::default()
        };
        for (i, k) in counts {
            if k == 1 {
                frame.ones.push(i);
            } else {
                frame.multi.push(i);
                frame.multi_count.push(k);
            }
        }
        frame
    }
}

/// Extract every frame of `list` (or `params.images`) into a store.
pub fn extract(
    list: &ExperimentList,
    source_name: &str,
    params: &ExtractParams,
) -> Result<FrameStore, String> {
    let s = setup(list, params.d_min, params.d_max)?;
    let images: Vec<usize> = match &params.images {
        Some(ix) => {
            if let Some(&bad) = ix.iter().find(|&&i| i >= s.images.len()) {
                return Err(format!(
                    "image {bad} is beyond the imageset ({})",
                    s.images.len()
                ));
            }
            ix.clone()
        }
        None => (0..s.images.len()).collect(),
    };
    let bins = RadialBins::uniform(&s.table, params.background_bins);
    let threshold = if params.epsilon == 1e-5 {
        PoissonThreshold::lan18().clone()
    } else {
        PoissonThreshold::new(params.epsilon)
    };
    let proc = FrameProcessor {
        table: &s.table,
        geometry: &s.geometry,
        bins: &bins,
        sum_c: bins.correction_sums(&s.table),
        threshold: &threshold,
        peaks: params.peaks,
        trusted: s.trusted,
        map: s.source.value_map(),
    };

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(params.threads.max(1))
        .build()
        .map_err(|e| e.to_string())?;
    let source = &s.source;
    let (tx, rx) = crossbeam_channel::bounded::<(usize, RawChunk)>(2 * params.threads.max(1));
    let mut frames: Vec<Option<SparseFrame>> = vec![None; images.len()];
    let mut error = None;
    std::thread::scope(|scope| {
        let reader = scope.spawn(|| -> Result<(), String> {
            for (k, &i) in images.iter().enumerate() {
                let mut raw = RawChunk::default();
                source
                    .read_raw(s.images[i], &mut raw)
                    .map_err(|e| e.to_string())?;
                if tx.send((k, raw)).is_err() {
                    break;
                }
            }
            drop(tx);
            Ok(())
        });
        let results: Vec<(usize, Result<SparseFrame, String>)> = pool.install(|| {
            rx.into_iter()
                .par_bridge()
                .map_init(
                    || ImageBuf::U16(Vec::new()),
                    |buf, (k, raw)| {
                        let r = source
                            .decode_into(&raw, buf)
                            .map_err(|e| e.to_string())
                            .map(|()| proc.process(images[k] as u32, buf));
                        (k, r)
                    },
                )
                .collect()
        });
        for (k, r) in results {
            match r {
                Ok(f) => frames[k] = Some(f),
                Err(e) => {
                    error.get_or_insert(e);
                }
            }
        }
        if let Err(e) = reader.join().expect("reader thread") {
            error.get_or_insert(e);
        }
    });
    if let Some(e) = error {
        return Err(e);
    }
    let frames = frames
        .into_iter()
        .map(|f| f.ok_or("a frame was not read"))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(FrameStore {
        shape: None,
        info: StoreInfo {
            source: source_name.to_string(),
            data: s.data.display().to_string(),
            d_min: params.d_min,
            d_max: params.d_max,
            epsilon: params.epsilon,
            peak_min_pixels: params.peaks.min_pixels as u32,
            peak_max_pixels: params.peaks.max_pixels as u32,
        },
        table: s.table,
        bins,
        frames,
    })
}
