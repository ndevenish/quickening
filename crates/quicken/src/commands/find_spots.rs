//! `quicken find_spots` for serial data (PLAN M5, docs/spotfinding.md §1–2): DIALS'
//! threshold algorithms through the staged references, spots measured as
//! `dials.find_spots` measures them, written to a DIALS `.refl`.
//!
//! Each image is labelled on its own (serial data: spots are never merged across
//! images). Rotation data needs the 3D merge (M6) and is refused.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use dx2rs::ExperimentKind;
use dx2rs::image::{ImageSource, NexusImageSource};
use quicken_reflection::{Column, ReflectionTable, flags, refl};
use quicken_spotfinder::filter::SpotFilter;
use quicken_spotfinder::measure::{DialsFilter, Measured};
use quicken_spotfinder::{Dispersion, PixelMask, reference};
use rayon::prelude::*;
use tracing::info;

use super::CommandResult;
use crate::params::find_spots::{Algorithm, Params};

/// The threshold to run.
enum Threshold {
    Dispersion(Dispersion),
    DispersionExtended(Dispersion),
}

/// DIALS' dispersion parameters from PHIL (`kernel_size` is `(slow, fast)`).
fn dispersion(params: &Params) -> Result<Dispersion, String> {
    let d = &params.spotfinder.threshold.dispersion;
    let p = Dispersion {
        kernel_size: (d.kernel_size[1] as usize, d.kernel_size[0] as usize),
        sigma_background: d.sigma_background,
        sigma_strong: d.sigma_strong,
        global_threshold: d.global_threshold,
        min_local: u32::try_from(d.min_local.max(0)).map_err(|_| "min_local is too large")?,
        gain: d.gain,
    };
    p.validate()?;
    Ok(p)
}

/// Refuse parameters quicken does not implement yet, rather than ignore them.
fn check_supported(params: &Params) -> Result<(), String> {
    let s = &params.spotfinder;
    let unsupported = [
        (s.lookup.mask.is_some(), "spotfinder.lookup.mask"),
        (!s.scan_range.is_empty(), "spotfinder.scan_range"),
        (s.filter.d_min.is_some(), "spotfinder.filter.d_min"),
        (s.filter.d_max.is_some(), "spotfinder.filter.d_max"),
        (params.output.shoeboxes, "output.shoeboxes=True"),
    ];
    for (set, name) in unsupported {
        if set {
            return Err(format!("{name} is not supported yet"));
        }
    }
    if s.threshold.algorithm == Algorithm::PoissonLocal {
        return Err("find_spots supports the DIALS algorithms (dispersion, \
                    dispersion_extended) so far; poisson_local is in quicken screen"
            .into());
    }
    Ok(())
}

/// One image's result.
struct ImageResult {
    /// Index of the image in the master file.
    frame: usize,
    /// Index of the experiment it belongs to.
    experiment: usize,
    spots: Vec<Measured>,
}

pub fn run(params: &Params, inputs: &[PathBuf], nproc: Option<usize>) -> CommandResult {
    check_supported(params)?;
    let mut list = super::load_experiments(inputs)?;
    let [imageset] = &list.imagesets[..] else {
        return Err(format!(
            "find_spots needs exactly one imageset, found {}",
            list.imagesets.len()
        ));
    };
    if list
        .experiments
        .iter()
        .any(|e| list.kind(e) != ExperimentKind::Still)
    {
        return Err(
            "rotation data needs the 3D merge, which is not implemented yet (M6); \
                    find_spots handles serial (still) data"
                .into(),
        );
    }
    // Image (index in the master file) of each experiment: still scans are [k, k].
    let mut images = Vec::with_capacity(list.len());
    for (i, e) in list.experiments.iter().enumerate() {
        let scan = list
            .scan(e)
            .ok_or_else(|| format!("experiment {i} has no scan"))?;
        let k = scan.image_range[0];
        if k < 1 {
            return Err(format!(
                "experiment {i}: image range {:?}",
                scan.image_range
            ));
        }
        images.push((k - 1) as usize);
    }
    let detector = list
        .experiments
        .first()
        .and_then(|e| list.detector(e))
        .ok_or("no experiments with a detector in the input")?;
    if detector.panels.len() != 1 {
        return Err(format!(
            "find_spots supports single-panel detectors for now; this one has {} panels",
            detector.panels.len()
        ));
    }
    let panel = &detector.panels[0];
    let path = Path::new(&imageset.template);
    let source = NexusImageSource::open(path).map_err(|e| e.to_string())?;
    let (h, w) = source.shape();
    if panel.image_size != [w, h] {
        return Err(format!(
            "the panel is {:?} pixels but the images are {w}×{h}",
            panel.image_size
        ));
    }
    let nx = dx2rs::format::nxmx::Nxmx::open(path).map_err(|e| e.to_string())?;
    let pixel_mask = nx
        .static_mask()
        .map_err(|e| e.to_string())?
        .and_then(|mut m| (!m.is_empty()).then(|| m.swap_remove(0)));
    let static_mask = panel.static_mask(pixel_mask)?;
    let mut trusted = (panel.trusted_range[0], panel.trusted_range[1]);
    if let Some(v) = params.maximum_trusted_value {
        info!("Overriding maximum trusted value to {v:.1}");
        trusted.1 = v;
    }
    let mask = PixelMask {
        static_mask: static_mask.as_deref(),
        trusted_range: trusted,
    };
    let threshold = match params.spotfinder.threshold.algorithm {
        Algorithm::Dispersion => Threshold::Dispersion(dispersion(params)?),
        Algorithm::DispersionExtended => Threshold::DispersionExtended(dispersion(params)?),
        Algorithm::PoissonLocal => unreachable!("refused above"),
    };
    let f = &params.spotfinder.filter;
    let min_spot_size = match f.min_spot_size {
        Some(phil_rs::Auto::Value(v)) => v,
        _ => {
            let v = SpotFilter::auto_min_spot_size(&panel.kind);
            info!("Setting spotfinder.filter.min_spot_size={v}");
            v
        }
    };
    let filter = DialsFilter {
        min_spot_size,
        max_spot_size: f.max_spot_size.unwrap_or(u32::MAX),
        max_separation: f.max_separation,
    };
    let max_strong = f
        .max_strong_pixel_fraction
        .filter(|&x| x < 1.0)
        .map(|x| (x * (w * h) as f64).ceil() as usize);

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(nproc.unwrap_or(0))
        .build()
        .map_err(|e| e.to_string())?;
    info!(
        "Finding spots on {} images with {} threads",
        images.len(),
        pool.current_num_threads()
    );
    let map = source.value_map();
    let done = AtomicUsize::new(0);
    let start = Instant::now();
    let results: Vec<ImageResult> = pool.install(|| {
        images
            .par_iter()
            .enumerate()
            .map(|(experiment, &frame)| -> Result<ImageResult, String> {
                let buf = source
                    .image(frame)
                    .map_err(|e| format!("image {}: {e}", frame + 1))?;
                let values = map.values(&buf);
                let strong = match &threshold {
                    Threshold::Dispersion(p) => reference::dispersion_mask(&values, w, &mask, p),
                    Threshold::DispersionExtended(p) => {
                        reference::dispersion_extended_mask(&values, w, &mask, p)
                    }
                };
                let n_strong = strong.iter().filter(|&&s| s).count();
                if let Some(max) = max_strong
                    && n_strong > max
                {
                    return Err(format!(
                        "image {}: the number of strong pixels found ({n_strong}) is greater \
                         than the maximum allowed ({max}). Try changing spot finding parameters",
                        frame + 1
                    ));
                }
                let spots = reference::dials_spots(&strong, &values, w, &filter);
                let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_multiple_of(100) {
                    info!("{n} images");
                }
                Ok(ImageResult {
                    frame,
                    experiment,
                    spots,
                })
            })
            .collect::<Result<Vec<_>, String>>()
    })?;
    let elapsed = start.elapsed().as_secs_f64();
    let n_spots: usize = results.iter().map(|r| r.spots.len()).sum();
    let hits = results
        .iter()
        .filter(|r| r.spots.len() >= params.hits.min_spots as usize)
        .count();
    info!(
        "Found {n_spots} spots on {} images in {elapsed:.1} s ({:.0} images/s); {hits} images \
         with at least {} spots",
        results.len(),
        results.len() as f64 / elapsed,
        params.hits.min_spots
    );

    // DIALS orders the table by image, then by first pixel.
    let mut results = results;
    results.sort_by_key(|r| r.frame);
    let mut table = table(&results);
    for e in &mut list.experiments {
        if e.identifier.is_empty() {
            e.identifier = dx2rs::identifier::new();
        }
    }
    // As dials.find_spots: the identifier map, unless the experiments came from raw data
    // and are not saved (they would refer to nothing).
    let from_raw = !inputs[0]
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("expt"));
    if !(from_raw && params.output.experiments.is_none()) {
        table.identifiers = list
            .experiments
            .iter()
            .enumerate()
            .map(|(i, e)| (i as u64, e.identifier.clone()))
            .collect();
    }
    if let Some(out) = &params.output.experiments {
        dx2rs::serialize::write(&mut list, Path::new(out), "quicken.find_spots")
            .map_err(|e| format!("{out}: {e}"))?;
        info!("Saved {} experiments to {out}", list.len());
    }
    let out = params
        .output
        .reflections
        .as_deref()
        .unwrap_or("strong.refl");
    if n_spots == 0 {
        tracing::warn!("No reflections found");
        return Ok(());
    }
    refl::write(Path::new(out), &[table]).map_err(|e| e.to_string())?;
    info!("Saved {n_spots} reflections to {out}");
    Ok(())
}

/// The reflection table `dials.find_spots` writes (without shoeboxes).
fn table(results: &[ImageResult]) -> ReflectionTable {
    let rows = || {
        results
            .iter()
            .flat_map(|r| r.spots.iter().map(move |m| (r, m)))
    };
    let n = rows().count();
    let mut t = ReflectionTable::new();
    let mut put = |name: &str, c: Column| t.insert(name, c).expect("equal lengths");
    put(
        "bbox",
        Column::Int6(
            rows()
                .map(|(r, m)| {
                    let z = r.frame as i32;
                    let b = m.bbox.map(|v| v as i32);
                    [b[0], b[1], b[2], b[3], z, z + 1]
                })
                .collect(),
        ),
    );
    put("flags", Column::SizeT(vec![flags::STRONG; n]));
    put(
        "id",
        Column::Int(rows().map(|(r, _)| r.experiment as i32).collect()),
    );
    put(
        "intensity.sum.value",
        Column::Double(rows().map(|(_, m)| m.intensity).collect()),
    );
    put(
        "intensity.sum.variance",
        Column::Double(rows().map(|(_, m)| m.intensity_variance()).collect()),
    );
    put(
        "n_signal",
        Column::Int(rows().map(|(_, m)| m.n_signal as i32).collect()),
    );
    put("panel", Column::SizeT(vec![0; n]));
    put(
        "xyzobs.px.value",
        Column::Vec3Double(
            rows()
                .map(|(r, m)| [m.centroid[0], m.centroid[1], r.frame as f64 + 0.5])
                .collect(),
        ),
    );
    put(
        "xyzobs.px.variance",
        Column::Vec3Double(rows().map(|(_, m)| m.variance).collect()),
    );
    t
}
