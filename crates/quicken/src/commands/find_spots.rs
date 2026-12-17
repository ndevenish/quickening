//! `quicken find_spots` (PLAN M5–M7, docs/spotfinding.md §1–3): DIALS' threshold
//! algorithms through the fused kernels (`cpu::dispersion`, bit-identical to the staged
//! references), or quicken's Poisson local threshold. Spots are measured as
//! `dials.find_spots` measures them, written to a DIALS
//! `.refl`.
//!
//! Each image is thresholded and labelled in 2D on its own. Serial data: spots are
//! never merged across images. Rotation data: the 2D spots of consecutive images are
//! merged into 3D spots in image order ([`Merger`]), as DIALS' `PixelListLabeller`.

use std::path::{Path, PathBuf};
use std::time::Instant;

use dx2rs::ExperimentKind;
use dx2rs::image::{ImageBuf, RawChunk, SequentialSource, Source, ValueMap};
use quicken_integrate::{integrator::more_flags::OVERLOADED, shoebox::check_overload};
use quicken_reflection::table::{MASK_FOREGROUND, MASK_VALID, Shoebox};
use quicken_reflection::{Column, ReflectionTable, flags, refl};
use quicken_screen::{ColType, TableWriter};
use quicken_spotfinder::cpu::{self, Values};
use quicken_spotfinder::filter::SpotFilter;
use quicken_spotfinder::measure::{DialsFilter, Measured, Pixel, measure, raster_key};
use quicken_spotfinder::merge::Merger;
use quicken_spotfinder::values::Classifier;
use quicken_spotfinder::{Dispersion, PixelMask, PoissonLocal, reference};
use rayon::prelude::*;
use tracing::info;

use super::CommandResult;
use crate::params::find_spots::{Algorithm, Params};

/// The threshold to run.
enum Threshold {
    Dispersion { params: Dispersion, extended: bool },
    PoissonLocal(PoissonLocal),
}

/// DIALS' dispersion parameters from PHIL (`kernel_size` is `(slow, fast)`); also used
/// by `screen`.
pub(crate) fn dispersion(d: &crate::params::find_spots::Dispersion) -> Result<Dispersion, String> {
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

/// Shared PHIL conversion for the screening and integration thresholds.
pub(crate) fn poisson_local(
    pl: &crate::params::find_spots::PoissonLocal,
) -> Result<PoissonLocal, String> {
    let p = PoissonLocal {
        kernel_size: (pl.kernel_size[1] as usize, pl.kernel_size[0] as usize),
        sigma_strong: pl.sigma_strong,
        gain: pl.gain.unwrap_or(1.0),
        min_local: pl.min_local,
        min_count: pl.min_count,
    };
    p.validate()?;
    Ok(p)
}

/// Refuse parameters quicken does not implement yet, rather than ignore them.
fn check_supported(params: &Params) -> Result<(), String> {
    let s = &params.spotfinder;
    if !s.scan_range.is_empty() {
        return Err("spotfinder.scan_range is not supported yet".into());
    }
    Ok(())
}

/// What one image gives.
enum Found {
    /// Serial: the image's measured, filtered spots (and their shoeboxes, if wanted).
    Spots(Vec<Spot>, Vec<Shoebox>),
    /// Rotation: the image's 2D spots, still to be merged across images.
    Pixels(Vec<Vec<Pixel<f32>>>),
}

/// One image's result.
struct ImageResult {
    /// Index of the image in the master file.
    frame: usize,
    found: Found,
}

/// A measured spot and the experiment it belongs to.
#[derive(Clone, Copy)]
struct Spot {
    experiment: usize,
    measured: Measured,
    overloaded: bool,
}

/// A rotation spot: its first pixel (for DIALS' order), the spot, and its shoebox.
type RotationSpot = ((u32, u32, u32), Spot, Option<Shoebox>);

pub fn run(params: &Params, inputs: &[PathBuf], nproc: Option<usize>) -> CommandResult {
    check_supported(params)?;
    let mut list = super::load_experiments(inputs)?;
    if list.imagesets.is_empty() {
        return Err("no imagesets in the input".into());
    }
    for imageset in &list.imagesets {
        if imageset.gain.as_ref().is_some_and(|p| !p.is_empty())
            || imageset.pedestal.as_ref().is_some_and(|p| !p.is_empty())
        {
            return Err("find_spots supports scalar panel gain and pedestal only. The imageset specifies a per-pixel gain or pedestal map.".into());
        }
    }
    // `--nproc`, else `spotfinder.mp.nproc` (`nproc=…` as DIALS users type it).
    let nproc = nproc.or(match params.spotfinder.mp.nproc {
        Some(phil_rs::Auto::Value(n)) => Some(n),
        _ => None,
    });
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(nproc.unwrap_or(0))
        .build()
        .map_err(|e| e.to_string())?;
    let mut hits_out = params
        .output
        .hits
        .as_deref()
        .map(|p| TableWriter::with_columns(Path::new(p), hit_columns()))
        .transpose()?;
    let mut spots_out = params
        .output
        .spots
        .as_deref()
        .map(|p| TableWriter::with_columns(Path::new(p), spot_columns()))
        .transpose()?;
    let start = Instant::now();
    // Each imageset in turn (e.g. several sweeps), experiments numbered as in `list`.
    let mut spots: Vec<Spot> = Vec::new();
    let mut shoeboxes: Vec<Shoebox> = Vec::new();
    let mut n_images = 0;
    for i in 0..list.imagesets.len() {
        let found = find_imageset(params, &list, i, &pool, &mut hits_out, &mut spots_out)?;
        spots.extend(found.spots);
        shoeboxes.extend(found.shoeboxes);
        n_images += found.n_images;
    }
    let want_shoeboxes = params.output.shoeboxes;
    let elapsed = start.elapsed().as_secs_f64();
    let n_spots = spots.len();
    let mut per_image: std::collections::HashMap<(usize, usize), usize> = Default::default();
    for s in &spots {
        *per_image
            .entry((s.experiment, s.measured.image()))
            .or_default() += 1;
    }
    let hits = per_image
        .values()
        .filter(|&&n| n >= params.hits.min_spots as usize)
        .count();
    info!(
        "Found {n_spots} spots on {n_images} images in {elapsed:.1} s ({:.0} images/s); {hits} images \
         with at least {} spots",
        n_images as f64 / elapsed,
        params.hits.min_spots
    );
    for (t, what) in [(hits_out, "hits"), (spots_out, "spots")] {
        if let Some(t) = t {
            let n = t.finish()?;
            info!("Wrote {n} rows to the {what} table");
        }
    }

    let mut table = table(&spots);
    if want_shoeboxes {
        table
            .insert("shoebox", Column::Shoebox(shoeboxes))
            .map_err(|e| format!("shoeboxes: {e}"))?;
    }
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
        dx2rs::serialize::write(
            &mut list,
            Path::new(out),
            "quicken.find_spots",
            crate::VERSION,
        )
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
    let write_started = std::env::var_os("QUICKEN_INDEX_PROFILE")
        .is_some()
        .then(Instant::now);
    refl::write(Path::new(out), &[table]).map_err(|e| e.to_string())?;
    if let Some(t) = write_started {
        info!(
            "index profile write_strong_s={:.6}",
            t.elapsed().as_secs_f64()
        );
    }
    info!("Saved {n_spots} reflections to {out}");
    Ok(())
}

/// The spots of one imageset's experiments.
struct ImagesetSpots {
    spots: Vec<Spot>,
    shoeboxes: Vec<Shoebox>,
    n_images: usize,
}

/// Find the spots on imageset `iset` of `list` (its experiments only), writing the
/// per-image table rows as images finish.
fn find_imageset(
    params: &Params,
    list: &dx2rs::ExperimentList,
    iset: usize,
    pool: &rayon::ThreadPool,
    hits_out: &mut Option<TableWriter>,
    spots_out: &mut Option<TableWriter>,
) -> Result<ImagesetSpots, String> {
    let (source, mask) = Source::open(list, iset).map_err(|e| e.to_string())?;
    match source {
        Source::Nexus(n) => {
            find_with_source(params, list, iset, pool, hits_out, spots_out, *n, mask)
        }
        Source::Files(f) => {
            find_with_source(params, list, iset, pool, hits_out, spots_out, f, mask)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn find_with_source(
    params: &Params,
    list: &dx2rs::ExperimentList,
    iset: usize,
    pool: &rayon::ThreadPool,
    hits_out: &mut Option<TableWriter>,
    spots_out: &mut Option<TableWriter>,
    source: impl SequentialSource,
    pixel_mask: Option<Vec<bool>>,
) -> Result<ImagesetSpots, String> {
    let imageset = &list.imagesets[iset];
    let experiments: Vec<usize> = (0..list.len())
        .filter(|&i| list.experiments[i].imageset == Some(iset))
        .collect();
    let rotation = experiments
        .iter()
        .any(|&i| list.kind(&list.experiments[i]) == ExperimentKind::Rotation);
    if rotation && experiments.len() != 1 {
        return Err(format!(
            "rotation data: find_spots handles one sweep per imageset, found {} experiments \
             on imageset {}",
            experiments.len(),
            iset + 1
        ));
    }
    // Images (indices in the master file) and the experiment each belongs to: a still
    // scan is [k, k], a sweep [first, last].
    let mut images = Vec::new();
    for &i in &experiments {
        let e = &list.experiments[i];
        let scan = list
            .scan(e)
            .ok_or_else(|| format!("experiment {i} has no scan"))?;
        let [first, last] = scan.image_range;
        if first < 1 || last < first {
            return Err(format!(
                "experiment {i}: image range {:?}",
                scan.image_range
            ));
        }
        images.extend((first - 1..last).map(|k| (i, k as usize)));
    }
    if images.is_empty() {
        return Ok(ImagesetSpots {
            spots: Vec::new(),
            shoeboxes: Vec::new(),
            n_images: 0,
        });
    }
    let detector = list
        .detector(&list.experiments[experiments[0]])
        .ok_or("no experiments with a detector in the input")?;
    if detector.panels.len() != 1 {
        return Err(format!(
            "find_spots supports single-panel detectors for now; this one has {} panels",
            detector.panels.len()
        ));
    }
    let panel = &detector.panels[0];
    let path = Path::new(&imageset.template);

    // Fail now, not partway through: the experiments ask for images the data lacks.
    if let Some(&(_, k)) = images.iter().max_by_key(|&&(_, k)| k)
        && k >= source.n_images()
    {
        return Err(format!(
            "{}: the experiments use image {} but the data holds {} images",
            path.display(),
            k + 1,
            source.n_images()
        ));
    }
    let (h, w) = source.shape();
    if panel.image_size != [w, h] {
        return Err(format!(
            "the panel is {:?} pixels but the images are {w}×{h}",
            panel.image_size
        ));
    }

    let external: Vec<&Path> = [
        imageset.mask.as_deref(),
        params.spotfinder.lookup.mask.as_deref(),
    ]
    .into_iter()
    .flatten()
    .map(Path::new)
    .collect();
    let mut static_mask =
        super::with_external_masks(panel.static_mask(pixel_mask)?, &external, (w, h))?;
    let f = &params.spotfinder.filter;
    if f.d_min.is_some() || f.d_max.is_some() || !f.resolution_range.is_empty() {
        let s0 = list
            .beam(&list.experiments[experiments[0]])
            .map(|b| b.s0())
            .ok_or("resolution masking requires an experiment with a beam")?;
        let masked = resolution_mask(
            panel,
            s0,
            f.d_min,
            f.d_max,
            &f.resolution_range,
            static_mask.get_or_insert_with(|| vec![true; w * h]),
        )?;
        info!(
            "Resolution mask (d_min {:?}, d_max {:?}, excluded ranges {:?} Å): {masked} pixels",
            f.d_min, f.d_max, f.resolution_range
        );
    }
    let mut trusted = (panel.trusted_range[0], panel.trusted_range[1]);
    if let Some(v) = params.maximum_trusted_value {
        info!("Overriding maximum trusted value to {v:.1}");
        trusted.1 = v;
    }
    let mask = PixelMask {
        static_mask: static_mask.as_deref(),
        trusted_range: trusted,
    };
    let th = &params.spotfinder.threshold;
    let threshold = match th.algorithm {
        Algorithm::Dispersion | Algorithm::DispersionExtended => Threshold::Dispersion {
            params: dispersion(&th.dispersion)?,
            extended: th.algorithm == Algorithm::DispersionExtended,
        },
        Algorithm::PoissonLocal => Threshold::PoissonLocal(poisson_local(&th.poisson_local)?),
    };
    let f = &params.spotfinder.filter;
    let min_spot_size = match f.min_spot_size {
        Some(phil_rs::Auto::Value(v)) => v,
        _ => {
            // DIALS resolves Auto once from the first detector for the entire run.
            let first = list
                .experiments
                .first()
                .and_then(|e| list.detector(e))
                .and_then(|d| d.panels.first())
                .unwrap_or(panel);
            let v = SpotFilter::auto_min_spot_size(&first.kind);
            info!("Setting spotfinder.filter.min_spot_size={v}");
            v
        }
    };
    let want_shoeboxes = params.output.shoeboxes;
    let filter = DialsFilter {
        min_spot_size,
        max_spot_size: f.max_spot_size.unwrap_or(u32::MAX),
        max_separation: f.max_separation,
    };
    let max_strong = f
        .max_strong_pixel_fraction
        .filter(|&x| x < 1.0)
        .map(|x| (x * (w * h) as f64).ceil() as usize);

    info!(
        "Finding spots on {} images with {} threads",
        images.len(),
        pool.current_num_threads()
    );
    let map = source.value_map();
    let corrections: Vec<_> = list
        .experiments
        .iter()
        .map(|e| {
            let panel = list.detector(e).map_or(panel, |d| d.panel(0));
            let (gain, pedestal) = panel.pixel_correction();
            (gain != 1.0 || pedestal != 0.0).then_some((gain, pedestal))
        })
        .collect();
    let s0: Vec<_> = list
        .experiments
        .iter()
        .map(|e| list.beam(e).map(|b| b.s0()))
        .collect();
    let classifier = super::screen::classifier(&source, trusted);
    // Images are split into this many row bands, thresholded in parallel, when there
    // are too few images to keep every thread busy (docs/spotfinding.md §3.2).
    let threads = pool.current_num_threads();
    let min_band = match &threshold {
        Threshold::Dispersion { params, extended } => {
            (4 * cpu::dispersion::halo(params, *extended)).max(64)
        }
        Threshold::PoissonLocal(_) => h,
    };
    let bands_for = |n_images: usize| {
        (2 * threads)
            .div_ceil(n_images)
            .clamp(1, (h / min_band).max(1))
    };
    let process = |experiment: usize, frame: usize, bands: usize| -> Result<ImageResult, String> {
        let z = frame as u32;
        // Buffers taken from this thread's pool and returned at the end: the decode and
        // the bands run parallel jobs, and a thread may pick up another image while it
        // waits for them.
        let (mut raw, mut image) = BUFFERS.with_borrow_mut(|b| {
            let image = std::mem::replace(&mut b.image, ImageBuf::U16(Vec::new()));
            (std::mem::take(&mut b.raw), image)
        });
        let err = |e: dx2rs::image::ImageError| format!("image {}: {e}", frame + 1);
        source.read_raw(frame, &mut raw).map_err(err)?;
        let correction = corrections[experiment];
        if matches!(threshold, Threshold::Dispersion { .. })
            && !(matches!(threshold, Threshold::Dispersion { extended: true, .. })
                && correction.is_some())
        {
            source
                .decode_into_parts(&raw, &mut image, bands)
                .map_err(err)?;
        }
        let check_strong = |n_strong| {
            if let Some(max) = max_strong
                && n_strong > max
            {
                return Err(format!(
                    "image {}: the number of strong pixels found ({n_strong}) is greater \
                 than the maximum allowed ({max}). Try changing spot finding parameters",
                    frame + 1
                ));
            }
            Ok(())
        };
        let spots = match (&threshold, correction) {
            (Threshold::Dispersion { params, extended }, None) => {
                let band = |rows: std::ops::Range<usize>| {
                    let mut pixels = Vec::new();
                    let counts = SCRATCH.with_borrow_mut(|scratch| {
                        strong_pixels(
                            &image,
                            &map,
                            classifier.as_ref(),
                            w,
                            rows,
                            z,
                            &mask,
                            params,
                            *extended,
                            scratch,
                            &mut pixels,
                        )
                    });
                    (pixels, counts.n_strong)
                };
                let (pixels, n) = if bands == 1 {
                    band(0..h)
                } else {
                    // Bands in order: their pixels concatenate in raster order.
                    let parts: Vec<_> = (0..bands)
                        .into_par_iter()
                        .map(|i| band(i * h / bands..(i + 1) * h / bands))
                        .collect();
                    let n = parts.iter().map(|(_, n)| n).sum();
                    (parts.into_iter().flat_map(|(px, _)| px).collect(), n)
                };
                let pixels: Vec<_> = pixels
                    .into_iter()
                    .map(|(x, y, z, v)| (x, y, z, v as f32))
                    .collect();
                check_strong(n)?;
                reference::label_3d(&pixels)
            }
            (Threshold::PoissonLocal(params), correction) => {
                let mut chunk = source.pixels(&raw, &mut image).map_err(err)?;
                let (spots, n) = cpu::poisson_components(
                    (h, w),
                    z,
                    || chunk().map(|stored| map.value(stored)),
                    &mask,
                    correction.unwrap_or((1.0, 0.0)),
                    params,
                )
                .map_err(err)?;
                check_strong(n)?;
                spots
            }
            (
                Threshold::Dispersion {
                    params,
                    extended: true,
                },
                Some(correction),
            ) => {
                let mut chunk = source.pixels(&raw, &mut image).map_err(err)?;
                let (spots, n) = cpu::corrected_extended_components(
                    (h, w),
                    z,
                    || chunk().map(|stored| map.value(stored)),
                    &mask,
                    correction,
                    params,
                )
                .map_err(err)?;
                check_strong(n)?;
                spots
            }
            (Threshold::Dispersion { params, extended }, Some((gain, pedestal))) => {
                let mut valid = Vec::with_capacity(w * h);
                let values: Vec<_> = (0..w * h)
                    .map(|i| {
                        let raw = map.value(image.get(i));
                        valid.push(mask.valid(i, raw));
                        (f64::from(raw) - pedestal) / gain
                    })
                    .collect();
                let strong =
                    reference::corrected_dispersion_mask(&values, &valid, w, params, *extended);
                let pixels: Vec<_> = strong
                    .iter()
                    .enumerate()
                    .filter(|&(_, &is_strong)| is_strong)
                    .map(|(i, _)| ((i % w) as u32, (i / w) as u32, z, values[i] as f32))
                    .collect();
                let n = pixels.len();
                check_strong(n)?;
                reference::label_3d(&pixels)
            }
        };
        BUFFERS.with_borrow_mut(|b| *b = Buffers { raw, image });

        let found = if rotation {
            Found::Pixels(spots)
        } else {
            let (spots, shoeboxes): (Vec<_>, Vec<_>) = spots
                .iter()
                .filter(|p| filter.size_ok(p.len()))
                .map(|p| (p, measure(p)))
                .filter(|(_, m)| filter.accepts(m))
                .map(|(p, m)| finish_spot(experiment, p, m, trusted.1, want_shoeboxes))
                .unzip();
            Found::Spots(spots, shoeboxes.into_iter().flatten().collect())
        };
        Ok(ImageResult { frame, found })
    };
    // Per-image table rows; for rotation data a spot counts on the image of its centroid.
    let mut write_rows = |frame: usize, spots: &[Spot]| -> Result<(), String> {
        if let Some(t) = hits_out {
            let experiment = spots.first().map_or(0, |s| s.experiment);
            let d_min = s0[experiment].map_or(f64::NAN, |s0| {
                spots
                    .iter()
                    .map(|s| {
                        panel.resolution_at_pixel(
                            s0,
                            [s.measured.centroid[0], s.measured.centroid[1]],
                        )
                    })
                    .fold(f64::NAN, f64::min)
            });
            let n = spots.len();
            t.push_values(&[
                (frame + 1) as f64,
                n as f64,
                spots.iter().map(|s| s.measured.intensity).sum(),
                d_min,
                f64::from(u8::from(n >= params.hits.min_spots as usize)),
            ])?;
        }
        if let Some(t) = spots_out {
            for s in spots {
                t.push_values(&spot_row(s))?;
            }
        }
        Ok(())
    };
    // Spots in DIALS' order, with the first pixel of each rotation spot for sorting.
    let mut spots: Vec<Spot> = Vec::new();
    let mut shoeboxes: Vec<Shoebox> = Vec::new();
    let mut rotation_spots: Vec<RotationSpot> = Vec::new();
    let mut merger = Merger::new();
    let measure_rotation = |done: Vec<Vec<Pixel<f32>>>, out: &mut Vec<_>| {
        let measured: Vec<_> = pool.install(|| {
            done.par_iter()
                .filter(|p| filter.size_ok(p.len()))
                .map(|p| (p, raster_key(&p[0]), measure(p)))
                .filter(|(_, _, m)| filter.accepts(m))
                .map(|(p, k, m)| {
                    let (spot, shoebox) =
                        finish_spot(experiments[0], p, m, trusted.1, want_shoeboxes);
                    (k, spot, shoebox)
                })
                .collect()
        });
        out.extend(measured);
    };
    let mut n_images = 0;
    // Ordered chunks, so the tables are written in image order as images finish.
    let chunk = 4 * pool.current_num_threads();
    let mut last_report = Instant::now();
    for block in images.chunks(chunk) {
        let bands = bands_for(block.len());
        let mut block_results = pool.install(|| {
            block
                .par_iter()
                .map(|&(experiment, frame)| process(experiment, frame, bands))
                .collect::<Result<Vec<_>, String>>()
        })?;
        block_results.sort_by_key(|r| r.frame);
        for r in block_results {
            match r.found {
                Found::Spots(found, sb) => {
                    write_rows(r.frame, &found)?;
                    spots.extend(found);
                    shoeboxes.extend(sb);
                }
                Found::Pixels(found) => {
                    let done = merger.push(r.frame as u32, found);
                    measure_rotation(done, &mut rotation_spots);
                }
            }
        }
        n_images += block.len();
        if last_report.elapsed().as_secs_f64() >= 5.0 {
            last_report = Instant::now();
            info!("{n_images}/{} images", images.len());
        }
    }
    if rotation {
        measure_rotation(std::mem::take(&mut merger).finish(), &mut rotation_spots);
        // DIALS numbers 3D spots by their first pixel.
        rotation_spots.sort_unstable_by_key(|(k, _, _)| *k);
        let (s, sb): (Vec<Spot>, Vec<Option<Shoebox>>) =
            rotation_spots.into_iter().map(|(_, s, sb)| (s, sb)).unzip();
        spots = s;
        shoeboxes = sb.into_iter().flatten().collect();
        let mut by_image = vec![Vec::new(); images.len()];
        let first = images[0].1;
        for s in &spots {
            by_image[s.measured.image() - first].push(*s);
        }
        for (k, image_spots) in by_image.iter().enumerate() {
            write_rows(first + k, image_spots)?;
        }
    }
    Ok(ImagesetSpots {
        spots,
        shoeboxes,
        n_images,
    })
}

/// Per-thread buffers, reused from image to image (`decode_into` sets the image type).
/// Taken out for the duration of an image, never held borrowed across parallel jobs (a
/// thread that picks up another image while waiting would find them borrowed);
/// `SCRATCH` is borrowed only inside a band's kernel.
struct Buffers {
    raw: RawChunk,
    image: ImageBuf,
}

thread_local! {
    static BUFFERS: std::cell::RefCell<Buffers> = std::cell::RefCell::new(Buffers {
        raw: RawChunk::default(),
        image: ImageBuf::U16(Vec::new()),
    });
    static SCRATCH: std::cell::RefCell<cpu::dispersion::Scratch> = Default::default();
}

/// The fused DIALS threshold on the rows `rows` of a decoded image: their strong
/// pixels, in raster order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn strong_pixels(
    image: &ImageBuf,
    map: &ValueMap,
    classifier: Option<&Classifier>,
    width: usize,
    rows: std::ops::Range<usize>,
    z: u32,
    mask: &PixelMask,
    p: &Dispersion,
    extended: bool,
    scratch: &mut cpu::dispersion::Scratch,
    out: &mut Vec<Pixel>,
) -> cpu::dispersion::Counts {
    use cpu::dispersion::dispersion_rows as dispersion;
    match (image, classifier) {
        (ImageBuf::U16(v), Some(c)) => dispersion(
            v,
            width,
            rows.clone(),
            z,
            Values::<fn(u16) -> i32>::Classified(c),
            mask,
            p,
            extended,
            scratch,
            out,
        ),
        (ImageBuf::U16(v), None) => dispersion(
            v,
            width,
            rows.clone(),
            z,
            Values::Map(|x: u16| map.value(u32::from(x))),
            mask,
            p,
            extended,
            scratch,
            out,
        ),
        (ImageBuf::U32(v), Some(c)) => dispersion(
            v,
            width,
            rows.clone(),
            z,
            Values::<fn(u32) -> i32>::Classified(c),
            mask,
            p,
            extended,
            scratch,
            out,
        ),
        (ImageBuf::U32(v), None) => dispersion(
            v,
            width,
            rows.clone(),
            z,
            Values::Map(|x: u32| map.value(x)),
            mask,
            p,
            extended,
            scratch,
            out,
        ),
    }
}

/// Mask (set `false`) the pixels whose resolution at the pixel centre is at most
/// `d_min`, at least `d_max`, or inside an excluded range, as DIALS'
/// `ResolutionMaskGenerator` (parallax-corrected
/// pixel positions; at a pixel whose centre is on the beam, its corner). Returns the
/// number of pixels masked that were not already.
fn resolution_mask(
    panel: &dx2rs::Panel,
    s0: [f64; 3],
    d_min: Option<f64>,
    d_max: Option<f64>,
    resolution_ranges: &[[f64; 2]],
    mask: &mut [bool],
) -> Result<usize, String> {
    if let (Some(lo), Some(hi)) = (d_min, d_max)
        && lo > hi
    {
        return Err(format!(
            "d_min = {lo} > d_max = {hi}: no spots would be found"
        ));
    }
    let excluded = resolution_ranges
        .iter()
        .map(|&[a, b]| {
            if !a.is_finite() || !b.is_finite() || a == b {
                return Err(format!(
                    "spotfinder.filter.resolution_range needs two distinct finite bounds: {a} {b}"
                ));
            }
            Ok(a.min(b)..=a.max(b))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let parallax = match panel.px_mm_strategy {
        dx2rs::PxMmStrategy::ParallaxCorrectedPxMmStrategy => Some((panel.mu, panel.thickness)),
        dx2rs::PxMmStrategy::SimplePxMmStrategy => None,
    };
    let p = quicken_index::detector::Panel::new(
        panel.origin,
        panel.fast_axis,
        panel.slow_axis,
        panel.pixel_size,
        panel.image_size,
        parallax,
    )?;
    let k = (s0[0] * s0[0] + s0[1] * s0[1] + s0[2] * s0[2]).sqrt();
    let d_at = |px: [f64; 2]| {
        let v = p.mm_to_lab(p.px_to_mm(px));
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let r = [0, 1, 2].map(|i| v[i] / n * k - s0[i]);
        (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt()
    };
    let w = panel.image_size[0];
    let mut n = 0;
    for (idx, m) in mask.iter_mut().enumerate() {
        let (i, j) = ((idx % w) as f64, (idx / w) as f64);
        let mut len = d_at([i + 0.5, j + 0.5]);
        if len == 0.0 {
            len = d_at([i + 1.0, j + 1.0]);
        }
        let d = 1.0 / len;
        let out = d_min.is_some_and(|lo| d <= lo)
            || d_max.is_some_and(|hi| hi <= d && d <= (hi + 1.0).max(1e9))
            || excluded.iter().any(|range| range.contains(&d));
        if out && *m {
            *m = false;
            n += 1;
        }
    }
    Ok(n)
}

/// Apply DIALS' overload check after measurement. A corrected value can exceed the
/// detector maximum even when the raw pixel passed the trusted-range check.
fn finish_spot(
    experiment: usize,
    pixels: &[Pixel<f32>],
    mut measured: Measured,
    trusted_max: f64,
    want_shoebox: bool,
) -> (Spot, Option<Shoebox>) {
    let overloaded_count = pixels
        .iter()
        .filter(|p| f64::from(p.3) > trusted_max)
        .count();
    measured.n_signal -= overloaded_count as u32;
    let overloaded = overloaded_count != 0;
    let shoebox = want_shoebox.then(|| {
        let mut sb = shoebox(pixels, &measured);
        if overloaded {
            check_overload(&mut sb, trusted_max);
        }
        sb
    });
    (
        Spot {
            experiment,
            measured,
            overloaded,
        },
        shoebox,
    )
}

/// A spot's shoebox as DIALS' spotfinding makes it (`PixelListShoeboxCreator`): its
/// bounding box, the spot's pixel values with mask Valid | Foreground, zero elsewhere,
/// and a zero background. Single-panel detectors (panel 0).
fn shoebox(pixels: &[Pixel<f32>], m: &Measured) -> Shoebox {
    let [x0, x1, y0, y1, z0, z1] = m.bbox;
    let (w, h) = ((x1 - x0) as usize, (y1 - y0) as usize);
    let n = w * h * (z1 - z0) as usize;
    let mut data = vec![0f32; n];
    let mut mask = vec![0u8; n];
    for &(x, y, z, v) in pixels {
        let i = ((z - z0) as usize * h + (y - y0) as usize) * w + (x - x0) as usize;
        data[i] = v;
        mask[i] = MASK_VALID | MASK_FOREGROUND;
    }
    Shoebox {
        panel: 0,
        bbox: m.bbox.map(|v| v as i32),
        data,
        background: vec![0.0; n],
        mask,
    }
}

/// The reflection table `dials.find_spots` writes (shoeboxes are added separately).
fn table(spots: &[Spot]) -> ReflectionTable {
    let n = spots.len();
    let mut t = ReflectionTable::new();
    let mut put = |name: &str, c: Column| t.insert(name, c).expect("equal lengths");
    put(
        "bbox",
        Column::Int6(
            spots
                .iter()
                .map(|s| s.measured.bbox.map(|v| v as i32))
                .collect(),
        ),
    );
    put(
        "flags",
        Column::SizeT(
            spots
                .iter()
                .map(|s| flags::STRONG | if s.overloaded { OVERLOADED } else { 0 })
                .collect(),
        ),
    );
    put(
        "id",
        Column::Int(spots.iter().map(|s| s.experiment as i32).collect()),
    );
    put(
        "intensity.sum.value",
        Column::Double(spots.iter().map(|s| s.measured.intensity).collect()),
    );
    put(
        "intensity.sum.variance",
        Column::Double(
            spots
                .iter()
                .map(|s| s.measured.intensity_variance())
                .collect(),
        ),
    );
    put(
        "n_signal",
        Column::Int(spots.iter().map(|s| s.measured.n_signal as i32).collect()),
    );
    put("panel", Column::SizeT(vec![0; n]));
    put(
        "xyzobs.px.value",
        Column::Vec3Double(spots.iter().map(|s| s.measured.centroid).collect()),
    );
    put(
        "xyzobs.px.variance",
        Column::Vec3Double(spots.iter().map(|s| s.measured.variance).collect()),
    );
    t
}

/// Columns of the per-image hit table (`output.hits`).
pub(crate) fn hit_columns() -> Vec<(String, ColType)> {
    [
        ("image", ColType::U32),
        ("n_spots", ColType::U32),
        ("total_intensity", ColType::F64),
        ("d_min", ColType::F64),
        ("is_hit", ColType::U32),
    ]
    .into_iter()
    .map(|(n, t)| (n.to_string(), t))
    .collect()
}

/// Columns of the flat spot table (`output.spots`): the `.refl` columns, vectors split.
pub(crate) fn spot_columns() -> Vec<(String, ColType)> {
    let mut c = vec![
        ("image".to_string(), ColType::U32),
        ("id".to_string(), ColType::I32),
        ("panel".to_string(), ColType::U64),
    ];
    for b in ["x0", "x1", "y0", "y1", "z0", "z1"] {
        c.push((format!("bbox.{b}"), ColType::I32));
    }
    c.push(("n_signal".into(), ColType::I32));
    c.push(("intensity.sum.value".into(), ColType::F64));
    c.push(("intensity.sum.variance".into(), ColType::F64));
    for v in ["xyzobs.px.value", "xyzobs.px.variance"] {
        for a in ["x", "y", "z"] {
            c.push((format!("{v}.{a}"), ColType::F64));
        }
    }
    c
}

/// One spot as a row of [`spot_columns`], with the same values as the `.refl`; `image`
/// is the image holding the centroid.
fn spot_row(spot: &Spot) -> Vec<f64> {
    let m = &spot.measured;
    let mut row = vec![(m.image() + 1) as f64, spot.experiment as f64, 0.0];
    row.extend(m.bbox.map(f64::from));
    row.extend([f64::from(m.n_signal), m.intensity, m.intensity_variance()]);
    row.extend(m.centroid);
    row.extend(m.variance);
    row
}
