//! `quicken screen`: rapid per-frame screening (docs/spotfinding.md §4, M4).
//!
//! Pipeline (docs/ingest.md §1): one reader thread reads raw chunks (all HDF5 calls)
//! into a bounded channel; rayon workers decode and run the fused threshold+label
//! kernel; the collector writes rows in image order and evaluates the selection.
//!
//! With a table (`.parquet`, `.csv`) as input, only the selection runs.

use std::collections::BTreeMap;
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use dx2rs::image::{ImageBuf, ImageSource, NexusImageSource, PixelType, RawChunk, ValueMap};
use dx2rs::{Detector, ExperimentList};
use indicatif::{ProgressBar, ProgressDrawTarget, ProgressState, ProgressStyle};
use quicken_screen::background::{self, BackgroundSum};
use quicken_screen::beam::{self, SpotCloud};
use quicken_screen::hot::{self, StrongCounts};
use quicken_screen::render::{self, ResolutionRing};
use quicken_screen::rings::{FrameRings, Profile, RingGeometry, RingParams};
use quicken_screen::{COLUMNS, ColType, Expr, FrameRow, Table, TableWriter, frames, shape};
use quicken_spotfinder::cpu::Values;
use quicken_spotfinder::filter::SpotFilter;
use quicken_spotfinder::values::Classifier;
use quicken_spotfinder::{Dispersion, ImageSpots, PixelMask, PoissonLocal, cpu, label};
use rayon::prelude::*;
use tracing::{info, warn};

use super::CommandResult;
use crate::params::screen::{Algorithm, ImageFormat, ImagesWhich, Params, PrintTable};

fn is_table(p: &Path) -> bool {
    p.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "parquet" | "pq" | "csv"))
}

/// The table's columns: when screening several files, `file` (the input's 1-based
/// position on the command line) comes first.
fn table_columns(multi: bool) -> Vec<&'static str> {
    multi.then_some("file").into_iter().chain(COLUMNS).collect()
}

/// Column `i` of [`table_columns`] for a row of input `file` (`Some` with several files).
fn row_value(file: Option<u32>, row: &FrameRow, i: usize) -> f64 {
    match file {
        Some(f) if i == 0 => f64::from(f),
        Some(_) => row.get(i - 1),
        None => row.get(i),
    }
}

/// The per-pixel strong-frame counts shared by all the files screened, for hot pixels.
struct HotCounts {
    counts: Arc<StrongCounts>,
    /// (height, width) of the images.
    shape: (usize, usize),
}

pub fn run(params: &Params, inputs: &[PathBuf], nproc: Option<usize>) -> CommandResult {
    let no_select = params.select.is_none();
    if params.output.selected.is_some() && no_select {
        return Err("output.selected needs a 'select' expression".into());
    }
    if params.output.nxs.is_some() && no_select {
        return Err("output.nxs needs a 'select' expression".into());
    }
    if params.output.print_table == Some(PrintTable::Selected) && no_select {
        return Err("print_table=selected needs a 'select' expression".into());
    }
    if params.output.images.is_some() && params.images.which == ImagesWhich::Selected && no_select {
        return Err("images.which=selected needs a 'select' expression".into());
    }
    if inputs.iter().any(|p| is_table(p)) {
        let [one] = inputs else {
            return Err("a table input must be the only input".into());
        };
        for (name, set) in [
            ("output.nxs", params.output.nxs.is_some()),
            ("output.images", params.output.images.is_some()),
            ("output.overlays", params.output.overlays.is_some()),
        ] {
            if set {
                return Err(format!("{name} needs the image data as input, not a table"));
            }
        }
        return select_from_table(one, params);
    }
    let multi = inputs.len() > 1;
    let names = table_columns(multi);
    let select = params
        .select
        .as_deref()
        .map(|s| Expr::parse(s, &names).map_err(|e| format!("select: {e}")))
        .transpose()?;
    if inputs.is_empty() {
        return Err("no input file given".into());
    }
    if multi {
        check_multi(params, inputs)?;
    }
    let threads =
        nproc.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
    let mut writer = params
        .output
        .table
        .as_deref()
        .map(|t| {
            let types = multi
                .then(|| ("file".to_string(), ColType::U32))
                .into_iter()
                .chain(quicken_screen::table::frame_columns())
                .collect();
            TableWriter::with_columns(Path::new(t), types)
        })
        .transpose()?;
    // The images passing `select`, per file.
    let mut selected: Vec<(String, Vec<u32>)> = Vec::new();
    // Kept for printing at the end, column-major as `Table`.
    let mut kept = Table {
        names: names.iter().map(|c| c.to_string()).collect(),
        columns: vec![Vec::new(); names.len()],
    };
    let mut pass = Vec::new();
    let progress = if select.is_some() {
        Progress::FramesAndHits
    } else {
        Progress::Frames
    };
    let mut overlays = params
        .output
        .overlays
        .as_deref()
        .map(|p| OverlayWriter::create(Path::new(p)))
        .transpose()?;
    let mut hot: Option<HotCounts> = None;
    let mut cells = super::cells::Collector::new(params)?;
    let mut n_frames = 0usize;
    let start = Instant::now();
    // All the models first, so a file that can't be screened with the others is refused
    // before any screening.
    let lists = inputs
        .iter()
        .map(|i| super::load_experiments(std::slice::from_ref(i)))
        .collect::<Result<Vec<_>, _>>()?;
    if params.hot_pixels.fraction.is_some() {
        check_same_size(inputs, &lists)?;
    }
    for (k, list) in lists.iter().enumerate() {
        let file = multi.then_some(k as u32 + 1);
        let mut job = Job::for_file(list, params, file)?;
        if params.output.nxs.is_some() && job.rotation {
            return Err(
                "output.nxs: a subset of a rotation sweep is not a valid sweep; \
                        it is written for serial and grid-scan data only"
                    .into(),
            );
        }
        // One count over all the files (the same size: check_same_size).
        if let Some(c) = &job.strong_counts {
            let shape = job.source.shape();
            match &hot {
                None => {
                    hot = Some(HotCounts {
                        counts: c.clone(),
                        shape,
                    })
                }
                Some(h) if h.shape == shape => job.strong_counts = Some(h.counts.clone()),
                Some(h) => {
                    return Err(format!(
                        "{}: {}×{} images, but the first file's are {}×{}; hot pixels are \
                         counted over all the files (hot_pixels.fraction=None to screen \
                         them together)",
                        job.name, shape.1, shape.0, h.shape.1, h.shape.0
                    ));
                }
            }
        }
        info!(
            "Screening {} images of {}{} ({}×{} {:?}) on {threads} threads",
            job.frames.len(),
            job.name,
            file.map_or(String::new(), |f| format!(
                " (file {f} of {})",
                inputs.len()
            )),
            job.source.shape().1,
            job.source.shape().0,
            job.source.pixel_type()
        );
        if let Some(c) = &mut cells {
            c.start_file(&job.name, job.geometry.as_ref(), job.rotation);
        }
        if params.beam_centre.estimate && job.rotation {
            info!(
                "Beam centre: no spot-based dataset estimate for rotation data (it needs many \
                 randomly oriented crystals)"
            );
        }
        // The per-frame ring fits, for their median.
        let mut fits: Vec<(f64, f64)> = Vec::new();
        let mut cloud = (params.beam_centre.estimate && job.rings.is_some() && !job.rotation)
            .then(|| SpotCloud::new(CLOUD_CAP));
        if let Some(d) = &job.draw {
            info!(
                "Drawing {} frames into {} (slow)",
                if d.only.is_some() { "selected" } else { "all" },
                d.dir.display()
            );
        }
        if let Some(w) = &mut overlays {
            w.dataset(&job)?;
        }
        let mut hits = Vec::new();
        let stats = run_pipeline(&job, &job.frames, threads, progress, |frame| {
            let Frame {
                row,
                spots,
                ring_d,
                overlay,
            } = frame;
            if let Some(c) = &mut cloud {
                c.add(row.image as usize, &spots);
            }
            if let Some(c) = &mut cells {
                c.add_rings(&ring_d);
                c.add(&spots);
            }
            if row.beam_dx.is_finite() && row.beam_dy.is_finite() {
                fits.push((row.beam_dx, row.beam_dy));
            }
            if let (Some(w), Some(o)) = (&mut overlays, &overlay) {
                w.push(&job, row.image, o)?;
            }
            let value = |i| row_value(file, &row, i);
            let hit = select.as_ref().is_some_and(|e| e.matches(&value));
            if hit {
                hits.push(row.image);
            }
            let keep = match params.output.print_table {
                Some(PrintTable::All) => true,
                Some(PrintTable::Selected) => hit,
                None => false,
            };
            if keep {
                for (i, c) in kept.columns.iter_mut().enumerate() {
                    c.push(value(i));
                }
                pass.push(hit);
            }
            match &mut writer {
                Some(w) => w.push_values(&(0..names.len()).map(value).collect::<Vec<_>>()),
                None => Ok(()),
            }
            .map(|()| hit)
        })?;
        info!(
            "Screened {} images{} in {:.1} s ({:.0} images/s)",
            stats.frames,
            file.map_or(String::new(), |_| format!(" of {}", job.name)),
            stats.wall,
            stats.frames as f64 / stats.wall
        );
        n_frames += stats.frames;
        if params.beam_centre.estimate {
            report_beam_centre(
                &job,
                params,
                cloud.as_ref(),
                &mut fits,
                stats.frames,
                n_frames,
            );
        }
        selected.push((job.name.clone(), hits));
    }
    print_table(
        params,
        &kept,
        select.as_ref().map(|e| (e.source(), &pass[..])),
    );
    if multi {
        let wall = start.elapsed().as_secs_f64();
        info!(
            "Screened {n_frames} images of {} files in {wall:.1} s ({:.0} images/s)",
            inputs.len(),
            n_frames as f64 / wall
        );
    }
    report_hot_pixels(hot.as_ref(), &inputs[0], params, n_frames)?;
    if let Some(c) = cells {
        let hot_mask = match (&hot, params.hot_pixels.fraction) {
            (Some(h), Some(f)) if n_frames >= params.hot_pixels.min_frames => {
                Some((hot::hot_pixels(&h.counts.counts(), n_frames, f), h.shape.1))
            }
            _ => None,
        };
        c.report(params, hot_mask.as_ref().map(|(m, w)| (&m[..], *w)))?;
    }
    if let Some(w) = overlays {
        w.finish()?;
        info!(
            "Wrote the overlays to {}",
            params.output.overlays.as_deref().unwrap_or("")
        );
    }
    if let Some(w) = writer {
        let n = w.finish()?;
        info!(
            "Wrote {n} rows to {}",
            params.output.table.as_deref().unwrap_or("")
        );
    }
    report_selection(params, select.as_ref(), &selected, n_frames)?;
    // Refused with several files (check_multi).
    if let (Some(out), [(input, hits)]) = (&params.output.nxs, &selected[..]) {
        write_nxs(Path::new(input), Path::new(out), hits)?;
    }
    Ok(())
}

/// Hot pixels are counted over all the files, into one mask: refuse files whose
/// detectors differ in size.
fn check_same_size(inputs: &[PathBuf], lists: &[ExperimentList]) -> CommandResult {
    let size = |l: &ExperimentList| -> Vec<[usize; 2]> {
        l.experiments
            .first()
            .and_then(|e| e.detector)
            .map(|d| l.detectors[d].panels.iter().map(|p| p.image_size).collect())
            .unwrap_or_default()
    };
    let first = size(&lists[0]);
    for (input, list) in inputs.iter().zip(lists).skip(1) {
        let this = size(list);
        if this != first {
            let show = |s: &[[usize; 2]]| {
                s.iter()
                    .map(|[w, h]| format!("{w}×{h}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            return Err(format!(
                "{}: {} pixels, but {} is {}; hot pixels are counted over all the files \
                 into one mask, so they must be the same size (hot_pixels.fraction=None \
                 to screen them together without)",
                input.display(),
                show(&this),
                inputs[0].display(),
                show(&first)
            ));
        }
    }
    Ok(())
}

/// Checks for screening several files: no NeXus outputs (which input would they copy?),
/// no file twice, and distinct image names.
fn check_multi(params: &Params, inputs: &[PathBuf]) -> CommandResult {
    for (name, set) in [
        ("output.nxs", params.output.nxs.is_some()),
        ("output.masked_nxs", params.output.masked_nxs.is_some()),
    ] {
        if set {
            return Err(format!(
                "{name} is not written when screening several files: it is a copy of one \
                 input; screen that file alone to write it"
            ));
        }
    }
    let mut seen = std::collections::HashSet::new();
    let mut stems = std::collections::HashSet::new();
    for p in inputs {
        let key = std::fs::canonicalize(p).unwrap_or_else(|_| p.clone());
        if !seen.insert(key) {
            return Err(format!("{}: given twice", p.display()));
        }
        let stem = p.file_stem().map(|s| s.to_os_string());
        if params.output.images.is_some() && !stems.insert(stem) {
            return Err(format!(
                "{}: output.images names the images after the input file, and another \
                 input has the same name",
                p.display()
            ));
        }
    }
    for (k, p) in inputs.iter().enumerate() {
        info!("File {}: {}", k + 1, p.display());
    }
    Ok(())
}

/// Write `output.nxs`: the input master with only the selected images
/// (`quicken_nxsubset`, docs/spotfinding.md §4).
fn write_nxs(input: &Path, output: &Path, selected: &[u32]) -> CommandResult {
    let mut frames: Vec<usize> = selected.iter().map(|&i| i as usize - 1).collect();
    frames.sort_unstable();
    frames.dedup();
    if frames.is_empty() {
        warn!("No images selected; not writing {}", output.display());
        return Ok(());
    }
    let r =
        quicken_nxsubset::write(input, output, &frames).map_err(|e| format!("output.nxs: {e}"))?;
    info!(
        "Wrote {} images to {} ({} VDS mappings; original image numbers in \
         NXdata/{})",
        r.n_frames,
        output.display(),
        r.blocks.len(),
        quicken_nxsubset::ORIGINAL_IMAGE
    );
    Ok(())
}

/// Log the hot pixels (counted over all the files screened) and write the masks asked
/// for. `input` is the NeXus file `output.masked_nxs` copies.
fn report_hot_pixels(
    hot: Option<&HotCounts>,
    input: &Path,
    params: &Params,
    n_frames: usize,
) -> Result<(), String> {
    let out = &params.output;
    let wants_output = out.hot_pixel_mask.is_some() || out.masked_nxs.is_some();
    let (Some(hot), Some(fraction)) = (hot, params.hot_pixels.fraction) else {
        if wants_output {
            return Err("hot-pixel outputs need hot_pixels.fraction".into());
        }
        return Ok(());
    };
    if n_frames < params.hot_pixels.min_frames {
        let msg = format!(
            "Hot pixels: {n_frames} frames screened, fewer than hot_pixels.min_frames={}",
            params.hot_pixels.min_frames
        );
        if wants_output {
            return Err(format!("{msg}; no hot-pixel mask written"));
        }
        info!("{msg}; not estimated");
        return Ok(());
    }
    let (h, w) = hot.shape;
    let counts = hot.counts.counts();
    const CENSUS: [f64; 5] = [0.1, 0.25, 0.5, 0.75, 0.99];
    let census = hot::census(&counts, n_frames, &CENSUS);
    let hot = hot::hot_pixels(&counts, n_frames, fraction);
    let n_hot = hot.iter().filter(|&&h| h).count();
    info!(
        "Hot pixels: {n_hot} strong on ≥ {:.0}% of {n_frames} frames (strong on ≥ {}: {})",
        100.0 * fraction,
        CENSUS
            .iter()
            .map(|f| format!("{:.0}%", 100.0 * f))
            .collect::<Vec<_>>()
            .join("/"),
        census
            .iter()
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join("/"),
    );
    if let Some(p) = &out.hot_pixel_mask {
        let good: Vec<bool> = hot.iter().map(|&h| !h).collect();
        let bytes = dx2rs::serialize::mask::dials_mask_pickle(&[(&good, w, h)]);
        std::fs::write(p, bytes).map_err(|e| format!("{p}: {e}"))?;
        info!("Wrote the hot-pixel mask ({n_hot} pixels) to {p}");
    }
    if let Some(p) = &out.masked_nxs {
        let n = dx2rs::format::nxmx::write_masked_copy(
            input,
            Path::new(p),
            &hot,
            (h, w),
            dx2rs::format::nxmx::PIXEL_MASK_OVER_RESPONDING,
        )
        .map_err(|e| format!("{p}: {e}"))?;
        info!("Wrote {p}: {n_hot} hot pixels added to the pixel_mask ({n} masked in all)");
    }
    Ok(())
}

/// Spots kept for the dataset beam-centre estimates.
const CLOUD_CAP: usize = 200_000;
/// Above this fraction of recurring spots ([`SpotCloud::recurrence`]) the dataset
/// estimates are not attempted.
const MAX_RECURRENCE: f64 = 0.3;

/// Log the dataset beam-centre estimates: the median of the per-frame ring fits, the
/// average background's rings, and (when the spots allow) the spot-based estimates.
/// `n_frames` were screened in this file; the hot-pixel counts are over `n_counted`
/// frames (this file and those before it).
fn report_beam_centre(
    job: &Job,
    params: &Params,
    cloud: Option<&SpotCloud>,
    fits: &mut [(f64, f64)],
    n_frames: usize,
    n_counted: usize,
) {
    let Some(centre) = job.beam_centre else {
        return;
    };
    let rerun = |dx: f64, dy: f64| {
        format!(
            "→ ({:.2}, {:.2}); to use it: fast_slow_beam_centre={:.2},{:.2}",
            centre.0 + dx,
            centre.1 + dy,
            centre.0 + dx,
            centre.1 + dy
        )
    };
    if fits.len() >= 3 {
        let mut x: Vec<f64> = fits.iter().map(|f| f.0).collect();
        let mut y: Vec<f64> = fits.iter().map(|f| f.1).collect();
        let (mx, my) = (shape::median(&mut x), shape::median(&mut y));
        // Standard error of the median from the MAD (normal errors).
        let spread = |v: &[f64], m: f64| {
            let mut d: Vec<f64> = v.iter().map(|a| (a - m).abs()).collect();
            1.4826 * shape::median(&mut d) * 1.2533 / (v.len() as f64).sqrt()
        };
        info!(
            "Beam centre offset (median of {} per-frame ring fits within {} px): \
             {mx:+.2}, {my:+.2} px (± {:.2}) {}",
            fits.len(),
            params.beam_centre.max_offset,
            spread(&x, mx).hypot(spread(&y, my)),
            rerun(mx, my)
        );
    } else {
        info!(
            "Beam centre: {} of {n_frames} frames have a ring fit within {} px",
            fits.len(),
            params.beam_centre.max_offset
        );
    }
    if let (Some(sum), Some((detector, s0))) = (&job.background, &job.geometry) {
        // Hot pixels are not background.
        let hot = match (&job.strong_counts, params.hot_pixels.fraction) {
            (Some(c), Some(f)) if n_counted >= params.hot_pixels.min_frames => {
                Some(hot::hot_pixels(&c.counts(), n_counted, f))
            }
            _ => None,
        };
        let panel = detector.panel(0);
        let s0 = *s0;
        match background::estimate(
            sum,
            centre,
            params.beam_centre.background_search,
            hot.as_deref(),
            |x, y| panel.resolution_at_pixel(s0, [x, y]),
        ) {
            Some(e) => info!(
                "Beam centre offset (average background of {} frames, rings at {} Å): \
                 {:+.2}, {:+.2} px (± {:.2}, RMS {:.2} px) {}",
                e.frames,
                e.rings
                    .iter()
                    .map(|r| format!("{:.2}", r.1))
                    .collect::<Vec<_>>()
                    .join(", "),
                e.dx,
                e.dy,
                e.sigma,
                e.rms,
                rerun(e.dx, e.dy)
            ),
            None => info!(
                "Beam centre offset (average background of {} frames): no rings, no estimate",
                sum.frames_summed()
            ),
        }
    }
    let (Some(rings), Some(cloud)) = (&job.rings, cloud) else {
        return;
    };
    let max_offset = params.beam_centre.max_offset;
    if cloud.len() < 1000 {
        info!(
            "Beam centre: too few spots ({}) for a dataset estimate",
            cloud.len()
        );
        return;
    }
    let recurrence = cloud.recurrence(centre);
    if recurrence > MAX_RECURRENCE {
        info!(
            "Beam centre: no spot-based dataset estimate: {:.0}% of the spots recur at the same \
             pixels (preferred orientation?), so the spot distribution is not \
             rotationally symmetric",
            100.0 * recurrence
        );
        return;
    }
    let (h, w) = job.source.shape();
    let show = |name: &str, e: Option<beam::Estimate>| match e {
        Some(e) => info!(
            "Beam centre offset ({name}, {} spots): {:+.2}, {:+.2} px (± {:.2}) → ({:.2}, {:.2})",
            e.n,
            e.dx,
            e.dy,
            e.sigma,
            centre.0 + e.dx,
            centre.1 + e.dy
        ),
        None => info!("Beam centre offset ({name}): no estimate"),
    };
    show("virtual powder", beam::virtual_powder(rings, cloud));
    show(
        "point symmetry",
        beam::point_symmetry(w, h, job.static_mask.as_deref(), centre, cloud, max_offset),
    );
}

/// Print the table and its legend to stdout, as `output.print_table` says. With
/// `selected`, only the rows passing the selection, without the `sel` column. A closed
/// stdout (e.g. `| head`) is not an error.
fn print_table(params: &Params, table: &Table, select: Option<(&str, &[bool])>) {
    let text = match (params.output.print_table, select) {
        (None, _) => return,
        (Some(PrintTable::Selected), Some((_, pass))) => {
            let columns = table
                .columns
                .iter()
                .map(|c| {
                    c.iter()
                        .zip(pass)
                        .filter(|&(_, &p)| p)
                        .map(|(&v, _)| v)
                        .collect()
                })
                .collect();
            let only = Table {
                names: table.names.clone(),
                columns,
            };
            quicken_screen::text::render(&only, None)
        }
        _ => quicken_screen::text::render(table, select),
    };
    if let Err(e) = io::stdout().lock().write_all(text.as_bytes())
        && e.kind() != io::ErrorKind::BrokenPipe
    {
        warn!("could not print the table: {e}");
    }
}

/// What [`run_pipeline`] reports while it runs: a progress bar on a terminal (stderr),
/// otherwise a log line every few seconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Progress {
    Off,
    Frames,
    /// Also the number of rows `on_row` reported as passing the selection.
    FramesAndHits,
}

fn progress_bar(n: usize) -> ProgressBar {
    let style = ProgressStyle::with_template(
        "{percent:>3}%|{wide_bar}| {pos}/{len} [{elapsed_precise}<{eta_precise}, {rate}]{msg}",
    )
    .expect("valid template")
    .with_key("rate", |s: &ProgressState, w: &mut dyn std::fmt::Write| {
        let _ = write!(w, "{:.0} images/s", s.per_sec());
    })
    .progress_chars("█▉▊▋▌▍▎▏ ");
    ProgressBar::with_draw_target(Some(n as u64), ProgressDrawTarget::stderr()).with_style(style)
}

/// Timings of one pipeline run, in seconds. Stage times are summed over threads.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PipelineStats {
    pub frames: usize,
    pub threads: usize,
    pub wall: f64,
    /// Reader thread time in `read_raw` (HDF5 I/O).
    pub read: f64,
    pub decode: f64,
    /// Threshold and labelling (the fused kernel).
    pub kernel: f64,
    /// Spot filters and per-frame quantities.
    pub post: f64,
}

#[derive(Debug, Default)]
struct StageClock {
    decode: AtomicU64,
    kernel: AtomicU64,
    post: AtomicU64,
}

fn secs(ns: &AtomicU64) -> f64 {
    ns.load(Ordering::Relaxed) as f64 * 1e-9
}

/// Screen `frames` of `job`'s source on `threads` workers; `on_row` gets the rows in
/// image order and says whether the row passes the selection (for [`Progress`]).
pub fn run_pipeline(
    job: &Job,
    frames: &[usize],
    threads: usize,
    progress: Progress,
    mut on_row: impl FnMut(Frame) -> Result<bool, String>,
) -> Result<PipelineStats, String> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| e.to_string())?;
    let clock = StageClock::default();
    let start = Instant::now();
    let (raw_tx, raw_rx) = crossbeam_channel::bounded::<(usize, RawChunk)>(2 * threads);
    let (row_tx, row_rx) = mpsc::channel::<(usize, Result<Frame, String>)>();
    let mut n_done = 0usize;
    let mut error = None;
    let mut read = 0.0;
    std::thread::scope(|s| {
        // Reader: all HDF5 work.
        let reader = s.spawn(|| -> Result<f64, String> {
            let mut busy = Duration::ZERO;
            for (k, &frame) in frames.iter().enumerate() {
                let mut raw = RawChunk::default();
                let t = Instant::now();
                job.source
                    .read_raw(frame, &mut raw)
                    .map_err(|e| e.to_string())?;
                busy += t.elapsed();
                if raw_tx.send((k, raw)).is_err() {
                    break; // the workers stopped
                }
            }
            drop(raw_tx);
            Ok(busy.as_secs_f64())
        });
        // Workers.
        let clock = &clock;
        s.spawn(move || {
            pool.install(|| {
                raw_rx
                    .into_iter()
                    .par_bridge()
                    .for_each_with(row_tx, |tx, (k, raw)| {
                        let _ = tx.send((k, job.process(&raw, clock)));
                    });
            });
        });
        // Collector: rows in order.
        let mut pending = BTreeMap::new();
        let mut next = 0usize;
        let mut last_log = Instant::now();
        let mut hits = 0usize;
        let bar = (progress != Progress::Off && io::stderr().is_terminal())
            .then(|| progress_bar(frames.len()));
        let hits_text = |hits: usize, n: usize| match progress {
            Progress::FramesAndHits => {
                format!(
                    ", {hits} hits ({:.1}%)",
                    100.0 * hits as f64 / n.max(1) as f64
                )
            }
            _ => String::new(),
        };
        for (k, row) in row_rx {
            pending.insert(k, row);
            while let Some(row) = pending.remove(&next) {
                next += 1;
                match row.and_then(&mut on_row) {
                    Ok(hit) => {
                        n_done += 1;
                        hits += usize::from(hit);
                    }
                    Err(e) => {
                        error.get_or_insert(e);
                    }
                }
            }
            if let Some(bar) = &bar {
                bar.set_position(n_done as u64);
                bar.set_message(hits_text(hits, n_done));
            } else if progress != Progress::Off && last_log.elapsed() > Duration::from_secs(2) {
                last_log = Instant::now();
                let rate = n_done as f64 / start.elapsed().as_secs_f64();
                info!(
                    "{n_done}/{} images, {rate:.0}/s{}",
                    frames.len(),
                    hits_text(hits, n_done)
                );
            }
        }
        if let Some(bar) = bar {
            // The summary that follows gives the rate.
            bar.finish_and_clear();
        }
        match reader.join().expect("reader thread") {
            Ok(t) => read = t,
            Err(e) => {
                error.get_or_insert(e);
            }
        }
    });
    if let Some(e) = error {
        return Err(e);
    }
    Ok(PipelineStats {
        frames: n_done,
        threads,
        wall: start.elapsed().as_secs_f64(),
        read,
        decode: secs(&clock.decode),
        kernel: secs(&clock.kernel),
        post: secs(&clock.post),
    })
}

/// Log the selection and write `output.selected`. `selected`: the images passing, per
/// file (named); one file's list is written as plain ranges, several as sections.
fn report_selection(
    params: &Params,
    select: Option<&Expr>,
    selected: &[(String, Vec<u32>)],
    n: usize,
) -> CommandResult {
    let Some(e) = select else {
        return Ok(());
    };
    let n_pass: usize = selected.iter().map(|(_, s)| s.len()).sum();
    info!(
        "{n_pass} of {n} images pass '{}' ({:.1}%)",
        e.source(),
        100.0 * n_pass as f64 / n.max(1) as f64
    );
    if selected.len() > 1 {
        for (name, s) in selected {
            info!("  {name}: {}", s.len());
        }
    }
    if let Some(out) = &params.output.selected {
        let text = match selected {
            [(_, one)] => frames::format_ranges(one),
            _ => frames::format_file_ranges(selected),
        };
        std::fs::write(out, text).map_err(|e| format!("{out}: {e}"))?;
        info!("Wrote the selected image numbers to {out}");
    }
    Ok(())
}

fn select_from_table(path: &Path, params: &Params) -> CommandResult {
    let table = Table::read(path)?;
    let names: Vec<&str> = table.names.iter().map(String::as_str).collect();
    // Bind the expression to this table's columns (it may come from another version, or
    // have a `file` column).
    let expr = params
        .select
        .as_deref()
        .map(|e| Expr::parse(e, &names).map_err(|e| format!("select: {e}")))
        .transpose()?;
    let pass: Vec<bool> = (0..table.n_rows())
        .map(|r| {
            expr.as_ref()
                .is_some_and(|e| e.matches(&|c| table.columns[c][r]))
        })
        .collect();
    print_table(
        params,
        &table,
        expr.as_ref().map(|e| (e.source(), &pass[..])),
    );
    let Some(expr) = expr else {
        info!(
            "{}: {} rows, columns {}",
            path.display(),
            table.n_rows(),
            names.join(", ")
        );
        return Ok(());
    };
    let images = table
        .column("image")
        .ok_or_else(|| format!("{}: no 'image' column", path.display()))?;
    // A table of several files has a `file` column; the files are named by number.
    let files = table.column("file");
    let mut selected: Vec<(String, Vec<u32>)> = Vec::new();
    if let Some(files) = files {
        let mut numbers: Vec<u32> = files.iter().map(|&f| f as u32).collect();
        numbers.sort_unstable();
        numbers.dedup();
        selected.extend(numbers.iter().map(|f| (format!("file {f}"), Vec::new())));
    } else {
        selected.push((path.display().to_string(), Vec::new()));
    }
    for r in (0..table.n_rows()).filter(|&r| pass[r]) {
        let k = match files {
            Some(f) => selected
                .iter()
                .position(|(n, _)| *n == format!("file {}", f[r] as u32))
                .expect("listed"),
            None => 0,
        };
        selected[k].1.push(images[r] as u32);
    }
    report_selection(params, Some(&expr), &selected, table.n_rows())
}

/// One screened frame: its table row and its filtered spots' centroids (px).
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    pub row: FrameRow,
    pub spots: Vec<(f32, f32)>,
    /// The resolution (Å) of each ring found on the frame.
    pub ring_d: Vec<f32>,
    /// What `output.overlays` records; only when it or `output.images` is asked for.
    pub overlay: Option<FrameOverlay>,
}

/// A filtered spot: bounding box `[x0, x1, y0, y1]` (upper bounds exclusive) and
/// centroid.
pub type OverlaySpot = ([u32; 4], Option<(f64, f64)>);

/// One frame's overlays: what `output.images` draws over it.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameOverlay {
    pub spots: Vec<OverlaySpot>,
    pub rings: Option<FrameRings>,
    /// The image file drawn, if any.
    pub image_file: Option<PathBuf>,
}

impl FrameOverlay {
    /// The centre from this frame's ring fit, px.
    fn fitted_centre(&self, header: Option<(f64, f64)>) -> Option<(f64, f64)> {
        let o = self.rings.as_ref()?.offset?;
        header.map(|c| (c.0 + o.dx, c.1 + o.dy))
    }

    /// The rings found, as circles about the fitted centre (else the header centre):
    /// `r(φ) ≈ R + dx·cos φ + dy·sin φ` is a circle of radius R about the fitted one.
    fn found_rings(&self, header: Option<(f64, f64)>) -> Vec<render::FoundRing> {
        let (Some(rings), Some(h)) = (&self.rings, header) else {
            return Vec::new();
        };
        let centre = self.fitted_centre(header).unwrap_or(h);
        rings
            .rings
            .iter()
            .map(|r| render::FoundRing {
                centre,
                radius: r.radius,
                d: r.d,
            })
            .collect()
    }
}

/// `output.images`: where and how frames are drawn.
#[derive(Debug)]
pub struct Draw {
    pub dir: PathBuf,
    /// File names are `<stem>_<image>.<ext>`.
    pub stem: String,
    pub format: render::Format,
    pub style: render::Style,
    /// Draw only the frames passing this (`images.which=selected`).
    pub only: Option<Expr>,
}

impl Draw {
    /// `multi`: several files are screened, so `select` may use the `file` column.
    fn new(params: &Params, input: &Path, multi: bool) -> Result<Option<Draw>, String> {
        let Some(dir) = &params.output.images else {
            return Ok(None);
        };
        let dir = PathBuf::from(dir);
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let im = &params.images;
        let only = match (im.which, params.select.as_deref()) {
            (ImagesWhich::Selected, Some(s)) => {
                Some(Expr::parse(s, &table_columns(multi)).map_err(|e| format!("select: {e}"))?)
            }
            (ImagesWhich::Selected, None) => {
                return Err("images.which=selected needs a 'select' expression".into());
            }
            (ImagesWhich::All, _) => None,
        };
        Ok(Some(Draw {
            dir,
            stem: input
                .file_stem()
                .map_or("image".into(), |s| s.to_string_lossy().into_owned()),
            format: match im.format {
                ImageFormat::Png => render::Format::Png,
                ImageFormat::Jpeg => render::Format::Jpeg,
            },
            style: render::Style {
                binning: im.binning,
                max_value: im.max_value,
            },
            only,
        }))
    }

    fn path(&self, image: u32) -> PathBuf {
        self.dir.join(format!(
            "{}_{image:06}.{}",
            self.stem,
            self.format.extension()
        ))
    }
}

/// `output.overlays`: JSON Lines, a `dataset` record then one `frame` record per frame.
struct OverlayWriter {
    out: io::BufWriter<std::fs::File>,
    path: PathBuf,
}

/// Rounded to 0.01 px: plenty for drawing, and a compact file.
fn r2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn xy(p: (f64, f64)) -> serde_json::Value {
    serde_json::json!([r2(p.0), r2(p.1)])
}

/// Add the input file number (several files) to an overlay record.
fn with_file(record: &mut serde_json::Value, file: Option<u32>) {
    if let (Some(f), Some(m)) = (file, record.as_object_mut()) {
        m.insert("file".into(), f.into());
    }
}

impl OverlayWriter {
    fn create(path: &Path) -> Result<OverlayWriter, String> {
        let file = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(OverlayWriter {
            out: io::BufWriter::new(file),
            path: path.to_path_buf(),
        })
    }

    /// The `dataset` record before a file's frames (with several files, one per file).
    fn dataset(&mut self, job: &Job) -> Result<(), String> {
        let (h, wd) = job.source.shape();
        let rings: Vec<_> = job
            .resolution_rings
            .iter()
            .map(|r| {
                serde_json::json!({
                    "d": r.d,
                    "points": r.points.iter().map(|&p| xy(p)).collect::<Vec<_>>(),
                })
            })
            .collect();
        let mut record = serde_json::json!({
            "type": "dataset",
            "source": job.name,
            "coordinates": "pixels (fast, slow), pixel i spanning [i, i+1); \
                            bbox [x0, x1, y0, y1] with exclusive upper bounds",
            "image_size": [wd, h],
            "beam_centre": job.beam_centre.map(xy),
            "resolution_rings": rings,
        });
        with_file(&mut record, job.file);
        self.line(&record)
    }

    fn line(&mut self, v: &serde_json::Value) -> Result<(), String> {
        serde_json::to_writer(&mut self.out, v)
            .map_err(io::Error::from)
            .and_then(|()| self.out.write_all(b"\n"))
            .map_err(|e| format!("{}: {e}", self.path.display()))
    }

    fn push(&mut self, job: &Job, image: u32, o: &FrameOverlay) -> Result<(), String> {
        let spots: Vec<_> = o
            .spots
            .iter()
            .map(|(b, c)| serde_json::json!({ "bbox": b, "centroid": c.map(xy) }))
            .collect();
        let centre = o.fitted_centre(job.beam_centre);
        let rings: Vec<_> = o
            .rings
            .iter()
            .flat_map(|r| &r.rings)
            .zip(o.found_rings(job.beam_centre))
            .map(|(r, f)| {
                serde_json::json!({
                    "centre": xy(f.centre),
                    "radius": r2(r.radius),
                    "d": r.d,
                    "z": r.z,
                    "coverage": r.coverage,
                    "from_profile": r.from_profile,
                    "from_spots": r.from_spots,
                })
            })
            .collect();
        let fit = o
            .rings
            .as_ref()
            .and_then(|r| r.offset)
            .zip(centre)
            .map(|(f, c)| {
                serde_json::json!({
                    "centre": xy(c),
                    "dx": f.dx,
                    "dy": f.dy,
                    "sigma": f.sigma,
                    "rms": f.rms,
                    "n": f.n,
                })
            });
        let mut record = serde_json::json!({
            "type": "frame",
            "image": image,
            "image_file": o.image_file.as_ref().map(|p| p.display().to_string()),
            "spots": spots,
            "rings": rings,
            "beam_centre_fit": fit,
        });
        with_file(&mut record, job.file);
        self.line(&record)
    }

    fn finish(mut self) -> Result<(), String> {
        self.out
            .flush()
            .map_err(|e| format!("{}: {e}", self.path.display()))
    }
}

/// Everything a worker needs to process a frame.
#[derive(Debug)]
pub struct Job {
    /// For messages: the data file.
    pub name: String,
    /// With several input files, this one's number (1-based), the table's `file` column.
    pub file: Option<u32>,
    pub source: Box<dyn ImageSource>,
    /// Source frame indices (0-based) to screen, in order.
    pub frames: Vec<usize>,
    pub map: ValueMap,
    /// The value map and trusted range as comparisons, when they allow
    /// ([`Classifier`]); else the kernel calls the map per pixel.
    pub classifier: Option<Classifier>,
    pub static_mask: Option<Vec<bool>>,
    pub trusted_range: (f64, f64),
    pub threshold: Threshold,
    pub filter: SpotFilter,
    /// The detector and `s0`, for `d_min`; without them `d_min` is NaN.
    pub geometry: Option<(Detector, [f64; 3])>,
    /// Beam centre (px), for radial/tangential spot sizes.
    pub beam_centre: Option<(f64, f64)>,
    /// Radial binning for rings (needs the beam centre and geometry).
    pub rings: Option<RingGeometry>,
    /// Rotation data (one crystal), rather than serial stills.
    pub rotation: bool,
    /// Per-pixel strong-frame counts, for hot pixels (shared by the files screened);
    /// `None`: not counted.
    pub strong_counts: Option<Arc<StrongCounts>>,
    /// Annotated images (`output.images`); `None`: not drawn.
    pub draw: Option<Draw>,
    /// Keep each frame's [`FrameOverlay`] (`output.overlays`).
    pub keep_overlay: bool,
    /// Resolution rings drawn on the images and written to the overlays.
    pub resolution_rings: Vec<ResolutionRing>,
    /// A sample of frames summed for the background beam-centre estimate; `None`: not
    /// estimated.
    pub background: Option<BackgroundSum>,
}

/// The threshold `screen` runs.
#[derive(Debug, Clone, PartialEq)]
pub enum Threshold {
    /// quicken's own, thresholded and labelled in one pass.
    PoissonLocal(PoissonLocal),
    /// DIALS' `dispersion` (`extended = false`) or `dispersion_extended`: the fused
    /// threshold of `find_spots`, then the strong-pixel list is labelled. The labelling
    /// visits only strong pixels, a small cost next to the threshold, so it is not fused.
    Dispersion { p: Dispersion, extended: bool },
}

/// Per-thread kernel buffers, reused from frame to frame.
#[derive(Debug, Default)]
pub struct KernelScratch {
    /// `poisson_local`'s buffers. Its `strong_pixels`, when `Some`, receives the strong
    /// pixels' raster indices whatever the algorithm.
    pub poisson: cpu::Scratch,
    pub dispersion: cpu::dispersion::Scratch,
    /// The DIALS thresholds' strong pixels.
    pub pixels: Vec<quicken_spotfinder::measure::Pixel>,
}

thread_local! {
    static BUFFERS: std::cell::RefCell<(ImageBuf, KernelScratch, Profile)> =
        std::cell::RefCell::new((ImageBuf::U16(Vec::new()), KernelScratch::default(), Profile::default()));
}

impl Job {
    pub fn new(list: &ExperimentList, params: &Params) -> Result<Job, String> {
        Job::for_file(list, params, None)
    }

    /// The job for input `file` (1-based) of several, or the only one (`None`).
    pub fn for_file(
        list: &ExperimentList,
        params: &Params,
        file: Option<u32>,
    ) -> Result<Job, String> {
        let [imageset] = &list.imagesets[..] else {
            return Err(format!(
                "screen needs exactly one imageset, found {}",
                list.imagesets.len()
            ));
        };
        let expt = list
            .experiments
            .first()
            .ok_or("no experiments in the input")?;
        let mut detector =
            list.detectors[expt.detector.ok_or("experiment without a detector")?].clone();
        let beam = &list.beams[expt.beam.ok_or("experiment without a beam")?];
        if detector.panels.len() != 1 {
            return Err(format!(
                "screen supports single-panel detectors for now; this one has {} panels",
                detector.panels.len()
            ));
        }
        if let Some([fx, fy]) = params.geometry.fast_slow_beam_centre {
            set_beam_centre(&mut detector, beam.s0(), (fx, fy))?;
        }
        let path = Path::new(&imageset.template);
        let source = NexusImageSource::open(path).map_err(|e| e.to_string())?;
        let frames: Vec<usize> = match &imageset.single_file_indices {
            Some(ix) => ix.clone(),
            None => match expt.scan.map(|i| &list.scans[i]) {
                Some(scan) => {
                    let [a, b] = scan.image_range;
                    (a.max(1) as usize - 1..b as usize).collect()
                }
                None => (0..source.n_images()).collect(),
            },
        };
        // A rotation sweep: a scan over several images with a non-zero width.
        let rotation = expt
            .scan
            .map(|i| &list.scans[i])
            .is_some_and(|s| s.num_images() > 1 && s.oscillation_width() != 0.0);
        let panel = detector.panel(0);
        let (h, w) = source.shape();
        if panel.image_size != [w, h] {
            return Err(format!(
                "the panel is {:?} pixels but the images are {w}×{h}",
                panel.image_size
            ));
        }
        // Static mask: the file's pixel mask and the panel's mask rectangles.
        let nx = dx2rs::format::nxmx::Nxmx::open(path).map_err(|e| e.to_string())?;
        let mut pixel_mask = nx
            .static_mask()
            .map_err(|e| e.to_string())?
            .and_then(|mut m| (!m.is_empty()).then(|| m.swap_remove(0)));
        if pixel_mask.as_ref().is_some_and(|m| m.len() != w * h) {
            warn!("the static mask does not match the image size; ignoring it");
            pixel_mask = None;
        }
        let external: Vec<&Path> = [
            imageset.mask.as_deref(),
            params.spotfinder.lookup.mask.as_deref(),
        ]
        .into_iter()
        .flatten()
        .map(Path::new)
        .collect();
        let static_mask =
            super::with_external_masks(panel.static_mask(pixel_mask)?, &external, (w, h))?;
        let (threshold, filter) = threshold_and_filter(params, &panel.kind)?;
        let beam_centre = panel.beam_centre_px(beam.s0()).map(|c| (c[0], c[1]));
        let s0 = beam.s0();
        let rings = beam_centre.map(|c| {
            RingGeometry::new(
                w,
                h,
                c,
                static_mask.as_deref(),
                |x, y| panel.resolution_at_pixel(s0, [x, y]),
                RingParams {
                    max_offset: params.beam_centre.max_offset,
                    ..Default::default()
                },
            )
        });
        let draw = Draw::new(params, path, file.is_some())?;
        let keep_overlay = params.output.overlays.is_some();
        let resolution_rings = match beam_centre {
            Some(c) if draw.is_some() || keep_overlay => render::resolution_rings(
                w,
                h,
                c,
                |x, y| panel.resolution_at_pixel(s0, [x, y]),
                params.images.resolution_rings,
            ),
            _ => Vec::new(),
        };
        let bc = &params.beam_centre;
        let background = (bc.estimate && bc.background_frames > 0 && beam_centre.is_some())
            .then(|| BackgroundSum::new(w, h, frames.len(), bc.background_frames));
        Ok(Job {
            background,
            draw,
            keep_overlay,
            resolution_rings,
            name: path.display().to_string(),
            file,
            map: source.value_map(),
            classifier: classifier(&source, (panel.trusted_range[0], panel.trusted_range[1])),
            frames,
            static_mask,
            trusted_range: (panel.trusted_range[0], panel.trusted_range[1]),
            threshold,
            filter,
            beam_centre,
            rings,
            rotation,
            strong_counts: params
                .hot_pixels
                .fraction
                .map(|_| Arc::new(StrongCounts::new(w * h))),
            geometry: Some((detector.clone(), beam.s0())),
            source: Box::new(source),
        })
    }

    fn process(&self, raw: &RawChunk, clock: &StageClock) -> Result<Frame, String> {
        let lap = |t: &mut Instant, c: &AtomicU64| {
            let now = Instant::now();
            c.fetch_add((now - *t).as_nanos() as u64, Ordering::Relaxed);
            *t = now;
        };
        BUFFERS.with_borrow_mut(|(buf, scratch, profile)| {
            let mut t = Instant::now();
            self.source
                .decode_into(raw, buf)
                .map_err(|e| e.to_string())?;
            lap(&mut t, &clock.decode);
            let (_, width) = self.source.shape();
            let mask = PixelMask {
                static_mask: self.static_mask.as_deref(),
                trusted_range: self.trusted_range,
            };
            let map = self.map;
            let strong_pixels = &mut scratch.poisson.strong_pixels;
            if self.strong_counts.is_some() != strong_pixels.is_some() {
                *strong_pixels = self.strong_counts.as_ref().map(|_| Vec::new());
            }
            let result = self.kernel(buf, &mask, scratch);
            lap(&mut t, &clock.kernel);
            if let (Some(c), Some(s)) = (&self.strong_counts, &scratch.poisson.strong_pixels) {
                c.add(s);
            }
            if let Some(b) = &self.background
                && b.wants(raw.index)
            {
                b.add(raw.index, |i| {
                    let v = map.value(buf.get(i));
                    mask.valid(i, v).then_some(v)
                });
            }
            let (height, _) = self.source.shape();
            let pixel = |x: i64, y: i64| -> Option<f64> {
                if x < 0 || y < 0 || x as usize >= width || y as usize >= height {
                    return None;
                }
                let i = y as usize * width + x as usize;
                let v = map.value(buf.get(i));
                mask.valid(i, v).then_some(f64::from(v))
            };
            let mut n_spots = 0u32;
            let mut total = 0f64;
            let mut d_min = f64::NAN;
            let mut sizes: [Vec<f64>; 5] = Default::default();
            // Centroids of all spots of at least the minimum size (ring arcs fail the
            // peak–centroid filter), and of the filtered spots.
            let mut ring_points = Vec::new();
            let mut spots = Vec::new();
            let want_overlay = self.keep_overlay || self.draw.is_some();
            let mut boxes = Vec::new();
            for spot in &result.spots {
                if spot.n >= self.filter.min_spot_size
                    && let Some(c) = spot.centroid()
                {
                    ring_points.push(c);
                }
            }
            for spot in result.spots.iter().filter(|s| self.filter.accepts(s)) {
                n_spots += 1;
                if want_overlay {
                    boxes.push((spot.bbox, spot.centroid()));
                }
                if let Some((x, y)) = spot.centroid() {
                    spots.push((x as f32, y as f32));
                }
                total += spot.sum as f64;
                if let Some((x, y)) = spot.centroid()
                    && let Some((detector, s0)) = &self.geometry
                {
                    let d = detector.panel(0).resolution_at_pixel(*s0, [x, y]);
                    if d_min.is_nan() || d < d_min {
                        d_min = d;
                    }
                }
                if let Some(sh) = shape::adaptive_shape(spot, pixel, self.beam_centre) {
                    for (v, x) in sizes.iter_mut().zip([
                        sh.fwhm,
                        sh.fwhm_radial,
                        sh.fwhm_tangential,
                        sh.ellipticity,
                        sh.hfr,
                    ]) {
                        v.push(x);
                    }
                }
            }
            let [mut f, mut fr, mut ft, mut el, mut hf] = sizes;
            let rings = self.rings.as_ref().map(|g| {
                match buf {
                    ImageBuf::U16(v) => g.profile(
                        v,
                        |x| map.value(u32::from(x)),
                        |i, v| mask.valid(i, v),
                        profile,
                    ),
                    ImageBuf::U32(v) => {
                        g.profile(v, |x| map.value(x), |i, v| mask.valid(i, v), profile)
                    }
                }
                g.analyse(profile, &ring_points)
            });
            lap(&mut t, &clock.post);
            let ring_d: Vec<f32> = rings
                .as_ref()
                .map_or(Vec::new(), |r| r.rings.iter().map(|g| g.d as f32).collect());
            let row = FrameRow {
                image: raw.index as u32 + 1,
                n_spots,
                n_strong: result.n_strong as u64,
                strong_fraction: result.n_strong as f64 / result.n_valid.max(1) as f64,
                total_intensity: total,
                d_min,
                fwhm_med: shape::median(&mut f),
                fwhm_radial_med: shape::median(&mut fr),
                fwhm_tangential_med: shape::median(&mut ft),
                ellipticity_med: shape::median(&mut el),
                hfr_med: shape::median(&mut hf),
                background: rings.as_ref().map_or(f64::NAN, |r| r.background),
                n_rings: rings.as_ref().map_or(0, |r| r.rings.len() as u32),
                ice_score: rings.as_ref().map_or(f64::NAN, |r| r.ice_score),
                beam_dx: rings
                    .as_ref()
                    .and_then(|r| r.offset)
                    .map_or(f64::NAN, |o| o.dx),
                beam_dy: rings
                    .as_ref()
                    .and_then(|r| r.offset)
                    .map_or(f64::NAN, |o| o.dy),
            };
            let mut overlay = want_overlay.then_some(FrameOverlay {
                spots: boxes,
                rings,
                image_file: None,
            });
            if let (Some(d), Some(o)) = (&self.draw, &mut overlay)
                && d.only
                    .as_ref()
                    .is_none_or(|e| e.matches(&|i| row_value(self.file, &row, i)))
            {
                let path = d.path(row.image);
                let found = o.found_rings(self.beam_centre);
                let bboxes: Vec<[u32; 4]> = o.spots.iter().map(|s| s.0).collect();
                let (height, width) = self.source.shape();
                let canvas = render::render(
                    width,
                    height,
                    |i| {
                        let v = map.value(buf.get(i));
                        mask.valid(i, v).then_some(v)
                    },
                    &render::Overlay {
                        beam_centre: self.beam_centre,
                        fitted_centre: o.fitted_centre(self.beam_centre),
                        resolution_rings: &self.resolution_rings,
                        spots: &bboxes,
                        rings: &found,
                    },
                    &d.style,
                );
                canvas.write(&path, d.format)?;
                o.image_file = Some(path);
            }
            if !self.keep_overlay {
                overlay = None;
            }
            Ok(Frame {
                row,
                spots,
                ring_d,
                overlay,
            })
        })
    }
}

/// The classifier for a source's value map and a trusted range, if it has the shape.
pub fn classifier(source: &dyn ImageSource, trusted: (f64, f64)) -> Option<Classifier> {
    let map = source.value_map();
    let max = match source.pixel_type() {
        PixelType::U16 => u32::from(u16::MAX),
        PixelType::U32 => u32::MAX,
    };
    let c = Classifier::new(|r| map.value(r), max, trusted);
    if c.is_none() {
        info!("The pixel value map has no fast form; the threshold calls it per pixel");
    }
    c
}

impl Job {
    /// The threshold and labelling on a decoded frame.
    pub fn kernel(
        &self,
        buf: &ImageBuf,
        mask: &PixelMask,
        scratch: &mut KernelScratch,
    ) -> ImageSpots {
        let (height, width) = self.source.shape();
        match &self.threshold {
            Threshold::PoissonLocal(p) => self.poisson_local(buf, mask, p, &mut scratch.poisson),
            Threshold::Dispersion { p, extended } => {
                let KernelScratch {
                    poisson,
                    dispersion,
                    pixels,
                } = scratch;
                pixels.clear();
                let counts = super::find_spots::strong_pixels(
                    buf,
                    &self.map,
                    self.classifier.as_ref(),
                    width,
                    0..height,
                    0,
                    mask,
                    p,
                    *extended,
                    dispersion,
                    pixels,
                );
                if let Some(s) = poisson.strong_pixels.as_mut() {
                    s.clear();
                    s.extend(pixels.iter().map(|q| q.1 * width as u32 + q.0));
                }
                ImageSpots {
                    spots: label::label_pixel_list(pixels, width),
                    n_strong: counts.n_strong,
                    n_valid: counts.n_valid,
                }
            }
        }
    }

    /// The fused `poisson_local` threshold and labelling kernel.
    fn poisson_local(
        &self,
        buf: &ImageBuf,
        mask: &PixelMask,
        p: &PoissonLocal,
        scratch: &mut cpu::Scratch,
    ) -> ImageSpots {
        let (_, width) = self.source.shape();
        let map = self.map;
        match (buf, &self.classifier) {
            (ImageBuf::U16(v), Some(c)) => cpu::poisson_local(
                v,
                width,
                Values::<fn(u16) -> i32>::Classified(c),
                mask,
                p,
                scratch,
            ),
            (ImageBuf::U16(v), None) => cpu::poisson_local(
                v,
                width,
                Values::Map(|x: u16| map.value(u32::from(x))),
                mask,
                p,
                scratch,
            ),
            (ImageBuf::U32(v), Some(c)) => cpu::poisson_local(
                v,
                width,
                Values::<fn(u32) -> i32>::Classified(c),
                mask,
                p,
                scratch,
            ),
            (ImageBuf::U32(v), None) => cpu::poisson_local(
                v,
                width,
                Values::Map(|x: u32| map.value(x)),
                mask,
                p,
                scratch,
            ),
        }
    }
}

/// Move the (single) panel so the beam `s0` meets it at `centre` (px, fast and slow),
/// as `dials.import fast_slow_beam_centre` does.
fn set_beam_centre(
    detector: &mut Detector,
    s0: [f64; 3],
    centre: (f64, f64),
) -> Result<(), String> {
    let p = &mut detector.panels[0];
    let now = p
        .beam_centre_px(s0)
        .ok_or("the beam does not meet the detector")?;
    let (dx, dy) = (centre.0 - now[0], centre.1 - now[1]);
    for i in 0..3 {
        p.origin[i] -=
            dx * p.pixel_size[0] * p.fast_axis[i] + dy * p.pixel_size[1] * p.slow_axis[i];
    }
    Ok(())
}

/// The threshold and filter settings from the parameters.
pub fn threshold_and_filter(
    params: &Params,
    panel_type: &str,
) -> Result<(Threshold, SpotFilter), String> {
    let th = &params.spotfinder.threshold;
    check_threshold_scope(params)?;
    let pl = &th.poisson_local;
    let poisson_local = PoissonLocal {
        // PHIL kernel_size is (slow, fast), as in DIALS (`local.h`).
        kernel_size: (pl.kernel_size[1] as usize, pl.kernel_size[0] as usize),
        sigma_strong: pl.sigma_strong,
        gain: pl.gain.unwrap_or(1.0),
        min_local: pl.min_local,
        min_count: pl.min_count,
    };
    poisson_local.validate()?;
    let threshold = match th.algorithm {
        Algorithm::PoissonLocal => Threshold::PoissonLocal(poisson_local),
        Algorithm::Dispersion | Algorithm::DispersionExtended => Threshold::Dispersion {
            p: super::find_spots::dispersion(&th.dispersion)?,
            extended: th.algorithm == Algorithm::DispersionExtended,
        },
    };
    let f = &params.spotfinder.filter;
    let filter = SpotFilter {
        min_spot_size: match f.min_spot_size {
            Some(phil_rs::Auto::Value(v)) => v,
            _ => SpotFilter::auto_min_spot_size(panel_type),
        },
        max_spot_size: f.max_spot_size.unwrap_or(u32::MAX),
        max_separation: f.max_separation.unwrap_or(f64::INFINITY),
    };
    Ok((threshold, filter))
}

/// Refuse parameters set in the scope of the algorithm not selected: `sigma_strong=4`
/// alone means `poisson_local.sigma_strong`, which `algorithm=dispersion_extended` would
/// otherwise silently ignore.
fn check_threshold_scope(params: &Params) -> Result<(), String> {
    let defaults = crate::params::screen::MASTER
        .resolve(&[], &[])
        .and_then(|r| Params::from_value(&r.value))
        .map_err(|e| e.to_string())?;
    let (th, d) = (&params.spotfinder.threshold, &defaults.spotfinder.threshold);
    let (unused, used) = match th.algorithm {
        Algorithm::PoissonLocal if th.dispersion != d.dispersion => ("dispersion", "poisson_local"),
        Algorithm::Dispersion | Algorithm::DispersionExtended
            if th.poisson_local != d.poisson_local =>
        {
            ("poisson_local", "dispersion")
        }
        _ => return Ok(()),
    };
    Err(format!(
        "spotfinder.threshold.{unused} parameters are set, but the algorithm uses \
         spotfinder.threshold.{used} (set e.g. {used}.sigma_strong)"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn threshold(args: &[&str]) -> Result<Threshold, String> {
        let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
        let r = crate::params::screen::MASTER.resolve(&[], &args).unwrap();
        let p = Params::from_value(&r.value).unwrap();
        threshold_and_filter(&p, "SENSOR_PAD").map(|(t, _)| t)
    }

    #[test]
    fn threshold_choice() {
        assert!(matches!(threshold(&[]), Ok(Threshold::PoissonLocal(_))));
        let Ok(Threshold::Dispersion { p, extended }) =
            threshold(&["algorithm=dispersion_extended", "dispersion.sigma_strong=4"])
        else {
            panic!("expected dispersion_extended");
        };
        assert!(extended);
        assert_eq!(p.sigma_strong, 4.0);
        assert!(matches!(
            threshold(&["algorithm=dispersion"]),
            Ok(Threshold::Dispersion {
                extended: false,
                ..
            })
        ));
    }

    /// Parameters of the other algorithm's scope are refused, not ignored.
    #[test]
    fn threshold_scope_mismatch() {
        let e = threshold(&["algorithm=dispersion_extended", "sigma_strong=4"]).unwrap_err();
        assert!(e.contains("poisson_local parameters are set"), "{e}");
        let e = threshold(&["dispersion.sigma_background=5"]).unwrap_err();
        assert!(e.contains("dispersion parameters are set"), "{e}");
    }
}
