//! `screen cell.candidate=…`: which of a few candidate cells the crystals have, from
//! the pooled spots of all hits (docs/indexing.md §2).

use std::collections::HashMap;

use dx2rs::Detector;
use quicken_index::cell::Candidate;
use quicken_index::geometry::{FlatPanel, Spot};
use quicken_index::powder::{self, Background, Fit, Model, Pool, Settings};
use quicken_screen::rings::ICE_D;
use rayon::prelude::*;
use tracing::{info, warn};

use super::cells_file::{
    CandidateFit, CellsFile, Histogram, Lines, Parameters, SCHEMA_ID, SCHEMA_VERSION, SpotsLeftOut,
    Status, Warning, WarningCode,
};
use crate::params::screen::Params;

/// A ring is `cell.ring_spots` spots of one frame within this many pixels of q.
const RING_WIDTH_PX: f64 = 2.0;

/// The bin width (pixels of q) for dataset rings.
const DATASET_RING_WIDTH_PX: f64 = 2.0;

/// Bootstrap resamples for the decisive test.
const N_BOOT: usize = 1000;

/// The default low-resolution limit (Å): nearer the beamstop, centroids (not
/// background-subtracted) are pulled inward by the rising background, by ~1 px on the
/// PAL Rayonix data, which shifts low-resolution lines by several line widths.
const DEFAULT_D_MAX: f64 = 15.0;

/// The default high-resolution limit (Å): beyond it, protein cells' lines overlap and
/// cost time without adding evidence.
const DEFAULT_D_MIN: f64 = 2.5;

/// The spots of the frames used, gathered while screening.
#[derive(Debug)]
pub struct Collector {
    candidates: Vec<Candidate>,
    panel: Option<FlatPanel>,
    /// The first file's distance (mm), for the scale prior.
    distance: Option<f64>,
    frames: Vec<Vec<Spot>>,
    /// Per frame, each spot's centroid pixel `(x, y)`, to leave out hot pixels and
    /// spots that recur at the same pixels.
    pixels: Vec<Vec<(u16, u16)>>,
    seen: usize,
    rng: u64,
    min_spots: u32,
    max_frames: usize,
    max_recurrence: Option<f64>,
    ring_spots: Option<usize>,
    /// Spots dropped as on a ring, over the frames kept.
    n_ring: usize,
    /// q (Å⁻¹, header geometry) of every ring found on any screened frame (hits and
    /// misses), and the frames screened, for the dataset's rings.
    ring_q: Vec<f32>,
    screened: usize,
    min_ring_frames: Option<f64>,
    /// The input files, for `output.cells`.
    inputs: Vec<String>,
    /// The first file's header beam centre (px).
    beam_centre: Option<[f64; 2]>,
}

impl Collector {
    /// `None` without candidates.
    pub fn new(params: &Params) -> Result<Option<Collector>, String> {
        let c = &params.cell;
        if c.candidate.is_empty() {
            if params.output.cells.is_some() {
                return Err("output.cells needs at least one cell.candidate".into());
            }
            return Ok(None);
        }
        let candidates = c
            .candidate
            .iter()
            .enumerate()
            .map(|(i, s)| Candidate::parse(s, &format!("cell {}", i + 1)))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("cell.candidate: {e}"))?;
        Ok(Some(Collector {
            candidates,
            panel: None,
            distance: None,
            frames: Vec::new(),
            pixels: Vec::new(),
            seen: 0,
            rng: 0x2545_f491_4f6c_dd1d,
            min_spots: c.min_spots,
            max_frames: c.max_frames,
            max_recurrence: c.max_recurrence,
            ring_spots: c.ring_spots,
            n_ring: 0,
            ring_q: Vec::new(),
            screened: 0,
            min_ring_frames: c.min_ring_frames,
            inputs: Vec::new(),
            beam_centre: None,
        }))
    }

    /// The next file's geometry (`None`: no geometry, its frames are not used).
    pub fn start_file(
        &mut self,
        name: &str,
        geometry: Option<&(Detector, [f64; 3])>,
        rotation: bool,
    ) {
        self.panel = None;
        self.inputs.push(name.to_string());
        if rotation {
            info!(
                "Cell candidates: rotation data is not used (it needs many randomly oriented crystals)"
            );
            return;
        }
        let Some((detector, s0)) = geometry else {
            info!("Cell candidates: no geometry, this file is not used");
            return;
        };
        let p = detector.panel(0);
        let panel = FlatPanel {
            origin: p.origin,
            fast: p.fast_axis,
            slow: p.slow_axis,
            pixel_size: p.pixel_size,
            s0: *s0,
        };
        let n = [
            p.fast_axis[1] * p.slow_axis[2] - p.fast_axis[2] * p.slow_axis[1],
            p.fast_axis[2] * p.slow_axis[0] - p.fast_axis[0] * p.slow_axis[2],
            p.fast_axis[0] * p.slow_axis[1] - p.fast_axis[1] * p.slow_axis[0],
        ];
        let d = (0..3).map(|i| n[i] * p.origin[i]).sum::<f64>().abs();
        self.distance.get_or_insert(d);
        if self.beam_centre.is_none() {
            self.beam_centre = p.beam_centre_px(*s0);
        }
        self.panel = Some(panel);
    }

    /// One screened frame's rings (d, Å), hit or not.
    pub fn add_rings(&mut self, ring_d: &[f32]) {
        if self.panel.is_none() {
            return;
        }
        self.screened += 1;
        self.ring_q
            .extend(ring_d.iter().filter(|d| **d > 0.0).map(|d| 1.0 / d));
    }

    /// The dataset's rings, as q ranges to leave out: bins of `width` (Å⁻¹) where
    /// rings were found on at least `min_ring_frames` of the screened frames (and 3),
    /// and at least 3× as often as in the bins around them (2–6 bins away), so that a
    /// ring is a narrow concentration of detections, not a broad region where the ring
    /// finder often fires. Each is left out with one bin either side. Rings too weak
    /// to see on most frames but present across the dataset are caught here and not by
    /// the per-frame test.
    fn dataset_rings(&self, width: f64) -> Vec<(f64, f64)> {
        let Some(frac) = self.min_ring_frames else {
            return Vec::new();
        };
        if width <= 0.0 || self.ring_q.is_empty() {
            return Vec::new();
        }
        let need = ((frac * self.screened as f64).ceil() as u32).max(3);
        let bin = |q: f32| (f64::from(q) / width).floor() as i64;
        let mut count: std::collections::BTreeMap<i64, u32> = Default::default();
        for &q in &self.ring_q {
            *count.entry(bin(q)).or_default() += 1;
        }
        let at = |b: i64| count.get(&b).copied().unwrap_or(0);
        let mut out: Vec<(f64, f64)> = Vec::new();
        for (&b, &n) in &count {
            if n < need {
                continue;
            }
            let around: u32 = (2..=6).map(|k| at(b - k) + at(b + k)).sum();
            if f64::from(n) < 3.0 * f64::from(around) / 10.0 {
                continue;
            }
            let (lo, hi) = ((b - 1) as f64 * width, (b + 2) as f64 * width);
            match out.last_mut() {
                Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
                _ => out.push((lo, hi)),
            }
        }
        out
    }

    /// One frame's filtered spot centroids (px).
    pub fn add(&mut self, spots: &[(f32, f32)]) {
        let Some(panel) = &self.panel else { return };
        if spots.len() < self.min_spots as usize {
            return;
        }
        self.seen += 1;
        let slot = if self.frames.len() < self.max_frames {
            self.frames.push(Vec::new());
            self.pixels.push(Vec::new());
            self.frames.len() - 1
        } else {
            // Reservoir sampling.
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            let j = (self.rng % self.seen as u64) as usize;
            if j >= self.max_frames {
                return;
            }
            j
        };
        let all: Vec<Spot> = spots
            .iter()
            .map(|&(x, y)| panel.spot(f64::from(x), f64::from(y)))
            .collect();
        let on_ring = match self.ring_spots {
            Some(min) => powder::ring_spots(&all, RING_WIDTH_PX, min),
            None => vec![false; all.len()],
        };
        let px = |v: f32| v.clamp(0.0, 65535.0) as u16;
        let (mut kept, mut pixels) = (Vec::new(), Vec::new());
        for ((s, &(x, y)), &ring) in all.iter().zip(spots).zip(&on_ring) {
            if ring {
                self.n_ring += 1;
            } else {
                kept.push(*s);
                pixels.push((px(x), px(y)));
            }
        }
        self.frames[slot] = kept;
        self.pixels[slot] = pixels;
    }

    /// Drop the spots on or next to a hot pixel (`hot`: the mask and its width), and
    /// those in 2×2-pixel cells (with their 8 neighbours) that hold spots on at least
    /// `cell.max_recurrence` of the frames: fixed patterns too weak to be hot, whose
    /// constant q would look like a powder line. Then drop the frames left with fewer
    /// than `min_spots`. Returns the spots dropped for each reason.
    fn drop_fixed(&mut self, hot: Option<(&[bool], usize)>) -> (usize, usize) {
        let key = |(x, y): (u16, u16)| (u32::from(y / 2) << 16) | u32::from(x / 2);
        let mut count: HashMap<u32, u32> = HashMap::new();
        for p in self.pixels.iter().flatten() {
            *count.entry(key(*p)).or_default() += 1;
        }
        let limit = self
            .max_recurrence
            .map_or(u32::MAX, |r| (r * self.frames.len() as f64).max(5.0) as u32);
        let recurs = |p: (u16, u16)| -> bool {
            let k = key(p);
            let (y, x) = (i64::from(k >> 16), i64::from(k & 0xffff));
            let mut n = 0;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (yy, xx) = (y + dy, x + dx);
                    if yy >= 0 && xx >= 0 {
                        n += count
                            .get(&(((yy as u32) << 16) | xx as u32))
                            .copied()
                            .unwrap_or(0);
                    }
                }
            }
            n >= limit
        };
        let is_hot = |(x, y): (u16, u16)| -> bool {
            let Some((mask, w)) = hot else { return false };
            let h = mask.len() / w.max(1);
            (-1i64..=1).any(|dy| {
                (-1i64..=1).any(|dx| {
                    let (xx, yy) = (i64::from(x) + dx, i64::from(y) + dy);
                    (0..w as i64).contains(&xx)
                        && (0..h as i64).contains(&yy)
                        && mask[yy as usize * w + xx as usize]
                })
            })
        };
        let (mut n_hot, mut n_recur) = (0, 0);
        for (f, px) in self.frames.iter_mut().zip(&self.pixels) {
            let mut i = 0;
            f.retain(|_| {
                let p = px[i];
                i += 1;
                if is_hot(p) {
                    n_hot += 1;
                    false
                } else if recurs(p) {
                    n_recur += 1;
                    false
                } else {
                    true
                }
            });
        }
        let min = self.min_spots as usize;
        self.frames.retain(|f| f.len() >= min);
        self.pixels.clear();
        (n_hot, n_recur)
    }

    /// Fit every candidate, log the comparison, and write `output.cells`
    /// (docs/indexing.md §2.4). The file is written whatever the outcome; its
    /// `status` says which. `hot`: the hot-pixel mask (`true` = hot) and its width,
    /// when counted.
    /// Returns the best candidate's fitted beam offset (px) when it is decisive.
    pub fn report(
        mut self,
        params: &Params,
        hot: Option<(&[bool], usize)>,
    ) -> Result<Option<[f64; 2]>, String> {
        let mut file = CellsFile {
            schema: SCHEMA_ID,
            schema_version: SCHEMA_VERSION,
            program: "quicken screen",
            quicken_version: crate::VERSION,
            status: Status::TooFewFrames,
            summary: String::new(),
            warnings: Vec::new(),
            decisive_threshold: params.cell.decisive,
            inputs: std::mem::take(&mut self.inputs),
            header_beam_centre_px: self.beam_centre,
            frames_screened: self.screened,
            frames_with_min_spots: self.seen,
            parameters: Parameters {
                cell: params.cell.clone(),
                geometry_uncertainty: params.geometry.uncertainty.clone(),
            },
            spots_left_out: SpotsLeftOut::default(),
            frames: 0,
            rings_found_d: None,
            d_range: None,
            d_excluded: None,
            spots: None,
            best: None,
            runner_up: None,
            ln_bayes_factor: None,
            ln_bayes_factor_bootstrap_5pct: None,
            best_decoy: None,
            ln_bayes_factor_over_decoys: None,
            ln_bayes_factor_over_decoys_bootstrap_5pct: None,
            candidates: None,
            histogram: None,
        };
        (file.status, file.summary) = self.analyse(params, hot, &mut file)?;
        for w in &file.warnings {
            warn!("Cell candidates ({}): {}", w.code.as_str(), w.message);
        }
        info!("Cell: {}", file.summary);
        if let Some(out) = &params.output.cells {
            std::fs::write(
                out,
                serde_json::to_string_pretty(&file).map_err(|e| e.to_string())? + "\n",
            )
            .map_err(|e| format!("{out}: {e}"))?;
            info!("Wrote the cell result to {out}");
        }
        let offset = (file.status == Status::Decisive)
            .then(|| {
                file.candidates.as_ref().and_then(|cs| {
                    cs.iter()
                        .find(|c| !c.decoy && Some(&c.name) == file.best.as_ref())
                        .map(|c| c.beam_offset_px)
                })
            })
            .flatten();
        Ok(offset)
    }

    fn analyse(
        mut self,
        params: &Params,
        hot: Option<(&[bool], usize)>,
        out: &mut CellsFile,
    ) -> Result<(Status, String), String> {
        let c = &params.cell;
        let u = &params.geometry.uncertainty;
        let n_spots: usize = self.frames.iter().map(Vec::len).sum();
        let seen_frames = self.frames.len();
        let (n_hot, n_recur) = self.drop_fixed(hot);
        info!(
            "Cell candidates: of {} spots, left out {} on rings (≥ {} spots of a frame within \
             {RING_WIDTH_PX} px of 1/d), {n_hot} on hot pixels and {n_recur} recurring at the \
             same pixels on ≥ {:.0}% of the frames; {} of {seen_frames} frames keep ≥ {} spots",
            n_spots + self.n_ring,
            self.n_ring,
            c.ring_spots.map_or("-".to_string(), |n| n.to_string()),
            100.0 * c.max_recurrence.unwrap_or(f64::NAN),
            self.frames.len(),
            c.min_spots
        );
        out.spots_left_out = SpotsLeftOut {
            rings: self.n_ring,
            hot_pixels: n_hot,
            recurring: n_recur,
        };
        out.frames = self.frames.len();
        if self.frames.len() < MIN_FRAMES {
            return Ok((
                Status::TooFewFrames,
                format!(
                    "too few frames to compare cells: {} with ≥ {} spots (after leaving out \
                     rings and hot pixels) of {} screened, at least {MIN_FRAMES} needed",
                    self.frames.len(),
                    c.min_spots,
                    self.screened
                ),
            ));
        }
        // The q window: given, or from the spots.
        let mut all: Vec<f64> = self
            .frames
            .iter()
            .flatten()
            .map(|s| f64::from(s.q))
            .collect();
        all.sort_by(f64::total_cmp);
        let pct = |p: f64| all[((all.len() - 1) as f64 * p) as usize];
        let q_min = c
            .d_max
            .map_or_else(|| pct(0.005).max(1.0 / DEFAULT_D_MAX), |d| 1.0 / d);
        let q_max = c
            .d_min
            .map_or_else(|| pct(0.98).min(1.0 / DEFAULT_D_MIN), |d| 1.0 / d);
        if q_max.is_nan() || q_min.is_nan() || q_max <= q_min {
            return Err(format!(
                "cell: empty resolution window (d {:.2}–{:.2} Å)",
                1.0 / q_min,
                1.0 / q_max
            ));
        }
        let mut exclude: Vec<(f64, f64)> = c
            .exclude_resolution_range
            .iter()
            .map(|&[a, b]| {
                let (lo, hi) = (1.0 / a.max(b), 1.0 / a.min(b));
                (lo, hi)
            })
            .collect();
        if c.exclude_ice {
            // DIALS' ice-ring half-width, 0.002 in 1/d².
            exclude.extend(ICE_D.iter().map(|d| {
                let s2 = 1.0 / (d * d);
                ((s2 - 0.002).sqrt(), (s2 + 0.002).sqrt())
            }));
        }
        // Rings across the dataset, from the per-frame ring finder over all frames.
        let mut dataset_rings = Vec::new();
        {
            let mut g: Vec<f64> = self
                .frames
                .iter()
                .flatten()
                .map(|s| f64::from(s.gx).hypot(f64::from(s.gy)))
                .collect();
            if !g.is_empty() {
                let m = g.len() / 2;
                let grad = *g.select_nth_unstable_by(m, f64::total_cmp).1;
                dataset_rings = self.dataset_rings(DATASET_RING_WIDTH_PX * grad);
                if !dataset_rings.is_empty() {
                    info!(
                        "Cell candidates: leaving out rings found on ≥ {:.1}% of {} frames, \
                         d {}",
                        100.0 * c.min_ring_frames.unwrap_or(0.0),
                        self.screened,
                        dataset_rings
                            .iter()
                            .map(|&r| d_range(r))
                            .collect::<Vec<_>>()
                            .join(", ")
                    );
                }
                exclude.extend(dataset_rings.iter().copied());
            }
        }
        out.rings_found_d = Some(
            dataset_rings
                .iter()
                .map(|&(lo, hi)| [1.0 / hi, 1.0 / lo])
                .collect(),
        );
        let mut pool = Pool {
            frames: self.frames,
        };
        let mut settings = Settings {
            q_min,
            q_max,
            exclude,
            beam_centre_sigma: u.beam_centre,
            scale_sigma: (u.distance / self.distance.unwrap_or(f64::INFINITY))
                .hypot(u.wavelength)
                .hypot(c.scale_uncertainty),
            jitter: u.wavelength_jitter,
            bandwidth: u.bandwidth,
            sigma_q: 0.0,
        };
        for f in &mut pool.frames {
            f.retain(|s| settings.keeps(f64::from(s.q)));
        }
        out.d_range = Some([1.0 / q_min, 1.0 / q_max]);
        out.d_excluded = Some(
            settings
                .exclude
                .iter()
                .map(|&(lo, hi)| [1.0 / hi, 1.0 / lo])
                .collect(),
        );
        // Starting line width: 0.3 px of centroid error.
        let mut g: Vec<f64> = pool
            .frames
            .iter()
            .flatten()
            .map(|s| f64::from(s.gx).hypot(f64::from(s.gy)))
            .collect();
        if g.is_empty() {
            return Ok((
                Status::NoSpots,
                format!(
                    "no spots at d {:.1}–{:.2} Å to compare cells",
                    1.0 / q_min,
                    1.0 / q_max
                ),
            ));
        }
        let m = g.len() / 2;
        settings.sigma_q = 0.3 * *g.select_nth_unstable_by(m, f64::total_cmp).1;
        out.spots = Some(pool.n_spots());
        info!(
            "Cell candidates: {} frames with ≥ {} spots ({} seen), {} spots at d {:.1}–{:.2} Å; \
             fitting the beam centre (±{} px), scale (±{:.2}%) and line width, with ±{:.2}% \
             shot-to-shot wavelength jitter",
            pool.frames.len(),
            c.min_spots,
            self.seen,
            pool.n_spots(),
            1.0 / q_min,
            1.0 / q_max,
            u.beam_centre,
            100.0 * settings.scale_sigma,
            100.0 * u.wavelength_jitter
        );
        // A debugging dump of the spots and settings, for quicken-index's
        // examples/cells_fit.rs.
        if let Some(path) = std::env::var_os("QUICKEN_CELLS_DUMP") {
            pool.write(&settings, std::path::Path::new(&path))
                .map_err(|e| format!("QUICKEN_CELLS_DUMP: {e}"))?;
            info!("Wrote the cell spot pool to {}", path.to_string_lossy());
        }
        let bg = Background::new(&pool, &settings);
        let models: Vec<Model> = self
            .candidates
            .iter()
            .map(|cand| Model::new(cand, &settings, &bg))
            .collect();
        let n_real = self.candidates.len();
        let name = |i: usize| self.candidates[i].name.as_str();
        let warnings = &mut out.warnings;
        for i in 0..n_real {
            for j in i + 1..n_real {
                let s = powder::similarity(&models[i], &models[j]);
                if s > 0.5 {
                    warnings.push(Warning {
                        code: WarningCode::SimilarLines,
                        message: format!(
                            "{} and {} have similar lines (correlation {s:.2} within the scale \
                             uncertainty): this test may not tell them apart",
                            name(i),
                            name(j)
                        ),
                    });
                }
            }
        }
        let fits: Vec<Fit> = models
            .iter()
            .zip(&self.candidates)
            .map(|(m, cand)| {
                let start = std::time::Instant::now();
                let f = m.fit(&pool, c.search_frames);
                info!(
                    "  fitted {} in {:.1} s",
                    cand.name,
                    start.elapsed().as_secs_f64()
                );
                f
            })
            .collect();
        let real: Vec<&Fit> = fits.iter().collect();
        let cmp = powder::compare(&real, N_BOOT);
        let best = cmp.order[0];
        let second = cmp.order.get(1).copied();
        // Calibration: the best against wrong cells of its own kind, fitted the same
        // way (docs/indexing.md §2.5).
        // Not worth calibrating a candidate that does not fit at all.
        let n_decoys = if c.decoy && fits[best].llr >= 2.5 * (pool.frames.len() as f64).ln() {
            c.decoys
        } else {
            0
        };
        let decoy_cands = powder::decoys(&self.candidates[best], n_decoys, settings.scale_sigma);
        let start = std::time::Instant::now();
        let decoy_fits: Vec<Fit> = decoy_cands
            .par_iter()
            .map(|d| Model::new(d, &settings, &bg).fit(&pool, c.search_frames))
            .collect();
        if n_decoys > 0 {
            info!(
                "  fitted {n_decoys} decoys of {} in {:.1} s",
                self.candidates[best].name,
                start.elapsed().as_secs_f64()
            );
        }
        // The best decoy, and the best candidate's margin over it.
        let over_decoys = (!decoy_fits.is_empty()).then(|| {
            let score = |f: &Fit| f.llr + f.log_prior;
            let top = (0..decoy_fits.len())
                .max_by(|&a, &b| score(&decoy_fits[a]).total_cmp(&score(&decoy_fits[b])))
                .unwrap_or(0);
            let (d, low) = powder::margin(&fits[best], &decoy_fits[top], N_BOOT);
            (top, d, low)
        });
        let name_w = self
            .candidates
            .iter()
            .map(|c| c.name.len())
            .max()
            .unwrap_or(4)
            .max(4);
        info!(
            "  {:<name_w$}  {:>10}  {:>9}  {:>15}  {:>8}  {:>5}  {:>9}",
            "cell", "ln LR", "posterior", "beam offset px", "scale", "w", "σ (1/Å)"
        );
        for (k, (f, cand)) in fits
            .iter()
            .chain(&decoy_fits)
            .zip(self.candidates.iter().chain(&decoy_cands))
            .enumerate()
        {
            let p = f.params;
            let post = cmp
                .posterior
                .get(k)
                .map_or("-".to_string(), |v| format!("{v:.3}"));
            info!(
                "  {:<name_w$}  {:>10.1}  {:>9}  {:>+7.2},{:>+7.2}  {:>8.5}  {:>5.2}  {:>9.2e}",
                cand.name, f.llr, post, p.dx, p.dy, p.scale, p.w, p.sigma
            );
        }
        // ln LR against no lattice is a profile likelihood over 5 fitted parameters.
        let fit_threshold = 2.5 * (pool.frames.len() as f64).ln();
        let fits_at_all = fits[best].llr >= fit_threshold;
        if !fits_at_all {
            warnings.push(Warning {
                code: WarningCode::NoCandidateFits,
                message: format!(
                    "no candidate fits clearly: the best, {}, has ln LR {:.1} against no \
                     lattice, below {fit_threshold:.1} for 5 fitted parameters",
                    name(best),
                    fits[best].llr
                ),
            });
        }
        // The best stands out from its decoys.
        let calibrated = over_decoys.is_none_or(|(_, _, low)| low > c.decisive);
        if let Some((top, delta, low)) = over_decoys
            && !calibrated
        {
            warnings.push(Warning {
                code: WarningCode::DecoyCompetitive,
                message: format!(
                    "{} does not stand out from {n_decoys} decoys (wrong cells of the same \
                     kind): ln B {delta:.1} over the best, {} (bootstrap 5%: {low:.1}), not \
                     above {}; its fit is not evidence for its cell",
                    name(best),
                    decoy_cands[top].name,
                    c.decisive
                ),
            });
        }
        let status = if !fits_at_all {
            Status::NoFit
        } else if !calibrated || second.is_some_and(|_| cmp.delta_low <= c.decisive) {
            Status::NotDecisive
        } else {
            Status::Decisive
        };
        let bc = self.beam_centre;
        let cand_fit = |k: usize| {
            let (cand, f) = if k < n_real {
                (&self.candidates[k], &fits[k])
            } else {
                (&decoy_cands[k - n_real], &decoy_fits[k - n_real])
            };
            let p = f.params;
            let mut implied = cand.cell.params;
            for v in &mut implied[..3] {
                *v *= p.scale;
            }
            CandidateFit {
                name: cand.name.clone(),
                unit_cell: cand.cell.params,
                space_group: cand.group.xhm.to_string(),
                decoy: k >= n_real,
                ln_lr: f.llr,
                log_prior: f.log_prior,
                posterior: cmp.posterior.get(k).copied(),
                implied_unit_cell: implied,
                beam_offset_px: [p.dx, p.dy],
                beam_centre_px: bc.map(|b| [b[0] + p.dx, b[1] + p.dy]),
                scale: p.scale,
                w: p.w,
                sigma: p.sigma,
            }
        };
        let decoy_text = match over_decoys {
            Some((_, d, low)) => {
                format!(", ln B {d:.0} over its best decoy (bootstrap 5%: {low:.0})")
            }
            None => String::new(),
        };
        let cell_text = |k: usize| {
            let cand = &self.candidates[k];
            let s = fits[k].params.scale;
            let [a, b, cc, al, be, ga] = cand.cell.params;
            format!(
                "{} ({}, ≈ {:.1} {:.1} {:.1} {} {} {})",
                cand.name,
                cand.group.xhm,
                a * s,
                b * s,
                cc * s,
                al,
                be,
                ga
            )
        };
        let versus = |s: usize| {
            format!(
                "ln B {:.0} over {} (bootstrap 5%: {:.0})",
                cmp.delta,
                name(s),
                cmp.delta_low
            )
        };
        let n_frames = pool.frames.len();
        let summary = match (status, second) {
            (Status::Decisive, Some(s)) => format!(
                "{}: decisive, {}{decoy_text}; {n_frames} frames",
                cell_text(best),
                versus(s)
            ),
            (Status::Decisive, None) => format!(
                "{}: fits (the only candidate){decoy_text}; {n_frames} frames",
                cell_text(best)
            ),
            (Status::NotDecisive, Some(s)) => format!(
                "not decisive: best {}, {}{decoy_text}{}; {n_frames} frames",
                cell_text(best),
                versus(s),
                if calibrated {
                    ""
                } else {
                    ": no better than wrong cells of its kind"
                }
            ),
            (Status::NotDecisive, None) => format!(
                "not decisive: {}{decoy_text}: no better than wrong cells of its kind; \
                 {n_frames} frames",
                cell_text(best)
            ),
            _ => format!(
                "no candidate fits: best {} with ln LR {:.0} against no lattice; {n_frames} frames",
                name(best),
                fits[best].llr
            ),
        };
        out.best = Some(name(best).to_string());
        out.runner_up = second.map(|s| name(s).to_string());
        // JSON has no infinity (one candidate: no runner-up).
        out.ln_bayes_factor = Some(cmp.delta).filter(|v| v.is_finite());
        out.ln_bayes_factor_bootstrap_5pct = Some(cmp.delta_low).filter(|v| v.is_finite());
        out.candidates = Some((0..n_real + decoy_fits.len()).map(cand_fit).collect());
        if let Some((top, d, low)) = over_decoys {
            out.best_decoy = Some(decoy_cands[top].name.clone());
            out.ln_bayes_factor_over_decoys = Some(d);
            out.ln_bayes_factor_over_decoys_bootstrap_5pct = Some(low);
        }
        if c.histogram {
            out.histogram = Some(histogram(
                &self.candidates,
                &models,
                &fits,
                &cmp,
                &pool,
                &settings,
            ));
        }
        Ok((status, summary))
    }
}

/// Fewer usable frames than this: no comparison.
const MIN_FRAMES: usize = 20;

fn d_range((lo, hi): (f64, f64)) -> String {
    format!("{:.2}–{:.2} Å", 1.0 / hi, 1.0 / lo)
}

/// `cell.histogram`: the pooled q histogram at the best fit's geometry (counts and the
/// smooth background per bin) and each candidate's lines, for `tools/plot_cells.py`.
fn histogram(
    candidates: &[Candidate],
    models: &[Model],
    fits: &[Fit],
    cmp: &powder::Comparison,
    pool: &Pool,
    s: &Settings,
) -> Histogram {
    let best = fits[cmp.order[0]].params;
    let n_bins = 2000;
    let step = (s.q_max - s.q_min) / n_bins as f64;
    let mut counts = vec![0u32; n_bins];
    for sp in pool.frames.iter().flatten() {
        let q = best.scale * sp.q_at(best.dx, best.dy);
        let b = ((q - s.q_min) / step).floor();
        if b >= 0.0 && (b as usize) < n_bins {
            counts[b as usize] += 1;
        }
    }
    let bg = Background::new(pool, s);
    let centres: Vec<f64> = (0..n_bins)
        .map(|i| s.q_min + (i as f64 + 0.5) * step)
        .collect();
    let lines: Vec<Lines> = candidates
        .iter()
        .zip(models)
        .map(|(c, m)| {
            let (q, mult): (Vec<f64>, Vec<u32>) = m
                .lines
                .q
                .iter()
                .zip(&m.lines.multiplicity)
                .filter(|(q, _)| **q <= s.q_max)
                .map(|(q, m)| (*q, *m))
                .unzip();
            Lines {
                name: c.name.clone(),
                q,
                multiplicity: mult,
            }
        })
        .collect();
    Histogram {
        background: centres.iter().map(|&q| bg.at(q) * step).collect(),
        q: centres,
        count: counts,
        q_range: [s.q_min, s.q_max],
        q_excluded: s.exclude.iter().map(|&(lo, hi)| [lo, hi]).collect(),
        lines,
    }
}
