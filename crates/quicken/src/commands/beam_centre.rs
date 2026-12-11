//! `screen`'s dataset beam-centre estimates (docs/spotfinding.md §4): per file, per pool
//! of files that share a detector and beam, where the methods agree, and
//! `output.beam_centre`.

use dx2rs::Detector;
use dx2rs::geometry::{Vec3, dot};
use quicken_screen::background::{self, BackgroundSum};
use quicken_screen::beam::{self, SpotCloud};
use quicken_screen::rings::RingGeometry;
use quicken_screen::shape;
use tracing::{info, warn};

use super::beam_centre_file::{
    BeamCentreFile, Confidence, Consensus, Estimate, FileBeamCentre, Method, Pool as PoolRecord,
    Recommendation, SCHEMA_ID, SCHEMA_VERSION, Source, Warning, WarningCode,
};
use crate::params::screen::Params;

/// Spots kept for the dataset beam-centre estimates.
pub const CLOUD_CAP: usize = 200_000;
/// Above this fraction of recurring spots ([`SpotCloud::recurrence`]) the spot-based
/// estimates are not attempted.
const MAX_RECURRENCE: f64 = 0.3;
/// Pooled files' detector distances (mm) and wavelengths (relative) agree within these.
const POOL_DISTANCE: f64 = 0.5;
const POOL_WAVELENGTH: f64 = 1e-3;
/// The uncertainty (px) assumed for an estimate without one, in the consensus.
const UNKNOWN_SIGMA: f64 = 1.0;
/// The smallest uncertainty (px) an estimate is trusted to, in the consensus: the
/// even/odd splits miss systematic errors (on PAL runs 283 and 293 the virtual powder
/// claimed ± 0.01 px and moved 0.5 px between the runs).
const MIN_SIGMA: f64 = 0.25;
/// The point-symmetry search's final step (px); its rounding error is step/√12.
const SYMMETRY_STEP: f64 = 0.25;
/// Rotation data: the narrowest sweep for a spot-based estimate (degrees). On quicken
/// sim sweeps point symmetry is exact from 30° and wrong at 10° (docs/spotfinding.md §4).
const MIN_ROTATION_SWEEP: f64 = 20.0;

/// What one set of frames (a file, or a pool of files) gives the estimates.
pub struct Sources<'a> {
    /// For the log, e.g. ` (pool 1: files 1, 2)`; empty for a single file.
    pub label: &'a str,
    /// The (header) centre the offsets are from.
    pub centre: (f64, f64),
    /// The per-frame ring fits' offsets from `centre`.
    pub fits: Vec<(f64, f64)>,
    pub n_frames: usize,
    pub background: Option<&'a BackgroundSum>,
    pub geometry: Option<&'a (Detector, Vec3)>,
    /// Hot pixels, left out of the background.
    pub hot: Option<&'a [bool]>,
    pub rings: Option<&'a RingGeometry>,
    pub cloud: Option<&'a SpotCloud>,
    pub static_mask: Option<&'a [bool]>,
    /// (height, width).
    pub shape: (usize, usize),
    /// Rotation data: the sweep's width (degrees); `None` for stills.
    pub sweep_deg: Option<f64>,
}

/// Every method's estimate from `s`, logged.
pub fn estimate(mut s: Sources, params: &Params) -> Vec<Estimate> {
    let centre = s.centre;
    let label = s.label;
    let mut out = Vec::new();
    let mut push = |method: Method, dx: f64, dy: f64, sigma: f64, n: usize, rings_d| {
        out.push(Estimate {
            method,
            centre_px: [round(centre.0 + dx), round(centre.1 + dy)],
            offset_px: [round(dx), round(dy)],
            sigma_px: sigma.is_finite().then_some(round(sigma)),
            n,
            rings_d,
        });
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
    let max_offset = params.beam_centre.max_offset;
    let fits = &mut s.fits;
    if fits.len() >= 3 {
        let mut x: Vec<f64> = fits.iter().map(|f| f.0).collect();
        let mut y: Vec<f64> = fits.iter().map(|f| f.1).collect();
        let (mx, my) = (shape::median(&mut x), shape::median(&mut y));
        // Standard error of the median from the MAD (normal errors).
        let spread = |v: &[f64], m: f64| {
            let mut d: Vec<f64> = v.iter().map(|a| (a - m).abs()).collect();
            1.4826 * shape::median(&mut d) * 1.2533 / (v.len() as f64).sqrt()
        };
        let sigma = spread(&x, mx).hypot(spread(&y, my));
        info!(
            "Beam centre offset{label} (median of {} per-frame ring fits within {max_offset} \
             px): {mx:+.2}, {my:+.2} px (± {sigma:.2}) {}",
            fits.len(),
            rerun(mx, my)
        );
        push(Method::RingFitMedian, mx, my, sigma, fits.len(), None);
    } else {
        info!(
            "Beam centre{label}: {} of {} frames have a ring fit within {max_offset} px",
            fits.len(),
            s.n_frames,
        );
    }
    if let (Some(sum), Some((detector, s0))) = (s.background, s.geometry) {
        let panel = detector.panel(0);
        let s0 = *s0;
        match background::estimate(
            sum,
            centre,
            params.beam_centre.background_search,
            s.hot,
            |x, y| panel.resolution_at_pixel(s0, [x, y]),
        ) {
            Some(e) => {
                info!(
                    "Beam centre offset{label} (average background of {} frames, rings at {} \
                     Å): {:+.2}, {:+.2} px (± {:.2}, RMS {:.2} px) {}",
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
                );
                let d = e.rings.iter().map(|r| round(r.1)).collect();
                push(
                    Method::AverageBackground,
                    e.dx,
                    e.dy,
                    e.sigma,
                    e.frames,
                    Some(d),
                );
            }
            None => info!(
                "Beam centre offset{label} (average background of {} frames): no rings, no \
                 estimate",
                sum.frames_summed()
            ),
        }
    }
    let (Some(rings), Some(cloud)) = (s.rings, s.cloud) else {
        return out;
    };
    if cloud.len() < 1000 {
        info!(
            "Beam centre{label}: too few spots ({}) for a dataset estimate",
            cloud.len()
        );
        return out;
    }
    if let Some(sweep) = s.sweep_deg
        && sweep < MIN_ROTATION_SWEEP
    {
        info!(
            "Beam centre{label}: no spot-based dataset estimate: a {sweep:.1}° sweep (needs \
             {MIN_ROTATION_SWEEP}°)"
        );
        return out;
    }
    let recurrence = cloud.recurrence(centre);
    if recurrence > MAX_RECURRENCE {
        info!(
            "Beam centre{label}: no spot-based dataset estimate: {:.0}% of the spots recur at \
             the same pixels (preferred orientation?), so the spot distribution is not \
             rotationally symmetric",
            100.0 * recurrence
        );
        return out;
    }
    let (h, w) = s.shape;
    let mut show = |method: Method, name: &str, e: Option<beam::Estimate>| match e {
        Some(e) => {
            info!(
                "Beam centre offset{label} ({name}, {} spots): {:+.2}, {:+.2} px (± {:.2}) → \
                 ({:.2}, {:.2})",
                e.n,
                e.dx,
                e.dy,
                e.sigma,
                centre.0 + e.dx,
                centre.1 + e.dy
            );
            let sigma = if method == Method::PointSymmetry {
                e.sigma.max(SYMMETRY_STEP / 12f64.sqrt())
            } else {
                e.sigma
            };
            push(method, e.dx, e.dy, sigma, e.n, None);
        }
        None => info!("Beam centre offset{label} ({name}): no estimate"),
    };
    // Not for rotation data: one crystal's many close d-spacings make no clean rings,
    // and on 8BXT it was 7.6 px off with σ 0.07 (docs/validation.md, beam centre).
    if s.sweep_deg.is_none() {
        show(
            Method::VirtualPowder,
            "virtual powder",
            beam::virtual_powder(rings, cloud),
        );
    }
    show(
        Method::PointSymmetry,
        "point symmetry",
        beam::point_symmetry(w, h, s.static_mask, centre, cloud, max_offset),
    );
    out
}

fn round(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// An estimate's uncertainty as the consensus uses it.
fn sigma_of(e: &Estimate) -> f64 {
    e.sigma_px.unwrap_or(UNKNOWN_SIGMA).max(MIN_SIGMA)
}

fn distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// Whether two centres agree: within 3σ combined, plus 0.5 px.
fn agree(a: [f64; 2], sa: f64, b: [f64; 2], sb: f64) -> bool {
    distance(a, b) <= 3.0 * sa.hypot(sb) + 0.5
}

/// The largest group of estimates that agree with one of them; ties go to the more
/// robust method ([`Method`] order), then the smaller uncertainty. Its centre is the
/// inverse-variance mean.
pub fn consensus(estimates: &[Estimate]) -> Consensus {
    let mut best: Option<Vec<usize>> = None;
    let rank = |g: &[usize]| {
        let m = g.iter().map(|&i| estimates[i].method).min();
        let s = g
            .iter()
            .map(|&i| sigma_of(&estimates[i]))
            .fold(f64::INFINITY, f64::min);
        (std::cmp::Reverse(g.len()), m, s)
    };
    for a in estimates {
        let group: Vec<usize> = estimates
            .iter()
            .enumerate()
            .filter(|(_, b)| agree(a.centre_px, sigma_of(a), b.centre_px, sigma_of(b)))
            .map(|(j, _)| j)
            .collect();
        let better = best.as_ref().is_none_or(|b| {
            let (x, y) = (rank(&group), rank(b));
            (x.0, x.1)
                .cmp(&(y.0, y.1))
                .then(x.2.total_cmp(&y.2))
                .is_lt()
        });
        if better {
            best = Some(group);
        }
    }
    let Some(group) = best else {
        return Consensus {
            centre_px: None,
            sigma_px: None,
            confidence: None,
            methods: Vec::new(),
        };
    };
    let (mut sx, mut sy, mut sw) = (0.0, 0.0, 0.0);
    for &i in &group {
        let e = &estimates[i];
        let w = sigma_of(e).powi(-2);
        sx += w * e.centre_px[0];
        sy += w * e.centre_px[1];
        sw += w;
    }
    let mut sigma = sw.sqrt().recip();
    // Three or more: the per-axis median, so one stray member moves it little, with the
    // larger of the two uncertainties.
    let centre = if group.len() >= 3 {
        let mut x: Vec<f64> = group.iter().map(|&i| estimates[i].centre_px[0]).collect();
        let mut y: Vec<f64> = group.iter().map(|&i| estimates[i].centre_px[1]).collect();
        let c = [shape::median(&mut x), shape::median(&mut y)];
        let mut d: Vec<f64> = group
            .iter()
            .map(|&i| distance(estimates[i].centre_px, c))
            .collect();
        let spread = 1.4826 * 1.2533 * shape::median(&mut d) / (group.len() as f64).sqrt();
        sigma = sigma.max(spread);
        c
    } else {
        [sx / sw, sy / sw]
    };
    let centre = [round(centre[0]), round(centre[1])];
    let known = group.iter().any(|&i| estimates[i].sigma_px.is_some());
    let mut methods: Vec<Method> = group.iter().map(|&i| estimates[i].method).collect();
    methods.sort();
    methods.dedup();
    let confidence = match (methods.len(), estimates.len()) {
        (2.., _) => Confidence::Agreed,
        (_, 1) => Confidence::Single,
        _ => Confidence::Conflict,
    };
    Consensus {
        centre_px: Some(centre),
        sigma_px: known.then(|| round(sigma)),
        confidence: Some(confidence),
        methods,
    }
}

fn recommendation(c: &Consensus, source: Source) -> Option<Recommendation> {
    Some(Recommendation {
        centre_px: c.centre_px?,
        sigma_px: c.sigma_px,
        confidence: c.confidence?,
        methods: c.methods.clone(),
        source,
    })
}

/// What pooled files must share.
#[derive(Debug, Clone)]
struct Key {
    size: [usize; 2],
    pixel: [f64; 2],
    fast: Vec3,
    slow: Vec3,
    distance: f64,
    wavelength: f64,
}

impl Key {
    fn new((detector, s0): &(Detector, Vec3)) -> Key {
        let p = detector.panel(0);
        Key {
            size: p.image_size,
            pixel: p.pixel_size,
            fast: p.fast_axis,
            slow: p.slow_axis,
            distance: dot(p.origin, p.normal()).abs(),
            wavelength: 1.0 / dot(*s0, *s0).sqrt(),
        }
    }

    fn matches(&self, o: &Key) -> bool {
        self.size == o.size
            && (0..2).all(|i| (self.pixel[i] - o.pixel[i]).abs() <= 1e-6 * self.pixel[i])
            && dot(self.fast, o.fast) > 0.9999
            && dot(self.slow, o.slow) > 0.9999
            && (self.distance - o.distance).abs() <= POOL_DISTANCE
            && (self.wavelength - o.wavelength).abs() <= POOL_WAVELENGTH * self.wavelength
    }
}

/// Files estimated together.
struct Pool {
    key: Key,
    files: Vec<u32>,
    frames: usize,
    /// The first file's header centre.
    centre: (f64, f64),
    /// Per-frame ring fits, absolute.
    fits: Vec<(f64, f64)>,
    /// Kept only with several input files (one file: its own are the pool's).
    cloud: Option<SpotCloud>,
    background: Option<BackgroundSum>,
    geometry: (Detector, Vec3),
    rings: Option<RingGeometry>,
    static_mask: Option<Vec<bool>>,
    shape: (usize, usize),
    /// The files' total rotation (degrees) if every one is a rotation sweep; `None`
    /// if any is stills.
    sweep_deg: Option<f64>,
}

/// One file, as the screening loop describes it.
pub struct FileInfo<'a> {
    pub path: &'a str,
    pub centre: Option<(f64, f64)>,
    pub geometry: Option<&'a (Detector, Vec3)>,
    pub rings: Option<&'a RingGeometry>,
    pub static_mask: Option<&'a [bool]>,
    /// (height, width).
    pub shape: (usize, usize),
    /// Rotation data: the sweep's width (degrees). The spot cloud then holds each
    /// reflection once ([`quicken_screen::beam::SweepDedup`]).
    pub sweep_deg: Option<f64>,
}

/// What screening one file collected.
pub struct FileData<'a> {
    /// From [`BeamCentres::start_file`].
    pub pool: Option<usize>,
    pub cloud: Option<&'a SpotCloud>,
    pub background: Option<&'a BackgroundSum>,
    /// The per-frame ring fits' offsets from the header centre.
    pub fits: Vec<(f64, f64)>,
    pub n_frames: usize,
    /// The hot pixels counted so far.
    pub hot: Option<&'a [bool]>,
}

/// The estimates of every file and pool, collected while screening.
pub struct BeamCentres {
    pools: Vec<Pool>,
    files: Vec<FileBeamCentre>,
    pooling: bool,
    multi: bool,
}

impl BeamCentres {
    /// `None` unless `beam_centre.estimate`.
    pub fn new(params: &Params, n_inputs: usize) -> Result<Option<BeamCentres>, String> {
        if !params.beam_centre.estimate {
            if params.output.beam_centre.is_some() {
                return Err("output.beam_centre needs beam_centre.estimate=True".into());
            }
            return Ok(None);
        }
        Ok(Some(BeamCentres {
            pools: Vec::new(),
            files: Vec::new(),
            pooling: params.beam_centre.pool && n_inputs > 1,
            multi: n_inputs > 1,
        }))
    }

    /// The pool for the next file (`None`: not estimated). With pooling off, each
    /// file has its own.
    pub fn start_file(&mut self, f: &FileInfo) -> Option<usize> {
        let (centre, geometry) = (f.centre?, f.geometry?);
        let key = Key::new(geometry);
        let file = self.files.len() as u32 + 1;
        if self.pooling
            && let Some(i) = self.pools.iter().position(|p| p.key.matches(&key))
        {
            let p = &mut self.pools[i];
            p.files.push(file);
            p.sweep_deg = match (p.sweep_deg, f.sweep_deg) {
                (Some(a), Some(b)) => Some(a + b),
                _ => None,
            };
            return Some(i);
        }
        let (h, w) = f.shape;
        self.pools.push(Pool {
            key,
            files: vec![file],
            frames: 0,
            centre,
            fits: Vec::new(),
            cloud: self.pooling.then(|| SpotCloud::new(CLOUD_CAP)),
            background: self.pooling.then(|| BackgroundSum::new(w, h, 1, 1)),
            geometry: geometry.clone(),
            rings: f.rings.cloned(),
            static_mask: f.static_mask.map(<[bool]>::to_vec),
            shape: f.shape,
            sweep_deg: f.sweep_deg,
        });
        Some(self.pools.len() - 1)
    }

    /// Add one frame's spots to the pool's (frame `k` of the file).
    pub fn add_spots(&mut self, pool: Option<usize>, k: usize, spots: &[(f32, f32)]) {
        if let Some(p) = pool.map(|i| &mut self.pools[i])
            && let Some(c) = &mut p.cloud
        {
            c.add(p.frames + k, spots);
        }
    }

    /// The file's estimates (logged), and its data added to its pool.
    pub fn finish_file(&mut self, params: &Params, f: &FileInfo, d: FileData) {
        let FileData {
            pool,
            cloud,
            background,
            fits,
            n_frames,
            hot,
        } = d;
        let file = self.files.len() as u32 + 1;
        let label = if self.multi {
            format!(" (file {file})")
        } else {
            String::new()
        };
        let estimates = match (f.centre, pool) {
            (Some(centre), Some(i)) => {
                let p = &mut self.pools[i];
                let e = estimate(
                    Sources {
                        label: &label,
                        centre,
                        fits: fits.clone(),
                        n_frames,
                        background,
                        geometry: f.geometry,
                        hot,
                        rings: f.rings,
                        cloud,
                        static_mask: f.static_mask,
                        shape: f.shape,
                        sweep_deg: f.sweep_deg,
                    },
                    params,
                );
                p.fits
                    .extend(fits.iter().map(|(x, y)| (centre.0 + x, centre.1 + y)));
                if let (Some(pb), Some(b)) = (&p.background, background)
                    && !pb.absorb(b)
                {
                    warn!(
                        "Beam centre: file {file}'s background is not pooled (too many frames \
                         summed)"
                    );
                }
                p.frames += n_frames;
                e
            }
            _ => Vec::new(),
        };
        self.files.push(FileBeamCentre {
            file,
            path: f.path.to_string(),
            pool: pool.map(|i| i as u32 + 1),
            header_centre_px: f.centre.map(|c| [c.0, c.1]),
            frames: n_frames,
            consensus: consensus(&estimates),
            estimates,
            recommended: None,
        });
    }

    /// The pooled estimates, every consensus and recommendation; logged, and written
    /// to `output.beam_centre`. `hot`: the hot pixels over all files; `cell_offset`: a
    /// decisive candidate cell's fitted beam offset from each file's header centre.
    pub fn finish(
        mut self,
        params: &Params,
        inputs: Vec<String>,
        hot: Option<&[bool]>,
        cell_offset: Option<[f64; 2]>,
    ) -> Result<(), String> {
        let mut warnings: Vec<Warning> = Vec::new();
        let cell = |centre: [f64; 2]| {
            cell_offset.map(|o| Estimate {
                method: Method::CellFit,
                centre_px: [round(centre[0] + o[0]), round(centre[1] + o[1])],
                offset_px: [round(o[0]), round(o[1])],
                sigma_px: None,
                n: 0,
                rings_d: None,
            })
        };
        for f in &mut self.files {
            if let Some(e) = f.header_centre_px.and_then(cell) {
                f.estimates.push(e);
                f.consensus = consensus(&f.estimates);
            }
        }
        let mut pools = Vec::new();
        for (i, p) in self.pools.iter().enumerate() {
            let number = i as u32 + 1;
            let mut estimates = if p.files.len() == 1 {
                self.files[p.files[0] as usize - 1]
                    .estimates
                    .iter()
                    .filter(|e| e.method != Method::CellFit)
                    .cloned()
                    .collect()
            } else {
                let names: Vec<String> = p.files.iter().map(u32::to_string).collect();
                let label = format!(" (pool {number}: files {})", names.join(", "));
                estimate(
                    Sources {
                        label: &label,
                        centre: p.centre,
                        fits: p
                            .fits
                            .iter()
                            .map(|(x, y)| (x - p.centre.0, y - p.centre.1))
                            .collect(),
                        n_frames: p.frames,
                        background: p.background.as_ref(),
                        geometry: Some(&p.geometry),
                        hot,
                        rings: p.rings.as_ref(),
                        cloud: p.cloud.as_ref(),
                        static_mask: p.static_mask.as_deref(),
                        shape: p.shape,
                        sweep_deg: p.sweep_deg,
                    },
                    params,
                )
            };
            // The cell offset is from each file's header: one centre only if the
            // headers agree.
            let headers_agree = p.files.iter().all(|&k| {
                self.files[k as usize - 1]
                    .header_centre_px
                    .is_some_and(|c| distance(c, [p.centre.0, p.centre.1]) <= 0.5)
            });
            if headers_agree && let Some(e) = cell([p.centre.0, p.centre.1]) {
                estimates.push(e);
            }
            let c = consensus(&estimates);
            if c.confidence == Some(Confidence::Conflict) {
                warnings.push(Warning {
                    code: WarningCode::Conflict,
                    message: format!(
                        "pool {number} (files {:?}): no two methods agree; using {:?}, check it",
                        p.files, c.methods
                    ),
                });
            }
            pools.push(PoolRecord {
                pool: number,
                files: p.files.clone(),
                frames: p.frames,
                reference_centre_px: [p.centre.0, p.centre.1],
                estimates,
                consensus: c,
            });
        }
        for f in &mut self.files {
            let own = recommendation(&f.consensus, Source::File);
            // A one-file pool's estimates are the file's own.
            let multi = f
                .pool
                .is_some_and(|k| pools[k as usize - 1].files.len() > 1);
            let pooled = f
                .pool
                .filter(|_| multi)
                .and_then(|k| recommendation(&pools[k as usize - 1].consensus, Source::Pool));
            f.recommended = match (own, pooled) {
                (Some(o), Some(p)) => {
                    let (so, sp) = (
                        o.sigma_px.unwrap_or(UNKNOWN_SIGMA).max(MIN_SIGMA),
                        p.sigma_px.unwrap_or(UNKNOWN_SIGMA).max(MIN_SIGMA),
                    );
                    let trusted = o.confidence != Confidence::Conflict;
                    if trusted && !agree(o.centre_px, so, p.centre_px, sp) {
                        warnings.push(Warning {
                            code: WarningCode::BeamMoved,
                            message: format!(
                                "file {}: its own centre ({:.2}, {:.2}) disagrees with its \
                                 pool's ({:.2}, {:.2}): the beam or detector moved? It keeps \
                                 its own",
                                f.file,
                                o.centre_px[0],
                                o.centre_px[1],
                                p.centre_px[0],
                                p.centre_px[1]
                            ),
                        });
                        Some(o)
                    } else {
                        Some(p)
                    }
                }
                (o, p) => p.or(o),
            };
            if let (Some(r), Some(h)) = (&f.recommended, f.header_centre_px) {
                let s = r.sigma_px.unwrap_or(UNKNOWN_SIGMA);
                if distance(r.centre_px, h) > 3.0_f64.max(3.0 * s) {
                    warnings.push(Warning {
                        code: WarningCode::HeaderOff,
                        message: format!(
                            "file {}: the header centre ({:.2}, {:.2}) is {:.1} px from the \
                             estimate ({:.2}, {:.2})",
                            f.file,
                            h[0],
                            h[1],
                            distance(r.centre_px, h),
                            r.centre_px[0],
                            r.centre_px[1]
                        ),
                    });
                }
            }
        }
        // One centre for all, if every file has the same.
        let recommended = match &self.files[..] {
            [first, rest @ ..] => first.recommended.clone().filter(|r| {
                rest.iter().all(|f| {
                    f.recommended
                        .as_ref()
                        .is_some_and(|o| o.centre_px == r.centre_px)
                })
            }),
            [] => None,
        };
        for w in &warnings {
            warn!("Beam centre ({}): {}", w.code.as_str(), w.message);
        }
        let show = |what: &str, r: &Recommendation| {
            info!(
                "Beam centre{what}: ({:.2}, {:.2}){} ({:?}: {}); to use it: \
                 fast_slow_beam_centre={:.2},{:.2}",
                r.centre_px[0],
                r.centre_px[1],
                r.sigma_px.map_or(String::new(), |s| format!(" ± {s:.2}")),
                r.confidence,
                r.methods
                    .iter()
                    .map(|m| format!("{m:?}"))
                    .collect::<Vec<_>>()
                    .join(", "),
                r.centre_px[0],
                r.centre_px[1]
            )
        };
        match &recommended {
            Some(r) => show("", r),
            None => {
                for f in &self.files {
                    match &f.recommended {
                        Some(r) => show(&format!(" (file {})", f.file), r),
                        None => info!("Beam centre (file {}): no estimate", f.file),
                    }
                }
            }
        }
        if let Some(out) = &params.output.beam_centre {
            let file = BeamCentreFile {
                schema: SCHEMA_ID,
                schema_version: SCHEMA_VERSION,
                program: "quicken screen",
                quicken_version: crate::VERSION,
                inputs,
                parameters: params.beam_centre.clone(),
                recommended,
                warnings,
                files: self.files,
                pools,
            };
            std::fs::write(
                out,
                serde_json::to_string_pretty(&file).map_err(|e| e.to_string())? + "\n",
            )
            .map_err(|e| format!("{out}: {e}"))?;
            info!("Wrote the beam-centre estimates to {out}");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn est(method: Method, x: f64, y: f64, sigma: Option<f64>) -> Estimate {
        Estimate {
            method,
            centre_px: [x, y],
            offset_px: [0.0, 0.0],
            sigma_px: sigma,
            n: 1,
            rings_d: None,
        }
    }

    #[test]
    fn consensus_takes_the_agreeing_group_not_the_most_precise() {
        // Two spot-based estimates far off with small σ (as on PAL run 150), against
        // the background and the ring median agreeing.
        let e = [
            est(Method::AverageBackground, 719.3, 723.0, Some(0.12)),
            est(Method::RingFitMedian, 719.5, 723.1, Some(0.2)),
            est(Method::VirtualPowder, 741.0, 739.3, Some(0.1)),
            est(Method::PointSymmetry, 739.6, 719.9, Some(0.1)),
        ];
        let c = consensus(&e);
        assert_eq!(c.confidence, Some(Confidence::Agreed));
        assert_eq!(
            c.methods,
            vec![Method::AverageBackground, Method::RingFitMedian]
        );
        let [x, y] = c.centre_px.unwrap();
        assert!(
            (x - 719.4).abs() < 0.05 && (y - 723.05).abs() < 0.05,
            "{x} {y}"
        );
    }

    #[test]
    fn a_stray_member_moves_the_median_little() {
        // As pooled on PAL runs 283 + 293: the virtual powder 0.6 px off in y.
        let e = [
            est(Method::AverageBackground, 717.52, 723.81, Some(0.3)),
            est(Method::RingFitMedian, 717.87, 723.75, Some(0.01)),
            est(Method::VirtualPowder, 717.71, 724.40, Some(0.01)),
            est(Method::PointSymmetry, 717.75, 723.75, Some(0.07)),
        ];
        let c = consensus(&e);
        assert_eq!(c.methods.len(), 4);
        let [x, y] = c.centre_px.unwrap();
        assert!(
            (x - 717.73).abs() < 0.01 && (y - 723.78).abs() < 0.01,
            "{x} {y}"
        );
    }

    #[test]
    fn conflict_falls_back_to_the_most_robust_method() {
        let e = [
            est(Method::VirtualPowder, 741.0, 739.3, Some(0.1)),
            est(Method::AverageBackground, 719.3, 723.0, Some(0.5)),
        ];
        let c = consensus(&e);
        assert_eq!(c.confidence, Some(Confidence::Conflict));
        assert_eq!(c.methods, vec![Method::AverageBackground]);
        assert_eq!(c.centre_px, Some([719.3, 723.0]));
        let one = consensus(&e[..1]);
        assert_eq!(one.confidence, Some(Confidence::Single));
        assert_eq!(consensus(&[]).centre_px, None);
    }
}
