//! Dataset beam-centre estimates from the spots of many frames (docs/spotfinding.md
//! §4): with random crystal orientations the accumulated spot positions are
//! rotationally symmetric about the true beam centre.
//!
//! - **Virtual powder:** the accumulated spots form rings at the lattice's low-order
//!   d-spacings; find and fit them as for one frame's spotty rings
//!   ([`crate::rings::RingGeometry::spot_rings`]).
//! - **Point symmetry:** the accumulated density is symmetric under 180° rotation about
//!   the centre `c`: maximise the mean density at the reflected positions `2c − p`
//!   over the usable detector.
//!
//! [`SpotCloud`] keeps a bounded uniform sample of the spots, tagged by frame parity so
//! that each estimate can be repeated on the even and odd frames for an uncertainty.

use crate::rings::{Offset, RingGeometry, fit_centre};

/// A bounded uniform sample (reservoir) of spot centroids from many frames.
#[derive(Debug, Clone)]
pub struct SpotCloud {
    cap: usize,
    seen: u64,
    rng: u64,
    /// `(x, y, odd frame)`.
    points: Vec<(f32, f32, bool)>,
}

impl SpotCloud {
    pub fn new(cap: usize) -> SpotCloud {
        SpotCloud {
            cap,
            seen: 0,
            rng: 0x9E37_79B9_7F4A_7C15,
            points: Vec::new(),
        }
    }

    /// Add frame `frame`'s spot centroids.
    pub fn add(&mut self, frame: usize, spots: &[(f32, f32)]) {
        for &(x, y) in spots {
            let p = (x, y, frame % 2 == 1);
            self.seen += 1;
            if self.points.len() < self.cap {
                self.points.push(p);
            } else {
                self.rng = self
                    .rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let j = (self.rng >> 1) % self.seen;
                if (j as usize) < self.cap {
                    self.points[j as usize] = p;
                }
            }
        }
    }

    pub fn len(&self) -> usize {
        self.points.len()
    }

    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// The fraction of the points in 2×2-pixel cells holding at least 5 points and
    /// over 20 times the mean of their 8 px annulus about `centre`. With random crystal
    /// orientations the density is rotationally symmetric: even rings (smeared over
    /// a few pixels if `centre` is off) raise a whole annulus. With a preferred
    /// orientation (or fixed-pattern pixels) spots repeat at the same few positions,
    /// and the dataset estimates, which assume the symmetry, do not apply.
    pub fn recurrence(&self, centre: (f64, f64)) -> f64 {
        let n = self.recurrent(centre).iter().filter(|&&r| r).count();
        n as f64 / self.points.len().max(1) as f64
    }

    /// Per point, whether it is in a recurrent cell ([`Self::recurrence`]'s rule).
    pub fn recurrent(&self, centre: (f64, f64)) -> Vec<bool> {
        const ANNULUS: f64 = 8.0;
        let cell = |p: &(f32, f32, bool)| ((p.0 / 2.0).floor() as i32, (p.1 / 2.0).floor() as i32);
        let annulus = |p: &(f32, f32, bool)| {
            ((f64::from(p.0) - centre.0).hypot(f64::from(p.1) - centre.1) / ANNULUS) as usize
        };
        let mut cells: std::collections::HashMap<(i32, i32), u32> = Default::default();
        let mut radial: Vec<f64> = Vec::new();
        for p in &self.points {
            *cells.entry(cell(p)).or_default() += 1;
            let b = annulus(p);
            if radial.len() <= b {
                radial.resize(b + 1, 0.0);
            }
            radial[b] += 1.0;
        }
        // Mean points per 2×2 cell over each annulus (no mask: an underestimate of
        // the density where the detector covers only part of it).
        let mean = |b: usize| {
            let (r0, r1) = (b as f64 * ANNULUS, (b + 1) as f64 * ANNULUS);
            4.0 * radial[b] / (std::f64::consts::PI * (r1 * r1 - r0 * r0))
        };
        self.points
            .iter()
            .map(|p| {
                let c = f64::from(cells[&cell(p)]);
                c >= 5.0 && c > 20.0 * mean(annulus(p))
            })
            .collect()
    }

    /// The points of the even frames, the odd frames, or all, leaving out those where
    /// `keep` is false.
    fn points_where(&self, odd: Option<bool>, keep: &[bool]) -> Vec<(f64, f64)> {
        self.points
            .iter()
            .zip(keep)
            .filter(|(p, k)| **k && odd.is_none_or(|o| p.2 == o))
            .map(|(p, _)| (f64::from(p.0), f64::from(p.1)))
            .collect()
    }

    /// The points of the even frames, the odd frames, or all.
    pub fn points(&self, odd: Option<bool>) -> Vec<(f64, f64)> {
        self.points
            .iter()
            .filter(|p| odd.is_none_or(|o| p.2 == o))
            .map(|p| (f64::from(p.0), f64::from(p.1)))
            .collect()
    }
}

/// For rotation data: one reflection is recorded on several consecutive images, so
/// each would count several times and every spot would "recur". This follows each
/// reflection across consecutive images (a spot within [`SweepDedup::RADIUS`] px of one
/// on the previous image continues it) and gives it once, at the **mean** of its
/// positions, tagged with its first image.
///
/// Not the first image's position: while in diffraction a spot drifts by about
/// λ²/(2d²) rad per radian of rotation, the same way all over the detector to first
/// order, so leading-edge positions would shift the symmetric centre by half a rocking
/// width of drift (~0.2–0.5 px). The middle of the run is where the reflection crosses
/// the Ewald sphere.
#[derive(Debug, Clone, Default)]
pub struct SweepDedup {
    prev_image: Option<usize>,
    open: Vec<Run>,
    /// 2×2-pixel cell → index into `open`, for the last image's positions.
    cells: std::collections::HashMap<(i32, i32), usize>,
}

/// One reflection's run of consecutive images.
#[derive(Debug, Clone, Copy)]
struct Run {
    first: usize,
    sum_x: f64,
    sum_y: f64,
    n: u32,
    /// The position on the latest image, for matching the next.
    last: (f32, f32),
}

impl Run {
    fn mean(&self) -> (usize, (f32, f32)) {
        let n = f64::from(self.n);
        (
            self.first,
            ((self.sum_x / n) as f32, (self.sum_y / n) as f32),
        )
    }
}

impl SweepDedup {
    /// Spots this close to one on the previous image are the same reflection.
    pub const RADIUS: f32 = 2.0;

    pub fn new() -> SweepDedup {
        SweepDedup::default()
    }

    fn cell(x: f32, y: f32) -> (i32, i32) {
        ((x / 2.0).floor() as i32, (y / 2.0).floor() as i32)
    }

    /// Add `image`'s spots; returns the reflections whose runs ended before it, as
    /// `(first image, (x, y))`. Images must come in increasing order; a gap ends every
    /// open run.
    pub fn add(&mut self, image: usize, spots: &[(f32, f32)]) -> Vec<(usize, (f32, f32))> {
        let follows = self.prev_image.is_some_and(|p| p + 1 == image);
        let r = (Self::RADIUS / 2.0).ceil() as i32;
        let mut next: Vec<Run> = Vec::with_capacity(spots.len());
        let mut taken = vec![false; self.open.len()];
        for &(x, y) in spots {
            let (cx, cy) = Self::cell(x, y);
            let run = follows
                .then(|| {
                    (-r..=r)
                        .flat_map(|dy| (-r..=r).map(move |dx| (cx + dx, cy + dy)))
                        .filter_map(|c| self.cells.get(&c).copied())
                        .find(|&k| !taken[k])
                })
                .flatten();
            match run {
                Some(k) => {
                    taken[k] = true;
                    let o = self.open[k];
                    next.push(Run {
                        sum_x: o.sum_x + f64::from(x),
                        sum_y: o.sum_y + f64::from(y),
                        n: o.n + 1,
                        last: (x, y),
                        ..o
                    });
                }
                None => next.push(Run {
                    first: image,
                    sum_x: f64::from(x),
                    sum_y: f64::from(y),
                    n: 1,
                    last: (x, y),
                }),
            }
        }
        let ended: Vec<(usize, (f32, f32))> = self
            .open
            .iter()
            .zip(&taken)
            .filter(|(_, t)| !**t)
            .map(|(o, _)| o.mean())
            .collect();
        self.cells = next
            .iter()
            .enumerate()
            .map(|(k, o)| (Self::cell(o.last.0, o.last.1), k))
            .collect();
        self.open = next;
        self.prev_image = Some(image);
        ended
    }

    /// The reflections still open at the end of the data.
    pub fn finish(&mut self) -> Vec<(usize, (f32, f32))> {
        self.cells.clear();
        self.prev_image = None;
        self.open.drain(..).map(|o| o.mean()).collect()
    }
}

/// An estimate and its uncertainty from the even/odd split: `sigma` is half the
/// distance between the two halves' estimates (NaN if a half fails).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Estimate {
    /// Offset from the header centre (px).
    pub dx: f64,
    pub dy: f64,
    pub sigma: f64,
    /// Points used.
    pub n: usize,
}

fn with_halves(
    cloud: &SpotCloud,
    keep: &[bool],
    f: impl Fn(&[(f64, f64)]) -> Option<(f64, f64)>,
) -> Option<Estimate> {
    let all = cloud.points_where(None, keep);
    let (dx, dy) = f(&all)?;
    let halves: Vec<Option<(f64, f64)>> = [false, true]
        .iter()
        .map(|&o| f(&cloud.points_where(Some(o), keep)))
        .collect();
    let sigma = match (halves[0], halves[1]) {
        (Some(a), Some(b)) => (a.0 - b.0).hypot(a.1 - b.1) / 2.0,
        _ => f64::NAN,
    };
    Some(Estimate {
        dx,
        dy,
        sigma,
        n: all.len(),
    })
}

/// The virtual-powder estimate: rings in the accumulated spots, fitted as concentric
/// circles.
pub fn virtual_powder(geometry: &RingGeometry, cloud: &SpotCloud) -> Option<Estimate> {
    with_halves(cloud, &vec![true; cloud.len()], |pts| {
        let (rings, members, start) = geometry.spot_rings(pts);
        let mut obs = Vec::new();
        for (k, m) in members.into_iter().enumerate() {
            obs.extend(m.into_iter().map(|o| crate::rings::Obs { ring: k, ..o }));
        }
        let f: Offset = fit_centre(&obs, rings.len(), start)?;
        let (dx, dy) = (f.dx - geometry.centre.0, f.dy - geometry.centre.1);
        (dx.hypot(dy) <= geometry.max_offset()).then_some((dx, dy))
    })
}

/// A blurred image on the pixel grid, read with bilinear interpolation.
struct Field {
    w: usize,
    h: usize,
    v: Vec<f32>,
}

impl Field {
    fn blurred(w: usize, h: usize, v: Vec<f32>, sigma: f64) -> Field {
        use rayon::prelude::*;
        let r = (3.0 * sigma).ceil() as isize;
        let k: Vec<f32> = (-r..=r)
            .map(|i| (-0.5 * (i as f64 / sigma).powi(2)).exp() as f32)
            .collect();
        let norm: f32 = k.iter().sum();
        let k: Vec<f32> = k.iter().map(|x| x / norm).collect();
        // Rows in parallel; each output value sums its taps in the same order (taps
        // ascending, those off the grid skipped), so the result does not depend on the
        // thread count. Away from the edges every tap exists, and the sums run tap by
        // tap over whole rows so they vectorise.
        let ru = r as usize;
        let mut tmp = vec![0f32; w * h];
        tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            let input = &v[y * w..(y + 1) * w];
            let edge = |x: usize| {
                let mut a = 0.0;
                for (j, kk) in k.iter().enumerate() {
                    let xx = x as isize + j as isize - r;
                    if xx >= 0 && (xx as usize) < w {
                        a += kk * input[xx as usize];
                    }
                }
                a
            };
            if w > 2 * ru {
                let inner = &mut row[ru..w - ru];
                for (j, &kk) in k.iter().enumerate() {
                    for (o, &x) in inner.iter_mut().zip(&input[j..j + w - 2 * ru]) {
                        *o += kk * x;
                    }
                }
                for x in (0..ru).chain(w - ru..w) {
                    row[x] = edge(x);
                }
            } else {
                for (x, o) in row.iter_mut().enumerate() {
                    *o = edge(x);
                }
            }
        });
        let mut out = v;
        out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            row.fill(0.0);
            for (j, &kk) in k.iter().enumerate() {
                let yy = y as isize + j as isize - r;
                if yy >= 0 && (yy as usize) < h {
                    let src = &tmp[yy as usize * w..(yy as usize + 1) * w];
                    for (o, &x) in row.iter_mut().zip(src) {
                        *o += kk * x;
                    }
                }
            }
        });
        Field { w, h, v: out }
    }

    /// The value at pixel coordinate `(x, y)` (pixel centres at `+0.5`), or `None`
    /// off the grid.
    fn at(&self, x: f64, y: f64) -> Option<f64> {
        let (fx, fy) = (x - 0.5, y - 0.5);
        if fx < 0.0 || fy < 0.0 {
            return None;
        }
        let (x0, y0) = (fx as usize, fy as usize);
        if x0 + 1 >= self.w || y0 + 1 >= self.h {
            return None;
        }
        let (tx, ty) = ((fx - x0 as f64) as f32, (fy - y0 as f64) as f32);
        let i = y0 * self.w + x0;
        let v = &self.v;
        let top = v[i] * (1.0 - tx) + v[i + 1] * tx;
        let bot = v[i + self.w] * (1.0 - tx) + v[i + self.w + 1] * tx;
        Some(f64::from(top * (1.0 - ty) + bot * ty))
    }
}

/// The point-symmetry estimate: the centre `c` within `max_offset` of `centre` that
/// maximises `Σ D(2c − p) / Σ M(2c − p)` over the points `p`, with `D` the blurred spot
/// density and `M` the blurred usable-pixel mask. A coarse search (σ = 2 px, 1 px
/// steps) then a fine one (σ = 1 px, ¼ px steps).
///
/// Two kinds of point are left out, because each can pull `c` onto itself rather than
/// onto the symmetry centre, and does so identically in both halves, so the even/odd
/// uncertainty would not show it: points in recurrent cells ([`SpotCloud::recurrent`];
/// a fixed feature such as direct-beam leakage, however small a fraction of all
/// spots), and points close enough to `centre` to reflect onto themselves for some
/// candidate (`|c − p| ≲ 3σ`), within `max_offset + 6` px.
pub fn point_symmetry(
    width: usize,
    height: usize,
    static_mask: Option<&[bool]>,
    centre: (f64, f64),
    cloud: &SpotCloud,
    max_offset: f64,
) -> Option<Estimate> {
    let mask: Vec<f32> = (0..width * height)
        .map(|i| f32::from(u8::from(static_mask.is_none_or(|m| m[i]))))
        .collect();
    let masks = [
        Field::blurred(width, height, mask.clone(), 2.0),
        Field::blurred(width, height, mask, 1.0),
    ];
    let exclusion = max_offset + 6.0;
    let near = cloud
        .points_where(None, &vec![true; cloud.len()])
        .into_iter()
        .map(|(x, y)| (x - centre.0).hypot(y - centre.1) <= exclusion);
    let keep: Vec<bool> = cloud
        .recurrent(centre)
        .into_iter()
        .zip(near)
        .map(|(r, n)| !r && !n)
        .collect();
    with_halves(cloud, &keep, |pts| {
        if pts.len() < 100 {
            return None;
        }
        let mut density = vec![0f32; width * height];
        for &(x, y) in pts {
            if x >= 0.0 && y >= 0.0 && (x as usize) < width && (y as usize) < height {
                density[y as usize * width + x as usize] += 1.0;
            }
        }
        let fields = [
            Field::blurred(width, height, density.clone(), 2.0),
            Field::blurred(width, height, density, 1.0),
        ];
        // The first candidate in row-major order with the highest score, as a serial
        // scan with `>` would pick it. Each task scores one row of candidates over one
        // fixed chunk of the points: for a point, the row's reflections lie within a
        // few pixels of each other, so the field lookups stay in cache. The chunks'
        // partial sums are added in chunk order, so the scores do not depend on the
        // threads.
        const CHUNK: usize = 4096;
        let chunks = pts.len().div_ceil(CHUNK);
        let search = |level: usize, around: (f64, f64), half: f64, step: f64| {
            use rayon::prelude::*;
            let n = (half / step).round() as i32;
            let side = (2 * n + 1) as usize;
            let centre_of = |i: usize, j: usize| {
                (
                    around.0 + f64::from(i as i32 - n) * step,
                    around.1 + f64::from(j as i32 - n) * step,
                )
            };
            let partial: Vec<(Vec<f64>, Vec<f64>)> = (0..side * chunks)
                .into_par_iter()
                .map(|t| {
                    let (j, chunk) = (t / chunks, t % chunks);
                    let cs: Vec<(f64, f64)> = (0..side).map(|i| centre_of(i, j)).collect();
                    let (mut d, mut m) = (vec![0.0; side], vec![0.0; side]);
                    let end = ((chunk + 1) * CHUNK).min(pts.len());
                    for &(x, y) in &pts[chunk * CHUNK..end] {
                        for (i, c) in cs.iter().enumerate() {
                            let (qx, qy) = (2.0 * c.0 - x, 2.0 * c.1 - y);
                            if let (Some(a), Some(b)) =
                                (fields[level].at(qx, qy), masks[level].at(qx, qy))
                            {
                                d[i] += a;
                                m[i] += b;
                            }
                        }
                    }
                    (d, m)
                })
                .collect();
            let scores: Vec<Vec<f64>> = partial
                .chunks(chunks)
                .map(|row| {
                    let (mut d, mut m) = (vec![0.0; side], vec![0.0; side]);
                    for (pd, pm) in row {
                        for i in 0..side {
                            d[i] += pd[i];
                            m[i] += pm[i];
                        }
                    }
                    d.iter()
                        .zip(&m)
                        .map(|(&d, &m)| if m > 0.0 { d / m } else { f64::NAN })
                        .collect()
                })
                .collect();
            let mut best: Option<(f64, (f64, f64))> = None;
            for (j, row) in scores.iter().enumerate() {
                for (i, &s) in row.iter().enumerate() {
                    if s > f64::NEG_INFINITY && best.is_none_or(|b| s > b.0) {
                        best = Some((s, centre_of(i, j)));
                    }
                }
            }
            best.map_or(around, |b| b.1)
        };
        let coarse = search(0, centre, max_offset, 1.0);
        // A maximum on the edge of the search is no estimate: the density is not
        // point-symmetric (e.g. preferred orientation) or the offset is larger.
        if (coarse.0 - centre.0).abs().max((coarse.1 - centre.1).abs()) >= max_offset - 0.5 {
            return None;
        }
        let fine = search(1, coarse, 1.5, 0.25);
        Some((fine.0 - centre.0, fine.1 - centre.1))
    })
}

/// Rotation data: the narrowest sweep for a spot-based estimate (degrees). On quicken
/// sim sweeps point symmetry is exact from 30° and wrong at 10° (docs/spotfinding.md §4).
pub const MIN_ROTATION_SWEEP: f64 = 20.0;
/// Above this fraction of recurring spots ([`SpotCloud::recurrence`]) the spot-based
/// estimates are not attempted.
pub const MAX_RECURRENCE: f64 = 0.3;
/// The fewest spots for a spot-based estimate.
pub const MIN_SPOTS: usize = 1000;
/// The point-symmetry search's final step (px); its rounding error is step/√12.
pub const SYMMETRY_STEP: f64 = 0.25;

/// Why a spot cloud gives no spot-based estimate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Declined {
    /// Fewer than [`MIN_SPOTS`].
    TooFewSpots(usize),
    /// A rotation sweep narrower than [`MIN_ROTATION_SWEEP`] (degrees).
    NarrowSweep(f64),
    /// More than [`MAX_RECURRENCE`] of the spots recur at the same pixels.
    Recurrent(f64),
}

impl std::fmt::Display for Declined {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Declined::TooFewSpots(n) => {
                write!(f, "too few spots ({n}) for a dataset estimate")
            }
            Declined::NarrowSweep(s) => write!(
                f,
                "no spot-based dataset estimate: a {s:.1}° sweep (needs {MIN_ROTATION_SWEEP}°)"
            ),
            Declined::Recurrent(r) => write!(
                f,
                "no spot-based dataset estimate: {:.0}% of the spots recur at the same pixels \
                 (preferred orientation?), so the spot distribution is not rotationally \
                 symmetric",
                100.0 * r
            ),
        }
    }
}

/// Whether `cloud` can give a spot-based estimate about `centre`: enough spots, a wide
/// enough sweep (`sweep_deg`, `None` for stills), and few recurring spots.
pub fn spot_estimates_allowed(
    cloud: &SpotCloud,
    centre: (f64, f64),
    sweep_deg: Option<f64>,
) -> Result<(), Declined> {
    if cloud.len() < MIN_SPOTS {
        return Err(Declined::TooFewSpots(cloud.len()));
    }
    // The width is a sum of image widths, so 200 × 0.1° can fall just short of 20°.
    if let Some(s) = sweep_deg
        && s < MIN_ROTATION_SWEEP - 1e-6
    {
        return Err(Declined::NarrowSweep(s));
    }
    let r = cloud.recurrence(centre);
    if r > MAX_RECURRENCE {
        return Err(Declined::Recurrent(r));
    }
    Ok(())
}

/// A point-symmetry estimate's uncertainty, floored at the search step's rounding.
pub fn point_symmetry_sigma(sigma: f64) -> f64 {
    sigma.max(SYMMETRY_STEP / 12f64.sqrt())
}

/// A header error that moves the recorded beam centre to a predictable wrong place.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum HeaderError {
    /// Fast and slow swapped.
    Swapped,
    /// Mirrored about the detector's centre line along fast.
    MirroredFast,
    /// Mirrored about the detector's centre line along slow.
    MirroredSlow,
    /// Mirrored about the detector's centre.
    MirroredBoth,
    /// The detector's midpoint recorded instead of the centre.
    Midpoint,
    /// A centre in pixels recorded as millimetres.
    PixelsAsMm,
    /// A centre in millimetres recorded as pixels.
    MmAsPixels,
}

impl HeaderError {
    pub const ALL: [HeaderError; 7] = [
        HeaderError::Swapped,
        HeaderError::MirroredFast,
        HeaderError::MirroredSlow,
        HeaderError::MirroredBoth,
        HeaderError::Midpoint,
        HeaderError::PixelsAsMm,
        HeaderError::MmAsPixels,
    ];

    pub fn name(self) -> &'static str {
        match self {
            HeaderError::Swapped => "swapped",
            HeaderError::MirroredFast => "mirrored_fast",
            HeaderError::MirroredSlow => "mirrored_slow",
            HeaderError::MirroredBoth => "mirrored_both",
            HeaderError::Midpoint => "midpoint",
            HeaderError::PixelsAsMm => "pixels_as_mm",
            HeaderError::MmAsPixels => "mm_as_pixels",
        }
    }
}

/// The true centres (px) that each [`HeaderError`] would have turned into `header`
/// (px) on a `size` (fast, slow) pixel detector with `pixel_mm` pixels, keeping those
/// on the detector. Not the header itself.
pub fn header_variants(
    header: (f64, f64),
    size: (usize, usize),
    pixel_mm: (f64, f64),
) -> Vec<(HeaderError, (f64, f64))> {
    let (w, h) = (size.0 as f64, size.1 as f64);
    let (x, y) = header;
    HeaderError::ALL
        .iter()
        .map(|&e| {
            let c = match e {
                HeaderError::Swapped => (y, x),
                HeaderError::MirroredFast => (w - x, y),
                HeaderError::MirroredSlow => (x, h - y),
                HeaderError::MirroredBoth => (w - x, h - y),
                HeaderError::Midpoint => (w / 2.0, h / 2.0),
                // The centre in mm recorded where pixels belong: the header is the
                // true centre times the pixel size.
                HeaderError::MmAsPixels => (x / pixel_mm.0, y / pixel_mm.1),
                // The centre in pixels recorded where mm belong: read back as pixels,
                // the header is the true centre over the pixel size.
                HeaderError::PixelsAsMm => (x * pixel_mm.0, y * pixel_mm.1),
            };
            (e, c)
        })
        .filter(|(_, c)| {
            c.0 >= 0.0 && c.0 <= w && c.1 >= 0.0 && c.1 <= h && (c.0 - x).hypot(c.1 - y) > 1.0
        })
        .collect()
}

/// A 2D complex FFT of a row-major `nx` × `ny` array, in place: rows, then columns
/// through a transpose, both in parallel.
fn fft2(data: &mut [rustfft::num_complex::Complex<f32>], nx: usize, ny: usize, inverse: bool) {
    use rayon::prelude::*;
    let mut planner = rustfft::FftPlanner::<f32>::new();
    let (row, col) = if inverse {
        (planner.plan_fft_inverse(nx), planner.plan_fft_inverse(ny))
    } else {
        (planner.plan_fft_forward(nx), planner.plan_fft_forward(ny))
    };
    data.par_chunks_mut(nx).for_each(|r| row.process(r));
    let mut t = vec![rustfft::num_complex::Complex::<f32>::default(); nx * ny];
    t.par_chunks_mut(ny).enumerate().for_each(|(x, c)| {
        for (y, v) in c.iter_mut().enumerate() {
            *v = data[y * nx + x];
        }
        col.process(c);
    });
    data.par_chunks_mut(nx).enumerate().for_each(|(y, r)| {
        for (x, v) in r.iter_mut().enumerate() {
            *v = t[x * ny + y];
        }
    });
}

/// The point-symmetry estimate over a wide window: up to `peaks` centres within
/// `window` px (per axis) of `centre`, best first, each as an offset from `centre`.
///
/// [`point_symmetry`]'s score is `Σ_p D(2c − p) / Σ_p M(2c − p)`; summed over the
/// points `p` it is the density's self-convolution at `2c` over its convolution with
/// the mask. With both on a grid of `bin` px cells, one FFT pass scores every centre on
/// the detector at `bin / 2` px spacing. The pairs of a point with itself, which score
/// a centre on any point, are subtracted. The best local maxima, at least `4 bin` px
/// apart, are then refined by [`point_symmetry`] on `cloud` within `bin + 2` px.
/// Centres onto whose reflection less than a quarter of the points fall on usable
/// pixels are not scored.
///
/// The map uses all of `points`, not a sample: a pair of mates counts only if both
/// are in, so a sample of a fraction `f` keeps `f²` of the pairs, and on dense data
/// (9S04, 10⁶ spots, `f` = 0.05) chance coincidences then outscore them.
#[allow(clippy::too_many_arguments)]
pub fn point_symmetry_wide(
    width: usize,
    height: usize,
    static_mask: Option<&[bool]>,
    centre: (f64, f64),
    points: &[(f64, f64)],
    cloud: &SpotCloud,
    window: f64,
    peaks: usize,
) -> Vec<Estimate> {
    use rustfft::num_complex::Complex;
    let bin = (width.max(height) as f64 / 1400.0).ceil().max(2.0);
    let b = bin as usize;
    let (gw, gh) = (width.div_ceil(b), height.div_ceil(b));
    let pts = points;
    if pts.len() < 100 {
        return Vec::new();
    }
    // Convolution grid: sums of two cell indices, so twice the size.
    let (nx, ny) = (2 * gw, 2 * gh);
    let zero = Complex::<f32>::default();
    let mut d = vec![zero; nx * ny];
    let mut m = vec![zero; nx * ny];
    let mut own = vec![zero; nx * ny];
    for &(x, y) in pts {
        if x >= 0.0 && y >= 0.0 && (x as usize) < width && (y as usize) < height {
            let (i, j) = ((x / bin) as usize, (y / bin) as usize);
            d[j * nx + i].re += 1.0;
            own[(2 * j) * nx + 2 * i].re += 1.0;
        }
    }
    let area = (b * b) as f32;
    for y in 0..height {
        for x in 0..width {
            if static_mask.is_none_or(|s| s[y * width + x]) {
                m[(y / b) * nx + x / b].re += 1.0 / area;
            }
        }
    }
    fft2(&mut d, nx, ny, false);
    fft2(&mut m, nx, ny, false);
    fft2(&mut own, nx, ny, false);
    // A Gaussian blur of one cell, applied once to each product.
    let blur = |k: usize, n: usize| {
        let f = k.min(n - k) as f64 / n as f64;
        (-2.0 * (std::f64::consts::PI * f).powi(2)).exp() as f32
    };
    let (num, den): (Vec<_>, Vec<_>) = {
        use rayon::prelude::*;
        (0..nx * ny)
            .into_par_iter()
            .map(|k| {
                let g = blur(k % nx, nx) * blur(k / nx, ny);
                ((d[k] * d[k] - own[k]) * g, d[k] * m[k] * g)
            })
            .unzip()
    };
    let (mut num, mut den) = (num, den);
    fft2(&mut num, nx, ny, true);
    fft2(&mut den, nx, ny, true);
    let scale = (nx * ny) as f32;
    let floor = pts.len() as f32 / 4.0;
    // Index s on the sum grid: s = 2c / bin - 1, as a point at cell i sits at
    // (i + ½) bin.
    let centre_of = |i: usize| (i as f64 + 1.0) * bin / 2.0;
    let score: Vec<f64> = (0..nx * ny)
        .map(|k| {
            let (n, dd) = (num[k].re / scale, den[k].re / scale);
            let c = (centre_of(k % nx), centre_of(k / nx));
            let inside = (c.0 - centre.0).abs() <= window && (c.1 - centre.1).abs() <= window;
            if inside && dd >= floor {
                f64::from(n / dd)
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect();
    let mut maxima: Vec<(f64, usize)> = (1..ny - 1)
        .flat_map(|j| (1..nx - 1).map(move |i| j * nx + i))
        .filter(|&k| {
            score[k].is_finite()
                && [
                    k - nx - 1,
                    k - nx,
                    k - nx + 1,
                    k - 1,
                    k + 1,
                    k + nx - 1,
                    k + nx,
                    k + nx + 1,
                ]
                .iter()
                .all(|&q| score[q] <= score[k])
        })
        .map(|k| (score[k], k))
        .collect();
    maxima.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut chosen: Vec<(f64, f64)> = Vec::new();
    for (_, k) in maxima {
        let c = (centre_of(k % nx), centre_of(k / nx));
        if chosen
            .iter()
            .all(|p| (p.0 - c.0).hypot(p.1 - c.1) >= 4.0 * bin)
        {
            chosen.push(c);
        }
        if chosen.len() == peaks {
            break;
        }
    }
    chosen
        .into_iter()
        .filter_map(|c| {
            let e = point_symmetry(width, height, static_mask, c, cloud, bin + 2.0)?;
            Some(Estimate {
                dx: c.0 + e.dx - centre.0,
                dy: c.1 + e.dy - centre.1,
                ..e
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rings::RingParams;
    use std::f64::consts::TAU;

    struct Rng(u64);
    impl Rng {
        /// splitmix64: consecutive outputs are independent enough to build points
        /// from several draws (an LCG's are not, and its points repeat).
        fn uniform(&mut self) -> f64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }
    }

    const W: usize = 600;

    /// Spots from many frames about `truth`: a rotationally symmetric density falling
    /// with radius, with powder-like concentrations at a few radii, inside a detector
    /// with a gap row band and an off-centre beamstop shadow.
    fn cloud(truth: (f64, f64), frames: usize) -> (SpotCloud, Vec<bool>) {
        let mut mask = vec![true; W * W];
        for y in 0..W {
            for x in 0..W {
                if (350..370).contains(&y) || (x as f64 - 300.0).hypot(y as f64 - 320.0) < 30.0 {
                    mask[y * W + x] = false;
                }
            }
        }
        let mut rng = Rng(3);
        let mut c = SpotCloud::new(200_000);
        for f in 0..frames {
            let mut spots = Vec::new();
            for _ in 0..60 {
                let r = if rng.uniform() < 0.3 {
                    [80.0, 130.0, 190.0][(rng.uniform() * 3.0) as usize] + (rng.uniform() - 0.5)
                } else {
                    40.0 + 260.0 * rng.uniform().sqrt()
                };
                let phi = rng.uniform() * TAU;
                let (x, y) = (truth.0 + r * phi.cos(), truth.1 + r * phi.sin());
                if x >= 0.0
                    && y >= 0.0
                    && x < W as f64
                    && y < W as f64
                    && mask[y as usize * W + x as usize]
                {
                    spots.push((x as f32, y as f32));
                }
            }
            c.add(f, &spots);
        }
        (c, mask)
    }

    #[test]
    fn point_symmetry_recovers_offset() {
        let truth = (306.0, 295.0);
        let (c, mask) = cloud(truth, 300);
        let e = point_symmetry(W, W, Some(&mask), (300.0, 300.0), &c, 16.0).unwrap();
        eprintln!("{e:?}");
        assert!(
            (e.dx - 6.0).abs() < 0.5 && (e.dy + 5.0).abs() < 0.5,
            "{e:?}"
        );
        assert!(e.sigma < 1.0);
    }

    /// A fixed feature near the beam (direct-beam leakage, a beamstop edge) found on
    /// most frames: one pixel with ~1% of all spots, 11 px from the header centre.
    /// Points there reflect onto themselves when the candidate centre sits on them, so
    /// unless they are dropped the search locks onto the cluster (as on dials_data
    /// lysozyme_ssx_25keV: (+3.5, −11) px against a refined (+2.6, +0.5), docs/
    /// validation.md), and both halves agree, so the uncertainty hides it.
    #[test]
    fn point_symmetry_ignores_a_fixed_cluster_near_the_beam() {
        let truth = (306.0, 295.0);
        let (mut c, mask) = cloud(truth, 300);
        let hot = (301.3f32, 289.2f32);
        for f in 0..300 {
            c.add(f, &[hot; 3]);
        }
        assert!(
            c.recurrence(truth) < 0.3,
            "the dataset check must not catch it"
        );
        let e = point_symmetry(W, W, Some(&mask), (300.0, 300.0), &c, 16.0).unwrap();
        eprintln!("{e:?}");
        assert!(
            (e.dx - 6.0).abs() < 0.5 && (e.dy + 5.0).abs() < 0.5,
            "{e:?}"
        );
    }

    /// A header 90 px off, far outside a local search: the wide search's best peak is
    /// the true centre.
    #[test]
    fn wide_point_symmetry_recovers_a_large_offset() {
        let truth = (306.0, 295.0);
        let (c, mask) = cloud(truth, 300);
        let header = (380.0, 240.0);
        let all = c.points(None);
        let found = point_symmetry_wide(W, W, Some(&mask), header, &all, &c, 200.0, 3);
        eprintln!("{found:?}");
        let e = found.first().expect("an estimate");
        let got = (header.0 + e.dx, header.1 + e.dy);
        assert!(
            (got.0 - truth.0).abs() < 0.5 && (got.1 - truth.1).abs() < 0.5,
            "{got:?}"
        );
    }

    #[test]
    fn header_variants_invert_each_error() {
        let size = (1000, 800);
        let v = header_variants((400.0, 300.0), size, (0.5, 0.5));
        let get = |e| v.iter().find(|x| x.0 == e).map(|x| x.1);
        assert_eq!(get(HeaderError::Swapped), Some((300.0, 400.0)));
        assert_eq!(get(HeaderError::MirroredFast), Some((600.0, 300.0)));
        assert_eq!(get(HeaderError::MirroredSlow), Some((400.0, 500.0)));
        assert_eq!(get(HeaderError::MirroredBoth), Some((600.0, 500.0)));
        assert_eq!(get(HeaderError::Midpoint), Some((500.0, 400.0)));
        assert_eq!(get(HeaderError::MmAsPixels), Some((800.0, 600.0)));
        assert_eq!(get(HeaderError::PixelsAsMm), Some((200.0, 150.0)));
        // Off the detector, or the header itself: not a variant.
        let v = header_variants((500.0, 400.0), size, (0.1, 0.1));
        assert!(v.iter().all(|x| x.0 != HeaderError::Midpoint));
        assert!(v.iter().all(|x| x.0 != HeaderError::MmAsPixels));
    }

    #[test]
    fn virtual_powder_recovers_offset() {
        let truth = (306.0, 295.0);
        let (c, mask) = cloud(truth, 300);
        let centre = (300.0, 300.0);
        let g = RingGeometry::new(
            W,
            W,
            centre,
            Some(&mask),
            |x, y| 1000.0 / (x - centre.0).hypot(y - centre.1).max(1.0),
            RingParams::default(),
        );
        let e = virtual_powder(&g, &c).unwrap();
        eprintln!("{e:?}");
        assert!(
            (e.dx - 6.0).abs() < 0.3 && (e.dy + 5.0).abs() < 0.3,
            "{e:?}"
        );
    }

    #[test]
    fn recurrence() {
        let (c, _) = cloud((300.0, 300.0), 300);
        for centre in [(300.0, 300.0), (310.0, 292.0)] {
            let r = c.recurrence(centre);
            assert!(r < 0.05, "{centre:?}: {r}");
        }
        let mut c = SpotCloud::new(1000);
        for f in 0..100 {
            c.add(f, &[(10.5, 20.5), (100.0 + f as f32 * 3.0, 50.0)]);
        }
        assert!((c.recurrence((0.0, 0.0)) - 0.5).abs() < 1e-9);
    }

    #[test]
    fn sweep_dedup_gives_each_reflection_once_at_its_mean() {
        let mut d = SweepDedup::new();
        // A reflection on images 10–12 drifting a pixel per image, a second on 11 only.
        assert!(d.add(10, &[(100.0, 50.0)]).is_empty());
        assert!(d.add(11, &[(101.0, 50.0), (300.0, 40.0)]).is_empty());
        // On 12 the second has ended; the first continues.
        assert_eq!(d.add(12, &[(102.0, 50.0)]), vec![(11, (300.0, 40.0))]);
        // A gap ends the first, at the mean of 100, 101, 102.
        assert_eq!(d.add(14, &[(150.0, 60.0)]), vec![(10, (101.0, 50.0))]);
        // Further than RADIUS (in 2 px cells) is a different reflection: the one from
        // image 14 ends.
        assert_eq!(d.add(15, &[(158.0, 60.0)]), vec![(14, (150.0, 60.0))]);
        assert_eq!(d.finish(), vec![(15, (158.0, 60.0))]);
    }

    #[test]
    fn reservoir_is_bounded() {
        let mut c = SpotCloud::new(100);
        for f in 0..50 {
            c.add(f, &[(1.0, 2.0); 10]);
        }
        assert_eq!(c.len(), 100);
        assert_eq!(c.seen, 500);
    }
}
