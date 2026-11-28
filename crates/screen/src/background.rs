//! Dataset beam centre from the average background (docs/spotfinding.md §4).
//!
//! Solvent and water rings are in the background of nearly every frame, whatever the
//! crystals do, so unlike the spot-based estimates ([`crate::beam`]) this needs neither
//! random orientations nor hits. During screening, a fixed sample of frames is summed
//! ([`BackgroundSum`], in even and odd halves). At the end, the profile-ring detector
//! of [`crate::rings`] finds the average's rings sector by sector within a wide window
//! about the header centre, and the concentric-circle fit through their per-sector
//! peaks gives a centre; the profile is re-binned about it and refitted in a narrow
//! window until it settles. Searching for the centre that makes the radial profile
//! sharpest was tried first and fails on real data: the broad central scatter, not
//! centred on the beam, and detector edges outweigh a thin solvent ring.

use std::sync::atomic::{AtomicU32, Ordering};

use crate::rings::{RingGeometry, RingParams};

/// Values at or above this are not background (spots, overloads) and are not summed;
/// it also keeps the `u32` sums from overflowing.
const MAX_BACKGROUND: i32 = 1 << 16;

/// Per-pixel sums of a sample of frames, in two halves (alternate sampled frames),
/// shared by the workers.
#[derive(Debug)]
pub struct BackgroundSum {
    width: usize,
    height: usize,
    /// Sum every `every`th frame (by frame index).
    every: usize,
    sum: [Vec<AtomicU32>; 2],
    /// Per pixel, frames summed: half 0 in the low 16 bits, half 1 in the high.
    count: Vec<AtomicU32>,
    frames: [AtomicU32; 2],
}

impl BackgroundSum {
    /// For `n_frames` frames, of which about `target` are summed.
    pub fn new(width: usize, height: usize, n_frames: usize, target: usize) -> BackgroundSum {
        let n = width * height;
        let atomics = || (0..n).map(|_| AtomicU32::new(0)).collect::<Vec<_>>();
        BackgroundSum {
            width,
            height,
            // At most ~2·target frames, so a half's count stays far below 2^16.
            every: (n_frames / target.max(1)).max(1),
            sum: [atomics(), atomics()],
            count: atomics(),
            frames: [AtomicU32::new(0), AtomicU32::new(0)],
        }
    }

    /// Whether frame `index` (0-based, in the source) is one to sum.
    pub fn wants(&self, index: usize) -> bool {
        index.is_multiple_of(self.every) && self.frames_summed() < u32::from(u16::MAX) as usize
    }

    /// Add frame `index`: `value(i)` is pixel `i`'s value, `None` when unusable.
    pub fn add(&self, index: usize, value: impl Fn(usize) -> Option<i32>) {
        let half = (index / self.every) % 2;
        let (sum, one) = (&self.sum[half], 1u32 << (16 * half));
        for (i, (s, c)) in sum.iter().zip(&self.count).enumerate() {
            if let Some(v) = value(i)
                && (0..MAX_BACKGROUND).contains(&v)
            {
                s.fetch_add(v as u32, Ordering::Relaxed);
                c.fetch_add(one, Ordering::Relaxed);
            }
        }
        self.frames[half].fetch_add(1, Ordering::Relaxed);
    }

    /// Add `other`'s sums (the same image size) to these, half to half, for one
    /// average over several files. `false` (nothing added) if the sizes differ or a
    /// half's per-pixel count could overflow.
    pub fn absorb(&self, other: &BackgroundSum) -> bool {
        let f = |s: &BackgroundSum, h: usize| s.frames[h].load(Ordering::Relaxed) as usize;
        if (self.width, self.height) != (other.width, other.height)
            || (0..2).any(|h| f(self, h) + f(other, h) >= usize::from(u16::MAX))
        {
            return false;
        }
        for h in 0..2 {
            for (a, b) in self.sum[h].iter().zip(&other.sum[h]) {
                a.fetch_add(b.load(Ordering::Relaxed), Ordering::Relaxed);
            }
            self.frames[h].fetch_add(f(other, h) as u32, Ordering::Relaxed);
        }
        // Each half's count is below 2^16 (checked above), so the packed halves add.
        for (a, b) in self.count.iter().zip(&other.count) {
            a.fetch_add(b.load(Ordering::Relaxed), Ordering::Relaxed);
        }
        true
    }

    pub fn frames_summed(&self) -> usize {
        self.frames
            .iter()
            .map(|f| f.load(Ordering::Relaxed) as usize)
            .sum()
    }

    /// The mean image of half 0, half 1 or both (`None`); NaN where no frame had a
    /// usable value or `exclude` is set.
    pub fn mean(&self, half: Option<usize>, exclude: Option<&[bool]>) -> Vec<f32> {
        (0..self.width * self.height)
            .map(|i| {
                if exclude.is_some_and(|m| m[i]) {
                    return f32::NAN;
                }
                let c = self.count[i].load(Ordering::Relaxed);
                let (c0, c1) = (c & 0xFFFF, c >> 16);
                let (s, n) = match half {
                    Some(0) => (u64::from(self.sum[0][i].load(Ordering::Relaxed)), c0),
                    Some(_) => (u64::from(self.sum[1][i].load(Ordering::Relaxed)), c1),
                    None => (
                        u64::from(self.sum[0][i].load(Ordering::Relaxed))
                            + u64::from(self.sum[1][i].load(Ordering::Relaxed)),
                        c0 + c1,
                    ),
                };
                if n == 0 {
                    f32::NAN
                } else {
                    (s as f64 / f64::from(n)) as f32
                }
            })
            .collect()
    }
}

/// The background estimate: offset from the header centre (px).
#[derive(Debug, Clone, PartialEq)]
pub struct Estimate {
    pub dx: f64,
    pub dy: f64,
    /// Half the distance between the two halves' estimates (NaN if a half fails),
    /// or the fit's standard error if that is larger.
    pub sigma: f64,
    /// RMS residual (px) of the ring points in the final fit.
    pub rms: f64,
    /// Frames summed.
    pub frames: usize,
    /// The rings fitted: radius (px) and d (Å).
    pub rings: Vec<(f64, f64)>,
}

/// Estimate the beam centre from the summed background. `header` is the header
/// centre, `search` the largest offset (px) looked for, `exclude` pixels to leave out
/// (hot pixels), and `d_at(x, y)` the resolution (Å) at a pixel coordinate.
pub fn estimate(
    sum: &BackgroundSum,
    header: (f64, f64),
    search: f64,
    exclude: Option<&[bool]>,
    d_at: impl Fn(f64, f64) -> f64 + Copy + Sync,
) -> Option<Estimate> {
    let (w, h) = (sum.width, sum.height);
    // All frames and the two halves, in parallel: each is a few full-frame passes.
    let fit = |half: Option<usize>| centre_of(&sum.mean(half, exclude), w, h, header, search, d_at);
    let (all, halves) = std::thread::scope(|s| {
        let a = s.spawn(|| fit(Some(0)));
        let b = s.spawn(|| fit(Some(1)));
        let all = fit(None);
        let half = |t: std::thread::ScopedJoinHandle<'_, Option<Found>>| {
            t.join().expect("background fit thread").map(|f| f.0)
        };
        (all, [half(a), half(b)])
    });
    let all = all?;
    let spread = match (halves[0], halves[1]) {
        (Some(a), Some(b)) => (a.0 - b.0).hypot(a.1 - b.1) / 2.0,
        _ => f64::NAN,
    };
    let (centre, sigma, rms, rings) = all;
    Some(Estimate {
        dx: centre.0 - header.0,
        dy: centre.1 - header.1,
        sigma: if spread.is_nan() {
            f64::NAN
        } else {
            spread.max(sigma)
        },
        rms,
        frames: sum.frames_summed(),
        rings,
    })
}

type Found = ((f64, f64), f64, f64, Vec<(f64, f64)>);

/// The centre of the rings of a mean image: (centre, standard error, RMS, rings).
fn centre_of(
    mean: &[f32],
    w: usize,
    h: usize,
    header: (f64, f64),
    search: f64,
    d_at: impl Fn(f64, f64) -> f64 + Copy,
) -> Option<Found> {
    let mut c = header;
    // Refine: the profile rings and circle fit about the searched centre, re-binned
    // about each new centre. The mean is scaled so that its fractional counts keep
    // their resolution in the integer profile.
    const SCALE: f32 = 16.0;
    let usable: Vec<bool> = mean.iter().map(|v| v.is_finite()).collect();
    let scaled: Vec<i32> = mean
        .iter()
        .map(|&v| {
            if v.is_finite() {
                (v * SCALE).round() as i32
            } else {
                -1
            }
        })
        .collect();
    let mut result = None;
    let mut window = search;
    for _ in 0..4 {
        let geometry = RingGeometry::new(
            w,
            h,
            c,
            Some(&usable),
            d_at,
            RingParams {
                max_offset: window,
                ..Default::default()
            },
        );
        let mut profile = Default::default();
        geometry.profile(&scaled, |v| v, |_, v| v >= 0, &mut profile);
        let min_radius = MIN_RADIUS.max(MIN_RADIUS_FRACTION * w.min(h) as f64);
        let (rings, fit) = geometry.fit_profile(&profile, min_radius);
        // The first, wide pass only has to land within the refinement window; a later
        // pass that fails keeps the last good fit.
        let Some(f) = fit.filter(|f| {
            (f.dx - c.0).hypot(f.dy - c.1) <= window
                && (window > REFINE_WINDOW || (f.sigma <= MAX_SIGMA && f.rms <= MAX_RMS))
        }) else {
            break;
        };
        window = REFINE_WINDOW;
        let moved = (f.dx - c.0).hypot(f.dy - c.1);
        c = (f.dx, f.dy);
        result = Some((
            c,
            f.sigma,
            f.rms,
            rings.iter().map(|r| (r.radius, r.d)).collect(),
        ));
        if moved < 0.05 {
            break;
        }
    }
    result
}

/// Rings closer to the centre than this (px), or than this fraction of the detector's
/// smaller side, are not fitted: the beam stop's shadow and the edge of the central
/// scatter make ring-like steps that need not be centred on the beam.
const MIN_RADIUS: f64 = 40.0;
const MIN_RADIUS_FRACTION: f64 = 0.08;

/// How far (px) the refinement may move from the searched centre.
const REFINE_WINDOW: f64 = 8.0;
/// The refined fit is accepted with at most this standard error and RMS residual (px).
const MAX_SIGMA: f64 = 0.5;
const MAX_RMS: f64 = 2.0;

#[cfg(test)]
mod tests {
    use super::*;

    /// A flat detector normal to the beam: 0.1 mm pixels at 100 mm, λ = 1 Å.
    fn d_at(c: (f64, f64)) -> impl Fn(f64, f64) -> f64 + Copy {
        move |x, y| {
            let r = 0.1 * (x - c.0).hypot(y - c.1);
            let two_theta = (r / 100.0).atan();
            1.0 / (2.0 * (two_theta / 2.0).sin())
        }
    }

    /// Frames with a broad solvent ring and a falling background about `true_c`,
    /// Poisson-ish noise from a fixed generator, a masked bar (beam stop).
    fn frame(w: usize, h: usize, true_c: (f64, f64), seed: u64) -> Vec<Option<i32>> {
        let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let mut rnd = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f64 / (1u64 << 31) as f64
        };
        (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f64 + 0.5, (i / w) as f64 + 0.5);
                if (x - true_c.0).abs() < 4.0 && y < true_c.1 {
                    return None;
                }
                let r = (x - true_c.0).hypot(y - true_c.1);
                let mean = 3.0 * (-r / 300.0).exp() + 4.0 * (-((r - 180.0) / 12.0).powi(2)).exp();
                // Mean plus uniform noise of the same variance.
                let v = mean + (rnd() - 0.5) * (12.0 * mean).sqrt();
                Some(v.round().max(0.0) as i32)
            })
            .collect()
    }

    #[test]
    fn finds_a_large_offset() {
        let (w, h) = (512, 480);
        let header = (256.0, 240.0);
        // 23 px left and 5 px up of the header: outside the per-frame window (16 px).
        let true_c = (233.4, 235.2);
        let n_frames = 40;
        let sum = BackgroundSum::new(w, h, n_frames, 20);
        for k in 0..n_frames {
            if sum.wants(k) {
                let f = frame(w, h, true_c, k as u64);
                sum.add(k, |i| f[i]);
            }
        }
        assert_eq!(sum.frames_summed(), 20);
        let e = estimate(&sum, header, 64.0, None, d_at(header)).expect("an estimate");
        let (x, y) = (header.0 + e.dx, header.1 + e.dy);
        assert!(
            (x - true_c.0).abs() < 0.5 && (y - true_c.1).abs() < 0.5,
            "{e:?} → ({x}, {y})"
        );
        assert!(e.sigma < 1.0, "{e:?}");
        assert!(!e.rings.is_empty());
    }

    #[test]
    fn nothing_without_rings() {
        let (w, h) = (256, 256);
        let sum = BackgroundSum::new(w, h, 4, 4);
        for k in 0..4 {
            sum.add(k, |_| Some(2));
        }
        assert_eq!(
            estimate(&sum, (128.0, 128.0), 32.0, None, d_at((128.0, 128.0))),
            None
        );
    }

    #[test]
    fn halves_and_exclusions() {
        let sum = BackgroundSum::new(2, 1, 4, 4);
        sum.add(0, |i| Some([1, 100_000][i])); // the second is not background
        sum.add(1, |_| Some(3));
        assert_eq!(sum.mean(Some(0), None)[0], 1.0);
        assert_eq!(sum.mean(Some(1), None), vec![3.0, 3.0]);
        assert_eq!(sum.mean(None, None), vec![2.0, 3.0]);
        assert!(sum.mean(None, Some(&[true, false]))[0].is_nan());
        // Pooled with another file's sums, half to half.
        let pool = BackgroundSum::new(2, 1, 1, 1);
        assert!(pool.absorb(&sum));
        let other = BackgroundSum::new(2, 1, 2, 2);
        other.add(0, |_| Some(5));
        assert!(pool.absorb(&other));
        assert_eq!(pool.frames_summed(), 3);
        assert_eq!(pool.mean(Some(0), None), vec![3.0, 5.0]);
        assert_eq!(pool.mean(Some(1), None), vec![3.0, 3.0]);
        assert!(!pool.absorb(&BackgroundSum::new(1, 2, 1, 1)));
    }
}
