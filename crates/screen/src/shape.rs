//! Spot size and shape (docs/spotfinding.md §4).
//!
//! [`adaptive_shape`] (used by `screen`) measures adaptive Gaussian-weighted moments
//! on the frame's background-subtracted pixels around each spot: iterate a Gaussian
//! weight whose covariance is twice the measured one; at the fixed point it equals the
//! spot's covariance for a Gaussian spot, whatever the threshold kept. [`shape`] uses
//! only the strong pixels' moments, which the threshold truncates (−22% FWHM at σ = 1
//! px, −74% at σ = 3; see the tests), so it is kept for comparison only.
//!
//! FWHM = 2.3548·σ, with the 1/12 px² variance of a uniform pixel removed.

use quicken_spotfinder::Spot;

/// FWHM of a Gaussian per unit σ: 2·√(2·ln 2).
pub const FWHM_PER_SIGMA: f64 = 2.354_820_045_030_949_3;

/// The variance of a uniform distribution over one pixel.
const PIXEL_VAR: f64 = 1.0 / 12.0;

/// One spot's size and shape, in pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shape {
    /// From the mean of the two principal variances.
    pub fwhm: f64,
    /// Along and across the direction from the beam centre (NaN without one).
    pub fwhm_radial: f64,
    pub fwhm_tangential: f64,
    /// `1 − σ_minor/σ_major` (0 = round).
    pub ellipticity: f64,
    /// Half-flux radius (px): the radius about the centroid holding half the
    /// background-subtracted flux in a 3σ aperture. Model-free; `FWHM/2` for a
    /// Gaussian. NaN from [`shape`].
    pub hfr: f64,
}

/// A shape from a covariance `(σx², σxy, σy²)` (pixel variance already removed) at
/// `pos`, with the beam centre `centre`.
fn from_covariance(cov: (f64, f64, f64), pos: (f64, f64), centre: Option<(f64, f64)>) -> Shape {
    let (vxx, vxy, vyy) = cov;
    let tr = vxx + vyy;
    let disc = (((vxx - vyy) / 2.0).powi(2) + vxy * vxy).sqrt();
    let (l1, l2) = ((tr / 2.0 + disc).max(0.0), (tr / 2.0 - disc).max(0.0));
    let fwhm = FWHM_PER_SIGMA * (tr / 2.0).max(0.0).sqrt();
    let ellipticity = if l1 > 0.0 {
        1.0 - (l2 / l1).sqrt()
    } else {
        0.0
    };
    let (mut fr, mut ft) = (f64::NAN, f64::NAN);
    if let Some((bx, by)) = centre {
        let (dx, dy) = (pos.0 - bx, pos.1 - by);
        let r = (dx * dx + dy * dy).sqrt();
        if r > 0.0 {
            let (ux, uy) = (dx / r, dy / r);
            let var_r = ux * ux * vxx + 2.0 * ux * uy * vxy + uy * uy * vyy;
            let var_t = uy * uy * vxx - 2.0 * ux * uy * vxy + ux * ux * vyy;
            fr = FWHM_PER_SIGMA * var_r.max(0.0).sqrt();
            ft = FWHM_PER_SIGMA * var_t.max(0.0).sqrt();
        }
    }
    Shape {
        fwhm,
        fwhm_radial: fr,
        fwhm_tangential: ft,
        ellipticity,
        hfr: f64::NAN,
    }
}

/// The shape from the strong pixels' moments alone (truncated by the threshold).
pub fn shape(spot: &Spot, centre: Option<(f64, f64)>) -> Option<Shape> {
    let (vxx, vxy, vyy) = spot.covariance()?;
    let cov = ((vxx - PIXEL_VAR).max(0.0), vxy, (vyy - PIXEL_VAR).max(0.0));
    Some(from_covariance(cov, spot.centroid()?, centre))
}

/// Largest window half-size (px) for adaptive moments.
const MAX_RADIUS: f64 = 16.0;

/// Adaptive Gaussian-weighted moments of the spot in the frame. `pixel(x, y)` is the
/// value of pixel `(x, y)`, or `None` if it is masked or outside the frame. The local
/// background is the median of the usable pixels on a square ring outside the window.
/// `None` if the moments do not converge.
pub fn adaptive_shape(
    spot: &Spot,
    pixel: impl Fn(i64, i64) -> Option<f64>,
    centre: Option<(f64, f64)>,
) -> Option<Shape> {
    let (mut mx, mut my) = spot.centroid()?;
    let (vxx, vxy, vyy) = spot.covariance()?;
    // Start from the strong pixels' covariance, at least 0.5 px σ, round.
    let s0 = ((vxx + vyy) / 2.0).max(0.25);
    let mut m = [s0, 0.0, s0];
    let _ = vxy;
    // Background from a ring beyond the starting window (the start underestimates σ).
    let ring = (4.0 * 1.5 * s0.sqrt()).ceil().clamp(3.0, MAX_RADIUS) as i64 + 2;
    let (cxi, cyi) = (mx.floor() as i64, my.floor() as i64);
    let mut ring_vals = Vec::with_capacity(8 * ring as usize + 8);
    for d in -ring..=ring {
        for (x, y) in [
            (cxi + d, cyi - ring),
            (cxi + d, cyi + ring),
            (cxi - ring, cyi + d),
            (cxi + ring, cyi + d),
        ] {
            if let Some(v) = pixel(x, y) {
                ring_vals.push(v);
            }
        }
    }
    let bg = if ring_vals.is_empty() {
        0.0
    } else {
        median(&mut ring_vals)
    };

    for _ in 0..50 {
        let det = m[0] * m[2] - m[1] * m[1];
        if det.is_nan() || det <= 0.0 {
            return None;
        }
        let inv = [m[2] / det, -m[1] / det, m[0] / det];
        let l_max = (m[0] + m[2]) / 2.0 + (((m[0] - m[2]) / 2.0).powi(2) + m[1] * m[1]).sqrt();
        let r = (3.5 * l_max.sqrt()).clamp(2.0, MAX_RADIUS);
        let (x0, x1) = ((mx - r).floor() as i64, (mx + r).ceil() as i64);
        let (y0, y1) = ((my - r).floor() as i64, (my + r).ceil() as i64);
        let (mut w, mut wx, mut wy, mut wxx, mut wxy, mut wyy) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for y in y0..y1 {
            for x in x0..x1 {
                let Some(v) = pixel(x, y) else { continue };
                let (dx, dy) = (x as f64 + 0.5 - mx, y as f64 + 0.5 - my);
                let q = inv[0] * dx * dx + 2.0 * inv[1] * dx * dy + inv[2] * dy * dy;
                let g = (-0.5 * q).exp() * (v - bg);
                w += g;
                wx += g * dx;
                wy += g * dy;
                wxx += g * dx * dx;
                wxy += g * dx * dy;
                wyy += g * dy * dy;
            }
        }
        if w.is_nan() || w <= 0.0 {
            return None;
        }
        let (ex, ey) = (wx / w, wy / w);
        let c = [wxx / w - ex * ex, wxy / w - ex * ey, wyy / w - ey * ey];
        let next = [2.0 * c[0], 2.0 * c[1], 2.0 * c[2]];
        let change = (next[0] - m[0]).abs() + (next[2] - m[2]).abs() + 2.0 * (next[1] - m[1]).abs();
        mx += ex;
        my += ey;
        m = next;
        if change < 1e-5 * (m[0] + m[2]) && ex.abs() + ey.abs() < 1e-5 {
            let cov = (
                (m[0] - PIXEL_VAR).max(0.0),
                m[1],
                (m[2] - PIXEL_VAR).max(0.0),
            );
            // At the fixed point the weight's covariance `m` is the spot's.
            let l_max = (m[0] + m[2]) / 2.0 + (((m[0] - m[2]) / 2.0).powi(2) + m[1] * m[1]).sqrt();
            let hfr = half_flux_radius(&pixel, (mx, my), bg, (3.0 * l_max.sqrt()).max(1.5));
            return Some(Shape {
                hfr,
                ..from_covariance(cov, (mx, my), centre)
            });
        }
        if !(m[0] > 0.0 && m[2] > 0.0) || m[0] + m[2] > 2.0 * MAX_RADIUS * MAX_RADIUS {
            return None;
        }
    }
    None
}

/// The radius about `c` holding half the flux `v − bg` of the pixels whose centres lie
/// within `aperture`, from 4×4 sub-pixel samples, with the pixel box's variance
/// removed as for the FWHM. NaN if the flux is not
/// positive.
fn half_flux_radius(
    pixel: &impl Fn(i64, i64) -> Option<f64>,
    c: (f64, f64),
    bg: f64,
    aperture: f64,
) -> f64 {
    let a = aperture.min(MAX_RADIUS);
    let (x0, x1) = ((c.0 - a).floor() as i64, (c.0 + a).ceil() as i64);
    let (y0, y1) = ((c.1 - a).floor() as i64, (c.1 + a).ceil() as i64);
    // Each pixel as 4×4 sub-pixels at their own radii, histogrammed in fine radial
    // bins: the cumulative flux of the pixel-integrated profile.
    const SUB: usize = 4;
    const BINS_PER_PX: f64 = 32.0;
    let mut hist = vec![0f64; ((a + 1.0) * BINS_PER_PX) as usize + 1];
    let last = hist.len() - 1;
    let mut total = 0.0;
    for y in y0..y1 {
        for x in x0..x1 {
            if (x as f64 + 0.5 - c.0).hypot(y as f64 + 0.5 - c.1) > a {
                continue;
            }
            let Some(v) = pixel(x, y) else { continue };
            let f = (v - bg) / (SUB * SUB) as f64;
            total += v - bg;
            for j in 0..SUB {
                let dy = y as f64 + (j as f64 + 0.5) / SUB as f64 - c.1;
                for i in 0..SUB {
                    let dx = x as f64 + (i as f64 + 0.5) / SUB as f64 - c.0;
                    let k = (dx.hypot(dy) * BINS_PER_PX) as usize;
                    hist[k.min(last)] += f;
                }
            }
        }
    }
    if total.is_nan() || total <= 0.0 {
        return f64::NAN;
    }
    let half = total / 2.0;
    let mut flux = 0.0;
    let mut r = hist.len() as f64 / BINS_PER_PX;
    for (k, &h) in hist.iter().enumerate() {
        if h > 0.0 && flux + h >= half {
            r = (k as f64 + (half - flux) / h) / BINS_PER_PX;
            break;
        }
        flux += h;
    }
    // Remove the pixel box: for a Gaussian HFR² = 2·ln 2·σ², and the box adds 1/12 px²
    // to σ².
    (r * r - 2.0 * std::f64::consts::LN_2 * PIXEL_VAR)
        .max(0.0)
        .sqrt()
}

/// The median of the finite values (NaN if none). Reorders `v`.
pub fn median(v: &mut [f64]) -> f64 {
    let mut n = 0;
    for i in 0..v.len() {
        if v[i].is_finite() {
            v.swap(n, i);
            n += 1;
        }
    }
    let v = &mut v[..n];
    if v.is_empty() {
        return f64::NAN;
    }
    let mid = v.len() / 2;
    let (_, m, _) = v.select_nth_unstable_by(mid, f64::total_cmp);
    let m = *m;
    if v.len() % 2 == 1 {
        m
    } else {
        let lo = v[..mid].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (lo + m) / 2.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quicken_spotfinder::reference;
    use quicken_spotfinder::{PixelMask, PoissonLocal};

    /// Render Gaussian spots (σx, σy, rotated by `angle`) with `total` counts each onto
    /// a zero background, integrating over each pixel by 8×8 supersampling. Returns the
    /// frame and the spot centres.
    fn render(
        w: usize,
        h: usize,
        sx: f64,
        sy: f64,
        angle: f64,
        total: f64,
        seed: u64,
    ) -> (Vec<i32>, Vec<(f64, f64)>) {
        let mut s = seed;
        let mut rnd = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut img = vec![0f64; w * h];
        let mut centres = Vec::new();
        let (c, sn) = (angle.cos(), angle.sin());
        let step = 24;
        for gy in (step / 2..h - step / 2).step_by(step) {
            for gx in (step / 2..w - step / 2).step_by(step) {
                let (cx, cy) = (gx as f64 + rnd(), gy as f64 + rnd());
                centres.push((cx, cy));
                let norm = total / (2.0 * std::f64::consts::PI * sx * sy) / 64.0;
                for y in gy - 8..gy + 9 {
                    for x in gx - 8..gx + 9 {
                        let mut acc = 0.0;
                        for sy_ in 0..8 {
                            for sx_ in 0..8 {
                                let px = x as f64 + (sx_ as f64 + 0.5) / 8.0 - cx;
                                let py = y as f64 + (sy_ as f64 + 0.5) / 8.0 - cy;
                                let (u, v) = (c * px + sn * py, -sn * px + c * py);
                                acc += (-0.5 * (u * u / (sx * sx) + v * v / (sy * sy))).exp();
                            }
                        }
                        img[y * w + x] += acc * norm;
                    }
                }
            }
        }
        (img.iter().map(|&v| v.round() as i32).collect(), centres)
    }

    fn measure(sigma: (f64, f64), angle: f64, total: f64) -> Vec<Shape> {
        measure_noisy(sigma, angle, total, None)
    }

    /// With `noise = Some(background)`: a flat background and Poisson noise.
    fn measure_noisy(sigma: (f64, f64), angle: f64, total: f64, noise: Option<f64>) -> Vec<Shape> {
        let (w, h) = (240, 240);
        let (mut img, _) = render(w, h, sigma.0, sigma.1, angle, total, 5);
        if let Some(bg) = noise {
            let mut s = 77u64;
            let mut uniform = || {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
            };
            for v in &mut img {
                let lambda = f64::from(*v) + bg;
                // Knuth for small means, a normal approximation above.
                *v = if lambda < 30.0 {
                    let (l, mut k, mut p) = ((-lambda).exp(), 0, 1.0);
                    loop {
                        p *= uniform();
                        if p <= l {
                            break k;
                        }
                        k += 1;
                    }
                } else {
                    let z = (-2.0 * uniform().ln()).sqrt()
                        * (2.0 * std::f64::consts::PI * uniform()).cos();
                    (lambda + z * lambda.sqrt()).round().max(0.0) as i32
                };
            }
        }
        let mask = PixelMask {
            static_mask: None,
            trusted_range: (0.0, 1e9),
        };
        let p = PoissonLocal {
            min_count: if noise.is_some() { 2 } else { 1 },
            ..Default::default()
        };
        let r = reference::poisson_local(&img, w, &mask, &p);
        let pixel = |x: i64, y: i64| {
            (x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h)
                .then(|| f64::from(img[y as usize * w + x as usize]))
        };
        r.spots
            .iter()
            .filter(|s| s.n >= 3)
            .filter_map(|s| adaptive_shape(s, pixel, Some((-1000.0, 120.0))))
            .collect()
    }

    /// FWHM recovery of round Gaussian spots on a zero background (no noise): the bias
    /// from threshold truncation and pixelation, for the record and as a regression
    /// guard.
    #[test]
    fn fwhm_bias_round_spots() {
        // Sub-pixel spots (σ ≤ 0.5) are a pixel or two: moments cannot recover them.
        for (sigma, max_rel_err, min_spots) in [
            (0.7, 0.02, 40),
            (1.0, 0.01, 75),
            (1.5, 0.01, 75),
            (2.0, 0.01, 75),
            (3.0, 0.04, 75),
        ] {
            let shapes = measure((sigma, sigma), 0.0, 5000.0);
            assert!(
                shapes.len() >= min_spots,
                "σ {sigma}: {} spots",
                shapes.len()
            );
            let mut f: Vec<f64> = shapes.iter().map(|s| s.fwhm).collect();
            let got = median(&mut f);
            let want = FWHM_PER_SIGMA * sigma;
            let rel = got / want - 1.0;
            eprintln!(
                "σ {sigma}: FWHM {got:.3} vs {want:.3} ({:+.1}%)",
                rel * 100.0
            );
            assert!(rel.abs() < max_rel_err, "σ {sigma}: {got} vs {want}");
            let mut h: Vec<f64> = shapes.iter().map(|s| s.hfr).collect();
            let hfr = median(&mut h);
            let rel = hfr / (want / 2.0) - 1.0;
            eprintln!(
                "σ {sigma}: HFR {hfr:.3} vs {:.3} ({:+.1}%)",
                want / 2.0,
                rel * 100.0
            );
            assert!(rel.abs() < 0.07, "σ {sigma}: HFR {hfr}");
        }
    }

    /// Spots elongated along x, seen from a beam centre far to the left: the radial
    /// FWHM is the long axis, the tangential the short one.
    #[test]
    fn radial_and_tangential() {
        let shapes = measure((2.5, 1.0), 0.0, 8000.0);
        let mut r: Vec<f64> = shapes.iter().map(|s| s.fwhm_radial).collect();
        let mut t: Vec<f64> = shapes.iter().map(|s| s.fwhm_tangential).collect();
        let mut e: Vec<f64> = shapes.iter().map(|s| s.ellipticity).collect();
        let (r, t, e) = (median(&mut r), median(&mut t), median(&mut e));
        eprintln!("radial {r:.3} tangential {t:.3} ellipticity {e:.3}");
        assert!((r / (FWHM_PER_SIGMA * 2.5) - 1.0).abs() < 0.15, "{r}");
        assert!((t / (FWHM_PER_SIGMA * 1.0) - 1.0).abs() < 0.2, "{t}");
        assert!(e > 0.45 && e < 0.7, "{e}");
    }

    /// With a background of 1 count/px and Poisson noise, the median FWHM of bright
    /// spots is still recovered closely.
    #[test]
    fn fwhm_with_background_and_noise() {
        for sigma in [1.0, 1.5, 2.0] {
            let shapes = measure_noisy((sigma, sigma), 0.0, 3000.0, Some(1.0));
            let mut f: Vec<f64> = shapes.iter().map(|s| s.fwhm).collect();
            let got = median(&mut f);
            let want = FWHM_PER_SIGMA * sigma;
            eprintln!(
                "noisy σ {sigma}: FWHM {got:.3} vs {want:.3} ({:+.1}%), {} spots",
                (got / want - 1.0) * 100.0,
                shapes.len()
            );
            assert!(shapes.len() >= 60, "σ {sigma}: {} spots", shapes.len());
            let mut h: Vec<f64> = shapes.iter().map(|s| s.hfr).collect();
            let hfr = median(&mut h);
            eprintln!("noisy σ {sigma}: HFR {hfr:.3} vs {:.3}", want / 2.0);
            assert!(
                (hfr / (want / 2.0) - 1.0).abs() < 0.06,
                "σ {sigma}: HFR {hfr}"
            );
            assert!(
                (got / want - 1.0).abs() < 0.05,
                "σ {sigma}: {got} vs {want}"
            );
        }
    }

    #[test]
    fn medians() {
        assert_eq!(median(&mut [3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&mut [4.0, 1.0, f64::NAN, 2.0, 3.0]), 2.5);
        assert!(median(&mut [f64::NAN]).is_nan());
        assert!(median(&mut []).is_nan());
    }
}
