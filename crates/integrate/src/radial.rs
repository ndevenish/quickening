//! The `radial` background: a per-image radial profile with a local scale.
//!
//! DIALS' `simple` and `glm` backgrounds are constants over the shoebox: the mean of
//! every background pixel. Where the image background is curved (it is convex, falling
//! away from the beam, on the Rayonix data), that mean over a box exceeds the true level
//! at the box centre, where the foreground is, so every intensity is biased low by about
//! `½ b'' (⟨x²⟩_bg − ⟨x²⟩_fg)` per pixel. Beyond the resolution of the real signal this
//! gives mean I < 0 (docs/integration.md, "Radial background").
//!
//! Here the *shape* comes from the whole image: the mean pixel value in 1-px annuli
//! around the beam centre (two passes, the second clipping ±4 σ of the first), smoothed.
//! The *level* comes from the shoebox: the background at each pixel is
//! `scale · profile(r)`, with `scale` the ratio of the summed background pixels to the
//! summed profile at those pixels. The profile alone is not enough (the background is not
//! azimuthally symmetric in level), and a local quadratic fit adds noise (it extrapolates
//! to the foreground); the one-parameter scale has the noise of the constant mean.

use quicken_reflection::table::Shoebox;

use crate::shoebox::{BACKGROUND_USED, PanelImage, is_background};

/// Annuli with fewer valid pixels than this take their value from their neighbours.
const MIN_ANNULUS_PIXELS: usize = 50;
/// The second pass drops pixels further than this many standard deviations from the mean.
const CLIP_SIGMA: f64 = 4.0;
/// Boxcar width (annuli) the profile is smoothed with.
const SMOOTH_WIDTH: usize = 7;

/// A panel's mean pixel value as a function of distance (pixels) from the beam centre.
#[derive(Debug, Clone)]
pub struct RadialProfile {
    centre: [f64; 2],
    /// Smoothed mean of annulus `i`, covering `r ∈ [i, i+1)`, centred on `i + 0.5`.
    values: Vec<f64>,
}

impl RadialProfile {
    /// The profile of `img` around `centre` (pixel coordinates, pixel `i` spanning
    /// `[i, i+1)`), from the pixels its mask lets through.
    pub fn build(img: &dyn PanelImage, centre: [f64; 2]) -> Result<RadialProfile, String> {
        let (w, h) = img.size();
        let far = [0.0, w as f64]
            .iter()
            .flat_map(|&x| [0.0, h as f64].map(|y| (x - centre[0]).hypot(y - centre[1])))
            .fold(0.0, f64::max);
        let n = far.ceil() as usize + 1;
        let annulus = |x: usize, y: usize| -> usize {
            (((x as f64 + 0.5 - centre[0]).hypot(y as f64 + 0.5 - centre[1])) as usize).min(n - 1)
        };
        // Pass 1: mean and spread of each annulus.
        let (mut cnt, mut sum, mut sq) = (vec![0usize; n], vec![0.0f64; n], vec![0.0f64; n]);
        for y in 0..h {
            for x in 0..w {
                let (v, ok) = img.pixel(y * w + x);
                if ok {
                    let (i, v) = (annulus(x, y), f64::from(v));
                    cnt[i] += 1;
                    sum[i] += v;
                    sq[i] += v * v;
                }
            }
        }
        let mean1: Vec<f64> = (0..n).map(|i| sum[i] / cnt[i].max(1) as f64).collect();
        let sd1: Vec<f64> = (0..n)
            .map(|i| {
                let m = cnt[i].max(1) as f64;
                (sq[i] / m - mean1[i] * mean1[i]).max(0.0).sqrt()
            })
            .collect();
        // Pass 2: the same without pixels beyond CLIP_SIGMA (Bragg peaks, hot pixels).
        let (mut cnt2, mut sum2) = (vec![0usize; n], vec![0.0f64; n]);
        for y in 0..h {
            for x in 0..w {
                let (v, ok) = img.pixel(y * w + x);
                let i = annulus(x, y);
                if ok && (f64::from(v) - mean1[i]).abs() <= CLIP_SIGMA * sd1[i] {
                    cnt2[i] += 1;
                    sum2[i] += f64::from(v);
                }
            }
        }
        let known: Vec<usize> = (0..n).filter(|&i| cnt2[i] >= MIN_ANNULUS_PIXELS).collect();
        if known.is_empty() {
            return Err("no annulus has enough valid pixels for a radial profile".into());
        }
        let mean2: Vec<f64> = known.iter().map(|&i| sum2[i] / cnt2[i] as f64).collect();
        // Fill the sparse annuli (the corners, behind masks) by interpolating between the
        // known ones, flat beyond the ends.
        let mut values = vec![0.0; n];
        let mut k = 0;
        for (i, v) in values.iter_mut().enumerate() {
            while k + 1 < known.len() && known[k + 1] <= i {
                k += 1;
            }
            *v = if i <= known[0] {
                mean2[0]
            } else if k + 1 >= known.len() {
                mean2[known.len() - 1]
            } else {
                let (a, b) = (known[k] as f64, known[k + 1] as f64);
                let t = (i as f64 - a) / (b - a);
                mean2[k] * (1.0 - t) + mean2[k + 1] * t
            };
        }
        let half = SMOOTH_WIDTH / 2;
        let smooth = (0..n)
            .map(|i| {
                (i as isize - half as isize..=(i + half) as isize)
                    .map(|j| values[j.clamp(0, n as isize - 1) as usize])
                    .sum::<f64>()
                    / SMOOTH_WIDTH as f64
            })
            .collect();
        Ok(RadialProfile {
            centre,
            values: smooth,
        })
    }

    /// The profile at distance `r` pixels, interpolated between annulus centres.
    pub fn at(&self, r: f64) -> f64 {
        let u = (r - 0.5).max(0.0);
        let i = (u as usize).min(self.values.len() - 1);
        let j = (i + 1).min(self.values.len() - 1);
        let t = (u - i as f64).clamp(0.0, 1.0);
        self.values[i] * (1.0 - t) + self.values[j] * t
    }

    /// The profile at the centre of pixel `(x, y)`.
    fn at_pixel(&self, x: i32, y: i32) -> f64 {
        self.at((f64::from(x) + 0.5 - self.centre[0]).hypot(f64::from(y) + 0.5 - self.centre[1]))
    }
}

/// The radial background of one shoebox: `scale · profile(r)` at every pixel, `scale`
/// matching the profile to the shoebox's background pixels, which are marked used (the
/// same pixels `simple` uses). `Err` where `simple` would fail: too few pixels or a
/// negative level.
pub(crate) fn radial_background(
    sb: &mut Shoebox,
    profile: &RadialProfile,
    min_pixels: usize,
) -> Result<(), String> {
    let [x0, x1, y0, ..] = sb.bbox;
    let w = (x1 - x0) as usize;
    let prof: Vec<f64> = (0..sb.data.len())
        .map(|k| profile.at_pixel(x0 + (k % w) as i32, y0 + (k / w) as i32))
        .collect();
    let (mut count, mut data, mut model) = (0usize, 0.0, 0.0);
    for ((&value, &p), mask) in sb.data.iter().zip(&prof).zip(&mut sb.mask) {
        if is_background(*mask) {
            *mask |= BACKGROUND_USED;
        }
        if *mask & BACKGROUND_USED != 0 {
            count += 1;
            data += f64::from(value);
            model += p;
        }
    }
    if count < 2 {
        return Err(format!("{count} background pixels"));
    }
    // As `simple` (and DIALS): fill the shoebox before checking the minimum count and
    // rejecting a negative level. Where the profile cannot be scaled (a negative level,
    // or a non-positive profile), the fill is the constant mean `simple` would use.
    let mean = data / count as f64;
    if model > 0.0 && data >= 0.0 {
        let scale = data / model;
        let h = sb.data.len() / w;
        let factor = gradient_factor(sb, &prof, w, h, count).unwrap_or_else(|| vec![scale; w * h]);
        for ((b, &p), f) in sb.background.iter_mut().zip(&prof).zip(&factor) {
            *b = (f * p) as f32;
        }
    } else {
        sb.background.fill(mean as f32);
    }
    if count < min_pixels {
        return Err(format!("{count} background pixels"));
    }
    if mean < 0.0 {
        return Err("negative background mean".into());
    }
    if model <= 0.0 {
        return Err("non-positive radial profile".into());
    }
    Ok(())
}

/// The modulation of the profile over the box, `a + b·dx + c·dy` (dx, dy: offset of the
/// pixel centre from the box centre), fitted by least squares to the used pixels, as the
/// per-pixel factor to multiply the profile by. A pure scale over-corrects where the box
/// is cut by the image edge (the background there is flatter than the azimuthal average);
/// the gradient absorbs that at no cost in noise (a full quadratic costs ~30%). `None`
/// where the fit is degenerate or the factor is not positive everywhere: use the scale.
fn gradient_factor(
    sb: &Shoebox,
    prof: &[f64],
    w: usize,
    h: usize,
    count: usize,
) -> Option<Vec<f64>> {
    if count < 6 {
        return None;
    }
    let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
    let basis = |k: usize| {
        let (dx, dy) = ((k % w) as f64 + 0.5 - cx, (k / w) as f64 + 0.5 - cy);
        [prof[k], prof[k] * dx, prof[k] * dy]
    };
    let (mut ata, mut atb) = ([[0.0f64; 3]; 3], [0.0f64; 3]);
    for (k, (&v, &m)) in sb.data.iter().zip(&sb.mask).enumerate() {
        if m & BACKGROUND_USED != 0 {
            let row = basis(k);
            for i in 0..3 {
                atb[i] += row[i] * f64::from(v);
                for j in 0..3 {
                    ata[i][j] += row[i] * row[j];
                }
            }
        }
    }
    let coef = solve3(ata, atb)?;
    let factor: Vec<f64> = (0..w * h)
        .map(|k| {
            let (dx, dy) = ((k % w) as f64 + 0.5 - cx, (k / w) as f64 + 0.5 - cy);
            coef[0] + coef[1] * dx + coef[2] * dy
        })
        .collect();
    factor.iter().all(|&f| f > 0.0).then_some(factor)
}

/// Solves the 3x3 system by Cramer's rule; `None` if (nearly) singular.
fn solve3(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let det3 = |m: [[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let d = det3(a);
    let scale = a[0][0] * a[1][1] * a[2][2];
    if !d.is_finite() || d.abs() <= 1e-12 * scale.abs() {
        return None;
    }
    let mut x = [0.0; 3];
    for (i, xi) in x.iter_mut().enumerate() {
        let mut m = a;
        for r in 0..3 {
            m[r][i] = b[r];
        }
        *xi = det3(m) / d;
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shoebox::{
        BACKGROUND, FOREGROUND, VALID, VecImage, allocate, extract, mean_background, summation,
    };

    /// A convex background around a beam centre at (60, 55), scaled by `level`.
    fn image(level: f64) -> VecImage {
        let (width, height) = (160, 120);
        let (mut data, valid) = (vec![0.0f32; width * height], vec![true; width * height]);
        for y in 0..height {
            for x in 0..width {
                let r = (x as f64 + 0.5 - 60.0).hypot(y as f64 + 0.5 - 55.0);
                data[y * width + x] =
                    (level * (200.0 + 4000.0 / (1.0 + (r / 30.0).powi(2)))) as f32;
            }
        }
        VecImage {
            width,
            height,
            data,
            valid,
        }
    }

    /// The shoebox at `x0, y0` (20 px square) with a disc foreground at its centre.
    fn shoebox_on(img: &VecImage, x0: i32, y0: i32) -> Shoebox {
        let mut sb = allocate(0, [x0, x0 + 20, y0, y0 + 20, 0, 1]);
        extract(&mut sb, img).unwrap();
        for k in 0..sb.mask.len() {
            let (dx, dy) = ((k % 20) as f64 - 9.5, (k / 20) as f64 - 9.5);
            sb.mask[k] |= if dx.hypot(dy) < 4.0 {
                FOREGROUND
            } else {
                BACKGROUND
            };
        }
        sb
    }

    #[test]
    fn profile_recovers_a_radially_symmetric_image() {
        let img = image(1.0);
        let p = RadialProfile::build(&img, [60.0, 55.0]).unwrap();
        for r in [12.0, 20.5, 40.0, 70.0] {
            let want = 200.0 + 4000.0 / (1.0 + (r / 30.0f64).powi(2));
            // The smoothing's own bias is ½ b'' · var(boxcar of 7) = ½ b'' · 4: 0.3% at
            // r = 12 here, where this synthetic profile is far more curved than real data.
            assert!(
                (p.at(r) - want).abs() < 0.005 * want,
                "r={r}: {} vs {want}",
                p.at(r)
            );
        }
    }

    #[test]
    fn radial_removes_the_bias_of_a_constant_background() {
        // No signal at all: a foreground that sums to zero after subtracting the true
        // background. The constant mean over the box over-subtracts a convex background.
        let img = image(1.0);
        let profile = RadialProfile::build(&img, [60.0, 55.0]).unwrap();
        let (x0, y0) = (100, 40);
        let mut simple = shoebox_on(&img, x0, y0);
        crate::shoebox::BackgroundModel::Simple
            .fit(&mut simple, None)
            .unwrap();
        let mut radial = shoebox_on(&img, x0, y0);
        crate::shoebox::BackgroundModel::Radial
            .fit(&mut radial, Some(&profile))
            .unwrap();
        let (i_simple, i_radial) = (summation(&simple).intensity, summation(&radial).intensity);
        let n_fg = radial.mask.iter().filter(|&&m| m & FOREGROUND != 0).count() as f64;
        assert!(
            i_simple / n_fg < -0.5,
            "simple per-pixel {}",
            i_simple / n_fg
        );
        assert!(
            i_radial.abs() / n_fg < 0.1,
            "radial per-pixel {}",
            i_radial / n_fg
        );
        assert!(mean_background(&radial) > 0.0);
    }

    #[test]
    fn scale_follows_the_local_level() {
        // The same shape at 1.2x the level: the profile is for the 1.0 image, the
        // shoebox is cut from the 1.2 image, and the scale absorbs the difference.
        let profile = RadialProfile::build(&image(1.0), [60.0, 55.0]).unwrap();
        let mut sb = shoebox_on(&image(1.2), 100, 40);
        crate::shoebox::BackgroundModel::Radial
            .fit(&mut sb, Some(&profile))
            .unwrap();
        let n_fg = sb.mask.iter().filter(|&&m| m & FOREGROUND != 0).count() as f64;
        assert!(summation(&sb).intensity.abs() / n_fg < 0.5);
    }

    #[test]
    fn gradient_absorbs_a_locally_flatter_background() {
        // Background pixels only on one side of the foreground (a box cut by the image
        // edge) of an image locally flatter than the profile's: the scale alone is biased.
        let profile = RadialProfile::build(&image(1.0), [60.0, 55.0]).unwrap();
        let mut flat = image(1.0);
        for (k, v) in flat.data.iter_mut().enumerate() {
            *v *= 1.0 + 0.0015 * ((k % 160) as f32 - 100.0);
        }
        let mut sb = shoebox_on(&flat, 100, 40);
        for k in 0..sb.mask.len() {
            if k % 20 >= 11 {
                sb.mask[k] = 0;
            }
        }
        crate::shoebox::BackgroundModel::Radial
            .fit(&mut sb, Some(&profile))
            .unwrap();
        let n_fg = sb.mask.iter().filter(|&&m| m & FOREGROUND != 0).count() as f64;
        assert!(
            summation(&sb).intensity.abs() / n_fg < 0.3,
            "{}",
            summation(&sb).intensity / n_fg
        );
    }

    #[test]
    fn solve3_solves() {
        let x = solve3(
            [[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 4.0]],
            [3.0, 6.0, 9.0],
        )
        .unwrap();
        for (got, want) in x.iter().zip([1.0, 1.0, 2.0]) {
            assert!((got - want).abs() < 1e-12, "{x:?}");
        }
        assert!(solve3([[1.0; 3]; 3], [1.0; 3]).is_none());
    }

    #[test]
    fn fails_like_simple() {
        let profile = RadialProfile::build(&image(1.0), [60.0, 55.0]).unwrap();
        let mut sb = allocate(0, [100, 102, 40, 41, 0, 1]);
        sb.data.fill(5.0);
        sb.mask.fill(VALID | BACKGROUND);
        assert!(radial_background(&mut sb, &profile, 10).is_err());
        let mut sb = shoebox_on(&image(1.0), 100, 40);
        sb.data.fill(-1.0);
        assert!(radial_background(&mut sb, &profile, 10).is_err());
        // Filled with the (negative) mean before the rejection, as `simple` does.
        assert!(sb.background.iter().all(|&b| b == -1.0));
    }
}
