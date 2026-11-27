//! Spot measurement as `dials.find_spots` does it for one image (docs/spotfinding.md §1
//! steps 4–5): shoebox → `centroid_valid` → `summed_intensity` → peak–centroid filter.
//!
//! DIALS' arithmetic is mirrored so the `.refl` columns match bit for bit: a DIALS
//! shoebox holds `float` data with only the spot's pixels marked valid, so pixel sums
//! accumulate in `f32` in raster order (`Summation`, `scitbx::af::sum`, `sum_sq`); the
//! value-weighted coordinate sums accumulate in `f64` and are exact (half-pixel
//! coordinates times integer values); the variance accumulates in `f64` about the
//! rounded mean (`CentroidPoints`). The spot's pixels arrive in raster order, which is
//! also the shoebox's order.

/// Pixels of one labelled spot: `(x, y, value)` in raster order.
pub type SpotPixels = [(u32, u32, i32)];

/// One spot measured as DIALS does, on a single image (`z` is the image index).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Measured {
    /// `[x0, x1, y0, y1]`, upper bounds exclusive (`bbox` without the z range).
    pub bbox: [u32; 4],
    /// Number of pixels (`n_signal`).
    pub n_signal: u32,
    /// `intensity.sum.value`; `intensity.sum.variance` is its absolute value.
    pub intensity: f64,
    /// `xyzobs.px.value` x and y.
    pub centroid: [f64; 2],
    /// `xyzobs.px.variance` x, y and z (DIALS' `mean_sq_error`).
    pub variance: [f64; 3],
    /// Centre of the peak pixel, `(x + 0.5, y + 0.5)`.
    pub peak: [f64; 2],
}

impl Measured {
    /// `intensity.sum.variance`.
    pub fn intensity_variance(&self) -> f64 {
        self.intensity.abs()
    }

    /// Distance from the peak pixel's centre to the centroid (DIALS'
    /// `PeakCentroidDistanceFilter`; the z difference is 0 on one image).
    pub fn peak_centroid_distance(&self) -> f64 {
        let dx = self.peak[0] - self.centroid[0];
        let dy = self.peak[1] - self.centroid[1];
        let dz = 0.0f64;
        (dx * dx + dy * dy + dz * dz).sqrt()
    }
}

/// Measure one spot from its pixels (raster order, at least one).
pub fn measure(pixels: &SpotPixels) -> Measured {
    assert!(!pixels.is_empty());
    let mut bbox = [u32::MAX, 0, u32::MAX, 0];
    for &(x, y, _) in pixels {
        bbox[0] = bbox[0].min(x);
        bbox[1] = bbox[1].max(x + 1);
        bbox[2] = bbox[2].min(y);
        bbox[3] = bbox[3].max(y + 1);
    }
    let (x0, y0) = (f64::from(bbox[0]), f64::from(bbox[2]));
    // `float` sums in raster order (Summation, scitbx sum and sum_sq).
    let (mut s32, mut q32) = (0f32, 0f32);
    for &(_, _, v) in pixels {
        let v = v as f32;
        s32 += v;
        q32 += v * v;
    }
    let intensity = f64::from(s32);
    let (s, q) = (f64::from(s32), f64::from(q32));
    // Local coordinates of pixel centres, as CentroidMaskedImage3d generates them.
    let local = |x: u32, y: u32| (f64::from(x - bbox[0]) + 0.5, f64::from(y - bbox[2]) + 0.5);
    let (centroid, variance) = if s > 0.0 {
        let (mut cx, mut cy) = (0f64, 0f64);
        for &(x, y, v) in pixels {
            let (lx, ly) = local(x, y);
            let v = f64::from(v as f32);
            cx += v * lx;
            cy += v * ly;
        }
        let (mx, my) = (cx / s, cy / s);
        let (mut dx, mut dy) = (0f64, 0f64);
        for &(x, y, v) in pixels {
            let (lx, ly) = local(x, y);
            let v = f64::from(v as f32);
            dx += v * ((lx - mx) * (lx - mx));
            dy += v * ((ly - my) * (ly - my));
        }
        let ss = s * s;
        let variance = if ss > q {
            // unbiased_variance / sum + 1/12; z has no spread.
            let d = ss - q;
            let uv = |delta: f64| delta * s / d;
            [
                uv(dx) / s + 1.0 / 12.0,
                uv(dy) / s + 1.0 / 12.0,
                uv(0.0) / s + 1.0 / 12.0,
            ]
        } else {
            [1.0 / 12.0; 3]
        };
        ([mx + x0, my + y0], variance)
    } else {
        // DIALS' fallback when the centroider rejects the spot: the bbox midpoint.
        (
            [
                f64::from(bbox[1] + bbox[0]) / 2.0,
                f64::from(bbox[3] + bbox[2]) / 2.0,
            ],
            [0.0; 3],
        )
    };
    Measured {
        bbox,
        n_signal: pixels.len() as u32,
        intensity,
        centroid,
        variance,
        peak: peak(pixels, bbox, centroid),
    }
}

/// The peak pixel's centre (`shoebox.peak_coordinates`): the highest value over the
/// shoebox (non-spot pixels are 0), the first in raster order unless several pixels tie,
/// in which case the tied pixel nearest the centroid (the first of equally near ones).
fn peak(pixels: &SpotPixels, bbox: [u32; 4], centroid: [f64; 2]) -> [f64; 2] {
    let centre = |x: u32, y: u32| [f64::from(x) + 0.5, f64::from(y) + 0.5];
    let max = pixels
        .iter()
        .map(|p| p.2 as f32)
        .fold(f32::NEG_INFINITY, f32::max);
    let n_pixels = (bbox[1] - bbox[0]) as usize * (bbox[3] - bbox[2]) as usize;
    if max < 0.0 && n_pixels > pixels.len() {
        // A zero-valued non-spot pixel is the maximum: the first one in raster order.
        let mut it = pixels.iter().peekable();
        for y in bbox[2]..bbox[3] {
            for x in bbox[0]..bbox[1] {
                if it.next_if(|p| (p.0, p.1) == (x, y)).is_none() {
                    return centre(x, y);
                }
            }
        }
    }
    let mut tied = pixels.iter().filter(|p| p.2 as f32 == max);
    let first = tied.next().expect("a pixel has the maximum value");
    let mut best = centre(first.0, first.1);
    if max == 0.0 && n_pixels > pixels.len() {
        // Zero-valued non-spot pixels tie with zero-valued spot pixels; not reachable
        // for strong pixels (they are above the global threshold, which is ≥ 0).
        return best;
    }
    let d2 = |p: [f64; 2]| {
        let (dx, dy, dz) = (p[0] - centroid[0], p[1] - centroid[1], 0.0f64);
        dx * dx + dy * dy + dz * dz
    };
    let mut best_d2 = d2(best);
    for p in tied {
        let c = centre(p.0, p.1);
        let d = d2(c);
        if d < best_d2 {
            best = c;
            best_d2 = d;
        }
    }
    best
}

/// Spot size and peak–centroid filters as `dials.find_spots` applies them: sizes on
/// the pixel count (in the shoebox creator), then the peak–centroid distance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DialsFilter {
    pub min_spot_size: u32,
    pub max_spot_size: u32,
    /// `max_separation`; `None` disables the filter.
    pub max_separation: Option<f64>,
}

impl DialsFilter {
    pub fn size_ok(&self, n: usize) -> bool {
        (self.min_spot_size as usize..=self.max_spot_size as usize).contains(&n)
    }

    pub fn accepts(&self, m: &Measured) -> bool {
        self.max_separation
            .is_none_or(|d| m.peak_centroid_distance() <= d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centroid_and_variance_of_a_small_spot() {
        // A 2×2 spot at (10, 20): values 1 2 / 3 4.
        let px = [(10, 20, 1), (11, 20, 2), (10, 21, 3), (11, 21, 4)];
        let m = measure(&px);
        assert_eq!(m.bbox, [10, 12, 20, 22]);
        assert_eq!(m.intensity, 10.0);
        // x: (1·0.5 + 2·1.5 + 3·0.5 + 4·1.5) / 10 = 1.1; y: (3 + 4)·1 + … = 1.2.
        assert!((m.centroid[0] - 11.1).abs() < 1e-12);
        assert!((m.centroid[1] - 21.2).abs() < 1e-12);
        // Peak at (11, 21).
        assert_eq!(m.peak, [11.5, 21.5]);
        assert_eq!(m.variance[2], 1.0 / 12.0);
        // x spread: Σv(dx²) = 4·0.36 + 6·0.16 = 2.4; S = 10, Q = 30 → 2.4·10/70/10.
        assert!((m.variance[0] - (2.4 * 10.0 / 70.0 / 10.0 + 1.0 / 12.0)).abs() < 1e-15);
    }

    #[test]
    fn tied_peaks_go_to_the_pixel_nearest_the_centroid() {
        // Row of three: 5 1 5 plus a 3 under the right-hand 5 → centroid pulled right.
        let px = [(0, 0, 5), (1, 0, 1), (2, 0, 5), (2, 1, 3)];
        let m = measure(&px);
        assert_eq!(m.peak, [2.5, 0.5]);
        // Without the extra pixel the two 5s are equally near: the first wins.
        let m = measure(&px[..3]);
        assert_eq!(m.peak, [0.5, 0.5]);
    }

    #[test]
    fn single_pixel_spot_uses_the_fallback_variance() {
        let m = measure(&[(3, 4, 7)]);
        assert_eq!(m.centroid, [3.5, 4.5]);
        assert_eq!(m.variance, [1.0 / 12.0; 3]);
    }
}
