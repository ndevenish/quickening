//! Spot measurement as `dials.find_spots` does it (docs/spotfinding.md §1 steps 4–5):
//! shoebox → `centroid_valid` → `summed_intensity` → peak–centroid filter, for spots on
//! one image (serial) or over several (rotation).
//!
//! DIALS' arithmetic is mirrored so the `.refl` columns match bit for bit: a DIALS
//! shoebox holds `float` data with only the spot's pixels marked valid, so pixel sums
//! accumulate in `f32` in raster order (`Summation`, `scitbx::af::sum`, `sum_sq`); the
//! value-weighted coordinate sums accumulate in `f64` using the shoebox values.
//! The variance accumulates in `f64` about the rounded mean (`CentroidPoints`).
//! The spot's pixels arrive in the shoebox's raster order.

/// One pixel of a spot: `(x, y, z, value)`, `z` the image index.
pub type Pixel<T = i32> = (u32, u32, u32, T);

/// Pixels of one labelled spot in raster order: by `(z, y, x)`, the shoebox's order.
pub type SpotPixels<T = i32> = [Pixel<T>];

/// The raster-order key of a pixel.
pub fn raster_key<T>(p: &Pixel<T>) -> (u32, u32, u32) {
    (p.2, p.1, p.0)
}

/// One spot measured as DIALS does.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Measured {
    /// `[x0, x1, y0, y1, z0, z1]`, upper bounds exclusive.
    pub bbox: [u32; 6],
    /// Number of pixels (`n_signal`).
    pub n_signal: u32,
    /// `intensity.sum.value`; `intensity.sum.variance` is its absolute value.
    pub intensity: f64,
    /// `xyzobs.px.value`.
    pub centroid: [f64; 3],
    /// `xyzobs.px.variance` (DIALS' `mean_sq_error`).
    pub variance: [f64; 3],
    /// Centre of the peak pixel, `(x + 0.5, y + 0.5, z + 0.5)`.
    pub peak: [f64; 3],
}

impl Measured {
    /// `intensity.sum.variance`.
    pub fn intensity_variance(&self) -> f64 {
        self.intensity.abs()
    }

    /// Distance from the peak pixel's centre to the centroid (DIALS'
    /// `PeakCentroidDistanceFilter`).
    pub fn peak_centroid_distance(&self) -> f64 {
        let [dx, dy, dz] = [0, 1, 2].map(|i| self.peak[i] - self.centroid[i]);
        (dx * dx + dy * dy + dz * dz).sqrt()
    }

    /// The image holding the centroid.
    pub fn image(&self) -> usize {
        self.centroid[2].floor() as usize
    }
}

/// Measure one spot from its pixels (raster order, at least one).
pub fn measure<T: Copy + Into<f64>>(pixels: &SpotPixels<T>) -> Measured {
    assert!(!pixels.is_empty());
    debug_assert!(pixels.is_sorted_by_key(raster_key));
    let mut bbox = [u32::MAX, 0, u32::MAX, 0, u32::MAX, 0];
    for &(x, y, z, _) in pixels {
        for (a, c) in [x, y, z].into_iter().enumerate() {
            bbox[2 * a] = bbox[2 * a].min(c);
            bbox[2 * a + 1] = bbox[2 * a + 1].max(c + 1);
        }
    }
    let origin = [bbox[0], bbox[2], bbox[4]].map(f64::from);
    // `float` sums in raster order (Summation, scitbx sum and sum_sq).
    let (mut s32, mut q32) = (0f32, 0f32);
    for &(.., v) in pixels {
        let v = v.into() as f32;
        s32 += v;
        q32 += v * v;
    }
    let intensity = f64::from(s32);
    let (s, q) = (f64::from(s32), f64::from(q32));
    // Local coordinates of pixel centres, as CentroidMaskedImage3d generates them.
    let local = |&(x, y, z, _): &Pixel<T>| {
        [x - bbox[0], y - bbox[2], z - bbox[4]].map(|c| f64::from(c) + 0.5)
    };
    let (centroid, variance) = if s > 0.0 {
        let mut c = [0f64; 3];
        for p in pixels {
            let l = local(p);
            let v = f64::from(p.3.into() as f32);
            for a in 0..3 {
                c[a] += v * l[a];
            }
        }
        let m = c.map(|c| c / s);
        let mut d = [0f64; 3];
        for p in pixels {
            let l = local(p);
            let v = f64::from(p.3.into() as f32);
            for a in 0..3 {
                d[a] += v * ((l[a] - m[a]) * (l[a] - m[a]));
            }
        }
        let ss = s * s;
        let variance = if ss > q {
            // unbiased_variance / sum + 1/12.
            let n = ss - q;
            d.map(|d| d * s / n / s + 1.0 / 12.0)
        } else {
            [1.0 / 12.0; 3]
        };
        let mut centroid = [0, 1, 2].map(|a| m[a] + origin[a]);
        if bbox[5] == bbox[4] + 1 {
            // Shoebox::centroid_masked sets z for a one-image spot (the same value).
            centroid[2] = origin[2] + 0.5;
        }
        (centroid, variance)
    } else {
        // DIALS' fallback when the centroider rejects the spot: the bbox midpoint.
        (
            [0, 1, 2].map(|a| f64::from(bbox[2 * a + 1] + bbox[2 * a]) / 2.0),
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
/// DIALS takes the centroid of the whole shoebox there (`centroid_all`); the zeros of
/// non-spot pixels add nothing to its sums, so it is the spot's centroid.
fn peak<T: Copy + Into<f64>>(
    pixels: &SpotPixels<T>,
    bbox: [u32; 6],
    centroid: [f64; 3],
) -> [f64; 3] {
    let centre = |x: u32, y: u32, z: u32| [x, y, z].map(|c| f64::from(c) + 0.5);
    let max = pixels
        .iter()
        .map(|p| p.3.into() as f32)
        .fold(f32::NEG_INFINITY, f32::max);
    let n_pixels = (0..3)
        .map(|a| (bbox[2 * a + 1] - bbox[2 * a]) as usize)
        .product::<usize>();
    if max < 0.0 && n_pixels > pixels.len() {
        // A zero-valued non-spot pixel is the maximum: the first one in raster order.
        let mut it = pixels.iter().peekable();
        for z in bbox[4]..bbox[5] {
            for y in bbox[2]..bbox[3] {
                for x in bbox[0]..bbox[1] {
                    if it.next_if(|p| (p.0, p.1, p.2) == (x, y, z)).is_none() {
                        return centre(x, y, z);
                    }
                }
            }
        }
    }
    let mut tied = pixels.iter().filter(|p| p.3.into() as f32 == max);
    let first = tied.next().expect("a pixel has the maximum value");
    let mut best = centre(first.0, first.1, first.2);
    if max == 0.0 && n_pixels > pixels.len() {
        // Zero-valued non-spot pixels tie with zero-valued spot pixels; not reachable
        // for strong pixels (they are above the global threshold, which is ≥ 0).
        return best;
    }
    let d2 = |p: [f64; 3]| {
        let [dx, dy, dz] = [0, 1, 2].map(|a| p[a] - centroid[a]);
        dx * dx + dy * dy + dz * dz
    };
    let mut best_d2 = d2(best);
    for p in tied {
        let c = centre(p.0, p.1, p.2);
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
        let px = [
            (10, 20, 5, 1),
            (11, 20, 5, 2),
            (10, 21, 5, 3),
            (11, 21, 5, 4),
        ];
        let m = measure(&px);
        assert_eq!(m.bbox, [10, 12, 20, 22, 5, 6]);
        assert_eq!(m.intensity, 10.0);
        // x: (1·0.5 + 2·1.5 + 3·0.5 + 4·1.5) / 10 = 1.1; y: (3 + 4)·1 + … = 1.2.
        assert!((m.centroid[0] - 11.1).abs() < 1e-12);
        assert!((m.centroid[1] - 21.2).abs() < 1e-12);
        // Peak at (11, 21).
        assert_eq!(m.centroid[2], 5.5);
        assert_eq!(m.peak, [11.5, 21.5, 5.5]);
        assert_eq!(m.variance[2], 1.0 / 12.0);
        // x spread: Σv(dx²) = 4·0.36 + 6·0.16 = 2.4; S = 10, Q = 30 → 2.4·10/70/10.
        assert!((m.variance[0] - (2.4 * 10.0 / 70.0 / 10.0 + 1.0 / 12.0)).abs() < 1e-15);
    }

    #[test]
    fn tied_peaks_go_to_the_pixel_nearest_the_centroid() {
        // Row of three: 5 1 5 plus a 3 under the right-hand 5 → centroid pulled right.
        let px = [(0, 0, 0, 5), (1, 0, 0, 1), (2, 0, 0, 5), (2, 1, 0, 3)];
        let m = measure(&px);
        assert_eq!(m.peak, [2.5, 0.5, 0.5]);
        // Without the extra pixel the two 5s are equally near: the first wins.
        let m = measure(&px[..3]);
        assert_eq!(m.peak, [0.5, 0.5, 0.5]);
    }

    #[test]
    fn single_pixel_spot_uses_the_fallback_variance() {
        let m = measure(&[(3, 4, 0, 7)]);
        assert_eq!(m.centroid, [3.5, 4.5, 0.5]);
        assert_eq!(m.variance, [1.0 / 12.0; 3]);
    }

    #[test]
    fn spot_over_two_images() {
        // 1 on image 2 and 3 on image 3 at the same pixel: z = 2 + (0.5 + 3·1.5)/4.
        let m = measure(&[(7, 8, 2, 1), (7, 8, 3, 3)]);
        assert_eq!(m.bbox, [7, 8, 8, 9, 2, 4]);
        assert_eq!(m.centroid, [7.5, 8.5, 3.25]);
        assert_eq!(m.peak, [7.5, 8.5, 3.5]);
        // z: Σv(dz²) = 1·0.5625 + 3·0.0625 = 0.75; S = 4, Q = 10 → 0.75·4/6/4 + 1/12.
        assert_eq!(m.variance[2], 0.75 * 4.0 / 6.0 / 4.0 + 1.0 / 12.0);
        assert_eq!(m.variance[0], 1.0 / 12.0);
    }
}
