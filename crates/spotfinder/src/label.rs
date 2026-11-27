//! 2D connected components of strong pixels (4-connected, as DIALS' `LabelImageStack`)
//! and per-spot moments.
//!
//! Moments are integer sums, so they do not depend on the order pixels are added: the
//! whole-image reference ([`label_image`]), the row-streaming labeller
//! ([`RowLabeller`]) and the strong-pixel-list labeller ([`label_pixel_list`]) give
//! identical spots. Spots are ordered by their first pixel in
//! raster order.

/// A spot's pixel moments, weighted by pixel value. Coordinates are pixel indices
/// (`x` fast, `y` slow); the centre of pixel `(x, y)` is at `(x + 0.5, y + 0.5)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Spot {
    /// Number of pixels.
    pub n: u32,
    /// `Σ v`.
    pub sum: i64,
    /// `Σ v·x`, `Σ v·y`.
    pub sx: i64,
    pub sy: i64,
    /// `Σ v·x²`, `Σ v·x·y`, `Σ v·y²`.
    pub sxx: i128,
    pub sxy: i128,
    pub syy: i128,
    /// Bounding box `[x0, x1, y0, y1]`, upper bounds exclusive.
    pub bbox: [u32; 4],
    /// The highest value; ties go to the first pixel in raster order.
    pub peak: i32,
    pub peak_xy: (u32, u32),
    /// Raster index (`y·width + x`) of the spot's first pixel.
    pub first: u64,
}

impl Spot {
    fn new(x: u32, y: u32, v: i32, width: usize) -> Spot {
        let (xi, yi, vi) = (i64::from(x), i64::from(y), i64::from(v));
        Spot {
            n: 1,
            sum: vi,
            sx: vi * xi,
            sy: vi * yi,
            sxx: i128::from(vi * xi) * i128::from(xi),
            sxy: i128::from(vi * xi) * i128::from(yi),
            syy: i128::from(vi * yi) * i128::from(yi),
            bbox: [x, x + 1, y, y + 1],
            peak: v,
            peak_xy: (x, y),
            first: y as u64 * width as u64 + x as u64,
        }
    }

    fn peak_index(&self, width: usize) -> u64 {
        self.peak_xy.1 as u64 * width as u64 + self.peak_xy.0 as u64
    }

    /// Merge `o` into `self` (`width` breaks peak ties by raster order).
    fn merge(&mut self, o: &Spot, width: usize) {
        self.n += o.n;
        self.sum += o.sum;
        self.sx += o.sx;
        self.sy += o.sy;
        self.sxx += o.sxx;
        self.sxy += o.sxy;
        self.syy += o.syy;
        self.bbox[0] = self.bbox[0].min(o.bbox[0]);
        self.bbox[1] = self.bbox[1].max(o.bbox[1]);
        self.bbox[2] = self.bbox[2].min(o.bbox[2]);
        self.bbox[3] = self.bbox[3].max(o.bbox[3]);
        if o.peak > self.peak
            || (o.peak == self.peak && o.peak_index(width) < self.peak_index(width))
        {
            self.peak = o.peak;
            self.peak_xy = o.peak_xy;
        }
        self.first = self.first.min(o.first);
    }

    /// Value-weighted centroid `(x, y)` in pixel coordinates (pixel centres at `+0.5`).
    /// `None` when the summed value is not positive.
    pub fn centroid(&self) -> Option<(f64, f64)> {
        (self.sum > 0).then(|| {
            let s = self.sum as f64;
            (self.sx as f64 / s + 0.5, self.sy as f64 / s + 0.5)
        })
    }

    /// Value-weighted second central moments `(σx², σxy, σy²)`, in px².
    pub fn covariance(&self) -> Option<(f64, f64, f64)> {
        (self.sum > 0).then(|| {
            let s = self.sum as f64;
            let (mx, my) = (self.sx as f64 / s, self.sy as f64 / s);
            (
                self.sxx as f64 / s - mx * mx,
                self.sxy as f64 / s - mx * my,
                self.syy as f64 / s - my * my,
            )
        })
    }
}

/// Union-find over provisional labels, with each root's moments.
#[derive(Debug, Default)]
struct Sets {
    parent: Vec<u32>,
    spot: Vec<Spot>,
}

impl Sets {
    fn clear(&mut self) {
        self.parent.clear();
        self.spot.clear();
    }

    fn add(&mut self, s: Spot) -> u32 {
        let id = self.parent.len() as u32;
        self.parent.push(id);
        self.spot.push(s);
        id
    }

    fn find(&mut self, mut a: u32) -> u32 {
        while self.parent[a as usize] != a {
            let p = self.parent[a as usize];
            self.parent[a as usize] = self.parent[p as usize];
            a = p;
        }
        a
    }

    /// Join the sets of `a` and `b`; returns the root.
    fn join(&mut self, a: u32, b: u32, width: usize) -> u32 {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra == rb {
            return ra;
        }
        let (keep, gone) = if ra < rb { (ra, rb) } else { (rb, ra) };
        self.parent[gone as usize] = keep;
        let g = self.spot[gone as usize];
        self.spot[keep as usize].merge(&g, width);
        keep
    }

    /// The roots' spots, ordered by first pixel.
    fn into_spots(mut self) -> Vec<Spot> {
        let mut out = Vec::new();
        for i in 0..self.parent.len() as u32 {
            if self.find(i) == i {
                out.push(self.spot[i as usize]);
            }
        }
        out.sort_unstable_by_key(|s| s.first);
        out
    }
}

/// Label the strong pixels of a `width`-wide image (the staged reference). `values`
/// are the dxtbx values.
pub fn label_image(strong: &[bool], values: &[i32], width: usize) -> Vec<Spot> {
    assert_eq!(strong.len(), values.len());
    let mut sets = Sets::default();
    // Provisional label of each pixel in the previous and current row (u32::MAX = none).
    let mut above = vec![u32::MAX; width];
    for (y, (srow, vrow)) in strong.chunks(width).zip(values.chunks(width)).enumerate() {
        let mut left = u32::MAX;
        for x in 0..width {
            if !srow[x] {
                above[x] = u32::MAX;
                left = u32::MAX;
                continue;
            }
            let mut id = sets.add(Spot::new(x as u32, y as u32, vrow[x], width));
            if left != u32::MAX {
                id = sets.join(id, left, width);
            }
            if above[x] != u32::MAX {
                id = sets.join(id, above[x], width);
            }
            above[x] = id;
            left = id;
        }
    }
    sets.into_spots()
}

/// Label one image's strong pixels given as a list `(x, y, z, value)` in raster order
/// (`z` is ignored), as the fused DIALS thresholds return them
/// ([`crate::cpu::dispersion::dispersion`]). Visits only the listed pixels, so it costs
/// nothing for the weak ones. Gives the same spots as [`label_image`].
pub fn label_pixel_list(pixels: &[(u32, u32, u32, i32)], width: usize) -> Vec<Spot> {
    let mut sets = Sets::default();
    // The previous row's pixels (when it is the row directly above), the current row's
    // start, and a cursor into the previous row that only moves forward.
    let (mut above, mut row_start, mut row_y, mut j) = (0..0, 0, u32::MAX, 0);
    for (i, &(x, y, _, v)) in pixels.iter().enumerate() {
        if y != row_y {
            debug_assert!(row_y == u32::MAX || y > row_y, "pixels not in raster order");
            above = if row_y != u32::MAX && row_y + 1 == y {
                row_start..i
            } else {
                i..i
            };
            j = above.start;
            (row_start, row_y) = (i, y);
        } else {
            debug_assert!(x > pixels[i - 1].0, "pixels not in raster order");
        }
        let mut id = sets.add(Spot::new(x, y, v, width));
        if i > row_start && pixels[i - 1].0 + 1 == x {
            id = sets.join(id, (i - 1) as u32, width);
        }
        while j < above.end && pixels[j].0 < x {
            j += 1;
        }
        if j < above.end && pixels[j].0 == x {
            sets.join(id, j as u32, width);
        }
    }
    sets.into_spots()
}

/// Labels an image row by row (for band-streaming kernels): feed each row's strong
/// flags and values in order, then [`RowLabeller::finish`]. Gives the same spots as
/// [`label_image`].
#[derive(Debug, Default)]
pub struct RowLabeller {
    width: usize,
    y: u32,
    above: Vec<u32>,
    /// The previous row's strong flags ([`RowLabeller::push_row_flags`]).
    prev: Vec<u8>,
    sets: Sets,
}

impl RowLabeller {
    pub fn new(width: usize) -> RowLabeller {
        let mut l = RowLabeller::default();
        l.reset(width);
        l
    }

    /// Start a new image, reusing allocations.
    pub fn reset(&mut self, width: usize) {
        self.width = width;
        self.y = 0;
        self.above.clear();
        self.above.resize(width, u32::MAX);
        self.prev.clear();
        self.prev.resize(width, 0);
        self.sets.clear();
    }

    /// Add the next row. `strong[x]` marks strong pixels; `value(x)` is the dxtbx value
    /// of pixel `x` (only called for strong pixels).
    pub fn push_row(&mut self, strong: &[bool], value: impl Fn(usize) -> i32) {
        let width = self.width;
        debug_assert_eq!(strong.len(), width);
        let mut left = u32::MAX;
        for (x, &s) in strong.iter().enumerate() {
            if !s {
                self.above[x] = u32::MAX;
                left = u32::MAX;
                continue;
            }
            let mut id = self.sets.add(Spot::new(x as u32, self.y, value(x), width));
            if left != u32::MAX {
                id = self.sets.join(id, left, width);
            }
            if self.above[x] != u32::MAX {
                id = self.sets.join(id, self.above[x], width);
            }
            self.above[x] = id;
            left = id;
        }
        self.y += 1;
    }

    /// As [`RowLabeller::push_row`], with strong flags as bytes (non-zero = strong).
    /// Only strong pixels are visited: runs of 8 weak pixels are skipped at once. Do not
    /// mix with [`RowLabeller::push_row`] within an image.
    pub fn push_row_flags(&mut self, strong: &[u8], value: impl Fn(usize) -> i32) {
        let width = self.width;
        debug_assert_eq!(strong.len(), width);
        let y = self.y;
        let mut x = 0;
        while x < width {
            if x + 8 <= width {
                let word = u64::from_ne_bytes(strong[x..x + 8].try_into().expect("8 bytes"));
                if word == 0 {
                    x += 8;
                    continue;
                }
            }
            if strong[x] != 0 {
                let mut id = self.sets.add(Spot::new(x as u32, y, value(x), width));
                if x > 0 && strong[x - 1] != 0 {
                    id = self.sets.join(id, self.above[x - 1], width);
                }
                if self.prev[x] != 0 {
                    id = self.sets.join(id, self.above[x], width);
                }
                // `above[x]` now holds this row's label; the previous row's is no
                // longer needed (only `x + 1 …` are read later in this row).
                self.above[x] = id;
            }
            x += 1;
        }
        self.prev.copy_from_slice(strong);
        self.y += 1;
    }

    /// The spots of the image, ordered by first pixel.
    pub fn finish(&mut self) -> Vec<Spot> {
        std::mem::take(&mut self.sets).into_spots()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_connected() {
        // Two diagonal pixels are separate spots; an L shape is one.
        #[rustfmt::skip]
        let strong = [
            true,  false, false, false,
            false, true,  false, true,
            false, false, true,  true,
        ];
        let values: Vec<i32> = (1..=12).collect();
        let spots = label_image(&strong, &values, 4);
        assert_eq!(spots.len(), 3);
        assert_eq!(spots[0].n, 1);
        assert_eq!(spots[1].n, 1);
        assert_eq!(spots[2].n, 3);
        assert_eq!(spots[2].bbox, [2, 4, 1, 3]);
        assert_eq!(spots[2].sum, 8 + 11 + 12);
        assert_eq!(spots[2].peak_xy, (3, 2));
        assert_eq!(spots[2].first, 7);
    }

    #[test]
    fn u_shape_merges_late() {
        // The two arms join only on the last row; the peak tie goes to raster order.
        #[rustfmt::skip]
        let strong = [
            true, false, true,
            true, false, true,
            true, true,  true,
        ];
        let values = [5, 0, 5, 1, 0, 1, 1, 1, 1];
        let spots = label_image(&strong, &values, 3);
        assert_eq!(spots.len(), 1);
        assert_eq!(spots[0].n, 7);
        assert_eq!(spots[0].peak_xy, (0, 0));
        assert_eq!(spots[0].centroid().unwrap().0, 1.5);
    }

    #[test]
    fn row_labeller_matches() {
        let (w, h) = (37, 23);
        let mut s = 99u64;
        let mut rnd = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) as u32
        };
        let strong: Vec<bool> = (0..w * h).map(|_| rnd() % 3 == 0).collect();
        let values: Vec<i32> = (0..w * h).map(|_| (rnd() % 7) as i32).collect();
        let want = label_image(&strong, &values, w);
        let mut l = RowLabeller::new(w);
        for y in 0..h {
            let r = y * w..(y + 1) * w;
            l.push_row(&strong[r.clone()], |x| values[r.start + x]);
        }
        assert_eq!(l.finish(), want);
        assert!(want.len() > 20);
        let mut l = RowLabeller::new(w);
        for y in 0..h {
            let r = y * w..(y + 1) * w;
            let flags: Vec<u8> = strong[r.clone()].iter().map(|&b| u8::from(b)).collect();
            l.push_row_flags(&flags, |x| values[r.start + x]);
        }
        assert_eq!(l.finish(), want);
    }

    #[test]
    fn pixel_list_matches() {
        let (w, h) = (37, 23);
        let mut s = 7u64;
        let mut rnd = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) as u32
        };
        // Dense, sparse, and with empty rows (a row's pixels must not join the row two
        // above).
        for density in [2, 3, 9] {
            let strong: Vec<bool> = (0..w * h)
                .map(|i| (i / w) % 5 != 2 && rnd() % density == 0)
                .collect();
            let values: Vec<i32> = (0..w * h).map(|_| (rnd() % 7) as i32).collect();
            let want = label_image(&strong, &values, w);
            let list: Vec<_> = (0..w * h)
                .filter(|&i| strong[i])
                .map(|i| ((i % w) as u32, (i / w) as u32, 4, values[i]))
                .collect();
            assert_eq!(label_pixel_list(&list, w), want, "density 1/{density}");
        }
        assert!(label_pixel_list(&[], w).is_empty());
    }
}
