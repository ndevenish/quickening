//! Frame-ordered extraction for rotation shoeboxes. One open box holds
//! corrected counts and mask codes until its last image has been consumed.
use crate::rotation_ledger::{Hold, Ledger};
use crate::shoebox::{self, BACKGROUND, BACKGROUND_USED, FOREGROUND, PanelImage, VALID};
use quicken_reflection::table::Shoebox;
use std::sync::Arc;

#[derive(Debug)]
pub struct OpenBox {
    bbox: [i32; 6],
    next: i32,
    stride: usize,
    data: Vec<f32>,
    mask: Vec<u8>,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Counts {
    pub valid: usize,
    pub foreground: usize,
    pub background: usize,
    pub background_used: usize,
    pub invalid_foreground: usize,
    pub invalid_background: usize,
}

#[derive(Debug)]
pub struct Measurement {
    pub pixels: Shoebox,
    pub counts: Counts,
    pub overloaded: bool,
    pub dont_integrate: bool,
    pub background_ok: bool,
    pub sum: shoebox::Summed,
    pub centroid: shoebox::Centroid,
}

impl OpenBox {
    fn layout(bbox: [i32; 6]) -> Result<(usize, usize, usize, usize), String> {
        let [x, x1, y, y1, z, z1] = bbox.map(i64::from);
        if [x1 - x, y1 - y, z1 - z]
            .iter()
            .any(|&n| !(1..=i64::from(i32::MAX)).contains(&n))
        {
            return Err("invalid shoebox dimensions".into());
        }
        let (width, height, depth) = ((x1 - x) as usize, (y1 - y) as usize, (z1 - z) as usize);
        let stride = width.next_multiple_of(16);
        let len = stride
            .checked_mul(height)
            .and_then(|n| n.checked_mul(depth))
            .ok_or("shoebox allocation overflow")?;
        if len > isize::MAX as usize / size_of::<f32>() {
            return Err("shoebox allocation overflow".into());
        }
        Ok((width, height, stride, len))
    }

    pub fn new(bbox: [i32; 6], plane: &[u8]) -> Result<Self, String> {
        let (width, height, stride, len) = Self::layout(bbox)?;
        if plane.len() != width * height {
            return Err("wrong mask plane dimensions".into());
        }
        let mut mask = vec![0; len];
        for (dst, src) in mask
            .chunks_exact_mut(stride)
            .zip(plane.chunks_exact(width).cycle())
        {
            dst[..width].copy_from_slice(src);
        }
        Ok(Self {
            bbox,
            next: bbox[4],
            stride,
            data: vec![0.; len],
            mask,
        })
    }

    /// Copy only in-panel columns. Off-panel pixels retain their geometric
    /// mask but never acquire the Valid bit. Padding stays zero.
    pub fn push(&mut self, frame: i32, image: &dyn PanelImage) -> Result<(), String> {
        let [x0, x1, y0, y1, z0, z1] = self.bbox;
        if frame != self.next || frame >= z1 {
            return Err(format!("unexpected frame {frame} for box {:?}", self.bbox));
        }
        let (width, height) = image.size();
        let offset = (frame - z0) as usize * (y1 - y0) as usize * self.stride;
        for y in y0.max(0)..y1.min(height as i32) {
            let row = offset + (y - y0) as usize * self.stride;
            for x in x0.max(0)..x1.min(width as i32) {
                let k = row + (x - x0) as usize;
                let (value, valid) = image.pixel(y as usize * width + x as usize);
                self.data[k] = value;
                self.mask[k] |= u8::from(valid) * VALID;
            }
        }
        self.next += 1;
        Ok(())
    }

    pub fn finish(mut self, trusted_max: f64) -> Result<Measurement, String> {
        if self.next != self.bbox[5] {
            return Err("incomplete rotation shoebox".into());
        }
        // Compact in place for the shared GLM and summation routines.
        let width = (self.bbox[1] - self.bbox[0]) as usize;
        let rows = self.data.len() / self.stride;
        if self.stride != width {
            for r in 1..rows {
                let range = r * self.stride..r * self.stride + width;
                self.data.copy_within(range.clone(), r * width);
                self.mask.copy_within(range, r * width);
            }
            self.data.truncate(rows * width);
            self.mask.truncate(rows * width);
        }
        let mut pixels = Shoebox {
            panel: 0,
            bbox: self.bbox,
            background: vec![0.; rows * width],
            data: self.data,
            mask: self.mask,
        };
        let overloaded = shoebox::check_overload(&mut pixels, trusted_max);
        let background_ok = shoebox::glm_background(&mut pixels, 1.345, 100, 10).is_ok();
        let mut counts = Counts::default();
        for &code in &pixels.mask {
            let valid = code & VALID != 0;
            counts.valid += usize::from(valid);
            counts.background_used += usize::from(code & BACKGROUND_USED != 0);
            match (code & (BACKGROUND | FOREGROUND), valid) {
                (FOREGROUND, true) => counts.foreground += 1,
                (FOREGROUND, false) => counts.invalid_foreground += 1,
                (BACKGROUND, true) => counts.background += 1,
                (BACKGROUND, false) => counts.invalid_background += 1,
                _ => {}
            }
        }
        let dont_integrate = !background_ok
            || counts.foreground == 0
            || counts.foreground < 3 * counts.invalid_foreground;
        let centroid = shoebox::centroid(&pixels);
        let sum = shoebox::summation(&pixels);
        Ok(Measurement {
            pixels,
            counts,
            overloaded,
            dont_integrate,
            background_ok,
            sum,
            centroid,
        })
    }
}

/// Plane bytes of completed boxes measured together. Their scratch
/// (background and centroid) is at most this much again.
pub const MEASURE_BYTES: usize = 256 << 20;

/// Open boxes charge their data and mask planes to [`Hold::Planes`] of a
/// shared budget. The caller reserves space separately for frame decode,
/// metadata and one measurement batch, including its background and
/// centroid scratch.
#[derive(Debug)]
pub struct Window<T> {
    active: std::collections::VecDeque<(T, OpenBox)>,
    budget: Arc<Ledger>,
}

/// Plane bytes an open box with `bbox` charges.
pub fn plane_bytes(bbox: [i32; 6]) -> Result<usize, String> {
    let (_, _, _, len) = OpenBox::layout(bbox)?;
    len.checked_mul(5)
        .ok_or_else(|| "shoebox byte count overflow".into())
}

impl<T> Window<T> {
    pub fn new(budget: Arc<Ledger>) -> Self {
        Self {
            active: Default::default(),
            budget,
        }
    }

    pub fn budget(&self) -> &Ledger {
        &self.budget
    }

    pub fn is_empty(&self) -> bool {
        self.active.is_empty()
    }

    /// Add starts in prediction order immediately before pushing a frame.
    pub fn start(&mut self, key: T, bbox: [i32; 6], plane: &[u8]) -> Result<(), String> {
        let needed = plane_bytes(bbox)?;
        let b = OpenBox::new(bbox, plane)?;
        self.budget.charge(Hold::Planes, needed)?;
        self.active.push_back((key, b));
        Ok(())
    }

    /// Copy one frame into every open box, then measure the boxes it
    /// completes and apply `work` to each measurement on the current rayon
    /// pool. Results are emitted in insertion order, whatever the thread
    /// count. A wrong frame leaves the window untouched.
    /// Completed boxes are measured in batches of at most [`MEASURE_BYTES`]
    /// of planes (or one larger box), so measurement scratch stays bounded
    /// even when most boxes end on the same frame.
    pub fn push<R>(
        &mut self,
        frame: i32,
        image: &dyn PanelImage,
        trusted_max: f64,
        work: impl Fn(&T, Measurement) -> R + Sync,
        mut emit: impl FnMut(T, R) -> Result<(), String>,
    ) -> Result<(), String>
    where
        T: Send,
        R: Send,
    {
        use rayon::prelude::*;
        if self.active.iter().any(|(_, b)| b.next != frame) {
            return Err(format!("unexpected frame {frame} in rotation window"));
        }
        self.active
            .par_iter_mut()
            .try_for_each(|(_, b)| b.push(frame, image))?;
        let mut done = Vec::new();
        for _ in 0..self.active.len() {
            let entry = self.active.pop_front().unwrap();
            if entry.1.next == entry.1.bbox[5] {
                done.push(entry);
            } else {
                self.active.push_back(entry);
            }
        }
        let mut done = done.into_iter().peekable();
        while done.peek().is_some() {
            // At least one box, then up to MEASURE_BYTES of planes.
            let mut batch = Vec::new();
            let mut bytes = 0;
            while let Some((_, b)) = done.peek() {
                let size = b.data.len() * 5;
                if !batch.is_empty() && bytes + size > MEASURE_BYTES {
                    break;
                }
                bytes += size;
                batch.push(done.next().unwrap());
            }
            // Largest first, so no big box is left to run alone at the end.
            let mut order: Vec<usize> = (0..batch.len()).collect();
            order.sort_by_key(|&i| std::cmp::Reverse(batch[i].1.data.len()));
            let mut slots: Vec<_> = batch.into_iter().map(Some).collect();
            let jobs: Vec<_> = order
                .iter()
                .map(|&i| (i, slots[i].take().unwrap()))
                .collect();
            let mut measured: Vec<_> = jobs
                .into_par_iter()
                .with_max_len(1)
                .map(|(i, (key, b))| {
                    let bytes = b.data.len() * 5;
                    let result = b.finish(trusted_max).map(|m| {
                        let r = work(&key, m);
                        (key, r, bytes)
                    });
                    (i, result)
                })
                .collect();
            measured.sort_unstable_by_key(|(i, _)| *i);
            for (_, result) in measured {
                let (key, m, bytes) = result?;
                self.budget.release(Hold::Planes, bytes);
                emit(key, m)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use shoebox::VecImage;

    #[test]
    fn release_planes_on_last_frame() {
        let budget = Arc::new(Ledger::new(3 * 16 * 5));
        let mut queue = Window::new(budget.clone());
        let plane = [BACKGROUND; 15];
        let short = [0, 15, 0, 1, 0, 1];
        queue.start(1, [0, 15, 0, 1, 0, 2], &plane).unwrap();
        queue.start(2, short, &plane).unwrap();
        assert!(queue.start(3, short, &plane).is_err());
        let mut order = vec![];
        let mut record = |key, _| {
            order.push(key);
            Ok(())
        };
        let measure = |_: &i32, m: Measurement| m;
        assert!(queue.push(1, &image(), 100., measure, &mut record).is_err());
        queue.push(0, &image(), 100., measure, &mut record).unwrap();
        queue.start(3, [0, 15, 0, 1, 1, 2], &plane).unwrap();
        queue.push(1, &image(), 100., measure, record).unwrap();
        assert_eq!(order, [2, 1, 3]);
        assert!(queue.is_empty());
        assert_eq!(budget.available(), 240);
        assert_eq!(budget.peak(Hold::Planes), 3 * 16 * 5);
        assert_eq!(budget.used(Hold::Planes), 0);
    }

    fn image() -> VecImage {
        VecImage {
            width: 15,
            height: 1,
            data: vec![2.; 15],
            valid: vec![true; 15],
        }
    }

    #[test]
    fn clipped_foreground_at_threshold() {
        let mut plane = [BACKGROUND; 16];
        plane[..4].fill(FOREGROUND);
        let mut img = image();
        img.valid[4] = false;
        for overload in [false, true] {
            if overload {
                img.data[0] = 101.;
            }
            let mut b = OpenBox::new([-1, 15, 0, 1, 5, 6], &plane).unwrap();
            b.push(5, &img).unwrap();
            let m = b.finish(100.).unwrap();
            assert!(m.background_ok);
            assert_eq!(m.overloaded, overload);
            assert_eq!(m.dont_integrate, overload);
            assert_eq!(m.counts.invalid_background, 1);
            assert_eq!(m.counts.invalid_foreground, 1 + usize::from(overload));
        }
    }

    #[test]
    fn require_contiguous_frames_and_weight_z() {
        let mut plane = [BACKGROUND; 15];
        plane[0] = FOREGROUND;
        let mut img = image();
        let mut b = OpenBox::new([0, 15, 0, 1, 3, 5], &plane).unwrap();
        assert!(b.push(4, &img).is_err());
        img.data[0] = 12.;
        b.push(3, &img).unwrap();
        assert!(b.push(3, &img).is_err());
        img.data[0] = 32.;
        b.push(4, &img).unwrap();
        let m = b.finish(100.).unwrap();
        // The robust Poisson estimate includes a bias correction.
        let bg = f64::from(m.pixels.background[0]);
        let expected = 3.5 + (32. - bg) / (44. - 2. * bg);
        assert!((m.centroid.px[2] - expected).abs() < 1e-5);
        assert_eq!(m.pixels.data.len(), 30);
        assert!(
            OpenBox::new([0, 15, 0, 1, 3, 5], &plane)
                .unwrap()
                .finish(100.)
                .is_err()
        );
    }
}
