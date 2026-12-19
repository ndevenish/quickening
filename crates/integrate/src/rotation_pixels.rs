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

impl Counts {
    /// Count mask codes. Branch-free u32 lanes, so it vectorises; the
    /// background and foreground bits are exclusive classes only when one is
    /// set alone.
    pub fn of(mask: &[u8]) -> Self {
        let mut c = Counts::default();
        // Chunks keep the u32 lanes from overflowing.
        for chunk in mask.chunks(1 << 24) {
            let [
                mut valid,
                mut used,
                mut fg,
                mut fg_valid,
                mut bg,
                mut bg_valid,
            ] = [0u32; 6];
            for &code in chunk {
                let code = u32::from(code);
                let v = code & u32::from(VALID);
                let class = code & u32::from(BACKGROUND | FOREGROUND);
                let is_fg = u32::from(class == u32::from(FOREGROUND));
                let is_bg = u32::from(class == u32::from(BACKGROUND));
                valid += v;
                used += (code >> BACKGROUND_USED.trailing_zeros()) & 1;
                fg += is_fg;
                fg_valid += is_fg & v;
                bg += is_bg;
                bg_valid += is_bg & v;
            }
            c.valid += valid as usize;
            c.background_used += used as usize;
            c.foreground += fg_valid as usize;
            c.invalid_foreground += (fg - fg_valid) as usize;
            c.background += bg_valid as usize;
            c.invalid_background += (bg - bg_valid) as usize;
        }
        c
    }
}

#[derive(Debug)]
pub struct Measurement {
    pub pixels: Shoebox,
    pub counts: Counts,
    pub overloaded: bool,
    pub dont_integrate: bool,
    pub background_ok: bool,
    pub background: shoebox::BackgroundStats,
    pub sum: shoebox::Summed,
    pub centroid: shoebox::Centroid,
}

impl OpenBox {
    fn layout(bbox: [i32; 6]) -> Result<(usize, usize, usize), String> {
        let [x, x1, y, y1, z, z1] = bbox.map(i64::from);
        if [x1 - x, y1 - y, z1 - z]
            .iter()
            .any(|&n| !(1..=i64::from(i32::MAX)).contains(&n))
        {
            return Err("invalid shoebox dimensions".into());
        }
        let (width, height, depth) = ((x1 - x) as usize, (y1 - y) as usize, (z1 - z) as usize);
        let len = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(depth))
            .ok_or("shoebox allocation overflow")?;
        if len > isize::MAX as usize / size_of::<f32>() {
            return Err("shoebox allocation overflow".into());
        }
        Ok((width, height, len))
    }

    pub fn new(bbox: [i32; 6], plane: &[u8]) -> Result<Self, String> {
        Self::from_plane(bbox, plane.to_vec())
    }

    fn from_plane(bbox: [i32; 6], plane: Vec<u8>) -> Result<Self, String> {
        let (width, height, _) = Self::layout(bbox)?;
        if plane.len() != width * height {
            return Err("wrong mask plane dimensions".into());
        }
        // Admission is serial to preserve ledger and eviction order. Keep
        // just the geometric plane until the parallel first push, when
        // each worker allocates and first-touches its own volume.
        Ok(Self {
            bbox,
            next: bbox[4],
            data: Vec::new(),
            mask: plane,
        })
    }

    /// Copy only in-panel columns. Off-panel pixels retain their geometric
    /// mask but never acquire the Valid bit.
    /// Generic so a concrete image's `pixel` inlines into the row loop.
    pub fn push<I: PanelImage + ?Sized>(&mut self, frame: i32, image: &I) -> Result<(), String> {
        self.visit_rows(frame, image.size(), |start, data, mask| {
            image.row(start, data, mask)
        })
    }

    /// Hand out disjoint in-panel row slices with their detector offsets.
    /// A block decoder can retain the slices until its parallel scatter ends.
    pub fn visit_rows<'a>(
        &'a mut self,
        frame: i32,
        (width, height): (usize, usize),
        mut visit: impl FnMut(usize, &'a mut [f32], &'a mut [u8]),
    ) -> Result<(), String> {
        let [x0, x1, y0, y1, z0, z1] = self.bbox;
        if frame != self.next || frame >= z1 {
            return Err(format!("unexpected frame {frame} for box {:?}", self.bbox));
        }
        // Use the packed layout required by measurement from the start.
        // Truncating padded rows would retain their capacity while waiting
        // for a profile, beyond the bytes charged for the packed pixels.
        let stride = (x1 - x0) as usize;
        if frame == z0 {
            self.mask = self.mask.repeat((z1 - z0) as usize);
            self.data = vec![0.; self.mask.len()];
        }
        let left = x0.max(0);
        let right = x1.min(width as i32);
        let top = y0.max(0);
        let bottom = y1.min(height as i32);
        if left < right && top < bottom {
            let offset = (frame - z0) as usize * (y1 - y0) as usize * stride;
            let rows =
                offset + (top - y0) as usize * stride..offset + (bottom - y0) as usize * stride;
            let cols = (left - x0) as usize..(right - x0) as usize;
            let data = self.data[rows.clone()].chunks_exact_mut(stride);
            let masks = self.mask[rows].chunks_exact_mut(stride);
            for (y, (d, m)) in (top..bottom).zip(data.zip(masks)) {
                visit(
                    y as usize * width + left as usize,
                    &mut d[cols.clone()],
                    &mut m[cols.clone()],
                );
            }
        }
        self.next += 1;
        Ok(())
    }

    pub fn finish(self, finish: Finish) -> Result<Measurement, String> {
        if self.next != self.bbox[5] {
            return Err("incomplete rotation shoebox".into());
        }
        let mut pixels = Shoebox {
            panel: 0,
            bbox: self.bbox,
            background: vec![0.; self.data.len()],
            data: self.data,
            mask: self.mask,
        };
        let overloaded = shoebox::check_overload(&mut pixels, finish.trusted_max);
        let (background_ok, background) = finish.background.apply(&mut pixels);
        let counts = Counts::of(&pixels.mask);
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
            background,
            sum,
            centroid,
        })
    }
}

/// How completed boxes are measured.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Finish {
    /// Pixels above this are overloaded.
    pub trusted_max: f64,
    pub background: shoebox::RotationBackground,
}

impl Finish {
    /// GLM background, for tests.
    pub fn glm(trusted_max: f64) -> Self {
        Self {
            trusted_max,
            background: shoebox::RotationBackground::Glm,
        }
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
    active: Vec<(T, OpenBox)>,
    budget: Arc<Ledger>,
    batch_bytes: usize,
    /// Wall time spent in each stage of [`Window::push_with`].
    pub timing: WindowTiming,
}

/// Wall time per stage of pushing frames, for the pass summary.
#[derive(Debug, Default, Clone, Copy)]
pub struct WindowTiming {
    /// Copying frames into open boxes.
    pub copy: std::time::Duration,
    /// Measuring completed boxes and the caller's per-box work, in parallel.
    pub measure: std::time::Duration,
    /// The caller's serial handling of each result.
    pub emit: std::time::Duration,
    /// Thread time inside measurement jobs, summed over threads.
    pub measure_busy: std::time::Duration,
}

/// Plane bytes an open box with `bbox` charges.
pub fn plane_bytes(bbox: [i32; 6]) -> Result<usize, String> {
    let (_, _, len) = OpenBox::layout(bbox)?;
    len.checked_mul(5)
        .ok_or_else(|| "shoebox byte count overflow".into())
}

impl<T> Window<T> {
    pub fn new(budget: Arc<Ledger>) -> Self {
        Self {
            active: Default::default(),
            budget,
            batch_bytes: MEASURE_BYTES,
            timing: WindowTiming::default(),
        }
    }

    /// Limit the planes measured together. One larger box runs alone.
    pub fn with_batch_limit(mut self, bytes: usize) -> Self {
        self.batch_bytes = bytes.min(MEASURE_BYTES);
        self
    }

    pub fn budget(&self) -> &Ledger {
        &self.budget
    }

    pub fn is_empty(&self) -> bool {
        self.active.is_empty()
    }

    /// Add starts in prediction order immediately before pushing a frame.
    pub fn start(&mut self, key: T, bbox: [i32; 6], plane: &[u8]) -> Result<(), String> {
        self.start_owned(key, bbox, plane.to_vec())
    }

    /// Take the predicted plane directly when the caller no longer needs it.
    pub fn start_owned(&mut self, key: T, bbox: [i32; 6], plane: Vec<u8>) -> Result<(), String> {
        let needed = plane_bytes(bbox)?;
        let b = OpenBox::from_plane(bbox, plane)?;
        self.budget.charge(Hold::Planes, needed)?;
        self.active.push((key, b));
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
        finish: Finish,
        work: impl Fn(&T, Measurement) -> R + Sync,
        emit: impl FnMut(T, R) -> Result<(), String>,
    ) -> Result<(), String>
    where
        T: Send,
        R: Send,
    {
        self.push_with(
            frame,
            |active| {
                use rayon::prelude::*;
                active
                    .par_iter_mut()
                    .try_for_each(|(_, b)| b.push(frame, image))
            },
            finish,
            work,
            emit,
        )
    }

    /// As `push`, with a frame-wide copy operation for block decoders.
    pub fn push_with<R>(
        &mut self,
        frame: i32,
        copy: impl FnOnce(&mut [(T, OpenBox)]) -> Result<(), String>,
        finish: Finish,
        work: impl Fn(&T, Measurement) -> R + Sync,
        mut emit: impl FnMut(T, R) -> Result<(), String>,
    ) -> Result<(), String>
    where
        T: Send,
        R: Send,
    {
        self.copy_frame(frame, copy)?;
        while let Some(batch) = self.measure_batch(finish, &work, self.batch_bytes) {
            let start = std::time::Instant::now();
            for result in batch {
                let (key, m, bytes) = result?;
                self.budget.release(Hold::Planes, bytes);
                emit(key, m)?;
            }
            self.timing.emit += start.elapsed();
        }
        Ok(())
    }

    /// Copy `frame` into the open boxes and measure every box it completes,
    /// in opening order, without emitting. Each result keeps its planes'
    /// bytes charged; release them with [`Window::release`] when the caller
    /// takes the result.
    pub fn measure_frame<R>(
        &mut self,
        frame: i32,
        copy: impl FnOnce(&mut [(T, OpenBox)]) -> Result<(), String>,
        finish: Finish,
        work: impl Fn(&T, Measurement) -> R + Sync,
    ) -> Result<Vec<(T, R, usize)>, String>
    where
        T: Send,
        R: Send,
    {
        self.copy_frame(frame, copy)?;
        self.measure_batch(finish, &work, usize::MAX)
            .unwrap_or_default()
            .into_iter()
            .collect()
    }

    /// Release the plane bytes of a result from [`Window::measure_frame`].
    pub fn release(&self, bytes: usize) {
        self.budget.release(Hold::Planes, bytes);
    }

    fn copy_frame(
        &mut self,
        frame: i32,
        copy: impl FnOnce(&mut [(T, OpenBox)]) -> Result<(), String>,
    ) -> Result<(), String> {
        if self.active.iter().any(|(_, b)| b.next != frame) {
            return Err(format!("unexpected frame {frame} in rotation window"));
        }
        let start = std::time::Instant::now();
        copy(&mut self.active)?;
        self.timing.copy += start.elapsed();
        Ok(())
    }

    /// Measure the next batch of completed boxes, in opening order: at
    /// least one box, then up to `limit` plane bytes. None when no box is
    /// complete.
    #[allow(clippy::type_complexity)]
    fn measure_batch<R>(
        &mut self,
        finish: Finish,
        work: &(impl Fn(&T, Measurement) -> R + Sync),
        limit: usize,
    ) -> Option<Vec<Result<(T, R, usize), String>>>
    where
        T: Send,
        R: Send,
    {
        use rayon::prelude::*;
        // Extract in opening order without rotating the whole window.
        let mut done = self
            .active
            .extract_if(.., |(_, b)| b.next == b.bbox[5])
            .peekable();
        done.peek()?;
        let mut batch = Vec::new();
        let mut bytes = 0usize;
        while let Some((_, b)) = done.peek() {
            let size = b.data.len() * 5;
            if !batch.is_empty() && bytes.saturating_add(size) > limit {
                break;
            }
            bytes += size;
            batch.push(done.next().unwrap());
        }
        // Boxes past the limit stay open for the next batch.
        let rest: Vec<_> = done.collect();
        self.active.splice(0..0, rest);
        // Largest first, so no big box is left to run alone at the end.
        let mut order: Vec<usize> = (0..batch.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(batch[i].1.data.len()));
        // Give each job its original output slot. Sorting the large
        // measured results back into opening order was serial work.
        let mut measured: Vec<_> = (0..batch.len()).map(|_| None).collect();
        let mut slots: Vec<_> = batch.into_iter().zip(&mut measured).map(Some).collect();
        let jobs: Vec<_> = order
            .into_iter()
            .map(|i| slots[i].take().unwrap())
            .collect();
        let start = std::time::Instant::now();
        let busy = std::sync::atomic::AtomicU64::new(0);
        jobs.into_par_iter()
            .with_max_len(1)
            .for_each(|((key, b), slot)| {
                let t = std::time::Instant::now();
                let bytes = b.data.len() * 5;
                *slot = Some(b.finish(finish).map(|m| {
                    let r = work(&key, m);
                    (key, r, bytes)
                }));
                busy.fetch_add(
                    t.elapsed().as_nanos() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
            });
        self.timing.measure += start.elapsed();
        self.timing.measure_busy += std::time::Duration::from_nanos(busy.into_inner());
        Some(
            measured
                .into_iter()
                .map(|r| r.expect("one result per job"))
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_match_per_code_classification() {
        let mask: Vec<u8> = (0..20_000u32)
            .map(|i| (i.wrapping_mul(2654435761) >> 13) as u8 & 63)
            .collect();
        let mut want = Counts::default();
        for &code in &mask {
            let valid = code & VALID != 0;
            want.valid += usize::from(valid);
            want.background_used += usize::from(code & BACKGROUND_USED != 0);
            match (code & (BACKGROUND | FOREGROUND), valid) {
                (FOREGROUND, true) => want.foreground += 1,
                (FOREGROUND, false) => want.invalid_foreground += 1,
                (BACKGROUND, true) => want.background += 1,
                (BACKGROUND, false) => want.invalid_background += 1,
                _ => {}
            }
        }
        let got = Counts::of(&mask);
        assert_eq!(
            [
                got.valid,
                got.background_used,
                got.foreground,
                got.invalid_foreground,
                got.background,
                got.invalid_background
            ],
            [
                want.valid,
                want.background_used,
                want.foreground,
                want.invalid_foreground,
                want.background,
                want.invalid_background
            ]
        );
    }
    use shoebox::VecImage;

    #[test]
    fn release_planes_on_last_frame() {
        let budget = Arc::new(Ledger::new(3 * 15 * 5));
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
        assert!(
            queue
                .push(1, &image(), Finish::glm(100.), measure, &mut record)
                .is_err()
        );
        queue
            .push(0, &image(), Finish::glm(100.), measure, &mut record)
            .unwrap();
        queue.start(3, [0, 15, 0, 1, 1, 2], &plane).unwrap();
        queue
            .push(1, &image(), Finish::glm(100.), measure, record)
            .unwrap();
        assert_eq!(order, [2, 1, 3]);
        assert!(queue.is_empty());
        assert_eq!(budget.available(), 225);
        assert_eq!(budget.peak(Hold::Planes), 3 * 15 * 5);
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
    fn first_push_repeats_only_geometry_across_packed_planes() {
        let bbox = [0, 3, 0, 2, 4, 6];
        let plane = [
            FOREGROUND, BACKGROUND, BACKGROUND, BACKGROUND, FOREGROUND, BACKGROUND,
        ];
        let mut b = OpenBox::new(bbox, &plane).unwrap();
        assert_eq!(plane_bytes(bbox).unwrap(), 12 * 5);
        assert!(b.data.is_empty());
        let mut img = VecImage {
            width: 3,
            height: 2,
            data: vec![1.; 6],
            valid: vec![true; 6],
        };
        b.push(4, &img).unwrap();
        img.valid.fill(false);
        img.data.fill(2.);
        b.push(5, &img).unwrap();
        assert_eq!(&b.mask[..6], &plane.map(|code| code | VALID));
        assert_eq!(&b.mask[6..], &plane);
        assert_eq!(&b.data[..6], &[1.; 6]);
        assert_eq!(&b.data[6..], &[2.; 6]);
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
            let m = b.finish(Finish::glm(100.)).unwrap();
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
        let m = b.finish(Finish::glm(100.)).unwrap();
        // The robust Poisson estimate includes a bias correction.
        let bg = f64::from(m.pixels.background[0]);
        let expected = 3.5 + (32. - bg) / (44. - 2. * bg);
        assert!((m.centroid.px[2] - expected).abs() < 1e-5);
        assert_eq!(m.pixels.data.len(), 30);
        assert!(
            OpenBox::new([0, 15, 0, 1, 3, 5], &plane)
                .unwrap()
                .finish(Finish::glm(100.))
                .is_err()
        );
    }
}
