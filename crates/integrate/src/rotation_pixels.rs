//! Frame-ordered extraction for rotation shoeboxes. One open box holds
//! corrected counts and mask codes until its last image has been consumed.
use crate::shoebox::{self, BACKGROUND, BACKGROUND_USED, FOREGROUND, PanelImage, VALID};
use quicken_reflection::table::Shoebox;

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
    pub fn new(bbox: [i32; 6], plane: &[u8]) -> Result<Self, String> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use shoebox::VecImage;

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
