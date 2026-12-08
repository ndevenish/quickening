//! The background's fixed per-entry template (plan packet 10; parity record, held-out
//! test). The expected background of table entry i on frame k is c_i·(s_i·b_k + a_i),
//! with b_k the frame's radial level in i's bin: s = 1, a = 0 is the radial background.
//! Galileo's detector departs from radial by about 15 % per pixel, stably over the run,
//! so averaging frames (blank ones, to keep Bragg photons out) measures it.
//!
//! - **Multiplicative** (a = 0): s_i = (ΣK + m)/(Σc·b + m) over the frames where the
//!   entry is unmasked, m prior counts pulling noisy entries to 1, then scaled so each
//!   radial bin keeps Σc·s = Σc (b_k stays the bin's level).
//! - **Affine**: K/c regressed on b_k over the frames, per entry, so a part of the
//!   structure that does not follow the frame's level (an offset) is separate. The
//!   slope is pulled to the multiplicative ratio with a ridge of (2 % of the mean level)²,
//!   so frames of nearly equal level leave it multiplicative.

use std::path::Path;

use quicken_h5io::hdf5;
use rayon::prelude::*;

use crate::store::{FrameStore, SparseFrame, read_1d, write_1d};

/// How a template is fitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    Multiplicative,
    Affine,
}

impl std::str::FromStr for Form {
    type Err = String;
    fn from_str(s: &str) -> Result<Form, String> {
        match s {
            "multiplicative" => Ok(Form::Multiplicative),
            "affine" => Ok(Form::Affine),
            _ => Err(format!("unknown background form {s}")),
        }
    }
}

/// Per table entry: background per unit correction = `scale`·b_k + `offset`.
#[derive(Clone, Debug, PartialEq)]
pub struct Template {
    pub scale: Vec<f32>,
    pub offset: Vec<f32>,
}

/// Frames summed together before their sums join the total in order: the fit is then
/// the same for any thread count.
const CHUNK: usize = 64;

/// Per-entry sums over frames where the entry is unmasked: frames, Σb, Σb², ΣK, ΣK·b
/// (b the frame's radial level in the entry's bin).
struct Sums {
    n: Vec<f64>,
    b: Vec<f64>,
    bb: Vec<f64>,
    k: Vec<f64>,
    kb: Vec<f64>,
}

impl Sums {
    fn new(len: usize) -> Sums {
        let zero = || vec![0.; len];
        Sums {
            n: zero(),
            b: zero(),
            bb: zero(),
            k: zero(),
            kb: zero(),
        }
    }

    fn add(&mut self, other: &Sums) {
        for (a, b) in [
            (&mut self.n, &other.n),
            (&mut self.b, &other.b),
            (&mut self.bb, &other.bb),
            (&mut self.k, &other.k),
            (&mut self.kb, &other.kb),
        ] {
            a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
        }
    }

    fn frame(&mut self, store: &FrameStore, frame: &SparseFrame) {
        let bins = &store.bins;
        for b in 0..bins.len() {
            let level = frame.background[b];
            for i in bins.start[b] as usize..bins.start[b + 1] as usize {
                self.n[i] += 1.;
                self.b[i] += level;
                self.bb[i] += level * level;
            }
        }
        let level = |i: u32| frame.background[bins.bin_of(i)];
        let counts = frame.ones.iter().map(|&i| (i, 1)).chain(
            frame
                .multi
                .iter()
                .copied()
                .zip(frame.multi_count.iter().copied()),
        );
        for (i, count) in counts {
            if frame.masked.binary_search(&i).is_ok() {
                continue;
            }
            let count = f64::from(count);
            self.k[i as usize] += count;
            self.kb[i as usize] += count * level(i);
        }
        for &i in &frame.masked {
            let level = level(i);
            let i = i as usize;
            self.n[i] -= 1.;
            self.b[i] -= level;
            self.bb[i] -= level * level;
        }
    }

    fn measure(store: &FrameStore) -> Sums {
        let len = store.table.len();
        let mut total = Sums::new(len);
        let threads = rayon::current_num_threads().max(1);
        for group in store.frames.chunks(CHUNK * threads) {
            let parts: Vec<Sums> = group
                .par_chunks(CHUNK)
                .map(|chunk| {
                    let mut sums = Sums::new(len);
                    for frame in chunk {
                        sums.frame(store, frame);
                    }
                    sums
                })
                .collect();
            for part in &parts {
                total.add(part);
            }
        }
        total
    }
}

impl Template {
    /// Fit a template to `store`'s frames; `prior` is m, the multiplicative fit's prior
    /// counts.
    pub fn fit(store: &FrameStore, form: Form, prior: f64) -> Template {
        let sums = Sums::measure(store);
        let table = &store.table;
        let len = table.len();
        let mut scale = vec![1f32; len];
        let mut offset = vec![0f32; len];
        match form {
            Form::Multiplicative => {
                let bins = &store.bins;
                for b in 0..bins.len() {
                    let range = bins.start[b] as usize..bins.start[b + 1] as usize;
                    let raw: Vec<f64> = range
                        .clone()
                        .map(|i| (sums.k[i] + prior) / (table.correction[i] * sums.b[i] + prior))
                        .collect();
                    let sum_c: f64 = range.clone().map(|i| table.correction[i]).sum();
                    let sum_cs: f64 = range
                        .clone()
                        .zip(&raw)
                        .map(|(i, s)| table.correction[i] * s)
                        .sum();
                    let norm = if sum_cs > 0. { sum_c / sum_cs } else { 1. };
                    for (i, s) in range.zip(raw) {
                        scale[i] = (s * norm) as f32;
                    }
                }
            }
            Form::Affine => {
                for i in 0..len {
                    let n = sums.n[i];
                    let c = table.correction[i];
                    if n < 2. || c <= 0. || sums.b[i] <= 0. {
                        continue;
                    }
                    let mean_b = sums.b[i] / n;
                    let mean_y = sums.k[i] / c / n;
                    let var = (sums.bb[i] / n - mean_b * mean_b).max(0.);
                    let cov = sums.kb[i] / c / n - mean_b * mean_y;
                    let ratio = mean_y / mean_b;
                    let ridge = (0.02 * mean_b).powi(2);
                    let s = (cov + ridge * ratio) / (var + ridge);
                    scale[i] = s as f32;
                    offset[i] = (mean_y - s * mean_b) as f32;
                }
            }
        }
        Template { scale, offset }
    }

    /// Background per unit correction at entry `i`, for radial level `level`.
    pub fn level(&self, i: usize, level: f64) -> f64 {
        f64::from(self.scale[i]) * level + f64::from(self.offset[i])
    }

    /// Pearson χ² per unmasked entry, Σ(K − μ)²/μ over `store`'s frames, with
    /// μ = c·(s·b + a) (`None`: the radial background). 1 for a perfect model.
    pub fn chi_square(store: &FrameStore, template: Option<&Template>) -> f64 {
        let table = &store.table;
        let bins = &store.bins;
        let (sum, count) = store
            .frames
            .par_iter()
            .map(|frame| {
                let mut counts = vec![0u32; table.len()];
                for &i in &frame.ones {
                    counts[i as usize] = 1;
                }
                for (&i, &k) in frame.multi.iter().zip(&frame.multi_count) {
                    counts[i as usize] = k;
                }
                let (mut sum, mut n) = (0f64, 0u64);
                for b in 0..bins.len() {
                    let level = frame.background[b];
                    for i in bins.start[b] as usize..bins.start[b + 1] as usize {
                        if frame.masked.binary_search(&(i as u32)).is_ok() {
                            continue;
                        }
                        let per_c = template.map_or(level, |t| t.level(i, level));
                        let mu = (table.correction[i] * per_c).max(1e-6);
                        let k = f64::from(counts[i]);
                        sum += (k - mu) * (k - mu) / mu;
                        n += 1;
                    }
                }
                (sum, n)
            })
            .reduce(|| (0., 0), |a, b| (a.0 + b.0, a.1 + b.1));
        sum / count.max(1) as f64
    }

    /// Write to an HDF5 file, with the store's table pixels so a reader can check it
    /// belongs to its table.
    pub fn write(&self, path: &Path, store: &FrameStore) -> Result<(), String> {
        let file = hdf5::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let group = file
            .create_group("background_template")
            .map_err(|e| e.to_string())?;
        write_1d(&group, "scale", &self.scale)?;
        write_1d(&group, "offset", &self.offset)?;
        write_1d(&group, "pixel", &store.table.pixel)
    }

    /// Read a template written for a store with the same detector table as `store`.
    pub fn read(path: &Path, store: &FrameStore) -> Result<Template, String> {
        let file = hdf5::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let group = file
            .group("background_template")
            .map_err(|e| e.to_string())?;
        let pixel: Vec<u32> = read_1d(&group, "pixel")?;
        if pixel != store.table.pixel {
            return Err(format!(
                "{}: background template is for a different detector table",
                path.display()
            ));
        }
        Ok(Template {
            scale: read_1d(&group, "scale")?,
            offset: read_1d(&group, "offset")?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::background::RadialBins;
    use crate::detector::DetectorTable;
    use crate::store::StoreInfo;

    /// Frames from a known affine background with frame levels varying 0.5–2×: the affine
    /// fit recovers scale and offset, the multiplicative fit cannot, and χ² ranks them.
    #[test]
    fn affine_fit_recovers_scale_and_offset() {
        let side = 24usize;
        let c = (side as f64 - 1.) / 2.;
        let mut entries: Vec<(u32, [f64; 3], f64)> = (0..side * side)
            .map(|i| {
                let (x, y) = ((i % side) as f64 - c, (i / side) as f64 - c);
                (i as u32, [x * 1e-3, y * 1e-3, 0.], 1.)
            })
            .collect();
        let len = |q: [f64; 3]| (q[0] * q[0] + q[1] * q[1]).sqrt();
        entries.sort_by(|a, b| len(a.1).total_cmp(&len(b.1)).then(a.0.cmp(&b.0)));
        let table = DetectorTable::from_parts(
            [0., 0., -1.],
            [side, side],
            entries.iter().map(|e| e.0).collect(),
            entries.iter().map(|e| e.1).collect(),
            entries.iter().map(|e| e.2).collect(),
        )
        .unwrap();
        let bins = RadialBins::uniform(&table, 1);
        let n = table.len();
        let scale: Vec<f64> = (0..n)
            .map(|i| 1. + 0.1 * ((i * 7 % 5) as f64 - 2.) / 2.)
            .collect();
        let offset: Vec<f64> = (0..n).map(|i| 0.5 * ((i * 11 % 3) as f64 - 1.)).collect();
        let mut rng = crate::rng::Rng::new(9);
        let frames: Vec<SparseFrame> = (0..20_000u32)
            .map(|k| {
                let level = 2. + 4. * f64::from(k % 7) / 6.;
                let mut frame = SparseFrame {
                    image: k,
                    background: vec![level],
                    ..SparseFrame::default()
                };
                for i in 0..n {
                    match rng.poisson(scale[i] * level + offset[i]) {
                        0 => (),
                        1 => frame.ones.push(i as u32),
                        count => {
                            frame.multi.push(i as u32);
                            frame.multi_count.push(count as u32);
                        }
                    }
                }
                frame
            })
            .collect();
        let store = FrameStore {
            shape: None,
            info: StoreInfo {
                source: String::new(),
                data: String::new(),
                d_min: None,
                d_max: None,
                epsilon: 1e-5,
                peak_min_pixels: 2,
                peak_max_pixels: 100,
            },
            table,
            bins,
            frames,
        };
        let affine = Template::fit(&store, Form::Affine, 100.);
        for i in 0..n {
            assert!(
                (f64::from(affine.scale[i]) - scale[i]).abs() < 0.05,
                "scale {i}"
            );
            assert!(
                (f64::from(affine.offset[i]) - offset[i]).abs() < 0.2,
                "offset {i}"
            );
        }
        let multiplicative = Template::fit(&store, Form::Multiplicative, 100.);
        let radial = Template::chi_square(&store, None);
        let m = Template::chi_square(&store, Some(&multiplicative));
        let a = Template::chi_square(&store, Some(&affine));
        assert!(
            a < m && m < radial,
            "χ² radial {radial}, multiplicative {m}, affine {a}"
        );
        assert!((a - 1.).abs() < 0.02, "affine χ² {a}");
    }
}
