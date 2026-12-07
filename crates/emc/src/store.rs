//! The sparse frame store: the detector table, and per frame its photons, mask,
//! radial background and candidate peaks. On disk it is HDF5 in quicken's own layout
//! (docs/formats.md §8).

use std::path::Path;

use quicken_h5io::hdf5::{self, Group, H5Type};

use crate::background::RadialBins;
use crate::detector::DetectorTable;
use crate::peaks::Peak;

pub const FORMAT: &str = "quicken-emc-frames";
pub const VERSION: u32 = 1;

/// One frame. Pixel indices are detector-table entries, ascending, so the prefix
/// below a table index is the frame's data to that resolution.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SparseFrame {
    /// 0-based image index in the imageset.
    pub image: u32,
    /// Entries with one count.
    pub ones: Vec<u32>,
    /// Entries with ≥ 2 counts, and their counts.
    pub multi: Vec<u32>,
    pub multi_count: Vec<u32>,
    /// Entries unusable on this frame: outside the trusted range (no counts are kept
    /// for them), or in an outlier cluster too large to be a peak (their counts stay
    /// in `ones`/`multi`).
    pub masked: Vec<u32>,
    /// The radial background, per bin.
    pub background: Vec<f64>,
    pub peaks: Vec<Peak>,
    /// Iterations of the background estimate.
    pub background_iterations: u32,
}

impl SparseFrame {
    /// Total counts over the table (masked large clusters included).
    pub fn photons(&self) -> u64 {
        self.ones.len() as u64 + self.multi_count.iter().map(|&c| u64::from(c)).sum::<u64>()
    }

    /// Non-zero entries.
    pub fn entries(&self) -> usize {
        self.ones.len() + self.multi.len()
    }

    /// `(table index, count)` for every non-zero entry, ascending.
    pub fn counts(&self) -> Vec<(u32, u32)> {
        let mut v: Vec<(u32, u32)> = self
            .ones
            .iter()
            .map(|&i| (i, 1))
            .chain(
                self.multi
                    .iter()
                    .copied()
                    .zip(self.multi_count.iter().copied()),
            )
            .collect();
        v.sort_unstable();
        v
    }
}

/// Settings the store was made with.
#[derive(Debug, Clone, PartialEq)]
pub struct StoreInfo {
    /// The experiment list or Nexus file read.
    pub source: String,
    /// The image data file.
    pub data: String,
    pub d_min: Option<f64>,
    pub d_max: Option<f64>,
    pub epsilon: f64,
    pub peak_min_pixels: u32,
    pub peak_max_pixels: u32,
}

/// The whole store, in memory.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameStore {
    pub info: StoreInfo,
    pub table: DetectorTable,
    pub bins: RadialBins,
    pub frames: Vec<SparseFrame>,
}

fn ctx<T, E: std::fmt::Display>(r: Result<T, E>, what: &str) -> Result<T, String> {
    r.map_err(|e| format!("{what}: {e}"))
}

pub(crate) fn write_1d<T: H5Type>(g: &Group, name: &str, data: &[T]) -> Result<(), String> {
    let ds = ctx(g.new_dataset::<T>().shape([data.len()]).create(name), name)?;
    if data.is_empty() {
        return Ok(());
    }
    ctx(ds.write_raw(data), name)
}

fn write_2d<T: H5Type + Copy, const W: usize>(
    g: &Group,
    name: &str,
    data: &[[T; W]],
) -> Result<(), String> {
    let flat: Vec<T> = data.iter().flatten().copied().collect();
    let ds = ctx(
        g.new_dataset::<T>().shape([data.len(), W]).create(name),
        name,
    )?;
    if flat.is_empty() {
        return Ok(());
    }
    ctx(ds.write_raw(&flat), name)
}

pub(crate) fn read_1d<T: H5Type>(g: &Group, name: &str) -> Result<Vec<T>, String> {
    let ds = ctx(g.dataset(name), name)?;
    ctx(ds.read_raw::<T>(), name)
}

fn read_2d<T: H5Type + Copy + Default, const W: usize>(
    g: &Group,
    name: &str,
) -> Result<Vec<[T; W]>, String> {
    let flat = read_1d::<T>(g, name)?;
    if flat.len() % W != 0 {
        return Err(format!("{name}: not {W} columns"));
    }
    Ok(flat.as_chunks::<W>().0.to_vec())
}

fn attr_f64(loc: &hdf5::Location, name: &str, v: f64) -> Result<(), String> {
    let a = ctx(loc.new_attr::<f64>().create(name), name)?;
    ctx(a.write_scalar(&v), name)
}

fn attr_str(loc: &hdf5::Location, name: &str, v: &str) -> Result<(), String> {
    let s: hdf5::types::VarLenUnicode = v.parse().map_err(|e| format!("{name}: {e:?}"))?;
    let a = ctx(
        loc.new_attr::<hdf5::types::VarLenUnicode>().create(name),
        name,
    )?;
    ctx(a.write_scalar(&s), name)
}

fn get_f64(loc: &hdf5::Location, name: &str) -> Result<f64, String> {
    let a = ctx(loc.attr(name), name)?;
    ctx(a.read_scalar::<f64>(), name)
}

fn get_str(loc: &hdf5::Location, name: &str) -> Result<String, String> {
    let a = ctx(loc.attr(name), name)?;
    let s: hdf5::types::VarLenUnicode = ctx(a.read_scalar(), name)?;
    Ok(s.as_str().to_string())
}

/// NaN for "no limit" on disk.
fn opt(v: Option<f64>) -> f64 {
    v.unwrap_or(f64::NAN)
}

fn unopt(v: f64) -> Option<f64> {
    (!v.is_nan()).then_some(v)
}

fn offsets<T>(frames: &[SparseFrame], len: impl Fn(&SparseFrame) -> &[T]) -> Vec<u64> {
    let mut o = Vec::with_capacity(frames.len() + 1);
    let mut acc = 0u64;
    o.push(0);
    for f in frames {
        acc += len(f).len() as u64;
        o.push(acc);
    }
    o
}

impl FrameStore {
    /// Write the store to a new file at `path` (replacing any there).
    pub fn write(&self, path: &Path) -> Result<(), String> {
        let p = path.display().to_string();
        let file = ctx(hdf5::File::create(path), &p)?;
        attr_str(&file, "format", FORMAT)?;
        attr_f64(&file, "version", f64::from(VERSION))?;
        attr_str(&file, "source", &self.info.source)?;
        attr_str(&file, "data", &self.info.data)?;
        attr_f64(&file, "d_min", opt(self.info.d_min))?;
        attr_f64(&file, "d_max", opt(self.info.d_max))?;
        attr_f64(&file, "epsilon", self.info.epsilon)?;
        attr_f64(
            &file,
            "peak_min_pixels",
            f64::from(self.info.peak_min_pixels),
        )?;
        attr_f64(
            &file,
            "peak_max_pixels",
            f64::from(self.info.peak_max_pixels),
        )?;

        let t = &self.table;
        let g = ctx(file.create_group("detector"), "detector")?;
        write_1d(&g, "s0", &t.s0)?;
        attr_f64(&g, "wavelength", t.wavelength)?;
        write_1d(&g, "image_size", &t.image_size.map(|v| v as u64))?;
        write_1d(&g, "pixel", &t.pixel)?;
        write_2d(&g, "q", &t.q)?;
        write_1d(&g, "correction", &t.correction)?;
        write_1d(&g, "bin_start", &self.bins.start)?;

        let fr = &self.frames;
        let g = ctx(file.create_group("frames"), "frames")?;
        write_1d(&g, "image", &fr.iter().map(|f| f.image).collect::<Vec<_>>())?;
        write_1d(
            &g,
            "photons",
            &fr.iter().map(SparseFrame::photons).collect::<Vec<_>>(),
        )?;
        write_1d(
            &g,
            "background_iterations",
            &fr.iter()
                .map(|f| f.background_iterations)
                .collect::<Vec<_>>(),
        )?;
        let nb = self.bins.len();
        if fr.iter().any(|f| f.background.len() != nb) {
            return Err("a frame's background does not have one value per bin".into());
        }
        let bg: Vec<f64> = fr
            .iter()
            .flat_map(|f| f.background.iter().copied())
            .collect();
        let ds = ctx(
            g.new_dataset::<f64>()
                .shape([fr.len(), nb])
                .create("background"),
            "background",
        )?;
        ctx(ds.write_raw(&bg), "background")?;
        write_1d(&g, "ones_offset", &offsets(fr, |f| &f.ones))?;
        write_1d(&g, "multi_offset", &offsets(fr, |f| &f.multi))?;
        write_1d(&g, "masked_offset", &offsets(fr, |f| &f.masked))?;
        write_1d(&g, "peak_offset", &offsets(fr, |f| &f.peaks))?;
        let cat = |sel: fn(&SparseFrame) -> &Vec<u32>| -> Vec<u32> {
            fr.iter().flat_map(|f| sel(f).iter().copied()).collect()
        };
        write_1d(&g, "ones", &cat(|f| &f.ones))?;
        write_1d(&g, "multi", &cat(|f| &f.multi))?;
        write_1d(&g, "multi_count", &cat(|f| &f.multi_count))?;
        write_1d(&g, "masked", &cat(|f| &f.masked))?;

        let peaks: Vec<&Peak> = fr.iter().flat_map(|f| &f.peaks).collect();
        let g = ctx(file.create_group("peaks"), "peaks")?;
        write_2d(&g, "xy", &peaks.iter().map(|p| p.xy).collect::<Vec<_>>())?;
        write_2d(&g, "q", &peaks.iter().map(|p| p.q).collect::<Vec<_>>())?;
        write_1d(
            &g,
            "counts",
            &peaks.iter().map(|p| p.counts).collect::<Vec<_>>(),
        )?;
        write_1d(
            &g,
            "excess",
            &peaks.iter().map(|p| p.excess).collect::<Vec<_>>(),
        )?;
        write_1d(
            &g,
            "pixels",
            &peaks.iter().map(|p| p.pixels).collect::<Vec<_>>(),
        )?;
        ctx(file.close(), &p)
    }

    /// Read a whole store.
    pub fn read(path: &Path) -> Result<FrameStore, String> {
        let p = path.display().to_string();
        let file = ctx(hdf5::File::open(path), &p)?;
        let format = get_str(&file, "format")?;
        if format != FORMAT {
            return Err(format!("{p}: not an EMC frame store (format '{format}')"));
        }
        let version = get_f64(&file, "version")?;
        if version != f64::from(VERSION) {
            return Err(format!("{p}: store version {version}, expected {VERSION}"));
        }
        let info = StoreInfo {
            source: get_str(&file, "source")?,
            data: get_str(&file, "data")?,
            d_min: unopt(get_f64(&file, "d_min")?),
            d_max: unopt(get_f64(&file, "d_max")?),
            epsilon: get_f64(&file, "epsilon")?,
            peak_min_pixels: get_f64(&file, "peak_min_pixels")? as u32,
            peak_max_pixels: get_f64(&file, "peak_max_pixels")? as u32,
        };
        let g = ctx(file.group("detector"), "detector")?;
        let s0: Vec<f64> = read_1d(&g, "s0")?;
        let size: Vec<u64> = read_1d(&g, "image_size")?;
        let (Ok(s0), Ok(size)) = (<[f64; 3]>::try_from(s0), <[u64; 2]>::try_from(size)) else {
            return Err(format!("{p}: malformed detector group"));
        };
        let mut table = DetectorTable::from_parts(
            s0,
            size.map(|v| v as usize),
            read_1d(&g, "pixel")?,
            read_2d(&g, "q")?,
            read_1d(&g, "correction")?,
        )?;
        table.wavelength = get_f64(&g, "wavelength")?;
        let bins = RadialBins {
            start: read_1d(&g, "bin_start")?,
        };

        let g = ctx(file.group("frames"), "frames")?;
        let image: Vec<u32> = read_1d(&g, "image")?;
        let iters: Vec<u32> = read_1d(&g, "background_iterations")?;
        let bg: Vec<f64> = read_1d(&g, "background")?;
        let (ones_o, multi_o, masked_o, peak_o): (Vec<u64>, Vec<u64>, Vec<u64>, Vec<u64>) = (
            read_1d(&g, "ones_offset")?,
            read_1d(&g, "multi_offset")?,
            read_1d(&g, "masked_offset")?,
            read_1d(&g, "peak_offset")?,
        );
        let ones: Vec<u32> = read_1d(&g, "ones")?;
        let multi: Vec<u32> = read_1d(&g, "multi")?;
        let multi_count: Vec<u32> = read_1d(&g, "multi_count")?;
        let masked: Vec<u32> = read_1d(&g, "masked")?;
        let g = ctx(file.group("peaks"), "peaks")?;
        let xy: Vec<[f64; 2]> = read_2d(&g, "xy")?;
        let q: Vec<[f64; 3]> = read_2d(&g, "q")?;
        let counts: Vec<u32> = read_1d(&g, "counts")?;
        let excess: Vec<f64> = read_1d(&g, "excess")?;
        let pixels: Vec<u16> = read_1d(&g, "pixels")?;

        let n = image.len();
        let nb = bins.len();
        let ok = [&ones_o, &multi_o, &masked_o, &peak_o]
            .iter()
            .all(|o| o.len() == n + 1)
            && bg.len() == n * nb
            && iters.len() == n
            && ones_o[n] as usize == ones.len()
            && multi_o[n] as usize == multi.len()
            && multi_count.len() == multi.len()
            && masked_o[n] as usize == masked.len()
            && peak_o[n] as usize == xy.len()
            && [q.len(), counts.len(), excess.len(), pixels.len()]
                .iter()
                .all(|&l| l == xy.len());
        if !ok {
            return Err(format!("{p}: inconsistent frame arrays"));
        }
        let r = |o: &[u64], k: usize| o[k] as usize..o[k + 1] as usize;
        let frames = (0..n)
            .map(|k| SparseFrame {
                image: image[k],
                ones: ones[r(&ones_o, k)].to_vec(),
                multi: multi[r(&multi_o, k)].to_vec(),
                multi_count: multi_count[r(&multi_o, k)].to_vec(),
                masked: masked[r(&masked_o, k)].to_vec(),
                background: bg[k * nb..(k + 1) * nb].to_vec(),
                peaks: r(&peak_o, k)
                    .map(|i| Peak {
                        xy: xy[i],
                        q: q[i],
                        counts: counts[i],
                        excess: excess[i],
                        pixels: pixels[i],
                    })
                    .collect(),
                background_iterations: iters[k],
            })
            .collect();
        Ok(FrameStore {
            info,
            table,
            bins,
            frames,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let table = DetectorTable::from_parts(
            [0.0, 0.0, -1.25],
            [3, 2],
            vec![4, 1, 0, 5],
            vec![
                [0.0, 0.0, 0.0],
                [0.01, 0.0, 0.0],
                [0.0, 0.02, 0.0],
                [0.03, 0.0, 0.001],
            ],
            vec![1.0, 0.99, 0.98, 0.97],
        )
        .unwrap();
        let bins = RadialBins {
            start: vec![0, 2, 4],
        };
        let frame = |image: u32, n_peaks: usize| SparseFrame {
            image,
            ones: vec![0, 3],
            multi: vec![1],
            multi_count: vec![7],
            masked: vec![2],
            background: vec![0.1 * f64::from(image), 0.2],
            peaks: (0..n_peaks)
                .map(|i| Peak {
                    xy: [1.5 + i as f64, 0.5],
                    q: [0.01, 0.0, -1e-4],
                    counts: 9,
                    excess: 8.5,
                    pixels: 2,
                })
                .collect(),
            background_iterations: 3,
        };
        let store = FrameStore {
            info: StoreInfo {
                source: "x.expt".into(),
                data: "x.nxs".into(),
                d_min: Some(1.5),
                d_max: None,
                epsilon: 1e-5,
                peak_min_pixels: 2,
                peak_max_pixels: 10,
            },
            table,
            bins,
            frames: vec![
                frame(0, 2),
                frame(5, 0),
                SparseFrame {
                    image: 7,
                    background: vec![0.0, 0.0],
                    ..Default::default()
                },
            ],
        };
        let dir = std::env::temp_dir().join(format!("quicken-emc-store-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("frames.h5");
        store.write(&path).unwrap();
        let back = FrameStore::read(&path).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(back, store);
        assert_eq!(back.frames[0].photons(), 9);
        assert_eq!(back.frames[0].counts(), vec![(0, 1), (1, 7), (3, 1)]);
    }
}
