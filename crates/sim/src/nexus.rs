//! The NXmx writer: one file with the metadata, the frames (pre-compressed chunks,
//! bitshuffle/LZ4) and the truth (docs/sim.md §4).
//!
//! The lab frame here is McStas (NeXus): x' = −x, y' = y, z' = −z of the dxtbx frame.
//! Object timestamps are off, so the same simulation gives the same bytes.

use std::path::Path;

use quicken_codecs::bslz4;
use quicken_h5io::chunk::{dcpl_with_filter, disable_filter_plugins, write_chunk};
use quicken_h5io::hdf5::types::VarLenUnicode;
use quicken_h5io::hdf5::{self, Dataset, Group, H5Type, Location};

use crate::ImageTruth;
use crate::config::{Config, Mode};
use crate::detector::Panel;
use crate::math::V3;

fn e(context: &str) -> impl Fn(hdf5::Error) -> String + '_ {
    move |err| format!("{context}: {err}")
}

fn mcstas(v: V3) -> [f64; 3] {
    [-v[0], v[1], -v[2]]
}

fn vlu(s: &str) -> VarLenUnicode {
    s.parse().expect("no NUL")
}

fn attr_str(loc: &Location, name: &str, value: &str) -> Result<(), String> {
    loc.new_attr::<VarLenUnicode>()
        .create(name)
        .and_then(|a| a.write_scalar(&vlu(value)))
        .map_err(e(name))
}

fn attr_f64s(loc: &Location, name: &str, value: &[f64]) -> Result<(), String> {
    loc.new_attr_builder()
        .with_data(value)
        .create(name)
        .map(|_| ())
        .map_err(e(name))
}

fn group(parent: &Group, name: &str, class: &str) -> Result<Group, String> {
    let g = parent
        .create_group_builder()
        .obj_track_times(false)
        .create(name)
        .map_err(e(name))?;
    attr_str(&g, "NX_class", class)?;
    Ok(g)
}

fn string(parent: &Group, name: &str, value: &str) -> Result<Dataset, String> {
    let ds = parent
        .new_dataset::<VarLenUnicode>()
        .obj_track_times(false)
        .create(name)
        .map_err(e(name))?;
    ds.write_scalar(&vlu(value)).map_err(e(name))?;
    Ok(ds)
}

fn scalar<T: H5Type + Copy>(parent: &Group, name: &str, value: T) -> Result<Dataset, String> {
    let ds = parent
        .new_dataset::<T>()
        .obj_track_times(false)
        .create(name)
        .map_err(e(name))?;
    ds.write_scalar(&value).map_err(e(name))?;
    Ok(ds)
}

fn array<T: H5Type + Copy>(
    parent: &Group,
    name: &str,
    shape: &[usize],
    values: &[T],
) -> Result<Dataset, String> {
    let ds = parent
        .new_dataset::<T>()
        .obj_track_times(false)
        .shape(shape)
        .create(name)
        .map_err(e(name))?;
    ds.write_raw(values).map_err(e(name))?;
    Ok(ds)
}

/// A NeXus transformation dataset.
fn transformation(
    parent: &Group,
    name: &str,
    values: &[f64],
    kind: &str,
    units: &str,
    vector: V3,
    depends_on: &str,
) -> Result<Dataset, String> {
    let ds = array(parent, name, &[values.len()], values)?;
    attr_str(&ds, "transformation_type", kind)?;
    attr_str(&ds, "units", units)?;
    attr_f64s(&ds, "vector", &mcstas(vector))?;
    attr_str(&ds, "depends_on", depends_on)?;
    Ok(ds)
}

/// The open output file.
#[derive(Debug)]
pub struct Writer {
    file: hdf5::File,
    data: Dataset,
}

impl Writer {
    /// Create `path` with all metadata and an empty `data` dataset for `cfg`.
    pub fn create(
        path: &Path,
        cfg: &Config,
        panel: &Panel,
        pixel_mask: &[u32],
    ) -> Result<Writer, String> {
        let file = hdf5::File::with_options()
            .with_fcpl(|p| p.obj_track_times(false))
            .create(path)
            .map_err(e(&path.display().to_string()))?;
        let entry = group(&file, "entry", "NXentry")?;
        attr_str(&entry, "default", "data")?;
        string(&entry, "definition", "NXmx")?;
        string(&entry, "start_time", "2000-01-01T00:00:00Z")?;
        string(&entry, "end_time_estimated", "2000-01-01T00:00:00Z")?;

        let n = cfg.mode.n_images();
        let [w, h] = panel.size;
        let inst = group(&entry, "instrument", "NXinstrument")?;
        let name = string(&inst, "name", "quicken sim")?;
        attr_str(&name, "short_name", "quicken sim")?;
        let source = group(&entry, "source", "NXsource")?;
        string(&source, "name", "quicken sim")?;
        string(&source, "type", "Synchrotron X-ray Source")?;

        let beam = group(&inst, "beam", "NXbeam")?;
        let wl = scalar(&beam, "incident_wavelength", cfg.wavelength)?;
        attr_str(&wl, "units", "angstrom")?;
        let flux = scalar(&beam, "total_flux", 1e12f64)?;
        attr_str(&flux, "units", "Hz")?;

        let det = group(&inst, "detector", "NXdetector")?;
        string(&det, "description", cfg.detector.description)?;
        string(&det, "type", "Pixel")?;
        string(&det, "sensor_material", cfg.detector.sensor_material)?;
        let t = scalar(&det, "sensor_thickness", cfg.detector.thickness_mm / 1000.0)?;
        attr_str(&t, "units", "m")?;
        for (n_, v) in [
            ("x_pixel_size", panel.pixel_mm),
            ("y_pixel_size", panel.pixel_mm),
        ] {
            let d = scalar(&det, n_, v / 1000.0)?;
            attr_str(&d, "units", "m")?;
        }
        for (n_, v) in [
            ("beam_center_x", panel.beam_centre[0]),
            ("beam_center_y", panel.beam_centre[1]),
        ] {
            let d = scalar(&det, n_, v)?;
            attr_str(&d, "units", "pixels")?;
        }
        let dist = scalar(&det, "distance", panel.distance / 1000.0)?;
        attr_str(&dist, "units", "m")?;
        for n_ in ["count_time", "frame_time"] {
            let d = scalar(&det, n_, cfg.exposure_time)?;
            attr_str(&d, "units", "s")?;
        }
        scalar(&det, "saturation_value", i64::from(cfg.saturation_value))?;
        scalar(&det, "underload_value", 0i64)?;
        scalar(&det, "bit_depth_readout", cfg.bit_depth)?;
        scalar(&det, "bit_depth_image", cfg.bit_depth)?;
        array(&det, "pixel_mask", &[h, w], pixel_mask)?;
        let det_path = "/entry/instrument/detector";
        string(
            &det,
            "depends_on",
            &format!("{det_path}/transformations/det_z"),
        )?;
        let tr = group(&det, "transformations", "NXtransformations")?;
        transformation(
            &tr,
            "det_z",
            &[panel.distance],
            "translation",
            "mm",
            [0.0, 0.0, -1.0],
            ".",
        )?;
        let module = group(&det, "module", "NXdetector_module")?;
        array(&module, "data_origin", &[2], &[0u32, 0])?;
        array(&module, "data_size", &[2], &[h as u32, w as u32])?;
        array(&module, "data_stride", &[2], &[1u32, 1])?;
        // The module origin relative to det_z: the panel origin's offset in the plane.
        let o = panel.origin;
        let offset = [o[0], o[1], 0.0];
        let len = (offset[0] * offset[0] + offset[1] * offset[1]).sqrt();
        let dir = if len > 0.0 {
            [offset[0] / len, offset[1] / len, 0.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let mo = scalar(&module, "module_offset", len)?;
        for (k, v) in [
            ("transformation_type", "translation"),
            ("units", "mm"),
            ("depends_on", &format!("{det_path}/transformations/det_z")),
        ] {
            attr_str(&mo, k, v)?;
        }
        attr_f64s(&mo, "vector", &mcstas(dir))?;
        let mo_path = format!("{det_path}/module/module_offset");
        for (name, v) in [
            ("fast_pixel_direction", panel.fast),
            ("slow_pixel_direction", panel.slow),
        ] {
            let d = scalar(&module, name, panel.pixel_mm)?;
            for (k, val) in [
                ("transformation_type", "translation"),
                ("units", "mm"),
                ("depends_on", mo_path.as_str()),
            ] {
                attr_str(&d, k, val)?;
            }
            attr_f64s(&d, "vector", &mcstas(v))?;
            attr_f64s(&d, "offset", &[0.0, 0.0, 0.0])?;
        }

        let (axis, omega, omega_end): (V3, Vec<f64>, Vec<f64>) = match &cfg.mode {
            Mode::Rotation(r) => (
                r.axis,
                (0..n).map(|i| r.start + i as f64 * r.width).collect(),
                (0..n).map(|i| r.start + (i + 1) as f64 * r.width).collect(),
            ),
            Mode::Stills(_) => ([1.0, 0.0, 0.0], vec![0.0; n], vec![0.0; n]),
        };
        let sample = group(&entry, "sample", "NXsample")?;
        string(&sample, "depends_on", "/entry/sample/transformations/omega")?;
        let st = group(&sample, "transformations", "NXtransformations")?;
        transformation(&st, "omega", &omega, "rotation", "deg", axis, ".")?;
        array(&st, "omega_end", &[n], &omega_end)?;

        let data = group(&entry, "data", "NXdata")?;
        attr_str(&data, "signal", "data")?;
        // Created without filter plugins: the chunks are written pre-compressed.
        disable_filter_plugins(bslz4::FILTER_ID as i32).map_err(|x| x.to_string())?;
        let elem = cfg.bit_depth / 8;
        let dcpl = dcpl_with_filter(bslz4::FILTER_ID as i32, &[0, 4, elem, 0, 2])
            .map_err(|x| x.to_string())?;
        let builder = data
            .new_dataset_builder()
            .set_dcpl(&dcpl)
            .obj_track_times(false);
        let ds = if cfg.bit_depth == 16 {
            builder.empty::<u16>()
        } else {
            builder.empty::<u32>()
        }
        .shape((n, h, w))
        .chunk((1, h, w))
        .create("data")
        .map_err(e("data"))?;
        Ok(Writer { file, data: ds })
    }

    /// Write frame `i`'s compressed chunk.
    pub fn write_frame(&self, i: usize, chunk: &[u8]) -> Result<(), String> {
        write_chunk(&self.data, &[i as u64, 0, 0], 0, chunk).map_err(|x| x.to_string())
    }

    /// Write `/entry/simulation`: the seed, parameters, scale and per-image truth.
    pub fn write_truth(
        &self,
        seed: u64,
        parameters: &str,
        k: f64,
        truth: &[ImageTruth],
    ) -> Result<(), String> {
        let entry = self.file.group("entry").map_err(e("entry"))?;
        let g = group(&entry, "simulation", "NXcollection")?;
        scalar(&g, "seed", seed)?;
        string(&g, "parameters", parameters)?;
        string(&g, "program", "quicken sim")?;
        scalar(&g, "scale_k", k)?;
        let n = truth.len();
        let a: Vec<f64> = truth
            .iter()
            .flat_map(|t| t.a_matrix.into_iter().flatten())
            .collect();
        let ds = array(&g, "crystal_A", &[n, 3, 3], &a)?;
        attr_str(
            &ds,
            "description",
            "dxtbx A = UB (lab frame, 1/Å); rotation: at omega = 0",
        )?;
        let cells: Vec<f64> = truth.iter().flat_map(|t| t.cell).collect();
        array(&g, "unit_cell", &[n, 6], &cells)?;
        let s: Vec<f64> = truth.iter().map(|t| t.scale).collect();
        array(&g, "crystal_scale", &[n], &s)?;
        let wl: Vec<f64> = truth.iter().map(|t| t.wavelength).collect();
        array(&g, "wavelength", &[n], &wl)?;
        let hit: Vec<u8> = truth.iter().map(|t| u8::from(t.hit)).collect();
        array(&g, "hit", &[n], &hit)?;
        Ok(())
    }

    pub fn close(self) -> Result<(), String> {
        drop(self.data);
        self.file.close().map_err(|x| x.to_string())
    }
}
