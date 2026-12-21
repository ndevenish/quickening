//! NXmx NeXus reader: a port of dxtbx `nexus/__init__.py`, the `nxmx` package and the
//! `FormatNXmx`/`FormatNXmxDLS*` classes, as far as `dials.import` uses them.
//!
//! Coordinates: NeXus uses McStas axes; dxtbx uses imgCIF, related by diag(-1, 1, -1).

use std::path::{Path, PathBuf};

use quicken_h5io::{self as h5, File, hdf5};
use serde_json::{Map, Value};

use super::attenuation::mu_at_angstrom;
use super::units::factor;
use super::{FormatError, Result};
use crate::geometry::Vec3;
use crate::model::detector::{Group, HierarchyChild, PanelData};
use crate::model::{
    Beam, Detector, Experiment, ExperimentList, Goniometer, ImageSequence, MultiAxis, PxMmStrategy,
    Scan, scan::Column,
};

/// Eiger module sizes (slow, fast) that dxtbx's `FormatNXmxEigerFilewriter` knows
/// (`KNOWN_MODULE_SLOW_FAST_DIMS`): Eiger2, then Eiger1.
const EIGER_MODULES_SLOW_FAST: &[(i64, i64)] = &[
    (4362, 4148),
    (3262, 3108),
    (2162, 2068),
    (1062, 1028),
    (512, 4148),
    (512, 2068),
    (512, 1028),
    (514, 1030),
    (1065, 1030),
    (2167, 2070),
    (3269, 3110),
    (4371, 4150),
    (2180, 2073),
];

fn ferr(m: impl Into<String>) -> FormatError {
    FormatError(m.into())
}

impl From<h5::Error> for FormatError {
    fn from(e: h5::Error) -> Self {
        FormatError(e.to_string())
    }
}

const MCSTAS_TO_IMGCIF: [f64; 3] = [-1.0, 1.0, -1.0];

fn mcstas(v: Vec3) -> Vec3 {
    [
        v[0] * MCSTAS_TO_IMGCIF[0],
        v[1] * MCSTAS_TO_IMGCIF[1],
        v[2] * MCSTAS_TO_IMGCIF[2],
    ]
}

// ---------------------------------------------------------------------------------------
// 4×4 affine helpers

type Mat4 = [[f64; 4]; 4];

fn identity4() -> Mat4 {
    let mut m = [[0.0; 4]; 4];
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    m
}

fn mul4(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut r = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            r[i][j] = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}

fn apply4(a: &Mat4, v: [f64; 4]) -> Vec3 {
    let mut r = [0.0; 3];
    for (i, ri) in r.iter_mut().enumerate() {
        *ri = (0..4).map(|k| a[i][k] * v[k]).sum();
    }
    r
}

/// Rotation matrix from a rotation vector (angle × axis, radians), as scipy `from_rotvec`.
fn rotvec_matrix(rv: Vec3) -> [[f64; 3]; 3] {
    let theta = (rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2]).sqrt();
    if theta == 0.0 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let [x, y, z] = [rv[0] / theta, rv[1] / theta, rv[2] / theta];
    let (s, c) = theta.sin_cos();
    let t = 1.0 - c;
    [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ]
}

// ---------------------------------------------------------------------------------------
// NXtransformations

/// One `NXtransformations` axis (nxmx `NXtransformationsAxis`).
#[derive(Debug, Clone)]
struct Axis {
    path: String,
    values: Vec<f64>,
    units: Option<String>,
    kind: Option<String>,
    vector: Vec3,
    offset: Option<Vec3>,
    offset_units: Option<String>,
    depends_on: Option<String>,
    equipment_component: Option<String>,
    end: Option<Vec<f64>>,
}

fn parent_of(path: &str) -> &str {
    match path.rfind('/') {
        Some(0) => "/",
        Some(i) => &path[..i],
        None => "/",
    }
}

fn join_path(parent: &str, name: &str) -> String {
    if name.starts_with('/') {
        name.to_string()
    } else if parent == "/" {
        format!("/{name}")
    } else {
        format!("{parent}/{name}")
    }
}

fn vec3(v: &[f64], what: &str) -> Result<Vec3> {
    match v {
        [a, b, c] => Ok([*a, *b, *c]),
        _ => Err(ferr(format!(
            "{what}: expected 3 values, found {}",
            v.len()
        ))),
    }
}

impl Axis {
    fn load(file: &File, path: &str) -> Result<Axis> {
        let ds = file.dataset(path)?;
        let values = h5::read_f64(&ds)?;
        let vector = vec3(
            &h5::attr_f64(&ds, "vector")?.ok_or_else(|| ferr(format!("{path}: no vector")))?,
            &format!("{path}@vector"),
        )?;
        let offset = match h5::attr_f64(&ds, "offset")? {
            Some(v) => Some(vec3(&v, &format!("{path}@offset"))?),
            None => None,
        };
        let depends_on = h5::attr_string(&ds, "depends_on")?
            .filter(|d| !d.is_empty() && d != ".")
            .map(|d| join_path(parent_of(path), &d));
        let end_path = format!("{path}_end");
        let end = if h5::exists(&file.root(), &end_path) {
            Some(h5::read_f64(&file.dataset(&end_path)?)?)
        } else {
            None
        };
        Ok(Axis {
            path: path.to_string(),
            values,
            units: h5::attr_string(&ds, "units")?,
            kind: h5::attr_string(&ds, "transformation_type")?,
            vector,
            offset,
            offset_units: h5::attr_string(&ds, "offset_units")?,
            depends_on,
            equipment_component: h5::attr_string(&ds, "equipment_component")?,
            end,
        })
    }

    fn is_rotation(&self) -> bool {
        self.kind.as_deref() == Some("rotation")
    }

    fn is_varying(&self) -> bool {
        self.values.len() > 1 && self.values.iter().any(|&v| v != self.values[0])
    }

    /// Values in degrees (rotations) or mm (translations).
    fn values_in(&self, target: &str) -> Result<Vec<f64>> {
        let f = factor(self.units.as_deref(), target)
            .map_err(|e| ferr(format!("{}: {e}", self.path)))?;
        Ok(self.values.iter().map(|v| v * f).collect())
    }

    /// The 4×4 transformation for the first value (nxmx `matrix[0]`).
    fn matrix(&self) -> Result<Mat4> {
        let any = self.values.iter().any(|&v| v != 0.0);
        let v0 = self.values.first().copied().unwrap_or(0.0);
        let mut a = identity4();
        if self.is_rotation() {
            let angle = if any {
                v0 * factor(self.units.as_deref(), "deg")
                    .map_err(|e| ferr(format!("{}: {e}", self.path)))?
                    * std::f64::consts::PI
                    / 180.0
            } else {
                v0
            };
            let r = rotvec_matrix([
                angle * self.vector[0],
                angle * self.vector[1],
                angle * self.vector[2],
            ]);
            for i in 0..3 {
                a[i][..3].copy_from_slice(&r[i]);
            }
        } else {
            let d = if any {
                v0 * factor(self.units.as_deref(), "mm")
                    .map_err(|e| ferr(format!("{}: {e}", self.path)))?
            } else {
                v0
            };
            for i in 0..3 {
                a[i][3] = d * self.vector[i];
            }
        }
        if let Some(o) = self.offset_mm()?
            && o.iter().any(|&x| x != 0.0)
        {
            for i in 0..3 {
                a[i][3] += o[i];
            }
        }
        Ok(a)
    }

    /// The offset in mm (`offset_units`, falling back to `units` as nxmx does).
    fn offset_mm(&self) -> Result<Option<Vec3>> {
        let Some(o) = self.offset else {
            return Ok(None);
        };
        let units = self.offset_units.as_deref().or(self.units.as_deref());
        let f = factor(units, "mm").map_err(|e| ferr(format!("{}@offset: {e}", self.path)))?;
        Ok(Some([o[0] * f, o[1] * f, o[2] * f]))
    }
}

fn dependency_chain(file: &File, start: Option<&str>) -> Result<Vec<Axis>> {
    let mut chain = Vec::new();
    let mut next = start.map(String::from);
    while let Some(p) = next {
        if chain.len() > 64 {
            return Err(ferr(format!("depends_on cycle at {p}")));
        }
        let a = Axis::load(file, &p)?;
        next = a.depends_on.clone();
        chain.push(a);
    }
    Ok(chain)
}

fn cumulative(chain: &[Axis]) -> Result<Mat4> {
    let mut a = identity4();
    for t in chain.iter().rev() {
        a = mul4(&a, &t.matrix()?);
    }
    Ok(a)
}

// ---------------------------------------------------------------------------------------
// File-level structure

/// The parts of an NXmx file that `dials.import` reads.
#[derive(Debug)]
pub struct Nxmx {
    file: File,
    pub path: PathBuf,
    entry: String,
    sample: Option<String>,
    detector: String,
    beam: String,
    attenuator: Option<String>,
    data: Option<String>,
    instrument_name: Option<String>,
}

fn read_scalar_f64(file: &File, path: &str) -> Result<Option<f64>> {
    if !h5::exists(&file.root(), path) {
        return Ok(None);
    }
    let ds = file.dataset(path)?;
    Ok(h5::read_f64(&ds)?.first().copied())
}

fn read_scalar_string(file: &File, path: &str) -> Result<Option<String>> {
    if !h5::exists(&file.root(), path) {
        return Ok(None);
    }
    Ok(Some(h5::read_string(&file.dataset(path)?)?))
}

fn units_of(file: &File, path: &str) -> Result<Option<String>> {
    let ds = file.dataset(path)?;
    Ok(h5::attr_string(&ds, "units")?)
}

/// Value of a dataset converted to `target` units.
fn quantity(file: &File, path: &str, target: &str) -> Result<Option<f64>> {
    let Some(v) = read_scalar_f64(file, path)? else {
        return Ok(None);
    };
    let f = factor(units_of(file, path)?.as_deref(), target)
        .map_err(|e| ferr(format!("{path}: {e}")))?;
    Ok(Some(v * f))
}

/// Parse the leading `YYYY-MM-DDTHH:MM:SS` of an ISO timestamp into a sortable tuple.
fn parse_time(s: &str) -> Option<(i32, i32, i32, i32, i32, i32)> {
    let b = s.trim();
    let num = |r: std::ops::Range<usize>| b.get(r)?.parse().ok();
    Some((
        num(0..4)?,
        num(5..7)?,
        num(8..10)?,
        num(11..13).unwrap_or(0),
        num(14..16).unwrap_or(0),
        num(17..19).unwrap_or(0),
    ))
}

impl Nxmx {
    /// Whether `path` is an NXmx file (an NXentry with `definition = NXmx`).
    pub fn understand(path: &Path) -> bool {
        let Ok(file) = File::open(path) else {
            return false;
        };
        Self::find_entry(&file).is_some()
    }

    fn find_entry(file: &File) -> Option<String> {
        let entries = h5::children_of_class(&file.root(), "NXentry").ok()?;
        entries.into_iter().find_map(|e| {
            let def = format!("{}/definition", e.name());
            let s = read_scalar_string(file, &def).ok().flatten()?;
            (s == "NXmx").then(|| e.name())
        })
    }

    pub fn open(path: &Path) -> Result<Nxmx> {
        let path =
            std::fs::canonicalize(path).map_err(|e| ferr(format!("{}: {e}", path.display())))?;
        let file = File::open(&path)?;
        let entry = Self::find_entry(&file).ok_or_else(|| {
            ferr(format!(
                "{}: no NXentry with definition NXmx",
                path.display()
            ))
        })?;
        let eg = file.group(&entry)?;
        let first = |g: &hdf5::Group, class: &str| -> Result<Option<String>> {
            Ok(h5::children_of_class(g, class)?
                .into_iter()
                .next()
                .map(|g| g.name()))
        };
        let instrument = first(&eg, "NXinstrument")?.ok_or_else(|| ferr("no NXinstrument"))?;
        let ig = file.group(&instrument)?;
        let detector = first(&ig, "NXdetector")?.ok_or_else(|| ferr("no NXdetector"))?;
        let beam = match first(&ig, "NXbeam")? {
            Some(b) => b,
            None => {
                // NXmx allows the beam under the sample.
                let sample = first(&eg, "NXsample")?.ok_or_else(|| ferr("no NXbeam"))?;
                first(&file.group(&sample)?, "NXbeam")?.ok_or_else(|| ferr("no NXbeam"))?
            }
        };
        let instrument_name = {
            let ig = file.group(&instrument)?;
            if let Some(s) = h5::attr_string(&ig, "short_name")? {
                Some(s)
            } else {
                let name_path = format!("{instrument}/name");
                if h5::exists(&file.root(), &name_path) {
                    let ds = file.dataset(&name_path)?;
                    match h5::attr_string(&ds, "short_name")? {
                        Some(s) => Some(s),
                        None => Some(h5::read_string(&ds)?),
                    }
                } else {
                    None
                }
            }
        };
        Ok(Nxmx {
            sample: first(&eg, "NXsample")?,
            attenuator: first(&ig, "NXattenuator")?,
            data: first(&eg, "NXdata")?,
            file,
            path,
            entry,
            detector,
            beam,
            instrument_name,
        })
    }

    /// The instrument name (`short_name` attribute or `name` dataset).
    pub fn instrument_name(&self) -> Option<&str> {
        self.instrument_name.as_deref()
    }

    /// FormatNXmxDLS: I03, I04, I24, VMXi and "Diamond Beamline …" / "DLS …" names.
    pub fn is_dls(&self) -> bool {
        let Some(n) = self.instrument_name() else {
            return false;
        };
        let l = n.to_lowercase();
        if ["i03", "i04", "i24", "vmxi"].contains(&l.as_str()) {
            return true;
        }
        if l.contains("ebic") {
            return false;
        }
        let u = n.to_uppercase();
        u.starts_with("DIAMOND BEAMLINE") || u.starts_with("DLS")
    }

    fn start_time(&self) -> Option<(i32, i32, i32, i32, i32, i32)> {
        read_scalar_string(&self.file, &format!("{}/start_time", self.entry))
            .ok()
            .flatten()
            .and_then(|s| parse_time(&s))
    }

    /// FormatNXmxDLS legacy detection (module data_size stored reversed).
    fn dls_legacy(&self) -> Result<bool> {
        if !self.is_dls() {
            return Ok(false);
        }
        let name = self.instrument_name().unwrap_or("").to_uppercase();
        let before =
            |cut: (i32, i32, i32, i32, i32, i32)| self.start_time().is_some_and(|t| t < cut);
        if name.contains("I03") {
            return Ok(before((2021, 9, 10, 13, 12, 0)));
        }
        if name.contains("I04") {
            return Ok(before((2021, 9, 14, 15, 3, 0)));
        }
        if name.contains("VMXM") {
            return Ok(before((2022, 1, 1, 1, 0, 0)));
        }
        if name.contains("VMXI") {
            let modules = self.modules()?;
            if let Some(m) = modules.first() {
                let size = h5::read_i64(&self.file.dataset(&format!("{m}/data_size"))?)?;
                return Ok(size == [2068, 2162]);
            }
        }
        Ok(false)
    }

    fn modules(&self) -> Result<Vec<String>> {
        Ok(
            h5::children_of_class(&self.file.group(&self.detector)?, "NXdetector_module")?
                .into_iter()
                .map(|g| g.name())
                .collect(),
        )
    }

    fn sample_depends_on(&self) -> Result<Option<String>> {
        let Some(sample) = &self.sample else {
            return Ok(None);
        };
        let p = format!("{sample}/depends_on");
        Ok(read_scalar_string(&self.file, &p)?
            .filter(|d| !d.is_empty() && d != ".")
            .map(|d| join_path(sample, &d)))
    }

    // -----------------------------------------------------------------------------------
    // Models

    /// `get_dxtbx_goniometer`. The scan-axis direction is flipped later for negative
    /// oscillations, as `FormatNXmx._start` does.
    fn goniometer(&self) -> Result<Option<Goniometer>> {
        let Some(top) = self.sample_depends_on()? else {
            return Ok(None);
        };
        let chain = dependency_chain(&self.file, Some(&top))?;
        let rot: Vec<&Axis> = chain.iter().filter(|a| a.is_rotation()).collect();
        if rot.is_empty() {
            return Err(ferr("sample dependency chain has no rotation axis"));
        }
        if rot.len() == 1 {
            return Ok(Some(Goniometer::single_axis(mcstas(rot[0].vector))));
        }
        let mut angles = Vec::new();
        for a in &rot {
            angles.push(a.values_in("deg")?[0]);
        }
        let scans: Vec<usize> = (0..rot.len()).filter(|&i| rot[i].is_varying()).collect();
        if scans.len() > 1 {
            return Err(ferr("only one scan axis is supported"));
        }
        let g = Goniometer::multi_axis(MultiAxis {
            axes: rot.iter().map(|a| mcstas(a.vector)).collect(),
            angles,
            names: rot
                .iter()
                .map(|a| a.path.rsplit('/').next().unwrap_or("").to_string())
                .collect(),
            scan_axis: scans.first().copied().unwrap_or(0),
        })
        .map_err(ferr)?;
        Ok(Some(g))
    }

    /// Wavelengths (Å), one per image or a single value.
    fn wavelengths(&self) -> Result<Vec<f64>> {
        let p = format!("{}/incident_wavelength", self.beam);
        let ds = self.file.dataset(&p)?;
        for w in ["incident_wavelength_weights", "incident_wavelength_weight"] {
            if h5::exists(&self.file.root(), &format!("{}/{w}", self.beam)) {
                return Err(ferr(
                    "polychromatic beams (wavelength spectra) are not supported",
                ));
            }
        }
        if h5::attr_string(&ds, "variant")?.is_some() {
            return Err(ferr("wavelength variants are not supported"));
        }
        let f = factor(h5::attr_string(&ds, "units")?.as_deref(), "angstrom")
            .map_err(|e| ferr(format!("{p}: {e}")))?;
        Ok(h5::read_f64(&ds)?.into_iter().map(|w| w * f).collect())
    }

    fn transmission(&self) -> Result<Option<f64>> {
        match &self.attenuator {
            Some(a) => read_scalar_f64(&self.file, &format!("{a}/attenuator_transmission")),
            None => Ok(None),
        }
    }

    fn beam(&self, wavelength: f64, transmission: Option<f64>) -> Beam {
        Beam {
            id: "monochromatic".into(),
            direction: [0.0, 0.0, 1.0],
            wavelength,
            divergence: 0.0,
            sigma_divergence: 0.0,
            polarization_normal: [0.0, 1.0, 0.0],
            polarization_fraction: 0.999,
            flux: 0.0,
            transmission: transmission.unwrap_or(1.0),
            probe: "x-ray".into(),
            s0_at_scan_points: Vec::new(),
            sample_to_source_distance: 0.0,
        }
    }

    /// `get_dxtbx_detector` (+ the DLS adjustments).
    fn detector(&self, wavelength: f64) -> Result<Detector> {
        let f = &self.file;
        let det = &self.detector;
        let modules = self.modules()?;
        if modules.is_empty() {
            return Err(ferr("NXdetector has no NXdetector_module"));
        }
        let dls = self.is_dls();
        let legacy = self.dls_legacy()?;
        let underload = match read_scalar_f64(f, &format!("{det}/underload_value"))? {
            Some(u) => u,
            // FormatNXmxDLS and FormatNXmxEigerFilewriter default it to 0.
            None if dls || self.eiger_filewriter() => 0.0,
            None => -(0x7FFF_FFFF as f64),
        };
        let overload =
            read_scalar_f64(f, &format!("{det}/saturation_value"))?.unwrap_or(0x7FFF_FFFF as f64);
        let material_raw =
            read_scalar_string(f, &format!("{det}/sensor_material"))?.unwrap_or_default();
        let material = match material_raw.as_str() {
            "Si" | "Silicon" => "Si",
            "CdTe" => "CdTe",
            "GaAs" => "GaAs",
            other => return Err(ferr(format!("Unknown material: {other}"))),
        };
        let thickness = quantity(f, &format!("{det}/sensor_thickness"), "mm")?
            .ok_or_else(|| ferr("no sensor_thickness"))?;
        let mu = mu_at_angstrom(material, wavelength).ok_or_else(|| {
            ferr(format!(
                "no attenuation data for {material} at {wavelength} Å"
            ))
        })?;
        let gain = match &self.data {
            Some(d) => {
                let p = format!("{d}/data_scale_factor");
                if h5::exists(&f.root(), &p) && f.dataset(&p)?.shape().is_empty() {
                    read_scalar_f64(f, &p)?.map(|s| 1.0 / s)
                } else {
                    None
                }
            }
            None => None,
        };
        let beam_center = (
            read_scalar_f64(f, &format!("{det}/beam_center_x"))?,
            read_scalar_f64(f, &format!("{det}/beam_center_y"))?,
        );

        let hierarchical = modules.len() > 1;
        let mut root = Group {
            data: PanelData::template(String::new(), ""),
            children: Vec::new(),
        };
        let mut panels = Vec::new();
        // Group paths from the root, for the hierarchical model.
        for m in &modules {
            let fast = Axis::load(f, &format!("{m}/fast_pixel_direction"))?;
            let slow = Axis::load(f, &format!("{m}/slow_pixel_direction"))?;
            let pixel_size = [fast.values_in("mm")?[0], slow.values_in("mm")?[0]];
            let data_size = self.module_data_size(m, legacy)?;
            if data_size.len() < 2 {
                return Err(ferr(format!("{m}/data_size: expected at least 2 values")));
            }
            let image_size = [
                data_size[data_size.len() - 1] as usize,
                data_size[data_size.len() - 2] as usize,
            ];
            let offset_origin = || -> Result<Vec3> {
                Ok(match (fast.offset_mm()?, slow.offset_mm()?) {
                    (Some(o), _) => o,
                    (None, Some(o)) => o,
                    _ => [0.0; 3],
                })
            };
            let (fast_axis, slow_axis, origin, group_path): (Vec3, Vec3, Vec3, Vec<usize>);
            if hierarchical {
                let mut path = Vec::new();
                if fast.depends_on.is_some() {
                    let chain = dependency_chain(f, fast.depends_on.as_deref())?;
                    let reversed: Vec<Axis> = chain.into_iter().rev().collect();
                    // Group consecutive transformations sharing an equipment_component.
                    let mut groups: Vec<Vec<Axis>> = Vec::new();
                    for t in reversed {
                        match (groups.last_mut(), &t.equipment_component) {
                            (Some(g), Some(ec))
                                if g.last().and_then(|x| x.equipment_component.as_ref())
                                    == Some(ec) =>
                            {
                                g.push(t)
                            }
                            _ => groups.push(vec![t]),
                        }
                    }
                    let mut node: &mut Group = &mut root;
                    for (k, tg) in groups.iter().enumerate() {
                        let name = tg.last().expect("non-empty").path.clone();
                        let a = cumulative(tg)?;
                        let o = mcstas(apply4(&a, [0.0, 0.0, 0.0, 1.0]));
                        let fa = mcstas(apply4(&a, [-1.0, 0.0, 0.0, 1.0]));
                        let sa = mcstas(apply4(&a, [0.0, 1.0, 0.0, 1.0]));
                        let frame = (
                            [fa[0] - o[0], fa[1] - o[1], fa[2] - o[2]],
                            [sa[0] - o[0], sa[1] - o[1], sa[2] - o[2]],
                            o,
                        );
                        if k == 0 {
                            node.data.fast_axis = frame.0;
                            node.data.slow_axis = frame.1;
                            node.data.origin = frame.2;
                            node.data.name = name;
                            continue;
                        }
                        let existing = node.children.iter().position(
                            |c| matches!(c, HierarchyChild::Group(g) if g.data.name == name),
                        );
                        let idx = match existing {
                            Some(i) => i,
                            None => {
                                let mut g = Group {
                                    data: PanelData::template(name, ""),
                                    children: Vec::new(),
                                };
                                g.data.fast_axis = frame.0;
                                g.data.slow_axis = frame.1;
                                g.data.origin = frame.2;
                                node.children.push(HierarchyChild::Group(Box::new(g)));
                                node.children.len() - 1
                            }
                        };
                        path.push(idx);
                        let HierarchyChild::Group(g) = &mut node.children[idx] else {
                            unreachable!()
                        };
                        node = g;
                    }
                }
                fast_axis = mcstas(fast.vector);
                slow_axis = mcstas(slow.vector);
                origin = mcstas(offset_origin()?);
                group_path = path;
            } else {
                let rotations = |axis: &Axis| -> Result<[[f64; 3]; 3]> {
                    let chain: Vec<Axis> = dependency_chain(f, axis.depends_on.as_deref())?
                        .into_iter()
                        .filter(|t| t.is_rotation())
                        .collect();
                    let a = cumulative(&chain)?;
                    Ok([
                        [a[0][0], a[0][1], a[0][2]],
                        [a[1][0], a[1][1], a[1][2]],
                        [a[2][0], a[2][1], a[2][2]],
                    ])
                };
                let rv = |r: [[f64; 3]; 3], v: Vec3| -> Vec3 {
                    [
                        r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
                        r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
                        r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
                    ]
                };
                fast_axis = mcstas(rv(rotations(&fast)?, fast.vector));
                slow_axis = mcstas(rv(rotations(&slow)?, slow.vector));
                let top = match &fast.depends_on {
                    Some(d) => Some(d.clone()),
                    None => {
                        let mo = Axis::load(f, &format!("{m}/module_offset"))?;
                        mo.depends_on
                    }
                };
                let a = cumulative(&dependency_chain(f, top.as_deref())?)?;
                let base = offset_origin()?;
                let mut o = mcstas([base[0] + a[0][3], base[1] + a[1][3], base[2] + a[2][3]]);
                if o[0] == 0.0
                    && o[1] == 0.0
                    && let (Some(bx), Some(by)) = beam_center
                    && bx != 0.0
                    && by != 0.0
                {
                    for i in 0..3 {
                        o[i] -= bx * pixel_size[0] * fast_axis[i];
                        o[i] -= by * pixel_size[1] * slow_axis[i];
                    }
                }
                origin = o;
                group_path = Vec::new();
            }
            let mut p = PanelData::template(m.clone(), "SENSOR_PAD");
            p.fast_axis = fast_axis;
            p.slow_axis = slow_axis;
            p.origin = origin;
            p.pixel_size = pixel_size;
            p.image_size = image_size;
            p.trusted_range = [underload, overload];
            p.thickness = thickness;
            p.material = material.into();
            p.mu = mu;
            p.px_mm_strategy = PxMmStrategy::ParallaxCorrectedPxMmStrategy;
            if let Some(g) = gain {
                p.gain = g;
            }
            panels.push(p);
            // Attach the panel to its group.
            let mut node: &mut Group = &mut root;
            for &i in &group_path {
                let HierarchyChild::Group(g) = &mut node.children[i] else {
                    unreachable!()
                };
                node = g;
            }
            node.children.push(HierarchyChild::Panel {
                panel: panels.len() - 1,
            });
        }
        Ok(Detector {
            panels,
            hierarchy: root,
        })
    }

    /// `get_dxtbx_scan`: `(num_images, oscillation (start, width) in degrees, rotation?)`.
    fn scan_axis(&self) -> Result<Option<(usize, f64, f64)>> {
        let Some(top) = self.sample_depends_on()? else {
            return Ok(None);
        };
        let chain = dependency_chain(&self.file, Some(&top))?;
        let axis = chain
            .iter()
            .find(|t| t.is_rotation() && t.is_varying())
            .or_else(|| chain.iter().find(|t| t.is_varying()))
            .unwrap_or(&chain[0]);
        let n = axis.values.len();
        if !axis.is_rotation() {
            return Ok(Some((n, 0.0, 0.0)));
        }
        let vals = axis.values_in("deg")?;
        let start = vals[0];
        let steps: Vec<f64> = if let Some(end) = &axis.end {
            let f = factor(axis.units.as_deref(), "deg").map_err(ferr)?;
            end.iter().zip(&vals).map(|(e, v)| e * f - v).collect()
        } else if n > 1 {
            vals.windows(2).map(|w| w[1] - w[0]).collect()
        } else {
            vec![0.0]
        };
        Ok(Some((n, start, median(&steps))))
    }

    fn frame_time(&self) -> Result<Option<f64>> {
        quantity(&self.file, &format!("{}/frame_time", self.detector), "s")
    }

    /// Path of the image dataset (NXdata `signal`, else its first dataset by name).
    pub fn data_path(&self) -> Result<String> {
        let Some(d) = &self.data else {
            return Err(ferr("no NXdata"));
        };
        let g = self.file.group(d)?;
        let signal = h5::attr_string(&g, "signal")?;
        let name = match signal {
            Some(s) if g.dataset(&s).is_ok() => s,
            _ => {
                let mut names = g.member_names().map_err(|e| ferr(e.to_string()))?;
                names.sort();
                names
                    .into_iter()
                    .find(|n| g.dataset(n).is_ok())
                    .ok_or_else(|| ferr("empty NXdata"))?
            }
        };
        Ok(join_path(d, &name))
    }

    /// Whether dxtbx reads this file as `FormatNXmxEigerFilewriter`.
    fn eiger_filewriter(&self) -> bool {
        let p = format!("{}/detectorSpecific/eiger_fw_version", self.detector);
        h5::exists(&self.file.root(), &p)
    }

    /// A module's `data_size`, slow then fast, as the dxtbx format class reads it:
    /// reversed for legacy DLS files; for Eiger filewriter files
    /// (`FormatNXmxEigerFilewriter._get_nxmx`), swapped when it is a known Eiger module
    /// shape written (fast, slow) by some firmware, and an error when not a known shape.
    fn module_data_size(&self, module: &str, legacy: bool) -> Result<Vec<i64>> {
        let mut size = h5::read_i64(&self.file.dataset(&format!("{module}/data_size"))?)?;
        if legacy {
            size.reverse();
        }
        if self.eiger_filewriter() && !self.is_dls() {
            if let [a, b] = size[..]
                && EIGER_MODULES_SLOW_FAST.contains(&(b, a))
            {
                size.reverse();
            }
            if !matches!(size[..], [a, b] if EIGER_MODULES_SLOW_FAST.contains(&(a, b))) {
                return Err(ferr(format!(
                    "{module}/data_size: unknown Eiger module size {size:?}"
                )));
            }
        }
        Ok(size)
    }

    /// The image datasets, concatenated in this order. Eiger filewriter files
    /// (`FormatNXmxEigerFilewriter`) write no VDS: every NXdata member whose name starts
    /// with `data_` and six digits (dxtbx's `DATA_FILE_RE.match`), sorted by name, each
    /// usually an external link to one data file. Otherwise the one [`Self::data_path`].
    pub fn data_paths(&self) -> Result<Vec<String>> {
        if self.eiger_filewriter()
            && let Some(d) = &self.data
        {
            let g = self.file.group(d)?;
            let mut names: Vec<String> = g
                .member_names()
                .map_err(|e| ferr(e.to_string()))?
                .into_iter()
                .filter(|n| {
                    n.strip_prefix("data_").is_some_and(|r| {
                        r.len() >= 6 && r.bytes().take(6).all(|b| b.is_ascii_digit())
                    })
                })
                .collect();
            names.sort();
            if !names.is_empty() {
                return Ok(names.iter().map(|n| join_path(d, n)).collect());
            }
        }
        Ok(vec![self.data_path()?])
    }

    /// Number of images in the data.
    fn data_images(&self) -> Result<usize> {
        let mut n = 0;
        for path in self.data_paths()? {
            let ds = self.file.dataset(&path)?;
            n += ds.shape().first().copied().unwrap_or(0);
        }
        Ok(n)
    }

    /// The bit depth dxtbx uses to map the top two values to -1/-2 (ingest §4), following
    /// the format class dxtbx picks: FormatNXmxDLS takes `bit_depth_readout`, or for
    /// legacy files the meta file's `/_dectris/bit_depth_image` (16 if absent);
    /// FormatNXmxEigerFilewriter prefers `bit_depth_image`; plain FormatNXmx takes
    /// `bit_depth_readout`. `None` means no mapping.
    pub fn bit_depth(&self) -> Result<Option<u32>> {
        let read = |name: &str| -> Result<Option<u32>> {
            Ok(
                read_scalar_f64(&self.file, &format!("{}/{name}", self.detector))?
                    .map(|v| v as u32),
            )
        };
        if self.is_dls() {
            if self.dls_legacy()? {
                let from_meta = self.meta_file().and_then(|m| {
                    let f = File::open(&m).ok()?;
                    read_scalar_f64(&f, "/_dectris/bit_depth_image").ok()?
                });
                return Ok(Some(from_meta.map_or(16, |v| v as u32)));
            }
            return read("bit_depth_readout");
        }
        if self.eiger_filewriter()
            && let Some(b) = read("bit_depth_image")?
            && b != 0
        {
            return Ok(Some(b));
        }
        read("bit_depth_readout")
    }

    /// The DLS `_meta.h5` file (dxtbx `find_meta_filename`): the target of an external
    /// link whose file stem ends in `meta`, else `<stem without _master>_meta.h5`.
    pub fn meta_file(&self) -> Option<PathBuf> {
        let dir = self.path.parent()?;
        for (_, _, f) in h5::external_links(&self.file) {
            let p = dir.join(&f);
            if p.file_stem()
                .is_some_and(|s| s.to_string_lossy().ends_with("meta"))
            {
                return Some(p);
            }
        }
        let stem = self.path.file_stem()?.to_string_lossy().into_owned();
        let p = dir.join(format!(
            "{}_meta.h5",
            stem.strip_suffix("_master").unwrap_or(&stem)
        ));
        p.is_file().then_some(p)
    }

    /// The Eiger filewriter's own pixel mask (`detectorSpecific/pixel_mask`), `true`
    /// where 0, row-major: module gaps and dead pixels. Not part of dxtbx's static mask
    /// (which reads only the NXmx `pixel_mask`); for consumers that never see the
    /// images, whose gap pixels otherwise fail the trusted range. `None` if absent.
    pub fn filewriter_pixel_mask(&self) -> Result<Option<Vec<bool>>> {
        let path = format!("{}/detectorSpecific/pixel_mask", self.detector);
        if !h5::exists(&self.file.root(), &path) {
            return Ok(None);
        }
        let ds = self.file.dataset(&path)?;
        if ds.shape().len() != 2 || ds.shape().contains(&0) {
            return Ok(None);
        }
        Ok(Some(
            h5::read_i64(&ds)?.into_iter().map(|v| v == 0).collect(),
        ))
    }

    /// dxtbx's static mask (`dxtbx.nexus.get_static_mask`): per module, in panel order,
    /// `true` where `pixel_mask == 0`, row-major over the module's `data_size`. `None`
    /// without a (non-empty) pixel mask, and for legacy DLS files whose mask shape does
    /// not match the first module (FormatNXmxDLS ignores it there).
    pub fn static_mask(&self) -> Result<Option<Vec<Vec<bool>>>> {
        let path = format!("{}/pixel_mask", self.detector);
        if !h5::exists(&self.file.root(), &path) {
            return Ok(None);
        }
        let ds = self.file.dataset(&path)?;
        let shape = ds.shape();
        if shape.is_empty() || shape.contains(&0) {
            return Ok(None);
        }
        let legacy = self.dls_legacy()?;
        let mut slices = Vec::new();
        for m in self.modules()? {
            let size = self.module_data_size(&m, legacy)?;
            let origin_path = format!("{m}/data_origin");
            let origin = if h5::exists(&self.file.root(), &origin_path) {
                h5::read_i64(&self.file.dataset(&origin_path)?)?
            } else {
                vec![0; size.len()]
            };
            if legacy && slices.is_empty() && shape.iter().map(|&x| x as i64).ne(size.clone()) {
                return Ok(None);
            }
            slices.push((origin, size));
        }
        let values = h5::read_i64(&ds)?;
        // Row-major strides of the mask.
        let mut strides = vec![1usize; shape.len()];
        for d in (0..shape.len().saturating_sub(1)).rev() {
            strides[d] = strides[d + 1] * shape[d + 1];
        }
        let mut out = Vec::with_capacity(slices.len());
        for (origin, size) in slices {
            // As numpy `pixel_mask[slices]`: one slice per data_origin entry, leading
            // dimensions first; dimensions beyond them are taken whole.
            if origin.len() != size.len() || origin.len() > shape.len() {
                return Err(ferr(format!(
                    "{path}: shape {shape:?} does not match module data_origin {origin:?} / \
                     data_size {size:?}"
                )));
            }
            let ranges: Vec<(usize, usize)> = (0..shape.len())
                .map(|d| match origin.get(d) {
                    Some(&o) => {
                        let o = o.max(0) as usize;
                        (o.min(shape[d]), (o + size[d].max(0) as usize).min(shape[d]))
                    }
                    None => (0, shape[d]),
                })
                .collect();
            let n: usize = ranges.iter().map(|(a, b)| b - a).product();
            let mut mask = Vec::with_capacity(n);
            if n > 0 {
                let mut idx: Vec<usize> = ranges.iter().map(|r| r.0).collect();
                'outer: loop {
                    let off: usize = idx.iter().zip(&strides).map(|(i, s)| i * s).sum();
                    mask.push(values[off] == 0);
                    for d in (0..idx.len()).rev() {
                        idx[d] += 1;
                        if idx[d] < ranges[d].1 {
                            continue 'outer;
                        }
                        idx[d] = ranges[d].0;
                    }
                    break;
                }
            }
            out.push(mask);
        }
        Ok(Some(out))
    }

    /// The open master file.
    pub fn file(&self) -> &File {
        &self.file
    }

    /// FormatNXmxDLS16MI03: two known-bad modules masked for 2021-04-22..2021-06-22.
    fn i03_bad_module_masks(&self, detector: &mut Detector) {
        let name = self.instrument_name().unwrap_or("").to_uppercase();
        if name != "DIAMOND BEAMLINE I03" && name != "DLS I03" {
            return;
        }
        let Some(t) = self.start_time() else { return };
        if !(t > (2021, 4, 22, 0, 0, 0) && t <= (2021, 6, 22, 0, 0, 0)) {
            return;
        }
        let (nx, ny, dx, dy) = (1028i64, 512i64, 12i64, 38i64);
        let p = &mut detector.panels[0];
        let bad: &[(i64, i64)] = if p.image_size == [4148, 4362] {
            &[(2, 5), (3, 5)]
        } else {
            &[(1, 3)]
        };
        for &(c, r) in bad {
            p.mask.push([
                (nx + dx) * c,
                (ny + dy) * r,
                (nx + dx) * c + nx,
                (ny + dy) * r + ny,
            ]);
        }
    }

    /// Build the experiment list `dials.import` produces (with
    /// `convert_stills_to_sequences=True` for stills).
    pub fn experiments(&self) -> Result<ExperimentList> {
        let wavelengths = self.wavelengths()?;
        let w0 = *wavelengths
            .first()
            .ok_or_else(|| ferr("empty incident_wavelength"))?;
        let transmission = self.transmission()?;
        let mut detector = self.detector(w0)?;
        self.i03_bad_module_masks(&mut detector);
        let beam0 = self.beam(w0, transmission);
        // FormatNXmx: a single panel facing the beam upstream of the sample is inverted.
        if detector.panels.len() == 1 {
            let p = &detector.panels[0];
            let n = p.normal();
            let x = beam0.direction;
            let dot = n[0] * x[0] + n[1] * x[1] + n[2] * x[2];
            let doto = p.origin[0] * x[0] + p.origin[1] * x[1] + p.origin[2] * x[2];
            if dot.abs() > 0.99 && doto > 0.0 {
                detector.panels[0].origin[2] = -detector.panels[0].origin[2];
            }
        }
        let mut goniometer = self.goniometer()?;
        let scan = self.scan_axis()?;
        let frame_time = self.frame_time()?;
        let template = self.path.to_string_lossy().into_owned();
        let mut list = ExperimentList::default();
        list.detectors.push(detector);

        match (scan, goniometer.as_mut()) {
            (Some((n, mut start, mut width)), Some(g)) => {
                if width < 0.0 {
                    start = -start;
                    width = -width;
                    if let Some(m) = &mut g.multi_axis {
                        let a = &mut m.axes[m.scan_axis];
                        *a = [-a[0], -a[1], -a[2]];
                    }
                    let flipped = match g.multi_axis.clone() {
                        Some(m) => Goniometer::multi_axis(m).map_err(ferr)?,
                        None => Goniometer::single_axis([
                            -g.rotation_axis[0],
                            -g.rotation_axis[1],
                            -g.rotation_axis[2],
                        ]),
                    };
                    *g = flipped;
                }
                let exposure: Vec<f64> = vec![frame_time.unwrap_or(0.0); n];
                let epochs: Vec<f64> = (0..n)
                    .map(|i| i as f64 * frame_time.unwrap_or(0.0))
                    .collect();
                list.goniometers.push(g.clone());
                list.beams.push(beam0);
                list.imagesets
                    .push(ImageSequence::new(template, Some((0..n).collect())));
                if width != 0.0 {
                    // Rotation: one experiment over the sweep.
                    let mut props = std::collections::BTreeMap::new();
                    props.insert("epochs".into(), Column::Float(epochs));
                    props.insert("exposure_time".into(), Column::Float(exposure));
                    props.insert(
                        "oscillation".into(),
                        Column::Float((0..n).map(|i| start + i as f64 * width).collect()),
                    );
                    list.scans.push(Scan {
                        image_range: [1, n as i64],
                        batch_offset: 0,
                        properties: props,
                        valid_image_ranges: Map::new(),
                    });
                    list.experiments.push(experiment(Some(0), 0, 0));
                } else {
                    // Still sequence: one experiment per image, sharing beam and goniometer.
                    for i in 0..n {
                        let mut s = Scan::still(i as i64 + 1, epochs[i], exposure[i]);
                        s.properties
                            .insert("oscillation".into(), Column::Float(vec![start]));
                        list.scans.push(s);
                        list.experiments.push(experiment(Some(0), i, 0));
                    }
                }
            }
            _ => {
                // No goniometer or scan: still images, converted to a still sequence as
                // dials.import does (per-image beams, a default goniometer).
                let n = self.data_images()?;
                list.goniometers
                    .push(Goniometer::single_axis([0.0, 1.0, 0.0]));
                let mut iset = ImageSequence::new(template, Some((0..n).collect()));
                iset.params.insert("lazy".into(), Value::Bool(false));
                list.imagesets.push(iset);
                for i in 0..n {
                    let w = if wavelengths.len() > 1 {
                        wavelengths[i]
                    } else {
                        w0
                    };
                    list.beams.push(self.beam(w, transmission));
                    list.scans.push(Scan::still(i as i64 + 1, 0.0, 0.0));
                    list.experiments.push(experiment(Some(i), i, 0));
                }
            }
        }
        Ok(list)
    }
}

fn experiment(beam: Option<usize>, scan: usize, imageset: usize) -> Experiment {
    Experiment {
        identifier: crate::identifier::new(),
        beam,
        detector: Some(0),
        goniometer: Some(0),
        scan: Some(scan),
        crystal: None,
        profile: None,
        scaling_model: None,
        imageset: Some(imageset),
    }
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
}

// ---------------------------------------------------------------------------------------
// Writing a masked copy

/// NXdetector `pixel_mask` bit 3: over-responding (hot) pixel.
pub const PIXEL_MASK_OVER_RESPONDING: u32 = 1 << 3;

/// Copy the NeXus master file `input` to `output` and set `bit` in its detector
/// `pixel_mask` at the pixels where `extra` is `true` (`shape` = `(slow, fast)`, one
/// panel), creating the mask if there is none. dxtbx and quicken read a nonzero
/// `pixel_mask` value as a masked pixel. Relative external links are made absolute so
/// that the copy reads the same data from another directory; a VDS with relative source
/// file names is refused there. Returns the number of masked pixels in the result.
pub fn write_masked_copy(
    input: &Path,
    output: &Path,
    extra: &[bool],
    shape: (usize, usize),
    bit: u32,
) -> Result<usize> {
    let (h, w) = shape;
    if extra.len() != h * w {
        return Err(ferr(format!(
            "mask of {} pixels for a {w} × {h} detector",
            extra.len()
        )));
    }
    let input =
        std::fs::canonicalize(input).map_err(|e| ferr(format!("{}: {e}", input.display())))?;
    let in_dir = input.parent().unwrap_or(Path::new("/")).to_path_buf();
    if std::fs::canonicalize(output).is_ok_and(|o| o == input) {
        return Err(ferr("the output would overwrite the input"));
    }
    let detector = Nxmx::open(&input)?.detector;
    std::fs::copy(&input, output).map_err(|e| ferr(format!("{}: {e}", output.display())))?;
    let out_dir = std::fs::canonicalize(output)
        .map_err(|e| ferr(format!("{}: {e}", output.display())))?
        .parent()
        .unwrap_or(Path::new("/"))
        .to_path_buf();
    let result = (|| -> Result<usize> {
        let f = hdf5::File::open_rw(output).map_err(|e| ferr(e.to_string()))?;
        let file = File {
            inner: f.clone(),
            path: output.to_path_buf(),
        };
        if out_dir != in_dir {
            check_vds_sources(&file.root(), 0)?;
            for (group, name, target) in h5::external_links(&file) {
                if Path::new(&target).is_absolute() {
                    continue;
                }
                let g = file.group(&group)?;
                let (_, obj) = h5::external_link(&g, &name)
                    .ok_or_else(|| ferr(format!("{group}/{name}: unreadable external link")))?;
                let abs = in_dir.join(&target);
                let he = |e: hdf5::Error| ferr(format!("{group}/{name}: {e}"));
                g.unlink(&name).map_err(he)?;
                g.link_external(&abs.to_string_lossy(), &obj, &name)
                    .map_err(he)?;
            }
        }
        let path = format!("{detector}/pixel_mask");
        let (dims, mut values): (Vec<usize>, Vec<u32>) = if h5::exists(&file.root(), &path) {
            let ds = file.dataset(&path)?;
            let dims = ds.shape();
            if dims.iter().product::<usize>() != h * w || !dims.ends_with(&[h, w]) {
                return Err(ferr(format!(
                    "{path}: shape {dims:?} is not the {w} × {h} detector"
                )));
            }
            let v = h5::read_i64(&ds)?;
            (dims, v.into_iter().map(|x| x as u32).collect())
        } else {
            (vec![h, w], vec![0; h * w])
        };
        for (v, &e) in values.iter_mut().zip(extra) {
            if e {
                *v |= bit;
            }
        }
        let g = file.group(&detector)?;
        let he = |e: hdf5::Error| ferr(format!("{path}: {e}"));
        if g.link_exists("pixel_mask") {
            g.unlink("pixel_mask").map_err(he)?;
        }
        let mut b = g.new_dataset::<u32>().shape(dims.clone());
        if hdf5::filters::deflate_available() {
            let mut chunk = dims.clone();
            if let Some(c) = chunk.first_mut().filter(|_| dims.len() > 2) {
                *c = 1;
            }
            b = b.chunk(chunk).deflate(4);
        }
        let ds = b.create("pixel_mask").map_err(he)?;
        ds.write_raw(&values).map_err(he)?;
        Ok(values.iter().filter(|&&v| v != 0).count())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(output);
    }
    result
}

/// Refuse VDS datasets whose source file names are relative (other than the VDS's own
/// file, `.`): a copy in another directory would not find them.
fn check_vds_sources(g: &hdf5::Group, depth: usize) -> Result<()> {
    if depth > 16 {
        return Ok(());
    }
    for n in g.member_names().map_err(|e| ferr(e.to_string()))? {
        if h5::external_link(g, &n).is_some() {
            continue;
        }
        if let Ok(child) = g.group(&n) {
            check_vds_sources(&child, depth + 1)?;
        } else if let Ok(ds) = g.dataset(&n)
            && h5::chunk::layout(&ds)? == h5::chunk::Layout::Virtual
        {
            for m in h5::chunk::virtual_mappings(&ds)? {
                if m.file != "." && Path::new(&m.file).is_relative() {
                    return Err(ferr(format!(
                        "{}: a VDS with relative source file {:?}; write the copy beside \
                         the input",
                        ds.name(),
                        m.file
                    )));
                }
            }
        }
    }
    Ok(())
}
