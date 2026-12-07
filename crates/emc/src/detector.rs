//! The detector table (docs/quicken-emc-plan.md, Design §Inputs): one entry per usable
//! pixel, sorted by |q|, with its scattering vector and intensity correction.
//!
//! `q_i = s1_i − s0` (Å⁻¹, lab frame) at the pixel centre `(x + 0.5, y + 0.5)`, with
//! the pixel mapped to millimetres as dxtbx does (parallax corrected when the panel's
//! `px_mm_strategy` is), then to the lab by `get_lab_coord`. `c_i` = relative solid
//! angle × polarisation × absorption efficiency. Entries are in ascending |q| (ties by
//! pixel), so a stage that uses data to some resolution reads a prefix of the table,
//! and of every frame's sorted entries.

use dx2rs::model::detector::{Group, HierarchyChild, Panel};
use dx2rs::{Beam, Detector};
use quicken_index::detector::{Geometry, Panel as IndexPanel};
use rayon::prelude::*;

/// The table of usable pixels.
#[derive(Debug, Clone, PartialEq)]
pub struct DetectorTable {
    /// The beam vector (Å⁻¹), `|s0| = 1/λ`.
    pub s0: [f64; 3],
    pub wavelength: f64,
    /// `[fast, slow]` of the single panel's image.
    pub image_size: [usize; 2],
    /// Image pixel (`y·width + x`) of each entry.
    pub pixel: Vec<u32>,
    /// `s1 − s0` (Å⁻¹, lab frame).
    pub q: Vec<[f64; 3]>,
    /// `|q|` (Å⁻¹), ascending.
    pub q_len: Vec<f64>,
    /// Relative solid angle × polarisation × efficiency.
    pub correction: Vec<f64>,
    /// Image pixel → entry, `u32::MAX` where the pixel is not in the table.
    pub lookup: Vec<u32>,
}

/// One table entry while building: pixel, q, |q|, correction.
type Entry = (u32, [f64; 3], f64, f64);

/// The polarisation factor (DIALS `lp_correction`'s denominator, without Lorentz).
fn polarisation(s0: [f64; 3], pn: [f64; 3], pf: f64, s1_unit: [f64; 3]) -> f64 {
    let s0_len = dot(s0, s0).sqrt();
    let p1 = dot(pn, s1_unit).powi(2);
    let p2 = (1.0 - 2.0 * pf) * (1.0 - p1);
    let p3 = (dot(s1_unit, s0) / s0_len).powi(2);
    let p4 = pf * (1.0 + p3);
    p2 + p4
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Compose the parent-local frames in a serialized detector into lab frames.
fn lab_panels(detector: &Detector) -> Result<Vec<Panel>, String> {
    use crate::quaternion::{M3, mat_mul, mat_vec, transpose};
    fn place(
        group: &Group,
        parent_origin: [f64; 3],
        parent_basis: M3,
        panel_data: &[Panel],
        placed: &mut [Option<Panel>],
    ) -> Result<(), String> {
        let fast = group.data.fast_axis;
        let slow = group.data.slow_axis;
        let basis = mat_mul(&parent_basis, &transpose(&[fast, slow, cross(fast, slow)]));
        let local_origin = mat_vec(&parent_basis, group.data.origin);
        let origin = std::array::from_fn(|a| parent_origin[a] + local_origin[a]);
        for child in &group.children {
            match child {
                HierarchyChild::Group(subgroup) => {
                    place(subgroup, origin, basis, panel_data, placed)?
                }
                &HierarchyChild::Panel { panel } => {
                    let mut p = panel_data
                        .get(panel)
                        .ok_or("invalid detector panel reference")?
                        .clone();
                    let local_origin = mat_vec(&basis, p.origin);
                    p.origin = std::array::from_fn(|a| origin[a] + local_origin[a]);
                    p.fast_axis = mat_vec(&basis, p.fast_axis);
                    p.slow_axis = mat_vec(&basis, p.slow_axis);
                    if placed[panel].replace(p).is_some() {
                        return Err("duplicate detector panel reference".into());
                    }
                }
            }
        }
        Ok(())
    }

    let mut placed = vec![None; detector.panels.len()];
    place(
        &detector.hierarchy,
        [0.; 3],
        [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        &detector.panels,
        &mut placed,
    )?;
    // A panel with no hierarchy reference is serialized in lab coordinates.
    Ok(placed
        .into_iter()
        .zip(&detector.panels)
        .map(|(p, original)| p.unwrap_or_else(|| original.clone()))
        .collect())
}

impl DetectorTable {
    /// Build the table for a single-panel detector. `static_mask` (row-major, `true` =
    /// usable; `None` = all) is the file's pixel mask with the panel's mask rectangles
    /// (dx2rs `PanelData::static_mask`). Pixels outside `d_max ≥ d ≥ d_min` (Å) are
    /// left out; `None` means no limit.
    pub fn build(
        detector: &Detector,
        beam: &Beam,
        static_mask: Option<&[bool]>,
        d_min: Option<f64>,
        d_max: Option<f64>,
    ) -> Result<DetectorTable, String> {
        let [panel] = &detector.panels[..] else {
            return Err(format!(
                "single-panel detectors only (this one has {})",
                detector.panels.len()
            ));
        };
        Self::build_panel(panel, beam, static_mask, d_min, d_max)
    }

    fn build_panel(
        panel: &Panel,
        beam: &Beam,
        static_mask: Option<&[bool]>,
        d_min: Option<f64>,
        d_max: Option<f64>,
    ) -> Result<Self, String> {
        let [w, h] = panel.image_size;
        if static_mask.is_some_and(|m| m.len() != w * h) {
            return Err("the static mask is not the panel's size".into());
        }
        let s0 = beam.s0();
        let wavelength = beam.wavelength;
        let parallax = match panel.px_mm_strategy {
            dx2rs::PxMmStrategy::ParallaxCorrectedPxMmStrategy => Some((panel.mu, panel.thickness)),
            dx2rs::PxMmStrategy::SimplePxMmStrategy => None,
        };
        let geo = IndexPanel::new(
            panel.origin,
            panel.fast_axis,
            panel.slow_axis,
            panel.pixel_size,
            panel.image_size,
            parallax,
        )?;
        let mut normal = cross(panel.fast_axis, panel.slow_axis);
        let nl = dot(normal, normal).sqrt();
        normal = normal.map(|v| v / nl);
        // Solid angle relative to a pixel at normal incidence at the panel's distance.
        let distance = dot(panel.origin, normal).abs();
        let (mu, t0) = (panel.mu, panel.thickness);
        let pn = beam.polarization_normal;
        let pf = beam.polarization_fraction;
        let q_min = d_max.map_or(0.0, |d| 1.0 / d);
        let q_max = d_min.map_or(f64::INFINITY, |d| 1.0 / d);

        let rows: Vec<Vec<Entry>> = (0..h)
            .into_par_iter()
            .map(|y| {
                let mut row = Vec::with_capacity(w);
                for x in 0..w {
                    let i = y * w + x;
                    if static_mask.is_some_and(|m| !m[i]) {
                        continue;
                    }
                    let mm = geo.px_to_mm([x as f64 + 0.5, y as f64 + 0.5]);
                    let lab = geo.mm_to_lab(mm);
                    let r = dot(lab, lab).sqrt();
                    let unit = lab.map(|v| v / r);
                    let q = [
                        unit[0] / wavelength - s0[0],
                        unit[1] / wavelength - s0[1],
                        unit[2] / wavelength - s0[2],
                    ];
                    let ql = dot(q, q).sqrt();
                    if ql < q_min || ql > q_max {
                        continue;
                    }
                    let cos_a = dot(unit, normal).abs();
                    let omega = cos_a * (distance / r).powi(2);
                    let eff = if mu > 0.0 && t0 > 0.0 {
                        1.0 - (-mu * t0 / cos_a).exp()
                    } else {
                        1.0
                    };
                    let c = omega * polarisation(s0, pn, pf, unit) * eff;
                    row.push((i as u32, q, ql, c));
                }
                row
            })
            .collect();
        let mut entries: Vec<Entry> = rows.into_iter().flatten().collect();
        entries.par_sort_by(|a, b| a.2.total_cmp(&b.2).then(a.0.cmp(&b.0)));
        let mut table = DetectorTable {
            s0,
            wavelength,
            image_size: [w, h],
            pixel: entries.iter().map(|e| e.0).collect(),
            q: entries.iter().map(|e| e.1).collect(),
            q_len: entries.iter().map(|e| e.2).collect(),
            correction: entries.iter().map(|e| e.3).collect(),
            lookup: Vec::new(),
        };
        table.build_lookup();
        Ok(table)
    }

    /// A synthetic table for any detector in an experiment list. Multi-panel
    /// pixel IDs use contiguous panel offsets and the logical image is one row.
    /// Corrections use the first panel's normal-incidence solid angle as the
    /// reference so different distances and pixel areas share one scale.
    pub fn for_simulation(detector: &Detector, beam: &Beam, d_min: f64) -> Result<Self, String> {
        let panels = lab_panels(detector)?;
        let first = panels.first().ok_or("detector has no panels")?;
        if panels.len() == 1 {
            let mask = first.static_mask(None)?;
            return Self::build_panel(first, beam, mask.as_deref(), Some(d_min), None);
        }
        let normal_solid_angle = |panel: &dx2rs::Panel| {
            let normal = cross(panel.fast_axis, panel.slow_axis);
            let distance = dot(panel.origin, normal).abs() / dot(normal, normal).sqrt();
            panel.pixel_size[0] * panel.pixel_size[1] / distance.powi(2)
        };
        let reference = normal_solid_angle(first);
        let mut offset = 0u32;
        let mut entries = Vec::new();
        for panel in &panels {
            let size = panel.image_size[0]
                .checked_mul(panel.image_size[1])
                .and_then(|n| u32::try_from(n).ok())
                .ok_or("synthetic panel too large")?;
            let end = offset
                .checked_add(size)
                .ok_or("synthetic detector too large")?;
            let relative_solid_angle = normal_solid_angle(panel) / reference;
            if !relative_solid_angle.is_finite() || relative_solid_angle <= 0. {
                return Err("invalid panel solid angle".into());
            }
            let mask = panel.static_mask(None)?;
            let table = Self::build_panel(panel, beam, mask.as_deref(), Some(d_min), None)?;
            entries.extend((0..table.len()).map(|i| {
                (
                    table.pixel[i] + offset,
                    table.q[i],
                    table.q_len[i],
                    table.correction[i] * relative_solid_angle,
                )
            }));
            offset = end;
        }
        entries.par_sort_by(|a, b| a.2.total_cmp(&b.2).then(a.0.cmp(&b.0)));
        Self::from_parts(
            beam.s0(),
            [offset as usize, 1],
            entries.iter().map(|e| e.0).collect(),
            entries.iter().map(|e| e.1).collect(),
            entries.iter().map(|e| e.3).collect(),
        )
    }

    /// A table from its parts (synthetic detectors, and reading a store). Entries
    /// must be in ascending |q|.
    pub fn from_parts(
        s0: [f64; 3],
        image_size: [usize; 2],
        pixel: Vec<u32>,
        q: Vec<[f64; 3]>,
        correction: Vec<f64>,
    ) -> Result<DetectorTable, String> {
        if q.len() != pixel.len() || correction.len() != pixel.len() {
            return Err("detector table columns differ in length".into());
        }
        let q_len: Vec<f64> = q.iter().map(|v| dot(*v, *v).sqrt()).collect();
        if q_len.windows(2).any(|w| w[0] > w[1]) {
            return Err("detector table entries are not in ascending |q|".into());
        }
        let n_pix = image_size[0] * image_size[1];
        if pixel.iter().any(|&p| p as usize >= n_pix) {
            return Err("detector table pixel outside the image".into());
        }
        let mut table = DetectorTable {
            s0,
            wavelength: 1.0 / dot(s0, s0).sqrt(),
            image_size,
            pixel,
            q,
            q_len,
            correction,
            lookup: Vec::new(),
        };
        table.build_lookup();
        Ok(table)
    }

    fn build_lookup(&mut self) {
        let mut lookup = vec![u32::MAX; self.image_size[0] * self.image_size[1]];
        for (k, &p) in self.pixel.iter().enumerate() {
            lookup[p as usize] = k as u32;
        }
        self.lookup = lookup;
    }

    pub fn len(&self) -> usize {
        self.pixel.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pixel.is_empty()
    }

    /// The number of entries with `d ≥ d_min` (`|q| ≤ 1/d_min`): the prefix a stage
    /// limited to `d_min` uses.
    pub fn prefix_for(&self, d_min: f64) -> usize {
        let q = 1.0 / d_min;
        self.q_len.partition_point(|&v| v <= q)
    }
}

/// The geometry `quicken-index` maps spot centroids with, for the same panel.
pub fn index_geometry(detector: &Detector, beam: &Beam) -> Result<Geometry, String> {
    let panels = detector
        .panels
        .iter()
        .map(|p| {
            let parallax = match p.px_mm_strategy {
                dx2rs::PxMmStrategy::ParallaxCorrectedPxMmStrategy => Some((p.mu, p.thickness)),
                dx2rs::PxMmStrategy::SimplePxMmStrategy => None,
            };
            IndexPanel::new(
                p.origin,
                p.fast_axis,
                p.slow_axis,
                p.pixel_size,
                p.image_size,
                parallax,
            )
        })
        .collect::<Result<_, _>>()?;
    Ok(Geometry {
        s0: beam.s0(),
        panels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simulation_flattens_panels_on_one_solid_angle_scale() {
        let list = dx2rs::serialize::from_str(
            include_str!("../../dx2rs/tests/data/sacla_still_sequence.expt"),
            None,
        )
        .unwrap();
        let expt = &list.experiments[0];
        let beam = list.beam(expt).unwrap();
        let mut detector = list.detector(expt).unwrap().clone();
        let mut near = detector.panels[0].clone();
        near.image_size = [1, 1];
        near.mask.clear();
        near.px_mm_strategy = dx2rs::PxMmStrategy::SimplePxMmStrategy;
        let mut far = near.clone();
        // Put the far pixel's centre at twice the near pixel's lab coordinate.
        far.origin = std::array::from_fn(|a| {
            detector.hierarchy.data.origin[a]
                + 2. * near.origin[a]
                + 0.5
                    * (near.pixel_size[0] * near.fast_axis[a]
                        + near.pixel_size[1] * near.slow_axis[a])
        });
        detector.panels = vec![near, far];
        detector.hierarchy.children = vec![
            HierarchyChild::Panel { panel: 0 },
            HierarchyChild::Panel { panel: 1 },
        ];
        let table = DetectorTable::for_simulation(&detector, beam, 0.5).unwrap();
        assert_eq!(table.image_size, [2, 1]);
        let [n, f] = <[u32; 2]>::try_from(table.lookup)
            .unwrap()
            .map(|i| i as usize);
        for a in 0..3 {
            assert!((table.q[n][a] - table.q[f][a]).abs() < 1e-12);
        }
        assert!((table.correction[f] / table.correction[n] - 0.25).abs() < 1e-12);
    }
}
