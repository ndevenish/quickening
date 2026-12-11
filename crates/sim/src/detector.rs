//! Detector presets and flat-panel geometry in the dxtbx lab frame.

use crate::math::{V3, add, dot, norm, scale, sub};

/// A detector model: a module grid with gaps, read out as one image.
#[derive(Debug, Clone, PartialEq)]
pub struct Preset {
    pub name: &'static str,
    pub description: &'static str,
    /// Modules along fast and slow.
    pub modules: [usize; 2],
    /// Module size in pixels (fast, slow).
    pub module_size: [usize; 2],
    /// Gap between modules in pixels (fast, slow).
    pub gap: [usize; 2],
    /// Pixel size (mm).
    pub pixel_mm: f64,
    pub sensor_material: &'static str,
    /// Sensor thickness (mm).
    pub thickness_mm: f64,
    pub saturation_value: u32,
}

impl Preset {
    /// The image size (fast, slow).
    pub fn size(&self) -> [usize; 2] {
        [0, 1].map(|i| {
            self.modules[i] * self.module_size[i] + (self.modules[i] - 1) * self.gap[i]
        })
    }

    /// Whether pixel `(x, y)` is in a gap between modules.
    pub fn in_gap(&self, x: usize, y: usize) -> bool {
        let f = |v: usize, i: usize| v % (self.module_size[i] + self.gap[i]) >= self.module_size[i];
        f(x, 0) || f(y, 1)
    }
}

pub const PRESETS: &[Preset] = &[
    eiger2("eiger2_16m", "Eiger2 16M", [4, 8]),
    eiger2("eiger2_9m", "Eiger2 9M", [3, 6]),
    eiger2("eiger2_4m", "Eiger2 4M", [2, 4]),
    eiger2("eiger2_1m", "Eiger2 1M", [1, 2]),
    Preset {
        name: "pilatus_6m",
        description: "Pilatus 6M",
        modules: [5, 12],
        module_size: [487, 195],
        gap: [7, 17],
        pixel_mm: 0.172,
        sensor_material: "Si",
        thickness_mm: 0.32,
        saturation_value: 1_048_574,
    },
];

const fn eiger2(name: &'static str, description: &'static str, modules: [usize; 2]) -> Preset {
    Preset {
        name,
        description,
        modules,
        module_size: [1028, 512],
        gap: [12, 38],
        pixel_mm: 0.075,
        sensor_material: "Si",
        thickness_mm: 0.45,
        saturation_value: 46051,
    }
}

pub fn preset(name: &str) -> Option<&'static Preset> {
    PRESETS.iter().find(|p| p.name == name)
}

/// A flat panel facing the beam: lab position of pixel coordinate `(x, y)` (pixel
/// centres at `+0.5`) is `origin + x·px·fast + y·px·slow` (mm).
#[derive(Debug, Clone, PartialEq)]
pub struct Panel {
    pub origin: V3,
    pub fast: V3,
    pub slow: V3,
    pub normal: V3,
    pub pixel_mm: f64,
    pub size: [usize; 2],
    pub distance: f64,
    /// Beam centre (px, fast and slow).
    pub beam_centre: [f64; 2],
}

impl Panel {
    /// A panel normal to the beam at `distance` mm, fast along +x and slow along −y (the
    /// orientation DLS Eigers import with), the beam at `beam_centre` px.
    pub fn new(preset: &Preset, distance: f64, beam_centre: [f64; 2]) -> Panel {
        let px = preset.pixel_mm;
        let fast = [1.0, 0.0, 0.0];
        let slow = [0.0, -1.0, 0.0];
        let origin = [-beam_centre[0] * px, beam_centre[1] * px, -distance];
        Panel {
            origin,
            fast,
            slow,
            normal: [0.0, 0.0, 1.0],
            pixel_mm: px,
            size: preset.size(),
            distance,
            beam_centre,
        }
    }

    /// Lab position (mm) of pixel coordinate `(x, y)`.
    pub fn lab(&self, x: f64, y: f64) -> V3 {
        add(
            self.origin,
            add(
                scale(self.fast, x * self.pixel_mm),
                scale(self.slow, y * self.pixel_mm),
            ),
        )
    }

    /// Where the ray along `s1` from the sample hits the panel, in pixel coordinates;
    /// `None` if it goes away from the panel.
    pub fn ray(&self, s1: V3) -> Option<[f64; 2]> {
        // The plane (p − origin)·n = 0, hit at p = t·s1 with t > 0.
        let n = self.normal;
        let denom = dot(s1, n);
        if denom.abs() < 1e-12 {
            return None;
        }
        let t = dot(self.origin, n) / denom;
        if t <= 0.0 {
            return None;
        }
        let p = sub(scale(s1, t), self.origin);
        Some([
            dot(p, self.fast) / self.pixel_mm,
            dot(p, self.slow) / self.pixel_mm,
        ])
    }

    pub fn contains(&self, xy: [f64; 2]) -> bool {
        xy[0] >= 0.0 && xy[1] >= 0.0 && xy[0] < self.size[0] as f64 && xy[1] < self.size[1] as f64
    }

    /// The highest resolution (smallest d, Å) at any panel corner.
    pub fn corner_d_min(&self, wavelength: f64) -> f64 {
        let [w, h] = self.size.map(|v| v as f64);
        [[0.0, 0.0], [w, 0.0], [0.0, h], [w, h]]
            .iter()
            .map(|&[x, y]| {
                let v = self.lab(x, y);
                let cos2t = -v[2] / norm(v);
                let sin_t = ((1.0 - cos2t) / 2.0).sqrt();
                wavelength / (2.0 * sin_t)
            })
            .fold(f64::INFINITY, f64::min)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_sizes() {
        assert_eq!(preset("eiger2_16m").unwrap().size(), [4148, 4362]);
        assert_eq!(preset("eiger2_9m").unwrap().size(), [3108, 3262]);
        assert_eq!(preset("eiger2_4m").unwrap().size(), [2068, 2162]);
        assert_eq!(preset("eiger2_1m").unwrap().size(), [1028, 1062]);
        assert_eq!(preset("pilatus_6m").unwrap().size(), [2463, 2527]);
        let p = preset("eiger2_16m").unwrap();
        assert!(!p.in_gap(1027, 511) && p.in_gap(1028, 0) && p.in_gap(0, 512));
        assert!(!p.in_gap(1040, 550));
    }

    #[test]
    fn beam_centre_is_on_the_beam() {
        let p = preset("eiger2_4m").unwrap();
        let panel = Panel::new(p, 150.0, [1000.5, 1100.25]);
        let xy = panel.ray([0.0, 0.0, -1.0]).unwrap();
        assert!((xy[0] - 1000.5).abs() < 1e-9 && (xy[1] - 1100.25).abs() < 1e-9);
        let v = panel.lab(xy[0], xy[1]);
        assert!(v[0].abs() < 1e-9 && v[1].abs() < 1e-9 && (v[2] + 150.0).abs() < 1e-9);
    }
}
