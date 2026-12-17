//! Detector panels and hierarchy (dxtbx `Detector`, `Panel`).

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::geometry::{Vec3, add, cross, dot, normalize, scale};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum PxMmStrategy {
    SimplePxMmStrategy,
    ParallaxCorrectedPxMmStrategy,
}

/// Geometry fields shared by panels and hierarchy groups, in dxtbx order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PanelData {
    pub name: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub fast_axis: Vec3,
    pub slow_axis: Vec3,
    pub origin: Vec3,
    pub raw_image_offset: [i64; 2],
    /// `[fast, slow]` in pixels.
    pub image_size: [usize; 2],
    /// `[fast, slow]` in mm.
    pub pixel_size: [f64; 2],
    /// Inclusive valid pixel value range.
    pub trusted_range: [f64; 2],
    pub thickness: f64,
    pub material: String,
    pub mu: f64,
    pub identifier: String,
    /// Masked rectangles `[x0, y0, x1, y1]` (pixels, half-open).
    pub mask: Vec<[i64; 4]>,
    pub gain: f64,
    pub pedestal: f64,
    pub px_mm_strategy: PxMmStrategy,
    /// Fields quicken does not model, written back unchanged.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

pub type Panel = PanelData;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum HierarchyChild {
    Panel { panel: usize },
    Group(Box<Group>),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Group {
    #[serde(flatten)]
    pub data: PanelData,
    pub children: Vec<HierarchyChild>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Detector {
    pub panels: Vec<Panel>,
    pub hierarchy: Group,
}

impl PanelData {
    pub(crate) fn template(name: String, kind: &str) -> PanelData {
        PanelData {
            name,
            kind: kind.into(),
            fast_axis: [1.0, 0.0, 0.0],
            slow_axis: [0.0, 1.0, 0.0],
            origin: [0.0, 0.0, 0.0],
            raw_image_offset: [0, 0],
            image_size: [0, 0],
            pixel_size: [0.0, 0.0],
            trusted_range: [0.0, 0.0],
            thickness: 0.0,
            material: String::new(),
            mu: 0.0,
            identifier: String::new(),
            mask: Vec::new(),
            gain: 1.0,
            pedestal: 0.0,
            px_mm_strategy: PxMmStrategy::SimplePxMmStrategy,
            extra: Map::new(),
        }
    }

    /// Scalar (gain, pedestal) used by dxtbx when there are no external calibration maps.
    pub fn pixel_correction(&self) -> (f64, f64) {
        // dxtbx treats non-positive gains as unset and skips near-identity corrections.
        let gain = if self.gain > 0.0 && (self.gain - 1.0).abs() > 1e-7 {
            self.gain
        } else {
            1.0
        };
        let pedestal = if self.pedestal.abs() > 1e-7 {
            self.pedestal
        } else {
            0.0
        };
        (gain, pedestal)
    }

    /// The panel's static mask, as dxtbx's `ImageSet.get_mask` builds it before the
    /// per-image trusted-range test: `format_mask` (the file's pixel mask for this
    /// panel, row-major; `None` = all valid) with the `mask` rectangles cleared. `None`
    /// when neither masks anything. Errors if `format_mask` is not the panel's size.
    pub fn static_mask(&self, format_mask: Option<Vec<bool>>) -> Result<Option<Vec<bool>>, String> {
        let [w, h] = self.image_size;
        if format_mask.as_ref().is_some_and(|m| m.len() != w * h) {
            return Err(format!(
                "the pixel mask has {} pixels but the panel is {w}×{h}",
                format_mask.map_or(0, |m| m.len())
            ));
        }
        let mut mask = format_mask;
        if !self.mask.is_empty() {
            let m = mask.get_or_insert_with(|| vec![true; w * h]);
            let clamp = |v: i64, n: usize| v.clamp(0, n as i64) as usize;
            for &[x0, y0, x1, y1] in &self.mask {
                for y in clamp(y0, h)..clamp(y1, h) {
                    m[y * w + clamp(x0, w)..y * w + clamp(x1, w).max(clamp(x0, w))].fill(false);
                }
            }
        }
        Ok(mask)
    }

    pub fn normal(&self) -> Vec3 {
        normalize(cross(self.fast_axis, self.slow_axis))
    }

    /// Lab coordinate (mm) of a point in millimetres on the panel, no parallax.
    pub fn mm_to_lab(&self, mm: [f64; 2]) -> Vec3 {
        add(
            self.origin,
            add(scale(self.fast_axis, mm[0]), scale(self.slow_axis, mm[1])),
        )
    }

    /// Lab coordinate (mm) of a pixel position (simple px→mm; parallax not applied).
    pub fn px_to_lab(&self, px: [f64; 2]) -> Vec3 {
        self.mm_to_lab([px[0] * self.pixel_size[0], px[1] * self.pixel_size[1]])
    }

    /// Where the beam `s0` meets the panel's plane, in pixels `(fast, slow)` (dxtbx
    /// `get_beam_centre_px`, without parallax). `None` if the beam is parallel to the
    /// plane or points away from it.
    pub fn beam_centre_px(&self, s0: Vec3) -> Option<[f64; 2]> {
        // Solve origin + a·fast + b·slow = t·s0 for (a, b, t) by Cramer's rule.
        let (f, sl, o) = (self.fast_axis, self.slow_axis, self.origin);
        let neg_s0 = scale(s0, -1.0);
        let det = |a: Vec3, b: Vec3, c: Vec3| dot(a, cross(b, c));
        let d = det(f, sl, neg_s0);
        if d.abs() < 1e-12 {
            return None;
        }
        let rhs = scale(o, -1.0);
        let a = det(rhs, sl, neg_s0) / d;
        let b = det(f, rhs, neg_s0) / d;
        let t = det(f, sl, rhs) / d;
        (t > 0.0).then(|| [a / self.pixel_size[0], b / self.pixel_size[1]])
    }

    /// Resolution (Å) at a pixel position for beam vector `s0` (|s0| = 1/λ).
    pub fn resolution_at_pixel(&self, s0: Vec3, px: [f64; 2]) -> f64 {
        let xyz = self.px_to_lab(px);
        let wl = 1.0 / dot(s0, s0).sqrt();
        let two_theta = dot(normalize(xyz), normalize(s0)).clamp(-1.0, 1.0).acos();
        wl / (2.0 * (two_theta / 2.0).sin())
    }
}

impl Detector {
    pub fn panel(&self, i: usize) -> &Panel {
        &self.panels[i]
    }
}
